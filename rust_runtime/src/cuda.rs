//! Dynamic CUDA Runtime API binding.
//!
//! PyTorch already has `cudart64_*.dll` mapped into the host process, so the
//! runtime is located with `GetModuleHandleA` first (no load, no refcount) and
//! only falls back to `LoadLibraryA`. Every entry point is cached as a plain
//! function pointer, so the hot path is a single indirect call with no locks.

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Error codes: 0 = success, negative = failure (CUDA codes are folded to negative)
// ---------------------------------------------------------------------------
pub const ERR_NOT_INIT: i32 = -10;
pub const ERR_NO_CUDART: i32 = -11;
pub const ERR_SYMBOL: i32 = -12;
pub const ERR_NOT_BOUND: i32 = -13;
pub const ERR_BAD_ARG: i32 = -14;
pub const ERR_ALLOC: i32 = -15;

// CUDA enumerations / flags used by this runtime.
pub const MEMCPY_H2D: i32 = 1;
pub const MEMCPY_D2H: i32 = 2;
pub const HOST_ALLOC_DEFAULT: u32 = 0;
pub const EVENT_DISABLE_TIMING: u32 = 2;
pub const ERROR_NOT_READY: i32 = 600;

pub type Stream = *mut c_void;
pub type Event = *mut c_void;

/// Fold a positive `cudaError_t` into the module's negative error convention.
#[inline]
pub fn cu(rc: i32) -> i32 {
    if rc == 0 { 0 } else { -rc.abs() }
}

// ---------------------------------------------------------------------------
// kernel32 (bound implicitly; no external crate)
// ---------------------------------------------------------------------------
#[link(name = "kernel32")]
unsafe extern "system" {
    #[link_name = "LoadLibraryA"]
    fn load_library_a(name: *const u8) -> *mut c_void;
    #[link_name = "GetModuleHandleA"]
    fn get_module_handle_a(name: *const u8) -> *mut c_void;
    #[link_name = "GetProcAddress"]
    fn get_proc_address(module: *mut c_void, name: *const u8) -> *mut c_void;
}

/// Handle of an already-mapped module, or null.
pub fn module_handle(name: &[u8]) -> *mut c_void {
    debug_assert!(name.ends_with(b"\0"));
    unsafe { get_module_handle_a(name.as_ptr()) }
}

/// Map a module (increments the loader refcount), or null.
pub fn load_library(name: &[u8]) -> *mut c_void {
    debug_assert!(name.ends_with(b"\0"));
    unsafe { load_library_a(name.as_ptr()) }
}

/// Resolve one exported symbol, or null.
pub fn proc_address(module: *mut c_void, name: &[u8]) -> *mut c_void {
    debug_assert!(name.ends_with(b"\0"));
    if module.is_null() {
        return ptr::null_mut();
    }
    unsafe { get_proc_address(module, name.as_ptr()) }
}

// ---------------------------------------------------------------------------
// CUDA Runtime API table
// ---------------------------------------------------------------------------
#[repr(C)]
pub struct CudaApi {
    pub host_alloc: unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> i32,
    pub free_host: unsafe extern "system" fn(*mut c_void) -> i32,
    pub memcpy_async: unsafe extern "system" fn(*mut c_void, *const c_void, usize, i32, Stream) -> i32,
    pub stream_synchronize: unsafe extern "system" fn(Stream) -> i32,
    pub event_create: unsafe extern "system" fn(*mut Event, u32) -> i32,
    pub event_destroy: unsafe extern "system" fn(Event) -> i32,
    pub event_record: unsafe extern "system" fn(Event, Stream) -> i32,
    pub event_synchronize: unsafe extern "system" fn(Event) -> i32,
    pub stream_wait_event: unsafe extern "system" fn(Stream, Event, u32) -> i32,
    pub stream_query: unsafe extern "system" fn(Stream) -> i32,
    pub mem_get_info: unsafe extern "system" fn(*mut usize, *mut usize) -> i32,
}

static API: AtomicPtr<CudaApi> = AtomicPtr::new(ptr::null_mut());
static INIT_LOCK: Mutex<()> = Mutex::new(());

/// Candidate runtime DLL names, newest first.
const CUDART_CANDIDATES: [&[u8]; 4] = [
    b"cudart64_13.dll\0",
    b"cudart64_12.dll\0",
    b"cudart64_120.dll\0",
    b"cudart64_110.dll\0",
];

/// Cached API table, or `None` before `init()` succeeded.
#[inline]
pub fn api() -> Option<&'static CudaApi> {
    let p = API.load(Ordering::Acquire);
    if p.is_null() {
        None
    } else {
        // SAFETY: the pointee is a leaked Box that is never freed.
        Some(unsafe { &*p })
    }
}

fn symbol(module: *mut c_void, name: &[u8]) -> Result<*mut c_void, i32> {
    let p = proc_address(module, name);
    if p.is_null() { Err(ERR_SYMBOL) } else { Ok(p) }
}

fn resolve(module: *mut c_void) -> Result<CudaApi, i32> {
    // SAFETY: every pointer below comes from GetProcAddress on the CUDA runtime
    // module and is transmuted into the exact C signature of that entry point.
    unsafe {
        Ok(CudaApi {
            host_alloc: core::mem::transmute::<*mut c_void, _>(symbol(module, b"cudaHostAlloc\0")?),
            free_host: core::mem::transmute::<*mut c_void, _>(symbol(module, b"cudaFreeHost\0")?),
            memcpy_async: core::mem::transmute::<*mut c_void, _>(symbol(module, b"cudaMemcpyAsync\0")?),
            stream_synchronize: core::mem::transmute::<*mut c_void, _>(symbol(
                module,
                b"cudaStreamSynchronize\0",
            )?),
            event_create: core::mem::transmute::<*mut c_void, _>(symbol(
                module,
                b"cudaEventCreateWithFlags\0",
            )?),
            event_destroy: core::mem::transmute::<*mut c_void, _>(symbol(module, b"cudaEventDestroy\0")?),
            event_record: core::mem::transmute::<*mut c_void, _>(symbol(module, b"cudaEventRecord\0")?),
            event_synchronize: core::mem::transmute::<*mut c_void, _>(symbol(
                module,
                b"cudaEventSynchronize\0",
            )?),
            stream_wait_event: core::mem::transmute::<*mut c_void, _>(symbol(
                module,
                b"cudaStreamWaitEvent\0",
            )?),
            stream_query: core::mem::transmute::<*mut c_void, _>(symbol(module, b"cudaStreamQuery\0")?),
            mem_get_info: core::mem::transmute::<*mut c_void, _>(symbol(module, b"cudaMemGetInfo\0")?),
        })
    }
}

fn find_cudart() -> *mut c_void {
    for name in CUDART_CANDIDATES {
        let m = module_handle(name);
        if !m.is_null() {
            return m;
        }
    }
    for name in CUDART_CANDIDATES {
        let m = load_library(name);
        if !m.is_null() {
            return m;
        }
    }
    ptr::null_mut()
}

/// Resolve the CUDA runtime. Idempotent and thread safe.
pub fn init() -> i32 {
    if !API.load(Ordering::Acquire).is_null() {
        return 0;
    }
    let _guard = crate::lock(&INIT_LOCK);
    if !API.load(Ordering::Acquire).is_null() {
        return 0;
    }
    let module = find_cudart();
    if module.is_null() {
        return ERR_NO_CUDART;
    }
    let table = match resolve(module) {
        Ok(t) => Box::new(t),
        Err(e) => return e,
    };
    let raw = Box::into_raw(table);
    match API.compare_exchange(ptr::null_mut(), raw, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => 0,
        Err(existing) => {
            // Lost the race: another thread published an equivalent table.
            // SAFETY: `raw` was just created by Box::into_raw and never published.
            drop(unsafe { Box::from_raw(raw) });
            if existing.is_null() { ERR_NOT_INIT } else { 0 }
        }
    }
}

/// Query `(free, total)` device memory in bytes.
pub fn mem_get_info() -> Result<(u64, u64), i32> {
    let api = api().ok_or(ERR_NOT_INIT)?;
    let mut free: usize = 0;
    let mut total: usize = 0;
    // SAFETY: both out-pointers are valid, writable locals.
    let rc = unsafe { (api.mem_get_info)(&mut free, &mut total) };
    if rc != 0 {
        return Err(cu(rc));
    }
    Ok((free as u64, total as u64))
}

/// Raw stream handle coming from Python/torch (`cudaStream_t` as u64).
#[inline]
pub fn stream(raw: u64) -> Stream {
    raw as usize as Stream
}

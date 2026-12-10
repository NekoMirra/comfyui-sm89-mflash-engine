//! Pinned staging pools + reusable CUDA event barriers.
//!
//! Everything the hot path touches is allocated once and then reused:
//! * `D2H_SLOTS` page-locked staging buffers with one `cudaEventDisableTiming`
//!   each, feeding `cudaMemcpyAsync` + event-synchronize D2H readback.
//! * a 2-slot ping-pong H2D ring; every slot waits on its own previous event
//!   before the host writes into it again.
//! * a 64-slot event pool used as a zero-allocation stream barrier, created
//!   lazily on first use and destroyed by `release_all`.

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::cuda::{self, CudaApi, ERR_ALLOC, ERR_BAD_ARG, ERR_NOT_INIT, cu, stream};
use crate::state;

const D2H_SLOTS: usize = 8;
const H2D_SLOTS: usize = 2;
const EVENT_SLOTS: usize = 64;
/// Smallest pinned allocation (1 MiB) so tiny readbacks never reallocate.
const MIN_PINNED: usize = 1 << 20;

struct Slot {
    /// Base address of the page-locked block (0 = not allocated).
    buf: usize,
    /// Allocated capacity in bytes.
    cap: usize,
    /// `cudaEvent_t` owned by this slot (0 = not created).
    ev: usize,
    /// True once `ev` has been recorded on some stream (safe to synchronize).
    armed: bool,
}

impl Slot {
    const fn empty() -> Self {
        Slot { buf: 0, cap: 0, ev: 0, armed: false }
    }
}

static D2H: [Mutex<Slot>; D2H_SLOTS] = [const { Mutex::new(Slot::empty()) }; D2H_SLOTS];
static H2D: [Mutex<Slot>; H2D_SLOTS] = [const { Mutex::new(Slot::empty()) }; H2D_SLOTS];
static D2H_RR: AtomicUsize = AtomicUsize::new(0);
static H2D_RR: AtomicUsize = AtomicUsize::new(0);

static EVENTS: [AtomicUsize; EVENT_SLOTS] = [const { AtomicUsize::new(0) }; EVENT_SLOTS];
static EVENT_LOCK: Mutex<()> = Mutex::new(());

/// Grow a slot's pinned block so it holds at least `nbytes`.
fn ensure_capacity(slot: &mut Slot, api: &CudaApi, nbytes: usize) -> Result<usize, i32> {
    if slot.cap >= nbytes {
        return Ok(slot.buf);
    }
    let mut want = nbytes.max(MIN_PINNED).next_power_of_two();
    if want < nbytes {
        want = nbytes; // power-of-two overflow, fall back to the exact size
    }
    loop {
        let mut p: *mut c_void = ptr::null_mut();
        // SAFETY: cudaHostAlloc writes one pointer through `p`; `want` bytes are
        // requested page-locked, which also satisfies the 4 KiB alignment contract.
        let rc = unsafe { (api.host_alloc)(&mut p, want, cuda::HOST_ALLOC_DEFAULT) };
        if rc == 0 && !p.is_null() {
            if slot.buf != 0 {
                // SAFETY: `slot.buf` came from cudaHostAlloc and is being replaced.
                unsafe { (api.free_host)(slot.buf as *mut c_void) };
            }
            slot.buf = p as usize;
            slot.cap = want;
            return Ok(slot.buf);
        }
        if want > nbytes {
            want = nbytes;
            continue;
        }
        return Err(if rc == 0 { ERR_ALLOC } else { cu(rc) });
    }
}

/// Lazily create the event owned by one staging slot.
fn slot_event(slot: &mut Slot, api: &CudaApi) -> Result<usize, i32> {
    if slot.ev != 0 {
        return Ok(slot.ev);
    }
    let mut ev: *mut c_void = ptr::null_mut();
    // SAFETY: cudaEventCreateWithFlags writes one handle through `ev`.
    let rc = unsafe { (api.event_create)(&mut ev, cuda::EVENT_DISABLE_TIMING) };
    if rc != 0 {
        return Err(cu(rc));
    }
    if ev.is_null() {
        return Err(ERR_ALLOC);
    }
    slot.ev = ev as usize;
    Ok(slot.ev)
}

/// Lazily create one event of the shared barrier pool (never allocates after
/// the first use of that slot).
fn pool_event(idx: usize, api: &CudaApi) -> Result<usize, i32> {
    let cached = EVENTS[idx].load(Ordering::Acquire);
    if cached != 0 {
        return Ok(cached);
    }
    let _guard = crate::lock(&EVENT_LOCK);
    let cached = EVENTS[idx].load(Ordering::Acquire);
    if cached != 0 {
        return Ok(cached);
    }
    let mut ev: *mut c_void = ptr::null_mut();
    // SAFETY: cudaEventCreateWithFlags writes one handle through `ev`.
    let rc = unsafe { (api.event_create)(&mut ev, cuda::EVENT_DISABLE_TIMING) };
    if rc != 0 {
        return Err(cu(rc));
    }
    if ev.is_null() {
        return Err(ERR_ALLOC);
    }
    EVENTS[idx].store(ev as usize, Ordering::Release);
    Ok(ev as usize)
}

fn api_or_err() -> Result<&'static CudaApi, i32> {
    cuda::api().ok_or(ERR_NOT_INIT)
}

fn free_slot(slot: &mut Slot, api: Option<&CudaApi>) {
    if let Some(api) = api {
        if slot.ev != 0 {
            // SAFETY: `slot.ev` was created by cudaEventCreateWithFlags and is
            // about to be dropped from the slot.
            unsafe { (api.event_destroy)(slot.ev as *mut c_void) };
        }
        if slot.buf != 0 {
            // SAFETY: `slot.buf` came from cudaHostAlloc.
            unsafe { (api.free_host)(slot.buf as *mut c_void) };
        }
    }
    *slot = Slot::empty();
}

/// Pinned D2H: `cudaMemcpyAsync` into a page-locked slot, event-synchronize,
/// then a plain `memcpy` into `dst_host`.
pub fn d2h_copy(dst_host: *mut c_void, src_device: *const c_void, nbytes: usize, stream_handle: u64) -> i32 {
    if nbytes == 0 {
        return 0;
    }
    if dst_host.is_null() || src_device.is_null() {
        return ERR_BAD_ARG;
    }
    let api = match api_or_err() {
        Ok(a) => a,
        Err(e) => return e,
    };
    let idx = D2H_RR.fetch_add(1, Ordering::Relaxed) % D2H_SLOTS;
    let mut slot = crate::lock(&D2H[idx]);
    let buf = match ensure_capacity(&mut slot, api, nbytes) {
        Ok(b) => b,
        Err(e) => return e,
    };
    let ev = match slot_event(&mut slot, api) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let st = stream(stream_handle);
    // SAFETY: `buf` holds >= nbytes pinned bytes, `src_device` is a device
    // pointer of at least nbytes owned by the caller.
    let rc = unsafe { (api.memcpy_async)(buf as *mut c_void, src_device, nbytes, cuda::MEMCPY_D2H, st) };
    if rc != 0 {
        return cu(rc);
    }
    // SAFETY: `ev` is a valid event created on the current device.
    let rc = unsafe { (api.event_record)(ev as *mut c_void, st) };
    if rc != 0 {
        return cu(rc);
    }
    // SAFETY: same event handle, recorded on `st` above.
    let rc = unsafe { (api.event_synchronize)(ev as *mut c_void) };
    if rc != 0 {
        return cu(rc);
    }
    // SAFETY: the event completed, so the pinned copy is final; source and
    // destination cannot overlap (pinned host vs caller host buffer).
    unsafe { ptr::copy_nonoverlapping(buf as *const u8, dst_host as *mut u8, nbytes) };
    state::stat_bump(16, 1); // STAT_VAE_PINNED_D2H
    0
}

/// Ping-pong H2D: stage into a pinned slot, then submit `cudaMemcpyAsync`.
/// Returns as soon as the copy is queued; the slot's event orders reuse.
pub fn h2d_copy(dst_device: *mut c_void, src_host: *const c_void, nbytes: usize, stream_handle: u64) -> i32 {
    if nbytes == 0 {
        return 0;
    }
    if dst_device.is_null() || src_host.is_null() {
        return ERR_BAD_ARG;
    }
    let api = match api_or_err() {
        Ok(a) => a,
        Err(e) => return e,
    };
    let idx = H2D_RR.fetch_add(1, Ordering::Relaxed) % H2D_SLOTS;
    let mut slot = crate::lock(&H2D[idx]);
    let ev = match slot_event(&mut slot, api) {
        Ok(e) => e,
        Err(e) => return e,
    };
    if slot.armed {
        // Previous DMA out of this slot must finish before we overwrite it.
        // SAFETY: `ev` was recorded on a previous call (armed == true).
        let rc = unsafe { (api.event_synchronize)(ev as *mut c_void) };
        if rc != 0 {
            slot.armed = false;
            return cu(rc);
        }
    }
    let buf = match ensure_capacity(&mut slot, api, nbytes) {
        Ok(b) => b,
        Err(e) => return e,
    };
    // SAFETY: `buf` holds >= nbytes pinned bytes free for writing.
    unsafe { ptr::copy_nonoverlapping(src_host as *const u8, buf as *mut u8, nbytes) };
    let st = stream(stream_handle);
    // SAFETY: `buf` holds nbytes staged bytes, `dst_device` is writable.
    let rc = unsafe { (api.memcpy_async)(dst_device, buf as *const c_void, nbytes, cuda::MEMCPY_H2D, st) };
    if rc != 0 {
        return cu(rc);
    }
    // SAFETY: `ev` is a valid event handle.
    let rc = unsafe { (api.event_record)(ev as *mut c_void, st) };
    if rc != 0 {
        return cu(rc);
    }
    slot.armed = true;
    0
}

/// `cudaEventRecord(ev[slot], src)` + `cudaStreamWaitEvent(dst, ev[slot], 0)`.
/// A slot must not be driven by two threads at the same time.
pub fn stream_wait_stream(dst_stream: u64, src_stream: u64, slot_idx: u32) -> i32 {
    let api = match api_or_err() {
        Ok(a) => a,
        Err(e) => return e,
    };
    let idx = slot_idx as usize & (EVENT_SLOTS - 1);
    let ev = match pool_event(idx, api) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let src = stream(src_stream);
    let dst = stream(dst_stream);
    // SAFETY: `ev` is a pooled event created on the current device.
    let rc = unsafe { (api.event_record)(ev as *mut c_void, src) };
    if rc != 0 {
        return cu(rc);
    }
    // SAFETY: same event handle, freshly recorded on `src`.
    let rc = unsafe { (api.stream_wait_event)(dst, ev as *mut c_void, 0) };
    cu(rc)
}

/// Record pooled event `slot_idx` on `stream_handle`.
pub fn event_record(slot_idx: u32, stream_handle: u64) -> i32 {
    let api = match api_or_err() {
        Ok(a) => a,
        Err(e) => return e,
    };
    let idx = slot_idx as usize & (EVENT_SLOTS - 1);
    let ev = match pool_event(idx, api) {
        Ok(e) => e,
        Err(e) => return e,
    };
    // SAFETY: `ev` is a pooled event created on the current device.
    let rc = unsafe { (api.event_record)(ev as *mut c_void, stream(stream_handle)) };
    cu(rc)
}

/// Make `stream_handle` wait for pooled event `slot_idx`.
pub fn stream_wait_event(stream_handle: u64, slot_idx: u32) -> i32 {
    let api = match api_or_err() {
        Ok(a) => a,
        Err(e) => return e,
    };
    let idx = slot_idx as usize & (EVENT_SLOTS - 1);
    let ev = match pool_event(idx, api) {
        Ok(e) => e,
        Err(e) => return e,
    };
    // SAFETY: `ev` is a pooled event handle.
    let rc = unsafe { (api.stream_wait_event)(stream(stream_handle), ev as *mut c_void, 0) };
    cu(rc)
}

/// 1 = idle, 0 = still running, negative = CUDA error.
pub fn stream_is_idle(stream_handle: u64) -> i32 {
    let api = match api_or_err() {
        Ok(a) => a,
        Err(e) => return e,
    };
    // SAFETY: `stream_handle` is the caller's cudaStream_t (0 = default stream).
    let rc = unsafe { (api.stream_query)(stream(stream_handle)) };
    if rc == 0 {
        1
    } else if rc == cuda::ERROR_NOT_READY {
        0
    } else {
        cu(rc)
    }
}

/// Free every pinned buffer, destroy every pooled event, clear the outlier table.
pub fn release_all() -> i32 {
    let api = cuda::api();
    let _guard = crate::lock(&EVENT_LOCK);
    for cell in EVENTS.iter() {
        let ev = cell.swap(0, Ordering::AcqRel);
        if ev != 0 {
            if let Some(api) = api {
                // SAFETY: `ev` is a pooled event handle created by this module.
                unsafe { (api.event_destroy)(ev as *mut c_void) };
            }
        }
    }
    for cell in D2H.iter() {
        free_slot(&mut crate::lock(cell), api);
    }
    for cell in H2D.iter() {
        free_slot(&mut crate::lock(cell), api);
    }
    state::outlier_clear();
    0
}

/// Drop every pinned block without touching events (used by tests/teardown paths
/// that keep the event pool alive).
pub fn trim_buffers() {
    let api = cuda::api();
    for cell in D2H.iter().chain(H2D.iter()) {
        let mut slot = crate::lock(cell);
        if let Some(api) = api {
            if slot.buf != 0 {
                // SAFETY: `slot.buf` came from cudaHostAlloc.
                unsafe { (api.free_host)(slot.buf as *mut c_void) };
            }
        }
        slot.buf = 0;
        slot.cap = 0;
        slot.armed = false;
    }
}

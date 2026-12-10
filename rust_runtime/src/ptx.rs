//! `sm89_ptx_ops.dll` binding and the fused VAE postprocess + D2H fast path.

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use crate::cuda::{self, ERR_BAD_ARG, ERR_NOT_BOUND};
use crate::memory;

/// `int32_t sm89_vae_postprocess_to_nhwc_f32(Src, Dst, B, C, H, W, in_nhwc, dtype_code, stream)`
pub type FnPostprocess = unsafe extern "system" fn(
    *const c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    u64,
) -> i32;

static MODULE: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static POSTPROCESS: AtomicUsize = AtomicUsize::new(0);
static UNPATCHIFY_POSTPROCESS: AtomicUsize = AtomicUsize::new(0);
static RMSNORM_SILU: AtomicUsize = AtomicUsize::new(0);
static DUPUP2D_ADD: AtomicUsize = AtomicUsize::new(0);
static SAGE2PP_ATTN: AtomicUsize = AtomicUsize::new(0);
static FUSED_ADALN: AtomicUsize = AtomicUsize::new(0);

/// Raw address of one resolved optional symbol (0 = unavailable).
macro_rules! symbol_addr {
    ($getter:ident, $cell:ident) => {
        pub fn $getter() -> usize {
            $cell.load(Ordering::Acquire)
        }
    };
}

symbol_addr!(postprocess_addr, POSTPROCESS);
symbol_addr!(rmsnorm_silu_addr, RMSNORM_SILU);
symbol_addr!(dupup2d_add_addr, DUPUP2D_ADD);
symbol_addr!(sage2pp_attn_addr, SAGE2PP_ATTN);
symbol_addr!(fused_adaln_addr, FUSED_ADALN);

/// Handle of the bound `sm89_ptx_ops.dll` (null before `bind`).
pub fn module() -> *mut c_void {
    MODULE.load(Ordering::Acquire)
}

fn resolve_optional(module: *mut c_void, name: &[u8]) -> usize {
    cuda::proc_address(module, name) as usize
}

/// Bind `sm89_ptx_ops.dll` from a UTF-8 path (no NUL required), or from the
/// already-mapped module when `path` is null/empty.
pub fn bind(path: *const u8, len: usize) -> i32 {
    let mut module = ptr::null_mut();
    if !path.is_null() && len != 0 {
        // SAFETY: the caller guarantees `path` points at `len` readable bytes.
        let raw = unsafe { core::slice::from_raw_parts(path, len) };
        let trimmed = match raw.iter().position(|&b| b == 0) {
            Some(nul) => &raw[..nul],
            None => raw,
        };
        if !trimmed.is_empty() {
            let mut name = Vec::with_capacity(trimmed.len() + 1);
            name.extend_from_slice(trimmed);
            name.push(0);
            module = cuda::module_handle(&name);
            if module.is_null() {
                module = cuda::load_library(&name);
            }
        }
    }
    if module.is_null() {
        module = cuda::module_handle(b"sm89_ptx_ops.dll\0");
    }
    if module.is_null() {
        return ERR_NOT_BOUND;
    }

    let post = cuda::proc_address(module, b"sm89_vae_postprocess_to_nhwc_f32\0");
    POSTPROCESS.store(post as usize, Ordering::Release);
    UNPATCHIFY_POSTPROCESS.store(
        resolve_optional(module, b"sm89_vae_unpatchify_postprocess_nhwc_f32\0"),
        Ordering::Release,
    );
    RMSNORM_SILU.store(resolve_optional(module, b"sm89_vae_rmsnorm_silu\0"), Ordering::Release);
    DUPUP2D_ADD.store(resolve_optional(module, b"sm89_vae_dupup2d_add\0"), Ordering::Release);
    SAGE2PP_ATTN.store(resolve_optional(module, b"sm89_sage2pp_attn_forward\0"), Ordering::Release);
    FUSED_ADALN.store(resolve_optional(module, b"sm89_fused_adaln\0"), Ordering::Release);
    MODULE.store(module, Ordering::Release);
    0
}

/// `sm89_vae_postprocess_to_nhwc_f32` + pinned D2H readback in one FFI call.
#[allow(clippy::too_many_arguments)]
pub fn postprocess_and_d2h(
    src_device: *const c_void,
    tmp_f32_device: *mut c_void,
    dst_host_f32: *mut c_void,
    b: i32,
    c: i32,
    h: i32,
    w: i32,
    in_nhwc: i32,
    dtype_code: i32,
    stream_handle: u64,
) -> i32 {
    if b <= 0 || c <= 0 || h <= 0 || w <= 0 {
        return ERR_BAD_ARG;
    }
    if src_device.is_null() || tmp_f32_device.is_null() || dst_host_f32.is_null() {
        return ERR_BAD_ARG;
    }
    let post = POSTPROCESS.load(Ordering::Acquire);
    if post == 0 {
        return ERR_NOT_BOUND;
    }
    let nbytes = (b as i64) * (c as i64) * (h as i64) * (w as i64) * 4;
    let Ok(nbytes_usize) = usize::try_from(nbytes) else {
        return ERR_BAD_ARG;
    };
    if nbytes_usize == 0 {
        return ERR_BAD_ARG;
    }
    // documented C signature; all pointers are forwarded unchanged.
    let f: FnPostprocess = unsafe { core::mem::transmute::<usize, FnPostprocess>(post) };
    let rc = unsafe {
        f(src_device, tmp_f32_device as *mut f32, b, c, h, w, in_nhwc, dtype_code, stream_handle)
    };
    if rc != 0 {
        return rc;
    }
    memory::d2h_copy(dst_host_f32, tmp_f32_device as *const c_void, nbytes_usize, stream_handle)
}

/// `int32_t sm89_vae_unpatchify_postprocess_nhwc_f32(Src, Dst, B, C_out, H_in, W_in, patch_size, dtype_code, stream)`
pub type FnUnpatchifyPostprocess = unsafe extern "system" fn(
    *const c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    u64,
) -> i32;

/// Fused `sm89_vae_unpatchify_postprocess_nhwc_f32` + pinned D2H readback in one FFI call.
#[allow(clippy::too_many_arguments)]
pub fn unpatchify_postprocess_and_d2h(
    src_device: *const c_void,
    tmp_f32_device: *mut c_void,
    dst_host_f32: *mut c_void,
    b: i32,
    c_out: i32,
    h_in: i32,
    w_in: i32,
    patch_size: i32,
    dtype_code: i32,
    stream_handle: u64,
) -> i32 {
    if b <= 0 || c_out <= 0 || h_in <= 0 || w_in <= 0 || patch_size <= 0 {
        return ERR_BAD_ARG;
    }
    if src_device.is_null() || tmp_f32_device.is_null() || dst_host_f32.is_null() {
        return ERR_BAD_ARG;
    }
    let func_addr = UNPATCHIFY_POSTPROCESS.load(Ordering::Acquire);
    if func_addr == 0 {
        return ERR_NOT_BOUND;
    }
    let nbytes = (b as i64)
        * (c_out as i64)
        * (h_in as i64)
        * (patch_size as i64)
        * (w_in as i64)
        * (patch_size as i64)
        * 4;
    let Ok(nbytes_usize) = usize::try_from(nbytes) else {
        return ERR_BAD_ARG;
    };
    if nbytes_usize == 0 {
        return ERR_BAD_ARG;
    }
    let f: FnUnpatchifyPostprocess =
        unsafe { core::mem::transmute::<usize, FnUnpatchifyPostprocess>(func_addr) };
    let rc = unsafe {
        f(
            src_device,
            tmp_f32_device as *mut f32,
            b,
            c_out,
            h_in,
            w_in,
            patch_size,
            dtype_code,
            stream_handle,
        )
    };
    if rc != 0 {
        return rc;
    }
    memory::d2h_copy(dst_host_f32, tmp_f32_device as *const c_void, nbytes_usize, stream_handle)
}

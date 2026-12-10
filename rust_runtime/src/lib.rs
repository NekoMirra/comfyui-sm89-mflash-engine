//! SM89 native runtime (std + kernel32 only, zero external crates).
//!
//! Provides the non-compute half of the ComfyUI SM89 engine:
//! * dynamic CUDA Runtime API binding for `cudart64_*.dll` already mapped by PyTorch,
//! * a pinned-memory staging ring pool (D2H readback / 2-slot H2D ping-pong),
//! * a 64-slot reusable CUDA event pool for zero-allocation stream barriers,
//! * lock-free config, O(1) outlier table, 32 atomic counters,
//! * a single-call fused VAE postprocess + D2H readback.
//!
//! Every export returns 0 on success and a negative code on failure.

pub mod cuda;
pub mod file_io;
pub mod memory;
pub mod mflash_io;
pub mod ptx;
pub mod state;
use core::ffi::c_void;

/// Poison-proof mutex guard (the crate is built with `panic = "abort"`, so a
/// poisoned lock can only come from a foreign panic path).
pub(crate) fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

// ---------------------------------------------------------------------------
// Lifecycle & init
// ---------------------------------------------------------------------------

/// Resolve the CUDA Runtime API. Idempotent; 0 on success.
#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_init() -> i32 {
    cuda::init()
}

/// Load/bind `sm89_ptx_ops.dll`. `dll_path_utf8` need not be NUL terminated.
#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_bind_ptx_dll(dll_path_utf8: *const u8, path_len: usize) -> i32 {
    ptx::bind(dll_path_utf8, path_len)
}

/// Free all pinned staging buffers, destroy pooled events, clear the outlier table.
#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_release_buffers() -> i32 {
    memory::release_all()
}

// ---------------------------------------------------------------------------
// Pinned memory staging ring pool
// ---------------------------------------------------------------------------

/// Device -> host through a page-locked staging slot, synchronously.
#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_d2h_copy_pinned(
    dst_host: *mut c_void,
    src_device: *const c_void,
    nbytes: usize,
    stream_handle: u64,
) -> i32 {
    memory::d2h_copy(dst_host, src_device, nbytes, stream_handle)
}

/// Host -> device through the 2-slot pinned ping-pong ring, asynchronous.
#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_h2d_copy_pinned(
    dst_device: *mut c_void,
    src_host: *const c_void,
    nbytes: usize,
    stream_handle: u64,
) -> i32 {
    memory::h2d_copy(dst_device, src_host, nbytes, stream_handle)
}

// ---------------------------------------------------------------------------
// Zero-allocation event barriers / lookahead prefetch
// ---------------------------------------------------------------------------

/// `cudaEventRecord(ev[slot], src_stream)` then `cudaStreamWaitEvent(dst_stream, ev[slot])`.
#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_stream_wait_stream(dst_stream: u64, src_stream: u64, slot_idx: u32) -> i32 {
    memory::stream_wait_stream(dst_stream, src_stream, slot_idx)
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_event_record(slot_idx: u32, stream: u64) -> i32 {
    memory::event_record(slot_idx, stream)
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_stream_wait_event(stream: u64, slot_idx: u32) -> i32 {
    memory::stream_wait_event(stream, slot_idx)
}

/// 1 = idle, 0 = busy, negative = CUDA error.
#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_stream_is_idle(stream: u64) -> i32 {
    memory::stream_is_idle(stream)
}

// ---------------------------------------------------------------------------
// Lock-free config
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_set_config(
    enabled: i32,
    attn_mode: i32,
    attn_min_seq: i32,
    vae_fast: i32,
    prefetch_lookahead: i32,
) -> i32 {
    state::set_config(enabled, attn_mode, attn_min_seq, vae_fast, prefetch_lookahead);
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_get_enabled() -> i32 {
    state::enabled()
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_get_attn_mode() -> i32 {
    state::attn_mode()
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_get_attn_min_seq() -> i32 {
    state::attn_min_seq()
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_get_vae_fast() -> i32 {
    state::vae_fast()
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_get_prefetch_lookahead() -> i32 {
    state::prefetch_lookahead()
}

// ---------------------------------------------------------------------------
// Outlier table
// ---------------------------------------------------------------------------

/// -1 = miss, 0 = unsafe, 1 = safe.
#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_outlier_get(key: u64) -> i32 {
    state::outlier_get(key)
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_outlier_set(key: u64, safe: i32) -> i32 {
    state::outlier_set(key, safe)
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_outlier_clear() -> i32 {
    state::outlier_clear();
    0
}

// ---------------------------------------------------------------------------
// Atomic stats
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_stat_inc(metric_id: u32, delta: u64) -> i32 {
    state::stat_bump(metric_id, delta);
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_stat_get(metric_id: u32) -> u64 {
    state::stat_get(metric_id)
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_stat_reset() -> i32 {
    state::stat_reset();
    0
}

// ---------------------------------------------------------------------------
// Device memory + fused VAE postprocess
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_mem_get_info(free_out: *mut u64, total_out: *mut u64) -> i32 {
    if free_out.is_null() || total_out.is_null() {
        return cuda::ERR_BAD_ARG;
    }
    match cuda::mem_get_info() {
        Ok((free, total)) => {
            // SAFETY: both out-pointers were checked non-null above.
            unsafe {
                *free_out = free;
                *total_out = total;
            }
            0
        }
        Err(code) => code,
    }
}

/// Fused `sm89_vae_postprocess_to_nhwc_f32` + pinned D2H in one call.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn sm89_rs_vae_postprocess_and_d2h(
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
    ptx::postprocess_and_d2h(
        src_device,
        tmp_f32_device,
        dst_host_f32,
        b,
        c,
        h,
        w,
        in_nhwc,
        dtype_code,
        stream_handle,
    )
}

/// Fused `sm89_vae_unpatchify_postprocess_nhwc_f32` + pinned D2H in one call.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn sm89_rs_vae_unpatchify_postprocess_and_d2h(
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
    ptx::unpatchify_postprocess_and_d2h(
        src_device,
        tmp_f32_device,
        dst_host_f32,
        b,
        c_out,
        h_in,
        w_in,
        patch_size,
        dtype_code,
        stream_handle,
    )
}

/// Multi-threaded OS page-cache pre-read for large checkpoint files.
#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_prefetch_file_pages(
    path_utf8: *const u8,
    path_len: usize,
    num_threads: i32,
) -> i32 {
    file_io::prefetch_file_pages(path_utf8, path_len, num_threads)
}

// ---------------------------------------------------------------------------
// MFlashKV-inspired Direct NVMe I/O + Lookahead Pinned Ring Engine
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_mflash_init(pool_mb: u32, num_workers: u32) -> i32 {
    mflash_io::init(pool_mb, num_workers)
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_mflash_register_file(path_utf8: *const u8, path_len: usize) -> i32 {
    mflash_io::register_file(path_utf8, path_len)
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_mflash_prefetch_batch(
    file_id: i32,
    offsets: *const u64,
    sizes: *const u64,
    count: u32,
) -> i32 {
    mflash_io::prefetch_batch(file_id, offsets, sizes, count)
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_mflash_read_to_host_and_device(
    file_id: i32,
    offset: u64,
    size: u64,
    dst_host: *mut c_void,
    dst_gpu: *mut c_void,
    stream_handle: u64,
) -> i32 {
    mflash_io::read_to_host_and_device(file_id, offset, size, dst_host, dst_gpu, stream_handle)
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_mflash_stats(
    hits_out: *mut u64,
    misses_out: *mut u64,
    prefetched_out: *mut u64,
    bytes_disk_out: *mut u64,
    bytes_h2d_out: *mut u64,
) -> i32 {
    mflash_io::get_stats(hits_out, misses_out, prefetched_out, bytes_disk_out, bytes_h2d_out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_mflash_reset_stats() -> i32 {
    mflash_io::reset_stats();
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn sm89_rs_mflash_shutdown() -> i32 {
    mflash_io::shutdown()
}

import ctypes
import os
import threading
from pathlib import Path
from typing import Optional

import torch

_RS_DLL_PATH = Path(__file__).resolve().parent.parent / "sm89_rust_runtime.dll"
_PTX_DLL_PATH = Path(__file__).resolve().parent.parent / "sm89_ptx_ops.dll"
_RS_LOCK = threading.Lock()
_RS_LIB: Optional[ctypes.CDLL] = None

# 原子统计槽 ID（与 Rust sm89_rs_stat_* 对应）
STAT_ATTN_PTX = 0
STAT_ATTN_FALLBACK = 1
STAT_ATTN_OUTLIER = 2
STAT_FP8_GEMM = 3
STAT_INT8_GEMM = 4
STAT_WEIGHT_CACHE = 5
STAT_ADALN = 6
STAT_RMSNORM_ROPE = 7
STAT_GATED_RES = 8
STAT_SWIGLU = 9
STAT_PREFETCH_BLOCKS = 10
STAT_PREFETCH_LOOKAHEAD = 11
STAT_CUDA_GRAPH_HITS = 12
STAT_VAE_RMSNORM_SILU = 13
STAT_VAE_CONV2D_NHWC = 14
STAT_VAE_DUPUP_ADD = 15
STAT_VAE_PINNED_D2H = 16
STAT_CONVROT_GEMM = 17
STAT_SPLIT_KV_ATTN = 18
STAT_VAE_CONV3X3_PTX = 19
STAT_FILE_PREFETCH = 20


# 线程安全：通过 _RS_LOCK 保证单次加载与 C ABI 原型绑定
def get_rust_lib() -> ctypes.CDLL:
    global _RS_LIB
    if _RS_LIB is not None:
        return _RS_LIB
    with _RS_LOCK:
        if _RS_LIB is not None:
            return _RS_LIB
        if not _RS_DLL_PATH.exists():
            raise FileNotFoundError(f"未找到 Rust 运行时库 {_RS_DLL_PATH}，请先运行 build.py")
        lib = ctypes.CDLL(str(_RS_DLL_PATH))

        c_vp = ctypes.c_void_p
        c_i32 = ctypes.c_int32
        c_u32 = ctypes.c_uint32
        c_u64 = ctypes.c_uint64
        c_sz = ctypes.c_size_t

        lib.sm89_rs_init.argtypes = []
        lib.sm89_rs_init.restype = c_i32

        lib.sm89_rs_bind_ptx_dll.argtypes = [ctypes.c_char_p, c_sz]
        lib.sm89_rs_bind_ptx_dll.restype = c_i32

        lib.sm89_rs_release_buffers.argtypes = []
        lib.sm89_rs_release_buffers.restype = c_i32

        lib.sm89_rs_d2h_copy_pinned.argtypes = [c_vp, c_vp, c_sz, c_u64]
        lib.sm89_rs_d2h_copy_pinned.restype = c_i32

        lib.sm89_rs_h2d_copy_pinned.argtypes = [c_vp, c_vp, c_sz, c_u64]
        lib.sm89_rs_h2d_copy_pinned.restype = c_i32

        lib.sm89_rs_stream_wait_stream.argtypes = [c_u64, c_u64, c_u32]
        lib.sm89_rs_stream_wait_stream.restype = c_i32

        lib.sm89_rs_event_record.argtypes = [c_u32, c_u64]
        lib.sm89_rs_event_record.restype = c_i32

        lib.sm89_rs_stream_wait_event.argtypes = [c_u64, c_u32]
        lib.sm89_rs_stream_wait_event.restype = c_i32

        lib.sm89_rs_stream_is_idle.argtypes = [c_u64]
        lib.sm89_rs_stream_is_idle.restype = c_i32

        lib.sm89_rs_set_config.argtypes = [c_i32, c_i32, c_i32, c_i32, c_i32]
        lib.sm89_rs_set_config.restype = None

        lib.sm89_rs_get_enabled.argtypes = []
        lib.sm89_rs_get_enabled.restype = c_i32
        lib.sm89_rs_get_attn_mode.argtypes = []
        lib.sm89_rs_get_attn_mode.restype = c_i32
        lib.sm89_rs_get_attn_min_seq.argtypes = []
        lib.sm89_rs_get_attn_min_seq.restype = c_i32
        lib.sm89_rs_get_vae_fast.argtypes = []
        lib.sm89_rs_get_vae_fast.restype = c_i32
        lib.sm89_rs_get_prefetch_lookahead.argtypes = []
        lib.sm89_rs_get_prefetch_lookahead.restype = c_i32

        lib.sm89_rs_outlier_get.argtypes = [c_u64]
        lib.sm89_rs_outlier_get.restype = c_i32
        lib.sm89_rs_outlier_set.argtypes = [c_u64, c_i32]
        lib.sm89_rs_outlier_set.restype = c_i32
        lib.sm89_rs_outlier_clear.argtypes = []
        lib.sm89_rs_outlier_clear.restype = c_i32

        lib.sm89_rs_stat_inc.argtypes = [c_u32, c_u64]
        lib.sm89_rs_stat_inc.restype = None
        lib.sm89_rs_stat_get.argtypes = [c_u32]
        lib.sm89_rs_stat_get.restype = c_u64
        lib.sm89_rs_stat_reset.argtypes = []
        lib.sm89_rs_stat_reset.restype = None

        lib.sm89_rs_mem_get_info.argtypes = [ctypes.POINTER(c_u64), ctypes.POINTER(c_u64)]
        lib.sm89_rs_mem_get_info.restype = c_i32

        lib.sm89_rs_vae_postprocess_and_d2h.argtypes = [
            c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_rs_vae_postprocess_and_d2h.restype = c_i32

        lib.sm89_rs_vae_unpatchify_postprocess_and_d2h.argtypes = [
            c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_rs_vae_unpatchify_postprocess_and_d2h.restype = c_i32

        lib.sm89_rs_prefetch_file_pages.argtypes = [ctypes.c_char_p, c_sz, c_i32]
        lib.sm89_rs_prefetch_file_pages.restype = c_i32

        lib.sm89_rs_mflash_init.argtypes = [c_u32, c_u32]
        lib.sm89_rs_mflash_init.restype = c_i32

        lib.sm89_rs_mflash_register_file.argtypes = [ctypes.c_char_p, c_sz]
        lib.sm89_rs_mflash_register_file.restype = c_i32

        lib.sm89_rs_mflash_prefetch_batch.argtypes = [
            c_i32, ctypes.POINTER(c_u64), ctypes.POINTER(c_u64), c_u32,
        ]
        lib.sm89_rs_mflash_prefetch_batch.restype = c_i32

        lib.sm89_rs_mflash_read_to_host_and_device.argtypes = [
            c_i32, c_u64, c_u64, c_vp, c_vp, c_u64,
        ]
        lib.sm89_rs_mflash_read_to_host_and_device.restype = c_i32

        lib.sm89_rs_mflash_stats.argtypes = [
            ctypes.POINTER(c_u64), ctypes.POINTER(c_u64), ctypes.POINTER(c_u64),
            ctypes.POINTER(c_u64), ctypes.POINTER(c_u64),
        ]
        lib.sm89_rs_mflash_stats.restype = c_i32

        lib.sm89_rs_mflash_reset_stats.argtypes = []
        lib.sm89_rs_mflash_reset_stats.restype = c_i32

        lib.sm89_rs_mflash_shutdown.argtypes = []
        lib.sm89_rs_mflash_shutdown.restype = c_i32

        rc = lib.sm89_rs_init()
        if rc != 0:
            raise RuntimeError(f"sm89_rust_runtime 初始化 cudart 失败，错误码={rc}")
        if _PTX_DLL_PATH.exists():
            p_bytes = str(_PTX_DLL_PATH).encode("utf-8")
            rc_bind = lib.sm89_rs_bind_ptx_dll(p_bytes, len(p_bytes))
            if rc_bind != 0:
                raise RuntimeError(f"sm89_rust_runtime 绑定 sm89_ptx_ops.dll 失败，错误码={rc_bind}")

        _RS_LIB = lib
        sync_config_from_env()
        return _RS_LIB


def sync_config_from_env() -> None:
    lib = get_rust_lib()
    enabled = 0 if os.environ.get("SM89_PTX_ENGINE", "1").strip().lower() in ("0", "false", "off", "no") else 1
    attn_mode = int(os.environ.get("SM89_PTX_ATTN_MODE", "1"))
    attn_min_seq = int(os.environ.get("SM89_PTX_ATTN_MIN_SEQ", "256"))
    vae_fast = 0 if os.environ.get("SM89_PTX_VAE_FAST", "1").strip().lower() in ("0", "false", "off", "no") else 1
    lookahead = int(os.environ.get("SM89_PTX_PREFETCH_LOOKAHEAD", "1"))
    lib.sm89_rs_set_config(enabled, attn_mode, attn_min_seq, vae_fast, lookahead)


def d2h_copy_pinned(dst_cpu: torch.Tensor, src_cuda: torch.Tensor) -> None:
    if not dst_cpu.is_contiguous():
        raise ValueError("dst_cpu 必须为连续内存张量")
    src_c = src_cuda.contiguous()
    nbytes = src_c.numel() * src_c.element_size()
    stream_h = int(torch.cuda.current_stream(src_c.device).cuda_stream)
    rc = get_rust_lib().sm89_rs_d2h_copy_pinned(dst_cpu.data_ptr(), src_c.data_ptr(), nbytes, stream_h)
    if rc != 0:
        raise RuntimeError(f"sm89_rs_d2h_copy_pinned 失败，错误码={rc}")


def stream_wait_stream(dst_stream: torch.cuda.Stream, src_stream: torch.cuda.Stream, slot_idx: int) -> None:
    rc = get_rust_lib().sm89_rs_stream_wait_stream(
        int(dst_stream.cuda_stream), int(src_stream.cuda_stream), int(slot_idx) & 63
    )
    if rc != 0:
        raise RuntimeError(f"sm89_rs_stream_wait_stream 失败，错误码={rc}")


def vae_postprocess_and_d2h(
    src_cuda: torch.Tensor,
    tmp_f32_cuda: torch.Tensor,
    dst_cpu_f32: torch.Tensor,
    in_nhwc: bool,
    dtype_code: int,
) -> None:
    b, c, h, w = src_cuda.shape
    stream_h = int(torch.cuda.current_stream(src_cuda.device).cuda_stream)
    rc = get_rust_lib().sm89_rs_vae_postprocess_and_d2h(
        src_cuda.data_ptr(),
        tmp_f32_cuda.data_ptr(),
        dst_cpu_f32.data_ptr(),
        b, c, h, w,
        1 if in_nhwc else 0,
        dtype_code,
        stream_h,
    )
    if rc != 0:
        raise RuntimeError(f"sm89_rs_vae_postprocess_and_d2h 失败，错误码={rc}")



def vae_unpatchify_postprocess_and_d2h(
    src_nhwc_cuda: torch.Tensor,
    tmp_f32_cuda: torch.Tensor,
    dst_cpu_f32: torch.Tensor,
    patch_size: int,
    dtype_code: int,
) -> None:
    b, cp2, h_in, w_in = src_nhwc_cuda.shape
    c_out = cp2 // (patch_size * patch_size)
    stream_h = int(torch.cuda.current_stream(src_nhwc_cuda.device).cuda_stream)
    rc = get_rust_lib().sm89_rs_vae_unpatchify_postprocess_and_d2h(
        src_nhwc_cuda.data_ptr(),
        tmp_f32_cuda.data_ptr(),
        dst_cpu_f32.data_ptr(),
        b, c_out, h_in, w_in, int(patch_size), dtype_code, stream_h,
    )
    if rc != 0:
        raise RuntimeError(f"sm89_rs_vae_unpatchify_postprocess_and_d2h 失败，错误码={rc}")


def prefetch_file_pages(path: str, num_threads: int = 8) -> int:
    p_bytes = str(path).encode("utf-8")
    return int(get_rust_lib().sm89_rs_prefetch_file_pages(p_bytes, len(p_bytes), int(num_threads)))

def mem_get_info_fast() -> tuple[int, int]:
    free_b = ctypes.c_uint64(0)
    total_b = ctypes.c_uint64(0)
    rc = get_rust_lib().sm89_rs_mem_get_info(ctypes.byref(free_b), ctypes.byref(total_b))
    if rc != 0:
        raise RuntimeError(f"sm89_rs_mem_get_info 失败，错误码={rc}")
    return int(free_b.value), int(total_b.value)


def release_rust_buffers() -> None:
    if _RS_LIB is not None:
        _RS_LIB.sm89_rs_release_buffers()


def mflash_init(pool_mb: int = 512, num_workers: int = 8) -> int:
    return int(get_rust_lib().sm89_rs_mflash_init(int(pool_mb), int(num_workers)))


def mflash_register_file(path: str) -> int:
    p_bytes = str(path).encode("utf-8")
    return int(get_rust_lib().sm89_rs_mflash_register_file(p_bytes, len(p_bytes)))


def mflash_prefetch_batch(file_id: int, offsets: list[int], sizes: list[int]) -> int:
    n = len(offsets)
    if n == 0:
        return 0
    arr_off = (ctypes.c_uint64 * n)(*offsets)
    arr_sz = (ctypes.c_uint64 * n)(*sizes)
    return int(get_rust_lib().sm89_rs_mflash_prefetch_batch(int(file_id), arr_off, arr_sz, n))


def mflash_read_to_host_and_device(
    file_id: int,
    offset: int,
    size: int,
    dst_host_ptr: int,
    dst_gpu_ptr: int,
    stream_handle: int,
) -> int:
    return int(
        get_rust_lib().sm89_rs_mflash_read_to_host_and_device(
            int(file_id), int(offset), int(size),
            ctypes.c_void_p(int(dst_host_ptr)) if dst_host_ptr else None,
            ctypes.c_void_p(int(dst_gpu_ptr)) if dst_gpu_ptr else None,
            int(stream_handle),
        )
    )


def mflash_get_stats() -> dict[str, int]:
    hits = ctypes.c_uint64(0)
    misses = ctypes.c_uint64(0)
    prefetched = ctypes.c_uint64(0)
    bytes_disk = ctypes.c_uint64(0)
    bytes_h2d = ctypes.c_uint64(0)
    get_rust_lib().sm89_rs_mflash_stats(
        ctypes.byref(hits), ctypes.byref(misses), ctypes.byref(prefetched),
        ctypes.byref(bytes_disk), ctypes.byref(bytes_h2d),
    )
    return {
        "mflash_hits": int(hits.value),
        "mflash_misses": int(misses.value),
        "mflash_prefetched": int(prefetched.value),
        "mflash_disk_mb": int(bytes_disk.value // (1024 * 1024)),
        "mflash_h2d_mb": int(bytes_h2d.value // (1024 * 1024)),
    }


def mflash_reset_stats() -> None:
    get_rust_lib().sm89_rs_mflash_reset_stats()

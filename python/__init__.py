import ctypes
import math
import sys
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

_DLL_PATH = Path(__file__).resolve().parent.parent / "sm89_ptx_ops.dll"
_LIB_LOCK = threading.Lock()
_LIB: Optional[ctypes.CDLL] = None
_WS_CACHE: dict[int, torch.Tensor] = {}

DTYPE_FP16 = 0
DTYPE_BF16 = 1


def _pause_malloc_graph_ctx():
    mp = sys.modules.get("comfy.model_prefetch")
    if mp is not None and hasattr(mp, "pause_malloc_graph"):
        return mp.pause_malloc_graph()
    return nullcontext()


def _dtype_to_code(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return DTYPE_FP16
    if dtype == torch.bfloat16:
        return DTYPE_BF16
    raise ValueError(f"仅支持 float16 / bfloat16，收到 {dtype}")


def _check_rc(rc: int, op_name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"sm89_ptx_ops::{op_name} 执行失败，错误码={rc}")


# 线程安全：通过 _LIB_LOCK 保护首次加载与函数原型绑定
def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        if not _DLL_PATH.exists():
            raise FileNotFoundError(f"未找到编译产物 {_DLL_PATH}，请先运行 build.py")
        lib = ctypes.CDLL(str(_DLL_PATH))

        c_vp = ctypes.c_void_p
        c_i32 = ctypes.c_int32
        c_i64 = ctypes.c_int64
        c_u64 = ctypes.c_uint64
        c_f32 = ctypes.c_float

        lib.sm89_sage2pp_workspace_bytes.argtypes = [c_i32, c_i32, c_i32, c_i32, c_i32, c_i32]
        lib.sm89_sage2pp_workspace_bytes.restype = c_i64

        lib.sm89_sage2pp_attn_forward.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_i64,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
            c_f32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_sage2pp_attn_forward.restype = c_i32
        lib.sm89_sage2pp_attention_split_kv.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i64,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
            c_f32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_sage2pp_attention_split_kv.restype = c_i32

        lib.sm89_quantize_rowwise_int8.argtypes = [c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_u64]
        lib.sm89_quantize_rowwise_int8.restype = c_i32

        lib.sm89_int8_w8a8_gemm.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_int8_w8a8_gemm.restype = c_i32

        lib.sm89_quantize_rowwise_fp8.argtypes = [c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_u64]
        lib.sm89_quantize_rowwise_fp8.restype = c_i32

        lib.sm89_fp8_w8a8_gemm.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_fp8_w8a8_gemm.restype = c_i32

        lib.sm89_fp8_w8a16_gemm.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_fp8_w8a16_gemm.restype = c_i32

        lib.sm89_fp8_to_int8_per_channel.argtypes = [
            c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_fp8_to_int8_per_channel.restype = c_i32

        lib.sm89_fp8w_int8_w8a8_linear.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i64,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_fp8w_int8_w8a8_linear.restype = c_i32
        lib.sm89_quantize_rowwise_convrot256_int8.argtypes = [
            c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_quantize_rowwise_convrot256_int8.restype = c_i32

        lib.sm89_fused_adaln_convrot256_int8.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_f32, c_i32, c_u64,
        ]
        lib.sm89_fused_adaln_convrot256_int8.restype = c_i32

        lib.sm89_int8_w8a8_gemm_residual.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_int8_w8a8_gemm_residual.restype = c_i32

        lib.sm89_fused_adaln.argtypes = [
            c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_f32, c_i32, c_u64,
        ]
        lib.sm89_fused_adaln.restype = c_i32

        lib.sm89_fused_rmsnorm_rope.argtypes = [
            c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_f32, c_i32, c_u64,
        ]
        lib.sm89_fused_rmsnorm_rope.restype = c_i32

        lib.sm89_fused_qk_rmsnorm_rope.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_f32, c_i32, c_u64,
        ]
        lib.sm89_fused_qk_rmsnorm_rope.restype = c_i32
        lib.sm89_fused_gated_residual.argtypes = [
            c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_fused_gated_residual.restype = c_i32

        lib.sm89_fused_swiglu.argtypes = [c_vp, c_vp, c_i32, c_i32, c_i32, c_u64]
        lib.sm89_fused_swiglu.restype = c_i32

        lib.sm89_fused_swiglu_quant_int8.argtypes = [c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_u64]
        lib.sm89_fused_swiglu_quant_int8.restype = c_i32

        lib.sm89_fused_adaln_quant_int8.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_f32, c_i32, c_u64,
        ]
        lib.sm89_fused_adaln_quant_int8.restype = c_i32

        lib.sm89_configure_l2_persist.argtypes = [c_i32]
        lib.sm89_configure_l2_persist.restype = c_i32

        lib.sm89_vae_rmsnorm_silu.argtypes = [
            c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_f32, c_i32, c_u64,
        ]
        lib.sm89_vae_rmsnorm_silu.restype = c_i32

        lib.sm89_vae_unpatchify_postprocess_nhwc_f32.argtypes = [
            c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_vae_unpatchify_postprocess_nhwc_f32.restype = c_i32

        lib.sm89_vae_conv3x3_nhwc.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_vae_conv3x3_nhwc.restype = c_i32
        lib.sm89_vae_groupnorm_silu_nhwc.argtypes = [
            c_vp, c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_f32, c_i32, c_u64,
        ]
        lib.sm89_vae_groupnorm_silu_nhwc.restype = c_i32

        lib.sm89_vae_dupup2d_add.argtypes = [
            c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_vae_dupup2d_add.restype = c_i32

        lib.sm89_vae_postprocess_to_nhwc_f32.argtypes = [
            c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_u64,
        ]
        lib.sm89_vae_postprocess_to_nhwc_f32.restype = c_i32

        _LIB = lib
        return _LIB


# 线程安全：按设备索引复用持久化 GPU 工作缓冲区（兼容 ComfyUI malloc_graph / CUDA Graph）
def _get_workspace(device: torch.device, need_bytes: int) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with _LIB_LOCK:
        buf = _WS_CACHE.get(dev_idx)
        if buf is None or buf.numel() < need_bytes:
            # 4 MiB 粒度对齐并向上留 25% 余量，避免采样中途反复扩充破坏 malloc_graph
            raw = max(need_bytes, int(need_bytes * 1.25))
            alloc_bytes = (raw + (4 * 1024 * 1024 - 1)) & ~(4 * 1024 * 1024 - 1)
            with _pause_malloc_graph_ctx():
                buf = torch.empty((alloc_bytes,), dtype=torch.uint8, device=device)
            _WS_CACHE[dev_idx] = buf
        return buf

def clear_workspace_cache() -> None:
    with _LIB_LOCK:
        _WS_CACHE.clear()
        _ADALN_BUFS.clear()


def _stream_handle(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def sage2pp_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: Optional[float] = None,
    mode: int = 0,
    layout_nhd: bool = False,
) -> torch.Tensor:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"期望 4D 张量，收到 q={q.shape}, k={k.shape}, v={v.shape}")
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if layout_nhd:
        b, nq, h, d = q.shape
        _, nk, h_kv, dk = k.shape
    else:
        b, h, nq, d = q.shape
        _, h_kv, nk, dk = k.shape
    if dk != d or v.shape != k.shape:
        raise ValueError(f"Q/K/V 维度不匹配: q={q.shape}, k={k.shape}, v={v.shape}")

    lib = get_lib()
    ws_bytes = lib.sm89_sage2pp_workspace_bytes(b, h, h_kv, nq, nk, d)
    if ws_bytes <= 0:
        raise RuntimeError(f"无效的 workspace 大小计算: {ws_bytes} (D={d})")

    ws = _get_workspace(q.device, int(ws_bytes))
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    scale_val = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(d))
    mode_flags = (int(mode) & 1) | (2 if layout_nhd else 0)
    rc = lib.sm89_sage2pp_attn_forward(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        out.data_ptr(),
        ws.data_ptr(),
        int(ws.numel()),
        b,
        h,
        h_kv,
        nq,
        nk,
        d,
        scale_val,
        _dtype_to_code(q.dtype),
        mode_flags,
        _stream_handle(q.device),
    )
    _check_rc(rc, "sm89_sage2pp_attn_forward")
    return out


def quantize_rowwise_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    k = x_c.shape[-1]
    m = x_c.numel() // k
    x_q = torch.empty((m, k), dtype=torch.int8, device=x_c.device)
    x_scale = torch.empty((m,), dtype=torch.float32, device=x_c.device)
    rc = get_lib().sm89_quantize_rowwise_int8(
        x_c.data_ptr(), x_q.data_ptr(), x_scale.data_ptr(),
        m, k, _dtype_to_code(x_c.dtype), _stream_handle(x_c.device),
    )
    _check_rc(rc, "sm89_quantize_rowwise_int8")
    return x_q, x_scale


def int8_w8a8_gemm_prequant(
    x_q: torch.Tensor,
    w_int8: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    x_q = x_q.contiguous()
    w_int8 = w_int8.contiguous()
    x_scale = x_scale.contiguous()
    w_scale = w_scale.to(dtype=torch.float32, device=x_q.device).contiguous()
    m, k = x_q.shape
    n, wk = w_int8.shape
    if wk != k:
        raise ValueError(f"K 维不匹配: x_q={x_q.shape}, w_int8={w_int8.shape}")
    per_ch = 1 if w_scale.numel() == n else 0
    if per_ch == 0 and w_scale.numel() != 1:
        raise ValueError(f"不支持的 w_scale 长度: {w_scale.numel()} vs N={n}")
    bias_ptr = 0
    if bias is not None:
        bias = bias.to(dtype=out_dtype, device=x_q.device).contiguous()
        bias_ptr = bias.data_ptr()
    out = torch.empty((m, n), dtype=out_dtype, device=x_q.device)
    rc = get_lib().sm89_int8_w8a8_gemm(
        x_q.data_ptr(), w_int8.data_ptr(), x_scale.data_ptr(), w_scale.data_ptr(),
        bias_ptr, out.data_ptr(), m, n, k, per_ch, _dtype_to_code(out_dtype),
        _stream_handle(x_q.device),
    )
    _check_rc(rc, "sm89_int8_w8a8_gemm")
    return out


def int8_w8a8_linear(
    x: torch.Tensor,
    w_int8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    orig_shape = x.shape
    x_q, x_scale = quantize_rowwise_int8(x)
    out = int8_w8a8_gemm_prequant(x_q, w_int8, x_scale, w_scale, bias=bias, out_dtype=x.dtype)
    return out.reshape(*orig_shape[:-1], w_int8.shape[0])


def quantize_rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    k = x_c.shape[-1]
    m = x_c.numel() // k
    x_fp8 = torch.empty((m, k), dtype=torch.uint8, device=x_c.device)
    x_scale = torch.empty((m,), dtype=torch.float32, device=x_c.device)
    rc = get_lib().sm89_quantize_rowwise_fp8(
        x_c.data_ptr(), x_fp8.data_ptr(), x_scale.data_ptr(),
        m, k, _dtype_to_code(x_c.dtype), _stream_handle(x_c.device),
    )
    _check_rc(rc, "sm89_quantize_rowwise_fp8")
    return x_fp8, x_scale


def fp8_w8a8_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    orig_shape = x.shape
    x_fp8, x_scale = quantize_rowwise_fp8(x)
    w_u8 = w_fp8.view(torch.uint8)
    if not w_u8.is_contiguous():
        w_u8 = w_u8.contiguous()
    if w_scale.dtype != torch.float32 or w_scale.device != x.device or not w_scale.is_contiguous():
        w_scale = w_scale.to(dtype=torch.float32, device=x.device).contiguous()
    m, k = x_fp8.shape
    n, wk = w_u8.shape
    if wk != k:
        raise ValueError(f"K 维不匹配: x={x_fp8.shape}, w={w_u8.shape}")
    per_ch = 1 if w_scale.numel() == n else 0
    bias_ptr = 0
    if bias is not None:
        if bias.dtype != x.dtype or bias.device != x.device or not bias.is_contiguous():
            bias = bias.to(dtype=x.dtype, device=x.device).contiguous()
        bias_ptr = bias.data_ptr()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    rc = get_lib().sm89_fp8_w8a8_gemm(
        x_fp8.data_ptr(), w_u8.data_ptr(), x_scale.data_ptr(), w_scale.data_ptr(),
        bias_ptr, out.data_ptr(), m, n, k, per_ch, _dtype_to_code(x.dtype),
        _stream_handle(x.device),
    )
    _check_rc(rc, "sm89_fp8_w8a8_gemm")
    return out.reshape(*orig_shape[:-1], n)


def fp8_w8a16_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    orig_shape = x.shape
    x_c = x.contiguous()
    k = orig_shape[-1]
    m = x_c.numel() // k
    w_u8 = w_fp8.view(torch.uint8).contiguous()
    w_scale = w_scale.to(dtype=torch.float32, device=x.device).contiguous()
    n, wk = w_u8.shape
    if wk != k:
        raise ValueError(f"K 维不匹配: x={orig_shape}, w={w_u8.shape}")
    per_ch = 1 if w_scale.numel() == n else 0
    bias_ptr = 0
    if bias is not None:
        bias = bias.to(dtype=x.dtype, device=x.device).contiguous()
        bias_ptr = bias.data_ptr()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    rc = get_lib().sm89_fp8_w8a16_gemm(
        x_c.data_ptr(), w_u8.data_ptr(), w_scale.data_ptr(), bias_ptr, out.data_ptr(),
        m, n, k, per_ch, _dtype_to_code(x.dtype), _stream_handle(x.device),
    )
    _check_rc(rc, "sm89_fp8_w8a16_gemm")
    return out.reshape(*orig_shape[:-1], n)


def fp8w_int8_w8a8_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    orig_shape = x.shape
    x_c = x.contiguous()
    k = orig_shape[-1]
    m = x_c.numel() // k
    w_u8 = w_fp8.view(torch.uint8)
    if not w_u8.is_contiguous():
        w_u8 = w_u8.contiguous()
    n, wk = w_u8.shape
    if wk != k:
        raise ValueError(f"K 维不匹配: x={orig_shape}, w={w_u8.shape}")
    w_scale_ptr = 0
    per_ch = 0
    if w_scale is not None:
        if w_scale.dtype != torch.float32 or w_scale.device != x_c.device or not w_scale.is_contiguous():
            w_scale = w_scale.to(dtype=torch.float32, device=x_c.device).contiguous()
        w_scale_ptr = w_scale.data_ptr()
        per_ch = 1 if w_scale.numel() == n else 0
    bias_ptr = 0
    if bias is not None:
        if bias.dtype != x_c.dtype or bias.device != x_c.device or not bias.is_contiguous():
            bias = bias.to(dtype=x_c.dtype, device=x_c.device).contiguous()
        bias_ptr = bias.data_ptr()
    align256 = lambda sz: (sz + 255) & ~255
    need_bytes = align256(m * k) + align256(m * 4) + align256(n * k) + align256(n * 4)
    ws = _get_workspace(x_c.device, need_bytes)
    out = torch.empty((m, n), dtype=x_c.dtype, device=x_c.device)
    rc = get_lib().sm89_fp8w_int8_w8a8_linear(
        x_c.data_ptr(),
        w_u8.data_ptr(),
        w_scale_ptr,
        bias_ptr,
        out.data_ptr(),
        ws.data_ptr(),
        int(ws.numel()),
        m,
        n,
        k,
        per_ch,
        _dtype_to_code(x_c.dtype),
        _stream_handle(x_c.device),
    )
    _check_rc(rc, "sm89_fp8w_int8_w8a8_linear")
    return out.reshape(*orig_shape[:-1], n)


def fused_adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    x_c = x.contiguous()
    b, n, d = x_c.shape
    sc = scale
    if sc.dtype != x_c.dtype or sc.device != x_c.device or not sc.is_contiguous():
        sc = sc.to(dtype=x_c.dtype, device=x_c.device).contiguous()
    broadcast_seq = 1 if (sc.ndim == 2 or sc.shape[1] == 1) else 0
    sh_ptr = 0
    if shift is not None:
        sh = shift
        if sh.dtype != x_c.dtype or sh.device != x_c.device or not sh.is_contiguous():
            sh = sh.to(dtype=x_c.dtype, device=x_c.device).contiguous()
        sh_ptr = sh.data_ptr()
    if out is None:
        out = torch.empty(x_c.shape, dtype=x_c.dtype, device=x_c.device)
    rc = get_lib().sm89_fused_adaln(
        x_c.data_ptr(), sc.data_ptr(), sh_ptr, out.data_ptr(),
        b, n, d, broadcast_seq, float(eps), _dtype_to_code(x_c.dtype),
        _stream_handle(x_c.device),
    )
    _check_rc(rc, "sm89_fused_adaln")
    return out


_ADALN_BUFS: Dict[Tuple[int, torch.dtype, Tuple[int, ...]], torch.Tensor] = {}


def fused_adaln_cached(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    dev_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    key = (dev_idx, x.dtype, tuple(x.shape))
    buf = _ADALN_BUFS.get(key)
    if buf is None:
        buf = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        _ADALN_BUFS[key] = buf
    return fused_adaln(x, scale, shift, eps=eps, out=buf)


def fused_rmsnorm_rope(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    freqs_cis: torch.Tensor,
    eps: float = 1e-6,
    layout_hnd: bool = False,
) -> torch.Tensor:
    x_c = x.contiguous()
    if layout_hnd:
        b, h, n, d = x_c.shape
    else:
        b, n, h, d = x_c.shape
    pe = freqs_cis
    if pe.ndim == 6:
        if pe.shape[1] == 1:
            pe = pe[:, 0]
        elif pe.shape[2] == 1:
            pe = pe[:, :, 0]
    if pe.shape[1] > n:
        pe = pe[:, :n]
    if pe.shape[0] == 1 and b > 1:
        pe = pe.expand(b, -1, -1, -1, -1)
    pe = pe.to(dtype=torch.float32, device=x_c.device).contiguous()

    w_ptr = 0
    if weight is not None:
        w = weight.to(dtype=x_c.dtype, device=x_c.device).contiguous()
        w_ptr = w.data_ptr()
    out = torch.empty(x_c.shape, dtype=x_c.dtype, device=x_c.device)
    rc = get_lib().sm89_fused_rmsnorm_rope(
        x_c.data_ptr(), w_ptr, pe.data_ptr(), out.data_ptr(),
        b, h, n, d, 1 if layout_hnd else 0, float(eps),
        _dtype_to_code(x_c.dtype), _stream_handle(x_c.device),
    )
    _check_rc(rc, "sm89_fused_rmsnorm_rope")
    return out


def fused_gated_residual(
    y: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    y_c = y.contiguous()
    x_c = x.to(dtype=y_c.dtype, device=y_c.device).contiguous()
    g_c = gate.to(dtype=y_c.dtype, device=y_c.device).contiguous()
    b, n, d = y_c.shape
    broadcast_seq = 1 if (g_c.ndim == 2 or g_c.shape[1] == 1) else 0
    out = torch.empty(y_c.shape, dtype=y_c.dtype, device=y_c.device)
    rc = get_lib().sm89_fused_gated_residual(
        y_c.data_ptr(), x_c.data_ptr(), g_c.data_ptr(), out.data_ptr(),
        b, n, d, broadcast_seq, _dtype_to_code(y_c.dtype), _stream_handle(y_c.device),
    )
    _check_rc(rc, "sm89_fused_gated_residual")
    return out


def fused_swiglu(x: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    orig_shape = x_c.shape
    two_h = orig_shape[-1]
    if two_h % 2 != 0:
        raise ValueError(f"SwiGLU 最后一维必须为偶数，收到 {two_h}")
    h = two_h // 2
    m = x_c.numel() // two_h
    out = torch.empty((*orig_shape[:-1], h), dtype=x_c.dtype, device=x_c.device)
    rc = get_lib().sm89_fused_swiglu(
        x_c.data_ptr(), out.data_ptr(), m, h,
        _dtype_to_code(x_c.dtype), _stream_handle(x_c.device),
    )
    _check_rc(rc, "sm89_fused_swiglu")
    return out
def configure_l2_persist(megabytes: int = 20) -> None:
    rc = get_lib().sm89_configure_l2_persist(int(megabytes))
    _check_rc(rc, "sm89_configure_l2_persist")


def fp8_to_int8_per_channel(
    w_fp8: torch.Tensor,
    w_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    w_u8 = w_fp8.contiguous().view(torch.uint8)
    n, k = w_u8.shape
    w_scale_ptr = 0
    per_ch = 0
    if w_scale is not None:
        if w_scale.dtype != torch.float32 or w_scale.device != w_u8.device or not w_scale.is_contiguous():
            w_scale = w_scale.to(dtype=torch.float32, device=w_u8.device).contiguous()
        w_scale_ptr = w_scale.data_ptr()
        per_ch = 1 if w_scale.numel() == n else 0
    w_int8 = torch.empty((n, k), dtype=torch.int8, device=w_u8.device)
    w_out_scale = torch.empty((n,), dtype=torch.float32, device=w_u8.device)
    rc = get_lib().sm89_fp8_to_int8_per_channel(
        w_u8.data_ptr(),
        w_int8.data_ptr(),
        w_out_scale.data_ptr(),
        w_scale_ptr,
        n,
        k,
        per_ch,
        _stream_handle(w_u8.device),
    )
    _check_rc(rc, "sm89_fp8_to_int8_per_channel")
    return w_int8, w_out_scale


def fused_swiglu_quant_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    orig_shape = x_c.shape
    two_h = orig_shape[-1]
    if two_h % 2 != 0:
        raise ValueError(f"SwiGLU 最后一维必须为偶数，收到 {two_h}")
    h = two_h // 2
    m = x_c.numel() // two_h
    x_q = torch.empty((m, h), dtype=torch.int8, device=x_c.device)
    x_scale = torch.empty((m,), dtype=torch.float32, device=x_c.device)
    rc = get_lib().sm89_fused_swiglu_quant_int8(
        x_c.data_ptr(),
        x_q.data_ptr(),
        x_scale.data_ptr(),
        m,
        h,
        _dtype_to_code(x_c.dtype),
        _stream_handle(x_c.device),
    )
    _check_rc(rc, "sm89_fused_swiglu_quant_int8")
    return x_q, x_scale


def fused_adaln_quant_int8(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    b, n, d = x_c.shape
    sc = scale.to(dtype=x_c.dtype, device=x_c.device).contiguous()
    broadcast_seq = 1 if (sc.ndim == 2 or sc.shape[1] == 1) else 0
    sh_ptr = 0
    if shift is not None:
        sh = shift.to(dtype=x_c.dtype, device=x_c.device).contiguous()
        sh_ptr = sh.data_ptr()
    m = b * n
    out_q = torch.empty((m, d), dtype=torch.int8, device=x_c.device)
    out_scale = torch.empty((m,), dtype=torch.float32, device=x_c.device)
    rc = get_lib().sm89_fused_adaln_quant_int8(
        x_c.data_ptr(),
        sc.data_ptr(),
        sh_ptr,
        out_q.data_ptr(),
        out_scale.data_ptr(),
        b,
        n,
        d,
        broadcast_seq,
        float(eps),
        _dtype_to_code(x_c.dtype),
        _stream_handle(x_c.device),
    )
    _check_rc(rc, "sm89_fused_adaln_quant_int8")
    return out_q, out_scale


def fused_swiglu_int8_linear(
    x: torch.Tensor,
    w_int8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    orig_shape = x.shape
    x_q, x_scale = fused_swiglu_quant_int8(x)
    out = int8_w8a8_gemm_prequant(x_q, w_int8, x_scale, w_scale, bias=bias, out_dtype=x.dtype)
    return out.reshape(*orig_shape[:-1], w_int8.shape[0])


def vae_rmsnorm_silu(
    x: torch.Tensor,
    gamma: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    apply_silu: bool = True,
    eps: float = 1e-12,
) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"vae_rmsnorm_silu 仅支持 4D 张量，收到 {x.shape}")
    nhwc = x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous()
    if nhwc:
        x_c = x
        out = torch.empty(x_c.shape, dtype=x_c.dtype, device=x_c.device, memory_format=torch.channels_last)
    elif x.is_contiguous():
        x_c = x
        out = torch.empty(x_c.shape, dtype=x_c.dtype, device=x_c.device)
    else:
        x_c = x.contiguous(memory_format=torch.channels_last)
        nhwc = True
        out = torch.empty(x_c.shape, dtype=x_c.dtype, device=x_c.device, memory_format=torch.channels_last)
    b, c, h, w = x_c.shape
    g_ptr = 0
    if gamma is not None:
        g_c = gamma if (gamma.dtype == x_c.dtype and gamma.device == x_c.device and gamma.is_contiguous()) else gamma.to(dtype=x_c.dtype, device=x_c.device).contiguous()
        g_ptr = g_c.data_ptr()
    b_ptr = 0
    if bias is not None:
        b_c = bias if (bias.dtype == x_c.dtype and bias.device == x_c.device and bias.is_contiguous()) else bias.to(dtype=x_c.dtype, device=x_c.device).contiguous()
        b_ptr = b_c.data_ptr()
    rc = get_lib().sm89_vae_rmsnorm_silu(
        x_c.data_ptr(), g_ptr, b_ptr, out.data_ptr(),
        b, c, h, w, 1 if nhwc else 0, 1 if apply_silu else 0, float(eps),
        _dtype_to_code(x_c.dtype), _stream_handle(x_c.device),
    )
    _check_rc(rc, "sm89_vae_rmsnorm_silu")
    return out


def vae_groupnorm_silu_nhwc(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    num_groups: int = 32,
    apply_silu: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    x_c = x if x.is_contiguous(memory_format=torch.channels_last) else x.contiguous(memory_format=torch.channels_last)
    b, c, h, w = x_c.shape
    out = torch.empty(x_c.shape, dtype=x_c.dtype, device=x_c.device, memory_format=torch.channels_last)
    w_ptr = 0
    if weight is not None:
        w_c = weight if (weight.dtype == x_c.dtype and weight.device == x_c.device and weight.is_contiguous()) else weight.to(dtype=x_c.dtype, device=x_c.device).contiguous()
        w_ptr = w_c.data_ptr()
    b_ptr = 0
    if bias is not None:
        b_c = bias if (bias.dtype == x_c.dtype and bias.device == x_c.device and bias.is_contiguous()) else bias.to(dtype=x_c.dtype, device=x_c.device).contiguous()
        b_ptr = b_c.data_ptr()
    rc = get_lib().sm89_vae_groupnorm_silu_nhwc(
        x_c.data_ptr(), w_ptr, b_ptr, out.data_ptr(),
        b, c, h, w, int(num_groups), 1 if apply_silu else 0, float(eps),
        _dtype_to_code(x_c.dtype), _stream_handle(x_c.device),
    )
    _check_rc(rc, "sm89_vae_groupnorm_silu_nhwc")
    return out


def vae_dupup2d_add(
    src: torch.Tensor,
    dst: torch.Tensor,
    c_out: int,
    factor_t: int,
    factor_s: int,
    first_chunk: bool = True,
) -> torch.Tensor:
    dst_nhwc = dst.is_contiguous(memory_format=torch.channels_last) and not dst.is_contiguous()
    if dst_nhwc:
        src_c = src if src.is_contiguous(memory_format=torch.channels_last) else src.contiguous(memory_format=torch.channels_last)
    else:
        src_c = src.contiguous()
        if not dst.is_contiguous():
            raise ValueError("vae_dupup2d_add 目标张量 dst 必须为连续 NCHW 或 NHWC")
    b, c_in, h_in, w_in = src_c.shape
    rc = get_lib().sm89_vae_dupup2d_add(
        src_c.data_ptr(), dst.data_ptr(),
        b, c_in, h_in, w_in, int(c_out), int(factor_t), int(factor_s),
        1 if first_chunk else 0, 1 if dst_nhwc else 0,
        _dtype_to_code(src_c.dtype), _stream_handle(src_c.device),
    )
    _check_rc(rc, "sm89_vae_dupup2d_add")
    return dst


def vae_postprocess_to_nhwc_f32(x: torch.Tensor) -> torch.Tensor:
    in_nhwc = x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous()
    src_c = x if (in_nhwc or x.is_contiguous()) else x.contiguous()
    b, c, h, w = src_c.shape
    out = torch.empty((b, h, w, c), dtype=torch.float32, device=src_c.device)
    rc = get_lib().sm89_vae_postprocess_to_nhwc_f32(
        src_c.data_ptr(), out.data_ptr(),
        b, c, h, w, 1 if in_nhwc else 0,
        _dtype_to_code(src_c.dtype), _stream_handle(src_c.device),
    )
    _check_rc(rc, "sm89_vae_postprocess_to_nhwc_f32")
    return out


def sage2pp_attention_split_kv(
    q: torch.Tensor,
    k_pre: Optional[torch.Tensor],
    v_pre: Optional[torch.Tensor],
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    sm_scale: Optional[float] = None,
    mode: int = 1,
    layout_nhd: bool = True,
    causal: bool = False,
) -> torch.Tensor:
    q_c = q.contiguous()
    kc_c = k_cur.contiguous()
    vc_c = v_cur.contiguous()
    if k_pre is not None and v_pre is not None and k_pre.numel() > 0:
        kp_c = k_pre.contiguous()
        vp_c = v_pre.contiguous()
        n_pre = kp_c.shape[1] if layout_nhd else kp_c.shape[2]
        kp_ptr = kp_c.data_ptr()
        vp_ptr = vp_c.data_ptr()
    else:
        kp_c = vp_c = None
        n_pre = 0
        kp_ptr = vp_ptr = 0

    if layout_nhd:
        b, nq, h, d = q_c.shape
        n_cur = kc_c.shape[1]
        h_kv = kc_c.shape[2]
    else:
        b, h, nq, d = q_c.shape
        h_kv = kc_c.shape[1]
        n_cur = kc_c.shape[2]

    nk = n_pre + n_cur
    lib = get_lib()
    ws_bytes = int(lib.sm89_sage2pp_workspace_bytes(b, h, h_kv, nq, nk, d))
    ws = _get_workspace(q_c.device, ws_bytes)
    out = torch.empty_like(q_c)
    scale_val = float(sm_scale) if sm_scale is not None else (d ** -0.5)
    mode_flag = (int(mode) & 1) | (2 if layout_nhd else 0)
    rc = lib.sm89_sage2pp_attention_split_kv(
        q_c.data_ptr(), kp_ptr, vp_ptr, kc_c.data_ptr(), vc_c.data_ptr(),
        out.data_ptr(), ws.data_ptr(), ws_bytes,
        b, h, h_kv, nq, n_pre, n_cur, d,
        scale_val, _dtype_to_code(q_c.dtype), mode_flag, 1 if causal else 0,
        _stream_handle(q_c.device),
    )
    _check_rc(rc, "sm89_sage2pp_attention_split_kv")
    return out


def quantize_rowwise_convrot256_int8(
    x: torch.Tensor,
    swiglu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, x.shape[-1]).contiguous()
    m, k_in = x_2d.shape
    k = (k_in // 2) if swiglu else k_in
    x_q = torch.empty((m, k), dtype=torch.int8, device=x_2d.device)
    x_scale = torch.empty((m,), dtype=torch.float32, device=x_2d.device)
    rc = get_lib().sm89_quantize_rowwise_convrot256_int8(
        x_2d.data_ptr(), x_q.data_ptr(), x_scale.data_ptr(),
        m, k, 1 if swiglu else 0, _dtype_to_code(x_2d.dtype), _stream_handle(x_2d.device),
    )
    _check_rc(rc, "sm89_quantize_rowwise_convrot256_int8")
    return x_q, x_scale


def fused_adaln_convrot256_int8(
    x: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    b, n, d = x_c.shape
    sc_c = scale if (scale.dtype == x_c.dtype and scale.device == x_c.device and scale.is_contiguous()) else scale.to(dtype=x_c.dtype, device=x_c.device).contiguous()
    broadcast_seq = 1 if (sc_c.ndim == 3 and sc_c.shape[1] == 1 and n > 1) else 0
    x_q = torch.empty((b * n, d), dtype=torch.int8, device=x_c.device)
    x_scale = torch.empty((b * n,), dtype=torch.float32, device=x_c.device)
    rc = get_lib().sm89_fused_adaln_convrot256_int8(
        x_c.data_ptr(), sc_c.data_ptr(), x_q.data_ptr(), x_scale.data_ptr(),
        b, n, d, broadcast_seq, float(eps), _dtype_to_code(x_c.dtype), _stream_handle(x_c.device),
    )
    _check_rc(rc, "sm89_fused_adaln_convrot256_int8")
    return x_q, x_scale


def int8_w8a8_gemm_residual(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    residual: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    gate_seq_len: int = 0,
    inplace: bool = False,
) -> torch.Tensor:
    m, k = x_q.shape
    w_c = w_q if w_q.is_contiguous() else w_q.contiguous()
    n = w_c.shape[0]
    ws_c = w_scale if (w_scale.dtype == torch.float32 and w_scale.device == x_q.device and w_scale.is_contiguous()) else w_scale.to(device=x_q.device, dtype=torch.float32).contiguous()
    w_pc = 1 if ws_c.numel() == n else 0
    b_ptr = 0
    if bias is not None:
        b_c = bias if (bias.dtype == out_dtype and bias.device == x_q.device and bias.is_contiguous()) else bias.to(device=x_q.device, dtype=out_dtype).contiguous()
        b_ptr = b_c.data_ptr()
    r_ptr = 0
    g_ptr = 0
    if residual is not None:
        r_c = residual if residual.is_contiguous() else residual.contiguous()
        r_ptr = r_c.data_ptr()
        y = r_c if (inplace and r_c.data_ptr() == residual.data_ptr()) else torch.empty((m, n), dtype=out_dtype, device=x_q.device)
        if gate is not None:
            g_c = gate if (gate.dtype == out_dtype and gate.device == x_q.device and gate.is_contiguous()) else gate.to(device=x_q.device, dtype=out_dtype).contiguous()
            g_ptr = g_c.data_ptr()
    else:
        y = torch.empty((m, n), dtype=out_dtype, device=x_q.device)
    rc = get_lib().sm89_int8_w8a8_gemm_residual(
        x_q.data_ptr(), w_c.data_ptr(), x_scale.data_ptr(), ws_c.data_ptr(),
        b_ptr, r_ptr, g_ptr, y.data_ptr(),
        m, n, k, w_pc, int(gate_seq_len), _dtype_to_code(out_dtype), _stream_handle(x_q.device),
    )
    _check_rc(rc, "sm89_int8_w8a8_gemm_residual")
    return y


def convrot256_int8_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    swiglu: bool = False,
    residual: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    gate_seq_len: int = 0,
    inplace: bool = False,
) -> torch.Tensor:
    orig_shape = x.shape
    x_q, x_scale = quantize_rowwise_convrot256_int8(x, swiglu=swiglu)
    y = int8_w8a8_gemm_residual(
        x_q, x_scale, w_q, w_scale, bias, x.dtype,
        residual=residual, gate=gate, gate_seq_len=gate_seq_len, inplace=inplace,
    )
    if inplace and residual is not None:
        return residual
    return y.reshape((*orig_shape[:-1], w_q.shape[0]))


def fused_qk_rmsnorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    w_q: Optional[torch.Tensor],
    w_k: Optional[torch.Tensor],
    freqs_cis: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_c = q.contiguous()
    k_c = k.contiguous()
    b, n, h_q, d = q_c.shape
    h_kv = k_c.shape[2]
    pe_c = freqs_cis if (freqs_cis.dtype == torch.float32 and freqs_cis.device == q_c.device and freqs_cis.is_contiguous()) else freqs_cis.to(device=q_c.device, dtype=torch.float32).contiguous()
    pe_broadcast_b = 1 if (pe_c.shape[0] == 1 and b > 1) else 0
    wq_ptr = 0
    if w_q is not None:
        wq_c = w_q if (w_q.dtype == q_c.dtype and w_q.device == q_c.device and w_q.is_contiguous()) else w_q.to(device=q_c.device, dtype=q_c.dtype).contiguous()
        wq_ptr = wq_c.data_ptr()
    wk_ptr = 0
    if w_k is not None:
        wk_c = w_k if (w_k.dtype == k_c.dtype and w_k.device == k_c.device and w_k.is_contiguous()) else w_k.to(device=k_c.device, dtype=k_c.dtype).contiguous()
        wk_ptr = wk_c.data_ptr()
    q_out = torch.empty_like(q_c)
    k_out = torch.empty_like(k_c)
    rc = get_lib().sm89_fused_qk_rmsnorm_rope(
        q_c.data_ptr(), k_c.data_ptr(), wq_ptr, wk_ptr, pe_c.data_ptr(),
        q_out.data_ptr(), k_out.data_ptr(),
        b, h_q, h_kv, n, d, pe_broadcast_b, float(eps),
        _dtype_to_code(q_c.dtype), _stream_handle(q_c.device),
    )
    _check_rc(rc, "sm89_fused_qk_rmsnorm_rope")
    return q_out, k_out


def vae_conv3x3_nhwc(
    x_nhwc: torch.Tensor,
    w_nhwc: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    upsample2x: bool = False,
) -> torch.Tensor:
    x_c = x_nhwc if x_nhwc.is_contiguous(memory_format=torch.channels_last) else x_nhwc.contiguous(memory_format=torch.channels_last)
    w_c = w_nhwc if w_nhwc.is_contiguous(memory_format=torch.channels_last) else w_nhwc.contiguous(memory_format=torch.channels_last)
    b, c_in, h_in, w_in = x_c.shape
    c_out = w_c.shape[0]
    h_out = h_in * 2 if upsample2x else h_in
    w_out = w_in * 2 if upsample2x else w_in
    out = torch.empty((b, c_out, h_out, w_out), dtype=x_c.dtype, device=x_c.device, memory_format=torch.channels_last)
    b_ptr = 0
    if bias is not None:
        b_c = bias if (bias.dtype == x_c.dtype and bias.device == x_c.device and bias.is_contiguous()) else bias.to(device=x_c.device, dtype=x_c.dtype).contiguous()
        b_ptr = b_c.data_ptr()
    r_ptr = 0
    if residual is not None:
        r_c = residual if residual.is_contiguous(memory_format=torch.channels_last) else residual.contiguous(memory_format=torch.channels_last)
        r_ptr = r_c.data_ptr()
    rc = get_lib().sm89_vae_conv3x3_nhwc(
        x_c.data_ptr(), w_c.data_ptr(), b_ptr, r_ptr, out.data_ptr(),
        b, h_in, w_in, c_in, c_out, 1 if upsample2x else 0,
        _dtype_to_code(x_c.dtype), _stream_handle(x_c.device),
    )
    _check_rc(rc, "sm89_vae_conv3x3_nhwc")
    return out

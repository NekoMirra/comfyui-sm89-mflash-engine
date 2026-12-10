import atexit
from collections import OrderedDict
import logging
import os
import threading
from typing import Any, Optional
import torch

from . import (
    _pause_malloc_graph_ctx,
    clear_workspace_cache,
    configure_l2_persist,
    convrot256_int8_linear,
    fp8_to_int8_per_channel,
    fp8_w8a8_linear,
    fp8w_int8_w8a8_linear,
    fused_adaln,
    fused_adaln_cached,
    fused_adaln_convrot256_int8,
    fused_gated_residual,
    fused_qk_rmsnorm_rope,
    fused_rmsnorm_rope,
    fused_swiglu,
    fused_swiglu_quant_int8,
    get_lib,
    int8_w8a8_gemm_prequant,
    int8_w8a8_gemm_residual,
    int8_w8a8_linear,
    quantize_rowwise_convrot256_int8,
    sage2pp_attention,
    sage2pp_attention_split_kv,
)
logger = logging.getLogger("sm89_ptx_engine")

_INSTALL_LOCK = threading.Lock()
_INSTALLED = False
_ONES_SCALE_CACHE: dict[int, torch.Tensor] = {}

_ATTN_SAFE_CACHE: dict[Any, bool] = {}
_PREFETCH_TLS = threading.local()
_BLOCK_PREFETCH = os.environ.get("SM89_PTX_BLOCK_PREFETCH", "0").strip().lower() not in ("0", "false", "off", "no")

# 常驻显存 FP8 权重 -> Per-Channel INT8 有界 LRU 缓存（仅缓存非 offload 常驻权重）
_FP8_INT8_CACHE: OrderedDict[tuple[int, int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor, int]] = OrderedDict()
_FP8_INT8_CACHE_BYTES = 0
_FP8_INT8_CACHE_LOCK = threading.Lock()

_STATS = {
    "attn_ptx_hits": 0,
    "attn_fallback_hits": 0,
    "attn_outlier_guard_hits": 0,
    "fp8_gemm_ptx_hits": 0,
    "int8_gemm_ptx_hits": 0,
    "weight_cache_hits": 0,
    "adaln_ptx_hits": 0,
    "rmsnorm_rope_ptx_hits": 0,
    "gated_res_ptx_hits": 0,
    "swiglu_ptx_hits": 0,
    "prefetch_blocks": 0,
}


def get_stats() -> dict[str, int]:
    out = dict(_STATS)
    from .rust_bridge import (
        STAT_CONVROT_GEMM,
        STAT_CUDA_GRAPH_HITS,
        STAT_FILE_PREFETCH,
        STAT_PREFETCH_BLOCKS,
        STAT_PREFETCH_LOOKAHEAD,
        STAT_SPLIT_KV_ATTN,
        STAT_VAE_CONV2D_NHWC,
        STAT_VAE_CONV3X3_PTX,
        STAT_VAE_DUPUP_ADD,
        STAT_VAE_PINNED_D2H,
        STAT_VAE_RMSNORM_SILU,
        get_rust_lib,
    )
    rs = get_rust_lib()
    out["prefetch_blocks"] += int(rs.sm89_rs_stat_get(STAT_PREFETCH_BLOCKS))
    out["prefetch_lookahead"] = int(rs.sm89_rs_stat_get(STAT_PREFETCH_LOOKAHEAD))
    out["cuda_graph_hits"] = int(rs.sm89_rs_stat_get(STAT_CUDA_GRAPH_HITS))
    out["convrot_gemm_hits"] = int(rs.sm89_rs_stat_get(STAT_CONVROT_GEMM))
    out["split_kv_attn_hits"] = int(rs.sm89_rs_stat_get(STAT_SPLIT_KV_ATTN))
    out["vae_rmsnorm_silu_hits"] = int(rs.sm89_rs_stat_get(STAT_VAE_RMSNORM_SILU))
    out["vae_conv2d_nhwc_hits"] = int(rs.sm89_rs_stat_get(STAT_VAE_CONV2D_NHWC))
    out["vae_conv3x3_ptx_hits"] = int(rs.sm89_rs_stat_get(STAT_VAE_CONV3X3_PTX))
    out["vae_dupup_add_hits"] = int(rs.sm89_rs_stat_get(STAT_VAE_DUPUP_ADD))
    out["vae_pinned_d2h_hits"] = int(rs.sm89_rs_stat_get(STAT_VAE_PINNED_D2H))
    out["file_prefetch_hits"] = int(rs.sm89_rs_stat_get(STAT_FILE_PREFETCH))
    try:
        from . import direct_io
        out.update(direct_io.get_mflash_stats())
    except Exception:
        pass
    return out

def reset_stats() -> None:
    for k in _STATS:
        _STATS[k] = 0
    from .rust_bridge import get_rust_lib
    get_rust_lib().sm89_rs_stat_reset()
def clear_resident_weight_cache() -> None:
    global _FP8_INT8_CACHE_BYTES
    with _FP8_INT8_CACHE_LOCK:
        _FP8_INT8_CACHE.clear()
        _FP8_INT8_CACHE_BYTES = 0


def _get_cached_resident_int8(
    linear_mod: Any,
    w_fp8: torch.Tensor,
    scale_w: Optional[torch.Tensor],
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    global _FP8_INT8_CACHE_BYTES
    max_mb = int(os.environ.get("SM89_PTX_WEIGHT_CACHE_MB", "512"))
    if max_mb <= 0:
        return None
    # aimdo 动态显存下权重按层流式换入，常驻副本只会与流式页争抢显存
    import comfy.memory_management as ck_mm
    if getattr(ck_mm, "aimdo_enabled", False):
        return None
    # 仅缓存真正常驻 GPU 的静态权重，跳过动态 VBAR / offload 权重，杜绝指针复用与 OOM
    if getattr(linear_mod, "comfy_cast_weights", False) or hasattr(linear_mod, "_v"):
        return None
    need_bytes = w_fp8.numel() + w_fp8.shape[0] * 4
    max_bytes = max_mb * 1024 * 1024
    if need_bytes > max_bytes:
        return None
    key = (id(linear_mod), w_fp8.data_ptr(), tuple(w_fp8.shape))
    with _FP8_INT8_CACHE_LOCK:
        hit = _FP8_INT8_CACHE.get(key)
        if hit is not None:
            _FP8_INT8_CACHE.move_to_end(key)
            _STATS["weight_cache_hits"] += 1
            return hit[0], hit[1]
    free_vram, _ = torch.cuda.mem_get_info(w_fp8.device)
    if free_vram < need_bytes + 1536 * 1024 * 1024:
        return None
    with _pause_malloc_graph_ctx():
        w_int8, w_scale = fp8_to_int8_per_channel(w_fp8, scale_w)
    with _FP8_INT8_CACHE_LOCK:
        while _FP8_INT8_CACHE and _FP8_INT8_CACHE_BYTES + need_bytes > max_bytes:
            _, (_, _, old_b) = _FP8_INT8_CACHE.popitem(last=False)
            _FP8_INT8_CACHE_BYTES -= old_b
        _FP8_INT8_CACHE[key] = (w_int8, w_scale, need_bytes)
        _FP8_INT8_CACHE_BYTES += need_bytes
    return w_int8, w_scale


def _is_enabled() -> bool:
    return os.environ.get("SM89_PTX_ENGINE", "1").strip().lower() not in ("0", "false", "off", "no")


def _get_ones_scale(device: torch.device) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    sc = _ONES_SCALE_CACHE.get(dev_idx)
    if sc is None:
        with _pause_malloc_graph_ctx():
            sc = torch.ones((1,), dtype=torch.float32, device=device)
        _ONES_SCALE_CACHE[dev_idx] = sc
    return sc

def _is_sm89_cuda(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and tensor.dtype in (torch.float16, torch.bfloat16)


def _patch_attention() -> None:
    import comfy.ldm.modules.attention as attn_mod

    orig_pytorch = attn_mod.attention_pytorch
    orig_wrap_attn = attn_mod.wrap_attn
    orig_reshape_qkv = attn_mod._reshape_qkv_to_heads
    attn_mode = int(os.environ.get("SM89_PTX_ATTN_MODE", "1"))
    min_seq = int(os.environ.get("SM89_PTX_ATTN_MIN_SEQ", "256"))
    max_logit_lsb = float(os.environ.get("SM89_PTX_ATTN_MAX_LSB", "0.05"))

    @orig_wrap_attn
    def attention_sm89_ptx_sage2pp(
        q,
        k,
        v,
        heads,
        mask=None,
        attn_precision=None,
        skip_reshape=False,
        skip_output_reshape=False,
        **kwargs,
    ):
        if (
            not _is_enabled()
            or not _is_sm89_cuda(q)
            or q.dtype != k.dtype
            or q.dtype != v.dtype
            or kwargs.get("low_precision_attention", True) is False
            or mask is not None
        ):
            _STATS["attn_fallback_hits"] += 1
            return orig_pytorch(
                q, k, v, heads,
                mask=mask,
                attn_precision=attn_precision,
                skip_reshape=skip_reshape,
                skip_output_reshape=skip_output_reshape,
                **kwargs,
            )

        use_nhd = False
        if skip_reshape:
            if q.ndim != 4:
                _STATS["attn_fallback_hits"] += 1
                return orig_pytorch(
                    q, k, v, heads,
                    mask=mask,
                    attn_precision=attn_precision,
                    skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape,
                    **kwargs,
                )
            b, h_q, nq, dim_head = q.shape
            nk = k.shape[2]
            h_kv = k.shape[1]
            q_in, k_in, v_in = q, k, v
        else:
            b, nq, inner_dim = q.shape
            if inner_dim % heads != 0:
                _STATS["attn_fallback_hits"] += 1
                return orig_pytorch(
                    q, k, v, heads,
                    mask=mask,
                    attn_precision=attn_precision,
                    skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape,
                    **kwargs,
                )
            dim_head = inner_dim // heads
            nk = k.shape[1]
            h_q = heads
            q_in, k_in, v_in = orig_reshape_qkv(q, k, v, b, heads, dim_head, kwargs.get("enable_gqa", False))
            h_kv = k_in.shape[2]
            use_nhd = True

        if dim_head not in (64, 128) or nq < min_seq or nk < 64 or (h_q % h_kv) != 0:
            _STATS["attn_fallback_hits"] += 1
            return orig_pytorch(
                q, k, v, heads,
                mask=mask,
                attn_precision=attn_precision,
                skip_reshape=skip_reshape,
                skip_output_reshape=skip_output_reshape,
                **kwargs,
            )

        # 物理量化步长自适应门控：按 block 或 preferred_attention 实例首帧标定一次，后续零同步开销
        prechecked = kwargs.pop("sm89_prechecked", None)
        if prechecked is not None:
            sage_safe = bool(prechecked)
        else:
            blk_key = None
            pref = kwargs.get("preferred_attention")
            if pref is not None:
                blk_key = ("pref", id(pref), h_q, dim_head)
            if blk_key is None:
                to_opts = kwargs.get("transformer_options")
                if isinstance(to_opts, dict):
                    blk = to_opts.get("block")
                    if blk is None and "block_index" in to_opts:
                        blk = (to_opts.get("block_type", "blk"), to_opts["block_index"])
                    if blk is not None:
                        blk_key = ("blk", blk, h_q, dim_head)
            if blk_key is None:
                blk_key = ("shape", h_q, h_kv, dim_head)
            if blk_key in _ATTN_SAFE_CACHE:
                sage_safe = _ATTN_SAFE_CACHE[blk_key]
            else:
                q_max = float(q_in.abs().amax().item())
                k_max = float(k_in.abs().amax().item())
                v_max = float(v_in.abs().amax().item())
                max_v_abs = float(os.environ.get("SM89_PTX_ATTN_MAX_V", "128.0"))
                sm_s = kwargs.get("scale", None)
                inv_sqrt = float(sm_s) if sm_s is not None else (dim_head ** -0.5)
                logit_lsb = (q_max * k_max * inv_sqrt) / (127.0 * 127.0)
                sage_safe = (logit_lsb <= max_logit_lsb) and (v_max <= max_v_abs)
                _ATTN_SAFE_CACHE[blk_key] = sage_safe
        if not sage_safe:
            _STATS["attn_outlier_guard_hits"] += 1
            return orig_pytorch(
                q, k, v, heads,
                mask=mask,
                attn_precision=attn_precision,
                skip_reshape=skip_reshape,
                skip_output_reshape=skip_output_reshape,
                **kwargs,
            )

        out = sage2pp_attention(
            q_in,
            k_in,
            v_in,
            sm_scale=kwargs.get("scale", None),
            mode=attn_mode,
            layout_nhd=use_nhd,
        )
        _STATS["attn_ptx_hits"] += 1

        if skip_output_reshape:
            return out.transpose(1, 2) if use_nhd else out
        if use_nhd:
            return out.reshape(b, nq, heads * dim_head)
        return out.transpose(1, 2).reshape(b, nq, heads * dim_head)
    attn_mod.attention_sm89_ptx_sage2pp = attention_sm89_ptx_sage2pp
    attn_mod.REGISTERED_ATTENTION_FUNCTIONS["sm89_ptx_sage2pp"] = attention_sm89_ptx_sage2pp
    attn_mod.optimized_attention = attention_sm89_ptx_sage2pp
    attn_mod.optimized_attention_masked = attention_sm89_ptx_sage2pp

    # 同步已提前导入 optimized_attention / optimized_attention_masked 的核心模型模块
    import sys
    for mod in list(sys.modules.values()):
        if mod is None or not getattr(mod, "__name__", "").startswith("comfy."):
            continue
        if getattr(mod, "optimized_attention", None) is not None and mod is not attn_mod:
            if callable(getattr(mod, "optimized_attention")):
                setattr(mod, "optimized_attention", attention_sm89_ptx_sage2pp)
        if getattr(mod, "optimized_attention_masked", None) is not None and mod is not attn_mod:
            if callable(getattr(mod, "optimized_attention_masked")):
                setattr(mod, "optimized_attention_masked", attention_sm89_ptx_sage2pp)


def _patch_gemm_and_swiglu() -> None:
    import comfy.memory_management
    import comfy.model_management
    import comfy.ops as ops_mod

    min_m = int(os.environ.get("SM89_PTX_GEMM_MIN_M", "128"))
    min_kn = int(os.environ.get("SM89_PTX_GEMM_MIN_KN", "512"))

    orig_manual_forward = ops_mod.manual_cast.Linear.forward_comfy_cast_weights
    orig_fp8_forward = ops_mod.fp8_ops.Linear.forward_comfy_cast_weights

    def _try_ptx_fp8_linear(linear_mod, input_tensor: torch.Tensor) -> Optional[torch.Tensor]:
        if (
            not _is_enabled()
            or not _is_sm89_cuda(input_tensor)
            or len(linear_mod.weight_function) > 0
            or len(linear_mod.bias_function) > 0
            or linear_mod.weight is None
        ):
            return None

        geom = comfy.memory_management.tensors_to_geometries([linear_mod.weight])[0]
        if geom.dtype != torch.float8_e4m3fn:
            return None

        k = input_tensor.shape[-1]
        m = input_tensor.numel() // k
        n = geom.shape[0]
        if m < min_m or k < min_kn or n < min_kn:
            return None

        lora_dtype = comfy.model_management.lora_compute_dtype(input_tensor.device)
        with ops_mod.CastBiasWeightContext(
            linear_mod,
            input_tensor,
            dtype=torch.float8_e4m3fn,
            bias_dtype=input_tensor.dtype,
            offloadable=True,
            compute_dtype=lora_dtype,
            want_requant=True,
        ) as (w_fp8, bias):
            if w_fp8.dtype != torch.float8_e4m3fn:
                return None
            scale_w = getattr(linear_mod, "scale_weight", None)
            if fp8_mode == "w8a16":
                if scale_w is None:
                    scale_w = _get_ones_scale(input_tensor.device)
                from . import fp8_w8a16_linear
                _STATS["fp8_gemm_ptx_hits"] += 1
                return fp8_w8a16_linear(input_tensor, w_fp8, scale_w, bias=bias)
            if use_fp8_w8a8:
                if scale_w is None:
                    scale_w = _get_ones_scale(input_tensor.device)
                _STATS["fp8_gemm_ptx_hits"] += 1
                return fp8_w8a8_linear(input_tensor, w_fp8, scale_w, bias=bias)
            cached = _get_cached_resident_int8(linear_mod, w_fp8, scale_w)
            _STATS["int8_gemm_ptx_hits"] += 1
            if cached is not None:
                return int8_w8a8_linear(input_tensor, cached[0], cached[1], bias=bias)
            return fp8w_int8_w8a8_linear(input_tensor, w_fp8, scale_w, bias=bias)
    fp8_mode = os.environ.get("SM89_PTX_FP8_MODE", "int8").strip().lower()
    use_fp8_w8a8 = fp8_mode == "fp8"
    enable_manual_fp8 = os.environ.get("SM89_PTX_MANUAL_FP8", "1").strip().lower() not in ("0", "false", "off", "no") and fp8_mode != "off"

    def manual_cast_linear_ptx(self, input):
        if enable_manual_fp8:
            out = _try_ptx_fp8_linear(self, input)
            if out is not None:
                return out
        return orig_manual_forward(self, input)

    def fp8_ops_linear_ptx(self, input):
        out = _try_ptx_fp8_linear(self, input)
        if out is not None:
            return out
        return orig_fp8_forward(self, input)

    if enable_manual_fp8:
        ops_mod.manual_cast.Linear.forward_comfy_cast_weights = manual_cast_linear_ptx
        # Also intercept pick_operations so DeepOpt's Triton fp8_dequant_ops cannot shadow PTX FP8 GEMM
        _orig_pick_ops = ops_mod.pick_operations

        def _sm89_pick_operations(weight_dtype, compute_dtype, load_device=None,
                                  disable_fast_fp8=False, fp8_optimizations=False, model_config=None):
            cls = _orig_pick_ops(weight_dtype, compute_dtype, load_device=load_device,
                                 disable_fast_fp8=disable_fast_fp8, fp8_optimizations=fp8_optimizations,
                                 model_config=model_config)
            if (
                _is_enabled()
                and enable_manual_fp8
                and weight_dtype == torch.float8_e4m3fn
                and not disable_fast_fp8
                and getattr(cls, "__name__", "") == "fp8_dequant_ops"
            ):
                return ops_mod.manual_cast
            return cls

        ops_mod.pick_operations = _sm89_pick_operations
    ops_mod.fp8_ops.Linear.forward_comfy_cast_weights = fp8_ops_linear_ptx

    # 接入 comfy_kitchen TensorWiseINT8Layout (非 convrot) 与 TensorCoreFP8Layout
    import comfy_kitchen.tensor.base as ck_base
    import comfy_kitchen.tensor.fp8 as ck_fp8
    import comfy_kitchen.tensor.int8 as ck_int8

    orig_int8_handler = ck_int8._handle_int8_linear_tensorwise

    convrot_enabled = os.environ.get("SM89_PTX_CONVROT", "1").strip().lower() not in ("0", "false", "off", "no")
    convrot_min_m = int(os.environ.get("SM89_PTX_CONVROT_MIN_M", "32"))

    def ptx_int8_linear_handler(qt, args, kwargs):
        if _is_enabled():
            input_tensor = args[0]
            weight = args[1]
            bias = args[2] if len(args) > 2 else None
            if (
                isinstance(weight, ck_base.QuantizedTensor)
                and weight._layout_cls == "TensorWiseINT8Layout"
                and not getattr(weight._params, "transposed", False)
                and not isinstance(input_tensor, ck_base.QuantizedTensor)
                and _is_sm89_cuda(input_tensor)
            ):
                is_convrot = bool(getattr(weight._params, "convrot", False))
                k = input_tensor.shape[-1]
                m = input_tensor.numel() // k
                w_qdata, w_scale = ck_int8.TensorWiseINT8Layout.get_plain_tensors(weight)
                n = w_qdata.shape[0]
                out_dtype = kwargs.get("out_dtype", input_tensor.dtype)
                if w_qdata.dtype == torch.int8 and out_dtype == input_tensor.dtype:
                    if is_convrot:
                        gs = int(getattr(weight._params, "convrot_groupsize", 256))
                        if convrot_enabled and gs == 256 and (k & 255) == 0 and m >= convrot_min_m and n >= 256:
                            from .rust_bridge import STAT_CONVROT_GEMM, get_rust_lib
                            _STATS["int8_gemm_ptx_hits"] += 1
                            get_rust_lib().sm89_rs_stat_inc(STAT_CONVROT_GEMM, 1)
                            return convrot256_int8_linear(input_tensor, w_qdata, w_scale, bias=bias)
                    elif m >= min_m and k >= min_kn and n >= min_kn:
                        _STATS["int8_gemm_ptx_hits"] += 1
                        return int8_w8a8_linear(input_tensor, w_qdata, w_scale, bias=bias)
        return orig_int8_handler(qt, args, kwargs)

    ck_base.register_layout_op(torch.ops.aten.linear.default, ck_int8.TensorWiseINT8Layout)(
        ptx_int8_linear_handler
    )

    orig_int8_layout_input_act = ck_int8.TensorWiseINT8Layout.linear_input_act

    @classmethod
    def ptx_int8_layout_input_act(
        cls, weight, x, bias=None,
        input_act=None, input_act_weight=None, input_act_eps=0.0,
        residual=None, residual_scale=None,
    ):
        if (
            _is_enabled()
            and convrot_enabled
            and input_act == "swiglu"
            and residual is None
            and _is_sm89_cuda(x)
            and not getattr(weight._params, "transposed", False)
            and getattr(weight._params, "convrot", False)
            and int(getattr(weight._params, "convrot_groupsize", 256)) == 256
        ):
            k_act = x.shape[-1] // 2
            m = x.numel() // x.shape[-1]
            w_qdata, w_scale = cls.get_plain_tensors(weight)
            if (k_act & 255) == 0 and m >= convrot_min_m and w_qdata.dtype == torch.int8:
                from .rust_bridge import STAT_CONVROT_GEMM, get_rust_lib
                _STATS["swiglu_ptx_hits"] += 1
                _STATS["int8_gemm_ptx_hits"] += 1
                get_rust_lib().sm89_rs_stat_inc(STAT_CONVROT_GEMM, 1)
                return convrot256_int8_linear(x, w_qdata, w_scale, bias=bias, swiglu=True)
        return orig_int8_layout_input_act.__func__(
            cls, weight, x, bias=bias,
            input_act=input_act, input_act_weight=input_act_weight, input_act_eps=input_act_eps,
            residual=residual, residual_scale=residual_scale,
        )

    ck_int8.TensorWiseINT8Layout.linear_input_act = ptx_int8_layout_input_act

    orig_fp8_handler = ck_fp8._handle_fp8_linear

    def ptx_fp8_layout_linear_handler(qt, args, kwargs):
        if _is_enabled():
            input_tensor = args[0]
            weight = args[1]
            bias = args[2] if len(args) > 2 else None
            if (
                isinstance(weight, ck_base.QuantizedTensor)
                and not isinstance(input_tensor, ck_base.QuantizedTensor)
                and _is_sm89_cuda(input_tensor)
            ):
                w_qdata, w_scale = ck_fp8.TensorCoreFP8Layout.get_plain_tensors(weight)
                k = input_tensor.shape[-1]
                m = input_tensor.numel() // k
                n = w_qdata.shape[0]
                if m >= min_m and k >= min_kn and n >= min_kn and w_qdata.dtype == torch.float8_e4m3fn:
                    if use_fp8_w8a8:
                        _STATS["fp8_gemm_ptx_hits"] += 1
                        return fp8_w8a8_linear(input_tensor, w_qdata, w_scale, bias=bias)
                    _STATS["int8_gemm_ptx_hits"] += 1
                    return fp8w_int8_w8a8_linear(input_tensor, w_qdata, w_scale, bias=bias)
        return orig_fp8_handler(qt, args, kwargs)
    ck_base.register_layout_op(torch.ops.aten.linear.default, ck_fp8.TensorCoreFP8Layout)(
        ptx_fp8_layout_linear_handler
    )

    # 支柱三：SwiGLU 融合替换 + 超级融合 linear_input_act(SwiGLU + INT8 Quant + 101 TOPS GEMM)
    orig_swiglu = ops_mod._swiglu_eager

    def ptx_swiglu(x: torch.Tensor) -> torch.Tensor:
        if _is_enabled() and _is_sm89_cuda(x) and (x.shape[-1] % 2 == 0):
            _STATS["swiglu_ptx_hits"] += 1
            return fused_swiglu(x)
        return orig_swiglu(x)

    if os.environ.get("SM89_PTX_SWIGLU", "1").strip().lower() not in ("0", "false", "off", "no"):
        ops_mod._swiglu_eager = ptx_swiglu
        ops_mod.INPUT_ACT_EAGER["swiglu"] = ptx_swiglu

    orig_linear_input_act = ops_mod.linear_input_act

    def ptx_linear_input_act(
        linear,
        x,
        input_act,
        act_weight=None,
        act_eps=0.0,
        residual=None,
        residual_scale=None,
    ):
        if (
            _is_enabled()
            and enable_manual_fp8
            and not use_fp8_w8a8
            and input_act == "swiglu"
            and residual is None
            and not isinstance(linear, ops_mod.CombinedLinear)
            and _is_sm89_cuda(x)
            and (x.shape[-1] % 2 == 0)
            and not comfy.model_management.in_training
            and getattr(linear, "weight", None) is not None
            and not isinstance(linear.weight, ck_base.QuantizedTensor)
            and len(getattr(linear, "weight_function", ())) == 0
            and len(getattr(linear, "bias_function", ())) == 0
        ):
            geom = comfy.memory_management.tensors_to_geometries([linear.weight])[0]
            h = x.shape[-1] // 2
            m = x.numel() // x.shape[-1]
            n = geom.shape[0]
            if geom.dtype == torch.float8_e4m3fn and m >= min_m and h >= min_kn and n >= min_kn:
                lora_dtype = comfy.model_management.lora_compute_dtype(x.device)
                with ops_mod.CastBiasWeightContext(
                    linear,
                    x,
                    dtype=torch.float8_e4m3fn,
                    bias_dtype=x.dtype,
                    offloadable=True,
                    compute_dtype=lora_dtype,
                    want_requant=True,
                ) as (w_fp8, bias):
                    if w_fp8.dtype == torch.float8_e4m3fn:
                        scale_w = getattr(linear, "scale_weight", None)
                        cached = _get_cached_resident_int8(linear, w_fp8, scale_w)
                        x_q, x_scale = fused_swiglu_quant_int8(x)
                        if cached is not None:
                            w_int8, w_scale = cached
                        else:
                            w_int8, w_scale = fp8_to_int8_per_channel(w_fp8, scale_w)
                        out = int8_w8a8_gemm_prequant(x_q, w_int8, x_scale, w_scale, bias=bias, out_dtype=x.dtype)
                        _STATS["swiglu_ptx_hits"] += 1
                        _STATS["int8_gemm_ptx_hits"] += 1
                        return out.reshape(*x.shape[:-1], n)
        return orig_linear_input_act(
            linear, x, input_act, act_weight, act_eps, residual, residual_scale
        )

    ops_mod.linear_input_act = ptx_linear_input_act
def _patch_qwen_image_dit_fused() -> None:
    if os.environ.get("SM89_PTX_DIT_FUSED", "1").strip().lower() in ("0", "false", "off", "no"):
        return
    import comfy.ldm.qwen_image.model as qwen_mod
    import comfy.ops as ops_mod

    orig_block_forward = qwen_mod.QwenImageTransformerBlock.forward
    orig_apply_gate = qwen_mod.QwenImageTransformerBlock._apply_gate
    orig_attn_forward = qwen_mod.Attention.forward

    def ptx_apply_gate(self, x, y, gate, timestep_zero_index=None):
        if (
            _is_enabled()
            and timestep_zero_index is None
            and _is_sm89_cuda(y)
            and x.ndim == 3
            and y.ndim == 3
        ):
            _STATS["gated_res_ptx_hits"] += 1
            return fused_gated_residual(y, x, gate)
        return orig_apply_gate(self, x, y, gate, timestep_zero_index)

    def _fused_norm_modulate(norm_mod, x: torch.Tensor, mod_params: torch.Tensor):
        shift, scale, gate = torch.chunk(mod_params, 3, dim=-1)
        out = fused_adaln_cached(x, scale.unsqueeze(1), shift.unsqueeze(1), eps=norm_mod.eps)
        _STATS["adaln_ptx_hits"] += 1
        return out, gate.unsqueeze(1)

    import comfy.model_prefetch as mp_mod

    orig_model_forward = qwen_mod.QwenImageTransformer2DModel._forward

    def ptx_qwen_model_forward(self, x, timesteps, context, attention_mask=None, ref_latents=None, additional_t_cond=None, transformer_options={}, control=None, **kwargs):
        if not _is_enabled() or not x.is_cuda:
            return orig_model_forward(
                self, x, timesteps, context,
                attention_mask=attention_mask, ref_latents=ref_latents,
                additional_t_cond=additional_t_cond,
                transformer_options=transformer_options, control=control, **kwargs,
            )
        pq = mp_mod.make_prefetch_queue(list(self.transformer_blocks), x.device, transformer_options)
        mp_mod.malloc_graph_begin(x.device)
        prev_state = getattr(_PREFETCH_TLS, "qwen_state", None)
        _PREFETCH_TLS.qwen_state = (pq, x.device, x.dtype)
        try:
            return orig_model_forward(
                self, x, timesteps, context,
                attention_mask=attention_mask, ref_latents=ref_latents,
                additional_t_cond=additional_t_cond,
                transformer_options=transformer_options, control=control, **kwargs,
            )
        finally:
            _PREFETCH_TLS.qwen_state = prev_state
            mp_mod.prefetch_queue_pop(pq, x.device, None, malloc_scope="block")
            mp_mod.malloc_graph_end()

    def ptx_block_forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb=None,
        timestep_zero_index=None,
        transformer_options={},
    ):
        pf_state = getattr(_PREFETCH_TLS, "qwen_state", None)
        if pf_state is not None and _BLOCK_PREFETCH:
            pq, pf_dev, pf_dtype = pf_state
            mp_mod.prefetch_queue_pop(pq, pf_dev, self, pf_dtype, malloc_scope="block")
            if pq is not None:
                _STATS["prefetch_blocks"] += 1

        if not _is_enabled() or timestep_zero_index is not None or not _is_sm89_cuda(hidden_states):
            return orig_block_forward(
                self,
                hidden_states,
                encoder_hidden_states,
                encoder_hidden_states_mask,
                temb,
                image_rotary_emb=image_rotary_emb,
                timestep_zero_index=timestep_zero_index,
                transformer_options=transformer_options,
            )

        img_mod_params = self.img_mod(temb)
        txt_mod_params = self.txt_mod(temb)
        img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
        txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

        img_modulated, img_gate1 = _fused_norm_modulate(self.img_norm1, hidden_states, img_mod1)
        del img_mod1
        txt_modulated, txt_gate1 = _fused_norm_modulate(self.txt_norm1, encoder_hidden_states, txt_mod1)
        del txt_mod1

        img_attn_output, txt_attn_output = self.attn(
            hidden_states=img_modulated,
            encoder_hidden_states=txt_modulated,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            image_rotary_emb=image_rotary_emb,
            transformer_options=transformer_options,
        )
        del img_modulated
        del txt_modulated

        hidden_states = fused_gated_residual(hidden_states, img_attn_output, img_gate1)
        encoder_hidden_states = fused_gated_residual(encoder_hidden_states, txt_attn_output, txt_gate1)
        _STATS["gated_res_ptx_hits"] += 2
        del img_attn_output, txt_attn_output, img_gate1, txt_gate1

        img_modulated2, img_gate2 = _fused_norm_modulate(self.img_norm2, hidden_states, img_mod2)
        hidden_states = fused_gated_residual(hidden_states, self.img_mlp(img_modulated2), img_gate2)

        txt_modulated2, txt_gate2 = _fused_norm_modulate(self.txt_norm2, encoder_hidden_states, txt_mod2)
        encoder_hidden_states = fused_gated_residual(encoder_hidden_states, self.txt_mlp(txt_modulated2), txt_gate2)
        _STATS["gated_res_ptx_hits"] += 2

        return encoder_hidden_states, hidden_states

    def _fused_rmsnorm_rope_with_ctx(norm_layer, x_nhd: torch.Tensor, pe_slice: torch.Tensor) -> torch.Tensor:
        if getattr(norm_layer, "weight", None) is None:
            return fused_rmsnorm_rope(x_nhd, None, pe_slice, eps=norm_layer.eps, layout_hnd=False)
        with ops_mod.CastBiasWeightContext(norm_layer, x_nhd, offloadable=True) as (w, _):
            return fused_rmsnorm_rope(x_nhd, w, pe_slice, eps=norm_layer.eps, layout_hnd=False)

    def ptx_qwen_attn_forward(
        self,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor = None,
        encoder_hidden_states_mask: torch.FloatTensor = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        transformer_options={},
    ):
        transformer_patches = transformer_options.get("patches", {})
        can_fuse_rope = (
            _is_enabled()
            and _is_sm89_cuda(hidden_states)
            and encoder_hidden_states is not None
            and "attn1_patch" not in transformer_patches
            and image_rotary_emb is not None
            and isinstance(image_rotary_emb, torch.Tensor)
            and image_rotary_emb.ndim == 6
            and self.dim_head in (64, 128)
        )
        if not can_fuse_rope:
            return orig_attn_forward(
                self,
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                attention_mask=attention_mask,
                image_rotary_emb=image_rotary_emb,
                transformer_options=transformer_options,
            )

        batch_size = hidden_states.shape[0]
        seq_img = hidden_states.shape[1]
        seq_txt = encoder_hidden_states.shape[1]
        total_seq = seq_txt + seq_img

        # image_rotary_emb: (B or 1, 1, N>=total_seq, D/2, 2, 2)
        if image_rotary_emb.shape[1] != 1 or image_rotary_emb.shape[2] < total_seq:
            return orig_attn_forward(
                self,
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                attention_mask=attention_mask,
                image_rotary_emb=image_rotary_emb,
                transformer_options=transformer_options,
            )

        pe_txt = image_rotary_emb[:, :, :seq_txt]
        pe_img = image_rotary_emb[:, :, seq_txt:total_seq]

        # 100% NHD 零转置路径: 逐路投影 + 融合 RMSNorm+RoPE + 连续 dim=1 拼接，消除 6 次全张量转置
        img_q_nhd = self.to_q(hidden_states).view(batch_size, seq_img, self.heads, self.dim_head)
        img_query = _fused_rmsnorm_rope_with_ctx(self.norm_q, img_q_nhd, pe_img)
        del img_q_nhd
        txt_q_nhd = self.add_q_proj(encoder_hidden_states).view(batch_size, seq_txt, self.heads, self.dim_head)
        txt_query = _fused_rmsnorm_rope_with_ctx(self.norm_added_q, txt_q_nhd, pe_txt)
        del txt_q_nhd
        joint_query = torch.cat([txt_query, img_query], dim=1)
        del txt_query, img_query

        img_k_nhd = self.to_k(hidden_states).view(batch_size, seq_img, self.heads, self.dim_head)
        img_key = _fused_rmsnorm_rope_with_ctx(self.norm_k, img_k_nhd, pe_img)
        del img_k_nhd
        txt_k_nhd = self.add_k_proj(encoder_hidden_states).view(batch_size, seq_txt, self.heads, self.dim_head)
        txt_key = _fused_rmsnorm_rope_with_ctx(self.norm_added_k, txt_k_nhd, pe_txt)
        del txt_k_nhd
        joint_key = torch.cat([txt_key, img_key], dim=1)
        del txt_key, img_key
        _STATS["rmsnorm_rope_ptx_hits"] += 4

        img_value = self.to_v(hidden_states).view(batch_size, seq_img, self.heads, self.dim_head)
        txt_value = self.add_v_proj(encoder_hidden_states).view(batch_size, seq_txt, self.heads, self.dim_head)
        joint_value = torch.cat([txt_value, img_value], dim=1)
        del txt_value, img_value

        attn_mode = int(os.environ.get("SM89_PTX_ATTN_MODE", "1"))
        min_seq = int(os.environ.get("SM89_PTX_ATTN_MIN_SEQ", "256"))
        sage_safe = getattr(self, "_sm89_sage_safe", None)
        if sage_safe is None:
            max_lsb = float(os.environ.get("SM89_PTX_ATTN_MAX_LSB", "0.05"))
            max_v_abs = float(os.environ.get("SM89_PTX_ATTN_MAX_V", "128.0"))
            q_max = float(joint_query.abs().amax().item())
            k_max = float(joint_key.abs().amax().item())
            v_max = float(joint_value.abs().amax().item())
            logit_lsb = (q_max * k_max * (self.dim_head ** -0.5)) / (127.0 * 127.0)
            sage_safe = (logit_lsb <= max_lsb) and (v_max <= max_v_abs)
            self._sm89_sage_safe = sage_safe

        # CFG-batched variable-length text: slice each batch element to its exact valid tokens
        # (zero mask -> runs unmasked Sage2++ or cuDNN Flash SDPA with zero quality loss!)
        if encoder_hidden_states_mask is not None and batch_size > 1:
            valid_lens = (encoder_hidden_states_mask >= -1.0).sum(dim=1).tolist()
            txt_outs = []
            img_outs = []
            for bi in range(batch_size):
                vl = int(valid_lens[bi])
                if vl == seq_txt:
                    qb = joint_query[bi:bi + 1]
                    kb = joint_key[bi:bi + 1]
                    vb = joint_value[bi:bi + 1]
                else:
                    qb = torch.cat([joint_query[bi:bi + 1, :vl], joint_query[bi:bi + 1, seq_txt:]], dim=1)
                    kb = torch.cat([joint_key[bi:bi + 1, :vl], joint_key[bi:bi + 1, seq_txt:]], dim=1)
                    vb = torch.cat([joint_value[bi:bi + 1, :vl], joint_value[bi:bi + 1, seq_txt:]], dim=1)
                seq_b = vl + seq_img
                if sage_safe and seq_b >= min_seq:
                    _STATS["attn_ptx_hits"] += 1
                    ob = sage2pp_attention(qb, kb, vb, mode=attn_mode, layout_nhd=True).reshape(
                        1, seq_b, self.heads * self.dim_head
                    )
                else:
                    if not sage_safe:
                        _STATS["attn_outlier_guard_hits"] += 1
                    ob = qwen_mod.optimized_attention_masked(
                        qwen_mod.AttentionTensorContainer(qb.transpose(1, 2)),
                        qwen_mod.AttentionTensorContainer(kb.transpose(1, 2)),
                        qwen_mod.AttentionTensorContainer(vb.transpose(1, 2)),
                        self.heads,
                        None,
                        transformer_options=transformer_options,
                        skip_reshape=True,
                        preferred_attention=self.comfy_attention,
                        sm89_prechecked=False,
                    )
                if vl == seq_txt:
                    txt_outs.append(ob[:, :seq_txt, :])
                else:
                    pad_o = torch.zeros((1, seq_txt - vl, ob.shape[2]), dtype=ob.dtype, device=ob.device)
                    txt_outs.append(torch.cat([ob[:, :vl, :], pad_o], dim=1))
                img_outs.append(ob[:, vl:, :])
            del joint_query, joint_key, joint_value
            txt_attn_output = torch.cat(txt_outs, dim=0)
            img_attn_output = torch.cat(img_outs, dim=0)
        elif encoder_hidden_states_mask is None and sage_safe and total_seq >= min_seq:
            _STATS["attn_ptx_hits"] += 1
            joint_hidden_states = sage2pp_attention(
                joint_query, joint_key, joint_value, mode=attn_mode, layout_nhd=True
            ).reshape(batch_size, total_seq, self.heads * self.dim_head)
            del joint_query, joint_key, joint_value
            txt_attn_output = joint_hidden_states[:, :seq_txt, :]
            img_attn_output = joint_hidden_states[:, seq_txt:, :]
        else:
            if encoder_hidden_states_mask is not None:
                attn_mask = torch.zeros((batch_size, 1, total_seq), dtype=hidden_states.dtype, device=hidden_states.device)
                attn_mask[:, 0, :seq_txt] = encoder_hidden_states_mask
            else:
                attn_mask = None
            if not sage_safe:
                _STATS["attn_outlier_guard_hits"] += 1
            joint_query = qwen_mod.AttentionTensorContainer(joint_query.transpose(1, 2))
            joint_key = qwen_mod.AttentionTensorContainer(joint_key.transpose(1, 2))
            joint_value = qwen_mod.AttentionTensorContainer(joint_value.transpose(1, 2))
            joint_hidden_states = qwen_mod.optimized_attention_masked(
                joint_query,
                joint_key,
                joint_value,
                self.heads,
                attn_mask,
                transformer_options=transformer_options,
                skip_reshape=True,
                preferred_attention=self.comfy_attention,
                sm89_prechecked=sage_safe,
            )
            txt_attn_output = joint_hidden_states[:, :seq_txt, :]
            img_attn_output = joint_hidden_states[:, seq_txt:, :]

        img_attn_output = self.to_out[0](img_attn_output)
        img_attn_output = self.to_out[1](img_attn_output)
        txt_attn_output = self.to_add_out(txt_attn_output)

        return img_attn_output, txt_attn_output

    def _flag(name: str) -> bool:
        return os.environ.get(name, "1").strip().lower() not in ("0", "false", "off", "no")

    if _flag("SM89_PTX_MODEL_FWD") and _BLOCK_PREFETCH and getattr(orig_model_forward, "__name__", "") != "_forward_with_prefetch":
        qwen_mod.QwenImageTransformer2DModel._forward = ptx_qwen_model_forward
    if _flag("SM89_PTX_BLOCK_FWD"):
        qwen_mod.QwenImageTransformerBlock._apply_gate = ptx_apply_gate
        qwen_mod.QwenImageTransformerBlock.forward = ptx_block_forward
    if _flag("SM89_PTX_ATTN_FWD"):
        qwen_mod.Attention.forward = ptx_qwen_attn_forward


def _patch_qwen21_dit_fused() -> None:
    import comfy.ldm.qwen_image21.model as qwen21_mod
    import comfy.model_management as mm_mod
    import comfy.ops as ops_mod
    import comfy_kitchen.tensor.base as ck_base
    from .rust_bridge import STAT_CONVROT_GEMM, STAT_SPLIT_KV_ATTN, get_rust_lib

    orig_modulated_norm = qwen21_mod._modulated_norm
    orig_prefix_cached_attn = qwen21_mod.prefix_cached_attention
    orig_block_causal_attn = qwen21_mod.block_causal_attention
    orig_q21_block_forward = qwen21_mod.QwenImage21TransformerBlock.forward
    attn_mode = int(os.environ.get("SM89_PTX_ATTN_MODE", "1"))
    min_seq = int(os.environ.get("SM89_PTX_ATTN_MIN_SEQ", "256"))
    max_logit_lsb = float(os.environ.get("SM89_PTX_ATTN_MAX_LSB", "0.05"))
    convrot_enabled = os.environ.get("SM89_PTX_CONVROT", "1").strip().lower() not in ("0", "false", "off", "no")

    def _check_sage_safe_q21(q_nhd: torch.Tensor, k_nhd: torch.Tensor, key_obj: Any, dim_head: int) -> bool:
        blk_key = ("q21", id(key_obj), q_nhd.shape[2], dim_head)
        cached = _ATTN_SAFE_CACHE.get(blk_key)
        if cached is not None:
            return cached
        q_max = float(q_nhd.abs().amax().item())
        k_max = float(k_nhd.abs().amax().item())
        logit_lsb = (q_max * k_max * (dim_head ** -0.5)) / (127.0 * 127.0)
        safe = logit_lsb <= max_logit_lsb
        _ATTN_SAFE_CACHE[blk_key] = safe
        return safe

    _q21_state = {"disabled": False}

    def ptx_qwen21_modulated_norm(norm, x, scale, prefix_len, zero):
        if _is_enabled() and not _q21_state["disabled"] and not mm_mod.in_training and _is_sm89_cuda(x) and x.ndim == 3:
            try:
                s_prefix, s_target = scale
                b = x.shape[0]
                if s_target.shape[0] == 1 and b > 1:
                    s_target = s_target.expand(b, -1, -1)
                out = fused_adaln(x, s_target, None, eps=norm.eps)
                _STATS["adaln_ptx_hits"] += 1
                if prefix_len:
                    if s_prefix.shape[0] == 1 and b > 1:
                        s_prefix = s_prefix.expand(b, -1, -1)
                    out[:, :prefix_len] = fused_adaln(x[:, :prefix_len], s_prefix, None, eps=norm.eps)
                    _STATS["adaln_ptx_hits"] += 1
                return out
            except RuntimeError as e:
                if "aimdo memory compile error" in str(e):
                    _q21_state["disabled"] = True
                    logger.warning("[SM89 PTX] Qwen2.1 aimdo compile error in modulated_norm; falling back permanently")
                else:
                    raise
        return orig_modulated_norm(norm, x, scale, prefix_len, zero)

    class _SplitKVPrefixAttn:
        __slots__ = ("prefix_k", "prefix_v", "transformer_options")

        def __init__(self, prefix_k, prefix_v, transformer_options):
            self.prefix_k = prefix_k
            self.prefix_v = prefix_v
            self.transformer_options = transformer_options

        def run_raw(self, q, k, v, heads, preferred_attention=None):
            if (
                _is_enabled()
                and _is_sm89_cuda(q)
                and q.dtype == k.dtype == v.dtype == self.prefix_k.dtype
                and q.shape[3] in (64, 128)
                and q.shape[1] >= min_seq
                and (q.shape[2] % k.shape[2]) == 0
            ):
                key_obj = preferred_attention if preferred_attention is not None else self.transformer_options.get("block_index", 0)
                if _check_sage_safe_q21(q, k, key_obj, q.shape[3]):
                    _STATS["attn_ptx_hits"] += 1
                    get_rust_lib().sm89_rs_stat_inc(STAT_SPLIT_KV_ATTN, 1)
                    out = sage2pp_attention_split_kv(
                        q, self.prefix_k, self.prefix_v, k, v,
                        mode=attn_mode, layout_nhd=True, causal=False,
                    )
                    return out.reshape(q.shape[0], q.shape[1], heads * q.shape[3])
                _STATS["attn_outlier_guard_hits"] += 1
            # 安全退回原逻辑
            q_c = qwen21_mod.AttentionTensorContainer(q.flatten(2))
            k_c = qwen21_mod.AttentionTensorContainer(torch.cat([self.prefix_k, k], dim=1).flatten(2))
            v_c = qwen21_mod.AttentionTensorContainer(torch.cat([self.prefix_v, v], dim=1).flatten(2))
            return qwen21_mod.optimized_attention(
                q_c, k_c, v_c, heads,
                transformer_options=self.transformer_options,
                preferred_attention=preferred_attention,
            )

        def __call__(self, q, k, v, heads, preferred_attention=None):
            return self.run_raw(q.take(), k.take(), v.take(), heads, preferred_attention=preferred_attention)

    def ptx_prefix_cached_attention(prefix_k, prefix_v, transformer_options={}):
        if _is_enabled():
            return _SplitKVPrefixAttn(prefix_k, prefix_v, transformer_options)
        return orig_prefix_cached_attn(prefix_k, prefix_v, transformer_options)

    def ptx_block_causal_attention(segments, transformer_options={}, cache=None, block_index=0, prefix_len=0):
        if not _is_enabled():
            return orig_block_causal_attn(segments, transformer_options, cache, block_index, prefix_len)

        def attn(q, k, v, heads, preferred_attention=None):
            q_t, k_t, v_t = q.take(), k.take(), v.take()
            if cache is not None:
                cache.put(block_index, torch.stack([k_t[:, :prefix_len], v_t[:, :prefix_len]], dim=1))
            outs = []
            for i, (start, end, mask) in enumerate(segments):
                nq_seg = end - start
                can_sage = (
                    _is_sm89_cuda(q_t)
                    and q_t.dtype == k_t.dtype == v_t.dtype
                    and q_t.shape[3] in (64, 128)
                    and nq_seg >= 64
                    and end >= 64
                    and (q_t.shape[2] % k_t.shape[2]) == 0
                )
                if can_sage:
                    q_seg = q_t[:, start:end]
                    k_pre = k_t[:, :start] if start > 0 else None
                    v_pre = v_t[:, :start] if start > 0 else None
                    k_cur = k_t[:, start:end]
                    v_cur = v_t[:, start:end]
                    key_obj = preferred_attention if preferred_attention is not None else block_index
                    if _check_sage_safe_q21(q_seg, k_cur, key_obj, q_t.shape[3]):
                        _STATS["attn_ptx_hits"] += 1
                        get_rust_lib().sm89_rs_stat_inc(STAT_SPLIT_KV_ATTN, 1)
                        out_seg = sage2pp_attention_split_kv(
                            q_seg, k_pre, v_pre, k_cur, v_cur,
                            mode=attn_mode, layout_nhd=True, causal=(mask is not None),
                        ).reshape(q_t.shape[0], nq_seg, heads * q_t.shape[3])
                        outs.append(out_seg)
                        continue
                query = qwen21_mod.AttentionTensorContainer(q_t[:, start:end].flatten(2))
                key = qwen21_mod.AttentionTensorContainer(k_t[:, :end].flatten(2))
                value = qwen21_mod.AttentionTensorContainer(v_t[:, :end].flatten(2))
                outs.append(qwen21_mod.optimized_attention(
                    query, key, value, heads, mask=mask,
                    transformer_options=transformer_options, preferred_attention=preferred_attention,
                ))
            return torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]
        return attn

    def _is_fast_convrot_linear(mod) -> bool:
        return (
            getattr(mod, "quant_format", None) == "int8_tensorwise"
            and not getattr(mod, "_full_precision_mm", False)
            and not getattr(mod, "comfy_force_cast_weights", False)
            and getattr(mod, "pre_quant_scale", None) is None
            and len(getattr(mod, "weight_function", ())) == 0
            and len(getattr(mod, "bias_function", ())) == 0
            and isinstance(getattr(mod, "weight", None), ck_base.QuantizedTensor)
            and bool(getattr(mod.weight._params, "convrot", False))
            and int(getattr(mod.weight._params, "convrot_groupsize", 256)) == 256
            and not bool(getattr(mod.weight._params, "transposed", False))
        )

    from . import q21_bf16_cache
    _q21_blocks_tls = threading.local()
    orig_q21_model_fwd = qwen21_mod.QwenImage21Transformer2DModel._forward

    import comfy.model_prefetch as _mp_q21
    _orig_make_pq = _mp_q21.make_prefetch_queue

    def _sm89_q21_make_prefetch_queue(units, device, transformer_options):
        if _is_enabled() and q21_bf16_cache.is_enabled() and units:
            new_units = []
            changed = False
            for u in units:
                if isinstance(u, tuple) and u and isinstance(u[0], qwen21_mod.QwenImage21TransformerBlock):
                    if q21_bf16_cache.is_block_baked(u[0]):
                        # Strip baked DiT block so ComfyUI prefetches ONLY KVCache slots (0 NVMe/LoRA reads!)
                        rest = u[1:]
                        new_units.append(rest if len(rest) > 1 else (rest[0] if rest else None))
                        changed = True
                        continue
                elif isinstance(u, qwen21_mod.QwenImage21TransformerBlock) and q21_bf16_cache.is_block_baked(u):
                    new_units.append(None)
                    changed = True
                    continue
                new_units.append(u)
            if changed:
                units = new_units
        return _orig_make_pq(units, device, transformer_options)

    _mp_q21.make_prefetch_queue = _sm89_q21_make_prefetch_queue

    def ptx_q21_model_forward(self, x, *args, **kwargs):
        prev_blks = getattr(_q21_blocks_tls, "blocks", None)
        blks = self.transformer_blocks
        _q21_blocks_tls.blocks = blks
        if _is_enabled() and q21_bf16_cache.is_enabled() and x.is_cuda:
            q21_bf16_cache.prefetch_next_baked_block(blks, 0, x.device)
        try:
            return orig_q21_model_fwd(self, x, *args, **kwargs)
        finally:
            _q21_blocks_tls.blocks = prev_blks

    qwen21_mod.QwenImage21Transformer2DModel._forward = ptx_q21_model_forward

    def ptx_q21_block_forward(self, x, mod, pe, attn_fn, prefix_len, transformer_options={}):
        if (
            not _is_enabled()
            or _q21_state["disabled"]
            or mm_mod.in_training
            or not _is_sm89_cuda(x)
            or x.ndim != 3
            or (x.shape[-1] & 127) != 0
            or x.shape[-1] > 4096
            or transformer_options.get("patches", {}).get("attn1_patch")
        ):
            return orig_q21_block_forward(self, x, mod, pe, attn_fn, prefix_len, transformer_options)

        # Fast path A: Baked Per-Channel INT8 Pinned Cache for BF16/FP16 + LoRA QwenImage21
        bf16_ok = getattr(self, "_sm89_q21_bf16_eligible", None)
        if bf16_ok is None:
            bf16_ok = q21_bf16_cache.is_eligible_bf16_q21_block(self)
            self._sm89_q21_bf16_eligible = bf16_ok
        if bf16_ok and q21_bf16_cache.is_enabled():
            try:
                return q21_bf16_cache.forward_bf16_q21_block(
                    self, x, mod, pe, attn_fn, prefix_len, transformer_options,
                    getattr(_q21_blocks_tls, "blocks", None),
                    _SplitKVPrefixAttn, qwen21_mod, _STATS,
                )
            except RuntimeError as e:
                if "aimdo memory compile error" in str(e):
                    _q21_state["disabled"] = True
                    logger.warning("[SM89 PTX] Qwen2.1 aimdo compile error in bf16_block_forward; falling back permanently")
                    return orig_q21_block_forward(self, x, mod, pe, attn_fn, prefix_len, transformer_options)
                raise

        # Fast path B: Native ConvRot-256 INT8 checkpoint
        if not convrot_enabled or prefix_len != 0 or (x.shape[-1] & 255) != 0 or not self.img_mlp.fused:
            return orig_q21_block_forward(self, x, mod, pe, attn_fn, prefix_len, transformer_options)
        try:
            return _ptx_q21_block_forward_inner(self, x, mod, pe, attn_fn, prefix_len, transformer_options)
        except RuntimeError as e:
            if "aimdo memory compile error" in str(e):
                _q21_state["disabled"] = True
                logger.warning("[SM89 PTX] Qwen2.1 aimdo compile error in block_forward; falling back permanently")
                return orig_q21_block_forward(self, x, mod, pe, attn_fn, prefix_len, transformer_options)
            raise

    def _ptx_q21_block_forward_inner(self, x, mod, pe, attn_fn, prefix_len, transformer_options={}):

        attn = self.attn
        mlp = self.img_mlp
        fast_ok = getattr(self, "_sm89_q21_fast_convrot", None)
        if fast_ok is None:
            fast_ok = (
                _is_fast_convrot_linear(attn.to_q)
                and _is_fast_convrot_linear(attn.to_k)
                and _is_fast_convrot_linear(attn.to_v)
                and _is_fast_convrot_linear(attn.to_out[0])
                and _is_fast_convrot_linear(mlp.gate_up)
                and _is_fast_convrot_linear(mlp.out)
            )
            self._sm89_q21_fast_convrot = fast_ok
        if not fast_ok:
            return orig_q21_block_forward(self, x, mod, pe, attn_fn, prefix_len, transformer_options)

        scale1, gate1, scale2, gate2, _ = mod
        _, s1_t = scale1
        _, g1_t = gate1
        _, s2_t = scale2
        _, g2_t = gate2
        b, n, d = x.shape
        if s1_t.shape[0] == 1 and b > 1:
            s1_t = s1_t.expand(b, 1, d).contiguous()
        if s2_t.shape[0] == 1 and b > 1:
            s2_t = s2_t.expand(b, 1, d).contiguous()
        g1_seq = n if g1_t.shape[0] == b and b > 1 else 0
        g2_seq = n if g2_t.shape[0] == b and b > 1 else 0
        rs_lib = get_rust_lib()

        # 1. 单遍融合 AdaLN + ConvRot-256 + INT8，Q/K/V 三投影共享同一量化输入 (x_q, x_scale)
        xq1, xs1 = fused_adaln_convrot256_int8(x, s1_t, eps=self.img_norm1.eps)
        _STATS["adaln_ptx_hits"] += 1

        with ops_mod.CastBiasWeightContext(attn.to_q, x, offloadable=True, compute_dtype=x.dtype, want_requant=True) as (wq, bq):
            q = int8_w8a8_gemm_residual(xq1, xs1, wq._qdata, wq._params.scale, bq, x.dtype).view(b, n, attn.heads, -1)
        with ops_mod.CastBiasWeightContext(attn.to_k, x, offloadable=True, compute_dtype=x.dtype, want_requant=True) as (wk, bk):
            k = int8_w8a8_gemm_residual(xq1, xs1, wk._qdata, wk._params.scale, bk, x.dtype).view(b, n, attn.heads, -1)
        with ops_mod.CastBiasWeightContext(attn.to_v, x, offloadable=True, compute_dtype=x.dtype, want_requant=True) as (wv, bv):
            v = int8_w8a8_gemm_residual(xq1, xs1, wv._qdata, wv._params.scale, bv, x.dtype).view(b, n, attn.heads, -1)
        del xq1, xs1
        _STATS["int8_gemm_ptx_hits"] += 3
        rs_lib.sm89_rs_stat_inc(STAT_CONVROT_GEMM, 3)

        # 2. 单核双路融合 Q+K RMSNorm + RoPE
        q_scale_w, _, q_stream = ops_mod.cast_bias_weight(attn.norm_q, q, offloadable=True)
        k_scale_w, _, k_stream = ops_mod.cast_bias_weight(attn.norm_k, k, offloadable=True)
        q, k = fused_qk_rmsnorm_rope(q, k, q_scale_w, k_scale_w, pe, eps=attn.norm_q.eps)
        ops_mod.uncast_bias_weight(attn.norm_q, q_scale_w, None, q_stream)
        ops_mod.uncast_bias_weight(attn.norm_k, k_scale_w, None, k_stream)
        _STATS["rmsnorm_rope_ptx_hits"] += 1

        # 3. 零拷贝 Split-KV Sage2++ 注意力
        if isinstance(attn_fn, _SplitKVPrefixAttn):
            attn_out = attn_fn.run_raw(q, k, v, attn.heads, preferred_attention=attn.comfy_attention)
        else:
            attn_out = attn_fn(
                qwen21_mod.AttentionTensorContainer(q),
                qwen21_mod.AttentionTensorContainer(k),
                qwen21_mod.AttentionTensorContainer(v),
                attn.heads,
                preferred_attention=attn.comfy_attention,
            )
        del q, k, v

        # 4. to_out[0] + Epilogue 原地融合门控残差: x += g1_t * to_out(attn_out)
        with ops_mod.CastBiasWeightContext(attn.to_out[0], attn_out, offloadable=True, compute_dtype=x.dtype, want_requant=True) as (wo, bo):
            x = convrot256_int8_linear(
                attn_out, wo._qdata, wo._params.scale, bias=bo,
                swiglu=False, residual=x, gate=g1_t, gate_seq_len=g1_seq, inplace=True,
            )
        del attn_out
        _STATS["int8_gemm_ptx_hits"] += 1
        _STATS["gated_res_ptx_hits"] += 1
        rs_lib.sm89_rs_stat_inc(STAT_CONVROT_GEMM, 1)

        # 5. MLP: 单遍融合 AdaLN + ConvRot-256 -> gate_up -> 融合 SwiGLU+ConvRot-256 -> out+原地门控残差
        xq2, xs2 = fused_adaln_convrot256_int8(x, s2_t, eps=self.img_norm2.eps)
        _STATS["adaln_ptx_hits"] += 1
        with ops_mod.CastBiasWeightContext(mlp.gate_up, x, offloadable=True, compute_dtype=x.dtype, want_requant=True) as (wgu, bgu):
            h = int8_w8a8_gemm_residual(xq2, xs2, wgu._qdata, wgu._params.scale, bgu, x.dtype)
        del xq2, xs2
        with ops_mod.CastBiasWeightContext(mlp.out, h, offloadable=True, compute_dtype=x.dtype, want_requant=True) as (wd, bd):
            x = convrot256_int8_linear(
                h, wd._qdata, wd._params.scale, bias=bd,
                swiglu=True, residual=x, gate=g2_t, gate_seq_len=g2_seq, inplace=True,
            )
        del h
        _STATS["int8_gemm_ptx_hits"] += 2
        _STATS["swiglu_ptx_hits"] += 1
        _STATS["gated_res_ptx_hits"] += 1
        rs_lib.sm89_rs_stat_inc(STAT_CONVROT_GEMM, 2)

        if x.dtype == torch.float16:
            x.clamp_(-65504, 65504)
        return x

    qwen21_mod._modulated_norm = ptx_qwen21_modulated_norm
    qwen21_mod.prefix_cached_attention = ptx_prefix_cached_attention
    qwen21_mod.block_causal_attention = ptx_block_causal_attention
    qwen21_mod.QwenImage21TransformerBlock.forward = ptx_q21_block_forward


_PREFETCHED_FILES: set[str] = set()


def _patch_file_prefetch() -> None:
    import comfy.utils as utils_mod
    from .rust_bridge import STAT_FILE_PREFETCH, get_rust_lib, prefetch_file_pages

    orig_load_torch_file = utils_mod.load_torch_file

    def ptx_load_torch_file(ckpt, *args, **kwargs):
        if _is_enabled() and isinstance(ckpt, (str, os.PathLike)):
            path_str = os.fspath(ckpt)
            if path_str.lower().endswith(".safetensors") and path_str not in _PREFETCHED_FILES:
                try:
                    if os.path.getsize(path_str) >= 256 * 1024 * 1024:
                        _PREFETCHED_FILES.add(path_str)
                        if prefetch_file_pages(path_str, num_threads=8) == 0:
                            get_rust_lib().sm89_rs_stat_inc(STAT_FILE_PREFETCH, 1)
                except OSError:
                    pass
        return orig_load_torch_file(ckpt, *args, **kwargs)

    utils_mod.load_torch_file = ptx_load_torch_file
def _cleanup_all_runtime_caches() -> None:
    from . import direct_io, q21_bf16_cache
    from .prefetch_scheduler import clear_prefetch_caches
    from .rust_bridge import release_rust_buffers
    from .vae_fastpath import clear_vae_caches

    # CUDA 已进入错误状态时释放缓存会再次抛出，清理阶段不允许中断解释器
    for fn in (clear_resident_weight_cache, q21_bf16_cache.clear_cache, clear_workspace_cache,
               clear_vae_caches, clear_prefetch_caches, direct_io.reset_mflash_tracking, release_rust_buffers):
        try:
            fn()
        except Exception:
            logger.warning("sm89 cache release failed: %s", getattr(fn, "__name__", fn), exc_info=True)


def _shutdown_on_exit() -> None:
    _cleanup_all_runtime_caches()
    try:
        from .rust_bridge import get_rust_lib
        get_rust_lib().sm89_rs_mflash_shutdown()
    except Exception:
        pass


def _patch_qwen_cfg_batching() -> None:
    if os.environ.get("SM89_PTX_CFG_BATCH", "1").strip().lower() in ("0", "false", "off", "no"):
        return
    import comfy.conds as cconds
    import comfy.model_base as cbase
    import comfy.samplers as csamp

    orig_calc_cond_batch = csamp._calc_cond_batch

    def sm89_qwen_calc_cond_batch(model, conds, x_in, timestep, model_options):
        if _is_enabled() and type(model) is cbase.QwenImage and len(conds) > 1:
            max_len = 0
            all_have_ca = True
            for clist in conds:
                if not clist:
                    continue
                for c in clist:
                    mc = c.get("model_conds") or {}
                    ca = mc.get("c_crossattn")
                    if ca is None or not hasattr(ca, "cond") or ca.cond.ndim != 3:
                        all_have_ca = False
                        break
                    max_len = max(max_len, ca.cond.shape[1])
            if all_have_ca and max_len > 0:
                need_pad = any(
                    c["model_conds"]["c_crossattn"].cond.shape[1] != max_len
                    for clist in conds if clist
                    for c in clist
                )
                if need_pad:
                    new_conds = []
                    for clist in conds:
                        if not clist:
                            new_conds.append(clist)
                            continue
                        nlist = []
                        for c in clist:
                            c2 = c.copy()
                            mc = c["model_conds"].copy()
                            ca_t = mc["c_crossattn"].cond
                            b_c, l_c, d_c = ca_t.shape
                            orig_mask = mc.get("attention_mask")
                            m_t = orig_mask.cond if orig_mask is not None else torch.ones((b_c, l_c), dtype=torch.int64, device=ca_t.device)
                            if l_c < max_len:
                                pad_ca = torch.zeros((b_c, max_len - l_c, d_c), dtype=ca_t.dtype, device=ca_t.device)
                                ca_t = torch.cat([ca_t, pad_ca], dim=1)
                                pad_m = torch.zeros((b_c, max_len - l_c), dtype=m_t.dtype, device=m_t.device)
                                m_t = torch.cat([m_t, pad_m], dim=1)
                            mc["c_crossattn"] = cconds.CONDRegular(ca_t)
                            mc["attention_mask"] = cconds.CONDRegular(m_t)
                            c2["model_conds"] = mc
                            nlist.append(c2)
                        new_conds.append(nlist)
                    conds = new_conds
        return orig_calc_cond_batch(model, conds, x_in, timestep, model_options)

    csamp._calc_cond_batch = sm89_qwen_calc_cond_batch
    logger.info("[SM89 PTX] QwenImage lossless CFG variable-length batching installed")


def _patch_mflash_lookahead() -> None:
    from . import direct_io
    lookahead = int(os.environ.get("SM89_MFLASH_LOOKAHEAD", "2"))
    if lookahead <= 0:
        return

    import comfy.ldm.qwen_image.model as qmod
    orig_q_fwd = qmod.QwenImageTransformer2DModel._forward
    orig_q_blk = qmod.QwenImageTransformerBlock.forward
    q_tls = threading.local()

    def mflash_q_blk_fwd(self, *a, **kw):
        blks = getattr(q_tls, "blocks", None)
        if blks is not None and _is_enabled():
            to = kw.get("transformer_options") if "transformer_options" in kw else (a[6] if len(a) > 6 else None)
            if isinstance(to, dict) and "block_index" in to:
                direct_io.prefetch_block_ahead(blks, int(to["block_index"]), lookahead=lookahead)
        return orig_q_blk(self, *a, **kw)

    def mflash_q_model_fwd(self, *a, **kw):
        if not _is_enabled():
            return orig_q_fwd(self, *a, **kw)
        prev = getattr(q_tls, "blocks", None)
        blks = self.transformer_blocks
        q_tls.blocks = blks
        direct_io.prefetch_block_ahead(blks, -1, lookahead=lookahead)
        try:
            return orig_q_fwd(self, *a, **kw)
        finally:
            q_tls.blocks = prev
            direct_io.notify_forward_end()

    qmod.QwenImageTransformerBlock.forward = mflash_q_blk_fwd
    qmod.QwenImageTransformer2DModel._forward = mflash_q_model_fwd

    try:
        import comfy.ldm.qwen_image21.model as q21mod
        orig_q21_fwd = q21mod.QwenImage21Transformer2DModel._forward
        orig_q21_blk = q21mod.QwenImage21TransformerBlock.forward
        q21_tls = threading.local()

        def mflash_q21_blk_fwd(self, *a, **kw):
            blks = getattr(q21_tls, "blocks", None)
            if blks is not None and _is_enabled():
                from . import q21_bf16_cache
                if not q21_bf16_cache.all_blocks_baked(blks):
                    to = kw.get("transformer_options") if "transformer_options" in kw else (a[5] if len(a) > 5 else None)
                    if isinstance(to, dict) and "block_index" in to:
                        direct_io.prefetch_block_ahead(blks, int(to["block_index"]), lookahead=lookahead)
            return orig_q21_blk(self, *a, **kw)

        def mflash_q21_model_fwd(self, *a, **kw):
            if not _is_enabled():
                return orig_q21_fwd(self, *a, **kw)
            from . import q21_bf16_cache
            prev = getattr(q21_tls, "blocks", None)
            blks = self.transformer_blocks
            q21_tls.blocks = blks
            if not q21_bf16_cache.all_blocks_baked(blks):
                direct_io.prefetch_block_ahead(blks, -1, lookahead=lookahead)
            try:
                return orig_q21_fwd(self, *a, **kw)
            finally:
                q21_tls.blocks = prev
                direct_io.notify_forward_end()

        q21mod.QwenImage21TransformerBlock.forward = mflash_q21_blk_fwd
        q21mod.QwenImage21Transformer2DModel._forward = mflash_q21_model_fwd
    except Exception:
        pass
    logger.info("[SM89 MFlashKV] 2-block lookahead hooks installed (lookahead=%d)", lookahead)


def _patch_memory_lifecycle() -> None:
    import comfy.model_management as mm_mod

    orig_unload_all = mm_mod.unload_all_models

    def ptx_unload_all_models():
        _cleanup_all_runtime_caches()
        return orig_unload_all()

    mm_mod.unload_all_models = ptx_unload_all_models
    atexit.register(_shutdown_on_exit)
# 线程安全：通过 _INSTALL_LOCK 保证 ComfyUI 启动与重复导入时的幂等安装
def install() -> bool:
    global _INSTALLED
    if not _is_enabled():
        logger.info("[SM89 PTX Engine] 已通过环境变量 SM89_PTX_ENGINE=0 禁用")
        return False

    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability()
    if cap < (8, 9):
        logger.warning(f"[SM89 PTX Engine] 当前 GPU 算力 {cap} < sm_89，跳过安装")
        return False

    with _INSTALL_LOCK:
        if _INSTALLED:
            return True
        from .prefetch_scheduler import patch_prefetch_and_scheduler
        from .rust_bridge import get_rust_lib
        from .vae_fastpath import patch_vae_fastpath

        # 1. 加载 CUDA/PTX 内核 DLL 与 Rust 原生运行时 DLL，并配置 L2 持久化缓存预算
        get_lib()
        get_rust_lib()
        l2_mb = int(os.environ.get("SM89_PTX_L2_PERSIST_MB", "20"))
        if l2_mb > 0:
            configure_l2_persist(l2_mb)
        _patch_memory_lifecycle()
        mflash_on = os.environ.get("SM89_MFLASH_IO", os.environ.get("SM89_DIRECT_IO", "1")).strip().lower() not in ("0", "false", "off", "no")
        if mflash_on:
            from . import direct_io, q21_bf16_cache
            direct_io.install()
            direct_io.register_skip_pin_predicate(q21_bf16_cache.should_skip_comfy_pin)
        else:
            _patch_file_prefetch()
        _patch_attention()
        _patch_gemm_and_swiglu()
        _patch_qwen_image_dit_fused()
        _patch_qwen21_dit_fused()
        _patch_qwen_cfg_batching()
        if mflash_on:
            _patch_mflash_lookahead()
        patch_vae_fastpath()
        patch_prefetch_and_scheduler()
        _INSTALLED = True
        logger.info(
            "[SM89 PTX Engine] 已激活完整底层加速: "
            "ConvRot-256 W8A8+QKV共享+门控残差 | Split-KV零拷贝+Causal Sage2++ | "
            "WanVAE SM89 Conv3x3+Unpatchify | Rust运行时(Pinned D2H/Event/并行预读) | Qwen2.1 CUDA Graph",
        )
        return True

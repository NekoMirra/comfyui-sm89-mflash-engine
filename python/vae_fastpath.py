import contextlib
import logging
import os
import threading
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import (
    DTYPE_BF16,
    DTYPE_FP16,
    _pause_malloc_graph_ctx,
    vae_conv3x3_nhwc,
    vae_dupup2d_add,
    vae_rmsnorm_silu,
)
from .rust_bridge import (
    STAT_VAE_CONV2D_NHWC,
    STAT_VAE_CONV3X3_PTX,
    STAT_VAE_DUPUP_ADD,
    STAT_VAE_PINNED_D2H,
    STAT_VAE_RMSNORM_SILU,
    get_rust_lib,
    mem_get_info_fast,
    vae_postprocess_and_d2h,
    vae_unpatchify_postprocess_and_d2h,
)

logger = logging.getLogger("sm89_ptx_engine.vae")

# 缓存单图 T=1 2D NHWC 卷积权重与 1D gamma/bias（随 unload_all_models 统一释放）
_VAE_WEIGHT_CACHE_LOCK = threading.Lock()
_VAE_CONV2D_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
_VAE_NORM_CACHE: dict[tuple[int, int, int], tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = {}
_VAE_POST_TMP_BUF: dict[int, torch.Tensor] = {}


def clear_vae_caches() -> None:
    with _VAE_WEIGHT_CACHE_LOCK:
        _VAE_CONV2D_CACHE.clear()
        _VAE_NORM_CACHE.clear()
        _VAE_POST_TMP_BUF.clear()


def _vae_fast_enabled() -> bool:
    if os.environ.get("SM89_PTX_ENGINE", "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    return os.environ.get("SM89_PTX_VAE_FAST", "1").strip().lower() not in ("0", "false", "off", "no")


def _get_conv2d_nhwc_params(
    conv_mod: nn.Module,
    x_nhwc: torch.Tensor,
    is_causal3d: bool,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    import comfy.ops as ops_mod

    with ops_mod.CastBiasWeightContext(conv_mod, x_nhwc, offloadable=True) as (w, b):
        v_sig = getattr(conv_mod, "_v_signature", None)
        can_cache = (
            not getattr(conv_mod, "weight_function", None)
            and not getattr(conv_mod, "bias_function", None)
            and (v_sig is not None or not getattr(conv_mod, "comfy_cast_weights", False))
        )
        dtype_id = 1 if x_nhwc.dtype == torch.bfloat16 else 0
        key = (id(conv_mod), w.data_ptr(), id(v_sig) if v_sig is not None else 0, dtype_id)
        if can_cache:
            with _VAE_WEIGHT_CACHE_LOCK:
                hit = _VAE_CONV2D_CACHE.get(key)
                if hit is not None:
                    return hit

        w2d = w[:, :, -1, :, :] if is_causal3d else w
        if w2d.dtype != x_nhwc.dtype or w2d.device != x_nhwc.device:
            w2d = w2d.to(device=x_nhwc.device, dtype=x_nhwc.dtype)
        with _pause_malloc_graph_ctx():
            w2d = w2d.contiguous(memory_format=torch.channels_last)
            b_c = None
            if b is not None:
                b_c = b if (b.dtype == x_nhwc.dtype and b.device == x_nhwc.device and b.is_contiguous()) else b.to(device=x_nhwc.device, dtype=x_nhwc.dtype).contiguous()

        if can_cache:
            with _VAE_WEIGHT_CACHE_LOCK:
                if len(_VAE_CONV2D_CACHE) > 256:
                    _VAE_CONV2D_CACHE.clear()
                _VAE_CONV2D_CACHE[key] = (w2d, b_c)
        return w2d, b_c


def _get_norm_1d_params(
    norm_mod: nn.Module,
    x: torch.Tensor,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    gamma = getattr(norm_mod, "gamma", None)
    bias = getattr(norm_mod, "bias", None)
    g_ptr = gamma.data_ptr() if gamma is not None else 0
    dtype_id = 1 if x.dtype == torch.bfloat16 else 0
    key = (id(norm_mod), g_ptr, dtype_id)
    with _VAE_WEIGHT_CACHE_LOCK:
        hit = _VAE_NORM_CACHE.get(key)
        if hit is not None and (hit[0] is None or hit[0].device == x.device):
            return hit

    g_1d = None
    if gamma is not None:
        g_1d = gamma.detach().reshape(-1).to(device=x.device, dtype=x.dtype).contiguous()
    b_1d = None
    if bias is not None:
        b_1d = bias.detach().reshape(-1).to(device=x.device, dtype=x.dtype).contiguous()

    with _VAE_WEIGHT_CACHE_LOCK:
        if len(_VAE_NORM_CACHE) > 256:
            _VAE_NORM_CACHE.clear()
        _VAE_NORM_CACHE[key] = (g_1d, b_1d)
    return g_1d, b_1d


def _vae_conv3x3_ptx_enabled() -> bool:
    return os.environ.get("SM89_PTX_VAE_CONV3X3", "1").strip().lower() not in ("0", "false", "off", "no")


def _conv2d_nhwc_exec(
    conv_mod: nn.Module,
    x_nhwc: torch.Tensor,
    is_causal3d: bool,
    residual: Optional[torch.Tensor] = None,
    upsample2x: bool = False,
) -> torch.Tensor:
    w2d, b_c = _get_conv2d_nhwc_params(conv_mod, x_nhwc, is_causal3d=is_causal3d)
    if is_causal3d:
        pad = (conv_mod.padding[1], conv_mod.padding[2])
        stride = (conv_mod.stride[1], conv_mod.stride[2])
        dilation = (conv_mod.dilation[1], conv_mod.dilation[2])
    else:
        pad = conv_mod.padding
        stride = conv_mod.stride
        dilation = conv_mod.dilation
    can_ptx3x3 = (
        _vae_conv3x3_ptx_enabled()
        and w2d.shape[2] == 3
        and w2d.shape[3] == 3
        and pad == (1, 1)
        and stride == (1, 1)
        and dilation == (1, 1)
        and conv_mod.groups == 1
        and (x_nhwc.shape[1] & 7) == 0
    )
    if can_ptx3x3:
        get_rust_lib().sm89_rs_stat_inc(STAT_VAE_CONV3X3_PTX, 1)
        return vae_conv3x3_nhwc(x_nhwc, w2d, b_c, residual=residual, upsample2x=upsample2x)

    if upsample2x:
        x_in = F.interpolate(x_nhwc, scale_factor=(2.0, 2.0), mode="nearest-exact")
        if not x_in.is_contiguous(memory_format=torch.channels_last):
            x_in = x_in.contiguous(memory_format=torch.channels_last)
    else:
        x_in = x_nhwc
    get_rust_lib().sm89_rs_stat_inc(STAT_VAE_CONV2D_NHWC, 1)
    out = torch.cudnn_convolution(
        x_in, w2d, pad, stride, dilation, conv_mod.groups,
        benchmark=False, deterministic=False, allow_tf32=True,
    )
    if b_c is not None:
        out.add_(b_c.reshape(1, -1, 1, 1))
    if residual is not None:
        out.add_(residual)
    return out


def _adaptive_strip_elems(x: torch.Tensor, scale: int) -> int:
    override = os.environ.get("SM89_PTX_VAE_STRIP_ELEMS")
    if override is not None:
        return max(2 ** 23, int(override))
    try:
        free_b, _ = mem_get_info_fast()
    except Exception:
        free_b, _ = torch.cuda.mem_get_info(x.device)
    if _vae_conv3x3_ptx_enabled() and free_b >= 2_200_000_000:
        return 2 ** 27
    if free_b >= 2_400_000_000:
        return 2 ** 25
    return 2 ** 24

def _strip_apply_nhwc(fn, x: torch.Tensor, scale: int = 1, halo: int = 1, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    strip_elems = _adaptive_strip_elems(x, scale)
    n = -(-x.numel() * scale * scale // strip_elems)
    if n <= 1 and out is None:
        return fn(x)
    add = out is not None
    size = x.shape[-2]
    step = -(-size // n)
    for a in range(0, size, step):
        b = min(size, a + step)
        lo = max(0, a - halo)
        sub = x.narrow(-2, lo, min(size, b + halo) - lo)
        y = fn(sub).narrow(-2, (a - lo) * scale, (b - a) * scale)
        if out is None:
            out = torch.empty(
                (*y.shape[:-2], size * scale, y.shape[-1]),
                dtype=y.dtype,
                device=y.device,
                memory_format=torch.channels_last if y.ndim == 4 else torch.contiguous_format,
            )
        dst = out.narrow(-2, a * scale, (b - a) * scale)
        if add:
            dst.add_(y)
        else:
            dst.copy_(y)
    return out


def _run_wan22_residual_nhwc(res_blk: nn.Module, x_nhwc: torch.Tensor) -> torch.Tensor:
    # ResidualBlock.residual 结构: [RMS_norm, SiLU, conv3x3, RMS_norm, SiLU, Dropout, conv3x3]
    def _body(s: torch.Tensor) -> torch.Tensor:
        layers = res_blk.residual
        g0, b0 = _get_norm_1d_params(layers[0], s)
        h = vae_rmsnorm_silu(s, g0, b0, apply_silu=True)
        get_rust_lib().sm89_rs_stat_inc(STAT_VAE_RMSNORM_SILU, 1)

        h = _conv2d_nhwc_exec(layers[2], h, is_causal3d=True)

        g1, b1 = _get_norm_1d_params(layers[3], h)
        h = vae_rmsnorm_silu(h, g1, b1, apply_silu=True)
        get_rust_lib().sm89_rs_stat_inc(STAT_VAE_RMSNORM_SILU, 1)

        if isinstance(res_blk.shortcut, nn.Identity):
            h = _conv2d_nhwc_exec(layers[6], h, is_causal3d=True, residual=s)
        else:
            sc = _conv2d_nhwc_exec(res_blk.shortcut, s, is_causal3d=True)
            h = _conv2d_nhwc_exec(layers[6], h, is_causal3d=True, residual=sc)
        return h

    return _strip_apply_nhwc(_body, x_nhwc, scale=1, halo=2)


def _run_wan22_attention_nhwc(attn_blk: nn.Module, x_nhwc: torch.Tensor) -> torch.Tensor:
    # AttentionBlock 在 64x64 瓶颈层仅 1 次调用，融合 RMS_norm 后走 2D NHWC to_qkv/proj
    identity = x_nhwc
    g, b = _get_norm_1d_params(attn_blk.norm, x_nhwc)
    h = vae_rmsnorm_silu(x_nhwc, g, b, apply_silu=False)
    get_rust_lib().sm89_rs_stat_inc(STAT_VAE_RMSNORM_SILU, 1)

    qkv = _conv2d_nhwc_exec(attn_blk.to_qkv, h, is_causal3d=False)
    bsz, c3, hh, ww = qkv.shape
    c = c3 // 3
    q, k, v = qkv.contiguous().reshape(bsz, 3, c, hh * ww).unbind(1)
    q = q.transpose(1, 2).unsqueeze(1)
    k = k.transpose(1, 2).unsqueeze(1)
    v = v.transpose(1, 2).unsqueeze(1)
    out = F.scaled_dot_product_attention(q, k, v).squeeze(1).transpose(1, 2).reshape(bsz, c, hh, ww)
    out = out.contiguous(memory_format=torch.channels_last)
    out = _conv2d_nhwc_exec(attn_blk.proj, out, is_causal3d=False)
    return out.add_(identity)


def _run_wan22_resample_nhwc(rs_mod: nn.Module, x_nhwc: torch.Tensor) -> torch.Tensor:
    mode = rs_mod.mode
    if mode not in ("upsample2d", "upsample3d"):
        return x_nhwc

    # 单图 feat_cache=None 时，upsample3d 与 upsample2d 均执行 nearest-exact 2x + Conv2d(3x3, pad=1)
    conv2d_layer = rs_mod.resample[1]

    def _up(s: torch.Tensor) -> torch.Tensor:
        return _conv2d_nhwc_exec(conv2d_layer, s, is_causal3d=False, upsample2x=True)

    return _strip_apply_nhwc(_up, x_nhwc, scale=2, halo=1)


def _run_wan22_up_block_nhwc(up_blk: nn.Module, x_nhwc: torch.Tensor, first_chunk: bool) -> torch.Tensor:
    import comfy.ldm.wan.vae2_2 as w22

    x_main = x_nhwc
    for module in up_blk.upsamples:
        if isinstance(module, w22.ResidualBlock):
            x_main = _run_wan22_residual_nhwc(module, x_main)
        elif isinstance(module, w22.Resample):
            x_main = _run_wan22_resample_nhwc(module, x_main)
        else:
            x_main = module(x_main.unsqueeze(2)).squeeze(2).contiguous(memory_format=torch.channels_last)

    if up_blk.avg_shortcut is not None:
        sc = up_blk.avg_shortcut
        vae_dupup2d_add(
            x_nhwc,
            x_main,
            c_out=sc.out_channels,
            factor_t=sc.factor_t,
            factor_s=sc.factor_s,
            first_chunk=first_chunk,
        )
        get_rust_lib().sm89_rs_stat_inc(STAT_VAE_DUPUP_ADD, 1)
    return x_main


def _wan22_decode_single_image_nhwc(
    vae_model: nn.Module,
    z_4d: torch.Tensor,
    skip_unpatchify: bool = False,
) -> torch.Tensor:
    import comfy.ldm.wan.vae2_2 as w22

    x = z_4d.contiguous(memory_format=torch.channels_last)
    x = _conv2d_nhwc_exec(vae_model.conv2, x, is_causal3d=True)
    dec = vae_model.decoder
    x = _conv2d_nhwc_exec(dec.conv1, x, is_causal3d=True)

    for layer in dec.middle:
        if isinstance(layer, w22.ResidualBlock):
            x = _run_wan22_residual_nhwc(layer, x)
        elif isinstance(layer, w22.AttentionBlock):
            x = _run_wan22_attention_nhwc(layer, x)
        else:
            x = layer(x.unsqueeze(2)).squeeze(2).contiguous(memory_format=torch.channels_last)

    for layer in dec.upsamples:
        if isinstance(layer, w22.Up_ResidualBlock):
            x = _run_wan22_up_block_nhwc(layer, x, first_chunk=True)
        else:
            x = layer(x.unsqueeze(2), first_chunk=True).squeeze(2).contiguous(memory_format=torch.channels_last)

    # head: [RMS_norm, SiLU, conv3x3]
    g_h, b_h = _get_norm_1d_params(dec.head[0], x)
    x = vae_rmsnorm_silu(x, g_h, b_h, apply_silu=True)
    get_rust_lib().sm89_rs_stat_inc(STAT_VAE_RMSNORM_SILU, 1)
    x = _conv2d_nhwc_exec(dec.head[2], x, is_causal3d=True)

    if skip_unpatchify or vae_model.patch_size == 1:
        return x
    p = vae_model.patch_size
    b, cp2, h, w = x.shape
    c = cp2 // (p * p)
    x_nchw = x.contiguous()
    out = x_nchw.view(b, c, p, p, h, w).permute(0, 1, 4, 3, 5, 2).contiguous().view(b, c, h * p, w * p)
    return out

def _get_post_tmp_buf(device: torch.device, numel: int) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _VAE_POST_TMP_BUF.get(dev_idx)
    if buf is None or buf.numel() < numel:
        with _pause_malloc_graph_ctx():
            buf = torch.empty((numel,), dtype=torch.float32, device=device)
        _VAE_POST_TMP_BUF[dev_idx] = buf
    return buf

def patch_vae_fastpath() -> None:
    import comfy.ldm.wan.vae as w21
    import comfy.ldm.wan.vae2_2 as w22
    import comfy.model_management as mm
    import comfy.sd as sd_mod

    orig_wan22_decode = w22.WanVAE.decode

    def ptx_wan22_decode(self, z):
        if (
            _vae_fast_enabled()
            and z.ndim == 4
            and z.is_cuda
            and z.dtype in (torch.float16, torch.bfloat16)
            and not mm.in_training
        ):
            return _wan22_decode_single_image_nhwc(self, z)
        return orig_wan22_decode(self, z)

    w22.WanVAE.decode = ptx_wan22_decode

    orig_rms_forward = w21.RMS_norm.forward

    def ptx_wan_rms_forward(self, x):
        if (
            _vae_fast_enabled()
            and self.channel_first
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
            and x.ndim in (4, 5)
            and (x.ndim == 4 or x.shape[2] == 1)
        ):
            g_1d, b_1d = _get_norm_1d_params(self, x)
            if x.ndim == 5:
                y4 = vae_rmsnorm_silu(x.squeeze(2), g_1d, b_1d, apply_silu=False)
                get_rust_lib().sm89_rs_stat_inc(STAT_VAE_RMSNORM_SILU, 1)
                return y4.unsqueeze(2)
            get_rust_lib().sm89_rs_stat_inc(STAT_VAE_RMSNORM_SILU, 1)
            return vae_rmsnorm_silu(x, g_1d, b_1d, apply_silu=False)
        return orig_rms_forward(self, x)

    w21.RMS_norm.forward = ptx_wan_rms_forward

    orig_sd_decode = sd_mod.VAE.decode

    def ptx_sd_vae_decode(self, samples_in, vae_options={}):
        if (
            not _vae_fast_enabled()
            or not isinstance(self.first_stage_model, (w22.WanVAE, w21.WanVAE))
            or self.output_device.type != "cpu"
            or self.vae_output_dtype() != torch.float32
            or getattr(self.first_stage_model, "comfy_has_chunked_io", False)
            or self.vae_dtype not in (torch.float16, torch.bfloat16)
            or samples_in.ndim not in (4, 5)
            or (samples_in.ndim == 5 and self.latent_dim != 2)
        ):
            return orig_sd_decode(self, samples_in, vae_options=vae_options)

        self.throw_exception_if_invalid()
        s_in = samples_in[:, :, 0] if (self.latent_dim == 2 and samples_in.ndim == 5) else samples_in
        if s_in.ndim != 4:
            return orig_sd_decode(self, samples_in, vae_options=vae_options)

        with mm.cuda_device_context(self.device):
            try:
                memory_used = self.memory_used_decode(s_in.shape, self.vae_dtype)
                with _pause_malloc_graph_ctx():
                    mm.load_models_gpu([self.patcher], memory_required=memory_used, force_full_load=self.disable_offload)
                free_memory = self.patcher.get_free_memory(self.device)
                if getattr(self.first_stage_model, "comfy_decode_estimate_is_reliable", False) and memory_used > free_memory:
                    return orig_sd_decode(self, samples_in, vae_options=vae_options)

                batch_number = max(1, int(free_memory / memory_used))
                pixel_samples = None
                for x in range(0, s_in.shape[0], batch_number):
                    samples = s_in[x:x + batch_number].to(device=self.device, dtype=self.vae_dtype, non_blocking=True)
                    use_fused_unpatch = (
                        isinstance(self.first_stage_model, w22.WanVAE)
                        and not vae_options
                        and samples.ndim == 4
                        and samples.is_cuda
                        and samples.dtype in (torch.float16, torch.bfloat16)
                        and getattr(self.first_stage_model, "patch_size", 1) > 1
                    )
                    if use_fused_unpatch:
                        out_gpu = _wan22_decode_single_image_nhwc(self.first_stage_model, samples, skip_unpatchify=True)
                        src_c = out_gpu if out_gpu.is_contiguous(memory_format=torch.channels_last) else out_gpu.contiguous(memory_format=torch.channels_last)
                        p = int(self.first_stage_model.patch_size)
                        b, cp2, h_in, w_in = src_c.shape
                        c_out = cp2 // (p * p)
                        h_out, w_out = h_in * p, w_in * p
                        if pixel_samples is None:
                            pixel_samples = torch.empty((s_in.shape[0], h_out, w_out, c_out), device=self.output_device, dtype=torch.float32)
                        dst_slice = pixel_samples[x:x + b]
                        tmp_f32 = _get_post_tmp_buf(src_c.device, b * c_out * h_out * w_out)
                        dtype_code = DTYPE_BF16 if src_c.dtype == torch.bfloat16 else DTYPE_FP16
                        vae_unpatchify_postprocess_and_d2h(src_c, tmp_f32, dst_slice, patch_size=p, dtype_code=dtype_code)
                        get_rust_lib().sm89_rs_stat_inc(STAT_VAE_PINNED_D2H, 1)
                        continue
                    out_gpu = self.first_stage_model.decode(samples, **vae_options)
                    if out_gpu.ndim == 4 and out_gpu.is_cuda and out_gpu.dtype in (torch.float16, torch.bfloat16):
                        in_nhwc = out_gpu.is_contiguous(memory_format=torch.channels_last) and not out_gpu.is_contiguous()
                        src_c = out_gpu if (in_nhwc or out_gpu.is_contiguous()) else out_gpu.contiguous()
                        b, c, h, w = src_c.shape
                        if pixel_samples is None:
                            pixel_samples = torch.empty((s_in.shape[0], h, w, c), device=self.output_device, dtype=torch.float32)
                        dst_slice = pixel_samples[x:x + b]
                        tmp_f32 = _get_post_tmp_buf(src_c.device, b * c * h * w)
                        dtype_code = DTYPE_BF16 if src_c.dtype == torch.bfloat16 else DTYPE_FP16
                        vae_postprocess_and_d2h(src_c, tmp_f32, dst_slice, in_nhwc=in_nhwc, dtype_code=dtype_code)
                        get_rust_lib().sm89_rs_stat_inc(STAT_VAE_PINNED_D2H, 1)
                    else:
                        out_cpu = out_gpu.to(device=self.output_device, dtype=torch.float32, copy=True)
                        self.process_output(out_cpu)
                        out_nhwc = out_cpu.movedim(1, -1).contiguous()
                        if pixel_samples is None:
                            pixel_samples = torch.empty((s_in.shape[0],) + tuple(out_nhwc.shape[1:]), device=self.output_device, dtype=torch.float32)
                        pixel_samples[x:x + out_nhwc.shape[0]].copy_(out_nhwc)
                return pixel_samples
            except Exception as e:
                mm.raise_non_oom(e)
                return orig_sd_decode(self, samples_in, vae_options=vae_options)

    sd_mod.VAE.decode = ptx_sd_vae_decode

import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ENGINE_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = Path(os.environ.get("COMFYUI_DIR", str(ENGINE_ROOT.parents[1])))
sys.path.insert(0, str(ENGINE_ROOT))
sys.path.insert(0, str(COMFY_ROOT))

import comfy_kitchen as ck
from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation, _rotate_weight

from python import (
    DTYPE_BF16,
    convrot256_int8_linear,
    fused_adaln_convrot256_int8,
    fused_qk_rmsnorm_rope,
    int8_w8a8_gemm_residual,
    quantize_rowwise_convrot256_int8,
    sage2pp_attention_split_kv,
    vae_conv3x3_nhwc,
)
from python.rust_bridge import (
    prefetch_file_pages,
    vae_unpatchify_postprocess_and_d2h,
)


def bench_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def cos_psnr(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    af = a.float().flatten()
    bf = b.float().flatten()
    cos = float(F.cosine_similarity(af, bf, dim=0).item())
    mse = float(torch.mean((af - bf) ** 2).item())
    scale = float(af.abs().amax().item())
    psnr = 10.0 * math.log10((max(scale, 1e-6) ** 2) / max(mse, 1e-12))
    max_d = float((af - bf).abs().max().item())
    return cos, psnr, max_d


def test_p0_1_convrot() -> None:
    print("=== [P0-1] ConvRot-256 + AdaLN + SwiGLU + Gated-Residual GEMM ===")
    torch.manual_seed(42)
    dev = torch.device("cuda")
    h256 = _build_hadamard(256, device=dev, dtype=torch.float32)

    # 1. 普通 ConvRot-256 Linear 与 comfy_kitchen 对照
    for m, k, n in [(4096, 4096, 4096), (4096, 4096, 12288), (64, 4096, 4096)]:
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        w_f = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.02
        w_rot = _rotate_weight(w_f.float(), h256, 256)
        w_scale = (w_rot.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-6).squeeze(1).contiguous()
        w_q = (w_rot / w_scale[:, None]).round().clamp(-127, 127).to(torch.int8).contiguous()

        ref = ck.int8_linear(x, w_q, w_scale, None, torch.bfloat16, convrot=True, convrot_groupsize=256)
        out = convrot256_int8_linear(x, w_q, w_scale)
        cos, psnr, md = cos_psnr(ref, out)
        t_ref = bench_ms(lambda: ck.int8_linear(x, w_q, w_scale, None, torch.bfloat16, convrot=True, convrot_groupsize=256))
        t_ptx = bench_ms(lambda: convrot256_int8_linear(x, w_q, w_scale))
        print(f"  Linear ({m}x{k}x{n}): cos={cos:.6f} psnr={psnr:.1f}dB max_d={md:.4f} | ck={t_ref:.2f}ms vs PTX={t_ptx:.2f}ms ({t_ref/t_ptx:.2f}x)")
        assert cos > 0.9995, f"ConvRot Linear 精度异常: {cos}"

    # 2. QKV 共享 AdaLN+ConvRot-256 量化对比 3 次独立 comfy_kitchen
    b, seq, d = 2, 4096, 4096
    x3 = torch.randn((b, seq, d), dtype=torch.bfloat16, device=dev)
    s1 = torch.randn((b, 1, d), dtype=torch.bfloat16, device=dev) * 0.1
    ws_list = []
    for _ in range(3):
        wf = torch.randn((d, d), dtype=torch.bfloat16, device=dev) * 0.02
        wr = _rotate_weight(wf.float(), h256, 256)
        wsc = (wr.abs().amax(dim=1) / 127.0).clamp(min=1e-6).contiguous()
        wq = (wr / wsc[:, None]).round().clamp(-127, 127).to(torch.int8).contiguous()
        ws_list.append((wq, wsc))

    def ref_qkv():
        xn = F.layer_norm(x3.float(), (d,), eps=1e-6).to(torch.bfloat16) * (1.0 + s1)
        return (
            ck.int8_linear(xn, ws_list[0][0], ws_list[0][1], None, torch.bfloat16, convrot=True, convrot_groupsize=256),
            ck.int8_linear(xn, ws_list[1][0], ws_list[1][1], None, torch.bfloat16, convrot=True, convrot_groupsize=256),
            ck.int8_linear(xn, ws_list[2][0], ws_list[2][1], None, torch.bfloat16, convrot=True, convrot_groupsize=256),
        )

    def ptx_qkv():
        xq, xs = fused_adaln_convrot256_int8(x3, s1, eps=1e-6)
        return (
            int8_w8a8_gemm_residual(xq, xs, ws_list[0][0], ws_list[0][1], None, torch.bfloat16).view(b, seq, d),
            int8_w8a8_gemm_residual(xq, xs, ws_list[1][0], ws_list[1][1], None, torch.bfloat16).view(b, seq, d),
            int8_w8a8_gemm_residual(xq, xs, ws_list[2][0], ws_list[2][1], None, torch.bfloat16).view(b, seq, d),
        )

    rq, rk, rv = ref_qkv()
    pq, pk, pv = ptx_qkv()
    cos_q, psnr_q, _ = cos_psnr(rq, pq)
    t_ref_qkv = bench_ms(ref_qkv)
    t_ptx_qkv = bench_ms(ptx_qkv)
    print(f"  AdaLN+QKV shared (B=2,N=4096,D=4096): cos={cos_q:.6f} psnr={psnr_q:.1f}dB | ck={t_ref_qkv:.2f}ms vs PTX={t_ptx_qkv:.2f}ms ({t_ref_qkv/t_ptx_qkv:.2f}x)")
    assert cos_q > 0.9995

    # 3. SwiGLU + ConvRot-256 + 原地门控残差 (K=12288 -> N=4096)
    h_in = torch.randn((b, seq, 24576), dtype=torch.bfloat16, device=dev) * 0.5
    res_orig = torch.randn((b, seq, 4096), dtype=torch.bfloat16, device=dev)
    gate = torch.randn((b, 1, 4096), dtype=torch.bfloat16, device=dev) * 0.2
    wf_d = torch.randn((4096, 12288), dtype=torch.bfloat16, device=dev) * 0.02
    wr_d = _rotate_weight(wf_d.float(), h256, 256)
    wsc_d = (wr_d.abs().amax(dim=1) / 127.0).clamp(min=1e-6).contiguous()
    wq_d = (wr_d / wsc_d[:, None]).round().clamp(-127, 127).to(torch.int8).contiguous()

    def ref_mlp_down():
        r = res_orig.clone()
        y = ck.int8_linear(h_in, wq_d, wsc_d, None, torch.bfloat16, convrot=True, convrot_groupsize=256, input_act="swiglu")
        r.addcmul_(y, gate)
        return r

    def ptx_mlp_down():
        r = res_orig.clone()
        return convrot256_int8_linear(h_in, wq_d, wsc_d, None, swiglu=True, residual=r, gate=gate, gate_seq_len=seq, inplace=True)

    r_out = ref_mlp_down()
    p_out = ptx_mlp_down()
    cos_m, psnr_m, _ = cos_psnr(r_out, p_out)
    t_ref_m = bench_ms(ref_mlp_down)
    t_ptx_m = bench_ms(ptx_mlp_down)
    print(f"  SwiGLU+ConvRot+GatedRes (B=2,N=4096,12288->4096): cos={cos_m:.6f} psnr={psnr_m:.1f}dB | ck={t_ref_m:.2f}ms vs PTX={t_ptx_m:.2f}ms ({t_ref_m/t_ptx_m:.2f}x)")
    assert cos_m > 0.9995


def test_p0_2_and_p1_1_attn() -> None:
    print("=== [P0-2 & P1-1] Split-KV Sage2++ + Causal Mask + Dual QK RMSNorm+RoPE ===")
    torch.manual_seed(7)
    dev = torch.device("cuda")
    b, h, d = 2, 32, 128

    # 1. Split-KV (N_pre=128, N_cur=4096, causal=False)
    n_pre, n_cur = 128, 4096
    q = torch.randn((b, n_cur, h, d), dtype=torch.bfloat16, device=dev) * 0.5
    kp = torch.randn((b, n_pre, h, d), dtype=torch.bfloat16, device=dev) * 0.5
    vp = torch.randn((b, n_pre, h, d), dtype=torch.bfloat16, device=dev) * 0.5
    kc = torch.randn((b, n_cur, h, d), dtype=torch.bfloat16, device=dev) * 0.5
    vc = torch.randn((b, n_cur, h, d), dtype=torch.bfloat16, device=dev) * 0.5

    def ref_split():
        k_all = torch.cat([kp, kc], dim=1).transpose(1, 2)
        v_all = torch.cat([vp, vc], dim=1).transpose(1, 2)
        return F.scaled_dot_product_attention(q.transpose(1, 2), k_all, v_all).transpose(1, 2)

    out_ref = ref_split()
    out_ptx = sage2pp_attention_split_kv(q, kp, vp, kc, vc, mode=1, layout_nhd=True, causal=False)
    cos, psnr, _ = cos_psnr(out_ref, out_ptx)
    t_ref = bench_ms(ref_split)
    t_ptx = bench_ms(lambda: sage2pp_attention_split_kv(q, kp, vp, kc, vc, mode=1, layout_nhd=True, causal=False))
    print(f"  Split-KV NHD (B=2,N_pre=128,N_cur=4096): cos={cos:.6f} psnr={psnr:.1f}dB | SDPA+cat={t_ref:.2f}ms vs SplitKV-PTX={t_ptx:.2f}ms ({t_ref/t_ptx:.2f}x)")
    assert cos > 0.998

    # 2. Causal Split-KV (N_pre=64, N_cur=256, causal=True)
    n_p2, n_c2 = 64, 256
    q2 = torch.randn((b, n_c2, h, d), dtype=torch.bfloat16, device=dev) * 0.5
    kp2 = torch.randn((b, n_p2, h, d), dtype=torch.bfloat16, device=dev) * 0.5
    vp2 = torch.randn((b, n_p2, h, d), dtype=torch.bfloat16, device=dev) * 0.5
    kc2 = torch.randn((b, n_c2, h, d), dtype=torch.bfloat16, device=dev) * 0.5
    vc2 = torch.randn((b, n_c2, h, d), dtype=torch.bfloat16, device=dev) * 0.5
    mask = torch.ones((n_c2, n_p2 + n_c2), dtype=torch.bool, device=dev).tril(n_p2)
    ref_c = F.scaled_dot_product_attention(
        q2.transpose(1, 2),
        torch.cat([kp2, kc2], dim=1).transpose(1, 2),
        torch.cat([vp2, vc2], dim=1).transpose(1, 2),
        attn_mask=mask,
    ).transpose(1, 2)
    ptx_c = sage2pp_attention_split_kv(q2, kp2, vp2, kc2, vc2, mode=1, layout_nhd=True, causal=True)
    cos_c, psnr_c, _ = cos_psnr(ref_c, ptx_c)
    print(f"  Causal Split-KV (N_pre=64,N_cur=256): cos={cos_c:.6f} psnr={psnr_c:.1f}dB")
    assert cos_c > 0.997

    # 3. Fused Q+K RMSNorm+RoPE (pe B_pe=1 broadcast to B=2)
    wq = torch.randn((d,), dtype=torch.bfloat16, device=dev)
    wk = torch.randn((d,), dtype=torch.bfloat16, device=dev)
    theta = torch.randn((1, n_cur, 1, d // 2), dtype=torch.float32, device=dev)
    c_t, s_t = theta.cos(), theta.sin()
    pe = torch.stack([torch.stack([c_t, -s_t], dim=-1), torch.stack([s_t, c_t], dim=-1)], dim=-2).contiguous()
    rq_o, rk_o = ck.rms_rope(q, kc, pe, wq, wk, 1e-6)
    pq_o, pk_o = fused_qk_rmsnorm_rope(q, kc, wq, wk, pe, eps=1e-6)
    cos_rq, _, md_rq = cos_psnr(rq_o, pq_o)
    cos_rk, _, md_rk = cos_psnr(rk_o, pk_o)
    t_ref_r = bench_ms(lambda: ck.rms_rope(q, kc, pe, wq, wk, 1e-6))
    t_ptx_r = bench_ms(lambda: fused_qk_rmsnorm_rope(q, kc, wq, wk, pe, eps=1e-6))
    print(f"  Fused QK RMSNorm+RoPE: cos_q={cos_rq:.6f} cos_k={cos_rk:.6f} md={max(md_rq, md_rk):.4f} | ck={t_ref_r:.3f}ms vs PTX={t_ptx_r:.3f}ms ({t_ref_r/t_ptx_r:.2f}x)")
    assert cos_rq > 0.9999 and cos_rk > 0.9999


def test_p1_2_vae_and_p2_file() -> None:
    print("=== [P1-2 & P2] WanVAE SM89 Conv3x3 / Upsample2x+Conv3x3 / Unpatchify+D2H / File Prefetch ===")
    torch.manual_seed(11)
    dev = torch.device("cuda")
    shapes = [
        (1, 512, 64, 64, 512, False, True),
        (1, 384, 128, 128, 384, False, True),
        (1, 192, 256, 256, 192, False, True),
        (1, 96, 512, 512, 96, False, True),
        (1, 384, 128, 128, 192, True, False),
        (1, 192, 256, 256, 96, True, False),
    ]
    for b, ci, hi, wi, co, up, has_res in shapes:
        x = torch.randn((b, ci, hi, wi), dtype=torch.bfloat16, device=dev).contiguous(memory_format=torch.channels_last)
        w = (torch.randn((co, ci, 3, 3), dtype=torch.bfloat16, device=dev) * 0.05).contiguous(memory_format=torch.channels_last)
        bias = torch.randn((co,), dtype=torch.bfloat16, device=dev) * 0.1
        ho, wo = (hi * 2, wi * 2) if up else (hi, wi)
        res = torch.randn((b, co, ho, wo), dtype=torch.bfloat16, device=dev).contiguous(memory_format=torch.channels_last) if has_res else None

        def ref_fn():
            xi = F.interpolate(x, scale_factor=(2.0, 2.0), mode="nearest-exact").contiguous(memory_format=torch.channels_last) if up else x
            y = torch.cudnn_convolution(xi, w, (1, 1), (1, 1), (1, 1), 1, benchmark=False, deterministic=False, allow_tf32=True)
            y.add_(bias.reshape(1, -1, 1, 1))
            if res is not None:
                y.add_(res)
            return y

        y_ref = ref_fn()
        y_ptx = vae_conv3x3_nhwc(x, w, bias, residual=res, upsample2x=up)
        cos, psnr, md = cos_psnr(y_ref, y_ptx)
        t_ref = bench_ms(ref_fn)
        t_ptx = bench_ms(lambda: vae_conv3x3_nhwc(x, w, bias, residual=res, upsample2x=up))
        tag = "Up2x+Conv3x3" if up else "Conv3x3+Res"
        print(f"  {tag:13s} ({ci}->{co}, {ho}x{wo}): cos={cos:.6f} psnr={psnr:.1f}dB md={md:.4f} | cuDNN={t_ref:.2f}ms vs SM89={t_ptx:.2f}ms ({t_ref/t_ptx:.2f}x)")
        assert cos > 0.9995, f"VAE Conv3x3 精度异常: {cos}"

    # Unpatchify(p=2) + Postprocess + Pinned D2H
    x_p = torch.randn((1, 16, 512, 512), dtype=torch.bfloat16, device=dev).contiguous(memory_format=torch.channels_last)
    x_nchw = x_p.contiguous()
    ref_u = x_nchw.view(1, 4, 2, 2, 512, 512).permute(0, 1, 4, 3, 5, 2).contiguous().view(1, 4, 1024, 1024)
    ref_out = ((ref_u.float() * 0.5 + 0.5).clamp(0.0, 1.0)).movedim(1, -1).cpu()
    tmp_f32 = torch.empty((1 * 4 * 1024 * 1024,), dtype=torch.float32, device=dev)
    dst_cpu = torch.empty((1, 1024, 1024, 4), dtype=torch.float32, device="cpu")
    vae_unpatchify_postprocess_and_d2h(x_p, tmp_f32, dst_cpu, patch_size=2, dtype_code=DTYPE_BF16)
    max_u = float((ref_out - dst_cpu).abs().max().item())
    print(f"  Fused Unpatchify(p=2)+Postprocess+PinnedD2H: max_diff={max_u:.7f}")
    assert max_u < 1e-5, f"Unpatchify 精度异常: {max_u}"

    # P2 Rust 并行文件预读
    rc = prefetch_file_pages(str(ENGINE_ROOT / "sm89_ptx_ops.dll"), num_threads=4)
    print(f"  Rust prefetch_file_pages(sm89_ptx_ops.dll): rc={rc}")
    assert rc == 0


if __name__ == "__main__":
    test_p0_1_convrot()
    test_p0_2_and_p1_1_attn()
    test_p1_2_vae_and_p2_file()
    print("ALL V2 KERNEL TESTS PASSED")

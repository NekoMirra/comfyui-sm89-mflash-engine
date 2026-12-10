import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ENGINE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE_ROOT))

from python import (
    fp8_w8a8_linear,
    fp8_w8a16_linear,
    fused_adaln,
    fused_gated_residual,
    fused_rmsnorm_rope,
    fused_swiglu,
    int8_w8a8_gemm_prequant,
    int8_w8a8_linear,
    quantize_rowwise_int8,
    sage2pp_attention,
)


def bench_ms(fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def accuracy_metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    o = out.float().reshape(-1)
    r = ref.float().reshape(-1)
    cos = F.cosine_similarity(o.unsqueeze(0), r.unsqueeze(0)).item()
    diff = (o - r).abs()
    return cos, diff.max().item(), diff.mean().item()


def run_attn_bench() -> None:
    print("\n## 支柱一：SM89 PTX SageAttention2++ vs PyTorch 原生 SDPA")
    print("| 形状 (B,H,Nq,Nk,D) | dtype | mode | cos_sim | max_err | L1_err | PTX(ms) | PyTorch(ms) | TFLOPS | 加速比 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    cases = [
        ("标准 1024", 1, 24, 1024, 1024, 128, torch.bfloat16, False),
        ("标准 2048", 1, 24, 2048, 2048, 128, torch.bfloat16, False),
        ("Qwen 4096", 1, 24, 4096, 4096, 128, torch.bfloat16, False),
        ("Qwen 4096 fp16", 1, 24, 4096, 4096, 128, torch.float16, False),
        ("Qwen2.1 非方阵", 1, 32, 4096, 4608, 128, torch.bfloat16, False),
        ("未对齐尾部", 1, 24, 1027, 1539, 128, torch.bfloat16, False),
        ("K大均值离群值", 1, 24, 2048, 2048, 128, torch.bfloat16, True),
        ("D=64 双批次", 2, 16, 2048, 2048, 64, torch.float16, False),
    ]

    torch.manual_seed(42)
    for name, b, h, nq, nk, d, dtype, outlier_k in cases:
        q = torch.randn((b, h, nq, d), device="cuda", dtype=dtype) * 0.5
        k = torch.randn((b, h, nk, d), device="cuda", dtype=dtype) * 0.5
        if outlier_k:
            k_bias = torch.randn((1, h, 1, d), device="cuda", dtype=dtype) * 8.0
            k = k + k_bias
        v = torch.randn((b, h, nk, d), device="cuda", dtype=dtype) * 0.5

        ref = F.scaled_dot_product_attention(q, k, v)
        torch_ms = bench_ms(lambda: F.scaled_dot_product_attention(q, k, v))
        flops = 4.0 * b * h * nq * nk * d

        for mode in (0, 1):
            out = sage2pp_attention(q, k, v, mode=mode)
            cos, max_err, l1 = accuracy_metrics(out, ref)
            ptx_ms = bench_ms(lambda: sage2pp_attention(q, k, v, mode=mode))
            tflops = flops / (ptx_ms * 1e-3) / 1e12
            speedup = torch_ms / ptx_ms
            print(
                f"| {name} ({b},{h},{nq},{nk},{d}) | {str(dtype).split('.')[-1]} | {mode} | "
                f"{cos:.6f} | {max_err:.4f} | {l1:.5f} | {ptx_ms:.3f} | {torch_ms:.3f} | {tflops:.2f} | {speedup:.2f}x |"
            )


def run_gemm_bench() -> None:
    print("\n## 支柱二：SM89 PTX W8A8/W8A16 GEMM vs PyTorch 原生 F.linear")
    print("| 算子 | 形状 (M,K,N) | cos_sim | max_err | PTX(ms) | PyTorch(ms) | TOPS/TFLOPS | 加速比 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")

    shapes = [
        (1024, 3072, 3072),
        (4096, 3072, 3072),
        (4096, 3072, 12288),
        (4096, 4096, 4096),
        (4096, 4096, 12288),
        (1027, 3072, 3072),
    ]
    torch.manual_seed(123)
    for m, k, n in shapes:
        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.5
        w_f = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.05
        bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16) * 0.05
        ref = F.linear(x, w_f, bias)
        torch_ms = bench_ms(lambda: F.linear(x, w_f, bias))
        ops = 2.0 * m * n * k

        w_scale_i8 = (w_f.float().abs().amax(dim=1) / 127.0).clamp(min=1e-6)
        w_i8 = (w_f.float() / w_scale_i8[:, None]).round().clamp(-127, 127).to(torch.int8).contiguous()

        out_i8 = int8_w8a8_linear(x, w_i8, w_scale_i8, bias)
        cos, max_err, _ = accuracy_metrics(out_i8, ref)
        ptx_ms = bench_ms(lambda: int8_w8a8_linear(x, w_i8, w_scale_i8, bias))
        tops = ops / (ptx_ms * 1e-3) / 1e12
        print(
            f"| INT8 W8A8 (含动态量化) | ({m},{k},{n}) | {cos:.6f} | {max_err:.4f} | "
            f"{ptx_ms:.3f} | {torch_ms:.3f} | {tops:.2f} | {torch_ms / ptx_ms:.2f}x |"
        )

        xq, xs = quantize_rowwise_int8(x)
        gemm_ms = bench_ms(lambda: int8_w8a8_gemm_prequant(xq, w_i8, xs, w_scale_i8, bias, torch.bfloat16))
        gemm_tops = ops / (gemm_ms * 1e-3) / 1e12
        print(
            f"| INT8 W8A8 (纯 GEMM) | ({m},{k},{n}) | {cos:.6f} | {max_err:.4f} | "
            f"{gemm_ms:.3f} | {torch_ms:.3f} | {gemm_tops:.2f} | {torch_ms / gemm_ms:.2f}x |"
        )

        w_scale_f8 = (w_f.float().abs().amax(dim=1) / 448.0).clamp(min=1e-6)
        w_f8 = (w_f.float() / w_scale_f8[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        out_f8 = fp8_w8a8_linear(x, w_f8, w_scale_f8, bias)
        cos_f8, max_f8, _ = accuracy_metrics(out_f8, ref)
        f8_ms = bench_ms(lambda: fp8_w8a8_linear(x, w_f8, w_scale_f8, bias))
        print(
            f"| FP8 W8A8 (含动态量化) | ({m},{k},{n}) | {cos_f8:.6f} | {max_f8:.4f} | "
            f"{f8_ms:.3f} | {torch_ms:.3f} | {ops / (f8_ms * 1e-3) / 1e12:.2f} | {torch_ms / f8_ms:.2f}x |"
        )

        x16 = x.to(torch.float16)
        b16 = bias.to(torch.float16)
        ref16 = F.linear(x16, w_f.to(torch.float16), b16)
        t16_ms = bench_ms(lambda: F.linear(x16, w_f.to(torch.float16), b16))
        out_w8a16 = fp8_w8a16_linear(x16, w_f8, w_scale_f8, b16)
        cos_16, max_16, _ = accuracy_metrics(out_w8a16, ref16)
        w8a16_ms = bench_ms(lambda: fp8_w8a16_linear(x16, w_f8, w_scale_f8, b16))
        print(
            f"| FP8 W8A16 (寄存器反量化) | ({m},{k},{n}) | {cos_16:.6f} | {max_16:.4f} | "
            f"{w8a16_ms:.3f} | {t16_ms:.3f} | {ops / (w8a16_ms * 1e-3) / 1e12:.2f} | {t16_ms / w8a16_ms:.2f}x |"
        )


def run_fused_bench() -> None:
    print("\n## 支柱三：SM89 DiT 128-bit 融合算子 vs PyTorch 原生组合")
    print("| 算子 | 形状 | cos_sim | max_err | PTX(ms) | PyTorch(ms) | 有效带宽(GB/s) | 加速比 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")

    torch.manual_seed(7)
    b, n, d = 1, 4096, 4096
    x = torch.randn((b, n, d), device="cuda", dtype=torch.bfloat16)
    sc = torch.randn((b, 1, d), device="cuda", dtype=torch.bfloat16) * 0.1
    sh = torch.randn((b, 1, d), device="cuda", dtype=torch.bfloat16) * 0.1

    def torch_adaln():
        return F.layer_norm(x, (d,), eps=1e-6) * (1.0 + sc) + sh

    ref = torch_adaln()
    out = fused_adaln(x, sc, sh, eps=1e-6)
    cos, merr, _ = accuracy_metrics(out, ref)
    p_ms = bench_ms(lambda: fused_adaln(x, sc, sh, eps=1e-6))
    t_ms = bench_ms(torch_adaln)
    bw = (x.numel() * 2 * 2) / (p_ms * 1e-3) / 1e9
    print(f"| Fused AdaLN | (1,4096,4096) | {cos:.6f} | {merr:.5f} | {p_ms:.3f} | {t_ms:.3f} | {bw:.1f} | {t_ms / p_ms:.2f}x |")

    h, hd = 32, 128
    q = torch.randn((b, n, h, hd), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((hd,), device="cuda", dtype=torch.bfloat16) + 1.0
    ang = torch.randn((b, n, hd // 2), device="cuda", dtype=torch.float32)
    freqs = torch.stack([torch.cos(ang), -torch.sin(ang), torch.sin(ang), torch.cos(ang)], dim=-1).reshape(b, n, 1, hd // 2, 2, 2)

    def torch_rms_rope():
        qf = q.float()
        qn = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(q.dtype)
        x_ = qn.float().reshape(b, n, h, hd // 2, 1, 2)
        out_ = freqs[..., 0] * x_[..., 0] + freqs[..., 1] * x_[..., 1]
        return out_.reshape(b, n, h, hd).to(q.dtype)

    ref_r = torch_rms_rope()
    out_r = fused_rmsnorm_rope(q, w, freqs, eps=1e-6, layout_hnd=False)
    cos, merr, _ = accuracy_metrics(out_r, ref_r)
    p_ms = bench_ms(lambda: fused_rmsnorm_rope(q, w, freqs, eps=1e-6, layout_hnd=False))
    t_ms = bench_ms(torch_rms_rope)
    bw = (q.numel() * 2 * 2 + freqs.numel() * 4) / (p_ms * 1e-3) / 1e9
    print(f"| Fused RMSNorm+RoPE (NHD) | (1,4096,32,128) | {cos:.6f} | {merr:.5f} | {p_ms:.3f} | {t_ms:.3f} | {bw:.1f} | {t_ms / p_ms:.2f}x |")

    y = torch.randn((b, n, d), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((b, 1, d), device="cuda", dtype=torch.bfloat16) * 0.2

    def torch_gate():
        return torch.addcmul(y, gate, x)

    ref_g = torch_gate()
    out_g = fused_gated_residual(y, x, gate)
    cos, merr, _ = accuracy_metrics(out_g, ref_g)
    p_ms = bench_ms(lambda: fused_gated_residual(y, x, gate))
    t_ms = bench_ms(torch_gate)
    bw = (y.numel() * 2 * 3) / (p_ms * 1e-3) / 1e9
    print(f"| Fused GatedResidual | (1,4096,4096) | {cos:.6f} | {merr:.5f} | {p_ms:.3f} | {t_ms:.3f} | {bw:.1f} | {t_ms / p_ms:.2f}x |")

    xg = torch.randn((4096, 24576), device="cuda", dtype=torch.bfloat16)

    def torch_swiglu():
        g, u = xg.chunk(2, dim=-1)
        return F.silu(g) * u

    ref_s = torch_swiglu()
    out_s = fused_swiglu(xg)
    cos, merr, _ = accuracy_metrics(out_s, ref_s)
    p_ms = bench_ms(lambda: fused_swiglu(xg))
    t_ms = bench_ms(torch_swiglu)
    bw = (xg.numel() * 2 + out_s.numel() * 2) / (p_ms * 1e-3) / 1e9
    print(f"| Fused SwiGLU | (4096,24576->12288) | {cos:.6f} | {merr:.5f} | {p_ms:.3f} | {t_ms:.3f} | {bw:.1f} | {t_ms / p_ms:.2f}x |")


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)}, cap={torch.cuda.get_device_capability()}")
    run_attn_bench()
    run_gemm_bench()
    run_fused_bench()

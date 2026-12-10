import sys
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_ROOT))

import torch
import torch.nn.functional as F
from python import int8_w8a8_linear, sage2pp_attention


def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    torch.manual_seed(0)
    # 1. 验证 NHD 与 HND 逐元素等价（支持 Nq != Nk 与 GQA）
    for b, h, h_kv, nq, nk, d in [(2, 32, 32, 1024, 1080, 128), (1, 24, 24, 4096, 4131, 128), (2, 16, 4, 512, 512, 64)]:
        q_nhd = torch.randn(b, nq, h, d, device="cuda", dtype=torch.bfloat16)
        k_nhd = torch.randn(b, nk, h_kv, d, device="cuda", dtype=torch.bfloat16)
        v_nhd = torch.randn(b, nk, h_kv, d, device="cuda", dtype=torch.bfloat16)
        for m in (0, 1):
            out_hnd = sage2pp_attention(
                q_nhd.transpose(1, 2).contiguous(),
                k_nhd.transpose(1, 2).contiguous(),
                v_nhd.transpose(1, 2).contiguous(),
                mode=m,
                layout_nhd=False,
            ).transpose(1, 2).contiguous()
            out_nhd = sage2pp_attention(q_nhd, k_nhd, v_nhd, mode=m, layout_nhd=True)
            diff = (out_hnd - out_nhd).abs().max().item()
            assert diff == 0.0, f"Mismatch for {(b, h, h_kv, nq, nk, d, m)}: max_diff={diff}"
    print("[PASS] NHD vs HND bit-exact (max_diff == 0.0 across all shapes and modes)")

    # 2. 速度对比（Qwen 2.1 真实形状: B=2, Nq=4096, Nk=4150, H=32, D=128）
    q_nhd = torch.randn(2, 4096, 32, 128, device="cuda", dtype=torch.bfloat16)
    k_nhd = torch.randn(2, 4150, 32, 128, device="cuda", dtype=torch.bfloat16)
    v_nhd = torch.randn(2, 4150, 32, 128, device="cuda", dtype=torch.bfloat16)

    t_sdpa = bench(lambda: F.scaled_dot_product_attention(
        q_nhd.transpose(1, 2), k_nhd.transpose(1, 2), v_nhd.transpose(1, 2)
    ).transpose(1, 2).contiguous())
    t_old_hnd = bench(lambda: sage2pp_attention(
        q_nhd.transpose(1, 2), k_nhd.transpose(1, 2), v_nhd.transpose(1, 2), mode=1, layout_nhd=False
    ).transpose(1, 2).contiguous())
    t_new_nhd = bench(lambda: sage2pp_attention(q_nhd, k_nhd, v_nhd, mode=1, layout_nhd=True))
    t_new_nhd_m0 = bench(lambda: sage2pp_attention(q_nhd, k_nhd, v_nhd, mode=0, layout_nhd=True))
    print(f"[Attn Qwen2.1 2x4096x32x128] SDPA={t_sdpa:.2f}ms | OldHND+Copy={t_old_hnd:.2f}ms ({t_sdpa/t_old_hnd:.2f}x) | NewNHD(m1)={t_new_nhd:.2f}ms ({t_sdpa/t_new_nhd:.2f}x) | NewNHD(m0)={t_new_nhd_m0:.2f}ms ({t_sdpa/t_new_nhd_m0:.2f}x)")

    # 3. 对比 comfy_kitchen.int8_linear vs sm89 int8_w8a8_linear
    import comfy_kitchen  # noqa: F401
    for m, k, n in [(2048, 4096, 4096), (2048, 4096, 24576), (8192, 4096, 4096)]:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w_q = torch.randint(-127, 127, (n, k), device="cuda", dtype=torch.int8)
        w_s = torch.tensor(0.01, device="cuda", dtype=torch.float32)
        t_ck_plain = bench(lambda: torch.ops.comfy_kitchen.int8_linear(x, w_q, w_s, None, 1, False, 256))
        t_ck_rot = bench(lambda: torch.ops.comfy_kitchen.int8_linear(x, w_q, w_s, None, 1, True, 256))
        t_ptx = bench(lambda: int8_w8a8_linear(x, w_q, w_s, bias=None))
        print(f"[INT8 GEMM {m}x{k}x{n}] ck_plain={t_ck_plain:.2f}ms | ck_convrot={t_ck_rot:.2f}ms | sm89_ptx={t_ptx:.2f}ms ({t_ck_plain/t_ptx:.2f}x vs plain)")


if __name__ == "__main__":
    main()

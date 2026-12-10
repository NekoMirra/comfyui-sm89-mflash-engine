#include "common_ptx.cuh"
#include "sm89_ptx_api.h"

#include <math.h>

using namespace sm89_ptx;

namespace {

// ---------------------------------------------------------------------------
// 1. 单遍寄存器驻留 Fused LayerNorm(无仿射) + AdaLN Modulation (D<=8192 零二次读)
// ---------------------------------------------------------------------------
template <int DTYPE>
__global__ __launch_bounds__(256, 4)
void fused_adaln_kernel(
    const void* __restrict__ X,
    const void* __restrict__ scale,
    const void* __restrict__ shift,
    void* __restrict__ Out,
    int32_t N,
    int32_t D,
    int32_t broadcast_seq,
    float eps) {
    const int n = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;

    const int64_t row_off = (int64_t(b) * N + n) * D;
    const int64_t mod_off = broadcast_seq ? (int64_t(b) * D) : row_off;

    const int d8 = D & ~7;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(X) + row_off);
    const int n_u4 = d8 >> 3;

    constexpr int MAX_REG_ITERS = 4;  // 256 * 8 * 4 = 8192
    const bool single_pass = (d8 == D) && (n_u4 <= MAX_REG_ITERS * 256);
    uint4 reg_x[MAX_REG_ITERS];

    float sum = 0.0f;
    float sum_sq = 0.0f;

    auto accum_sum_u4 = [&](uint4 v) {
        const float2 p0 = unpack_pair_to_f32<DTYPE>(v.x);
        const float2 p1 = unpack_pair_to_f32<DTYPE>(v.y);
        const float2 p2 = unpack_pair_to_f32<DTYPE>(v.z);
        const float2 p3 = unpack_pair_to_f32<DTYPE>(v.w);
        sum += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
    };

    auto accum_u4 = [&](uint4 v) {
        const float2 p0 = unpack_pair_to_f32<DTYPE>(v.x);
        const float2 p1 = unpack_pair_to_f32<DTYPE>(v.y);
        const float2 p2 = unpack_pair_to_f32<DTYPE>(v.z);
        const float2 p3 = unpack_pair_to_f32<DTYPE>(v.w);
        sum += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
        sum_sq += fmaf(p0.x, p0.x, fmaf(p0.y, p0.y, fmaf(p1.x, p1.x, p1.y * p1.y)))
                + fmaf(p2.x, p2.x, fmaf(p2.y, p2.y, fmaf(p3.x, p3.x, p3.y * p3.y)));
    };

    if (single_pass) {
        #pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            const int i = tid + it * 256;
            if (i < n_u4) {
                uint4 v = x_u4[i];
                reg_x[it] = v;
                accum_sum_u4(v);
            }
        }
    } else {
        for (int i = tid; i < n_u4; i += 256) {
            accum_u4(x_u4[i]);
        }
        for (int d = d8 + tid; d < D; d += 256) {
            float fv = load_as_f32<DTYPE>(X, row_off + d);
            sum += fv;
            sum_sq += fv * fv;
        }
    }

    sum = warp_reduce_sum(sum);
    if (!single_pass) {
        sum_sq = warp_reduce_sum(sum_sq);
    }

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    if ((tid & 31) == 0) {
        s_sum[tid >> 5] = sum;
        if (!single_pass) s_sq[tid >> 5] = sum_sq;
    }
    __syncthreads();

    if (tid == 0) {
        float ts = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) ts += s_sum[w];
        float inv_d = 1.0f / float(D);
        float mean0 = ts * inv_d;
        s_sum[0] = mean0;
        if (!single_pass) {
            float tq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tq += s_sq[w];
            float var = fmaxf(tq * inv_d - mean0 * mean0, 0.0f);
            s_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    const float mean = s_sum[0];
    if (single_pass) {
        // 数值稳定的两遍方差（直接复用寄存器 reg_x，零额外全局内存读，消除大均值灾难性相消）
        float var_acc = 0.0f;
        #pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            const int i = tid + it * 256;
            if (i < n_u4) {
                uint4 v = reg_x[it];
                const float2 p0 = unpack_pair_to_f32<DTYPE>(v.x);
                const float2 p1 = unpack_pair_to_f32<DTYPE>(v.y);
                const float2 p2 = unpack_pair_to_f32<DTYPE>(v.z);
                const float2 p3 = unpack_pair_to_f32<DTYPE>(v.w);
                float d0 = p0.x - mean, d1 = p0.y - mean;
                float d2 = p1.x - mean, d3 = p1.y - mean;
                float d4 = p2.x - mean, d5 = p2.y - mean;
                float d6 = p3.x - mean, d7 = p3.y - mean;
                var_acc += fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)))
                         + fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)));
            }
        }
        var_acc = warp_reduce_sum(var_acc);
        if ((tid & 31) == 0) s_sq[tid >> 5] = var_acc;
        __syncthreads();
        if (tid == 0) {
            float tv = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tv += s_sq[w];
            s_sq[0] = rsqrtf(tv * (1.0f / float(D)) + eps);
        }
        __syncthreads();
    }
    const float rstd = s_sq[0];

    const uint4* sc_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(scale) + mod_off);
    const uint4* sh_u4 = shift
        ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(shift) + mod_off)
        : nullptr;
    uint4* out_u4 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(Out) + row_off);

    auto modulate_u4 = [&](uint4 vx, uint4 vsc, uint4 vsh) -> uint4 {
        const float2 x0 = unpack_pair_to_f32<DTYPE>(vx.x);
        const float2 x1 = unpack_pair_to_f32<DTYPE>(vx.y);
        const float2 x2 = unpack_pair_to_f32<DTYPE>(vx.z);
        const float2 x3 = unpack_pair_to_f32<DTYPE>(vx.w);
        const float2 c0 = unpack_pair_to_f32<DTYPE>(vsc.x);
        const float2 c1 = unpack_pair_to_f32<DTYPE>(vsc.y);
        const float2 c2 = unpack_pair_to_f32<DTYPE>(vsc.z);
        const float2 c3 = unpack_pair_to_f32<DTYPE>(vsc.w);
        const float2 h0 = sh_u4 ? unpack_pair_to_f32<DTYPE>(vsh.x) : make_float2(0.f, 0.f);
        const float2 h1 = sh_u4 ? unpack_pair_to_f32<DTYPE>(vsh.y) : make_float2(0.f, 0.f);
        const float2 h2 = sh_u4 ? unpack_pair_to_f32<DTYPE>(vsh.z) : make_float2(0.f, 0.f);
        const float2 h3 = sh_u4 ? unpack_pair_to_f32<DTYPE>(vsh.w) : make_float2(0.f, 0.f);
        uint4 vo;
        vo.x = pack_pair_from_f32<DTYPE>(
            fmaf((x0.x - mean) * rstd, 1.0f + c0.x, h0.x),
            fmaf((x0.y - mean) * rstd, 1.0f + c0.y, h0.y));
        vo.y = pack_pair_from_f32<DTYPE>(
            fmaf((x1.x - mean) * rstd, 1.0f + c1.x, h1.x),
            fmaf((x1.y - mean) * rstd, 1.0f + c1.y, h1.y));
        vo.z = pack_pair_from_f32<DTYPE>(
            fmaf((x2.x - mean) * rstd, 1.0f + c2.x, h2.x),
            fmaf((x2.y - mean) * rstd, 1.0f + c2.y, h2.y));
        vo.w = pack_pair_from_f32<DTYPE>(
            fmaf((x3.x - mean) * rstd, 1.0f + c3.x, h3.x),
            fmaf((x3.y - mean) * rstd, 1.0f + c3.y, h3.y));
        return vo;
    };

    if (single_pass) {
        #pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            const int i = tid + it * 256;
            if (i < n_u4) {
                uint4 vsh = sh_u4 ? sh_u4[i] : make_uint4(0, 0, 0, 0);
                out_u4[i] = modulate_u4(reg_x[it], sc_u4[i], vsh);
            }
        }
    } else {
        for (int i = tid; i < n_u4; i += 256) {
            uint4 vsh = sh_u4 ? sh_u4[i] : make_uint4(0, 0, 0, 0);
            out_u4[i] = modulate_u4(x_u4[i], sc_u4[i], vsh);
        }
        for (int d = d8 + tid; d < D; d += 256) {
            float norm_v = (load_as_f32<DTYPE>(X, row_off + d) - mean) * rstd;
            float sc_v = 1.0f + load_as_f32<DTYPE>(scale, mod_off + d);
            float sh_v = shift ? load_as_f32<DTYPE>(shift, mod_off + d) : 0.0f;
            store_from_f32<DTYPE>(Out, row_off + d, fmaf(norm_v, sc_v, sh_v));
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused RMSNorm + 2x2 RoPE（精确匹配 flux/math.py::_apply_rope1）
// ---------------------------------------------------------------------------
template <int D, int DTYPE>
__global__ __launch_bounds__(128, 6)
void fused_rmsnorm_rope_warp_kernel(
    const void* __restrict__ X,
    const void* __restrict__ weight,
    const float* __restrict__ freqs_cis,
    void* __restrict__ Out,
    int32_t B,
    int32_t H,
    int32_t N,
    int32_t layout_hnd,
    float eps) {
    constexpr int PAIRS_PER_LANE = (D / 2) / 32;

    const int warp_global = (blockIdx.x * 4) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_heads = B * H * N;
    if (warp_global >= total_heads) return;

    int b, h, n;
    int64_t head_off;
    if (layout_hnd) {
        n = warp_global % N;
        int tmp = warp_global / N;
        h = tmp % H;
        b = tmp / H;
        head_off = ((int64_t(b) * H + h) * N + n) * D;
    } else {
        h = warp_global % H;
        int tmp = warp_global / H;
        n = tmp % N;
        b = tmp / N;
        head_off = ((int64_t(b) * N + n) * H + h) * D;
    }

    float x0[PAIRS_PER_LANE], x1[PAIRS_PER_LANE];
    float sq_sum = 0.0f;
    #pragma unroll
    for (int p = 0; p < PAIRS_PER_LANE; ++p) {
        int pair_idx = lane + p * 32;
        int d0 = pair_idx * 2;
        float a = load_as_f32<DTYPE>(X, head_off + d0);
        float b_val = load_as_f32<DTYPE>(X, head_off + d0 + 1);
        x0[p] = a;
        x1[p] = b_val;
        sq_sum += a * a + b_val * b_val;
    }

    sq_sum = warp_reduce_sum(sq_sum);
    const float rrms = rsqrtf(sq_sum * (1.0f / float(D)) + eps);

    const float* freq_row = freqs_cis + (int64_t(b) * N + n) * (D / 2) * 4;
    #pragma unroll
    for (int p = 0; p < PAIRS_PER_LANE; ++p) {
        int pair_idx = lane + p * 32;
        int d0 = pair_idx * 2;
        float w0 = weight ? load_as_f32<DTYPE>(weight, d0) : 1.0f;
        float w1 = weight ? load_as_f32<DTYPE>(weight, d0 + 1) : 1.0f;
        float nx0 = x0[p] * rrms * w0;
        float nx1 = x1[p] * rrms * w1;

        float4 rot = *reinterpret_cast<const float4*>(freq_row + pair_idx * 4);
        float o0 = rot.x * nx0 + rot.y * nx1;
        float o1 = rot.z * nx0 + rot.w * nx1;

        store_from_f32<DTYPE>(Out, head_off + d0, o0);
        store_from_f32<DTYPE>(Out, head_off + d0 + 1, o1);
    }
}

// 2b. 单核双路融合 Q+K RMSNorm + 2x2 RoPE（NHD 布局，1 warp / head，单次发射同时处理 Q 与 K）
template <int D, int DTYPE>
__global__ __launch_bounds__(128, 6)
void fused_qk_rmsnorm_rope_nhd_kernel(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ w_q,
    const void* __restrict__ w_k,
    const float* __restrict__ freqs_cis,
    void* __restrict__ Q_out,
    void* __restrict__ K_out,
    int32_t B,
    int32_t H_q,
    int32_t H_kv,
    int32_t N,
    int32_t pe_broadcast_b,
    float eps) {
    constexpr int PAIRS_PER_LANE = (D / 2) / 32;
    const int warp_global = (blockIdx.x * 4) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_q = B * N * H_q;
    const int total_k = B * N * H_kv;
    if (warp_global >= total_q + total_k) return;

    const bool is_k = (warp_global >= total_q);
    const int idx = is_k ? (warp_global - total_q) : warp_global;
    const int H = is_k ? H_kv : H_q;
    const void* src = is_k ? K : Q;
    const void* weight = is_k ? w_k : w_q;
    void* dst = is_k ? K_out : Q_out;

    const int h = idx % H;
    const int tmp = idx / H;
    const int n = tmp % N;
    const int b = tmp / N;
    const int64_t head_off = ((int64_t(b) * N + n) * H + h) * D;

    float x0[PAIRS_PER_LANE], x1[PAIRS_PER_LANE];
    float sq_sum = 0.0f;
    #pragma unroll
    for (int p = 0; p < PAIRS_PER_LANE; ++p) {
        const int pair_idx = lane + p * 32;
        const int d0 = pair_idx * 2;
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(src) + head_off + d0);
        const float2 fv = unpack_pair_to_f32<DTYPE>(raw);
        x0[p] = fv.x;
        x1[p] = fv.y;
        sq_sum = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, sq_sum));
    }

    sq_sum = warp_reduce_sum(sq_sum);
    const float rrms = rsqrtf(sq_sum * (1.0f / float(D)) + eps);

    const int b_pe = pe_broadcast_b ? 0 : b;
    const float* freq_row = freqs_cis + (int64_t(b_pe) * N + n) * (D / 2) * 4;
    #pragma unroll
    for (int p = 0; p < PAIRS_PER_LANE; ++p) {
        const int pair_idx = lane + p * 32;
        const int d0 = pair_idx * 2;
        float w0 = 1.0f, w1 = 1.0f;
        if (weight) {
            const uint32_t wraw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(weight) + d0);
            const float2 wf = unpack_pair_to_f32<DTYPE>(wraw);
            w0 = wf.x;
            w1 = wf.y;
        }
        const float nx0 = x0[p] * rrms * w0;
        const float nx1 = x1[p] * rrms * w1;
        const float4 rot = *reinterpret_cast<const float4*>(freq_row + pair_idx * 4);
        const float o0 = fmaf(rot.x, nx0, rot.y * nx1);
        const float o1 = fmaf(rot.z, nx0, rot.w * nx1);
        store_pair_from_f32<DTYPE>(dst, head_off + d0, o0, o1);
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Gated Residual Add: Out = Y + gate * X (128-bit 向量化)
// ---------------------------------------------------------------------------
template <int DTYPE>
__global__ __launch_bounds__(256, 4)
void fused_gated_residual_vec8_kernel(
    const void* __restrict__ Y,
    const void* __restrict__ X,
    const void* __restrict__ gate,
    void* __restrict__ Out,
    int32_t B,
    int32_t N,
    int32_t D_u4,
    int32_t broadcast_seq) {
    const int64_t total_u4 = int64_t(B) * N * D_u4;
    const int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_u4) return;

    int64_t g_idx = idx;
    if (broadcast_seq) {
        int32_t d_i = static_cast<int32_t>(idx % D_u4);
        int32_t b_i = static_cast<int32_t>(idx / (int64_t(N) * D_u4));
        g_idx = int64_t(b_i) * D_u4 + d_i;
    }

    uint4 vy = reinterpret_cast<const uint4*>(Y)[idx];
    uint4 vx = reinterpret_cast<const uint4*>(X)[idx];
    uint4 vg = reinterpret_cast<const uint4*>(gate)[g_idx];
    uint4 vo;

    const uint16_t* hy = reinterpret_cast<const uint16_t*>(&vy);
    const uint16_t* hx = reinterpret_cast<const uint16_t*>(&vx);
    const uint16_t* hg = reinterpret_cast<const uint16_t*>(&vg);
    uint16_t* ho = reinterpret_cast<uint16_t*>(&vo);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float res = load_as_f32<DTYPE>(hy, j) + load_as_f32<DTYPE>(hg, j) * load_as_f32<DTYPE>(hx, j);
        store_from_f32<DTYPE>(ho, j, res);
    }
    reinterpret_cast<uint4*>(Out)[idx] = vo;
}

template <int DTYPE>
__global__ __launch_bounds__(256, 4)
void fused_gated_residual_scalar_kernel(
    const void* __restrict__ Y,
    const void* __restrict__ X,
    const void* __restrict__ gate,
    void* __restrict__ Out,
    int32_t B,
    int32_t N,
    int32_t D,
    int32_t broadcast_seq) {
    const int64_t total = int64_t(B) * N * D;
    const int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    int64_t g_idx = idx;
    if (broadcast_seq) {
        int32_t d_i = static_cast<int32_t>(idx % D);
        int32_t b_i = static_cast<int32_t>(idx / (int64_t(N) * D));
        g_idx = int64_t(b_i) * D + d_i;
    }

    float res = load_as_f32<DTYPE>(Y, idx) + load_as_f32<DTYPE>(gate, g_idx) * load_as_f32<DTYPE>(X, idx);
    store_from_f32<DTYPE>(Out, idx, res);
}

// ---------------------------------------------------------------------------
// 4. Fused SwiGLU: X[M, 2*H] -> Out[M, H] = silu(X[:, :H]) * X[:, H:]
// ---------------------------------------------------------------------------
template <int DTYPE>
__global__ __launch_bounds__(256, 4)
void fused_swiglu_vec8_kernel(
    const void* __restrict__ X,
    void* __restrict__ Out,
    int32_t M,
    int32_t H_u4) {
    const int64_t total_u4 = int64_t(M) * H_u4;
    const int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_u4) return;

    const int32_t row = static_cast<int32_t>(idx / H_u4);
    const int32_t col = static_cast<int32_t>(idx % H_u4);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
    const int64_t gate_idx = int64_t(row) * (2 * H_u4) + col;
    const int64_t up_idx = gate_idx + H_u4;

    uint4 vg = x_u4[gate_idx];
    uint4 vu = x_u4[up_idx];
    uint4 vo;

    const uint16_t* hg = reinterpret_cast<const uint16_t*>(&vg);
    const uint16_t* hu = reinterpret_cast<const uint16_t*>(&vu);
    uint16_t* ho = reinterpret_cast<uint16_t*>(&vo);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = load_as_f32<DTYPE>(hg, j);
        float u = load_as_f32<DTYPE>(hu, j);
        float silu_g = g / (1.0f + __expf(-g));
        store_from_f32<DTYPE>(ho, j, silu_g * u);
    }
    reinterpret_cast<uint4*>(Out)[idx] = vo;
}

template <int DTYPE>
__global__ __launch_bounds__(256, 4)
void fused_swiglu_scalar_kernel(
    const void* __restrict__ X,
    void* __restrict__ Out,
    int32_t M,
    int32_t H) {
    const int64_t total = int64_t(M) * H;
    const int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t row = static_cast<int32_t>(idx / H);
    const int32_t col = static_cast<int32_t>(idx % H);
    const int64_t base = int64_t(row) * (2 * H) + col;
    float g = load_as_f32<DTYPE>(X, base);
    float u = load_as_f32<DTYPE>(X, base + H);
    store_from_f32<DTYPE>(Out, idx, (g / (1.0f + __expf(-g))) * u);
}

// ---------------------------------------------------------------------------
// 5. 超级融合 SwiGLU + Rowwise INT8 动态量化：消除中间 [M, H] BF16 张量往返 DRAM
// Grid: (M,), Block: 256 threads
// ---------------------------------------------------------------------------
template <int DTYPE>
__global__ __launch_bounds__(256, 2)
void fused_swiglu_quant_int8_kernel(
    const void* __restrict__ X,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_scale,
    int32_t M,
    int32_t H) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;

    const bool vec8 = ((H & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(X_q) & 7u) == 0u);
    const int h_u4 = vec8 ? (H >> 3) : 0;

    constexpr int MAX_REG_ITERS = 6;  // 256 * 8 * 6 = 12288（完整覆盖 Qwen/Flux MLP H=12288）
    const bool single_pass = vec8 && (h_u4 <= MAX_REG_ITERS * 256);
    float reg_val[MAX_REG_ITERS][8];

    float local_max = 0.0f;
    if (single_pass) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X) + int64_t(row) * (2 * h_u4);
        #pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            const int i = tid + it * 256;
            if (i < h_u4) {
                const uint4 vg = x_u4[i];
                const uint4 vu = x_u4[i + h_u4];
                const float2 g0 = unpack_pair_to_f32<DTYPE>(vg.x);
                const float2 g1 = unpack_pair_to_f32<DTYPE>(vg.y);
                const float2 g2 = unpack_pair_to_f32<DTYPE>(vg.z);
                const float2 g3 = unpack_pair_to_f32<DTYPE>(vg.w);
                const float2 u0 = unpack_pair_to_f32<DTYPE>(vu.x);
                const float2 u1 = unpack_pair_to_f32<DTYPE>(vu.y);
                const float2 u2 = unpack_pair_to_f32<DTYPE>(vu.z);
                const float2 u3 = unpack_pair_to_f32<DTYPE>(vu.w);
                const float gs[8] = {g0.x, g0.y, g1.x, g1.y, g2.x, g2.y, g3.x, g3.y};
                const float us[8] = {u0.x, u0.y, u1.x, u1.y, u2.x, u2.y, u3.x, u3.y};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v = (gs[j] / (1.0f + __expf(-gs[j]))) * us[j];
                    reg_val[it][j] = v;
                    local_max = fmaxf(local_max, fabsf(v));
                }
            }
        }
    } else {
        const int64_t row_base = int64_t(row) * (2 * H);
        for (int col = tid; col < H; col += 256) {
            float g = load_as_f32<DTYPE>(X, row_base + col);
            float u = load_as_f32<DTYPE>(X, row_base + H + col);
            float v = (g / (1.0f + __expf(-g))) * u;
            local_max = fmaxf(local_max, fabsf(v));
        }
    }

    local_max = warp_reduce_max(local_max);
    __shared__ float s_wmax[8];
    if ((tid & 31) == 0) s_wmax[tid >> 5] = local_max;
    __syncthreads();

    if (tid == 0) {
        float mx = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_wmax[w]);
        float sc = fmaxf(mx * (1.0f / 127.0f), 1e-6f);
        s_wmax[0] = 1.0f / sc;
        X_scale[row] = sc;
    }
    __syncthreads();
    const float inv_s = s_wmax[0];

    if (single_pass) {
        uint2* dst_u2 = reinterpret_cast<uint2*>(X_q + int64_t(row) * H);
        #pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            const int i = tid + it * 256;
            if (i < h_u4) {
                uint2 out_u2;
                out_u2.x = pack_4_s8_from_f32(
                    reg_val[it][0] * inv_s, reg_val[it][1] * inv_s,
                    reg_val[it][2] * inv_s, reg_val[it][3] * inv_s);
                out_u2.y = pack_4_s8_from_f32(
                    reg_val[it][4] * inv_s, reg_val[it][5] * inv_s,
                    reg_val[it][6] * inv_s, reg_val[it][7] * inv_s);
                dst_u2[i] = out_u2;
            }
        }
    } else {
        const int64_t row_base = int64_t(row) * (2 * H);
        const int64_t out_base = int64_t(row) * H;
        for (int col = tid; col < H; col += 256) {
            float g = load_as_f32<DTYPE>(X, row_base + col);
            float u = load_as_f32<DTYPE>(X, row_base + H + col);
            float v = (g / (1.0f + __expf(-g))) * u;
            int32_t qv = max(-127, min(127, __float2int_rn(v * inv_s)));
            X_q[out_base + col] = static_cast<int8_t>(qv);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. 超级融合 AdaLN + Rowwise INT8 动态量化：单遍完成 LN + Modulate + INT8 量化
// Grid: (N, B), Block: 256 threads
// ---------------------------------------------------------------------------
template <int DTYPE>
__global__ __launch_bounds__(256, 2)
void fused_adaln_quant_int8_kernel(
    const void* __restrict__ X,
    const void* __restrict__ scale,
    const void* __restrict__ shift,
    int8_t* __restrict__ Out_q,
    float* __restrict__ Out_scale,
    int32_t N,
    int32_t D,
    int32_t broadcast_seq,
    float eps) {
    const int n = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t row_idx = int64_t(b) * N + n;
    const int64_t row_off = row_idx * D;
    const int64_t mod_off = broadcast_seq ? (int64_t(b) * D) : row_off;

    const bool vec8 = ((D & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(Out_q) & 7u) == 0u);
    const int n_u4 = vec8 ? (D >> 3) : 0;

    constexpr int MAX_REG_ITERS = 4;  // 256 * 8 * 4 = 8192
    const bool single_pass = vec8 && (n_u4 <= MAX_REG_ITERS * 256);
    float reg_val[MAX_REG_ITERS][8];

    float sum = 0.0f;
    float sum_sq = 0.0f;
    if (single_pass) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(X) + row_off);
        #pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            const int i = tid + it * 256;
            if (i < n_u4) {
                const uint4 v = x_u4[i];
                const float2 p0 = unpack_pair_to_f32<DTYPE>(v.x);
                const float2 p1 = unpack_pair_to_f32<DTYPE>(v.y);
                const float2 p2 = unpack_pair_to_f32<DTYPE>(v.z);
                const float2 p3 = unpack_pair_to_f32<DTYPE>(v.w);
                reg_val[it][0] = p0.x; reg_val[it][1] = p0.y;
                reg_val[it][2] = p1.x; reg_val[it][3] = p1.y;
                reg_val[it][4] = p2.x; reg_val[it][5] = p2.y;
                reg_val[it][6] = p3.x; reg_val[it][7] = p3.y;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum += reg_val[it][j];
                    sum_sq = fmaf(reg_val[it][j], reg_val[it][j], sum_sq);
                }
            }
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            float fv = load_as_f32<DTYPE>(X, row_off + d);
            sum += fv;
            sum_sq = fmaf(fv, fv, sum_sq);
        }
    }

    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    if ((tid & 31) == 0) {
        s_sum[tid >> 5] = sum;
        s_sq[tid >> 5] = sum_sq;
    }
    __syncthreads();

    if (tid == 0) {
        float ts = 0.0f, tq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { ts += s_sum[w]; tq += s_sq[w]; }
        float inv_d = 1.0f / float(D);
        float mean = ts * inv_d;
        float var = fmaxf(tq * inv_d - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sq[0] = rsqrtf(var + eps);
    }
    __syncthreads();
    const float mean = s_sum[0];
    const float rstd = s_sq[0];

    float local_max = 0.0f;
    if (single_pass) {
        const uint4* sc_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(scale) + mod_off);
        const uint4* sh_u4 = shift
            ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(shift) + mod_off)
            : nullptr;
        #pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            const int i = tid + it * 256;
            if (i < n_u4) {
                const uint4 vsc = sc_u4[i];
                const uint4 vsh = sh_u4 ? sh_u4[i] : make_uint4(0, 0, 0, 0);
                const float2 c0 = unpack_pair_to_f32<DTYPE>(vsc.x);
                const float2 c1 = unpack_pair_to_f32<DTYPE>(vsc.y);
                const float2 c2 = unpack_pair_to_f32<DTYPE>(vsc.z);
                const float2 c3 = unpack_pair_to_f32<DTYPE>(vsc.w);
                const float2 h0 = sh_u4 ? unpack_pair_to_f32<DTYPE>(vsh.x) : make_float2(0.f, 0.f);
                const float2 h1 = sh_u4 ? unpack_pair_to_f32<DTYPE>(vsh.y) : make_float2(0.f, 0.f);
                const float2 h2 = sh_u4 ? unpack_pair_to_f32<DTYPE>(vsh.z) : make_float2(0.f, 0.f);
                const float2 h3 = sh_u4 ? unpack_pair_to_f32<DTYPE>(vsh.w) : make_float2(0.f, 0.f);
                const float cs[8] = {c0.x, c0.y, c1.x, c1.y, c2.x, c2.y, c3.x, c3.y};
                const float hs[8] = {h0.x, h0.y, h1.x, h1.y, h2.x, h2.y, h3.x, h3.y};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v = fmaf((reg_val[it][j] - mean) * rstd, 1.0f + cs[j], hs[j]);
                    reg_val[it][j] = v;
                    local_max = fmaxf(local_max, fabsf(v));
                }
            }
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            float norm_v = (load_as_f32<DTYPE>(X, row_off + d) - mean) * rstd;
            float sc_v = 1.0f + load_as_f32<DTYPE>(scale, mod_off + d);
            float sh_v = shift ? load_as_f32<DTYPE>(shift, mod_off + d) : 0.0f;
            local_max = fmaxf(local_max, fabsf(fmaf(norm_v, sc_v, sh_v)));
        }
    }

    local_max = warp_reduce_max(local_max);
    if ((tid & 31) == 0) s_sum[tid >> 5] = local_max;
    __syncthreads();

    if (tid == 0) {
        float mx = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_sum[w]);
        float sc = fmaxf(mx * (1.0f / 127.0f), 1e-6f);
        s_sum[0] = 1.0f / sc;
        Out_scale[row_idx] = sc;
    }
    __syncthreads();
    const float inv_s = s_sum[0];

    if (single_pass) {
        uint2* dst_u2 = reinterpret_cast<uint2*>(Out_q + row_off);
        #pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            const int i = tid + it * 256;
            if (i < n_u4) {
                uint2 out_u2;
                out_u2.x = pack_4_s8_from_f32(
                    reg_val[it][0] * inv_s, reg_val[it][1] * inv_s,
                    reg_val[it][2] * inv_s, reg_val[it][3] * inv_s);
                out_u2.y = pack_4_s8_from_f32(
                    reg_val[it][4] * inv_s, reg_val[it][5] * inv_s,
                    reg_val[it][6] * inv_s, reg_val[it][7] * inv_s);
                dst_u2[i] = out_u2;
            }
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            float norm_v = (load_as_f32<DTYPE>(X, row_off + d) - mean) * rstd;
            float sc_v = 1.0f + load_as_f32<DTYPE>(scale, mod_off + d);
            float sh_v = shift ? load_as_f32<DTYPE>(shift, mod_off + d) : 0.0f;
            int32_t qv = max(-127, min(127, __float2int_rn(fmaf(norm_v, sc_v, sh_v) * inv_s)));
            Out_q[row_off + d] = static_cast<int8_t>(qv);
        }
    }
}

}  // namespace

SM89_API int32_t sm89_fused_adaln(
    const void* X, const void* scale, const void* shift, void* Out,
    int32_t B, int32_t N, int32_t D, int32_t broadcast_seq,
    float eps, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !scale || !Out || B <= 0 || N <= 0 || D <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 grid(N, B);
    if (dtype_code == DTYPE_FP16) {
        fused_adaln_kernel<DTYPE_FP16><<<grid, 256, 0, stream>>>(
            X, scale, shift, Out, N, D, broadcast_seq, eps);
    } else if (dtype_code == DTYPE_BF16) {
        fused_adaln_kernel<DTYPE_BF16><<<grid, 256, 0, stream>>>(
            X, scale, shift, Out, N, D, broadcast_seq, eps);
    } else {
        return -2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_fused_rmsnorm_rope(
    const void* X, const void* weight, const float* freqs_cis, void* Out,
    int32_t B, int32_t H, int32_t N, int32_t D, int32_t layout_hnd,
    float eps, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !freqs_cis || !Out || B <= 0 || H <= 0 || N <= 0) return -1;
    if (D != 64 && D != 128) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int total_heads = B * H * N;
    const int grid = (total_heads + 3) / 4;

    if (D == 128) {
        if (dtype_code == DTYPE_FP16) {
            fused_rmsnorm_rope_warp_kernel<128, DTYPE_FP16><<<grid, 128, 0, stream>>>(
                X, weight, freqs_cis, Out, B, H, N, layout_hnd, eps);
        } else if (dtype_code == DTYPE_BF16) {
            fused_rmsnorm_rope_warp_kernel<128, DTYPE_BF16><<<grid, 128, 0, stream>>>(
                X, weight, freqs_cis, Out, B, H, N, layout_hnd, eps);
        } else {
            return -3;
        }
    } else {
        if (dtype_code == DTYPE_FP16) {
            fused_rmsnorm_rope_warp_kernel<64, DTYPE_FP16><<<grid, 128, 0, stream>>>(
                X, weight, freqs_cis, Out, B, H, N, layout_hnd, eps);
        } else if (dtype_code == DTYPE_BF16) {
            fused_rmsnorm_rope_warp_kernel<64, DTYPE_BF16><<<grid, 128, 0, stream>>>(
                X, weight, freqs_cis, Out, B, H, N, layout_hnd, eps);
        } else {
            return -3;
        }
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_fused_gated_residual(
    const void* Y, const void* X, const void* gate, void* Out,
    int32_t B, int32_t N, int32_t D, int32_t broadcast_seq,
    int32_t dtype_code, uint64_t stream_handle) {
    if (!Y || !X || !gate || !Out || B <= 0 || N <= 0 || D <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if ((D & 7) == 0) {
        int32_t d_u4 = D >> 3;
        int64_t total_u4 = int64_t(B) * N * d_u4;
        int grid = static_cast<int>((total_u4 + 255) / 256);
        if (dtype_code == DTYPE_FP16) {
            fused_gated_residual_vec8_kernel<DTYPE_FP16><<<grid, 256, 0, stream>>>(
                Y, X, gate, Out, B, N, d_u4, broadcast_seq);
        } else if (dtype_code == DTYPE_BF16) {
            fused_gated_residual_vec8_kernel<DTYPE_BF16><<<grid, 256, 0, stream>>>(
                Y, X, gate, Out, B, N, d_u4, broadcast_seq);
        } else {
            return -2;
        }
    } else {
        int64_t total = int64_t(B) * N * D;
        int grid = static_cast<int>((total + 255) / 256);
        if (dtype_code == DTYPE_FP16) {
            fused_gated_residual_scalar_kernel<DTYPE_FP16><<<grid, 256, 0, stream>>>(
                Y, X, gate, Out, B, N, D, broadcast_seq);
        } else if (dtype_code == DTYPE_BF16) {
            fused_gated_residual_scalar_kernel<DTYPE_BF16><<<grid, 256, 0, stream>>>(
                Y, X, gate, Out, B, N, D, broadcast_seq);
        } else {
            return -2;
        }
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_fused_swiglu(
    const void* X, void* Out, int32_t M, int32_t H,
    int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !Out || M <= 0 || H <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if ((H & 7) == 0) {
        int32_t h_u4 = H >> 3;
        int64_t total_u4 = int64_t(M) * h_u4;
        int grid = static_cast<int>((total_u4 + 255) / 256);
        if (dtype_code == DTYPE_FP16) {
            fused_swiglu_vec8_kernel<DTYPE_FP16><<<grid, 256, 0, stream>>>(X, Out, M, h_u4);
        } else if (dtype_code == DTYPE_BF16) {
            fused_swiglu_vec8_kernel<DTYPE_BF16><<<grid, 256, 0, stream>>>(X, Out, M, h_u4);
        } else {
            return -2;
        }
    } else {
        int64_t total = int64_t(M) * H;
        int grid = static_cast<int>((total + 255) / 256);
        if (dtype_code == DTYPE_FP16) {
            fused_swiglu_scalar_kernel<DTYPE_FP16><<<grid, 256, 0, stream>>>(X, Out, M, H);
        } else if (dtype_code == DTYPE_BF16) {
            fused_swiglu_scalar_kernel<DTYPE_BF16><<<grid, 256, 0, stream>>>(X, Out, M, H);
        } else {
            return -2;
        }
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_fused_swiglu_quant_int8(
    const void* X, int8_t* X_q, float* X_scale,
    int32_t M, int32_t H, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !X_q || !X_scale || M <= 0 || H <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (dtype_code == DTYPE_FP16) {
        fused_swiglu_quant_int8_kernel<DTYPE_FP16><<<M, 256, 0, stream>>>(X, X_q, X_scale, M, H);
    } else if (dtype_code == DTYPE_BF16) {
        fused_swiglu_quant_int8_kernel<DTYPE_BF16><<<M, 256, 0, stream>>>(X, X_q, X_scale, M, H);
    } else {
        return -2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_fused_adaln_quant_int8(
    const void* X, const void* scale, const void* shift,
    int8_t* Out_q, float* Out_scale,
    int32_t B, int32_t N, int32_t D, int32_t broadcast_seq,
    float eps, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !scale || !Out_q || !Out_scale || B <= 0 || N <= 0 || D <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 grid(N, B);
    if (dtype_code == DTYPE_FP16) {
        fused_adaln_quant_int8_kernel<DTYPE_FP16><<<grid, 256, 0, stream>>>(
            X, scale, shift, Out_q, Out_scale, N, D, broadcast_seq, eps);
    } else if (dtype_code == DTYPE_BF16) {
        fused_adaln_quant_int8_kernel<DTYPE_BF16><<<grid, 256, 0, stream>>>(
            X, scale, shift, Out_q, Out_scale, N, D, broadcast_seq, eps);
    } else {
        return -2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_fused_qk_rmsnorm_rope(
    const void* Q, const void* K, const void* w_q, const void* w_k,
    const float* freqs_cis, void* Q_out, void* K_out,
    int32_t B, int32_t H_q, int32_t H_kv, int32_t N, int32_t D,
    int32_t pe_broadcast_b, float eps, int32_t dtype_code, uint64_t stream_handle) {
    if (!Q || !K || !freqs_cis || !Q_out || !K_out || B <= 0 || H_q <= 0 || H_kv <= 0 || N <= 0) return -1;
    if (D != 64 && D != 128) return -3;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int64_t total_warps = int64_t(B) * N * (H_q + H_kv);
    const int grid = static_cast<int>((total_warps + 3) / 4);
    if (D == 128) {
        if (dtype_code == DTYPE_FP16) {
            fused_qk_rmsnorm_rope_nhd_kernel<128, DTYPE_FP16><<<grid, 128, 0, stream>>>(
                Q, K, w_q, w_k, freqs_cis, Q_out, K_out, B, H_q, H_kv, N, pe_broadcast_b, eps);
        } else if (dtype_code == DTYPE_BF16) {
            fused_qk_rmsnorm_rope_nhd_kernel<128, DTYPE_BF16><<<grid, 128, 0, stream>>>(
                Q, K, w_q, w_k, freqs_cis, Q_out, K_out, B, H_q, H_kv, N, pe_broadcast_b, eps);
        } else {
            return -2;
        }
    } else {
        if (dtype_code == DTYPE_FP16) {
            fused_qk_rmsnorm_rope_nhd_kernel<64, DTYPE_FP16><<<grid, 128, 0, stream>>>(
                Q, K, w_q, w_k, freqs_cis, Q_out, K_out, B, H_q, H_kv, N, pe_broadcast_b, eps);
        } else if (dtype_code == DTYPE_BF16) {
            fused_qk_rmsnorm_rope_nhd_kernel<64, DTYPE_BF16><<<grid, 128, 0, stream>>>(
                Q, K, w_q, w_k, freqs_cis, Q_out, K_out, B, H_q, H_kv, N, pe_broadcast_b, eps);
        } else {
            return -2;
        }
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

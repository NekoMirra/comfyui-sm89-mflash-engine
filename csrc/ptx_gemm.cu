#include "common_ptx.cuh"
#include "sm89_ptx_api.h"

#include <type_traits>

using namespace sm89_ptx;

namespace {

// ---------------------------------------------------------------------------
// 1. 单遍寄存器驻留逐行动态量化：INT8 / FP8 E4M3（K<=12288 仅读 1 遍 DRAM，0-spill）
// ---------------------------------------------------------------------------
template <int DTYPE, bool IS_FP8>
__global__ __launch_bounds__(256, 4)
void quantize_rowwise_kernel(
    const void* __restrict__ X,
    uint8_t* __restrict__ X_q,
    float* __restrict__ X_scale,
    int32_t M,
    int32_t K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int64_t row_off = int64_t(row) * K;

    const bool vec8 = ((K & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(X_q) & 7u) == 0u);
    const int n_u4 = vec8 ? (K >> 3) : 0;

    constexpr int MAX_REG_ITERS = 6;  // 256 * 8 * 6 = 12288 元素，覆盖所有 DiT 隐藏维
    const bool single_pass = vec8 && (n_u4 <= MAX_REG_ITERS * 256);

    uint4 reg_x[MAX_REG_ITERS];
    float local_max = 0.0f;

    if (single_pass) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(X) + row_off);
        #pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            const int i = tid + it * 256;
            if (i < n_u4) {
                uint4 v = src_u4[i];
                reg_x[it] = v;
                const float2 p0 = unpack_pair_to_f32<DTYPE>(v.x);
                const float2 p1 = unpack_pair_to_f32<DTYPE>(v.y);
                const float2 p2 = unpack_pair_to_f32<DTYPE>(v.z);
                const float2 p3 = unpack_pair_to_f32<DTYPE>(v.w);
                float m01 = fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y)));
                float m23 = fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)), fmaxf(fabsf(p3.x), fabsf(p3.y)));
                local_max = fmaxf(local_max, fmaxf(m01, m23));
            }
        }
    } else if (vec8) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(X) + row_off);
        for (int i = tid; i < n_u4; i += 256) {
            uint4 v = src_u4[i];
            const float2 p0 = unpack_pair_to_f32<DTYPE>(v.x);
            const float2 p1 = unpack_pair_to_f32<DTYPE>(v.y);
            const float2 p2 = unpack_pair_to_f32<DTYPE>(v.z);
            const float2 p3 = unpack_pair_to_f32<DTYPE>(v.w);
            float m01 = fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y)));
            float m23 = fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)), fmaxf(fabsf(p3.x), fabsf(p3.y)));
            local_max = fmaxf(local_max, fmaxf(m01, m23));
        }
    } else {
        for (int col = tid; col < K; col += 256) {
            local_max = fmaxf(local_max, fabsf(load_as_f32<DTYPE>(X, row_off + col)));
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
        constexpr float QMAX = IS_FP8 ? 448.0f : 127.0f;
        float sc = fmaxf(mx * (1.0f / QMAX), 1e-6f);
        s_wmax[0] = 1.0f / sc;
        X_scale[row] = sc;
    }
    __syncthreads();
    const float inv_s = s_wmax[0];

    auto quant_pack_u4 = [&](uint4 v) -> uint2 {
        const float2 p0 = unpack_pair_to_f32<DTYPE>(v.x);
        const float2 p1 = unpack_pair_to_f32<DTYPE>(v.y);
        const float2 p2 = unpack_pair_to_f32<DTYPE>(v.z);
        const float2 p3 = unpack_pair_to_f32<DTYPE>(v.w);
        uint2 out_u2;
        if constexpr (IS_FP8) {
            out_u2.x = pack_4_e4m3_from_f32(p0.x * inv_s, p0.y * inv_s, p1.x * inv_s, p1.y * inv_s);
            out_u2.y = pack_4_e4m3_from_f32(p2.x * inv_s, p2.y * inv_s, p3.x * inv_s, p3.y * inv_s);
        } else {
            out_u2.x = pack_4_s8_from_f32(p0.x * inv_s, p0.y * inv_s, p1.x * inv_s, p1.y * inv_s);
            out_u2.y = pack_4_s8_from_f32(p2.x * inv_s, p2.y * inv_s, p3.x * inv_s, p3.y * inv_s);
        }
        return out_u2;
    };

    if (single_pass) {
        uint2* dst_u2 = reinterpret_cast<uint2*>(X_q + row_off);
        #pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            const int i = tid + it * 256;
            if (i < n_u4) {
                dst_u2[i] = quant_pack_u4(reg_x[it]);
            }
        }
    } else if (vec8) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(X) + row_off);
        uint2* dst_u2 = reinterpret_cast<uint2*>(X_q + row_off);
        for (int i = tid; i < n_u4; i += 256) {
            dst_u2[i] = quant_pack_u4(src_u4[i]);
        }
    } else {
        for (int col = tid; col < K; col += 256) {
            float fv = load_as_f32<DTYPE>(X, row_off + col) * inv_s;
            if constexpr (IS_FP8) {
                uint16_t e2 = cvt_f32x2_to_e4m3x2(fv, 0.0f);
                X_q[row_off + col] = static_cast<uint8_t>(e2 & 0xFFu);
            } else {
                int32_t qv = max(-127, min(127, __float2int_rn(fv)));
                X_q[row_off + col] = static_cast<uint8_t>(qv & 0xFF);
            }
        }
    }
}

// Group-M 2D Threadblock Swizzle：锁住 RTX 4060 32MB L2 Cache，消除宽矩阵 (N>=12288) L2 抖动
template <int GROUP_M>
__device__ __forceinline__ void swizzle_cta_2d(
    int32_t linear_bid, int32_t grid_m, int32_t grid_n, int32_t& pid_m, int32_t& pid_n) {
    const int32_t num_pid_in_group = GROUP_M * grid_n;
    const int32_t group_id = linear_bid / num_pid_in_group;
    const int32_t first_pid_m = group_id * GROUP_M;
    const int32_t group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int32_t pid_in_group = linear_bid - group_id * num_pid_in_group;
    pid_m = first_pid_m + (pid_in_group % group_size_m);
    pid_n = pid_in_group / group_size_m;
}

// 无栈帧 16B 尾部安全拷贝到共享内存
__device__ __forceinline__ void copy_16b_tail_to_smem(
    uint8_t* dst, const uint8_t* src, bool row_valid, int32_t g_k, int32_t K) {
    if (row_valid && g_k + 16 <= K && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    } else if (row_valid && g_k < K) {
        const int rem = min(16, K - g_k);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            dst[j] = (j < rem) ? src[j] : 0;
        }
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
}

// ---------------------------------------------------------------------------
// 1b. 寄存器内 Radix-4 Regular Hadamard-256 变换（严格匹配 comfy_kitchen ConvRot）
// H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]], H256 = (H4 ⊗ H4 ⊗ H4 ⊗ H4) / 16
// 单 warp (32 lane) 持 256 元素，每 lane 持 8 连续元素，零共享内存、零 bank conflict
// ---------------------------------------------------------------------------
__device__ __forceinline__ void regular_h4_step(float& a, float& b, float& c, float& d) {
    const float s = (a + b) + (c + d);
    const float na = fmaf(-2.0f, d, s);
    const float nb = fmaf(-2.0f, c, s);
    const float nc = fmaf(-2.0f, b, s);
    const float nd = fmaf(-2.0f, a, s);
    a = na;
    b = nb;
    c = nc;
    d = nd;
}

__device__ __forceinline__ void regular_hadamard256_warp(float v[8]) {
    // Stage 0: 基4 步长1（线程内两组 4 元组）
    regular_h4_step(v[0], v[1], v[2], v[3]);
    regular_h4_step(v[4], v[5], v[6], v[7]);

    // Stage 1: 基4 步长4（偶数 lane 持 b1=0,1，奇数 lane 持 b1=2,3；shfl_xor 1 无分支对称）
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j];
        const float b = v[j + 4];
        const float c = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
        const float d = __shfl_xor_sync(0xFFFFFFFFu, b, 1);
        const float s = (a + b) + (c + d);
        v[j] = fmaf(-2.0f, d, s);
        v[j + 4] = fmaf(-2.0f, c, s);
    }

    // Stage 2: 基4 步长16（lane bit 1..2；反位置恒为 lane^6）
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x0 = v[j];
        const float x1 = __shfl_xor_sync(0xFFFFFFFFu, x0, 2);
        const float x2 = __shfl_xor_sync(0xFFFFFFFFu, x0, 4);
        const float x3 = __shfl_xor_sync(0xFFFFFFFFu, x0, 6);
        v[j] = (x0 + x1) + (x2 - x3);
    }

    // Stage 3: 基4 步长64（lane bit 3..4；反位置恒为 lane^24）并乘 1/sqrt(256)=0.0625
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x0 = v[j];
        const float x1 = __shfl_xor_sync(0xFFFFFFFFu, x0, 8);
        const float x2 = __shfl_xor_sync(0xFFFFFFFFu, x0, 16);
        const float x3 = __shfl_xor_sync(0xFFFFFFFFu, x0, 24);
        v[j] = ((x0 + x1) + (x2 - x3)) * 0.0625f;
    }
}

__device__ __forceinline__ float silu_fast_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// INPUT_ACT: 0=直接输入 X[M, K], 1=融合 SwiGLU (X[M, 2*K] -> silu(X[:,:K])*X[:,K:])
template <int DTYPE, int INPUT_ACT, int MAX_G, int MIN_BLOCKS>
__global__ __launch_bounds__(256, MIN_BLOCKS)
void quantize_rowwise_convrot256_kernel(
    const void* __restrict__ X,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_scale,
    int32_t M,
    int32_t K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int n_groups = K >> 8; // K / 256

    const int64_t x_row_off = (INPUT_ACT == 1) ? (int64_t(row) * (int64_t(K) * 2)) : (int64_t(row) * K);
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(X) + x_row_off;
    int8_t* dst_row = X_q + int64_t(row) * K;

    float reg[MAX_G > 0 ? MAX_G : 1][8];
    float local_max = 0.0f;

    auto load_group = [&](int g, float out[8]) {
        const int col = (g << 8) + (lane << 3);
        const uint4 v = *reinterpret_cast<const uint4*>(x16 + col);
        const float2 p0 = unpack_pair_to_f32<DTYPE>(v.x);
        const float2 p1 = unpack_pair_to_f32<DTYPE>(v.y);
        const float2 p2 = unpack_pair_to_f32<DTYPE>(v.z);
        const float2 p3 = unpack_pair_to_f32<DTYPE>(v.w);
        if constexpr (INPUT_ACT == 1) {
            const uint4 u = *reinterpret_cast<const uint4*>(x16 + K + col);
            const float2 u0 = unpack_pair_to_f32<DTYPE>(u.x);
            const float2 u1 = unpack_pair_to_f32<DTYPE>(u.y);
            const float2 u2 = unpack_pair_to_f32<DTYPE>(u.z);
            const float2 u3 = unpack_pair_to_f32<DTYPE>(u.w);
            out[0] = silu_fast_f32(p0.x) * u0.x;
            out[1] = silu_fast_f32(p0.y) * u0.y;
            out[2] = silu_fast_f32(p1.x) * u1.x;
            out[3] = silu_fast_f32(p1.y) * u1.y;
            out[4] = silu_fast_f32(p2.x) * u2.x;
            out[5] = silu_fast_f32(p2.y) * u2.y;
            out[6] = silu_fast_f32(p3.x) * u3.x;
            out[7] = silu_fast_f32(p3.y) * u3.y;
        } else {
            out[0] = p0.x; out[1] = p0.y;
            out[2] = p1.x; out[3] = p1.y;
            out[4] = p2.x; out[5] = p2.y;
            out[6] = p3.x; out[7] = p3.y;
        }
        regular_hadamard256_warp(out);
    };

    if constexpr (MAX_G > 0) {
        #pragma unroll
        for (int it = 0; it < MAX_G; ++it) {
            const int g = warp + it * 8;
            if (g < n_groups) {
                load_group(g, reg[it]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    local_max = fmaxf(local_max, fabsf(reg[it][j]));
                }
            }
        }
    } else {
        for (int g = warp; g < n_groups; g += 8) {
            float tmp[8];
            load_group(g, tmp);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                local_max = fmaxf(local_max, fabsf(tmp[j]));
            }
        }
    }

    local_max = warp_reduce_max(local_max);
    __shared__ float s_wmax[8];
    if (lane == 0) s_wmax[warp] = local_max;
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

    auto store_group = [&](int g, const float vals[8]) {
        const int col = (g << 8) + (lane << 3);
        uint32_t q0 = pack_4_s8_from_f32(vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s);
        uint32_t q1 = pack_4_s8_from_f32(vals[4] * inv_s, vals[5] * inv_s, vals[6] * inv_s, vals[7] * inv_s);
        *reinterpret_cast<uint2*>(dst_row + col) = make_uint2(q0, q1);
    };

    if constexpr (MAX_G > 0) {
        #pragma unroll
        for (int it = 0; it < MAX_G; ++it) {
            const int g = warp + it * 8;
            if (g < n_groups) {
                store_group(g, reg[it]);
            }
        }
    } else {
        for (int g = warp; g < n_groups; g += 8) {
            float tmp[8];
            load_group(g, tmp);
            store_group(g, tmp);
        }
    }
}

// 单遍融合 AdaLN (LayerNorm * (1 + scale)) + ConvRot-256 + Rowwise INT8（覆盖 D <= 4096）
template <int DTYPE, int MAX_G>
__global__ __launch_bounds__(256, 4)
void fused_adaln_convrot256_kernel(
    const void* __restrict__ X,
    const void* __restrict__ scale,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_scale,
    int32_t N,
    int32_t D,
    int32_t broadcast_seq,
    float eps) {
    const int token = blockIdx.x;
    const int b = blockIdx.y;
    if (token >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = D >> 8;

    const int64_t row = int64_t(b) * N + token;
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(X) + row * D;
    const int64_t mod_row = broadcast_seq ? int64_t(b) : row;
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(scale) + mod_row * D;
    int8_t* dst_row = X_q + row * D;

    float reg[MAX_G][8];
    float sum = 0.0f;
    float sum_sq = 0.0f;

    #pragma unroll
    for (int it = 0; it < MAX_G; ++it) {
        const int g = warp + it * 8;
        if (g < n_groups) {
            const int col = (g << 8) + (lane << 3);
            const uint4 v = *reinterpret_cast<const uint4*>(x16 + col);
            const float2 p0 = unpack_pair_to_f32<DTYPE>(v.x);
            const float2 p1 = unpack_pair_to_f32<DTYPE>(v.y);
            const float2 p2 = unpack_pair_to_f32<DTYPE>(v.z);
            const float2 p3 = unpack_pair_to_f32<DTYPE>(v.w);
            reg[it][0] = p0.x; reg[it][1] = p0.y;
            reg[it][2] = p1.x; reg[it][3] = p1.y;
            reg[it][4] = p2.x; reg[it][5] = p2.y;
            reg[it][6] = p3.x; reg[it][7] = p3.y;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum += reg[it][j];
                sum_sq = fmaf(reg[it][j], reg[it][j], sum_sq);
            }
        }
    }

    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    if (lane == 0) {
        s_sum[warp] = sum;
        s_sq[warp] = sum_sq;
    }
    __syncthreads();

    if (tid == 0) {
        float ts = 0.0f, tq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            ts += s_sum[w];
            tq += s_sq[w];
        }
        const float inv_d = 1.0f / float(D);
        const float mean = ts * inv_d;
        const float var = fmaxf(tq * inv_d - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sq[0] = rsqrtf(var + eps);
    }
    __syncthreads();
    const float mean = s_sum[0];
    const float inv_std = s_sq[0];

    float local_max = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_G; ++it) {
        const int g = warp + it * 8;
        if (g < n_groups) {
            const int col = (g << 8) + (lane << 3);
            const uint4 sv = *reinterpret_cast<const uint4*>(s16 + col);
            const float2 sp0 = unpack_pair_to_f32<DTYPE>(sv.x);
            const float2 sp1 = unpack_pair_to_f32<DTYPE>(sv.y);
            const float2 sp2 = unpack_pair_to_f32<DTYPE>(sv.z);
            const float2 sp3 = unpack_pair_to_f32<DTYPE>(sv.w);
            reg[it][0] = ((reg[it][0] - mean) * inv_std) * (1.0f + sp0.x);
            reg[it][1] = ((reg[it][1] - mean) * inv_std) * (1.0f + sp0.y);
            reg[it][2] = ((reg[it][2] - mean) * inv_std) * (1.0f + sp1.x);
            reg[it][3] = ((reg[it][3] - mean) * inv_std) * (1.0f + sp1.y);
            reg[it][4] = ((reg[it][4] - mean) * inv_std) * (1.0f + sp2.x);
            reg[it][5] = ((reg[it][5] - mean) * inv_std) * (1.0f + sp2.y);
            reg[it][6] = ((reg[it][6] - mean) * inv_std) * (1.0f + sp3.x);
            reg[it][7] = ((reg[it][7] - mean) * inv_std) * (1.0f + sp3.y);
            regular_hadamard256_warp(reg[it]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                local_max = fmaxf(local_max, fabsf(reg[it][j]));
            }
        }
    }

    local_max = warp_reduce_max(local_max);
    if (lane == 0) s_sum[warp] = local_max;
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_sum[w]);
        float sc = fmaxf(mx * (1.0f / 127.0f), 1e-6f);
        s_sum[0] = 1.0f / sc;
        X_scale[row] = sc;
    }
    __syncthreads();
    const float inv_s = s_sum[0];

    #pragma unroll
    for (int it = 0; it < MAX_G; ++it) {
        const int g = warp + it * 8;
        if (g < n_groups) {
            const int col = (g << 8) + (lane << 3);
            uint32_t q0 = pack_4_s8_from_f32(reg[it][0] * inv_s, reg[it][1] * inv_s, reg[it][2] * inv_s, reg[it][3] * inv_s);
            uint32_t q1 = pack_4_s8_from_f32(reg[it][4] * inv_s, reg[it][5] * inv_s, reg[it][6] * inv_s, reg[it][7] * inv_s);
            *reinterpret_cast<uint2*>(dst_row + col) = make_uint2(q0, q1);
        }
    }
}

template <int DTYPE>
__device__ __forceinline__ float2 load_pair_as_f32(const void* ptr, int64_t idx_even) {
    const uint16_t* base = reinterpret_cast<const uint16_t*>(ptr) + idx_even;
    if ((reinterpret_cast<uintptr_t>(base) & 3u) == 0u) {
        return unpack_pair_to_f32<DTYPE>(*reinterpret_cast<const uint32_t*>(base));
    }
    return make_float2(load_as_f32<DTYPE>(ptr, idx_even), load_as_f32<DTYPE>(ptr, idx_even + 1));
}

// ---------------------------------------------------------------------------
// 2. 零溢出 W8A8 Tensor Core GEMM (INT8 4x / FP8 2x, m16n8k32)
// - 3-Stage 异步环形流水 + CuTe Swizzle<2,4,3> 零 bank conflict
// - BM=128, BN=128, BK=64: 4 warps (2x2, 64x64/warp, 4.0 MMAs/ldmatrix, 48KB smem, 2 CTAs/SM)
// - BM=64,  BN=128, BK=64: 4 warps (2x2, 32x64/warp, 36KB smem, 2 CTAs/SM)
// - B 片段 ldmatrix_x4 软件流水重叠 8 条连续 MMA；指针递推零 int64 乘法；32-bit 打包写回
// ---------------------------------------------------------------------------
template <bool IS_FP8, int OUT_DTYPE, int BM, bool HAS_RESIDUAL = false>
__global__ __launch_bounds__(128, 2)
void w8a8_ptx_gemm_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const float* __restrict__ A_scale,
    const float* __restrict__ B_scale,
    const void* __restrict__ bias,
    const void* residual,
    const void* __restrict__ gate,
    void* Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t w_scale_per_channel,
    int32_t gate_seq_len,
    int32_t grid_m,
    int32_t grid_n) {
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int NUM_STAGES = 3;
    constexpr int STRIDE_16B = BK / 16;  // 4
    constexpr int THREADS = 128;
    constexpr int WM = BM / 32;          // 4 (BM=128 -> 64行/warp) 或 2 (BM=64 -> 32行/warp)
    constexpr int A_ITERS = (BM * STRIDE_16B) / THREADS;  // 4 (BM=128) 或 2 (BM=64)
    constexpr int B_ITERS = (BN * STRIDE_16B) / THREADS;  // 4

    int32_t pid_m, pid_n;
    swizzle_cta_2d<8>(blockIdx.x, grid_m, grid_n, pid_m, pid_n);
    const int cta_m = pid_m * BM;
    const int cta_n = pid_n * BN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;  // 0..1
    const int warp_n = warp_id & 1;   // 0..1

    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t* smem_A_base = smem_raw;
    uint8_t* smem_B_base = smem_raw + NUM_STAGES * BM * BK;

    using AccT = typename std::conditional<IS_FP8, float, int32_t>::type;
    AccT acc[WM][8][4];
    #pragma unroll
    for (int m = 0; m < WM; ++m) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[m][n][0] = AccT(0);
            acc[m][n][1] = AccT(0);
            acc[m][n][2] = AccT(0);
            acc[m][n][3] = AccT(0);
        }
    }

    // 预计算 cp.async 偏移与全局起始指针（K 循环内仅做 += BK，零 int64 乘法）
    const int col16_t = tid & 3;
    const int row_base_t = tid >> 2;  // 0..31，每次迭代 +32 行
    const uint8_t* gA_ptr[A_ITERS];
    const uint8_t* gB_ptr[B_ITERS];
    int smA_off[A_ITERS];
    int smB_off[B_ITERS];
    bool a_row_valid[A_ITERS];
    bool b_row_valid[B_ITERS];

    #pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        const int row = row_base_t + i * 32;
        const int sw_c = swizzle_64b(row, col16_t);
        smA_off[i] = (row * STRIDE_16B + sw_c) * 16;
        const int g_m = cta_m + row;
        a_row_valid[i] = (g_m < M);
        gA_ptr[i] = A + int64_t(g_m < M ? g_m : 0) * K + col16_t * 16;
    }
    #pragma unroll
    for (int i = 0; i < B_ITERS; ++i) {
        const int row = row_base_t + i * 32;
        const int sw_c = swizzle_64b(row, col16_t);
        smB_off[i] = (row * STRIDE_16B + sw_c) * 16;
        const int g_n = cta_n + row;
        b_row_valid[i] = (g_n < N);
        gB_ptr[i] = B + int64_t(g_n < N ? g_n : 0) * K + col16_t * 16;
    }

    const bool full_mn = (cta_m + BM <= M) && (cta_n + BN <= N);
    const bool k_aligned_64 = ((K & 63) == 0);
    const bool k_aligned_16 = ((K & 15) == 0);
    const bool fast_path = full_mn && k_aligned_64;
    const int num_k_tiles = (K + BK - 1) / BK;

    // 预计算每个 warp 的 ldmatrix_x4 共享内存基址偏移（每轮仅加 stage 偏移）
    const int a_ld_row0 = warp_m * (WM * 16) + (lane & 15);
    const int a_ld_col_hi = (lane >> 4) & 1;
    const int b_ld_row0 = warp_n * 64 + (lane >> 4) * 8 + (lane & 7);
    const int b_ld_col_hi = (lane >> 3) & 1;

    int a_sm_off[2][WM];
    int b_sm_off[2][4];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int a_c16 = ks * 2 + a_ld_col_hi;
        #pragma unroll
        for (int wm = 0; wm < WM; ++wm) {
            const int r = a_ld_row0 + wm * 16;
            a_sm_off[ks][wm] = (r * STRIDE_16B + swizzle_64b(r, a_c16)) * 16;
        }
        const int b_c16 = ks * 2 + b_ld_col_hi;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int r = b_ld_row0 + g * 16;
            b_sm_off[ks][g] = (r * STRIDE_16B + swizzle_64b(r, b_c16)) * 16;
        }
    }

    auto load_tile_fast = [&](int stage) {
        uint8_t* smA = smem_A_base + stage * (BM * BK);
        uint8_t* smB = smem_B_base + stage * (BN * BK);
        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            cp_async_cg_16(smA + smA_off[i], gA_ptr[i]);
            gA_ptr[i] += BK;
        }
        #pragma unroll
        for (int i = 0; i < B_ITERS; ++i) {
            cp_async_cg_16(smB + smB_off[i], gB_ptr[i]);
            gB_ptr[i] += BK;
        }
        cp_async_commit();
    };

    auto load_tile_safe = [&](int k_tile, int stage) {
        const int g_k = k_tile * BK + col16_t * 16;
        uint8_t* smA = smem_A_base + stage * (BM * BK);
        uint8_t* smB = smem_B_base + stage * (BN * BK);
        if (k_aligned_16) {
            const bool k_ok = (g_k < K);
            #pragma unroll
            for (int i = 0; i < A_ITERS; ++i) {
                cp_async_cg_16_pred(smA + smA_off[i], gA_ptr[i], a_row_valid[i] && k_ok);
                gA_ptr[i] += BK;
            }
            #pragma unroll
            for (int i = 0; i < B_ITERS; ++i) {
                cp_async_cg_16_pred(smB + smB_off[i], gB_ptr[i], b_row_valid[i] && k_ok);
                gB_ptr[i] += BK;
            }
            cp_async_commit();
        } else {
            #pragma unroll
            for (int i = 0; i < A_ITERS; ++i) {
                copy_16b_tail_to_smem(smA + smA_off[i], gA_ptr[i], a_row_valid[i], g_k, K);
                gA_ptr[i] += BK;
            }
            #pragma unroll
            for (int i = 0; i < B_ITERS; ++i) {
                copy_16b_tail_to_smem(smB + smB_off[i], gB_ptr[i], b_row_valid[i], g_k, K);
                gB_ptr[i] += BK;
            }
        }
    };

    auto compute_stage = [&](int stage) {
        const uint8_t* smA = smem_A_base + stage * (BM * BK);
        const uint8_t* smB = smem_B_base + stage * (BN * BK);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frag[WM][4];
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                ldmatrix_x4(
                    a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                    smA + a_sm_off[ks][wm]);
            }

            // B 片段双缓冲：提前预载下一组 16x32 B 块，与当前 2*WM 条连续 MMA 完全重叠
            uint32_t b_cur[4], b_nxt[4];
            ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], smB + b_sm_off[ks][0]);

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                if (g < 3) {
                    ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], smB + b_sm_off[ks][g + 1]);
                }
                const int wn = g * 2;
                #pragma unroll
                for (int wm = 0; wm < WM; ++wm) {
                    if constexpr (IS_FP8) {
                        mma_m16n8k32_f32_e4m3(
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                            a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                            b_cur[0], b_cur[1],
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3]);
                        mma_m16n8k32_f32_e4m3(
                            acc[wm][wn + 1][0], acc[wm][wn + 1][1], acc[wm][wn + 1][2], acc[wm][wn + 1][3],
                            a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                            b_cur[2], b_cur[3],
                            acc[wm][wn + 1][0], acc[wm][wn + 1][1], acc[wm][wn + 1][2], acc[wm][wn + 1][3]);
                    } else {
                        mma_m16n8k32_s32_s8(
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                            a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                            b_cur[0], b_cur[1],
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3]);
                        mma_m16n8k32_s32_s8(
                            acc[wm][wn + 1][0], acc[wm][wn + 1][1], acc[wm][wn + 1][2], acc[wm][wn + 1][3],
                            a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                            b_cur[2], b_cur[3],
                            acc[wm][wn + 1][0], acc[wm][wn + 1][1], acc[wm][wn + 1][2], acc[wm][wn + 1][3]);
                    }
                }
                if (g < 3) {
                    b_cur[0] = b_nxt[0];
                    b_cur[1] = b_nxt[1];
                    b_cur[2] = b_nxt[2];
                    b_cur[3] = b_nxt[3];
                }
            }
        }
    };

    if (fast_path) {
        if (num_k_tiles > 0) load_tile_fast(0);
        if (num_k_tiles > 1) load_tile_fast(1);
        int cur_stage = 0;
        int prefetch_stage = 2;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            if (kt + 1 < num_k_tiles) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            if (kt + 2 < num_k_tiles) {
                load_tile_fast(prefetch_stage);
            }
            compute_stage(cur_stage);
            cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
            prefetch_stage = (prefetch_stage == 2) ? 0 : (prefetch_stage + 1);
        }
    } else {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES - 1; ++s) {
            if (s < num_k_tiles) load_tile_safe(s, s);
        }
        int cur_stage = 0;
        int prefetch_stage = NUM_STAGES - 1;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            if (k_aligned_16) {
                if (kt + 1 < num_k_tiles) cp_async_wait<1>();
                else cp_async_wait<0>();
            }
            __syncthreads();
            if (kt + (NUM_STAGES - 1) < num_k_tiles) {
                load_tile_safe(kt + (NUM_STAGES - 1), prefetch_stage);
            }
            compute_stage(cur_stage);
            cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
            prefetch_stage = (prefetch_stage == 2) ? 0 : (prefetch_stage + 1);
        }
    }

    // 融合 Epilogue：提升 scale/bias 读取到循环外，32-bit 打包 half2/bf162 合并写
    const int gid = lane >> 2;
    const int t = lane & 3;
    const float b_scalar = w_scale_per_channel ? 1.0f : B_scale[0];

    int m0_arr[WM], m1_arr[WM];
    int gr0_arr[WM], gr1_arr[WM];
    float sa0_arr[WM], sa1_arr[WM];
    #pragma unroll
    for (int wm = 0; wm < WM; ++wm) {
        m0_arr[wm] = cta_m + warp_m * (WM * 16) + wm * 16 + gid;
        m1_arr[wm] = m0_arr[wm] + 8;
        sa0_arr[wm] = (m0_arr[wm] < M) ? A_scale[m0_arr[wm]] : 0.0f;
        sa1_arr[wm] = (m1_arr[wm] < M) ? A_scale[m1_arr[wm]] : 0.0f;
        if constexpr (HAS_RESIDUAL) {
            gr0_arr[wm] = (gate_seq_len > 0) ? (m0_arr[wm] / gate_seq_len) : 0;
            gr1_arr[wm] = (gate_seq_len > 0) ? (m1_arr[wm] / gate_seq_len) : 0;
        } else {
            gr0_arr[wm] = 0;
            gr1_arr[wm] = 0;
        }
    }

    #pragma unroll
    for (int wn = 0; wn < 8; ++wn) {
        const int n0 = cta_n + warp_n * 64 + wn * 8 + t * 2;
        const int n1 = n0 + 1;
        if (n0 >= N) continue;
        const float sb0 = w_scale_per_channel ? B_scale[n0] : b_scalar;
        const float b0 = bias ? load_as_f32<OUT_DTYPE>(bias, n0) : 0.0f;
        if (n1 < N) {
            const float sb1 = w_scale_per_channel ? B_scale[n1] : b_scalar;
            const float b1 = bias ? load_as_f32<OUT_DTYPE>(bias, n1) : 0.0f;
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                const int m0 = m0_arr[wm];
                const int m1 = m1_arr[wm];
                if (m0 < M) {
                    float v0 = float(acc[wm][wn][0]) * (sa0_arr[wm] * sb0) + b0;
                    float v1 = float(acc[wm][wn][1]) * (sa0_arr[wm] * sb1) + b1;
                    if constexpr (HAS_RESIDUAL) {
                        const float2 rp = load_pair_as_f32<OUT_DTYPE>(residual, int64_t(m0) * N + n0);
                        if (gate) {
                            const float2 gp = load_pair_as_f32<OUT_DTYPE>(gate, int64_t(gr0_arr[wm]) * N + n0);
                            v0 = fmaf(gp.x, v0, rp.x);
                            v1 = fmaf(gp.y, v1, rp.y);
                        } else {
                            v0 += rp.x;
                            v1 += rp.y;
                        }
                    }
                    store_pair_from_f32<OUT_DTYPE>(Y, int64_t(m0) * N + n0, v0, v1);
                }
                if (m1 < M) {
                    float v2 = float(acc[wm][wn][2]) * (sa1_arr[wm] * sb0) + b0;
                    float v3 = float(acc[wm][wn][3]) * (sa1_arr[wm] * sb1) + b1;
                    if constexpr (HAS_RESIDUAL) {
                        const float2 rp = load_pair_as_f32<OUT_DTYPE>(residual, int64_t(m1) * N + n0);
                        if (gate) {
                            const float2 gp = load_pair_as_f32<OUT_DTYPE>(gate, int64_t(gr1_arr[wm]) * N + n0);
                            v2 = fmaf(gp.x, v2, rp.x);
                            v3 = fmaf(gp.y, v3, rp.y);
                        } else {
                            v2 += rp.x;
                            v3 += rp.y;
                        }
                    }
                    store_pair_from_f32<OUT_DTYPE>(Y, int64_t(m1) * N + n0, v2, v3);
                }
            }
        } else {
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                if (m0_arr[wm] < M) {
                    float v0 = float(acc[wm][wn][0]) * (sa0_arr[wm] * sb0) + b0;
                    if constexpr (HAS_RESIDUAL) {
                        const float r0 = load_as_f32<OUT_DTYPE>(residual, int64_t(m0_arr[wm]) * N + n0);
                        const float g0 = gate ? load_as_f32<OUT_DTYPE>(gate, int64_t(gr0_arr[wm]) * N + n0) : 1.0f;
                        v0 = fmaf(g0, v0, r0);
                    }
                    store_from_f32<OUT_DTYPE>(Y, int64_t(m0_arr[wm]) * N + n0, v0);
                }
                if (m1_arr[wm] < M) {
                    float v2 = float(acc[wm][wn][2]) * (sa1_arr[wm] * sb0) + b0;
                    if constexpr (HAS_RESIDUAL) {
                        const float r2 = load_as_f32<OUT_DTYPE>(residual, int64_t(m1_arr[wm]) * N + n0);
                        const float g2 = gate ? load_as_f32<OUT_DTYPE>(gate, int64_t(gr1_arr[wm]) * N + n0) : 1.0f;
                        v2 = fmaf(g2, v2, r2);
                    }
                    store_from_f32<OUT_DTYPE>(Y, int64_t(m1_arr[wm]) * N + n0, v2);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 零溢出 FP8 W8A16 寄存器反量化 GEMM（不物化 FP16 权重副本）
// - CTA Tile: BM=64, BN=128, BK=32, 4 warps (2x2), 双缓冲 + Group-M=8 L2 Swizzle
// - 严格 0 stack frame, 0 spill
// ---------------------------------------------------------------------------
template <int DTYPE>
__global__ __launch_bounds__(128, 2)
void fp8_w8a16_ptx_gemm_kernel(
    const void* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale,
    const void* __restrict__ bias,
    void* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t w_scale_per_channel,
    int32_t grid_m,
    int32_t grid_n) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;

    int32_t pid_m, pid_n;
    swizzle_cta_2d<8>(blockIdx.x, grid_m, grid_n, pid_m, pid_n);
    const int cta_m = pid_m * BM;
    const int cta_n = pid_n * BN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int gid = lane >> 2;
    const int t = lane & 3;

    // 2-stage 双缓冲：smem_A = 2*64*32*2 = 8KB (FP16/BF16 原生存储), smem_B = 2*128*32 = 8KB -> 总 16KB
    __shared__ alignas(16) uint16_t smem_A[2][BM * BK];
    __shared__ alignas(16) uint8_t smem_B[2][BN * BK];
    float acc[2][8][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            acc[wm][wn][0] = 0.0f;
            acc[wm][wn][1] = 0.0f;
            acc[wm][wn][2] = 0.0f;
            acc[wm][wn][3] = 0.0f;
        }
    }

    const bool k_aligned_16 = ((K & 15) == 0);
    const int num_k_tiles = (K + BK - 1) / BK;

    auto load_tile = [&](int kt, int stage) {
        const int k_base = kt * BK;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int row = idx >> 2;
            const int col8 = idx & 3;
            const int sw_col8 = swizzle_col_16b<2>(row, col8);
            uint16_t* dst = smem_A[stage] + (row * 4 + sw_col8) * 8;
            const int g_m = cta_m + row;
            const int g_k = k_base + col8 * 8;
            if (k_aligned_16) {
                const bool valid = (g_m < M) && (g_k < K);
                cp_async_cg_16_pred(dst, reinterpret_cast<const uint16_t*>(X) + int64_t(g_m) * K + g_k, valid);
            } else {
                const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(X);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dst[j] = (g_m < M && g_k + j < K) ? x_u16[int64_t(g_m) * K + g_k + j] : uint16_t(0);
                }
            }
        }

        // B: 128 x 32 bytes = 256 个 16B 块 -> 每线程搬 2 块
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int row = idx >> 1;
            const int col16 = idx & 1;
            uint8_t* dst = smem_B[stage] + row * BK + col16 * 16;
            const int g_n = cta_n + row;
            const int g_k = k_base + col16 * 16;
            if (k_aligned_16) {
                const bool valid = (g_n < N) && (g_k < K);
                cp_async_cg_16_pred(dst, W_fp8 + int64_t(g_n) * K + g_k, valid);
            } else {
                copy_16b_tail_to_smem(dst, W_fp8 + int64_t(g_n) * K + g_k, g_n < N, g_k, K);
            }
        }
    };

    if (num_k_tiles > 0) {
        load_tile(0, 0);
        if (k_aligned_16) cp_async_commit();
    }

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < num_k_tiles) {
            load_tile(kt + 1, nxt);
            if (k_aligned_16) cp_async_commit();
            if (k_aligned_16) cp_async_wait<1>();
        } else {
            if (k_aligned_16) cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int a_row = warp_m * 32 + wm * 16 + (lane & 15);
                const int a_col8 = ks * 2 + (lane >> 4);
                const int sw_a = swizzle_col_16b<2>(a_row, a_col8);
                ldmatrix_x4(
                    a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                    smem_A[cur] + (a_row * 4 + sw_a) * 8);
            }

            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) {
                const int b_row = warp_n * 64 + wn * 8 + gid;
                const int bk0 = ks * 16 + t * 2;
                const int bk1 = bk0 + 8;
                const uint16_t e0 = *reinterpret_cast<const uint16_t*>(smem_B[cur] + b_row * BK + bk0);
                const uint16_t e1 = *reinterpret_cast<const uint16_t*>(smem_B[cur] + b_row * BK + bk1);
                const uint32_t b0 = (DTYPE == DTYPE_FP16) ? cvt_e4m3x2_to_f16x2(e0) : cvt_e4m3x2_to_bf16x2(e0);
                const uint32_t b1 = (DTYPE == DTYPE_FP16) ? cvt_e4m3x2_to_f16x2(e1) : cvt_e4m3x2_to_bf16x2(e1);

                #pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    if constexpr (DTYPE == DTYPE_FP16) {
                        mma_m16n8k16_f32_f16(
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                            a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                            b0, b1,
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3]);
                    } else {
                        mma_m16n8k16_f32_bf16(
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                            a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                            b0, b1,
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float w_scalar = w_scale_per_channel ? 1.0f : W_scale[0];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        const int m0 = cta_m + warp_m * 32 + wm * 16 + gid;
        const int m1 = m0 + 8;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            const int n0 = cta_n + warp_n * 64 + wn * 8 + t * 2;
            const int n1 = n0 + 1;
            if (n0 < N) {
                const float ws0 = w_scale_per_channel ? W_scale[n0] : w_scalar;
                const float b0 = bias ? load_as_f32<DTYPE>(bias, n0) : 0.0f;
                if (m0 < M) store_from_f32<DTYPE>(Y, int64_t(m0) * N + n0, acc[wm][wn][0] * ws0 + b0);
                if (m1 < M) store_from_f32<DTYPE>(Y, int64_t(m1) * N + n0, acc[wm][wn][2] * ws0 + b0);
            }
            if (n1 < N) {
                const float ws1 = w_scale_per_channel ? W_scale[n1] : w_scalar;
                const float b1 = bias ? load_as_f32<DTYPE>(bias, n1) : 0.0f;
                if (m0 < M) store_from_f32<DTYPE>(Y, int64_t(m0) * N + n1, acc[wm][wn][1] * ws1 + b1);
                if (m1 < M) store_from_f32<DTYPE>(Y, int64_t(m1) * N + n1, acc[wm][wn][3] * ws1 + b1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 单遍寄存器驻留 FP8 E4M3 -> Per-Channel INT8 硬件向量化转码内核 (K<=16384 零二次读)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void fp8_to_int8_per_channel_kernel(
    const uint8_t* __restrict__ W_fp8,
    int8_t* __restrict__ W_int8,
    float* __restrict__ W_scale,
    const float* __restrict__ W_fp8_scale,
    int32_t N,
    int32_t K,
    int32_t w_scale_per_channel) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int64_t row_off = int64_t(row) * K;

    const bool vec16 = ((K & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(W_fp8) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(W_int8) & 15u) == 0u);
    const int n_u4 = vec16 ? (K >> 4) : 0;

    constexpr int MAX_REG_ITERS = 4;  // 256 * 16 * 4 = 16384，覆盖全部模型 K 维
    const bool single_pass = vec16 && (n_u4 <= MAX_REG_ITERS * 256);
    uint4 reg_w[MAX_REG_ITERS];

    float local_max = 0.0f;
    auto scan_u4_max = [&](uint4 v) {
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t h2_u32 = cvt_e4m3x2_to_f16x2(pairs[j]);
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2_u32));
            local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        }
    };

    if (single_pass) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(W_fp8 + row_off);
        #pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            const int i = tid + it * 256;
            if (i < n_u4) {
                uint4 v = src_u4[i];
                reg_w[it] = v;
                scan_u4_max(v);
            }
        }
    } else if (vec16) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(W_fp8 + row_off);
        for (int i = tid; i < n_u4; i += 256) {
            scan_u4_max(src_u4[i]);
        }
    } else {
        for (int col = tid; col < K; col += 256) {
            uint32_t h2_u32 = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(W_fp8[row_off + col]));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2_u32));
            local_max = fmaxf(local_max, fabsf(f2.x));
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
        float raw_sc = fmaxf(mx * (1.0f / 127.0f), 1e-6f);
        float orig_sc = W_fp8_scale ? (w_scale_per_channel ? W_fp8_scale[row] : W_fp8_scale[0]) : 1.0f;
        s_wmax[0] = 1.0f / raw_sc;
        W_scale[row] = raw_sc * orig_sc;
    }
    __syncthreads();
    const float inv_s = s_wmax[0];

    auto convert_u4 = [&](uint4 v) -> uint4 {
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&v);
        uint32_t w0, w1, w2, w3;
        {
            uint32_t h0 = cvt_e4m3x2_to_f16x2(pairs[0]);
            uint32_t h1 = cvt_e4m3x2_to_f16x2(pairs[1]);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            w0 = pack_4_s8_from_f32(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
        }
        {
            uint32_t h2 = cvt_e4m3x2_to_f16x2(pairs[2]);
            uint32_t h3 = cvt_e4m3x2_to_f16x2(pairs[3]);
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
            w1 = pack_4_s8_from_f32(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
        }
        {
            uint32_t h4 = cvt_e4m3x2_to_f16x2(pairs[4]);
            uint32_t h5 = cvt_e4m3x2_to_f16x2(pairs[5]);
            float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&h4));
            float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&h5));
            w2 = pack_4_s8_from_f32(f4.x * inv_s, f4.y * inv_s, f5.x * inv_s, f5.y * inv_s);
        }
        {
            uint32_t h6 = cvt_e4m3x2_to_f16x2(pairs[6]);
            uint32_t h7 = cvt_e4m3x2_to_f16x2(pairs[7]);
            float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&h6));
            float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&h7));
            w3 = pack_4_s8_from_f32(f6.x * inv_s, f6.y * inv_s, f7.x * inv_s, f7.y * inv_s);
        }
        return make_uint4(w0, w1, w2, w3);
    };

    if (single_pass) {
        uint4* dst_u4 = reinterpret_cast<uint4*>(W_int8 + row_off);
        #pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            const int i = tid + it * 256;
            if (i < n_u4) {
                dst_u4[i] = convert_u4(reg_w[it]);
            }
        }
    } else if (vec16) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(W_fp8 + row_off);
        uint4* dst_u4 = reinterpret_cast<uint4*>(W_int8 + row_off);
        for (int i = tid; i < n_u4; i += 256) {
            dst_u4[i] = convert_u4(src_u4[i]);
        }
    } else {
        for (int col = tid; col < K; col += 256) {
            uint32_t h2_u32 = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(W_fp8[row_off + col]));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2_u32));
            int32_t qv = max(-127, min(127, __float2int_rn(f2.x * inv_s)));
            W_int8[row_off + col] = static_cast<int8_t>(qv);
        }
    }
}

template <bool IS_FP8, int OUT_DTYPE, bool HAS_RESIDUAL = false>
inline void launch_w8a8_gemm_dispatch(
    const uint8_t* A, const uint8_t* B,
    const float* A_scale, const float* B_scale,
    const void* bias, void* Y,
    int32_t M, int32_t N, int32_t K,
    int32_t w_scale_per_channel, cudaStream_t stream,
    const void* residual = nullptr, const void* gate = nullptr, int32_t gate_seq_len = 0) {
    const int64_t a_bytes = int64_t(M) * K;
    const int64_t b_bytes = int64_t(N) * K;
    constexpr int64_t kMaxPersist = int64_t(20) * 1024 * 1024;
    const void* persist_ptr = nullptr;
    int64_t persist_bytes = 0;
    if (a_bytes <= b_bytes && a_bytes <= kMaxPersist && N >= 2048) {
        persist_ptr = A;
        persist_bytes = a_bytes;
    } else if (b_bytes < a_bytes && b_bytes <= kMaxPersist && M >= 2048) {
        persist_ptr = B;
        persist_bytes = b_bytes;
    }
    ScopedL2Persist l2_guard(stream, persist_ptr, persist_bytes, 1.0f);

    if (M > 64) {
        constexpr size_t smem_bytes = size_t(3) * (128 + 128) * 64;
        static bool attr_128 = false;
        if (!attr_128) {
            cudaFuncSetAttribute(w8a8_ptx_gemm_kernel<IS_FP8, OUT_DTYPE, 128, HAS_RESIDUAL>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
            cudaFuncSetAttribute(w8a8_ptx_gemm_kernel<IS_FP8, OUT_DTYPE, 128, HAS_RESIDUAL>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            attr_128 = true;
        }
        const int32_t grid_m = (M + 127) / 128;
        const int32_t grid_n = (N + 127) / 128;
        w8a8_ptx_gemm_kernel<IS_FP8, OUT_DTYPE, 128, HAS_RESIDUAL><<<grid_m * grid_n, 128, smem_bytes, stream>>>(
            A, B, A_scale, B_scale, bias, residual, gate, Y, M, N, K, w_scale_per_channel, gate_seq_len, grid_m, grid_n);
    } else {
        constexpr size_t smem_bytes = size_t(3) * (64 + 128) * 64;
        static bool attr_64 = false;
        if (!attr_64) {
            cudaFuncSetAttribute(w8a8_ptx_gemm_kernel<IS_FP8, OUT_DTYPE, 64, HAS_RESIDUAL>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
            cudaFuncSetAttribute(w8a8_ptx_gemm_kernel<IS_FP8, OUT_DTYPE, 64, HAS_RESIDUAL>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            attr_64 = true;
        }
        const int32_t grid_m = (M + 63) / 64;
        const int32_t grid_n = (N + 127) / 128;
        w8a8_ptx_gemm_kernel<IS_FP8, OUT_DTYPE, 64, HAS_RESIDUAL><<<grid_m * grid_n, 128, smem_bytes, stream>>>(
            A, B, A_scale, B_scale, bias, residual, gate, Y, M, N, K, w_scale_per_channel, gate_seq_len, grid_m, grid_n);
    }
}
}  // namespace

SM89_API int32_t sm89_quantize_rowwise_int8(
    const void* X, int8_t* X_q, float* X_scale,
    int32_t M, int32_t K, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !X_q || !X_scale || M <= 0 || K <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (dtype_code == DTYPE_FP16) {
        quantize_rowwise_kernel<DTYPE_FP16, false><<<M, 256, 0, stream>>>(
            X, reinterpret_cast<uint8_t*>(X_q), X_scale, M, K);
    } else if (dtype_code == DTYPE_BF16) {
        quantize_rowwise_kernel<DTYPE_BF16, false><<<M, 256, 0, stream>>>(
            X, reinterpret_cast<uint8_t*>(X_q), X_scale, M, K);
    } else {
        return -2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_quantize_rowwise_fp8(
    const void* X, uint8_t* X_fp8, float* X_scale,
    int32_t M, int32_t K, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !X_fp8 || !X_scale || M <= 0 || K <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (dtype_code == DTYPE_FP16) {
        quantize_rowwise_kernel<DTYPE_FP16, true><<<M, 256, 0, stream>>>(X, X_fp8, X_scale, M, K);
    } else if (dtype_code == DTYPE_BF16) {
        quantize_rowwise_kernel<DTYPE_BF16, true><<<M, 256, 0, stream>>>(X, X_fp8, X_scale, M, K);
    } else {
        return -2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_int8_w8a8_gemm(
    const int8_t* X_q, const int8_t* W_q,
    const float* X_scale, const float* W_scale,
    const void* bias, void* Y,
    int32_t M, int32_t N, int32_t K,
    int32_t w_scale_per_channel, int32_t out_dtype_code, uint64_t stream_handle) {
    if (!X_q || !W_q || !X_scale || !W_scale || !Y || M <= 0 || N <= 0 || K <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (out_dtype_code == DTYPE_FP16) {
        launch_w8a8_gemm_dispatch<false, DTYPE_FP16>(
            reinterpret_cast<const uint8_t*>(X_q), reinterpret_cast<const uint8_t*>(W_q),
            X_scale, W_scale, bias, Y, M, N, K, w_scale_per_channel, stream);
    } else if (out_dtype_code == DTYPE_BF16) {
        launch_w8a8_gemm_dispatch<false, DTYPE_BF16>(
            reinterpret_cast<const uint8_t*>(X_q), reinterpret_cast<const uint8_t*>(W_q),
            X_scale, W_scale, bias, Y, M, N, K, w_scale_per_channel, stream);
    } else {
        return -2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_fp8_w8a8_gemm(
    const uint8_t* X_fp8, const uint8_t* W_fp8,
    const float* X_scale, const float* W_scale,
    const void* bias, void* Y,
    int32_t M, int32_t N, int32_t K,
    int32_t w_scale_per_channel, int32_t out_dtype_code, uint64_t stream_handle) {
    if (!X_fp8 || !W_fp8 || !X_scale || !W_scale || !Y || M <= 0 || N <= 0 || K <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (out_dtype_code == DTYPE_FP16) {
        launch_w8a8_gemm_dispatch<true, DTYPE_FP16>(
            X_fp8, W_fp8, X_scale, W_scale, bias, Y, M, N, K, w_scale_per_channel, stream);
    } else if (out_dtype_code == DTYPE_BF16) {
        launch_w8a8_gemm_dispatch<true, DTYPE_BF16>(
            X_fp8, W_fp8, X_scale, W_scale, bias, Y, M, N, K, w_scale_per_channel, stream);
    } else {
        return -2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_fp8_w8a16_gemm(
    const void* X, const uint8_t* W_fp8, const float* W_scale,
    const void* bias, void* Y,
    int32_t M, int32_t N, int32_t K,
    int32_t w_scale_per_channel, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !W_fp8 || !W_scale || !Y || M <= 0 || N <= 0 || K <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int32_t grid_m = (M + 63) / 64;
    const int32_t grid_n = (N + 127) / 128;
    const int32_t total_ctas = grid_m * grid_n;
    if (dtype_code == DTYPE_FP16) {
        fp8_w8a16_ptx_gemm_kernel<DTYPE_FP16><<<total_ctas, 128, 0, stream>>>(
            X, W_fp8, W_scale, bias, Y, M, N, K, w_scale_per_channel, grid_m, grid_n);
    } else if (dtype_code == DTYPE_BF16) {
        fp8_w8a16_ptx_gemm_kernel<DTYPE_BF16><<<total_ctas, 128, 0, stream>>>(
            X, W_fp8, W_scale, bias, Y, M, N, K, w_scale_per_channel, grid_m, grid_n);
    } else {
        return -2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_fp8_to_int8_per_channel(
    const uint8_t* W_fp8, int8_t* W_int8, float* W_scale,
    const float* W_fp8_scale, int32_t N, int32_t K,
    int32_t w_scale_per_channel, uint64_t stream_handle) {
    if (!W_fp8 || !W_int8 || !W_scale || N <= 0 || K <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    fp8_to_int8_per_channel_kernel<<<N, 256, 0, stream>>>(
        W_fp8, W_int8, W_scale, W_fp8_scale, N, K, w_scale_per_channel);
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_fp8w_int8_w8a8_linear(
    const void* X, const uint8_t* W_fp8, const float* W_fp8_scale,
    const void* bias, void* Y,
    void* workspace, int64_t workspace_bytes,
    int32_t M, int32_t N, int32_t K,
    int32_t w_scale_per_channel, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !W_fp8 || !Y || !workspace || M <= 0 || N <= 0 || K <= 0) return -1;
    auto align256 = [](int64_t sz) -> int64_t { return (sz + 255) & ~int64_t(255); };
    const int64_t sz_xq = align256(int64_t(M) * K);
    const int64_t sz_xs = align256(int64_t(M) * sizeof(float));
    const int64_t sz_wq = align256(int64_t(N) * K);
    const int64_t sz_ws = align256(int64_t(N) * sizeof(float));
    if (workspace_bytes < sz_xq + sz_xs + sz_wq + sz_ws) return -3;

    uint8_t* base = reinterpret_cast<uint8_t*>(workspace);
    int8_t* X_q = reinterpret_cast<int8_t*>(base);
    float* X_scale = reinterpret_cast<float*>(base + sz_xq);
    int8_t* W_q = reinterpret_cast<int8_t*>(base + sz_xq + sz_xs);
    float* W_scale = reinterpret_cast<float*>(base + sz_xq + sz_xs + sz_wq);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (dtype_code == DTYPE_FP16) {
        quantize_rowwise_kernel<DTYPE_FP16, false><<<M, 256, 0, stream>>>(
            X, reinterpret_cast<uint8_t*>(X_q), X_scale, M, K);
        fp8_to_int8_per_channel_kernel<<<N, 256, 0, stream>>>(
            W_fp8, W_q, W_scale, W_fp8_scale, N, K, w_scale_per_channel);
        launch_w8a8_gemm_dispatch<false, DTYPE_FP16>(
            reinterpret_cast<const uint8_t*>(X_q), reinterpret_cast<const uint8_t*>(W_q),
            X_scale, W_scale, bias, Y, M, N, K, 1, stream);
    } else if (dtype_code == DTYPE_BF16) {
        quantize_rowwise_kernel<DTYPE_BF16, false><<<M, 256, 0, stream>>>(
            X, reinterpret_cast<uint8_t*>(X_q), X_scale, M, K);
        fp8_to_int8_per_channel_kernel<<<N, 256, 0, stream>>>(
            W_fp8, W_q, W_scale, W_fp8_scale, N, K, w_scale_per_channel);
        launch_w8a8_gemm_dispatch<false, DTYPE_BF16>(
            reinterpret_cast<const uint8_t*>(X_q), reinterpret_cast<const uint8_t*>(W_q),
            X_scale, W_scale, bias, Y, M, N, K, 1, stream);
    } else {
        return -2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

namespace sm89_ptx {
int64_t g_l2_persist_budget_bytes = 0;
bool g_l2_persist_initialized = false;
}  // namespace sm89_ptx

SM89_API int32_t sm89_configure_l2_persist(int32_t megabytes) {
    if (megabytes < 0 || megabytes > 32) return -1;
    ensure_l2_persist_initialized(megabytes, true);
    return 0;
}

template <int DTYPE, int INPUT_ACT>
inline void launch_convrot256_quant(
    const void* X, int8_t* X_q, float* X_scale, int32_t M, int32_t K, cudaStream_t stream) {
    if (K <= 4096) {
        quantize_rowwise_convrot256_kernel<DTYPE, INPUT_ACT, 2, 4><<<M, 256, 0, stream>>>(X, X_q, X_scale, M, K);
    } else if (K <= 12288) {
        quantize_rowwise_convrot256_kernel<DTYPE, INPUT_ACT, 6, 2><<<M, 256, 0, stream>>>(X, X_q, X_scale, M, K);
    } else {
        quantize_rowwise_convrot256_kernel<DTYPE, INPUT_ACT, 0, 4><<<M, 256, 0, stream>>>(X, X_q, X_scale, M, K);
    }
}

SM89_API int32_t sm89_quantize_rowwise_convrot256_int8(
    const void* X, int8_t* X_q, float* X_scale,
    int32_t M, int32_t K, int32_t input_act, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !X_q || !X_scale || M <= 0 || K <= 0 || (K & 255) != 0) return -1;
    if (input_act != 0 && input_act != 1) return -3;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (dtype_code == DTYPE_FP16) {
        if (input_act == 0) launch_convrot256_quant<DTYPE_FP16, 0>(X, X_q, X_scale, M, K, stream);
        else launch_convrot256_quant<DTYPE_FP16, 1>(X, X_q, X_scale, M, K, stream);
    } else if (dtype_code == DTYPE_BF16) {
        if (input_act == 0) launch_convrot256_quant<DTYPE_BF16, 0>(X, X_q, X_scale, M, K, stream);
        else launch_convrot256_quant<DTYPE_BF16, 1>(X, X_q, X_scale, M, K, stream);
    } else {
        return -2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_fused_adaln_convrot256_int8(
    const void* X, const void* scale, int8_t* X_q, float* X_scale,
    int32_t B, int32_t N, int32_t D, int32_t broadcast_seq,
    float eps, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !scale || !X_q || !X_scale || B <= 0 || N <= 0 || D <= 0 || (D & 255) != 0 || D > 4096) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const dim3 grid(N, B);
    if (dtype_code == DTYPE_FP16) {
        fused_adaln_convrot256_kernel<DTYPE_FP16, 2><<<grid, 256, 0, stream>>>(
            X, scale, X_q, X_scale, N, D, broadcast_seq, eps);
    } else if (dtype_code == DTYPE_BF16) {
        fused_adaln_convrot256_kernel<DTYPE_BF16, 2><<<grid, 256, 0, stream>>>(
            X, scale, X_q, X_scale, N, D, broadcast_seq, eps);
    } else {
        return -2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_int8_w8a8_gemm_residual(
    const int8_t* X_q, const int8_t* W_q,
    const float* X_scale, const float* W_scale,
    const void* bias, const void* residual, const void* gate, void* Y,
    int32_t M, int32_t N, int32_t K,
    int32_t w_scale_per_channel, int32_t gate_seq_len,
    int32_t out_dtype_code, uint64_t stream_handle) {
    if (!X_q || !W_q || !X_scale || !W_scale || !Y || M <= 0 || N <= 0 || K <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (residual == nullptr) {
        return sm89_int8_w8a8_gemm(X_q, W_q, X_scale, W_scale, bias, Y, M, N, K, w_scale_per_channel, out_dtype_code, stream_handle);
    }
    if (out_dtype_code == DTYPE_FP16) {
        launch_w8a8_gemm_dispatch<false, DTYPE_FP16, true>(
            reinterpret_cast<const uint8_t*>(X_q), reinterpret_cast<const uint8_t*>(W_q),
            X_scale, W_scale, bias, Y, M, N, K, w_scale_per_channel, stream, residual, gate, gate_seq_len);
    } else if (out_dtype_code == DTYPE_BF16) {
        launch_w8a8_gemm_dispatch<false, DTYPE_BF16, true>(
            reinterpret_cast<const uint8_t*>(X_q), reinterpret_cast<const uint8_t*>(W_q),
            X_scale, W_scale, bias, Y, M, N, K, w_scale_per_channel, stream, residual, gate, gate_seq_len);
    } else {
        return -2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

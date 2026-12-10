// ============================================================================
// SM89 零 Workspace Tensor Core Implicit-GEMM NHWC 3x3 卷积（stride=1, pad=1）
// - CTA Tile: BM=64 像素, BN=64 输出通道, BK=32 输入通道（64B 行宽，CuTe Swizzle<2,4,3>）
// - 3-Stage cp.async 流水 + ldmatrix_x4 + mma.m16n8k16 (BF16/FP16 -> FP32 累加)
// - 原生融合: Nearest-2x 上采样 (upsample2x=1) + Bias + Residual Add，零中间特征图读写
// ============================================================================
#include "common_ptx.cuh"
#include "sm89_ptx_api.h"

using namespace sm89_ptx;

namespace {

template <int GROUP_M>
__device__ __forceinline__ void swizzle_cta_2d(
    int32_t bid, int32_t grid_m, int32_t grid_n, int32_t& pid_m, int32_t& pid_n) {
    const int32_t num_in_group = GROUP_M * grid_n;
    const int32_t group_id = bid / num_in_group;
    const int32_t first_m = group_id * GROUP_M;
    const int32_t group_size_m = min(grid_m - first_m, GROUP_M);
    const int32_t in_group = bid - group_id * num_in_group;
    pid_m = first_m + (in_group % group_size_m);
    pid_n = in_group / group_size_m;
}

template <int DTYPE>
__device__ __forceinline__ float2 load_pair_f32(const void* ptr, int64_t idx_even) {
    const uint16_t* base = reinterpret_cast<const uint16_t*>(ptr) + idx_even;
    if ((reinterpret_cast<uintptr_t>(base) & 3u) == 0u) {
        return unpack_pair_to_f32<DTYPE>(*reinterpret_cast<const uint32_t*>(base));
    }
    return make_float2(load_as_f32<DTYPE>(ptr, idx_even), load_as_f32<DTYPE>(ptr, idx_even + 1));
}

template <int DTYPE, bool UPSAMPLE2X, bool HAS_RESIDUAL>
__global__ __launch_bounds__(128, 2)
void vae_conv3x3_nhwc_implicit_gemm_kernel(
    const void* __restrict__ X,
    const void* __restrict__ W_nhwc,
    const void* __restrict__ bias,
    const void* residual,
    void* Out,
    int32_t B,
    int32_t H_in,
    int32_t W_in,
    int32_t C_in,
    int32_t C_out,
    int32_t grid_m,
    int32_t grid_n) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;  // 32 * 2B = 64B = 4 * 16B
    constexpr int NUM_STAGES = 3;
    constexpr int STRIDE_16B = 4;
    constexpr int A_ITERS = 2;  // (64 * 4) / 128
    constexpr int B_ITERS = 2;  // (64 * 4) / 128

    const int32_t H_out = UPSAMPLE2X ? (H_in << 1) : H_in;
    const int32_t W_out = UPSAMPLE2X ? (W_in << 1) : W_in;
    const int32_t HW_out = H_out * W_out;
    const int32_t M_total = B * HW_out;

    int32_t pid_m, pid_n;
    swizzle_cta_2d<8>(blockIdx.x, grid_m, grid_n, pid_m, pid_n);
    const int cta_m = pid_m * BM;
    const int cta_n = pid_n * BN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;  // 0..1 -> 32 rows/warp (2 x m16)
    const int warp_n = warp_id & 1;   // 0..1 -> 32 cols/warp (4 x n8)

    extern __shared__ alignas(16) uint8_t smem_raw[];
    constexpr int STAGE_A_BYTES = BM * BK * 2;  // 4096B
    constexpr int STAGE_B_BYTES = BN * BK * 2;  // 4096B
    uint8_t* smem_A_base = smem_raw;
    uint8_t* smem_B_base = smem_raw + NUM_STAGES * STAGE_A_BYTES;

    float acc[2][4][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn][0] = 0.0f;
            acc[wm][wn][1] = 0.0f;
            acc[wm][wn][2] = 0.0f;
            acc[wm][wn][3] = 0.0f;
        }
    }

    // 预计算每个线程负责加载的 2 个像素坐标与 2 个权重输出通道（循环内零除法）
    const int col16_t = tid & 3;
    const int row_base_t = tid >> 2;  // 0..31

    int b_arr[A_ITERS], hy_arr[A_ITERS], hx_arr[A_ITERS];
    bool a_valid[A_ITERS];
    int smA_off[A_ITERS];

    int gn_arr[B_ITERS];
    bool b_valid[B_ITERS];
    int smB_off[B_ITERS];

    #pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        const int r = row_base_t + i * 32;
        const int gm = cta_m + r;
        smA_off[i] = (r * STRIDE_16B + swizzle_64b(r, col16_t)) * 16;
        a_valid[i] = (gm < M_total);
        if (a_valid[i]) {
            const int b = gm / HW_out;
            const int rem = gm - b * HW_out;
            const int hy = rem / W_out;
            const int hx = rem - hy * W_out;
            b_arr[i] = b;
            hy_arr[i] = hy;
            hx_arr[i] = hx;
        } else {
            b_arr[i] = 0;
            hy_arr[i] = 0;
            hx_arr[i] = 0;
        }
    }
    #pragma unroll
    for (int i = 0; i < B_ITERS; ++i) {
        const int r = row_base_t + i * 32;
        const int gn = cta_n + r;
        smB_off[i] = (r * STRIDE_16B + swizzle_64b(r, col16_t)) * 16;
        b_valid[i] = (gn < C_out);
        gn_arr[i] = b_valid[i] ? gn : 0;
    }

    // 预计算 ldmatrix_x4 共享内存基址（ks=0..1，覆盖 BK=32 的两个 k=16 子块）
    const int a_ld_row0 = warp_m * 32 + (lane & 15);
    const int a_ld_col_hi = (lane >> 4) & 1;
    const int b_ld_row0 = warp_n * 32 + (lane >> 4) * 8 + (lane & 7);
    const int b_ld_col_hi = (lane >> 3) & 1;

    int a_sm_off[2][2];
    int b_sm_off[2][2];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int a_c16 = ks * 2 + a_ld_col_hi;
        #pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int r = a_ld_row0 + wm * 16;
            a_sm_off[ks][wm] = (r * STRIDE_16B + swizzle_64b(r, a_c16)) * 16;
        }
        const int b_c16 = ks * 2 + b_ld_col_hi;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int r = b_ld_row0 + g * 16;
            b_sm_off[ks][g] = (r * STRIDE_16B + swizzle_64b(r, b_c16)) * 16;
        }
    }

    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(X);
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(W_nhwc);
    const int num_k_tiles = (C_in + BK - 1) / BK;
    const int total_steps = 9 * num_k_tiles;
    const int col_elem = col16_t * 8;

    auto load_step = [&](int tap, int kt, int stage) {
        const int dr = (tap / 3) - 1;
        const int ds = (tap - (dr + 1) * 3) - 1;
        const int k_base = kt * BK + col_elem;
        const bool k_ok = (k_base + 8 <= C_in);

        uint8_t* smA = smem_A_base + stage * STAGE_A_BYTES;
        uint8_t* smB = smem_B_base + stage * STAGE_B_BYTES;

        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            const int iy = hy_arr[i] + dr;
            const int ix = hx_arr[i] + ds;
            const bool in_b = a_valid[i] && k_ok
                && (static_cast<unsigned>(iy) < static_cast<unsigned>(H_out))
                && (static_cast<unsigned>(ix) < static_cast<unsigned>(W_out));
            const int sy = in_b ? (UPSAMPLE2X ? (iy >> 1) : iy) : 0;
            const int sx = in_b ? (UPSAMPLE2X ? (ix >> 1) : ix) : 0;
            const int64_t x_off = ((int64_t(b_arr[i]) * H_in + sy) * W_in + sx) * C_in + (k_ok ? k_base : 0);
            cp_async_cg_16_pred(smA + smA_off[i], x16 + x_off, in_b);
        }
        #pragma unroll
        for (int i = 0; i < B_ITERS; ++i) {
            const bool ok = b_valid[i] && k_ok;
            const int64_t w_off = (int64_t(gn_arr[i]) * 9 + tap) * C_in + (k_ok ? k_base : 0);
            cp_async_cg_16_pred(smB + smB_off[i], w16 + w_off, ok);
        }
        cp_async_commit();
    };

    auto compute_stage = [&](int stage) {
        const uint8_t* smA = smem_A_base + stage * STAGE_A_BYTES;
        const uint8_t* smB = smem_B_base + stage * STAGE_B_BYTES;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a0[4], a1[4], b0[4], b1[4];
            ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], smA + a_sm_off[ks][0]);
            ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], smA + a_sm_off[ks][1]);
            ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], smB + b_sm_off[ks][0]);
            ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], smB + b_sm_off[ks][1]);

            auto run_mma = [&](int wm, int wn, const uint32_t (&af)[4], uint32_t br0, uint32_t br1) {
                if constexpr (DTYPE == DTYPE_BF16) {
                    mma_m16n8k16_f32_bf16(
                        acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                        af[0], af[1], af[2], af[3], br0, br1,
                        acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3]);
                } else {
                    mma_m16n8k16_f32_f16(
                        acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                        af[0], af[1], af[2], af[3], br0, br1,
                        acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3]);
                }
            };
            run_mma(0, 0, a0, b0[0], b0[1]);
            run_mma(0, 1, a0, b0[2], b0[3]);
            run_mma(0, 2, a0, b1[0], b1[1]);
            run_mma(0, 3, a0, b1[2], b1[3]);
            run_mma(1, 0, a1, b0[0], b0[1]);
            run_mma(1, 1, a1, b0[2], b0[3]);
            run_mma(1, 2, a1, b1[0], b1[1]);
            run_mma(1, 3, a1, b1[2], b1[3]);
        }
    };

    // 预装前 2 个流水阶段
    int ld_tap = 0, ld_kt = 0;
    auto advance_ld = [&]() {
        ++ld_kt;
        if (ld_kt == num_k_tiles) {
            ld_kt = 0;
            ++ld_tap;
        }
    };
    if (total_steps > 0) { load_step(ld_tap, ld_kt, 0); advance_ld(); }
    if (total_steps > 1) { load_step(ld_tap, ld_kt, 1); advance_ld(); }

    int cur_stage = 0;
    int pf_stage = 2;
    for (int step = 0; step < total_steps; ++step) {
        if (step + 1 < total_steps) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (step + 2 < total_steps) {
            load_step(ld_tap, ld_kt, pf_stage);
            advance_ld();
        }
        compute_stage(cur_stage);
        cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
        pf_stage = (pf_stage == 2) ? 0 : (pf_stage + 1);
    }

    // Epilogue: bias + 可选 residual 融合写回 NHWC
    const int gid = lane >> 2;
    const int t = lane & 3;
    int m0_arr[2], m1_arr[2];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        m0_arr[wm] = cta_m + warp_m * 32 + wm * 16 + gid;
        m1_arr[wm] = m0_arr[wm] + 8;
    }

    #pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        const int n0 = cta_n + warp_n * 32 + wn * 8 + t * 2;
        const int n1 = n0 + 1;
        if (n0 >= C_out) continue;
        const float b0 = bias ? load_as_f32<DTYPE>(bias, n0) : 0.0f;
        if (n1 < C_out) {
            const float b1 = bias ? load_as_f32<DTYPE>(bias, n1) : 0.0f;
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int m0 = m0_arr[wm];
                const int m1 = m1_arr[wm];
                if (m0 < M_total) {
                    float v0 = acc[wm][wn][0] + b0;
                    float v1 = acc[wm][wn][1] + b1;
                    if constexpr (HAS_RESIDUAL) {
                        const float2 rp = load_pair_f32<DTYPE>(residual, int64_t(m0) * C_out + n0);
                        v0 += rp.x;
                        v1 += rp.y;
                    }
                    store_pair_from_f32<DTYPE>(Out, int64_t(m0) * C_out + n0, v0, v1);
                }
                if (m1 < M_total) {
                    float v2 = acc[wm][wn][2] + b0;
                    float v3 = acc[wm][wn][3] + b1;
                    if constexpr (HAS_RESIDUAL) {
                        const float2 rp = load_pair_f32<DTYPE>(residual, int64_t(m1) * C_out + n0);
                        v2 += rp.x;
                        v3 += rp.y;
                    }
                    store_pair_from_f32<DTYPE>(Out, int64_t(m1) * C_out + n0, v2, v3);
                }
            }
        } else {
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                if (m0_arr[wm] < M_total) {
                    float v0 = acc[wm][wn][0] + b0;
                    if constexpr (HAS_RESIDUAL) v0 += load_as_f32<DTYPE>(residual, int64_t(m0_arr[wm]) * C_out + n0);
                    store_from_f32<DTYPE>(Out, int64_t(m0_arr[wm]) * C_out + n0, v0);
                }
                if (m1_arr[wm] < M_total) {
                    float v2 = acc[wm][wn][2] + b0;
                    if constexpr (HAS_RESIDUAL) v2 += load_as_f32<DTYPE>(residual, int64_t(m1_arr[wm]) * C_out + n0);
                    store_from_f32<DTYPE>(Out, int64_t(m1_arr[wm]) * C_out + n0, v2);
                }
            }
        }
    }
}

template <int DTYPE, bool UPSAMPLE2X, bool HAS_RESIDUAL>
int32_t launch_conv3x3_impl(
    const void* X, const void* W_nhwc, const void* bias, const void* residual, void* Out,
    int32_t B, int32_t H_in, int32_t W_in, int32_t C_in, int32_t C_out, cudaStream_t stream) {
    constexpr size_t smem_bytes = size_t(3) * (64 * 32 + 64 * 32) * 2;  // 48KB
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(
            vae_conv3x3_nhwc_implicit_gemm_kernel<DTYPE, UPSAMPLE2X, HAS_RESIDUAL>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes);
        cudaFuncSetAttribute(
            vae_conv3x3_nhwc_implicit_gemm_kernel<DTYPE, UPSAMPLE2X, HAS_RESIDUAL>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        attr_set = true;
    }
    const int32_t H_out = UPSAMPLE2X ? (H_in << 1) : H_in;
    const int32_t W_out = UPSAMPLE2X ? (W_in << 1) : W_in;
    const int32_t M_total = B * H_out * W_out;
    const int32_t grid_m = (M_total + 63) / 64;
    const int32_t grid_n = (C_out + 63) / 64;
    // 将小权重锁定在 L2 持久化缓存中，供所有空间像素块复用
    const int64_t w_bytes = int64_t(C_out) * 9 * C_in * 2;
    ScopedL2Persist l2_w(stream, W_nhwc, w_bytes <= (16LL << 20) ? w_bytes : 0, 1.0f);
    vae_conv3x3_nhwc_implicit_gemm_kernel<DTYPE, UPSAMPLE2X, HAS_RESIDUAL><<<grid_m * grid_n, 128, smem_bytes, stream>>>(
        X, W_nhwc, bias, residual, Out, B, H_in, W_in, C_in, C_out, grid_m, grid_n);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

}  // namespace

SM89_API int32_t sm89_vae_conv3x3_nhwc(
    const void* X, const void* W_nhwc, const void* bias, const void* residual, void* Out,
    int32_t B, int32_t H_in, int32_t W_in, int32_t C_in, int32_t C_out,
    int32_t upsample2x, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !W_nhwc || !Out || B <= 0 || H_in <= 0 || W_in <= 0 || C_in <= 0 || C_out <= 0) return -1;
    if ((C_in & 7) != 0) return -3;
    if (dtype_code != DTYPE_FP16 && dtype_code != DTYPE_BF16) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const bool up = (upsample2x != 0);
    const bool res = (residual != nullptr);
    if (dtype_code == DTYPE_BF16) {
        if (!up && !res) return launch_conv3x3_impl<DTYPE_BF16, false, false>(X, W_nhwc, bias, residual, Out, B, H_in, W_in, C_in, C_out, stream);
        if (!up && res)  return launch_conv3x3_impl<DTYPE_BF16, false, true>(X, W_nhwc, bias, residual, Out, B, H_in, W_in, C_in, C_out, stream);
        if (up && !res)  return launch_conv3x3_impl<DTYPE_BF16, true, false>(X, W_nhwc, bias, residual, Out, B, H_in, W_in, C_in, C_out, stream);
        return launch_conv3x3_impl<DTYPE_BF16, true, true>(X, W_nhwc, bias, residual, Out, B, H_in, W_in, C_in, C_out, stream);
    }
    if (!up && !res) return launch_conv3x3_impl<DTYPE_FP16, false, false>(X, W_nhwc, bias, residual, Out, B, H_in, W_in, C_in, C_out, stream);
    if (!up && res)  return launch_conv3x3_impl<DTYPE_FP16, false, true>(X, W_nhwc, bias, residual, Out, B, H_in, W_in, C_in, C_out, stream);
    if (up && !res)  return launch_conv3x3_impl<DTYPE_FP16, true, false>(X, W_nhwc, bias, residual, Out, B, H_in, W_in, C_in, C_out, stream);
    return launch_conv3x3_impl<DTYPE_FP16, true, true>(X, W_nhwc, bias, residual, Out, B, H_in, W_in, C_in, C_out, stream);
}

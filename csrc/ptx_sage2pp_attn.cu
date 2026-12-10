#include "common_ptx.cuh"
#include "sm89_ptx_api.h"

#include <math.h>

using namespace sm89_ptx;

namespace {

constexpr float kLog2E = 1.44269504088896340736f;
template <int MODE>
constexpr float kModePQuantScale = (MODE == 1) ? 448.0f : 3.5f;
template <int MODE>
constexpr float kModeVQuantMax = (MODE == 1) ? 448.0f : 256.0f;  // MODE=0: |64*3.5*256|=57344 < 65504; MODE=1: FP32 累加满量程
template <int MODE>
constexpr float kModeInvPQuantScale = 1.0f / kModePQuantScale<MODE>;

__host__ __device__ __forceinline__ int64_t align256(int64_t n) {
    return (n + 255) & ~int64_t(255);
}

__host__ __device__ __forceinline__ int32_t ceil_div(int32_t a, int32_t b) {
    return (a + b - 1) / b;
}

struct Sage2ppWorkspaceLayout {
    int32_t nq_pad;
    int32_t nk_pad;
    int32_t nq_blocks16;
    int32_t nk_blocks64;
    int64_t off_q_mean;
    int64_t off_q_q;
    int64_t off_q_scale;
    int64_t off_k_mean;
    int64_t off_k_q;
    int64_t off_k_scale;
    int64_t off_qk_bias;
    int64_t off_v_mean;
    int64_t off_v_scale;
    int64_t off_v_fp8;
    int64_t total_bytes;
};

__host__ Sage2ppWorkspaceLayout compute_workspace_layout(
    int32_t B, int32_t H, int32_t H_kv, int32_t Nq, int32_t Nk, int32_t D) {
    Sage2ppWorkspaceLayout L{};
    L.nq_pad = ceil_div(Nq, 64) * 64;
    L.nk_pad = ceil_div(Nk, 64) * 64;
    L.nq_blocks16 = L.nq_pad / 16;
    L.nk_blocks64 = L.nk_pad / 64;

    int64_t cur = 0;
    L.off_q_mean = cur;
    cur += align256(int64_t(B) * H * D * sizeof(float));

    L.off_q_q = cur;
    cur += align256(int64_t(B) * H * L.nq_pad * D * sizeof(int8_t));

    L.off_q_scale = cur;
    cur += align256(int64_t(B) * H * L.nq_pad * sizeof(float));

    L.off_k_mean = cur;
    cur += align256(int64_t(B) * H_kv * D * sizeof(float));

    L.off_k_q = cur;
    cur += align256(int64_t(B) * H_kv * L.nk_pad * D * sizeof(int8_t));

    L.off_k_scale = cur;
    cur += align256(int64_t(B) * H_kv * L.nk_pad * sizeof(float));

    L.off_qk_bias = cur;
    cur += align256(int64_t(B) * H * L.nk_pad * sizeof(float));

    L.off_v_mean = cur;
    cur += align256(int64_t(B) * H_kv * D * sizeof(float));

    L.off_v_scale = cur;
    cur += align256(int64_t(B) * H_kv * D * sizeof(float));

    L.off_v_fp8 = cur;
    cur += align256(int64_t(B) * H_kv * D * L.nk_pad * sizeof(uint8_t));

    L.total_bytes = cur;
    return L;
}

// ---------------------------------------------------------------------------
// 预处理内核 1a：计算每 (b, h, d) 通道的 Q_mean（Smooth-Q 消除巨幅直流通道离群值）
// Grid: (D, H, B), Block: 256 threads
// ---------------------------------------------------------------------------
// 预处理内核 1a：128-bit 合并访存计算 Q_mean（消除 NHD 8KB 跨步低效访存）
// Grid: (H, B), Block: 256 threads (ROWS_PER_CTA x D_U4)
// ---------------------------------------------------------------------------
template <int D, int DTYPE>
__global__ __launch_bounds__(256, 4)
void compute_q_mean_kernel(
    const void* __restrict__ Q,
    float* __restrict__ Q_mean,
    int32_t H,
    int32_t Nq,
    int32_t layout_nhd) {
    constexpr int D_U4 = D / 8;                 // 16 (D=128) 或 8 (D=64)
    constexpr int ROWS_PER_CTA = 256 / D_U4;    // 16 (D=128) 或 32 (D=64)
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int col_u4 = tid % D_U4;
    const int row_lane = tid / D_U4;

    const int64_t head_off = layout_nhd
        ? (int64_t(b) * Nq * H * D + int64_t(h) * D)
        : ((int64_t(b) * H + h) * Nq * D);
    const int64_t row_stride = layout_nhd ? (int64_t(H) * D) : int64_t(D);
    const uint16_t* q_u16 = reinterpret_cast<const uint16_t*>(Q);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int d_base = col_u4 * 8;
    for (int n = row_lane; n < Nq; n += ROWS_PER_CTA) {
        const uint4 v = *reinterpret_cast<const uint4*>(q_u16 + head_off + int64_t(n) * row_stride + d_base);
        const float2 p0 = unpack_pair_to_f32<DTYPE>(v.x);
        const float2 p1 = unpack_pair_to_f32<DTYPE>(v.y);
        const float2 p2 = unpack_pair_to_f32<DTYPE>(v.z);
        const float2 p3 = unpack_pair_to_f32<DTYPE>(v.w);
        acc[0] += p0.x; acc[1] += p0.y;
        acc[2] += p1.x; acc[3] += p1.y;
        acc[4] += p2.x; acc[5] += p2.y;
        acc[6] += p3.x; acc[7] += p3.y;
    }

    __shared__ float s_sum[ROWS_PER_CTA][D];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_sum[row_lane][d_base + j] = acc[j];
    }
    __syncthreads();

    if (tid < D) {
        float total = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_CTA; ++r) {
            total += s_sum[r][tid];
        }
        Q_mean[(int64_t(b) * H + h) * D + tid] = total * (1.0f / float(Nq));
    }
}

// ---------------------------------------------------------------------------
// 预处理内核 1b：64-bit 向量化 Smooth-Q + Per-Token 动态 INT8 量化 Q
// Grid: (nq_blocks16, H, B), Block: 128 threads (4 warps)
// ---------------------------------------------------------------------------
template <int D, int DTYPE>
__global__ __launch_bounds__(128, 4)
void smooth_quantize_q_token_kernel(
    const void* __restrict__ Q,
    const float* __restrict__ Q_mean,
    int8_t* __restrict__ Q_q,
    float* __restrict__ Q_scale,
    int32_t H,
    int32_t Nq,
    int32_t nq_pad,
    float sm_scale_log2e,
    int32_t layout_nhd) {
    const int blk16 = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blk16 * 16;

    const int64_t head_idx = int64_t(b) * H + h;
    const int64_t q_head_off = layout_nhd
        ? (int64_t(b) * Nq * H * D + int64_t(h) * D)
        : (head_idx * Nq * D);
    const int64_t q_row_stride = layout_nhd ? (int64_t(H) * D) : int64_t(D);
    const int64_t qq_head_off = head_idx * nq_pad * D;
    const uint16_t* q_u16 = reinterpret_cast<const uint16_t*>(Q);

    __shared__ float s_qm[D];
    if (tid < D) {
        s_qm[tid] = Q_mean[head_idx * D + tid];
    }
    __syncthreads();

    constexpr int ACTIVE_LANES = D / 4;  // 32 (D=128) 或 16 (D=64)
    const int d0 = lane * 4;

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int r = warp_id + step * 4;
        const int g_row = row_base + r;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float local_max = 0.0f;

        if (g_row < Nq && lane < ACTIVE_LANES) {
            const uint2 raw = *reinterpret_cast<const uint2*>(q_u16 + q_head_off + int64_t(g_row) * q_row_stride + d0);
            const float2 p0 = unpack_pair_to_f32<DTYPE>(raw.x);
            const float2 p1 = unpack_pair_to_f32<DTYPE>(raw.y);
            v0 = p0.x - s_qm[d0 + 0];
            v1 = p0.y - s_qm[d0 + 1];
            v2 = p1.x - s_qm[d0 + 2];
            v3 = p1.y - s_qm[d0 + 3];
            local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        }

        float row_max = warp_reduce_max(local_max);
        float s_q = fmaxf(row_max * (1.0f / 127.0f), 1e-6f);
        float inv_s = 1.0f / s_q;

        if (lane == 0) {
            Q_scale[head_idx * nq_pad + g_row] = s_q * sm_scale_log2e;
        }
        if (lane < ACTIVE_LANES) {
            uint32_t packed = (g_row < Nq)
                ? pack_4_s8_from_f32(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s)
                : 0u;
            uint32_t* dst = reinterpret_cast<uint32_t*>(Q_q + qq_head_off + int64_t(g_row) * D);
            dst[lane] = packed;
        }
    }
}

// ---------------------------------------------------------------------------
// 预处理内核 2：128-bit 合并访存计算 K_mean、V_mean 与 V_scale
// Grid: (H_kv, B), Block: 256 threads
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint4 load_split_u4(
    const uint16_t* pre_u16, const uint16_t* cur_u16,
    int64_t pre_head_off, int64_t cur_head_off, int64_t row_stride,
    int32_t N_pre, int32_t g_row, int32_t d0) {
    if (g_row < N_pre) {
        return *reinterpret_cast<const uint4*>(pre_u16 + pre_head_off + int64_t(g_row) * row_stride + d0);
    }
    return *reinterpret_cast<const uint4*>(cur_u16 + cur_head_off + int64_t(g_row - N_pre) * row_stride + d0);
}

template <int D, int DTYPE>
__global__ __launch_bounds__(256, 4)
void compute_kv_stats_kernel(
    const void* __restrict__ K_pre,
    const void* __restrict__ V_pre,
    const void* __restrict__ K_cur,
    const void* __restrict__ V_cur,
    float* __restrict__ K_mean,
    float* __restrict__ V_mean,
    float* __restrict__ V_scale,
    int32_t H_kv,
    int32_t N_pre,
    int32_t N_cur,
    float inv_v_quant_max,
    int32_t layout_nhd) {
    constexpr int D_U4 = D / 8;
    constexpr int ROWS_PER_CTA = 256 / D_U4;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int col_u4 = tid % D_U4;
    const int row_lane = tid / D_U4;
    const int d_base = col_u4 * 8;
    const int32_t Nk = N_pre + N_cur;

    const int64_t kv_head_idx = int64_t(b) * H_kv + h;
    const int64_t pre_head_off = layout_nhd
        ? (int64_t(b) * N_pre * H_kv * D + int64_t(h) * D)
        : (kv_head_idx * N_pre * D);
    const int64_t cur_head_off = layout_nhd
        ? (int64_t(b) * N_cur * H_kv * D + int64_t(h) * D)
        : (kv_head_idx * N_cur * D);
    const int64_t row_stride = layout_nhd ? (int64_t(H_kv) * D) : int64_t(D);
    const uint16_t* kp_u16 = reinterpret_cast<const uint16_t*>(K_pre);
    const uint16_t* vp_u16 = reinterpret_cast<const uint16_t*>(V_pre);
    const uint16_t* kc_u16 = reinterpret_cast<const uint16_t*>(K_cur);
    const uint16_t* vc_u16 = reinterpret_cast<const uint16_t*>(V_cur);

    float sk[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float sv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float vmx[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    float vmn[8] = {1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f};

    for (int n = row_lane; n < Nk; n += ROWS_PER_CTA) {
        const uint4 vk = load_split_u4(kp_u16, kc_u16, pre_head_off, cur_head_off, row_stride, N_pre, n, d_base);
        const uint4 vv = load_split_u4(vp_u16, vc_u16, pre_head_off, cur_head_off, row_stride, N_pre, n, d_base);
        const float2 k0 = unpack_pair_to_f32<DTYPE>(vk.x);
        const float2 k1 = unpack_pair_to_f32<DTYPE>(vk.y);
        const float2 k2 = unpack_pair_to_f32<DTYPE>(vk.z);
        const float2 k3 = unpack_pair_to_f32<DTYPE>(vk.w);
        sk[0] += k0.x; sk[1] += k0.y; sk[2] += k1.x; sk[3] += k1.y;
        sk[4] += k2.x; sk[5] += k2.y; sk[6] += k3.x; sk[7] += k3.y;

        const float2 p0 = unpack_pair_to_f32<DTYPE>(vv.x);
        const float2 p1 = unpack_pair_to_f32<DTYPE>(vv.y);
        const float2 p2 = unpack_pair_to_f32<DTYPE>(vv.z);
        const float2 p3 = unpack_pair_to_f32<DTYPE>(vv.w);
        const float fv[8] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sv[j] += fv[j];
            vmx[j] = fmaxf(vmx[j], fv[j]);
            vmn[j] = fminf(vmn[j], fv[j]);
        }
    }
    __shared__ float s_buf[ROWS_PER_CTA][D];
    const float inv_nk = 1.0f / float(Nk);
    const int64_t stat_base = (int64_t(b) * H_kv + h) * D;

    // 1) K_mean
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_buf[row_lane][d_base + j] = sk[j];
    __syncthreads();
    if (tid < D) {
        float tk = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_CTA; ++r) tk += s_buf[r][tid];
        K_mean[stat_base + tid] = tk * inv_nk;
    }
    __syncthreads();

    // 2) V_mean
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_buf[row_lane][d_base + j] = sv[j];
    __syncthreads();
    float vm_val = 0.0f;
    if (tid < D) {
        float tv = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_CTA; ++r) tv += s_buf[r][tid];
        vm_val = tv * inv_nk;
        V_mean[stat_base + tid] = vm_val;
    }
    __syncthreads();

    // 3) V_max
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_buf[row_lane][d_base + j] = vmx[j];
    __syncthreads();
    float mx_val = -1e30f;
    if (tid < D) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_CTA; ++r) mx_val = fmaxf(mx_val, s_buf[r][tid]);
    }
    __syncthreads();

    // 4) V_min -> V_scale
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_buf[row_lane][d_base + j] = vmn[j];
    __syncthreads();
    if (tid < D) {
        float mn_val = 1e30f;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_CTA; ++r) mn_val = fminf(mn_val, s_buf[r][tid]);
        float v_abs_max = fmaxf(fabsf(mx_val - vm_val), fabsf(mn_val - vm_val));
        V_scale[stat_base + tid] = fmaxf(v_abs_max * inv_v_quant_max, 1e-6f);
    }
}

// ---------------------------------------------------------------------------
// 预处理内核 3：三合一 KV 融合核（单遍 128-bit 读 K -> 共享内存缓存 -> Smooth-K 量化 + 融合 QK_bias + Smooth-V 转置 FP8）
// 当 fuse_qk_bias=1 (H == H_kv) 时彻底消除独立 compute_qk_bias 内核与 2 遍多余 K 全局读取
// Grid: (nk_blocks64, H_kv, B), Block: 256 threads
// ---------------------------------------------------------------------------
template <int D, int DTYPE, bool FUSE_QK_BIAS>
__global__ __launch_bounds__(256, 2)
void smooth_quantize_kv_block64_kernel(
    const void* __restrict__ K_pre,
    const void* __restrict__ V_pre,
    const void* __restrict__ K_cur,
    const void* __restrict__ V_cur,
    const float* __restrict__ Q_mean,
    const float* __restrict__ K_mean,
    const float* __restrict__ V_mean,
    const float* __restrict__ V_scale,
    int8_t* __restrict__ K_q,
    float* __restrict__ K_scale,
    float* __restrict__ QK_bias,
    uint8_t* __restrict__ V_fp8,
    int32_t H_kv,
    int32_t N_pre,
    int32_t N_cur,
    int32_t nk_pad,
    float sm_scale_log2e,
    int32_t layout_nhd) {
    const int blk64 = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int row_base = blk64 * 64;
    const int32_t Nk = N_pre + N_cur;

    const int64_t head_idx = int64_t(b) * H_kv + h;
    const int64_t pre_head_off = layout_nhd
        ? (int64_t(b) * N_pre * H_kv * D + int64_t(h) * D)
        : (head_idx * N_pre * D);
    const int64_t cur_head_off = layout_nhd
        ? (int64_t(b) * N_cur * H_kv * D + int64_t(h) * D)
        : (head_idx * N_cur * D);
    const int64_t kv_row_stride = layout_nhd ? (int64_t(H_kv) * D) : int64_t(D);
    const int64_t kq_head_off = head_idx * nk_pad * D;
    const int64_t stat_off = head_idx * D;
    const uint16_t* kp_u16 = reinterpret_cast<const uint16_t*>(K_pre);
    const uint16_t* vp_u16 = reinterpret_cast<const uint16_t*>(V_pre);
    const uint16_t* kc_u16 = reinterpret_cast<const uint16_t*>(K_cur);
    const uint16_t* vc_u16 = reinterpret_cast<const uint16_t*>(V_cur);
    __shared__ float s_km[D];
    __shared__ float s_vm[D];
    __shared__ float s_inv_vs[D];
    __shared__ float s_qm[FUSE_QK_BIAS ? D : 1];
    if (tid < D) {
        s_km[tid] = K_mean[stat_off + tid];
        s_vm[tid] = V_mean[stat_off + tid];
        s_inv_vs[tid] = 1.0f / V_scale[stat_off + tid];
        if constexpr (FUSE_QK_BIAS) {
            s_qm[tid] = Q_mean[stat_off + tid];
        }
    }
    (void)s_qm;
    __syncthreads();

    // 复用 32KB 共享内存：前半段存平滑后的 K_smooth[64][D]，后半段复用为 V 转置缓冲 [64][D+4]
    __shared__ union {
        float k_smooth[64][D];
        uint8_t v_tile[64][D + 4];
    } smem_kv;

    // 1. 单遍 128-bit 向量化读取 K[64, D] 进共享内存
    constexpr int D_U4 = D / 8;
    constexpr int TOTAL_U4 = 64 * D_U4;
    for (int idx = tid; idx < TOTAL_U4; idx += 256) {
        const int r = idx / D_U4;
        const int d0 = (idx % D_U4) * 8;
        const int g_row = row_base + r;
        if (g_row < Nk) {
            const uint4 vk = load_split_u4(kp_u16, kc_u16, pre_head_off, cur_head_off, kv_row_stride, N_pre, g_row, d0);
            const float2 p0 = unpack_pair_to_f32<DTYPE>(vk.x);
            const float2 p1 = unpack_pair_to_f32<DTYPE>(vk.y);
            const float2 p2 = unpack_pair_to_f32<DTYPE>(vk.z);
            const float2 p3 = unpack_pair_to_f32<DTYPE>(vk.w);
            smem_kv.k_smooth[r][d0 + 0] = p0.x - s_km[d0 + 0];
            smem_kv.k_smooth[r][d0 + 1] = p0.y - s_km[d0 + 1];
            smem_kv.k_smooth[r][d0 + 2] = p1.x - s_km[d0 + 2];
            smem_kv.k_smooth[r][d0 + 3] = p1.y - s_km[d0 + 3];
            smem_kv.k_smooth[r][d0 + 4] = p2.x - s_km[d0 + 4];
            smem_kv.k_smooth[r][d0 + 5] = p2.y - s_km[d0 + 5];
            smem_kv.k_smooth[r][d0 + 6] = p3.x - s_km[d0 + 6];
            smem_kv.k_smooth[r][d0 + 7] = p3.y - s_km[d0 + 7];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                smem_kv.k_smooth[r][d0 + j] = 0.0f;
            }
        }
    }
    __syncthreads();

    // 2. Per-Token Smooth-K 动态 INT8 量化 + 融合 QK_bias（单遍寄存器驻留，彻底消除 Block-0 文本/图像跨模态量程压制）
    {
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        constexpr int ACTIVE_LANES = D / 4;  // 32 (D=128) 或 16 (D=64)
        const int d0 = lane * 4;
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r = warp_id + step * 8;
            const int g_row = row_base + r;
            float k0 = 0.f, k1 = 0.f, k2 = 0.f, k3 = 0.f;
            float lmax = 0.f;
            float dot = 0.f;
            if (g_row < Nk && lane < ACTIVE_LANES) {
                k0 = smem_kv.k_smooth[r][d0 + 0];
                k1 = smem_kv.k_smooth[r][d0 + 1];
                k2 = smem_kv.k_smooth[r][d0 + 2];
                k3 = smem_kv.k_smooth[r][d0 + 3];
                lmax = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
                if constexpr (FUSE_QK_BIAS) {
                    dot = fmaf(s_qm[d0 + 0], k0,
                          fmaf(s_qm[d0 + 1], k1,
                          fmaf(s_qm[d0 + 2], k2, s_qm[d0 + 3] * k3)));
                }
            }
            const float row_max = warp_reduce_max(lmax);
            const float s_k = fmaxf(row_max * (1.0f / 127.0f), 1e-6f);
            const float inv_sk = 1.0f / s_k;
            if constexpr (FUSE_QK_BIAS) {
                dot = warp_reduce_sum(dot);
            }
            if (lane == 0) {
                K_scale[head_idx * nk_pad + g_row] = s_k;
                if constexpr (FUSE_QK_BIAS) {
                    QK_bias[head_idx * nk_pad + g_row] = (g_row < Nk) ? (dot * sm_scale_log2e) : 0.0f;
                }
            }
            if (lane < ACTIVE_LANES) {
                uint32_t packed = (g_row < Nk)
                    ? pack_4_s8_from_f32(k0 * inv_sk, k1 * inv_sk, k2 * inv_sk, k3 * inv_sk)
                    : 0u;
                uint32_t* dst = reinterpret_cast<uint32_t*>(K_q + kq_head_off + int64_t(g_row) * D);
                dst[lane] = packed;
            }
        }
    }
    __syncthreads();

    // 4. 128-bit 向量化读取 V 并经共享内存转置写出 V_fp8[D, nk_pad]
    for (int idx = tid; idx < TOTAL_U4; idx += 256) {
        const int r = idx / D_U4;
        const int d0 = (idx % D_U4) * 8;
        const int g_row = row_base + r;
        if (g_row < Nk) {
            const uint4 vv = load_split_u4(vp_u16, vc_u16, pre_head_off, cur_head_off, kv_row_stride, N_pre, g_row, d0);
            const float2 p0 = unpack_pair_to_f32<DTYPE>(vv.x);
            const float2 p1 = unpack_pair_to_f32<DTYPE>(vv.y);
            const float2 p2 = unpack_pair_to_f32<DTYPE>(vv.z);
            const float2 p3 = unpack_pair_to_f32<DTYPE>(vv.w);
            uint16_t e0 = cvt_f32x2_to_e4m3x2((p0.x - s_vm[d0 + 0]) * s_inv_vs[d0 + 0], (p0.y - s_vm[d0 + 1]) * s_inv_vs[d0 + 1]);
            uint16_t e1 = cvt_f32x2_to_e4m3x2((p1.x - s_vm[d0 + 2]) * s_inv_vs[d0 + 2], (p1.y - s_vm[d0 + 3]) * s_inv_vs[d0 + 3]);
            uint16_t e2 = cvt_f32x2_to_e4m3x2((p2.x - s_vm[d0 + 4]) * s_inv_vs[d0 + 4], (p2.y - s_vm[d0 + 5]) * s_inv_vs[d0 + 5]);
            uint16_t e3 = cvt_f32x2_to_e4m3x2((p3.x - s_vm[d0 + 6]) * s_inv_vs[d0 + 6], (p3.y - s_vm[d0 + 7]) * s_inv_vs[d0 + 7]);
            smem_kv.v_tile[r][d0 + 0] = static_cast<uint8_t>(e0 & 0xFFu);
            smem_kv.v_tile[r][d0 + 1] = static_cast<uint8_t>(e0 >> 8);
            smem_kv.v_tile[r][d0 + 2] = static_cast<uint8_t>(e1 & 0xFFu);
            smem_kv.v_tile[r][d0 + 3] = static_cast<uint8_t>(e1 >> 8);
            smem_kv.v_tile[r][d0 + 4] = static_cast<uint8_t>(e2 & 0xFFu);
            smem_kv.v_tile[r][d0 + 5] = static_cast<uint8_t>(e2 >> 8);
            smem_kv.v_tile[r][d0 + 6] = static_cast<uint8_t>(e3 & 0xFFu);
            smem_kv.v_tile[r][d0 + 7] = static_cast<uint8_t>(e3 >> 8);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) smem_kv.v_tile[r][d0 + j] = 0;
        }
    }
    __syncthreads();

    constexpr int TOTAL_V_U32 = (D * 64) / 4;
    uint8_t* V_fp8_head = V_fp8 + head_idx * int64_t(D) * nk_pad;
    for (int idx = tid; idx < TOTAL_V_U32; idx += 256) {
        const int d = idx >> 4;
        const int n4 = (idx & 15) << 2;
        const uint32_t packed =
            (uint32_t)smem_kv.v_tile[n4 + 0][d] |
            ((uint32_t)smem_kv.v_tile[n4 + 1][d] << 8) |
            ((uint32_t)smem_kv.v_tile[n4 + 2][d] << 16) |
            ((uint32_t)smem_kv.v_tile[n4 + 3][d] << 24);
        *reinterpret_cast<uint32_t*>(V_fp8_head + int64_t(d) * nk_pad + row_base + n4) = packed;
    }
}

// ---------------------------------------------------------------------------
// 预处理内核 4：计算 Smooth-Q 精确列补偿向量
// QK_bias[b, h, j] = dot(Q_mean[b, h], K[b, h_kv, j] - K_mean[b, h_kv]) * sm_scale * log2(e)
// Grid: (nk_blocks64, H, B), Block: 256 threads (8 warps)
// ---------------------------------------------------------------------------
template <int D, int DTYPE>
__global__ __launch_bounds__(256, 4)
void compute_qk_bias_kernel(
    const void* __restrict__ K_pre,
    const void* __restrict__ K_cur,
    const float* __restrict__ Q_mean,
    const float* __restrict__ K_mean,
    float* __restrict__ QK_bias,
    int32_t H,
    int32_t H_kv,
    int32_t N_pre,
    int32_t N_cur,
    int32_t nk_pad,
    float sm_scale_log2e,
    int32_t layout_nhd) {
    const int blk64 = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int h_kv = h / (H / H_kv);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blk64 * 64;
    const int32_t Nk = N_pre + N_cur;

    const int64_t q_head_idx = int64_t(b) * H + h;
    const int64_t kv_head_idx = int64_t(b) * H_kv + h_kv;
    const int64_t pre_head_off = layout_nhd
        ? (int64_t(b) * N_pre * H_kv * D + int64_t(h_kv) * D)
        : (kv_head_idx * N_pre * D);
    const int64_t cur_head_off = layout_nhd
        ? (int64_t(b) * N_cur * H_kv * D + int64_t(h_kv) * D)
        : (kv_head_idx * N_cur * D);
    const int64_t kv_row_stride = layout_nhd ? (int64_t(H_kv) * D) : int64_t(D);
    __shared__ float s_qm[D];
    __shared__ float s_km[D];
    if (tid < D) {
        s_qm[tid] = Q_mean[q_head_idx * D + tid];
        s_km[tid] = K_mean[kv_head_idx * D + tid];
    }
    __syncthreads();

    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int g_row = row_base + warp_id + step * 8;
        float dot = 0.0f;
        if (g_row < Nk) {
            const bool use_pre = (g_row < N_pre);
            const void* K_src = use_pre ? K_pre : K_cur;
            const int64_t base = (use_pre ? pre_head_off : cur_head_off)
                + int64_t(use_pre ? g_row : (g_row - N_pre)) * kv_row_stride;
            #pragma unroll
            for (int d = lane; d < D; d += 32) {
                float kv = load_as_f32<DTYPE>(K_src, base + d) - s_km[d];
                dot = fmaf(s_qm[d], kv, dot);
            }
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            QK_bias[q_head_idx * nk_pad + g_row] = (g_row < Nk) ? (dot * sm_scale_log2e) : 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// 主核：零溢出裸 PTX SageAttention2++ Tensor Core 融合注意力
// - CTA: BLOCK_M = 64, BLOCK_N = 64, 4 warps (128 threads)
// - 每 warp 负责 16 行 Q，Q_q[16, D] 常驻寄存器
// - 双缓冲 cp.async + XOR swizzle 装载 K_q[64, D] 和 V_fp8[D, 64]
// - QK: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (4x 吞吐)
// - PV (MODE=0): mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 (4x 吞吐) + 每 k=32 延迟累加到 FP32
// - PV (MODE=1): mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (2x 吞吐)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t pack_pair_16cols(
    uint16_t e_lo_nb, uint16_t e_hi_nb, int gid, int t) {
    const uint32_t packed = uint32_t(e_lo_nb) | (uint32_t(e_hi_nb) << 16);
    const int src0 = gid * 4 + ((t & 1) << 1);
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, packed, src0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, packed, src0 + 1);
    const uint32_t w0 = (t < 2) ? (s0 & 0xFFFFu) : (s0 >> 16);
    const uint32_t w1 = (t < 2) ? (s1 & 0xFFFFu) : (s1 >> 16);
    return w0 | (w1 << 16);
}

template <int D, int MODE, int DTYPE, bool IS_CAUSAL = false>
__global__ __launch_bounds__(128, 2)
void sage2pp_attn_main_kernel(
    const int8_t* __restrict__ Q_q,
    const float* __restrict__ Q_scale,
    const int8_t* __restrict__ K_q,
    const float* __restrict__ K_scale,
    const float* __restrict__ QK_bias,
    const uint8_t* __restrict__ V_fp8,
    const float* __restrict__ V_mean,
    const float* __restrict__ V_scale,
    void* __restrict__ Out,
    int32_t H,
    int32_t H_kv,
    int32_t Nq,
    int32_t Nk,
    int32_t N_pre,
    int32_t nq_pad,
    int32_t nk_pad,
    int32_t layout_nhd) {
    constexpr int D_K32 = D / 32;
    constexpr int D_N8 = D / 8;              // 8 (D=64) 或 16 (D=128)
    constexpr int K_STRIDE_16B = D / 16;     // 4 (D=64) 或 8 (D=128)
    constexpr int K_SWIZZLE_LOG2 = (D == 128) ? 3 : 2;
    constexpr int V_STRIDE_16B = 64 / 16;    // 4 (64B)
    constexpr int V_SWIZZLE_LOG2 = 2;

    const int q_blk64 = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int h_kv = h / (H / H_kv);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int t = lane & 3;     // 0..3

    const int q_cta_row = q_blk64 * 64;
    const int q_warp_row = q_cta_row + warp_id * 16;
    const int nk_blocks64 = nk_pad >> 6;

    const int64_t q_head_idx = int64_t(b) * H + h;
    const int64_t kv_head_idx = int64_t(b) * H_kv + h_kv;

    const int8_t* Q_warp_ptr = Q_q + q_head_idx * nq_pad * D + int64_t(q_warp_row) * D;
    const int8_t* K_head_ptr = K_q + kv_head_idx * nk_pad * D;
    const uint8_t* V_head_ptr = V_fp8 + kv_head_idx * int64_t(D) * nk_pad;

    const float q_scale0 = Q_scale[q_head_idx * nq_pad + q_warp_row + gid];
    const float q_scale1 = Q_scale[q_head_idx * nq_pad + q_warp_row + gid + 8];
    const float* K_scale_head = K_scale + kv_head_idx * nk_pad;
    const float* QK_bias_head = QK_bias + q_head_idx * nk_pad;

    // 动态共享内存：双缓冲 K_smem + 双缓冲 V_smem + Smooth-Q bias & Per-Token K_scale 缓存
    extern __shared__ alignas(16) uint8_t dyn_smem[];
    uint8_t* smem_K[2] = {dyn_smem, dyn_smem + 64 * D};
    uint8_t* smem_V[2] = {dyn_smem + 2 * 64 * D, dyn_smem + 3 * 64 * D};
    __shared__ float s_qk_bias[64];
    __shared__ float s_k_scale[64];

    // 1. 直接将本 warp 的 Q_q[16, D] 装入寄存器常驻（零 smem 占用，免循环重复加载）
    uint32_t q_frag[D_K32][4];
    #pragma unroll
    for (int ks = 0; ks < D_K32; ++ks) {
        const int k0 = ks * 32 + t * 4;
        const int k1 = k0 + 16;
        q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(Q_warp_ptr + gid * D + k0);
        q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(Q_warp_ptr + (gid + 8) * D + k0);
        q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(Q_warp_ptr + gid * D + k1);
        q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(Q_warp_ptr + (gid + 8) * D + k1);
    }

    // 2. Online Softmax 状态与 FP32 主输出累加器
    float m_row0 = -1e30f;
    float m_row1 = -1e30f;
    float l_row0 = 0.0f;
    float l_row1 = 0.0f;
    float O_acc[D_N8][4];
    #pragma unroll
    for (int dn = 0; dn < D_N8; ++dn) {
        O_acc[dn][0] = 0.0f;
        O_acc[dn][1] = 0.0f;
        O_acc[dn][2] = 0.0f;
        O_acc[dn][3] = 0.0f;
    }

    // 异步装载第 kv_blk 块的 K[64, D] 和 V[D, 64] 到 stage 缓冲（XOR swizzle 消除 bank conflict）
    auto issue_load_kv = [&](int kv_blk, int stage) {
        const int k_row_base = kv_blk * 64;
        // 每次拷贝 16B: K 共有 64 * K_STRIDE_16B 个 16B 块
        constexpr int K_CHUNKS = 64 * K_STRIDE_16B;
        #pragma unroll
        for (int idx = tid; idx < K_CHUNKS; idx += 128) {
            int row = idx / K_STRIDE_16B;
            int col16 = idx % K_STRIDE_16B;
            int sw_col16 = (D == 64) ? swizzle_64b(row, col16) : swizzle_col_16b<K_SWIZZLE_LOG2>(row, col16);
            void* dst = smem_K[stage] + (row * K_STRIDE_16B + sw_col16) * 16;
            const void* src = K_head_ptr + int64_t(k_row_base + row) * D + col16 * 16;
            cp_async_ca_16_pred(dst, src, true);
        }

        // V 共有 D * 4 个 16B 块（64B 行宽，使用 CuTe Swizzle<2,4,3> 消除 bank conflict）
        constexpr int V_CHUNKS = D * V_STRIDE_16B;
        #pragma unroll
        for (int idx = tid; idx < V_CHUNKS; idx += 128) {
            int d_row = idx >> 2;
            int col16 = idx & 3;
            int sw_col16 = swizzle_64b(d_row, col16);
            void* dst = smem_V[stage] + (d_row * V_STRIDE_16B + sw_col16) * 16;
            const void* src = V_head_ptr + int64_t(d_row) * nk_pad + k_row_base + col16 * 16;
            cp_async_ca_16_pred(dst, src, true);
        }
        cp_async_commit();
    };

    int active_nk_blocks = nk_blocks64;
    if constexpr (IS_CAUSAL) {
        const int max_q_cta = min(Nq - 1, q_cta_row + 63);
        const int max_k_valid = min(Nk - 1, max_q_cta + N_pre);
        active_nk_blocks = (max_k_valid >= 0) ? min(nk_blocks64, (max_k_valid + 64) >> 6) : 0;
    }
    if (active_nk_blocks > 0) {
        issue_load_kv(0, 0);
    }

    for (int kv_blk = 0; kv_blk < active_nk_blocks; ++kv_blk) {
        const int cur_stage = kv_blk & 1;
        const int next_blk = kv_blk + 1;
        if (next_blk < active_nk_blocks) {
            issue_load_kv(next_blk, cur_stage ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        if (tid < 64) {
            s_qk_bias[tid] = QK_bias_head[kv_blk * 64 + tid];
            s_k_scale[tid] = K_scale_head[kv_blk * 64 + tid];
        }
        __syncthreads();

        const int kv_col_base = kv_blk * 64;

        // ---------------- 阶段 A：INT8 QK^T (4x 吞吐) + Online Softmax + 寄存器原位打包 P_e4m3 ----------------
        uint32_t p_frag[2][4];
        {
            int32_t S_i32[8][4];
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                S_i32[nb][0] = 0;
                S_i32[nb][1] = 0;
                S_i32[nb][2] = 0;
                S_i32[nb][3] = 0;
            }

            #pragma unroll
            for (int ks = 0; ks < D_K32; ++ks) {
                const int col16_lo = ks * 2;
                const int col16_hi = ks * 2 + 1;
                const int k_col16 = ((lane >> 3) & 1) ? col16_hi : col16_lo;
                const int k_row_off = (lane >> 4) * 8 + (lane & 7);

                auto load_k_pair = [&](int g, uint32_t (&kb)[4]) {
                    const int b_row = g * 16 + k_row_off;
                    const int sw_col16 = (D == 64)
                        ? swizzle_64b(b_row, k_col16)
                        : swizzle_col_16b<K_SWIZZLE_LOG2>(b_row, k_col16);
                    ldmatrix_x4(kb[0], kb[1], kb[2], kb[3], smem_K[cur_stage] + (b_row * K_STRIDE_16B + sw_col16) * 16);
                };

                uint32_t kb_cur[4], kb_nxt[4];
                load_k_pair(0, kb_cur);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    if (g < 3) load_k_pair(g + 1, kb_nxt);
                    const int nb = g * 2;
                    mma_m16n8k32_s32_s8(
                        S_i32[nb][0], S_i32[nb][1], S_i32[nb][2], S_i32[nb][3],
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        kb_cur[0], kb_cur[1],
                        S_i32[nb][0], S_i32[nb][1], S_i32[nb][2], S_i32[nb][3]);
                    mma_m16n8k32_s32_s8(
                        S_i32[nb + 1][0], S_i32[nb + 1][1], S_i32[nb + 1][2], S_i32[nb + 1][3],
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        kb_cur[2], kb_cur[3],
                        S_i32[nb + 1][0], S_i32[nb + 1][1], S_i32[nb + 1][2], S_i32[nb + 1][3]);
                    if (g < 3) {
                        kb_cur[0] = kb_nxt[0];
                        kb_cur[1] = kb_nxt[1];
                        kb_cur[2] = kb_nxt[2];
                        kb_cur[3] = kb_nxt[3];
                    }
                }
            }

            float s_f32[8][4];
            float m_tile0 = -1e30f;
            float m_tile1 = -1e30f;
            const bool is_tail_blk = (kv_col_base + 64 > Nk);
            [[maybe_unused]] const int causal_lim0 = (q_warp_row + gid) + N_pre;
            [[maybe_unused]] const int causal_lim1 = (q_warp_row + gid + 8) + N_pre;
            [[maybe_unused]] const bool need_causal = IS_CAUSAL && (kv_col_base + 63 > q_warp_row + N_pre);

            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                const int col_in_blk = nb * 8 + t * 2;
                const int c0 = kv_col_base + col_in_blk;
                const int c1 = c0 + 1;
                const float bias0 = s_qk_bias[col_in_blk];
                const float bias1 = s_qk_bias[col_in_blk + 1];
                const float ks0 = s_k_scale[col_in_blk];
                const float ks1 = s_k_scale[col_in_blk + 1];
                float v0 = fmaf(float(S_i32[nb][0]), q_scale0 * ks0, bias0);
                float v1 = fmaf(float(S_i32[nb][1]), q_scale0 * ks1, bias1);
                float v2 = fmaf(float(S_i32[nb][2]), q_scale1 * ks0, bias0);
                float v3 = fmaf(float(S_i32[nb][3]), q_scale1 * ks1, bias1);
                if (is_tail_blk) {
                    if (c0 >= Nk) { v0 = -1e30f; v2 = -1e30f; }
                    if (c1 >= Nk) { v1 = -1e30f; v3 = -1e30f; }
                }
                if constexpr (IS_CAUSAL) {
                    if (need_causal) {
                        if (c0 > causal_lim0) v0 = -1e30f;
                        if (c1 > causal_lim0) v1 = -1e30f;
                        if (c0 > causal_lim1) v2 = -1e30f;
                        if (c1 > causal_lim1) v3 = -1e30f;
                    }
                }
                s_f32[nb][0] = v0;
                s_f32[nb][1] = v1;
                s_f32[nb][2] = v2;
                s_f32[nb][3] = v3;
                m_tile0 = fmaxf(m_tile0, fmaxf(v0, v1));
                m_tile1 = fmaxf(m_tile1, fmaxf(v2, v3));
            }

            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));

            const float m_new0 = fmaxf(m_row0, m_tile0);
            const float m_new1 = fmaxf(m_row1, m_tile1);
            const float alpha0 = (kv_blk == 0) ? 0.0f : fast_exp2_f32(m_row0 - m_new0);
            const float alpha1 = (kv_blk == 0) ? 0.0f : fast_exp2_f32(m_row1 - m_new1);

            if (kv_blk > 0) {
                l_row0 *= alpha0;
                l_row1 *= alpha1;
                #pragma unroll
                for (int dn = 0; dn < D_N8; ++dn) {
                    O_acc[dn][0] *= alpha0;
                    O_acc[dn][1] *= alpha0;
                    O_acc[dn][2] *= alpha1;
                    O_acc[dn][3] *= alpha1;
                }
            }
            m_row0 = m_new0;
            m_row1 = m_new1;

            float sum_p0 = 0.0f;
            float sum_p1 = 0.0f;
            uint16_t e01[8];
            uint16_t e23[8];

            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                const float p0 = fast_exp2_f32(s_f32[nb][0] - m_new0);
                const float p1 = fast_exp2_f32(s_f32[nb][1] - m_new0);
                const float p2 = fast_exp2_f32(s_f32[nb][2] - m_new1);
                const float p3 = fast_exp2_f32(s_f32[nb][3] - m_new1);
                sum_p0 += p0 + p1;
                sum_p1 += p2 + p3;
                e01[nb] = cvt_f32x2_to_e4m3x2(p0 * kModePQuantScale<MODE>, p1 * kModePQuantScale<MODE>);
                e23[nb] = cvt_f32x2_to_e4m3x2(p2 * kModePQuantScale<MODE>, p3 * kModePQuantScale<MODE>);
            }

            sum_p0 += __shfl_xor_sync(0xFFFFFFFFu, sum_p0, 1);
            sum_p0 += __shfl_xor_sync(0xFFFFFFFFu, sum_p0, 2);
            sum_p1 += __shfl_xor_sync(0xFFFFFFFFu, sum_p1, 1);
            sum_p1 += __shfl_xor_sync(0xFFFFFFFFu, sum_p1, 2);
            l_row0 += sum_p0;
            l_row1 += sum_p1;

            p_frag[0][0] = pack_pair_16cols(e01[0], e01[1], gid, t);
            p_frag[0][1] = pack_pair_16cols(e23[0], e23[1], gid, t);
            p_frag[0][2] = pack_pair_16cols(e01[2], e01[3], gid, t);
            p_frag[0][3] = pack_pair_16cols(e23[2], e23[3], gid, t);
            p_frag[1][0] = pack_pair_16cols(e01[4], e01[5], gid, t);
            p_frag[1][1] = pack_pair_16cols(e23[4], e23[5], gid, t);
            p_frag[1][2] = pack_pair_16cols(e01[6], e01[7], gid, t);
            p_frag[1][3] = pack_pair_16cols(e23[6], e23[7], gid, t);
        }

        // ---------------- 阶段 B：FP8 E4M3 PV（MODE=0 双步合并 4x FP16-accum 仅解包一次 / MODE=1 2x FP32-accum）----------------
        const uint8_t* smem_V_cur = smem_V[cur_stage];
        const int v_col16 = lane >> 3;  // 0..3，单条 ldmatrix_x4 一次载入 8x64B (k0..31 + k32..63)
        auto load_v_tile = [&](int dn, uint32_t (&vb)[4]) {
            const int v_d_row = dn * 8 + (lane & 7);
            const int sw_v = swizzle_64b(v_d_row, v_col16);
            ldmatrix_x4(vb[0], vb[1], vb[2], vb[3], smem_V_cur + (v_d_row * V_STRIDE_16B + sw_v) * 16);
        };

        uint32_t vb_cur[4], vb_nxt[4];
        load_v_tile(0, vb_cur);
        #pragma unroll
        for (int dn = 0; dn < D_N8; ++dn) {
            if (dn + 1 < D_N8) load_v_tile(dn + 1, vb_nxt);

            if constexpr (MODE == 0) {
                // 64 列满块最大累加幅值 |64 * 224 * 4.5| = 64512 < 65504，严格零溢出，解包开销减半
                uint32_t h0 = 0u, h1 = 0u;
                mma_m16n8k32_f16_e4m3(
                    h0, h1, p_frag[0][0], p_frag[0][1], p_frag[0][2], p_frag[0][3], vb_cur[0], vb_cur[1], 0u, 0u);
                mma_m16n8k32_f16_e4m3(
                    h0, h1, p_frag[1][0], p_frag[1][1], p_frag[1][2], p_frag[1][3], vb_cur[2], vb_cur[3], h0, h1);
                accum_f16x2_to_f32(O_acc[dn][0], O_acc[dn][1], h0);
                accum_f16x2_to_f32(O_acc[dn][2], O_acc[dn][3], h1);
            } else {
                mma_m16n8k32_f32_e4m3(
                    O_acc[dn][0], O_acc[dn][1], O_acc[dn][2], O_acc[dn][3],
                    p_frag[0][0], p_frag[0][1], p_frag[0][2], p_frag[0][3], vb_cur[0], vb_cur[1],
                    O_acc[dn][0], O_acc[dn][1], O_acc[dn][2], O_acc[dn][3]);
                mma_m16n8k32_f32_e4m3(
                    O_acc[dn][0], O_acc[dn][1], O_acc[dn][2], O_acc[dn][3],
                    p_frag[1][0], p_frag[1][1], p_frag[1][2], p_frag[1][3], vb_cur[2], vb_cur[3],
                    O_acc[dn][0], O_acc[dn][1], O_acc[dn][2], O_acc[dn][3]);
            }
            if (dn + 1 < D_N8) {
                vb_cur[0] = vb_nxt[0];
                vb_cur[1] = vb_nxt[1];
                vb_cur[2] = vb_nxt[2];
                vb_cur[3] = vb_nxt[3];
            }
        }
        __syncthreads();
    }

    // 3. Epilogue：反缩放 + 加回 V_mean + 写回 Out[B, H, Nq, D]
    const int g_row0 = q_warp_row + gid;
    const int g_row1 = g_row0 + 8;
    const float inv_l0 = (l_row0 > 0.0f) ? (kModeInvPQuantScale<MODE> / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (kModeInvPQuantScale<MODE> / l_row1) : 0.0f;
    const int64_t out_head_off = layout_nhd
        ? (int64_t(b) * Nq * H * D + int64_t(h) * D)
        : (q_head_idx * Nq * D);
    const int64_t out_row_stride = layout_nhd ? (int64_t(H) * D) : int64_t(D);
    const int64_t v_stat_off = kv_head_idx * D;

    #pragma unroll
    for (int dn = 0; dn < D_N8; ++dn) {
        const int d0 = dn * 8 + t * 2;
        const int d1 = d0 + 1;
        const float vs0 = V_scale[v_stat_off + d0];
        const float vs1 = V_scale[v_stat_off + d1];
        const float vm0 = V_mean[v_stat_off + d0];
        const float vm1 = V_mean[v_stat_off + d1];

        if (g_row0 < Nq) {
            store_pair_from_f32<DTYPE>(
                Out, out_head_off + int64_t(g_row0) * out_row_stride + d0,
                O_acc[dn][0] * inv_l0 * vs0 + vm0,
                O_acc[dn][1] * inv_l0 * vs1 + vm1);
        }
        if (g_row1 < Nq) {
            store_pair_from_f32<DTYPE>(
                Out, out_head_off + int64_t(g_row1) * out_row_stride + d0,
                O_acc[dn][2] * inv_l1 * vs0 + vm0,
                O_acc[dn][3] * inv_l1 * vs1 + vm1);
        }
    }
}

template <int D, int MODE, int DTYPE, bool IS_CAUSAL>
int32_t launch_sage2pp_impl(
    const void* Q,
    const void* K_pre, const void* V_pre,
    const void* K_cur, const void* V_cur,
    void* Out,
    uint8_t* ws, const Sage2ppWorkspaceLayout& L,
    int32_t B, int32_t H, int32_t H_kv, int32_t Nq, int32_t N_pre, int32_t N_cur,
    float sm_scale, int32_t layout_nhd, cudaStream_t stream) {
    const int32_t Nk = N_pre + N_cur;
    float* Q_mean = reinterpret_cast<float*>(ws + L.off_q_mean);
    int8_t* Q_q = reinterpret_cast<int8_t*>(ws + L.off_q_q);
    float* Q_scale = reinterpret_cast<float*>(ws + L.off_q_scale);
    float* K_mean = reinterpret_cast<float*>(ws + L.off_k_mean);
    int8_t* K_q = reinterpret_cast<int8_t*>(ws + L.off_k_q);
    float* K_scale = reinterpret_cast<float*>(ws + L.off_k_scale);
    float* QK_bias = reinterpret_cast<float*>(ws + L.off_qk_bias);
    float* V_mean = reinterpret_cast<float*>(ws + L.off_v_mean);
    float* V_scale = reinterpret_cast<float*>(ws + L.off_v_scale);
    uint8_t* V_fp8 = reinterpret_cast<uint8_t*>(ws + L.off_v_fp8);

    const float sm_scale_log2e = sm_scale * kLog2E;

    compute_q_mean_kernel<D, DTYPE><<<dim3(H, B), 256, 0, stream>>>(
        Q, Q_mean, H, Nq, layout_nhd);

    smooth_quantize_q_token_kernel<D, DTYPE><<<dim3(L.nq_blocks16, H, B), 128, 0, stream>>>(
        Q, Q_mean, Q_q, Q_scale, H, Nq, L.nq_pad, sm_scale_log2e, layout_nhd);

    compute_kv_stats_kernel<D, DTYPE><<<dim3(H_kv, B), 256, 0, stream>>>(
        K_pre, V_pre, K_cur, V_cur, K_mean, V_mean, V_scale, H_kv, N_pre, N_cur, 1.0f / kModeVQuantMax<MODE>, layout_nhd);

    if (H == H_kv) {
        smooth_quantize_kv_block64_kernel<D, DTYPE, true><<<dim3(L.nk_blocks64, H_kv, B), 256, 0, stream>>>(
            K_pre, V_pre, K_cur, V_cur, Q_mean, K_mean, V_mean, V_scale, K_q, K_scale, QK_bias, V_fp8,
            H_kv, N_pre, N_cur, L.nk_pad, sm_scale_log2e, layout_nhd);
    } else {
        smooth_quantize_kv_block64_kernel<D, DTYPE, false><<<dim3(L.nk_blocks64, H_kv, B), 256, 0, stream>>>(
            K_pre, V_pre, K_cur, V_cur, Q_mean, K_mean, V_mean, V_scale, K_q, K_scale, QK_bias, V_fp8,
            H_kv, N_pre, N_cur, L.nk_pad, sm_scale_log2e, layout_nhd);
        compute_qk_bias_kernel<D, DTYPE><<<dim3(L.nk_blocks64, H, B), 256, 0, stream>>>(
            K_pre, K_cur, Q_mean, K_mean, QK_bias, H, H_kv, N_pre, N_cur, L.nk_pad, sm_scale_log2e, layout_nhd);
    }

    constexpr size_t smem_bytes = size_t(4) * 64 * D;
    static bool attr_configured = false;
    if (!attr_configured) {
        cudaFuncSetAttribute(
            sage2pp_attn_main_kernel<D, MODE, DTYPE, IS_CAUSAL>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        attr_configured = true;
    }
    const int64_t kv_persist_bytes = L.total_bytes - L.off_k_q;
    ScopedL2Persist l2_kv(stream, K_q, kv_persist_bytes, 1.0f);
    sage2pp_attn_main_kernel<D, MODE, DTYPE, IS_CAUSAL><<<dim3(L.nq_pad / 64, H, B), 128, smem_bytes, stream>>>(
        Q_q, Q_scale, K_q, K_scale, QK_bias, V_fp8, V_mean, V_scale, Out,
        H, H_kv, Nq, Nk, N_pre, L.nq_pad, L.nk_pad, layout_nhd);
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

template <int D, int MODE, int DTYPE>
inline int32_t dispatch_sage2pp_causal(
    const void* Q, const void* K_pre, const void* V_pre, const void* K_cur, const void* V_cur,
    void* Out, uint8_t* ws, const Sage2ppWorkspaceLayout& L,
    int32_t B, int32_t H, int32_t H_kv, int32_t Nq, int32_t N_pre, int32_t N_cur,
    float sm_scale, int32_t layout_nhd, int32_t causal_mode, cudaStream_t stream) {
    if (causal_mode != 0) {
        return launch_sage2pp_impl<D, MODE, DTYPE, true>(
            Q, K_pre, V_pre, K_cur, V_cur, Out, ws, L, B, H, H_kv, Nq, N_pre, N_cur, sm_scale, layout_nhd, stream);
    }
    return launch_sage2pp_impl<D, MODE, DTYPE, false>(
        Q, K_pre, V_pre, K_cur, V_cur, Out, ws, L, B, H, H_kv, Nq, N_pre, N_cur, sm_scale, layout_nhd, stream);
}
}  // namespace

SM89_API int64_t sm89_sage2pp_workspace_bytes(
    int32_t B, int32_t H, int32_t H_kv, int32_t Nq, int32_t Nk, int32_t D) {
    if (B <= 0 || H <= 0 || H_kv <= 0 || Nq <= 0 || Nk <= 0 || (D != 64 && D != 128)) {
        return -1;
    }
    return compute_workspace_layout(B, H, H_kv, Nq, Nk, D).total_bytes;
}

SM89_API int32_t sm89_sage2pp_attention_split_kv(
    const void* Q,
    const void* K_pre,
    const void* V_pre,
    const void* K_cur,
    const void* V_cur,
    void* Out,
    void* workspace,
    int64_t workspace_bytes,
    int32_t B,
    int32_t H,
    int32_t H_kv,
    int32_t Nq,
    int32_t N_pre,
    int32_t N_cur,
    int32_t D,
    float sm_scale,
    int32_t dtype_code,
    int32_t mode,
    int32_t causal_mode,
    uint64_t stream_handle) {
    if (!Q || !K_cur || !V_cur || !Out || !workspace) return -1;
    if (N_pre < 0 || N_cur <= 0 || (N_pre > 0 && (!K_pre || !V_pre))) return -1;
    if (B <= 0 || H <= 0 || H_kv <= 0 || (H % H_kv) != 0) return -2;
    if (Nq <= 0) return -3;
    if (D != 64 && D != 128) return -4;
    if (dtype_code != DTYPE_FP16 && dtype_code != DTYPE_BF16) return -5;
    if (mode < 0 || mode > 3) return -6;
    const int32_t pv_mode = mode & 1;
    const int32_t layout_nhd = (mode >> 1) & 1;
    const int32_t Nk = N_pre + N_cur;

    const Sage2ppWorkspaceLayout L = compute_workspace_layout(B, H, H_kv, Nq, Nk, D);
    if (workspace_bytes < L.total_bytes) return -7;

    if (sm_scale <= 0.0f) {
        sm_scale = 1.0f / sqrtf(float(D));
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);

    if (D == 128) {
        if (pv_mode == 0) {
            return (dtype_code == DTYPE_FP16)
                ? dispatch_sage2pp_causal<128, 0, DTYPE_FP16>(Q, K_pre, V_pre, K_cur, V_cur, Out, ws, L, B, H, H_kv, Nq, N_pre, N_cur, sm_scale, layout_nhd, causal_mode, stream)
                : dispatch_sage2pp_causal<128, 0, DTYPE_BF16>(Q, K_pre, V_pre, K_cur, V_cur, Out, ws, L, B, H, H_kv, Nq, N_pre, N_cur, sm_scale, layout_nhd, causal_mode, stream);
        }
        return (dtype_code == DTYPE_FP16)
            ? dispatch_sage2pp_causal<128, 1, DTYPE_FP16>(Q, K_pre, V_pre, K_cur, V_cur, Out, ws, L, B, H, H_kv, Nq, N_pre, N_cur, sm_scale, layout_nhd, causal_mode, stream)
            : dispatch_sage2pp_causal<128, 1, DTYPE_BF16>(Q, K_pre, V_pre, K_cur, V_cur, Out, ws, L, B, H, H_kv, Nq, N_pre, N_cur, sm_scale, layout_nhd, causal_mode, stream);
    }
    if (pv_mode == 0) {
        return (dtype_code == DTYPE_FP16)
            ? dispatch_sage2pp_causal<64, 0, DTYPE_FP16>(Q, K_pre, V_pre, K_cur, V_cur, Out, ws, L, B, H, H_kv, Nq, N_pre, N_cur, sm_scale, layout_nhd, causal_mode, stream)
            : dispatch_sage2pp_causal<64, 0, DTYPE_BF16>(Q, K_pre, V_pre, K_cur, V_cur, Out, ws, L, B, H, H_kv, Nq, N_pre, N_cur, sm_scale, layout_nhd, causal_mode, stream);
    }
    return (dtype_code == DTYPE_FP16)
        ? dispatch_sage2pp_causal<64, 1, DTYPE_FP16>(Q, K_pre, V_pre, K_cur, V_cur, Out, ws, L, B, H, H_kv, Nq, N_pre, N_cur, sm_scale, layout_nhd, causal_mode, stream)
        : dispatch_sage2pp_causal<64, 1, DTYPE_BF16>(Q, K_pre, V_pre, K_cur, V_cur, Out, ws, L, B, H, H_kv, Nq, N_pre, N_cur, sm_scale, layout_nhd, causal_mode, stream);
}

SM89_API int32_t sm89_sage2pp_attn_forward(
    const void* Q,
    const void* K,
    const void* V,
    void* Out,
    void* workspace,
    int64_t workspace_bytes,
    int32_t B,
    int32_t H,
    int32_t H_kv,
    int32_t Nq,
    int32_t Nk,
    int32_t D,
    float sm_scale,
    int32_t dtype_code,
    int32_t mode,
    uint64_t stream_handle) {
    return sm89_sage2pp_attention_split_kv(
        Q, nullptr, nullptr, K, V, Out, workspace, workspace_bytes,
        B, H, H_kv, Nq, 0, Nk, D, sm_scale, dtype_code, mode, 0, stream_handle);
}

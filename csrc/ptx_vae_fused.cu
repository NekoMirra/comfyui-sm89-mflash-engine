// ============================================================================
// SM89 VAE 热路径融合算子（零寄存器溢出 / CUDA Graph 捕获安全）
// 1. RMS_norm (+SiLU)                —— comfy/ldm/wan/vae.py::RMS_norm
// 2. GroupNorm (+SiLU) NHWC          —— nn.GroupNorm + nn.SiLU
// 3. DupUp3D 空间复制 + 原地累加      —— comfy/ldm/wan/vae2_2.py::DupUp3D
// 4. 后处理 (x*0.5+0.5).clamp(0,1) 且直接输出 NHWC FP32
// 所有内核均无动态分配、无主机同步，可被 CUDA Graph 直接捕获。
// ============================================================================
#include "common_ptx.cuh"
#include "sm89_ptx_api.h"

#include <math.h>

using namespace sm89_ptx;

namespace {

// ---------------------------------------------------------------------------
// 0. 通用小工具
// ---------------------------------------------------------------------------
__device__ __forceinline__ float silu_f(float v) {
    return v / (1.0f + __expf(-v));
}

// 对一对 packed fp16/bf16 做 y = (x*inv)*gamma + bias（可选 SiLU），返回 packed 结果
template <int DTYPE>
__device__ __forceinline__ uint32_t affine_pair(uint32_t xp, uint32_t gp, uint32_t bp,
                                               float inv, bool has_g, bool has_b, bool silu) {
    const float2 x = unpack_pair_to_f32<DTYPE>(xp);
    const float2 g = has_g ? unpack_pair_to_f32<DTYPE>(gp) : make_float2(1.0f, 1.0f);
    const float2 b = has_b ? unpack_pair_to_f32<DTYPE>(bp) : make_float2(0.0f, 0.0f);
    float y0 = fmaf(x.x * inv, g.x, b.x);
    float y1 = fmaf(x.y * inv, g.y, b.y);
    if (silu) {
        y0 = silu_f(y0);
        y1 = silu_f(y1);
    }
    return pack_pair_from_f32<DTYPE>(y0, y1);
}

// ---------------------------------------------------------------------------
// 1. RMS_norm (+SiLU) —— NHWC: (B, H, W, C) 连续，1 warp / 像素，8 warp / CTA
//    y = x / max(||x||_2, eps) * sqrt(C) * gamma + bias，再可选 silu
//    C <= 2048 且 16B 对齐时全程寄存器驻留，输入仅读一次
// ---------------------------------------------------------------------------
template <int DTYPE>
__global__ __launch_bounds__(256, 4)
void vae_rmsnorm_silu_nhwc_kernel(
    const void* __restrict__ X, const void* __restrict__ gamma, const void* __restrict__ bias,
    void* __restrict__ Out, int32_t num_pixels, int32_t C, int32_t apply_silu, float eps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t pix = int64_t(blockIdx.x) * 8 + warp;
    if (pix >= num_pixels) return;

    const int64_t row = pix * int64_t(C);
    const float scale = sqrtf(float(C));
    const bool has_g = gamma != nullptr;
    const bool has_b = bias != nullptr;
    const bool silu = apply_silu != 0;

    // 向量化前提：C%8==0 且所有张量 16B 对齐（每个 uint4 块必然整体对齐）
    const bool vec = ((C & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(Out) & 15u) == 0u)
        && (!has_g || (reinterpret_cast<uintptr_t>(gamma) & 15u) == 0u)
        && (!has_b || (reinterpret_cast<uintptr_t>(bias) & 15u) == 0u);

    const int n_u4 = C >> 3;
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(X) + row;
    uint16_t* o16 = reinterpret_cast<uint16_t*>(Out) + row;

    if (vec && n_u4 <= 256) {
        // 单遍：32 lane * 8 块 * 8 元素 = 2048 元素上限
        constexpr int MAX_IT = 8;
        const uint4* s4 = reinterpret_cast<const uint4*>(x16);
        const uint4* g4 = reinterpret_cast<const uint4*>(gamma);
        const uint4* b4 = reinterpret_cast<const uint4*>(bias);
        uint4 reg[MAX_IT];
        float sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < MAX_IT; ++it) {
            const int i = lane + (it << 5);
            if (i < n_u4) {
                const uint4 v = s4[i];
                reg[it] = v;
                const float2 p0 = unpack_pair_to_f32<DTYPE>(v.x);
                const float2 p1 = unpack_pair_to_f32<DTYPE>(v.y);
                const float2 p2 = unpack_pair_to_f32<DTYPE>(v.z);
                const float2 p3 = unpack_pair_to_f32<DTYPE>(v.w);
                sq += (p0.x * p0.x + p0.y * p0.y) + (p1.x * p1.x + p1.y * p1.y)
                    + (p2.x * p2.x + p2.y * p2.y) + (p3.x * p3.x + p3.y * p3.y);
            }
        }
        sq = warp_reduce_sum(sq);
        const float inv = scale / fmaxf(sqrtf(sq), eps);

        uint4* d4 = reinterpret_cast<uint4*>(o16);
        #pragma unroll
        for (int it = 0; it < MAX_IT; ++it) {
            const int i = lane + (it << 5);
            if (i < n_u4) {
                const uint4 gv = has_g ? g4[i] : make_uint4(0u, 0u, 0u, 0u);
                const uint4 bv = has_b ? b4[i] : make_uint4(0u, 0u, 0u, 0u);
                const uint4 xv = reg[it];
                uint4 ov;
                ov.x = affine_pair<DTYPE>(xv.x, gv.x, bv.x, inv, has_g, has_b, silu);
                ov.y = affine_pair<DTYPE>(xv.y, gv.y, bv.y, inv, has_g, has_b, silu);
                ov.z = affine_pair<DTYPE>(xv.z, gv.z, bv.z, inv, has_g, has_b, silu);
                ov.w = affine_pair<DTYPE>(xv.w, gv.w, bv.w, inv, has_g, has_b, silu);
                d4[i] = ov;
            }
        }
        return;
    }

    // 回退路径（C > 2048 或未对齐）：两遍读，第一遍求平方和
    float sq = 0.0f;
    if (vec) {
        const uint4* s4 = reinterpret_cast<const uint4*>(x16);
        for (int i = lane; i < n_u4; i += 32) {
            const uint4 v = s4[i];
            const float2 p0 = unpack_pair_to_f32<DTYPE>(v.x);
            const float2 p1 = unpack_pair_to_f32<DTYPE>(v.y);
            const float2 p2 = unpack_pair_to_f32<DTYPE>(v.z);
            const float2 p3 = unpack_pair_to_f32<DTYPE>(v.w);
            sq += (p0.x * p0.x + p0.y * p0.y) + (p1.x * p1.x + p1.y * p1.y)
                + (p2.x * p2.x + p2.y * p2.y) + (p3.x * p3.x + p3.y * p3.y);
        }
    } else {
        for (int c = lane; c < C; c += 32) {
            const float v = load_as_f32<DTYPE>(X, row + c);
            sq = fmaf(v, v, sq);
        }
    }
    sq = warp_reduce_sum(sq);
    const float inv = scale / fmaxf(sqrtf(sq), eps);

    if (vec) {
        const uint4* s4 = reinterpret_cast<const uint4*>(x16);
        const uint4* g4 = reinterpret_cast<const uint4*>(gamma);
        const uint4* b4 = reinterpret_cast<const uint4*>(bias);
        uint4* d4 = reinterpret_cast<uint4*>(o16);
        for (int i = lane; i < n_u4; i += 32) {
            const uint4 xv = s4[i];
            const uint4 gv = has_g ? g4[i] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 bv = has_b ? b4[i] : make_uint4(0u, 0u, 0u, 0u);
            uint4 ov;
            ov.x = affine_pair<DTYPE>(xv.x, gv.x, bv.x, inv, has_g, has_b, silu);
            ov.y = affine_pair<DTYPE>(xv.y, gv.y, bv.y, inv, has_g, has_b, silu);
            ov.z = affine_pair<DTYPE>(xv.z, gv.z, bv.z, inv, has_g, has_b, silu);
            ov.w = affine_pair<DTYPE>(xv.w, gv.w, bv.w, inv, has_g, has_b, silu);
            d4[i] = ov;
        }
    } else {
        for (int c = lane; c < C; c += 32) {
            const float v = load_as_f32<DTYPE>(X, row + c);
            const float g = has_g ? load_as_f32<DTYPE>(gamma, c) : 1.0f;
            const float b = has_b ? load_as_f32<DTYPE>(bias, c) : 0.0f;
            float y = fmaf(v * inv, g, b);
            if (silu) y = silu_f(y);
            store_from_f32<DTYPE>(Out, row + c, y);
        }
    }
}

// ---------------------------------------------------------------------------
// 1b. RMS_norm (+SiLU) —— NCHW: (B, C, H, W)，1 线程 / (b, s)，沿 s 合并访存
// ---------------------------------------------------------------------------
template <int DTYPE>
__global__ __launch_bounds__(256)
void vae_rmsnorm_silu_nchw_kernel(
    const void* __restrict__ X, const void* __restrict__ gamma, const void* __restrict__ bias,
    void* __restrict__ Out, int32_t C, int32_t S, int64_t total, int32_t apply_silu, float eps) {
    const float scale = sqrtf(float(C));
    const bool has_g = gamma != nullptr;
    const bool has_b = bias != nullptr;
    const bool silu = apply_silu != 0;
    const int64_t stride = int64_t(gridDim.x) * 256;

    for (int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x; idx < total; idx += stride) {
        const int64_t b = idx / S;
        const int64_t s = idx - b * S;
        const int64_t base = b * int64_t(C) * S + s;

        float sq = 0.0f;
        for (int c = 0; c < C; ++c) {
            const float v = load_as_f32<DTYPE>(X, base + int64_t(c) * S);
            sq = fmaf(v, v, sq);
        }
        const float inv = scale / fmaxf(sqrtf(sq), eps);

        for (int c = 0; c < C; ++c) {
            const int64_t off = base + int64_t(c) * S;
            const float v = load_as_f32<DTYPE>(X, off);
            const float g = has_g ? load_as_f32<DTYPE>(gamma, c) : 1.0f;
            const float bv = has_b ? load_as_f32<DTYPE>(bias, c) : 0.0f;
            float y = fmaf(v * inv, g, bv);
            if (silu) y = silu_f(y);
            store_from_f32<DTYPE>(Out, off, y);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. GroupNorm (+SiLU) —— NHWC: (B, H, W, C)，1 CTA(256) / (b, g)
//    VEC4: cg%4==0 && C%4==0 时按 uint2(4 元素) 向量化
// ---------------------------------------------------------------------------
template <int DTYPE, bool VEC4>
__global__ __launch_bounds__(256)
void vae_groupnorm_silu_nhwc_kernel(
    const void* __restrict__ X, const void* __restrict__ w, const void* __restrict__ b,
    void* __restrict__ Out, int32_t C, int32_t S, int32_t cg, int32_t apply_silu, float eps) {
    const int g = blockIdx.x;
    const int bi = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t pix0 = int64_t(bi) * S;
    const int c_off = g * cg;                 // 组内起始通道
    const bool has_w = w != nullptr;
    const bool has_b = b != nullptr;
    const bool silu = apply_silu != 0;

    float sum = 0.0f;
    float sumsq = 0.0f;

    if (VEC4) {
        const int cq = cg >> 2;
        const uint2* s2 = reinterpret_cast<const uint2*>(X);
        for (int p = 0; p < S; ++p) {
            const int64_t row = ((pix0 + p) * C + c_off) >> 2;   // uint2 单位索引
            for (int q = tid; q < cq; q += 256) {
                const uint2 v = s2[row + q];
                const float2 a = unpack_pair_to_f32<DTYPE>(v.x);
                const float2 c2 = unpack_pair_to_f32<DTYPE>(v.y);
                sum += (a.x + a.y) + (c2.x + c2.y);
                sumsq += (a.x * a.x + a.y * a.y) + (c2.x * c2.x + c2.y * c2.y);
            }
        }
    } else {
        for (int p = 0; p < S; ++p) {
            const int64_t row = (pix0 + p) * C + c_off;
            for (int k = tid; k < cg; k += 256) {
                const float v = load_as_f32<DTYPE>(X, row + k);
                sum += v;
                sumsq = fmaf(v, v, sumsq);
            }
        }
    }

    // 块内归约（8 warp）
    sum = warp_reduce_sum(sum);
    sumsq = warp_reduce_sum(sumsq);
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    if ((tid & 31) == 0) {
        s_sum[tid >> 5] = sum;
        s_sq[tid >> 5] = sumsq;
    }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, tq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { ts += s_sum[i]; tq += s_sq[i]; }
        const float inv_n = 1.0f / float(int64_t(cg) * S);
        const float mean = ts * inv_n;
        const float var = fmaxf(tq * inv_n - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sq[0] = rsqrtf(var + eps);
    }
    __syncthreads();
    const float mean = s_sum[0];
    const float rstd = s_sq[0];

    if (VEC4) {
        const int cq = cg >> 2;
        const uint2* s2 = reinterpret_cast<const uint2*>(X);
        uint2* d2 = reinterpret_cast<uint2*>(Out);
        for (int p = 0; p < S; ++p) {
            const int64_t row = ((pix0 + p) * C + c_off) >> 2;
            for (int q = tid; q < cq; q += 256) {
                const uint2 v = s2[row + q];
                const float2 a = unpack_pair_to_f32<DTYPE>(v.x);
                const float2 c2 = unpack_pair_to_f32<DTYPE>(v.y);
                const int c0 = c_off + (q << 2);
                const float w0 = has_w ? load_as_f32<DTYPE>(w, c0 + 0) : 1.0f;
                const float w1 = has_w ? load_as_f32<DTYPE>(w, c0 + 1) : 1.0f;
                const float w2 = has_w ? load_as_f32<DTYPE>(w, c0 + 2) : 1.0f;
                const float w3 = has_w ? load_as_f32<DTYPE>(w, c0 + 3) : 1.0f;
                const float b0 = has_b ? load_as_f32<DTYPE>(b, c0 + 0) : 0.0f;
                const float b1 = has_b ? load_as_f32<DTYPE>(b, c0 + 1) : 0.0f;
                const float b2 = has_b ? load_as_f32<DTYPE>(b, c0 + 2) : 0.0f;
                const float b3 = has_b ? load_as_f32<DTYPE>(b, c0 + 3) : 0.0f;
                float y0 = fmaf((a.x - mean) * rstd, w0, b0);
                float y1 = fmaf((a.y - mean) * rstd, w1, b1);
                float y2 = fmaf((c2.x - mean) * rstd, w2, b2);
                float y3 = fmaf((c2.y - mean) * rstd, w3, b3);
                if (silu) {
                    y0 = silu_f(y0); y1 = silu_f(y1); y2 = silu_f(y2); y3 = silu_f(y3);
                }
                uint2 ov;
                ov.x = pack_pair_from_f32<DTYPE>(y0, y1);
                ov.y = pack_pair_from_f32<DTYPE>(y2, y3);
                d2[row + q] = ov;
            }
        }
    } else {
        for (int p = 0; p < S; ++p) {
            const int64_t row = (pix0 + p) * C + c_off;
            for (int k = tid; k < cg; k += 256) {
                const float v = load_as_f32<DTYPE>(X, row + k);
                const float wv = has_w ? load_as_f32<DTYPE>(w, c_off + k) : 1.0f;
                const float bv = has_b ? load_as_f32<DTYPE>(b, c_off + k) : 0.0f;
                float y = fmaf((v - mean) * rstd, wv, bv);
                if (silu) y = silu_f(y);
                store_from_f32<DTYPE>(Out, row + k, y);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. DupUp3D 空间复制 + 原地累加（单时间片：Src/Dst 均指向同一帧）
//    Dst[b, c_out, h_out, w_out] += Src[b, c_in, h_in, w_in]
//    c_in = (((c_out*factor_t + t_slice)*factor_s + sh)*factor_s + sw) / repeats
// ---------------------------------------------------------------------------
template <int DTYPE>
__global__ __launch_bounds__(256)
void vae_dupup2d_add_nhwc_kernel(
    const void* __restrict__ Src, void* __restrict__ Dst,
    int32_t C_in, int32_t H_in, int32_t W_in, int32_t C_out,
    int32_t repeats, int32_t factor_t, int32_t t_slice, int32_t factor_s,
    int32_t H_out, int32_t W_out, int64_t npix) {
    const int c_out = blockIdx.x * 256 + threadIdx.x;
    if (c_out >= C_out) return;

    const int64_t hw = int64_t(H_out) * W_out;
    for (int64_t p = blockIdx.y; p < npix; p += gridDim.y) {
        int64_t t = p;
        const int w_out = int(t % W_out); t /= W_out;
        const int h_out = int(t % H_out);
        const int b = int(t / H_out);

        const int h_in = h_out / factor_s;
        const int sh = h_out - h_in * factor_s;
        const int w_in = w_out / factor_s;
        const int sw = w_out - w_in * factor_s;
        const int flat = ((c_out * factor_t + t_slice) * factor_s + sh) * factor_s + sw;
        const int c_in = flat / repeats;

        const int64_t src = ((int64_t(b) * H_in + h_in) * W_in + w_in) * C_in + c_in;
        const int64_t dst = (int64_t(b) * hw + int64_t(h_out) * W_out + w_out) * C_out + c_out;
        const float acc = load_as_f32<DTYPE>(Dst, dst) + load_as_f32<DTYPE>(Src, src);
        store_from_f32<DTYPE>(Dst, dst, acc);
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256)
void vae_dupup2d_add_nchw_kernel(
    const void* __restrict__ Src, void* __restrict__ Dst,
    int32_t C_in, int32_t H_in, int32_t W_in, int32_t C_out,
    int32_t repeats, int32_t factor_t, int32_t t_slice, int32_t factor_s,
    int32_t H_out, int32_t W_out) {
    const int w_out = blockIdx.x * 256 + threadIdx.x;
    if (w_out >= W_out) return;
    const int h_out = blockIdx.y;
    const int bc = blockIdx.z;
    const int b = bc / C_out;
    const int c_out = bc - b * C_out;

    const int h_in = h_out / factor_s;
    const int sh = h_out - h_in * factor_s;
    const int w_in = w_out / factor_s;
    const int sw = w_out - w_in * factor_s;
    const int flat = ((c_out * factor_t + t_slice) * factor_s + sh) * factor_s + sw;
    const int c_in = flat / repeats;

    const int64_t src = ((int64_t(b) * C_in + c_in) * H_in + h_in) * W_in + w_in;
    const int64_t dst = ((int64_t(b) * C_out + c_out) * H_out + h_out) * W_out + w_out;
    const float acc = load_as_f32<DTYPE>(Dst, dst) + load_as_f32<DTYPE>(Src, src);
    store_from_f32<DTYPE>(Dst, dst, acc);
}

// ---------------------------------------------------------------------------
// 4. VAE 后处理：(x*0.5+0.5).clamp(0,1) -> NHWC FP32
// ---------------------------------------------------------------------------
template <int DTYPE, bool IN_NHWC>
__global__ __launch_bounds__(256)
void vae_postprocess_nhwc_f32_kernel(
    const void* __restrict__ Src, float* __restrict__ Dst,
    int32_t C, int32_t S, int64_t total) {
    const int64_t stride = int64_t(gridDim.x) * 256;
    if (IN_NHWC) {
        // 每线程 4 个连续元素：8B 载入 / 16B FP32 写出
        for (int64_t i = (int64_t(blockIdx.x) * 256 + threadIdx.x) * 4; i < total; i += stride * 4) {
            const uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(Src) + i);
            const float2 a = unpack_pair_to_f32<DTYPE>(v.x);
            const float2 c2 = unpack_pair_to_f32<DTYPE>(v.y);
            float4 o;
            o.x = fminf(fmaxf(fmaf(a.x, 0.5f, 0.5f), 0.0f), 1.0f);
            o.y = fminf(fmaxf(fmaf(a.y, 0.5f, 0.5f), 0.0f), 1.0f);
            o.z = fminf(fmaxf(fmaf(c2.x, 0.5f, 0.5f), 0.0f), 1.0f);
            o.w = fminf(fmaxf(fmaf(c2.y, 0.5f, 0.5f), 0.0f), 1.0f);
            *reinterpret_cast<float4*>(Dst + i) = o;
        }
    } else {
        for (int64_t i = int64_t(blockIdx.x) * 256 + threadIdx.x; i < total; i += stride) {
            const int64_t pix = i / C;
            const int64_t c = i - pix * C;
            const int64_t b = pix / S;
            const int64_t s = pix - b * S;
            const float v = load_as_f32<DTYPE>(Src, (b * C + c) * S + s);
            Dst[i] = fminf(fmaxf(fmaf(v, 0.5f, 0.5f), 0.0f), 1.0f);
        }
    }
}

inline int grid_for(int64_t n, int block, int cap) {
    int64_t g = (n + block - 1) / block;
    if (g > cap) g = cap;
    if (g < 1) g = 1;
    return static_cast<int>(g);
}


// ---------------------------------------------------------------------------
// 5. 融合 Unpatchify(patch_size) + 后处理 (x*0.5+0.5).clamp(0,1) -> NHWC FP32
// 匹配 einops: "b (c r q) h w -> b c (h q) (w r)"，输入 NHWC (B, H_in, W_in, C_out*p*p)
// ---------------------------------------------------------------------------
template <int DTYPE>
__global__ __launch_bounds__(256, 4)
void vae_unpatchify_postprocess_nhwc_f32_kernel(
    const void* __restrict__ Src,
    float* __restrict__ Dst,
    int32_t C_out,
    int32_t H_in,
    int32_t W_in,
    int32_t p,
    int64_t total_out) {
    const int32_t H_out = H_in * p;
    const int32_t W_out = W_in * p;
    const int32_t C_in = C_out * p * p;
    const int64_t stride = int64_t(gridDim.x) * 256;
    for (int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x; idx < total_out; idx += stride) {
        const int32_t c = static_cast<int32_t>(idx % C_out);
        const int64_t pix = idx / C_out;
        const int32_t w_out = static_cast<int32_t>(pix % W_out);
        const int64_t bh = pix / W_out;
        const int32_t h_out = static_cast<int32_t>(bh % H_out);
        const int32_t b = static_cast<int32_t>(bh / H_out);

        const int32_t h_in = h_out / p;
        const int32_t q = h_out - h_in * p;
        const int32_t w_in = w_out / p;
        const int32_t r = w_out - w_in * p;
        const int32_t ch = ((c * p) + r) * p + q;

        const int64_t src_idx = ((int64_t(b) * H_in + h_in) * W_in + w_in) * C_in + ch;
        const float v = load_as_f32<DTYPE>(Src, src_idx);
        Dst[idx] = fminf(1.0f, fmaxf(0.0f, fmaf(v, 0.5f, 0.5f)));
    }
}
}  // namespace

// ============================================================================
// C ABI 导出
// ============================================================================

SM89_API int32_t sm89_vae_rmsnorm_silu(
    const void* X, const void* gamma, const void* bias, void* Out,
    int32_t B, int32_t C, int32_t H, int32_t W, int32_t layout_nhwc, int32_t apply_silu,
    float eps, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !Out || B <= 0 || C <= 0 || H <= 0 || W <= 0) return -1;
    if (dtype_code != DTYPE_FP16 && dtype_code != DTYPE_BF16) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);

    if (layout_nhwc != 0) {
        const int64_t npix = int64_t(B) * H * W;
        const int grid = static_cast<int>((npix + 7) / 8);
        if (dtype_code == DTYPE_FP16) {
            vae_rmsnorm_silu_nhwc_kernel<DTYPE_FP16><<<grid, 256, 0, stream>>>(
                X, gamma, bias, Out, static_cast<int32_t>(npix), C, apply_silu, eps);
        } else {
            vae_rmsnorm_silu_nhwc_kernel<DTYPE_BF16><<<grid, 256, 0, stream>>>(
                X, gamma, bias, Out, static_cast<int32_t>(npix), C, apply_silu, eps);
        }
    } else {
        const int32_t S = H * W;
        const int64_t total = int64_t(B) * S;
        const int grid = grid_for(total, 256, 65535);
        if (dtype_code == DTYPE_FP16) {
            vae_rmsnorm_silu_nchw_kernel<DTYPE_FP16><<<grid, 256, 0, stream>>>(
                X, gamma, bias, Out, C, S, total, apply_silu, eps);
        } else {
            vae_rmsnorm_silu_nchw_kernel<DTYPE_BF16><<<grid, 256, 0, stream>>>(
                X, gamma, bias, Out, C, S, total, apply_silu, eps);
        }
    }
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_vae_groupnorm_silu_nhwc(
    const void* X, const void* weight, const void* bias, void* Out,
    int32_t B, int32_t C, int32_t H, int32_t W, int32_t num_groups, int32_t apply_silu,
    float eps, int32_t dtype_code, uint64_t stream_handle) {
    if (!X || !Out || B <= 0 || C <= 0 || H <= 0 || W <= 0 || num_groups <= 0) return -1;
    if ((C % num_groups) != 0) return -3;
    if (dtype_code != DTYPE_FP16 && dtype_code != DTYPE_BF16) return -2;

    const int32_t cg = C / num_groups;
    const int32_t S = H * W;
    const bool vec4 = ((cg & 3) == 0) && ((C & 3) == 0)
        && ((reinterpret_cast<uintptr_t>(X) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(Out) & 7u) == 0u)
        && (!weight || (reinterpret_cast<uintptr_t>(weight) & 1u) == 0u)
        && (!bias || (reinterpret_cast<uintptr_t>(bias) & 1u) == 0u);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const dim3 grid(num_groups, B);

    if (dtype_code == DTYPE_FP16) {
        if (vec4) {
            vae_groupnorm_silu_nhwc_kernel<DTYPE_FP16, true><<<grid, 256, 0, stream>>>(
                X, weight, bias, Out, C, S, cg, apply_silu, eps);
        } else {
            vae_groupnorm_silu_nhwc_kernel<DTYPE_FP16, false><<<grid, 256, 0, stream>>>(
                X, weight, bias, Out, C, S, cg, apply_silu, eps);
        }
    } else {
        if (vec4) {
            vae_groupnorm_silu_nhwc_kernel<DTYPE_BF16, true><<<grid, 256, 0, stream>>>(
                X, weight, bias, Out, C, S, cg, apply_silu, eps);
        } else {
            vae_groupnorm_silu_nhwc_kernel<DTYPE_BF16, false><<<grid, 256, 0, stream>>>(
                X, weight, bias, Out, C, S, cg, apply_silu, eps);
        }
    }
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_vae_dupup2d_add(
    const void* Src, void* Dst,
    int32_t B, int32_t C_in, int32_t H_in, int32_t W_in, int32_t C_out,
    int32_t factor_t, int32_t factor_s, int32_t first_chunk, int32_t layout_nhwc,
    int32_t dtype_code, uint64_t stream_handle) {
    if (!Src || !Dst || B <= 0 || C_in <= 0 || H_in <= 0 || W_in <= 0 || C_out <= 0) return -1;
    if (factor_t <= 0 || factor_s <= 0) return -4;
    if (dtype_code != DTYPE_FP16 && dtype_code != DTYPE_BF16) return -2;

    // repeats = C_out * factor_t * factor_s^2 / C_in（必须整除）
    const int64_t num = int64_t(C_out) * factor_t * factor_s * factor_s;
    if ((num % C_in) != 0) return -5;
    const int32_t repeats = static_cast<int32_t>(num / C_in);
    const int32_t t_slice = first_chunk ? (factor_t - 1) : 0;
    const int32_t H_out = H_in * factor_s;
    const int32_t W_out = W_in * factor_s;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);

    if (layout_nhwc != 0) {
        const int64_t npix = int64_t(B) * H_out * W_out;
        const int gx = (C_out + 255) / 256;
        const int gy = static_cast<int>(npix < 32768 ? npix : 32768);
        const dim3 grid(gx, gy);
        if (dtype_code == DTYPE_FP16) {
            vae_dupup2d_add_nhwc_kernel<DTYPE_FP16><<<grid, 256, 0, stream>>>(
                Src, Dst, C_in, H_in, W_in, C_out, repeats, factor_t, t_slice, factor_s,
                H_out, W_out, npix);
        } else {
            vae_dupup2d_add_nhwc_kernel<DTYPE_BF16><<<grid, 256, 0, stream>>>(
                Src, Dst, C_in, H_in, W_in, C_out, repeats, factor_t, t_slice, factor_s,
                H_out, W_out, npix);
        }
    } else {
        const dim3 grid((W_out + 255) / 256, H_out, B * C_out);
        if (dtype_code == DTYPE_FP16) {
            vae_dupup2d_add_nchw_kernel<DTYPE_FP16><<<grid, 256, 0, stream>>>(
                Src, Dst, C_in, H_in, W_in, C_out, repeats, factor_t, t_slice, factor_s,
                H_out, W_out);
        } else {
            vae_dupup2d_add_nchw_kernel<DTYPE_BF16><<<grid, 256, 0, stream>>>(
                Src, Dst, C_in, H_in, W_in, C_out, repeats, factor_t, t_slice, factor_s,
                H_out, W_out);
        }
    }
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_vae_postprocess_to_nhwc_f32(
    const void* Src, float* Dst,
    int32_t B, int32_t C, int32_t H, int32_t W, int32_t in_nhwc,
    int32_t dtype_code, uint64_t stream_handle) {
    if (!Src || !Dst || B <= 0 || C <= 0 || H <= 0 || W <= 0) return -1;
    if (dtype_code != DTYPE_FP16 && dtype_code != DTYPE_BF16) return -2;

    const int32_t S = H * W;
    const int64_t total = int64_t(B) * S * C;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);

    const bool vec4 = (in_nhwc != 0) && ((C & 3) == 0)
        && ((reinterpret_cast<uintptr_t>(Src) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(Dst) & 15u) == 0u);

    if (vec4) {
        const int grid = grid_for(total / 4, 256, 4194304);
        if (dtype_code == DTYPE_FP16) {
            vae_postprocess_nhwc_f32_kernel<DTYPE_FP16, true><<<grid, 256, 0, stream>>>(Src, Dst, C, S, total);
        } else {
            vae_postprocess_nhwc_f32_kernel<DTYPE_BF16, true><<<grid, 256, 0, stream>>>(Src, Dst, C, S, total);
        }
    } else {
        const int grid = grid_for(total, 256, 4194304);
        if (dtype_code == DTYPE_FP16) {
            vae_postprocess_nhwc_f32_kernel<DTYPE_FP16, false><<<grid, 256, 0, stream>>>(Src, Dst, C, S, total);
        } else {
            vae_postprocess_nhwc_f32_kernel<DTYPE_BF16, false><<<grid, 256, 0, stream>>>(Src, Dst, C, S, total);
        }
    }
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

SM89_API int32_t sm89_vae_unpatchify_postprocess_nhwc_f32(
    const void* Src, float* Dst,
    int32_t B, int32_t C_out, int32_t H_in, int32_t W_in, int32_t patch_size,
    int32_t dtype_code, uint64_t stream_handle) {
    if (!Src || !Dst || B <= 0 || C_out <= 0 || H_in <= 0 || W_in <= 0 || patch_size <= 0) return -1;
    if (dtype_code != DTYPE_FP16 && dtype_code != DTYPE_BF16) return -2;
    const int64_t total_out = int64_t(B) * H_in * patch_size * W_in * patch_size * C_out;
    const int grid = grid_for(total_out, 256, 4194304);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (dtype_code == DTYPE_FP16) {
        vae_unpatchify_postprocess_nhwc_f32_kernel<DTYPE_FP16><<<grid, 256, 0, stream>>>(
            Src, Dst, C_out, H_in, W_in, patch_size, total_out);
    } else {
        vae_unpatchify_postprocess_nhwc_f32_kernel<DTYPE_BF16><<<grid, 256, 0, stream>>>(
            Src, Dst, C_out, H_in, W_in, patch_size, total_out);
    }
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

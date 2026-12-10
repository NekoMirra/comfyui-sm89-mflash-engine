#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace sm89_ptx {

// 数据类型标识：0=FP16, 1=BF16, 2=FP32
enum DTypeCode : int32_t {
    DTYPE_FP16 = 0,
    DTYPE_BF16 = 1,
    DTYPE_FP32 = 2,
};

// ---------------------------------------------------------------------------
// 1. 共享内存地址转换与 XOR Swizzle（16-byte / 128-bit 粒度，消除 bank conflict）
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t cvta_smem_u32(const void* ptr) {
    uint32_t addr;
    asm volatile(
        "{ .reg .u64 smem64; cvta.to.shared.u64 smem64, %1; cvt.u32.u64 %0, smem64; }\n"
        : "=r"(addr)
        : "l"(ptr));
    return addr;
}

// 按行号对 16B 块索引做 XOR 混淆，stride_16b 为每行包含的 16B 块数（2 的幂，<= 8）
template <int STRIDE_16B_LOG2>
__device__ __forceinline__ int swizzle_col_16b(int row, int col_16b) {
    constexpr int MASK = (1 << STRIDE_16B_LOG2) - 1;
    return col_16b ^ (row & MASK);
}
// 64B 行宽 (4 个 16B 块) 无 bank conflict 的 CuTe Swizzle<2,4,3> 映射
__device__ __forceinline__ int swizzle_64b(int row, int col16) {
    return col16 ^ ((row >> 1) & 3);
}

// ---------------------------------------------------------------------------
// 2. cp.async 异步全局到共享内存拷贝（绕过寄存器文件，支持流水线双缓冲）
// ---------------------------------------------------------------------------
__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    uint32_t smem_addr = cvta_smem_u32(smem_dst);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t smem_addr = cvta_smem_u32(smem_dst);
    int src_in_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_src), "r"(src_in_bytes));
}

__device__ __forceinline__ void cp_async_ca_16_pred(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t smem_addr = cvta_smem_u32(smem_dst);
    int src_in_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_src), "r"(src_in_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::);
}

// ---------------------------------------------------------------------------
// 3. ldmatrix 硬件矩阵片段加载指令
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = cvta_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = cvta_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = cvta_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = cvta_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

// ---------------------------------------------------------------------------
// 4. Ada Lovelace (sm_89) Tensor Core MMA 指令（4x / 2x 吞吐核心）
// ---------------------------------------------------------------------------

// INT8 x INT8 -> INT32 (m16n8k32, sm_89 4x 吞吐)
// A: 4x u32 (16x32 s8, row-major); B: 2x u32 (32x8 s8, col-major); C/D: 4x s32 (16x8)
__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

// FP8 E4M3 x FP8 E4M3 -> FP16 2合1 累加 (m16n8k32, sm_89 满血 4x 吞吐)
// A: 4x u32 (16x32 e4m3, row-major); B: 2x u32 (32x8 e4m3, col-major);
// C/D: 2x u32 (每个 u32 打包 2 个 fp16，构成 16x8 的 4 个 fp16 元素)
__device__ __forceinline__ void mma_m16n8k32_f16_e4m3(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1));
}

// FP8 E4M3 x FP8 E4M3 -> FP32 累加 (m16n8k32, sm_89 2x 吞吐)
__device__ __forceinline__ void mma_m16n8k32_f32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// FP16 x FP16 -> FP16 2合1 累加 (m16n8k16, sm_89 2x 吞吐)
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1));
}

// FP16 x FP16 -> FP32 累加 (m16n8k16, 1x 基准高精度)
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// BF16 x BF16 -> FP32 累加 (m16n8k16, 原生 BF16 动态范围零溢出)
__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// ---------------------------------------------------------------------------
// 5. 硬件标量/打包转换与高速数学原语 (sm_89 原生 E4M3 转换)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fast_exp2_f32(float x) {
    float res;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(res) : "f"(x));
    return res;
}

// 2 个 float -> packed 16-bit E4M3x2 (lo byte = a, hi byte = b)
// 注意 PTX cvt.rn.satfinite.e4m3x2.f32 顺序：第一源操作数放高字节，第二源操作数放低字节
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float a, float b) {
    uint16_t res;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n"
                 : "=h"(res) : "f"(b), "f"(a));
    return res;
}

// 4 个 float -> packed 32-bit E4M3x4 (byte0=f0, byte1=f1, byte2=f2, byte3=f3)
__device__ __forceinline__ uint32_t pack_4_e4m3_from_f32(float f0, float f1, float f2, float f3) {
    uint16_t lo = cvt_f32x2_to_e4m3x2(f0, f1);
    uint16_t hi = cvt_f32x2_to_e4m3x2(f2, f3);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

// 2 个 packed E4M3 (uint16_t) -> packed half2 (uint32_t)
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t v) {
    uint32_t res;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(res) : "h"(v));
    return res;
}

// 2 个 packed E4M3 (uint16_t) -> packed bf16x2 (uint32_t，数学无损)
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_bf16x2(uint16_t v) {
    uint32_t h2_u32 = cvt_e4m3x2_to_f16x2(v);
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2_u32);
    float2 f2 = __half22float2(h2);
    uint32_t bf2;
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n"
                 : "=r"(bf2) : "f"(f2.y), "f"(f2.x));
    return bf2;
}

// 将打包的 half2 (uint32_t) 累加到 2 个 FP32 累加器
__device__ __forceinline__ void accum_f16x2_to_f32(float& o0, float& o1, uint32_t packed_h2) {
    __half2 h2 = *reinterpret_cast<const __half2*>(&packed_h2);
    float2 f2 = __half22float2(h2);
    o0 += f2.x;
    o1 += f2.y;
}

// 4 个 float -> 4 个截断到 [-127, 127] 的 int8 打包进 uint32_t
__device__ __forceinline__ uint32_t pack_4_s8_from_f32(float f0, float f1, float f2, float f3) {
    int32_t i0 = max(-127, min(127, __float2int_rn(f0)));
    int32_t i1 = max(-127, min(127, __float2int_rn(f1)));
    int32_t i2 = max(-127, min(127, __float2int_rn(f2)));
    int32_t i3 = max(-127, min(127, __float2int_rn(f3)));
    return ((uint32_t)(i0 & 0xFF)) |
           (((uint32_t)(i1 & 0xFF)) << 8) |
           (((uint32_t)(i2 & 0xFF)) << 16) |
           (((uint32_t)(i3 & 0xFF)) << 24);
}

// 通用 fp16 / bf16 <-> float 读取/写回辅助
template <int DTYPE>
__device__ __forceinline__ float load_as_f32(const void* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_as_f32<DTYPE_FP16>(const void* ptr, int64_t idx) {
    return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
}

template <>
__device__ __forceinline__ float load_as_f32<DTYPE_BF16>(const void* ptr, int64_t idx) {
    return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
}

template <int DTYPE>
__device__ __forceinline__ void store_from_f32(void* ptr, int64_t idx, float val);

template <>
__device__ __forceinline__ void store_from_f32<DTYPE_FP16>(void* ptr, int64_t idx, float val) {
    reinterpret_cast<__half*>(ptr)[idx] = __float2half_rn(val);
}

template <>
__device__ __forceinline__ void store_from_f32<DTYPE_BF16>(void* ptr, int64_t idx, float val) {
    reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16_rn(val);
}

// 32-bit 打包写回 2 个相邻 fp16/bf16（单条 PTX 转换 + 32-bit 合并写，要求 ptr+idx_even 4 字节对齐）
template <int DTYPE>
__device__ __forceinline__ uint32_t pack_pair_from_f32(float v0, float v1);

template <>
__device__ __forceinline__ uint32_t pack_pair_from_f32<DTYPE_FP16>(float v0, float v1) {
    uint32_t res;
    asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(res) : "f"(v1), "f"(v0));
    return res;
}

template <>
__device__ __forceinline__ uint32_t pack_pair_from_f32<DTYPE_BF16>(float v0, float v1) {
    uint32_t res;
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(res) : "f"(v1), "f"(v0));
    return res;
}

template <int DTYPE>
__device__ __forceinline__ void store_pair_from_f32(void* ptr, int64_t idx_even, float v0, float v1) {
    uint16_t* base = reinterpret_cast<uint16_t*>(ptr) + idx_even;
    if ((reinterpret_cast<uintptr_t>(base) & 3u) == 0u) {
        *reinterpret_cast<uint32_t*>(base) = pack_pair_from_f32<DTYPE>(v0, v1);
    } else {
        store_from_f32<DTYPE>(ptr, idx_even, v0);
        store_from_f32<DTYPE>(ptr, idx_even + 1, v1);
    }
}

template <int DTYPE>
__device__ __forceinline__ float2 unpack_pair_to_f32(uint32_t packed);

template <>
__device__ __forceinline__ float2 unpack_pair_to_f32<DTYPE_FP16>(uint32_t packed) {
    return __half22float2(*reinterpret_cast<const __half2*>(&packed));
}

template <>
__device__ __forceinline__ float2 unpack_pair_to_f32<DTYPE_BF16>(uint32_t packed) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed));
}

// ---------------------------------------------------------------------------
// 6. SM89 L2 持久化缓存窗口管理（CUDA Graph 捕获安全，自动配置 20MB 持久化预算）
// ---------------------------------------------------------------------------
extern int64_t g_l2_persist_budget_bytes;
extern bool g_l2_persist_initialized;

inline int64_t& l2_persist_budget_bytes() {
    return g_l2_persist_budget_bytes;
}

inline bool& l2_persist_initialized_flag() {
    return g_l2_persist_initialized;
}

// 仅在初始化或显式调用 sm89_configure_l2_persist 时执行一次 cudaDeviceSetLimit（绝不在热路径调用）
inline void ensure_l2_persist_initialized(int32_t requested_mb = 20, bool force_reconfigure = false) {
    if (g_l2_persist_initialized && !force_reconfigure) return;
    g_l2_persist_initialized = true;
    if (requested_mb <= 0) {
        g_l2_persist_budget_bytes = 0;
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        return;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    int max_persist = 0;
    if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess || max_persist <= 0) {
        l2_persist_budget_bytes() = 0;
        return;
    }
    int64_t req = int64_t(requested_mb) * 1024 * 1024;
    int64_t target = (req < max_persist) ? req : int64_t(max_persist);
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(target)) == cudaSuccess) {
        l2_persist_budget_bytes() = target;
    }
}

struct ScopedL2Persist {
    cudaStream_t stream;
    bool active;

    ScopedL2Persist(cudaStream_t s, const void* base_ptr, int64_t num_bytes, float hit_ratio = 1.0f)
        : stream(s), active(false) {
        if (!l2_persist_initialized_flag()) {
            ensure_l2_persist_initialized(20, false);
        }
        const int64_t budget = l2_persist_budget_bytes();
        if (budget <= 0 || !base_ptr || num_bytes < 512 * 1024) return;
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
            return;
        }
        size_t win_bytes = static_cast<size_t>(num_bytes < budget ? num_bytes : budget);
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = const_cast<void*>(base_ptr);
        attr.accessPolicyWindow.num_bytes = win_bytes;
        attr.accessPolicyWindow.hitRatio = hit_ratio;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
            active = true;
        }
    }

    ~ScopedL2Persist() {
        if (!active) return;
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    }
};

// Warp 级归约辅助
__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

}  // namespace sm89_ptx

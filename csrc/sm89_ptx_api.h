#pragma once

#include <stdint.h>

#ifdef _WIN32
#define SM89_API extern "C" __declspec(dllexport)
#else
#define SM89_API extern "C" __attribute__((visibility("default")))
#endif

// 所有 C ABI 导出返回 int32_t：0 表示成功，非 0 表示错误码（由调用方检查并处理）

// ============================================================================
// 支柱一：零溢出 PTX SageAttention2++ 量化融合注意力 (INT8 QK + FP8-FP16 4x PV)
// ============================================================================
// 布局：输入 Q[B, H, Nq, D], K[B, H_kv, Nk, D], V[B, H_kv, Nk, D], Out[B, H, Nq, D]
// 要求：连续 HND 布局；D 支持 64 或 128；dtype: 0=FP16, 1=BF16；支持 Nq != Nk、任意未对齐长度、GQA (H % H_kv == 0)
// workspace 缓冲区由调用方按 sm89_sage2pp_workspace_bytes 返回的字节数分配
SM89_API int64_t sm89_sage2pp_workspace_bytes(
    int32_t B, int32_t H, int32_t H_kv, int32_t Nq, int32_t Nk, int32_t D);

// mode: 0 = INT8 QK + FP8-FP16(4x) PV 延迟FP32累加 (极速 Sage2++)
//       1 = INT8 QK + FP8-FP32(2x) PV (更高精度对照档)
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
    uint64_t stream_handle);

// 1b. 双指针分段 KV + Causal Mask 零拷贝 SageAttention2++（消除 prefix_k/v torch.cat 拷贝）
// K_pre/V_pre 在 N_pre==0 时可为 nullptr；causal_mode: 0=全注意, 1=因果掩码 (c <= r + N_pre)
// mode: bit0=pv_mode(0:FP8-FP16 4x, 1:FP8-FP32 2x), bit1=layout_nhd(0:HND, 1:NHD)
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
    uint64_t stream_handle);

// ============================================================================
// 支柱二：零溢出 PTX Tensor Core 量化线性层引擎 (INT8 W8A8 / FP8 W8A8 / FP8 W8A16)
// ============================================================================
// 1. 融合逐行动态 INT8 量化: X[M, K] (fp16/bf16) -> X_q[M, K] (int8) + X_scale[M] (fp32)
SM89_API int32_t sm89_quantize_rowwise_int8(
    const void* X,
    int8_t* X_q,
    float* X_scale,
    int32_t M,
    int32_t K,
    int32_t dtype_code,
    uint64_t stream_handle);

// 2. 零溢出 INT8 W8A8 Tensor Core GEMM (m16n8k32.s32.s8.s8.s32, 4x 吞吐)
// Y[M, N] = (X_q[M, K] @ W_q[N, K]^T) * X_scale[M, 1] * W_scale + bias
// w_scale_per_channel: 0=标量 W_scale[1], 1=逐通道 W_scale[N]
SM89_API int32_t sm89_int8_w8a8_gemm(
    const int8_t* X_q,
    const int8_t* W_q,
    const float* X_scale,
    const float* W_scale,
    const void* bias,
    void* Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t w_scale_per_channel,
    int32_t out_dtype_code,
    uint64_t stream_handle);

// 3. 融合逐行动态 FP8 E4M3 量化: X[M, K] (fp16/bf16) -> X_fp8[M, K] (uint8/e4m3) + X_scale[M] (fp32)
SM89_API int32_t sm89_quantize_rowwise_fp8(
    const void* X,
    uint8_t* X_fp8,
    float* X_scale,
    int32_t M,
    int32_t K,
    int32_t dtype_code,
    uint64_t stream_handle);

// 4. 零溢出 FP8 E4M3 W8A8 Tensor Core GEMM (m16n8k32.f32.e4m3.e4m3.f32)
// Y[M, N] = (X_fp8[M, K] @ W_fp8[N, K]^T) * X_scale[M, 1] * W_scale + bias
SM89_API int32_t sm89_fp8_w8a8_gemm(
    const uint8_t* X_fp8,
    const uint8_t* W_fp8,
    const float* X_scale,
    const float* W_scale,
    const void* bias,
    void* Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t w_scale_per_channel,
    int32_t out_dtype_code,
    uint64_t stream_handle);

// 5. 零溢出 FP8 W8A16 寄存器反量化 Tensor Core GEMM (不物化 FP16 权重副本)
// X[M, K] (fp16/bf16), W_fp8[N, K] (e4m3), W_scale[1 or N] -> Y[M, N] (fp16/bf16)
SM89_API int32_t sm89_fp8_w8a16_gemm(
    const void* X,
    const uint8_t* W_fp8,
    const float* W_scale,
    const void* bias,
    void* Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t w_scale_per_channel,
    int32_t dtype_code,
    uint64_t stream_handle);

// 6. 零FP32分配 FP8 E4M3 -> Per-Channel INT8 硬件向量化转码内核
// W_fp8[N, K] (e4m3) -> W_int8[N, K] (int8) + W_scale[N] (fp32, 已合并可选 W_fp8_scale)
SM89_API int32_t sm89_fp8_to_int8_per_channel(
    const uint8_t* W_fp8,
    int8_t* W_int8,
    float* W_scale,
    const float* W_fp8_scale,
    int32_t N,
    int32_t K,
    int32_t w_scale_per_channel,
    uint64_t stream_handle);

// 7. 一键融合 FP8权重常驻 -> 4x INT8 Tensor Core W8A8 Linear（单 C API 连续发射）
// workspace_bytes 需 >= align256(M*K) + align256(M*4) + align256(N*K) + align256(N*4)
SM89_API int32_t sm89_fp8w_int8_w8a8_linear(
    const void* X,
    const uint8_t* W_fp8,
    const float* W_fp8_scale,
    const void* bias,
    void* Y,
    void* workspace,
    int64_t workspace_bytes,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t w_scale_per_channel,
    int32_t dtype_code,
    uint64_t stream_handle);

// 8. 寄存器内 Radix-4 Regular Hadamard-256 旋转 + 逐行动态 INT8 量化
// input_act: 0=直接旋转量化 X[M, K], 1=融合 SwiGLU (X[M, 2*K] -> silu(X[:,:K])*X[:,K:] -> H256 -> INT8)
// 要求 K % 256 == 0
SM89_API int32_t sm89_quantize_rowwise_convrot256_int8(
    const void* X,
    int8_t* X_q,
    float* X_scale,
    int32_t M,
    int32_t K,
    int32_t input_act,
    int32_t dtype_code,
    uint64_t stream_handle);

// 9. 融合 AdaLN(LayerNorm * (1 + scale)) + ConvRot-256 旋转 + 逐行 INT8 量化
// X[B, N, D], scale[B, 1 or N, D] -> X_q[B*N, D] (int8) + X_scale[B*N] (fp32)，要求 D % 256 == 0
SM89_API int32_t sm89_fused_adaln_convrot256_int8(
    const void* X,
    const void* scale,
    int8_t* X_q,
    float* X_scale,
    int32_t B,
    int32_t N,
    int32_t D,
    int32_t broadcast_seq,
    float eps,
    int32_t dtype_code,
    uint64_t stream_handle);

// 10. 零溢出 INT8 W8A8 GEMM + Epilogue 融合门控残差
// Y = residual + gate * (X_q @ W_q^T * X_scale * W_scale + bias)，支持 Y == residual 原地写回
// gate_seq_len > 0 时 gate 按 [B, N] 沿序列广播 (row = m / gate_seq_len)，== 0 时 gate 为 [1, N]
SM89_API int32_t sm89_int8_w8a8_gemm_residual(
    const int8_t* X_q,
    const int8_t* W_q,
    const float* X_scale,
    const float* W_scale,
    const void* bias,
    const void* residual,
    const void* gate,
    void* Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t w_scale_per_channel,
    int32_t gate_seq_len,
    int32_t out_dtype_code,
    uint64_t stream_handle);

// ============================================================================
// 支柱三：DiT 热路径 128-bit 向量化融合算子
// ============================================================================
// 1. Fused LayerNorm (无仿射) + AdaLN Modulation: Out = LayerNorm(X, eps) * (1 + scale) + shift
// X[B, N, D], scale[B, 1 or N, D], shift[B, 1 or N, D] (shift 可为 nullptr 表示仅缩放)
SM89_API int32_t sm89_fused_adaln(
    const void* X,
    const void* scale,
    const void* shift,
    void* Out,
    int32_t B,
    int32_t N,
    int32_t D,
    int32_t broadcast_seq,
    float eps,
    int32_t dtype_code,
    uint64_t stream_handle);

// 2. Fused RMSNorm + Apply RoPE (适配 Flux / Qwen-Image / Qwen-Image-2.1 2x2 旋转表)
// X[B, N, H, D] (NHD) 或 [B, H, N, D] (HND), weight[D] (可为 nullptr), freqs[B_pe, 1 or H_pe, N, D/2, 2, 2] (fp32)
// layout_hnd: 0=NHD, 1=HND
SM89_API int32_t sm89_fused_rmsnorm_rope(
    const void* X,
    const void* weight,
    const float* freqs_cis,
    void* Out,
    int32_t B,
    int32_t H,
    int32_t N,
    int32_t D,
    int32_t layout_hnd,
    float eps,
    int32_t dtype_code,
    uint64_t stream_handle);

// 2b. 单核双路融合 Q+K RMSNorm + Apply RoPE (NHD 布局: [B, N, H, D])
SM89_API int32_t sm89_fused_qk_rmsnorm_rope(
    const void* Q,
    const void* K,
    const void* w_q,
    const void* w_k,
    const float* freqs_cis,
    void* Q_out,
    void* K_out,
    int32_t B,
    int32_t H_q,
    int32_t H_kv,
    int32_t N,
    int32_t D,
    int32_t pe_broadcast_b,
    float eps,
    int32_t dtype_code,
    uint64_t stream_handle);

// 3. Fused Gated Residual Add: Out = Y + gate * X (支持 gate 沿 seq 广播)
SM89_API int32_t sm89_fused_gated_residual(
    const void* Y,
    const void* X,
    const void* gate,
    void* Out,
    int32_t B,
    int32_t N,
    int32_t D,
    int32_t broadcast_seq,
    int32_t dtype_code,
    uint64_t stream_handle);

// 4. Fused SwiGLU: X[M, 2*H] -> Out[M, H] = silu(X[:, :H]) * X[:, H:]
SM89_API int32_t sm89_fused_swiglu(
    const void* X,
    void* Out,
    int32_t M,
    int32_t H,
    int32_t dtype_code,
    uint64_t stream_handle);

// 5. Fused SwiGLU + Rowwise INT8 动态量化：X[M, 2*H] -> X_q[M, H] (int8) + X_scale[M] (fp32)
// 彻底消除中间 BF16 激活张量往返 DRAM
SM89_API int32_t sm89_fused_swiglu_quant_int8(
    const void* X,
    int8_t* X_q,
    float* X_scale,
    int32_t M,
    int32_t H,
    int32_t dtype_code,
    uint64_t stream_handle);

// 6. Fused AdaLN + Rowwise INT8 动态量化：X[B, N, D] -> Out_q[B*N, D] (int8) + Out_scale[B*N] (fp32)
SM89_API int32_t sm89_fused_adaln_quant_int8(
    const void* X,
    const void* scale,
    const void* shift,
    int8_t* Out_q,
    float* Out_scale,
    int32_t B,
    int32_t N,
    int32_t D,
    int32_t broadcast_seq,
    float eps,
    int32_t dtype_code,
    uint64_t stream_handle);

// 7. 配置 RTX 4060 / SM89 L2 持久化缓存大小 (MB，默认 20 MB)
SM89_API int32_t sm89_configure_l2_persist(int32_t megabytes);

// ============================================================================
// 支柱四：VAE 解码热路径融合算子 (Wan2.x VAE / 通用 2D VAE)
// dtype: 0=FP16, 1=BF16；layout_nhwc: 0=NCHW, 1=NHWC；返回 0 成功
// ============================================================================
// 1. RMS_norm (+SiLU)：y = x / max(||x||_2, eps) * sqrt(C) * gamma + bias
//    gamma/bias 可选（nullptr 视为 1 / 0）；layout_nhwc=1 时 X 为 (B, H, W, C)，否则 (B, C, H, W)
SM89_API int32_t sm89_vae_rmsnorm_silu(
    const void* X,
    const void* gamma,
    const void* bias,
    void* Out,
    int32_t B,
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t layout_nhwc,
    int32_t apply_silu,
    float eps,
    int32_t dtype_code,
    uint64_t stream_handle);

// 2. GroupNorm (+SiLU) NHWC：X/Out 为 (B, H, W, C) 连续，weight/bias 可选 1D[C]
SM89_API int32_t sm89_vae_groupnorm_silu_nhwc(
    const void* X,
    const void* weight,
    const void* bias,
    void* Out,
    int32_t B,
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t num_groups,
    int32_t apply_silu,
    float eps,
    int32_t dtype_code,
    uint64_t stream_handle);

// 3. DupUp3D 单时间片空间复制 + 原地累加：Dst[b, c_out, h_out, w_out] += Src[b, c_in, h_in, w_in]
//    c_in = (((c_out*factor_t + t_slice)*factor_s + h_out%factor_s)*factor_s + w_out%factor_s) / repeats
//    t_slice = first_chunk ? (factor_t - 1) : 0，repeats = C_out*factor_t*factor_s^2 / C_in
SM89_API int32_t sm89_vae_dupup2d_add(
    const void* Src,
    void* Dst,
    int32_t B,
    int32_t C_in,
    int32_t H_in,
    int32_t W_in,
    int32_t C_out,
    int32_t factor_t,
    int32_t factor_s,
    int32_t first_chunk,
    int32_t layout_nhwc,
    int32_t dtype_code,
    uint64_t stream_handle);

// 4. VAE 后处理：输入 FP16/BF16 (in_nhwc 指定布局) -> 输出 NHWC 连续 FP32，
//    逐元素 y = clamp(x * 0.5 + 0.5, 0, 1)
SM89_API int32_t sm89_vae_postprocess_to_nhwc_f32(
    const void* Src,
    float* Dst,
    int32_t B,
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t in_nhwc,
    int32_t dtype_code,
    uint64_t stream_handle);

// 5. 融合 Unpatchify(patch_size) + 后处理 (x*0.5+0.5).clamp(0,1) -> NHWC 连续 FP32
// 输入 Src 为 NHWC (B, H_in, W_in, C_out * p * p)，输出 Dst 为 NHWC FP32 (B, H_in*p, W_in*p, C_out)
SM89_API int32_t sm89_vae_unpatchify_postprocess_nhwc_f32(
    const void* Src,
    float* Dst,
    int32_t B,
    int32_t C_out,
    int32_t H_in,
    int32_t W_in,
    int32_t patch_size,
    int32_t dtype_code,
    uint64_t stream_handle);

// 6. SM89 原生零 Workspace Tensor Core Implicit-GEMM NHWC 3x3 卷积（stride=1, pad=1）
// 支持 upsample2x=1 融合 Nearest-2x 上采样（免 4x 中间特征图读写）与可选 residual 原地/异地融合累加
SM89_API int32_t sm89_vae_conv3x3_nhwc(
    const void* X,
    const void* W_nhwc,
    const void* bias,
    const void* residual,
    void* Out,
    int32_t B,
    int32_t H_in,
    int32_t W_in,
    int32_t C_in,
    int32_t C_out,
    int32_t upsample2x,
    int32_t dtype_code,
    uint64_t stream_handle);

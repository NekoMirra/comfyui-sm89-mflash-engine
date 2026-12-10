# ComfyUI SM89 PTX + MFlashKV Engine

[![Architecture](https://img.shields.io/badge/GPU-Ada%20Lovelace%20sm__89-76b900)](https://developer.nvidia.com/cuda-gpus)
[![Spill](https://img.shields.io/badge/ptxas-0--SPILL%20Verified-brightgreen)](#4-sm89-0-spill-ptx-kernels)
[![Paper](https://img.shields.io/badge/Co--Design-MFlashKV%202612.09588-blue)](https://arxiv.org/abs/2612.09588)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

面向 **NVIDIA Ada Lovelace（SM89，如 RTX 4060 / 4070 / 4080 / 4090，重点针对 8 GB 显存笔记本跑 20 GB+ 超大 FP8 DiT 模型）** 的 ComfyUI 底层存储-计算协同加速引擎。

借鉴 **MFlashKV**（[`arXiv:2612.09588`](https://arxiv.org/abs/2612.09588), *MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving*）的存储-计算协同思想，在不降低模型权重精度（不把 FP8 权重离线替换成低精度模型）、画质目视无损的前提下，在 **RTX 4060 Laptop 8 GB** 上将 **20 GB FP8 Qwen-Image（1024×1024，4 步）** 端到端生图耗时从 **`107.65 s` 压降至 `20.30 s`（5.30× 加速，稳态 `4.89 s/步`，线上 ComfyUI HTTP 全链路 `22.43 s`）**。

> **English Summary**: A storage-compute co-design acceleration engine for ComfyUI on NVIDIA Ada Lovelace (`sm_89`) GPUs, combining a **Rust OS-bypass 4 KiB-aligned Direct NVMe + 3-tier exclusive cache scheduler** (inspired by MFlashKV, `arXiv:2612.09588`) with **0-spill hand-written SM89 PTX Tensor Core kernels**. Achieves **5.30× end-to-end speedup** (`107.65 s -> 20.30 s`, `4.89 s/step`, `22.43 s` live HTTP) for an unmodified 20 GB FP8 DiT checkpoint on an 8 GB RTX 4060 Laptop with visually lossless output, and **1.46× faster sampling** at **44.43 dB PSNR** on Qwen-Image 2.1.

---

## 1. 实测性能（RTX 4060 Laptop 8 GB / 32 GB RAM / NVMe / PyTorch 2.12+cu130）

### 1.1 20 GB FP8 Qwen-Image（1024×1024，4 步，`cfg=0.9`，`sa_solver/beta`，未降模型精度）

| 方案 | 轮次 | 采样耗时 | 单步耗时 | VAE 解码 | 端到端总耗时 | 磁盘读量 | 磁盘等待 `slice_s` | 相对基线 | 画质对比（vs 基线） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 原生 DynamicVRAM 基线（`--disable-pinned-memory`） | Run 1 | 106.77 s | 26.69 s/it | 0.88 s | **107.65 s** | 124.97 GB | 94.95 s | 1.00× | 基准 |
| **SM89 PTX + MFlashKV（独立脚本冷启）** | Run 1 | 23.62 s | 8.47 → 4.88 s | 0.64 s | **24.26 s** | 41.24 GB | 11.71 s | **4.44×** | `PSNR 22.65 dB / cos 0.9876`，目视无损 |
| **SM89 PTX + MFlashKV（独立脚本热态）** | Run 2 | **19.87 s** | **4.89–4.93 s/it** | **0.43 s** | **20.30 s** | **29.77 GB** | **9.02 s** | **5.30×** | 连续多轮 0 警告 0 OOM，`peak_alloc=1486 MB` |
| **线上 ComfyUI HTTP API（冷/热，含队列与 PNG 写盘）** | Run 1 / 2 | — | — | — | **36.64 s / 22.43 s** | — | — | **4.80×** | MFlashKV 命中率 **95.1%**（DiT 内 99.6%+），预取有效率 **99.96%** |

### 1.2 Qwen-Image-2.1 BF16 + LoRA + 4.1 GB KVCache（13.25 GB BF16，25 步 `euler/simple`，零量化比特级无损）

| 方案 | 轮次 | 采样耗时 | 单步耗时 | 端到端总耗时 | 磁盘读量 | 相对基线 | 精度验证（vs 修复上游双重 LoRA 后的真值） |
|---|---:|---:|---:|---:|---:|---:|---|
| 原生 DynamicVRAM + 旧引擎 | Run 1 | 178.73 s | 6.55 s/it | **207.05 s** | 312.7 GB | 1.00× | 基准（且 8 GB 显存触发 ComfyUI 第 0 步双重 LoRA Bug） |
| **SM89 纯 BF16 一次性 LoRA 烘焙缓存（冷启）** | Run 1 | **52.56–57.95 s** | **1.84–2.04 s/it** | **63.10–69.17 s** | **23.1 GB** | 采样 **3.40×** | **`rel_err = 0.00000000` / `max_diff = 0.00000000`** |
| **SM89 纯 BF16 一次性 LoRA 烘焙缓存（热态）** | Run 2 | **52.11–55.13 s** | **2.00–2.11 s/it** | **52.92–56.09 s** | **0 GB** | 端到端 **3.91×** | 全 32 块 × Step 0/1 严格比特级一致，`peak=2680–2751 MB` |

### 1.3 Qwen-Image-2.1（6.9 GB INT8 ConvRot，1024×1024，4 步，`euler/simple`）

| 方案 | 轮次 | 采样耗时 | 单步耗时 | VAE 解码 | 端到端总耗时 | 相对基线 | 画质对比（vs 基线） |
|---|---:|---:|---:|---:|---:|---:|---|
| 原生基线 | Run 1 / 2 | 33.97 s / 33.08 s | 8.49 / 8.27 s/it | 7.16 s / 5.99 s | **41.14 s / 39.07 s** | 1.00× | 基准 |
| **SM89 PTX + MFlashKV** | Run 1 / 2 | **23.33 s / 24.04 s** | **5.83 / 6.01 s/it** | 6.63 s / 6.20 s | **29.96 s / 30.24 s** | 采样 **1.46×** | **`PSNR 44.43 dB / MAE 1.09/255 / cos 0.9980`** |

> 同一套默认环境变量自动适配两类模型：`V_max <= 128` 离群门控自动在 `Qwen-Image-2.1` 全量启用 Per-Token-K Sage2++（`256/256` 命中），而在高 `V` 离群的 4 步蒸馏 FP8 模型上自动回退 cuDNN Flash 避免精度漂移。

### 1.4 单算子微基准（RTX 4060 Laptop SM89）

| 算子 / 路径 | 典型形状 | 基线 | SM89 PTX / Rust | 加速比 | 精度 |
|---|---|---:|---:|---:|---|
| FP8→INT8 4× Tensor Core GEMM | `8192 × 3072 × 12288` | 20.61 ms (cuBLAS BF16) | **6.53 ms** | **3.15×** | `cos = 0.99992` |
| FP8→INT8 4× Tensor Core GEMM | `8192 × 3072 × 3072` | 5.63 ms (cuBLAS BF16) | **1.85 ms** | **3.05×** | `cos = 0.99992` |
| FP8 W8A8 2× Tensor Core GEMM | `8192 × 3072 × 12288` | 20.61 ms (cuBLAS BF16) | **10.93 ms** | **1.89×** | `rel_rmse = 0.026` |
| Per-Token-K SageAttention2++ | `B=1, H=24, N=4120, D=128` | 11.17 ms (PyTorch SDPA) | **4.54 ms** | **2.46×** | `cos = 0.9994` |
| Fused RMSNorm + RoPE (NHD) | `1 × 4096 × 24 × 128` | 1.307 ms | **0.247 ms** | **5.29×** | BF16 等价 |
| Fused 2-Pass AdaLN | `1 × 4096 × 3072` | 0.449 ms | **0.223 ms** | **2.01×** | 两遍方差无相消 |
| MFlashKV Direct NVMe → GPU | 2-Block Lookahead (8 线程) | 1.31 GB/s (aimdo) | **3.13 GB/s** | **2.39×** | 20/20 字节精确 |

---

## 2. 架构设计（MFlashKV 存储-计算协同）

```mermaid
flowchart LR
    subgraph Storage["Tier-3: Rust MFlashKV Direct NVMe (mflash_io.rs)"]
        NVMe["NVMe SSD (.safetensors)<br/>8x Win32 FILE_FLAG_NO_BUFFERING<br/>4 KiB Aligned / 2 MiB Stripes"]
        Ring["1024 MiB CUDA-Pinned Cyclic Ring<br/>cudaEventRecord Async H2D Reclaim"]
        NVMe -->|"3.13 GB/s<br/>2-Block Lookahead"| Ring
    end

    subgraph HostRAM["Tier-2: Exclusive Static Pinned RAM (direct_io.py)"]
        Pin["Auto-Capped Tier-2 Pin Pool<br/>No Belady Thrashing / No evict_active<br/>Cross-Model Idle Pin Reclaim (CLIP)"]
    end

    subgraph GPU["Tier-1: RTX 4060 SM89 GPU"]
        VRAM["Exclusive Tier-1 VBAR (~4.6 GiB)<br/>Blocks 0..13 Permanently Resident"]
        Cast["Streaming Cast Buffer (~40 MiB)<br/>Blocks 14..59 Zero VBAR Eviction"]
        PTX["0-Spill SM89 PTX Kernels<br/>4x INT8 GEMM | Per-Token-K Sage2++<br/>2-Pass AdaLN | RMSNorm+RoPE | WanVAE"]
        VRAM --> PTX
        Cast --> PTX
    end

    Ring -->|"Only Disk-Miss Blocks"| Cast
    Pin -->|"Async PCIe H2D"| Cast
```

### 四大核心支柱

1. **OS-Bypass 4 KiB 对齐多线程直读 + 有界 Pinned 环（`rust_runtime/src/mflash_io.rs`）**
   - 绕过 Windows OS Page Cache 与单线程文件读，8 线程 Win32 `FILE_FLAG_NO_BUFFERING` 按 2 MiB 条带并行直读进 1024 MiB CUDA-Pinned 环缓冲；H2D 拷贝使用 `cudaEventRecord` 异步标记，零主线程 `cudaStreamSynchronize` 阻塞。
2. **排他三级缓存规划（`python/direct_io.py`）**
   - **Tier-1 VRAM 排他锁区**：对远超显存的大模型（`vbar.max_size > 1.15×VRAM`）仅允许前 ~4.6 GiB 进入 VBAR，后段走 `cast_buffer`，根治 60 层顺序遍历引发的 100% Belady VRAM 驱逐。
   - **Tier-2 Pinned RAM 静态锁仓**：不重复钉住 Tier-1 已驻留块；按可用物理内存自适应封顶（留 `>= 5 GiB` 系统余量，杜绝 WDDM `result=2` OOM）；跨模型自动回收同轮闲置模型（如编码结束的 7B CLIP）钉住页；封死 `evict_active=True` 与 `_steal_pin`（消除单步 5–6.5 s 的 `cudaHostUnregister/Register` 抖动），并门控 `hostbuf.size` 防止跨轮 `hostbuf_grow`。
   - **Tier-3 2-Block Lookahead**：跳过 Tier-1/Tier-2 块，仅对真实磁盘缺页块提交异步 `IoBatch`。
3. **无损变长 CFG 批处理（`python/comfyui_bridge.py`）**
   - 自动将 `QwenImage` 变长 `pos`/`neg` 条件对齐打包为单次 `B=2` 前向（整网权重读取减半），注意力层按各自有效 token 长度拆分执行无掩码 FlashAttention，保持数值零损。
4. **纯 BF16+LoRA 一次性烘焙缓存与双缓冲异步流水线（`python/q21_bf16_cache.py`）**
   - 针对 13.25 GB BF16 `Qwen-Image-2.1` + 多 LoRA + 4.1 GB 可写 `KVCacheModel` 工作流：第 0 步一次性合并全部 LoRA 到连续纯 BF16 块（默认 `SM89_PTX_BF16_GEMM_MODE=bf16`，零量化、比特级无损），存入可分页宿主内存（`SM89_PTX_BF16_PIN_GB=0`，零 WDDM 锁页 OOM 压力），由双 `416 MiB` 锁页中转缓冲 + 后台线程 + 独立 H2D 流全重叠推入显存；严格按权重/LoRA 补丁指纹失效，且自动保护 `comfy_writable` `KVCacheModel` 不被踢出显存/内存。
5. **SM89 0-Spill 裸 PTX 内核（`csrc/`）**
   - 所有内核经 `ptxas -v` 验证 **`0 bytes spill stores, 0 bytes spill loads`**。
   - `ptx_gemm.cu`：`mma.sync.aligned.m16n8k32` 4× INT8 / 2× FP8 Tensor Core + ConvRot-256 Hadamard 融合 + L2 Persistence Window。
   - `ptx_sage2pp_attn.cu`：Smooth-Q/K + Per-Token `K_scale` + Split-KV 零拷贝 + 自动 `V_max` 离群门控。
   - `ptx_dit_fused.cu`：寄存器两遍方差 `fused_adaln`、零转置 NHD `fused_rmsnorm_rope`、`fused_gated_residual`、`fused_swiglu`。
   - `ptx_vae_conv.cu` / `ptx_vae_fused.cu`：WanVAE NHWC 隐式 GEMM 3×3 卷积与 RMSNorm+SiLU 融合。

---

## 3. 安装与使用

### 方式 A：直接作为 ComfyUI Custom Node 安装（推荐）

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/NekoMirra/comfyui-sm89-mflash-engine.git
```

1. **下载预编译 DLL**（Windows x64 + CUDA 13.0 / SM89）：从本仓库 [Releases](https://github.com/NekoMirra/comfyui-sm89-mflash-engine/releases) 下载 `sm89_ptx_ops.dll` 和 `sm89_rust_runtime.dll`，放到 `ComfyUI/custom_nodes/comfyui-sm89-mflash-engine/` 根目录。
2. **或自行从源码编译**（需要 CUDA Toolkit 12.4+/13.0、VS2022 C++ Build Tools、Rust `cargo`）：
   ```bash
   python build.py
   ```
   编译脚本会自动检查所有内核的 `ptxas` 寄存器溢出并输出 `0-SPILL` 审查报告。
3. **启动 ComfyUI**：参考 [`scripts/run_nvidia_gpu_optimized.bat`](scripts/run_nvidia_gpu_optimized.bat)（关键参数为 `--disable-fast-disk --disable-comfy-compiler --reserve-vram 0.5 --fast fp16_accumulation`，**不要加 `--disable-pinned-memory` 或 `--high-ram`**）。
4. **查看运行时统计**：启动后访问 `GET http://127.0.0.1:8188/sm89/stats` 或在工作流中拖入 `SM89 PTX + MFlashKV Engine Stats` 节点。

---

## 4. 关键环境变量

| 变量 | 默认值 | 说明 |
|---|---:|---|
| `SM89_PTX_ENGINE` | `1` | 总开关（设为 `0` 完整回退原生 ComfyUI） |
| `SM89_MFLASH_IO` | `1` | 启用 Rust Direct NVMe + 2-Block Lookahead + 三级排他缓存 |
| `SM89_MFLASH_POOL_MB` | `1024` | MFlashKV CUDA-Pinned 环形池大小（MiB） |
| `SM89_MFLASH_WORKERS` | `8` | Direct NVMe 并行读线程数 |
| `SM89_MFLASH_EXCL_TIER` | `1` | 启用 Tier-1 VRAM 排他锁区（防 Belady 驱逐） |
| `SM89_MFLASH_TIER1_VRAM_GB` | `auto` | Tier-1 VRAM 锁区上限（`auto` 留 3.4 GiB 激活余量） |
| `SM89_MFLASH_PIN_CAP_GB` | `auto` | Tier-2 Pinned RAM 上限（`auto` 留 >=5 GiB 系统内存防 WDDM OOM） |
| `SM89_PTX_CFG_BATCH` | `1` | 无损变长 CFG 批处理（权重读量减半） |
| `SM89_PTX_BF16_INT8_CACHE` | `1` | 启用 Qwen-Image-2.1 BF16+LoRA 一次性烘焙缓存 + 异步双缓冲流水线 |
| `SM89_PTX_BF16_GEMM_MODE` | `bf16` | 烘焙精度：`bf16`（默认纯 BF16 比特级无损）/ `w8a16`（半内存）/ `w8a8` |
| `SM89_PTX_BF16_CACHE_GB` | `14.5` | 烘焙宿主缓存上限（GiB，纯 BF16 32 块需 13.0 GiB） |
| `SM89_PTX_BF16_PIN_GB` | `0` | 烘焙块直接锁页上限（默认 `0` 全走可分页+双锁页中转，杜绝 WDDM OOM） |
| `SM89_PTX_FP8_MODE` | `int8` | FP8 权重在线计算模式：`int8`（4× 最快）/ `fp8`（2×）/ `w8a16` / `off` |
| `SM89_PTX_DIT_FUSED` | `1` | DiT 融合算子（2-Pass AdaLN / NHD RMSNorm+RoPE / Gated Residual） |
| `SM89_PTX_ATTN_MODE` | `1` | Sage2++ PV 累加模式：`1`（FP32 高精度）/ `0`（FP16 高速） |
| `SM89_PTX_ATTN_MAX_V` | `128` | Sage2++ `V_max` 离群自动回退阈值（保护高离群 4 步蒸馏模型） |

---

## 5. 参考与致谢

- **MFlashKV**: *MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving* ([`arXiv:2612.09588`](https://arxiv.org/abs/2612.09588))
- **SageAttention2++**: Per-thread / per-token INT8 QK + FP8 PV Tensor Core attention
- **ComfyUI** & **comfy-aimdo** DynamicVRAM VBAR architecture

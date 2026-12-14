# ComfyUI SM89 PTX + MFlashKV Engine

A storage–compute co-design acceleration engine for ComfyUI on **NVIDIA Ada Lovelace (SM89 — e.g. RTX 4060 / 4070 / 4080 / 4090, with a focus on running 20 GB+ FP8 DiT models on 8 GB laptop GPUs)**.

Inspired by the storage–compute co-design of **MFlashKV** (`arXiv:2612.09588`, *MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving*), it cuts end-to-end generation of a **20 GB FP8 Qwen-Image (1024×1024, 4 steps)** on an **RTX 4060 Laptop 8 GB** from **`107.65 s` to `20.30 s` (5.30× speedup, `4.89 s/step` steady state, `22.43 s` over the live ComfyUI HTTP path)** — without replacing the FP8 checkpoint with a lower-precision model. The FP8 path is lossy but visually close (PSNR 22.65 dB / cos 0.9876 vs. baseline, reported as measured); bit-exact lossless output applies to the BF16 baking path below (`rel_err = 0`).

> **Requirements up front**: prebuilt DLLs target Windows x64 + CUDA 13.0 + SM89 only; other environments need a source build. Do **not** launch ComfyUI with `--disable-pinned-memory` or `--high-ram`.

---

## 1. Measured performance (RTX 4060 Laptop 8 GB / 32 GB RAM / NVMe / PyTorch 2.12+cu130)

### 1.1 20 GB FP8 Qwen-Image (1024×1024, 4 steps, `cfg=0.9`, `sa_solver/beta`, checkpoint precision unchanged)

| Setup | Run | Sampling | Per step | VAE decode | End-to-end | Disk read | Disk wait `slice_s` | vs. baseline | Quality vs. baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stock DynamicVRAM baseline (`--disable-pinned-memory`) | Run 1 | 106.77 s | 26.69 s/it | 0.88 s | **107.65 s** | 124.97 GB | 94.95 s | 1.00× | reference |
| **SM89 PTX + MFlashKV (standalone script, cold)** | Run 1 | 23.62 s | 8.47 → 4.88 s | 0.64 s | **24.26 s** | 41.24 GB | 11.71 s | **4.44×** | `PSNR 22.65 dB / cos 0.9876`, visually close |
| **SM89 PTX + MFlashKV (standalone script, warm)** | Run 2 | **19.87 s** | **4.89–4.93 s/it** | **0.43 s** | **20.30 s** | **29.77 GB** | **9.02 s** | **5.30×** | repeated runs, 0 warnings / 0 OOM, `peak_alloc=1486 MB` |
| **Live ComfyUI HTTP API (cold / warm, incl. queue + PNG write)** | Run 1 / 2 | — | — | — | **36.64 s / 22.43 s** | — | — | **4.80×** | MFlashKV hit rate **95.1%** (99.6%+ inside the DiT), prefetch effectiveness **99.96%** |

### 1.2 Qwen-Image-2.1 BF16 + LoRA + 4.1 GB KVCache (13.25 GB BF16, 25 steps `euler/simple`, zero quantization, bit-exact)

| Setup | Run | Sampling | Per step | End-to-end | Disk read | vs. baseline | Precision check (vs. ground truth after fixing the upstream double-LoRA bug) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Stock DynamicVRAM + old engine | Run 1 | 178.73 s | 6.55 s/it | **207.05 s** | 312.7 GB | 1.00× | reference (8 GB VRAM also triggers ComfyUI's step-0 double-LoRA bug) |
| **Pure-BF16 one-shot LoRA baking cache (cold)** | Run 1 | **52.56–57.95 s** | **1.84–2.04 s/it** | **63.10–69.17 s** | 23.1 GB | sampling **3.40×** | **`rel_err = 0.00000000` / `max_diff = 0.00000000`** |
| **Pure-BF16 one-shot LoRA baking cache (warm)** | Run 2 | **52.11–55.13 s** | **2.00–2.11 s/it** | **52.92–56.09 s** | 0 GB | end-to-end **3.91×** | all 32 blocks × Step 0/1 strictly bit-identical, `peak=2680–2751 MB` |

### 1.3 Qwen-Image-2.1 (6.9 GB INT8 ConvRot, 1024×1024, 4 steps, `euler/simple`)

| Setup | Run | Sampling | Per step | VAE decode | End-to-end | vs. baseline | Quality vs. baseline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Stock baseline | Run 1 / 2 | 33.97 s / 33.08 s | 8.49 / 8.27 s/it | 7.16 s / 5.99 s | **41.14 s / 39.07 s** | 1.00× | reference |
| **SM89 PTX + MFlashKV** | Run 1 / 2 | **23.33 s / 24.04 s** | **5.83 / 6.01 s/it** | 6.63 s / 6.20 s | **29.96 s / 30.24 s** | sampling **1.46×** | **`PSNR 44.43 dB / MAE 1.09/255 / cos 0.9980`** |

> One default env configuration adapts to both model families: the `V_max <= 128` outlier gate enables per-token-K Sage2++ across all of `Qwen-Image-2.1` (256/256 hits), and falls back to cuDNN Flash on the high-`V`-outlier 4-step distilled FP8 model to avoid precision drift.

### 1.4 Single-kernel microbenchmarks (RTX 4060 Laptop SM89)

| Kernel / path | Typical shape | Baseline | SM89 PTX / Rust | Speedup | Precision |
| --- | --- | --- | --- | --- | --- |
| FP8→INT8 4× Tensor Core GEMM | `8192 × 3072 × 12288` | 20.61 ms (cuBLAS BF16) | **6.53 ms** | **3.15×** | `cos = 0.99992` |
| FP8→INT8 4× Tensor Core GEMM | `8192 × 3072 × 3072` | 5.63 ms (cuBLAS BF16) | **1.85 ms** | **3.05×** | `cos = 0.99992` |
| FP8 W8A8 2× Tensor Core GEMM | `8192 × 3072 × 12288` | 20.61 ms (cuBLAS BF16) | **10.93 ms** | **1.89×** | `rel_rmse = 0.026` |
| Per-Token-K SageAttention2++ | `B=1, H=24, N=4120, D=128` | 11.17 ms (PyTorch SDPA) | **4.54 ms** | **2.46×** | `cos = 0.9994` |
| Fused RMSNorm + RoPE (NHD) | `1 × 4096 × 24 × 128` | 1.307 ms | **0.247 ms** | **5.29×** | BF16-equivalent |
| Fused 2-Pass AdaLN | `1 × 4096 × 3072` | 0.449 ms | **0.223 ms** | **2.01×** | two-pass variance, no cancellation |
| MFlashKV Direct NVMe → GPU | 2-block lookahead (8 threads) | 1.31 GB/s (aimdo) | **3.13 GB/s** | **2.39×** | 20/20 byte-exact |

---

## 2. Architecture (MFlashKV storage–compute co-design)

### Five core pillars

1. **OS-bypass 4 KiB-aligned multi-threaded direct reads + bounded pinned ring (`rust_runtime/src/mflash_io.rs`)**
   - Bypasses the Windows OS page cache and single-threaded file reads: 8 threads issue Win32 `FILE_FLAG_NO_BUFFERING` reads in 2 MiB stripes straight into a 1024 MiB CUDA-pinned ring buffer; H2D copies are marked asynchronously with `cudaEventRecord`, with zero blocking `cudaStreamSynchronize` on the main thread.

2. **Exclusive 3-tier cache planning (`python/direct_io.py`)**
   - **Tier-1 VRAM exclusive lock region**: for models far larger than VRAM (`vbar.max_size > 1.15×VRAM`), only the first ~4.6 GiB may enter the VBAR; later blocks go through `cast_buffer`, eliminating the 100% Belady VRAM eviction caused by sequential traversal of 60 layers.
   - **Tier-2 pinned-RAM static lock-up**: never re-pins blocks already resident in Tier-1; auto-capped by available physical memory (keeps `>= 5 GiB` of system headroom, preventing WDDM `result=2` OOM); cross-model reclaim of idle pinned pages from the same round (e.g. a 7B CLIP after encoding); `evict_active=True` and `_steal_pin` are sealed off (removing 5–6.5 s/step of `cudaHostUnregister/Register` jitter), and `hostbuf.size` is gated against cross-round `hostbuf_grow`.
   - **Tier-3 2-block lookahead**: skips Tier-1/Tier-2 blocks and submits async `IoBatch` reads only for true disk-miss blocks.

3. **Lossless variable-length CFG batching (`python/comfyui_bridge.py`)**
   - Aligns QwenImage's variable-length `pos`/`neg` conditioning into a single `B=2` forward pass (halving full-network weight reads), then splits attention by each side's valid token length for unmasked FlashAttention, keeping numerics exact.

4. **Pure-BF16 + LoRA one-shot baking cache with double-buffered async pipeline (`python/q21_bf16_cache.py`)**
   - For 13.25 GB BF16 `Qwen-Image-2.1` + multiple LoRAs + 4.1 GB writable `KVCacheModel` workflows: at step 0, all LoRAs are merged once into contiguous pure-BF16 blocks (default `SM89_PTX_BF16_GEMM_MODE=bf16`, zero quantization, bit-exact), stored in pageable host memory (`SM89_PTX_BF16_PIN_GB=0`, zero WDDM pinned-page OOM pressure), and streamed into VRAM fully overlapped via two `416 MiB` pinned staging buffers, a background thread, and a dedicated H2D stream; invalidation is strictly by weight/LoRA-patch fingerprint, and the `comfy_writable` `KVCacheModel` is protected from eviction.

5. **SM89 0-spill bare PTX kernels (`csrc/`)**
   - Every kernel is verified with `ptxas -v` at **`0 bytes spill stores, 0 bytes spill loads`**.
   - `ptx_gemm.cu`: `mma.sync.aligned.m16n8k32` 4× INT8 / 2× FP8 Tensor Core + ConvRot-256 Hadamard fusion + L2 persistence window.
   - `ptx_sage2pp_attn.cu`: Smooth-Q/K + per-token `K_scale` + Split-KV zero-copy + automatic `V_max` outlier gating.
   - `ptx_dit_fused.cu`: register two-pass-variance `fused_adaln`, zero-transpose NHD `fused_rmsnorm_rope`, `fused_gated_residual`, `fused_swiglu`.
   - `ptx_vae_conv.cu` / `ptx_vae_fused.cu`: WanVAE NHWC implicit-GEMM 3×3 convolution and RMSNorm+SiLU fusion.

---

## 3. Installation and usage

### Option A: install directly as a ComfyUI custom node (recommended)

```
cd ComfyUI/custom_nodes
git clone https://github.com/NekoMirra/comfyui-sm89-mflash-engine.git
```

1. **Download the prebuilt DLLs** (Windows x64 + CUDA 13.0 / SM89): get `sm89_ptx_ops.dll` and `sm89_rust_runtime.dll` from this repo's Releases and place them in the root of `ComfyUI/custom_nodes/comfyui-sm89-mflash-engine/`.
2. **Or build from source** (needs CUDA Toolkit 12.4+/13.0, VS2022 C++ Build Tools, and Rust `cargo`):
   ```
   python build.py
   ```
   The build script checks every kernel's `ptxas` register spills and prints a `0-SPILL` audit report.
3. **Launch ComfyUI**: see `scripts/run_nvidia_gpu_optimized.bat` (key flags: `--disable-fast-disk --disable-comfy-compiler --reserve-vram 0.5 --fast fp16_accumulation`; **do not add `--disable-pinned-memory` or `--high-ram`**).
4. **Runtime stats**: after launch, visit `GET http://127.0.0.1:8188/sm89/stats` or drop the `SM89 PTX + MFlashKV Engine Stats` node into a workflow.

---

## 4. Key environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `SM89_PTX_ENGINE` | `1` | Master switch (`0` falls back fully to stock ComfyUI) |
| `SM89_MFLASH_IO` | `1` | Enable Rust Direct NVMe + 2-block lookahead + exclusive 3-tier cache |
| `SM89_MFLASH_POOL_MB` | `1024` | MFlashKV CUDA-pinned ring pool size (MiB) |
| `SM89_MFLASH_WORKERS` | `8` | Direct NVMe parallel reader threads |
| `SM89_MFLASH_EXCL_TIER` | `1` | Enable the Tier-1 VRAM exclusive lock region (anti-Belady eviction) |
| `SM89_MFLASH_TIER1_VRAM_GB` | `auto` | Tier-1 VRAM lock-region cap (`auto` keeps 3.4 GiB of activation headroom) |
| `SM89_MFLASH_PIN_CAP_GB` | `auto` | Tier-2 pinned-RAM cap (`auto` keeps >=5 GiB of system memory to avoid WDDM OOM) |
| `SM89_PTX_CFG_BATCH` | `1` | Lossless variable-length CFG batching (halves weight reads) |
| `SM89_PTX_BF16_INT8_CACHE` | `1` | Enable the Qwen-Image-2.1 BF16+LoRA one-shot baking cache + async double-buffer pipeline |
| `SM89_PTX_BF16_GEMM_MODE` | `bf16` | Baking precision: `bf16` (default, pure BF16 bit-exact) / `w8a16` (half memory) / `w8a8` |
| `SM89_PTX_BF16_CACHE_GB` | `14.5` | Baking host-cache cap (GiB; pure-BF16 32 blocks need 13.0 GiB) |
| `SM89_PTX_BF16_PIN_GB` | `0` | Direct pinned-page cap for baked blocks (default `0`: all pageable + double pinned staging, no WDDM OOM) |
| `SM89_PTX_FP8_MODE` | `int8` | Online FP8-weight compute mode: `int8` (4×, fastest) / `fp8` (2×) / `w8a16` / `off` |
| `SM89_PTX_DIT_FUSED` | `1` | DiT fused kernels (2-pass AdaLN / NHD RMSNorm+RoPE / gated residual) |
| `SM89_PTX_ATTN_MODE` | `1` | Sage2++ PV accumulation mode: `1` (FP32, high precision) / `0` (FP16, faster) |
| `SM89_PTX_ATTN_MAX_V` | `128` | Sage2++ `V_max` outlier auto-fallback threshold (protects high-outlier 4-step distilled models) |

---

## 5. References and acknowledgements

- **MFlashKV**: *MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving* (`arXiv:2612.09588`)
- **SageAttention2++**: per-thread / per-token INT8 QK + FP8 PV Tensor Core attention
- **ComfyUI** & **comfy-aimdo** DynamicVRAM VBAR architecture

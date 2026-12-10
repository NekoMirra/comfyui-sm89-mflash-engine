@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set MIMALLOC_PURGE_DELAY=0

:: === SM89 PTX + MFlashKV Engine ===
set SM89_PTX_ENGINE=1
set SM89_MFLASH_IO=1
set SM89_MFLASH_POOL_MB=1024
set SM89_MFLASH_WORKERS=8
set SM89_MFLASH_LOOKAHEAD=2
set SM89_MFLASH_EXCL_TIER=1
set SM89_MFLASH_TIER1_VRAM_GB=auto
set SM89_MFLASH_PIN_CAP_GB=auto
set SM89_PTX_CFG_BATCH=1
set SM89_PTX_FP8_MODE=int8
set SM89_PTX_CONVROT=1
set SM89_PTX_DIT_FUSED=1
set SM89_PTX_ATTN_MODE=1
set SM89_PTX_ATTN_MIN_SEQ=256
set SM89_PTX_ATTN_MAX_V=128
set SM89_PTX_VAE_FAST=1
set SM89_PTX_VAE_CONV3X3=1
set SM89_PTX_BLOCK_PREFETCH=0
set SM89_PTX_PREFETCH_LOOKAHEAD=0
set SM89_PTX_CUDA_GRAPH=0
set SM89_PTX_L2_PERSIST_MB=20

.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --disable-auto-launch --listen 0.0.0.0 --port 8188 ^
  --fast fp16_accumulation ^
  --use-pytorch-cross-attention --disable-comfy-compiler --disable-fast-disk ^
  --reserve-vram 0.5 ^
  %*
if not "%SM89_NO_PAUSE%"=="1" pause

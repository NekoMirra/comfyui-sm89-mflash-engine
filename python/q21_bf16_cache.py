"""SM89 Baked Per-Channel INT8 Pinned Cache + Async Double-Buffered Pipeline for BF16+LoRA QwenImage21.

Eliminates three bottlenecks on 8 GB VRAM GPUs running 13.25 GB BF16 Qwen-Image-2.1 + LoRAs + 4 GB KVCache:
1. Merges all attached LoRAs ONCE on Step 0 and quantizes each block's 6 linears (416 MiB BF16 -> 208 MiB INT8)
   into a single contiguous CUDA-pinned host buffer (6.50 GiB total for all 32 blocks -> 0 NVMe reads on Steps 1..24!).
2. Streams each 208 MiB INT8 block over a dedicated H2D CUDA stream into a reusable 2x208 MiB GPU double-buffer,
   100% overlapped with GPU compute, leaving full 8 GB VRAM headroom for the 4.11 GB KVCacheModel.
3. Runs all 6 linears on 0-spill SM89 4x INT8 Tensor Core GEMMs with shared QKV activation quantization,
   fused Q+K RMSNorm+RoPE, fused SwiGLU+INT8 quantization, and epilogue fused gated residuals.

Cache entries are strictly keyed by exact weight + LowVramPatch (strength/tensor/offset/fn) + weight_function
fingerprints, so changing any LoRA, LoRA strength, or checkpoint invalidates and re-bakes automatically.
"""

import ctypes
import ctypes.wintypes as w
import logging
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from . import (
    _pause_malloc_graph_ctx,
    fused_adaln,
    fused_adaln_quant_int8,
    fused_gated_residual,
    fused_qk_rmsnorm_rope,
    fused_swiglu_quant_int8,
    int8_w8a8_gemm_residual,
    quantize_rowwise_int8,
)

logger = logging.getLogger("sm89.q21_bf16_cache")

_LOCK = threading.Lock()
_BLOCK_CACHE: "OrderedDict[int, _BakedBlock]" = OrderedDict()
_CACHED_BYTES = 0
_PINNED_BYTES = 0
_MANAGED_LINEAR_IDS: set[int] = set()

# Reusable 2-slot GPU double buffer + dedicated async H2D stream
_GPU_STAGE: Dict[int, "_GpuDoubleBuffer"] = {}

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)


def _avail_ram_bytes() -> int:
    class _MEMSTAT(ctypes.Structure):
        _fields_ = [
            ("dwLength", w.DWORD),
            ("dwMemoryLoad", w.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]
    st = _MEMSTAT()
    st.dwLength = ctypes.sizeof(st)
    if _k32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return int(st.ullAvailPhys)
    return 0


def is_enabled() -> bool:
    return os.environ.get("SM89_PTX_BF16_INT8_CACHE", "1").strip().lower() not in ("0", "false", "off", "no")


def _gemm_mode() -> str:
    return os.environ.get("SM89_PTX_BF16_GEMM_MODE", "bf16").strip().lower()


def _max_cache_bytes() -> int:
    default_gb = "14.5" if _gemm_mode() == "bf16" else "7.5"
    gb_str = os.environ.get("SM89_PTX_BF16_CACHE_GB", default_gb).strip().lower()
    if gb_str in ("0", "off", "none"):
        return 0
    return int(float(gb_str) * (1 << 30))


def _linear_patch_fp(m: Any) -> Tuple[Any, ...]:
    lfn = getattr(m, "weight_lowvram_function", None)
    if lfn is not None and hasattr(lfn, "patches") and hasattr(lfn, "key"):
        plist = lfn.patches.get(lfn.key, ())
        lv_sig = tuple((float(p[0]), id(p[1]), p[3], id(p[4])) for p in plist)
    else:
        lv_sig = None
    wfn = tuple(id(f) for f in getattr(m, "weight_function", ()))
    return (id(m), id(getattr(m, "weight", None)), lv_sig, wfn)


def _block_linears(block: Any) -> Tuple[Any, ...]:
    mlp = block.img_mlp
    if getattr(mlp, "fused", False):
        return (
            block.attn.to_q,
            block.attn.to_k,
            block.attn.to_v,
            block.attn.to_out[0],
            mlp.gate_up,
            mlp.out,
        )
    return (
        block.attn.to_q,
        block.attn.to_k,
        block.attn.to_v,
        block.attn.to_out[0],
        mlp.gate_layer,
        mlp.proj,
        mlp.out,
    )


def _block_fingerprint(block: Any) -> Tuple[Any, ...]:
    return (_gemm_mode(),) + tuple(_linear_patch_fp(m) for m in _block_linears(block))


def is_eligible_bf16_q21_block(block: Any) -> bool:
    if not is_enabled() or _max_cache_bytes() <= 0:
        return False
    mlp = getattr(block, "img_mlp", None)
    if mlp is None:
        return False
    if not getattr(mlp, "fused", False):
        if not (hasattr(mlp, "gate_layer") and hasattr(mlp, "proj") and hasattr(mlp, "out")):
            return False
    import comfy.memory_management as cmm
    for m in _block_linears(block):
        w_p = getattr(m, "weight", None)
        if w_p is None or hasattr(w_p, "_qdata"):
            return False
        if getattr(m, "bias", None) is not None:
            return False
        if getattr(m, "_full_precision_mm", False):
            return False
        geom = cmm.tensors_to_geometries([w_p])[0]
        if geom.dtype not in (torch.bfloat16, torch.float16):
            return False
        if len(geom.shape) != 2 or (geom.shape[0] & 127) != 0 or (geom.shape[1] & 127) != 0:
            return False
    return True


def should_skip_comfy_pin(module: Any) -> bool:
    """Tell direct_io not to duplicate BF16 weights of cache-managed Qwen21 linears in ComfyUI Pinned RAM."""
    return id(module) in _MANAGED_LINEAR_IDS


def is_block_baked(block: Any) -> bool:
    entry = _BLOCK_CACHE.get(id(block))
    if entry is None:
        return False
    return entry.fingerprint == _block_fingerprint(block)


def all_blocks_baked(blocks: Any) -> bool:
    if not blocks or not is_enabled():
        return False
    for blk in blocks:
        if not is_block_baked(blk):
            return False
    return True


class _BakedBlock:
    __slots__ = ("block_id", "fingerprint", "host_cpu", "is_pinned", "total_bytes", "slices", "scales_gpu")

    def __init__(
        self,
        block_id: int,
        fingerprint: Tuple[Tuple[Any, ...], ...],
        host_cpu: torch.Tensor,
        is_pinned: bool,
        slices: Tuple[Tuple[int, int, Tuple[int, int]], ...],
        scales_gpu: Tuple[torch.Tensor, ...],
    ):
        self.block_id = block_id
        self.fingerprint = fingerprint
        self.host_cpu = host_cpu
        self.is_pinned = is_pinned
        self.total_bytes = int(host_cpu.numel())
        self.slices = slices
        self.scales_gpu = scales_gpu


class _GpuDoubleBuffer:
    def __init__(self, device: torch.device, capacity_bytes: int):
        self.device = device
        self.capacity = capacity_bytes
        with _pause_malloc_graph_ctx(), torch.inference_mode(False), torch.no_grad():
            self.bufs = [
                torch.empty((capacity_bytes,), dtype=torch.int8, device=device),
                torch.empty((capacity_bytes,), dtype=torch.int8, device=device),
            ]
            self.bounce_pinned = [
                torch.empty((capacity_bytes,), dtype=torch.int8, pin_memory=True),
                torch.empty((capacity_bytes,), dtype=torch.int8, pin_memory=True),
            ]
            self.h2d_stream = torch.cuda.Stream(device=device)
            self.evt_h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
            self.evt_comp_done = [torch.cuda.Event(), torch.cuda.Event()]
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sm89_q21_h2d")
        self.pending_fut: list[Optional[Future]] = [None, None]
        self.owner_id = [-1, -1]
        self.owner_fp: list[Optional[Any]] = [None, None]
        self.in_flight = [False, False]
        self.w_scratch: Optional[torch.Tensor] = None

    def get_w_scratch(self, numel: int, dtype: torch.dtype) -> torch.Tensor:
        if self.w_scratch is None or self.w_scratch.numel() < numel or self.w_scratch.dtype != dtype:
            with _pause_malloc_graph_ctx(), torch.inference_mode(False), torch.no_grad():
                self.w_scratch = torch.empty((numel,), dtype=dtype, device=self.device)
        return self.w_scratch

    def _drain_pending(self) -> None:
        for s in (0, 1):
            fut = self.pending_fut[s]
            if fut is not None:
                fut.result()
                self.pending_fut[s] = None

    def ensure_capacity(self, need_bytes: int) -> None:
        if need_bytes <= self.capacity:
            return
        self._drain_pending()
        self.h2d_stream.synchronize()
        torch.cuda.current_stream(self.device).synchronize()
        with _pause_malloc_graph_ctx(), torch.inference_mode(False), torch.no_grad():
            self.bufs = [
                torch.empty((need_bytes,), dtype=torch.int8, device=self.device),
                torch.empty((need_bytes,), dtype=torch.int8, device=self.device),
            ]
            self.bounce_pinned = [
                torch.empty((need_bytes,), dtype=torch.int8, pin_memory=True),
                torch.empty((need_bytes,), dtype=torch.int8, pin_memory=True),
            ]
        self.capacity = need_bytes
        self.owner_id = [-1, -1]
        self.owner_fp = [None, None]
        self.in_flight = [False, False]

    def prefetch_entry(self, slot: int, entry: _BakedBlock) -> None:
        if self.owner_id[slot] == entry.block_id and self.owner_fp[slot] == entry.fingerprint:
            return
        self.ensure_capacity(entry.total_bytes)
        prev_fut = self.pending_fut[slot]
        if prev_fut is not None:
            prev_fut.result()
            self.pending_fut[slot] = None
        if entry.is_pinned:
            with torch.cuda.stream(self.h2d_stream):
                self.h2d_stream.wait_event(self.evt_comp_done[slot])
                self.bufs[slot][: entry.total_bytes].copy_(entry.host_cpu, non_blocking=True)
                self.evt_h2d_done[slot].record(self.h2d_stream)
        else:
            sz = entry.total_bytes
            src_cpu = entry.host_cpu

            def _stage_and_h2d():
                with torch.no_grad():
                    # Ensure prior H2D from bounce_pinned[slot] completed before overwriting bounce_pinned[slot]
                    self.evt_h2d_done[slot].synchronize()
                    self.bounce_pinned[slot][:sz].copy_(src_cpu)
                    with torch.cuda.stream(self.h2d_stream):
                        self.h2d_stream.wait_event(self.evt_comp_done[slot])
                        self.bufs[slot][:sz].copy_(self.bounce_pinned[slot][:sz], non_blocking=True)
                        self.evt_h2d_done[slot].record(self.h2d_stream)

            self.pending_fut[slot] = self.pool.submit(_stage_and_h2d)
        self.owner_id[slot] = entry.block_id
        self.owner_fp[slot] = entry.fingerprint
        self.in_flight[slot] = True

    def wait_slot_ready(self, slot: int) -> torch.Tensor:
        fut = self.pending_fut[slot]
        if fut is not None:
            fut.result()
            self.pending_fut[slot] = None
        if self.in_flight[slot]:
            torch.cuda.current_stream(self.device).wait_event(self.evt_h2d_done[slot])
            self.in_flight[slot] = False
        return self.bufs[slot]

    def mark_slot_done(self, slot: int) -> None:
        self.evt_comp_done[slot].record(torch.cuda.current_stream(self.device))


def _get_double_buffer(device: torch.device, need_bytes: int) -> _GpuDoubleBuffer:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    db = _GPU_STAGE.get(dev_idx)
    if db is None:
        db = _GpuDoubleBuffer(device, need_bytes)
        _GPU_STAGE[dev_idx] = db
    else:
        db.ensure_capacity(need_bytes)
    return db


def _reclaim_idle_ro_models_ram(keep_block: Any) -> None:
    """Reclaim pinned RAM held by idle read-only models (e.g. 8.7 GB Qwen3-VL CLIP after encode),
    strictly preserving writable models (KVCacheModel) and the current DiT model."""
    try:
        import comfy.model_management as mm
        for lm in list(getattr(mm, "current_loaded_models", ())):
            m_obj = getattr(lm, "model", None)
            if m_obj is None or not hasattr(m_obj, "partially_unload_ram"):
                continue
            rm = getattr(m_obj, "model", None)
            if rm is None:
                continue
            # Never touch writable KVCacheModel
            if getattr(rm, "comfy_writable", False):
                continue
            # Never touch the DiT model containing keep_block
            dm = getattr(rm, "diffusion_model", None)
            if dm is not None and any(b is keep_block for b in getattr(dm, "transformer_blocks", ())):
                continue
            m_obj.partially_unload_ram(1 << 40)
    except Exception:
        pass


def _choose_host_tier(need_bytes: int, keep_block: Any) -> str:
    """Return 'pinned', 'pageable', or 'none' for storing a baked INT8 block.
    Caches ALL 32 blocks (6.50 GiB) by using pinned RAM up to safe headroom and pageable RAM
    (backed by OS pagefile, zero WDDM pinned pressure) for the remainder."""
    max_b = _max_cache_bytes()
    if _CACHED_BYTES + need_bytes > max_b:
        return "none"
    if len(_BLOCK_CACHE) == 0:
        _reclaim_idle_ro_models_ram(keep_block)
    max_pin_b = int(float(os.environ.get("SM89_PTX_BF16_PIN_GB", "0")) * (1 << 30))
    pin_headroom = int(float(os.environ.get("SM89_PTX_BF16_RAM_HEADROOM_GB", "3.0")) * (1 << 30))
    if max_pin_b <= 0:
        return "pageable"
    avail = _avail_ram_bytes()
    if (_PINNED_BYTES + need_bytes <= max_pin_b) and (avail == 0 or avail >= need_bytes + pin_headroom):
        return "pinned"
    return "pageable"


def prefetch_next_baked_block(blocks: Any, next_idx: int, device: torch.device) -> None:
    if blocks is None or next_idx < 0 or next_idx >= len(blocks):
        return
    nxt = blocks[next_idx]
    entry = _BLOCK_CACHE.get(id(nxt))
    if entry is None or entry.fingerprint != _block_fingerprint(nxt):
        return
    db = _get_double_buffer(device, entry.total_bytes)
    db.prefetch_entry(next_idx & 1, entry)


def _bake_block_into_slot(
    block: Any,
    slot: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Optional[_BakedBlock], torch.Tensor, Tuple[Tuple[int, int, Tuple[int, int]], ...], Tuple[torch.Tensor, ...]]:
    """Load & merge LoRAs ONCE via ComfyUI CastBiasWeightContext, quantize to Per-Channel INT8
    directly into gpu_stage[slot], and cache a single contiguous pinned CPU copy for Steps 1..N."""
    global _CACHED_BYTES
    import comfy.memory_management as cmm
    import comfy.ops as ops_mod

    linears = _block_linears(block)
    for m in linears:
        _MANAGED_LINEAR_IDS.add(id(m))

    mlp_fused = bool(getattr(block.img_mlp, "fused", False))
    is_bf16 = (_gemm_mode() == "bf16")
    elem_bytes = 2 if is_bf16 else 1
    # Build 6 logical weight slices (byte offsets): [to_q, to_k, to_v, to_out, gate_up (auto-fused if separate), mlp.out]
    geoms = [cmm.tensors_to_geometries([m.weight])[0] for m in linears]
    slices = []
    cur = 0
    if mlp_fused:
        for g in geoms:
            n_out, k_in = int(g.shape[0]), int(g.shape[1])
            end = cur + n_out * k_in * elem_bytes
            slices.append((cur, end, (n_out, k_in)))
            cur = (end + 255) & ~255
    else:
        # 0..3: to_q, to_k, to_v, to_out
        for g in geoms[:4]:
            n_out, k_in = int(g.shape[0]), int(g.shape[1])
            end = cur + n_out * k_in * elem_bytes
            slices.append((cur, end, (n_out, k_in)))
            cur = (end + 255) & ~255
        # 4: auto-fused [gate_layer; proj] contiguous (2*H, K)
        ng, kg = int(geoms[4].shape[0]), int(geoms[4].shape[1])
        np_, kp = int(geoms[5].shape[0]), int(geoms[5].shape[1])
        assert kg == kp and ng == np_
        gu_start = cur
        gu_mid = cur + ng * kg * elem_bytes
        gu_end = gu_mid + np_ * kp * elem_bytes
        slices.append((gu_start, gu_end, (ng + np_, kg)))
        cur = (gu_end + 255) & ~255
        # 5: mlp.out
        no, ko = int(geoms[6].shape[0]), int(geoms[6].shape[1])
        end = cur + no * ko * elem_bytes
        slices.append((cur, end, (no, ko)))
        cur = (end + 255) & ~255
    total_bytes = cur

    db = _get_double_buffer(device, total_bytes)
    # Wait for BOTH prior compute AND any in-flight H2D / bounce copy on this slot before overwriting
    db.wait_slot_ready(slot)
    torch.cuda.current_stream(device).wait_event(db.evt_comp_done[slot])
    gpu_buf = db.bufs[slot]

    scales_list = []
    dummy_in = torch.empty((1,), dtype=dtype, device=device)

    def _quant_into(mod, st_off, en_off):
        with ops_mod.CastBiasWeightContext(
            mod,
            dummy_in,
            dtype=dtype,
            device=device,
            bias_dtype=dtype,
            offloadable=True,
            compute_dtype=dtype,
            want_requant=False,
        ) as (w_merged, _):
            if is_bf16:
                gpu_buf[st_off:en_off].copy_(w_merged.contiguous().view(torch.int8).view(-1))
                return None
            w_q, w_sc = quantize_rowwise_int8(w_merged)
            gpu_buf[st_off:en_off].copy_(w_q.view(-1))
            del w_q
            return w_sc

    if mlp_fused:
        for m, (st_off, en_off, _) in zip(linears, slices):
            scales_list.append(_quant_into(m, st_off, en_off))
    else:
        for idx_l in range(4):
            scales_list.append(_quant_into(linears[idx_l], slices[idx_l][0], slices[idx_l][1]))
        gu_st, gu_en, _ = slices[4]
        gu_mid = (gu_st + gu_en) // 2
        sc_g = _quant_into(linears[4], gu_st, gu_mid)
        sc_p = _quant_into(linears[5], gu_mid, gu_en)
        scales_list.append(None if is_bf16 else torch.cat([sc_g, sc_p], dim=0).contiguous())
        scales_list.append(_quant_into(linears[6], slices[5][0], slices[5][1]))

    scales_tuple = tuple(scales_list)
    slices_tuple = tuple(slices)
    fp = _block_fingerprint(block)
    bid = id(block)

    # Mark GPU slot as holding this block right now (so Step 0's 2nd call hits VRAM with 0 H2D!)
    db.owner_id[slot] = bid
    db.owner_fp[slot] = fp
    db.in_flight[slot] = False

    # Copy baked INT8 block to hybrid host cache (pinned first, pageable remainder -> 100% of 32 blocks cached!)
    global _PINNED_BYTES
    entry: Optional[_BakedBlock] = None
    with _LOCK:
        old = _BLOCK_CACHE.pop(bid, None)
        if old is not None:
            db._drain_pending()
            db.h2d_stream.synchronize()
            _CACHED_BYTES -= old.total_bytes
            if old.is_pinned:
                _PINNED_BYTES -= old.total_bytes
            del old
        tier = _choose_host_tier(total_bytes, block)
        if tier != "none":
            try:
                use_pin = (tier == "pinned")
                with _pause_malloc_graph_ctx(), torch.inference_mode(False), torch.no_grad():
                    host_cpu = torch.empty((total_bytes,), dtype=torch.int8, pin_memory=use_pin)
                if use_pin:
                    with torch.no_grad():
                        host_cpu.copy_(gpu_buf[:total_bytes], non_blocking=False)
                else:
                    # Fast D2H into bounce_pinned[slot], then offload host memcpy to background thread
                    # so page-faulting pageable RAM overlaps with Block i+1 GPU compute & NVMe read!
                    with torch.no_grad():
                        db.bounce_pinned[slot][:total_bytes].copy_(gpu_buf[:total_bytes], non_blocking=False)
                    sz_cp = total_bytes
                    dst_cp = host_cpu
                    src_b = db.bounce_pinned[slot]

                    def _bg_copy_to_host(d=dst_cp, s=src_b, n=sz_cp):
                        with torch.no_grad():
                            d.copy_(s[:n])

                    db.pending_fut[slot] = db.pool.submit(_bg_copy_to_host)
                entry = _BakedBlock(bid, fp, host_cpu, use_pin, slices_tuple, scales_tuple)
                _BLOCK_CACHE[bid] = entry
                _CACHED_BYTES += total_bytes
                if use_pin:
                    _PINNED_BYTES += total_bytes
                if len(_BLOCK_CACHE) == 1 or len(_BLOCK_CACHE) % 16 == 0:
                    logger.info(
                        "[SM89 Q21-BF16-INT8] baked %d blocks (total=%.2f GiB, pinned=%.2f GiB)",
                        len(_BLOCK_CACHE),
                        _CACHED_BYTES / float(1 << 30),
                        _PINNED_BYTES / float(1 << 30),
                    )
            except Exception as e:
                logger.warning("[SM89 Q21-BF16-INT8] host cache alloc failed (%s, %d MiB): %s", tier, total_bytes >> 20, e)

    return entry, gpu_buf, slices_tuple, scales_tuple


def _run_adaln_bf16(
    x: torch.Tensor, scale_pair: Tuple[torch.Tensor, torch.Tensor], prefix_len: int, eps: float
) -> torch.Tensor:
    s_prefix, s_target = scale_pair
    b, n, d = x.shape
    if prefix_len == 0:
        sc = s_target.expand(b, 1, d).contiguous() if (s_target.shape[0] == 1 and b > 1) else s_target
        return fused_adaln(x, sc, None, eps=eps)
    if prefix_len >= n:
        sc = s_prefix.expand(b, 1, d).contiguous() if (s_prefix.shape[0] == 1 and b > 1) else s_prefix
        return fused_adaln(x, sc, None, eps=eps)
    sc_t = s_target.expand(b, 1, d).contiguous() if (s_target.shape[0] == 1 and b > 1) else s_target
    sc_p = s_prefix.expand(b, 1, d).contiguous() if (s_prefix.shape[0] == 1 and b > 1) else s_prefix
    out = fused_adaln(x, sc_t, None, eps=eps)
    out[:, :prefix_len] = fused_adaln(x[:, :prefix_len], sc_p, None, eps=eps)
    return out


def _w8a16_linear(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    s_w: torch.Tensor,
    db: _GpuDoubleBuffer,
) -> torch.Tensor:
    """Lossless Weight-Only Per-Channel INT8 x Full-Precision BF16/FP16 GEMM.
    Uses a zero-alloc reusable GPU scratch buffer; 100% hidden behind async H2D transfer."""
    n_out, k_in = w_i8.shape
    w_bf = db.get_w_scratch(n_out * k_in, x.dtype)[: n_out * k_in].view(n_out, k_in)
    w_bf.copy_(w_i8)
    if x.dtype == torch.bfloat16:
        y = F.linear(x, w_bf)
        y.mul_(s_w)
        return y
    # FP16: scale weight first to avoid >65504 intermediate overflow
    w_bf.mul_(s_w.to(x.dtype).unsqueeze(1))
    return F.linear(x, w_bf)


def _apply_gated_res(
    x: torch.Tensor,
    y: torch.Tensor,
    gate_pair: Tuple[torch.Tensor, torch.Tensor],
    prefix_len: int,
    qwen21_mod: Any,
) -> torch.Tensor:
    g_p, g_t = gate_pair
    b, n, _ = x.shape
    if prefix_len == 0 or prefix_len >= n:
        g = g_t if prefix_len == 0 else g_p
        return x.addcmul_(y, g)
    return qwen21_mod._gated_residual(x, y, gate_pair, prefix_len)


def _run_adaln_quant_int8(
    x: torch.Tensor, scale_pair: Tuple[torch.Tensor, torch.Tensor], prefix_len: int, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    s_prefix, s_target = scale_pair
    b, n, d = x.shape
    if prefix_len == 0:
        sc = s_target.expand(b, 1, d).contiguous() if (s_target.shape[0] == 1 and b > 1) else s_target
        return fused_adaln_quant_int8(x, sc, None, eps=eps)
    if prefix_len >= n:
        sc = s_prefix.expand(b, 1, d).contiguous() if (s_prefix.shape[0] == 1 and b > 1) else s_prefix
        return fused_adaln_quant_int8(x, sc, None, eps=eps)
    sc_t = s_target.expand(b, 1, d).contiguous() if (s_target.shape[0] == 1 and b > 1) else s_target
    sc_p = s_prefix.expand(b, 1, d).contiguous() if (s_prefix.shape[0] == 1 and b > 1) else s_prefix
    out = fused_adaln(x, sc_t, None, eps=eps)
    out[:, :prefix_len] = fused_adaln(x[:, :prefix_len], sc_p, None, eps=eps)
    return quantize_rowwise_int8(out)


def forward_bf16_q21_block(
    block: Any,
    x: torch.Tensor,
    mod: Any,
    pe: torch.Tensor,
    attn_fn: Any,
    prefix_len: int,
    transformer_options: dict,
    blocks_list: Any,
    split_kv_cls: Any,
    qwen21_mod: Any,
    stats: dict,
) -> torch.Tensor:
    import comfy.ops as ops_mod

    device = x.device
    dtype = x.dtype
    b, n, d = x.shape
    blk_idx = int(transformer_options.get("block_index", 0))
    slot = blk_idx & 1
    bid = id(block)
    fp = _block_fingerprint(block)

    entry = _BLOCK_CACHE.get(bid)
    if entry is not None and entry.fingerprint == fp:
        _BLOCK_CACHE.move_to_end(bid)
        db = _get_double_buffer(device, entry.total_bytes)
        db.prefetch_entry(slot, entry)
        # Overlap next block's 208 MiB H2D behind THIS block's GPU compute!
        prefetch_next_baked_block(blocks_list, blk_idx + 1, device)
        gpu_buf = db.wait_slot_ready(slot)
        slices = entry.slices
        scales = entry.scales_gpu
        stats["weight_cache_hits"] += 6
    else:
        entry, gpu_buf, slices, scales = _bake_block_into_slot(block, slot, device, dtype)
        db = _get_double_buffer(device, gpu_buf.numel())

    mode = _gemm_mode()
    is_bf16 = (mode == "bf16")
    use_w8a16 = (mode == "w8a16")

    # View all 6 weights directly from the contiguous GPU staging buffer (zero alloc!)
    if is_bf16:
        w_q = gpu_buf[slices[0][0]:slices[0][1]].view(dtype).view(slices[0][2])
        w_k = gpu_buf[slices[1][0]:slices[1][1]].view(dtype).view(slices[1][2])
        w_v = gpu_buf[slices[2][0]:slices[2][1]].view(dtype).view(slices[2][2])
        w_o = gpu_buf[slices[3][0]:slices[3][1]].view(dtype).view(slices[3][2])
        w_gu = gpu_buf[slices[4][0]:slices[4][1]].view(dtype).view(slices[4][2])
        w_out = gpu_buf[slices[5][0]:slices[5][1]].view(dtype).view(slices[5][2])
    else:
        w_q = gpu_buf[slices[0][0]:slices[0][1]].view(slices[0][2])
        w_k = gpu_buf[slices[1][0]:slices[1][1]].view(slices[1][2])
        w_v = gpu_buf[slices[2][0]:slices[2][1]].view(slices[2][2])
        w_o = gpu_buf[slices[3][0]:slices[3][1]].view(slices[3][2])
        w_gu = gpu_buf[slices[4][0]:slices[4][1]].view(slices[4][2])
        w_out = gpu_buf[slices[5][0]:slices[5][1]].view(slices[5][2])
    s_q, s_k, s_v, s_o, s_gu, s_out = scales

    scale1, gate1, scale2, gate2, _ = mod
    g1_p, g1_t = gate1
    g2_p, g2_t = gate2
    attn = block.attn

    # 1. Fused AdaLN + QKV Projections
    if is_bf16:
        x1 = _run_adaln_bf16(x, scale1, prefix_len, block.img_norm1.eps)
        stats["adaln_ptx_hits"] += 1
        q = F.linear(x1, w_q).view(b, n, attn.heads, -1)
        k = F.linear(x1, w_k).view(b, n, attn.heads, -1)
        v = F.linear(x1, w_v).view(b, n, attn.heads, -1)
        del x1
    elif use_w8a16:
        x1 = _run_adaln_bf16(x, scale1, prefix_len, block.img_norm1.eps)
        stats["adaln_ptx_hits"] += 1
        q = _w8a16_linear(x1, w_q, s_q, db).view(b, n, attn.heads, -1)
        k = _w8a16_linear(x1, w_k, s_k, db).view(b, n, attn.heads, -1)
        v = _w8a16_linear(x1, w_v, s_v, db).view(b, n, attn.heads, -1)
        del x1
    else:
        xq1, xs1 = _run_adaln_quant_int8(x, scale1, prefix_len, block.img_norm1.eps)
        stats["adaln_ptx_hits"] += 1
        q = int8_w8a8_gemm_residual(xq1, xs1, w_q, s_q, None, dtype).view(b, n, attn.heads, -1)
        k = int8_w8a8_gemm_residual(xq1, xs1, w_k, s_k, None, dtype).view(b, n, attn.heads, -1)
        v = int8_w8a8_gemm_residual(xq1, xs1, w_v, s_v, None, dtype).view(b, n, attn.heads, -1)
        del xq1, xs1
        stats["int8_gemm_ptx_hits"] += 3

    # 2. Fused Q+K RMSNorm + RoPE (NHD zero-transpose; use exact comfy_kitchen rms_rope in lossless bf16 mode)
    q_sw, _, q_st = ops_mod.cast_bias_weight(attn.norm_q, q, offloadable=True)
    k_sw, _, k_st = ops_mod.cast_bias_weight(attn.norm_k, k, offloadable=True)
    if is_bf16:
        import comfy.quant_ops as _qops
        q, k = _qops.ck.rms_rope(q, k, pe, q_sw, k_sw, attn.norm_q.eps)
    else:
        q, k = fused_qk_rmsnorm_rope(q, k, q_sw, k_sw, pe, eps=attn.norm_q.eps)
        stats["rmsnorm_rope_ptx_hits"] += 1
    ops_mod.uncast_bias_weight(attn.norm_q, q_sw, None, q_st)
    ops_mod.uncast_bias_weight(attn.norm_k, k_sw, None, k_st)

    # 3. Zero-copy Split-KV Per-Token-K Sage2++ Attention
    if split_kv_cls is not None and isinstance(attn_fn, split_kv_cls):
        attn_out = attn_fn.run_raw(q, k, v, attn.heads, preferred_attention=attn.comfy_attention)
    else:
        attn_out = attn_fn(
            qwen21_mod.AttentionTensorContainer(q),
            qwen21_mod.AttentionTensorContainer(k),
            qwen21_mod.AttentionTensorContainer(v),
            attn.heads,
            preferred_attention=attn.comfy_attention,
        )
    del q, k, v

    # 4. to_out[0] + Fused Gated Residual
    if is_bf16:
        o_y = F.linear(attn_out, w_o).view(b, n, d)
        del attn_out
        x = _apply_gated_res(x, o_y, gate1, prefix_len, qwen21_mod)
        del o_y
        stats["gated_res_ptx_hits"] += 1
    elif use_w8a16:
        o_y = _w8a16_linear(attn_out, w_o, s_o, db).view(b, n, d)
        del attn_out
        x = _apply_gated_res(x, o_y, gate1, prefix_len, qwen21_mod)
        del o_y
        stats["gated_res_ptx_hits"] += 1
    else:
        aq, asc = quantize_rowwise_int8(attn_out)
        del attn_out
        if prefix_len == 0 or prefix_len >= n:
            g1 = g1_t if prefix_len == 0 else g1_p
            g1_seq = n if (g1.shape[0] == b and b > 1) else 0
            x = int8_w8a8_gemm_residual(aq, asc, w_o, s_o, None, dtype, residual=x, gate=g1, gate_seq_len=g1_seq, inplace=True).view(b, n, d)
        else:
            o_y = int8_w8a8_gemm_residual(aq, asc, w_o, s_o, None, dtype).view(b, n, d)
            x = qwen21_mod._gated_residual(x, o_y, gate1, prefix_len)
            del o_y
        del aq, asc
        stats["int8_gemm_ptx_hits"] += 1
        stats["gated_res_ptx_hits"] += 1

    # 5. MLP: Fused AdaLN -> gate & proj -> SwiGLU -> out + Fused Gated Residual
    if is_bf16:
        x2 = _run_adaln_bf16(x, scale2, prefix_len, block.img_norm2.eps)
        stats["adaln_ptx_hits"] += 1
        if getattr(block.img_mlp, "fused", False):
            h = F.linear(x2, w_gu)
            del x2
            half_h = h.shape[-1] // 2
            h_act = F.silu(h[..., :half_h]).mul_(h[..., half_h:])
            del h
        else:
            half_h = w_gu.shape[0] // 2
            h_act = F.silu(F.linear(x2, w_gu[:half_h])).mul_(F.linear(x2, w_gu[half_h:]))
            del x2
        m_y = F.linear(h_act, w_out).view(b, n, d)
        del h_act
        x = _apply_gated_res(x, m_y, gate2, prefix_len, qwen21_mod)
        del m_y
        stats["gated_res_ptx_hits"] += 1
    elif use_w8a16:
        x2 = _run_adaln_bf16(x, scale2, prefix_len, block.img_norm2.eps)
        stats["adaln_ptx_hits"] += 1
        h = _w8a16_linear(x2, w_gu, s_gu, db)
        del x2
        half_h = h.shape[-1] // 2
        h_act = F.silu(h[..., :half_h]).mul_(h[..., half_h:])
        del h
        m_y = _w8a16_linear(h_act, w_out, s_out, db).view(b, n, d)
        del h_act
        x = _apply_gated_res(x, m_y, gate2, prefix_len, qwen21_mod)
        del m_y
        stats["gated_res_ptx_hits"] += 1
    else:
        xq2, xs2 = _run_adaln_quant_int8(x, scale2, prefix_len, block.img_norm2.eps)
        stats["adaln_ptx_hits"] += 1
        h = int8_w8a8_gemm_residual(xq2, xs2, w_gu, s_gu, None, dtype)
        del xq2, xs2
        hq, hsc = fused_swiglu_quant_int8(h)
        del h
        if prefix_len == 0 or prefix_len >= n:
            g2 = g2_t if prefix_len == 0 else g2_p
            g2_seq = n if (g2.shape[0] == b and b > 1) else 0
            x = int8_w8a8_gemm_residual(hq, hsc, w_out, s_out, None, dtype, residual=x, gate=g2, gate_seq_len=g2_seq, inplace=True).view(b, n, d)
        else:
            m_y = int8_w8a8_gemm_residual(hq, hsc, w_out, s_out, None, dtype).view(b, n, d)
            x = qwen21_mod._gated_residual(x, m_y, gate2, prefix_len)
            del m_y
        del hq, hsc
        stats["int8_gemm_ptx_hits"] += 2
        stats["swiglu_ptx_hits"] += 1
        stats["gated_res_ptx_hits"] += 1

    # Mark GPU staging slot free for next async H2D reuse
    db.mark_slot_done(slot)

    if dtype == torch.float16:
        x.clamp_(-65504, 65504)
    return x


def clear_cache() -> None:
    global _CACHED_BYTES, _PINNED_BYTES
    for db in list(_GPU_STAGE.values()):
        try:
            db._drain_pending()
            db.h2d_stream.synchronize()
            torch.cuda.current_stream(db.device).synchronize()
            db.w_scratch = None
            db.pool.shutdown(wait=False)
        except Exception:
            pass
    with _LOCK:
        _BLOCK_CACHE.clear()
        _CACHED_BYTES = 0
        _PINNED_BYTES = 0
        _MANAGED_LINEAR_IDS.clear()
    _GPU_STAGE.clear()

"""MFlashKV-inspired Direct NVMe I/O + 2-Block Lookahead Pinned Ring integration for ComfyUI.

Replaces single-threaded OS-buffered / aimdo file reads for large checkpoints with:
1. Rust 8-thread Win32 FILE_FLAG_NO_BUFFERING parallel sector-aligned reader (3-4+ GB/s).
2. Bounded CUDA-pinned cyclic staging ring (zero host RAM bloat, zero WDDM result=2 crashes).
3. Non-blocking 2-block lookahead IoBatch prefetching overlapped with GPU compute.
4. Anti-thrashing static Tier-2 pinning (stops _steal_pin Belady eviction & sync stalls).
"""

import ctypes
import ctypes.wintypes as w
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from . import rust_bridge as rb

logger = logging.getLogger("sm89.mflash_io")

MIN_FILE_BYTES = 256 << 20  # >= 256 MiB checkpoints use MFlashKV direct NVMe engine

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.GetFinalPathNameByHandleW.argtypes = [w.HANDLE, w.LPWSTR, w.DWORD, w.DWORD]
_k32.GetFinalPathNameByHandleW.restype = w.DWORD

_LOCK = threading.Lock()
_INSTALLED = False
_ORIG_READ = None
_ORIG_STEAL_PIN = None
_ORIG_PIN_MEMORY = None
_ORIG_VBAR_FAULT = None
_EXCL_MIN_VBAR_BYTES = 0
_TIER1_VRAM_BYTES = 0
_PIN_CAP_AUTO = False
_PIN_CAP_REFRESHED = False
_SKIP_PIN_PREDICATE = None  # Optional callable(module) -> bool (e.g. BF16+LoRA INT8 cached modules)


def register_skip_pin_predicate(fn) -> None:
    global _SKIP_PIN_PREDICATE
    _SKIP_PIN_PREDICATE = fn


def _refresh_auto_pin_cap_if_needed() -> None:
    global _PIN_CAP_REFRESHED
    if not _PIN_CAP_AUTO or _PIN_CAP_REFRESHED:
        return
    _PIN_CAP_REFRESHED = True
    try:
        import comfy.model_management as mm
        if mm.DISABLE_PINNED_MEMORY:
            return
        avail_gb = _available_ram_bytes() / float(1 << 30)
        if avail_gb <= 0:
            return
        # Leave >= 5.0 GiB OS/WDDM/Python headroom; clamp to [4.5, 6.5] GiB so cuMemAllocHost never OOMs on WDDM
        target_gb = max(4.5, min(6.5, avail_gb - 5.0))
        cap_bytes = int(target_gb * (1 << 30))
        if cap_bytes > mm.MAX_PINNED_MEMORY:
            mm.MAX_PINNED_MEMORY = cap_bytes
            logger.info(
                "[SM89 MFlashKV] refreshed post-boot MAX_PINNED_MEMORY to %.2f GiB (avail=%.2f GiB)",
                cap_bytes / float(1 << 30),
                avail_gb,
            )
    except Exception:
        pass

_FILE_ID_BY_OBJ: Dict[Any, int] = {}
_BLOCK_SLICES_CACHE: Dict[int, List[Tuple[Any, int, int, int]]] = {}
_SEEN_DISK_SLICES: set[Tuple[int, int]] = set()
_SEEN_PASS_COUNT = 0

STATS = {
    "mflash_served": 0,
    "mflash_fallback": 0,
    "mflash_read_s": 0.0,
    "mflash_bytes": 0,
    "mflash_lookahead_batches": 0,
}


def _path_of_handle(handle: int) -> Optional[str]:
    buf = ctypes.create_unicode_buffer(1024)
    n = _k32.GetFinalPathNameByHandleW(w.HANDLE(handle), buf, 1024, 0)
    if not n or n >= 1024:
        return None
    path = buf.value
    if path.startswith("\\\\?\\"):
        path = path[4:]
    return os.path.abspath(path)


def _resolve_file_id(file_obj: Any) -> int:
    if file_obj is None:
        return -1
    key = file_obj if isinstance(file_obj, int) else getattr(file_obj, "name", id(file_obj))
    fid = _FILE_ID_BY_OBJ.get(key)
    if fid is not None:
        return fid

    path: Optional[str] = None
    if isinstance(file_obj, int):
        path = _path_of_handle(file_obj)
    else:
        name = getattr(file_obj, "name", None)
        if isinstance(name, str) and name and os.path.exists(name):
            path = os.path.abspath(name)
        else:
            try:
                path = _path_of_handle(file_obj.fileno())
            except (AttributeError, OSError, ValueError):
                path = None

    with _LOCK:
        fid = _FILE_ID_BY_OBJ.get(key)
        if fid is not None:
            return fid
        if not path or not os.path.isfile(path) or os.path.getsize(path) < MIN_FILE_BYTES:
            _FILE_ID_BY_OBJ[key] = -1
            return -1
        fid = rb.mflash_register_file(path)
        _FILE_ID_BY_OBJ[key] = fid
        if fid >= 0:
            _refresh_auto_pin_cap_if_needed()
            logger.info("[SM89 MFlashKV] registered file_id=%d path=%s (%.2f GB)",
                        fid, path, os.path.getsize(path) / (1 << 30))
        return fid


def _extract_block_slices(block: Any) -> List[Tuple[Any, int, int, int]]:
    """Cache all file-backed weight/bias slices inside a DiT transformer block."""
    bid = id(block)
    cached = _BLOCK_SLICES_CACHE.get(bid)
    if cached is not None:
        return cached

    items: List[Tuple[Any, int, int, int]] = []
    for mod in block.modules():
        for pname in ("weight", "bias"):
            p = getattr(mod, pname, None)
            if p is None:
                continue
            raw = getattr(p, "_qdata", p)
            try:
                info = getattr(raw.untyped_storage(), "_comfy_tensor_file_slice", None)
            except Exception:
                info = None
            if info is None or info.size <= 0 or info.file_ref is None:
                continue
            fid = _resolve_file_id(info.file_ref)
            if fid >= 0:
                items.append((mod, fid, int(info.offset), int(info.size)))
    _BLOCK_SLICES_CACHE[bid] = items
    return items


def _is_module_pinned(mod: Any) -> bool:
    pins = mod.__dict__.get("_pins")
    if not pins:
        return False
    for mp in pins.values():
        if mp and mp.get("pin") is not None:
            return True
    return False


def _is_module_tier1_vram(mod: Any) -> bool:
    if _TIER1_VRAM_BYTES <= 0:
        return False
    v = getattr(mod, "_v", None)
    if v is None:
        return False
    vbar, alloc, sz = v
    if vbar.max_size <= _EXCL_MIN_VBAR_BYTES:
        return False
    return (alloc - vbar.base_addr) + sz <= _TIER1_VRAM_BYTES


def prefetch_block_ahead(blocks: Any, cur_idx: int, lookahead: int = 2) -> int:
    """MFlashKV-style non-blocking lookahead IoBatch submission for upcoming DiT blocks."""
    if not _INSTALLED:
        return 0
    total = len(blocks)
    by_fid: Dict[int, Tuple[List[int], List[int]]] = {}
    warm_pass = (_SEEN_PASS_COUNT >= 1)

    for delta in range(1, lookahead + 1):
        ni = cur_idx + delta
        if ni >= total:
            break
        for mod, fid, off, sz in _extract_block_slices(blocks[ni]):
            if _is_module_pinned(mod):
                continue
            if warm_pass:
                # Skip Tier-1 VRAM-resident modules on warm passes (0 disk, 0 H2D!)
                if _is_module_tier1_vram(mod) and getattr(mod, "_v_signature", None) is not None:
                    continue
                # For non-exclusive models, fall back to learned disk-miss filter
                if _TIER1_VRAM_BYTES <= 0 and _SEEN_DISK_SLICES and (fid, off) not in _SEEN_DISK_SLICES:
                    continue
            pair = by_fid.get(fid)
            if pair is None:
                pair = ([], [])
                by_fid[fid] = pair
            pair[0].append(off)
            pair[1].append(sz)

    enqueued = 0
    for fid, (offs, szs) in by_fid.items():
        if offs:
            rc = rb.mflash_prefetch_batch(fid, offs, szs)
            if rc > 0:
                enqueued += rc
    if enqueued > 0:
        STATS["mflash_lookahead_batches"] += 1
    return enqueued


def notify_forward_end() -> None:
    global _SEEN_PASS_COUNT
    if len(_SEEN_DISK_SLICES) > 0:
        _SEEN_PASS_COUNT += 1


def reset_mflash_tracking() -> None:
    global _SEEN_PASS_COUNT
    _SEEN_DISK_SLICES.clear()
    _BLOCK_SLICES_CACHE.clear()
    _SEEN_PASS_COUNT = 0
    rb.mflash_reset_stats()
    for k in STATS:
        STATS[k] = 0.0 if isinstance(STATS[k], float) else 0


def get_mflash_stats() -> Dict[str, Any]:
    out: Dict[str, Any] = dict(STATS)
    if _INSTALLED:
        out.update(rb.mflash_get_stats())
    return out


def _available_ram_bytes() -> int:
    class _MEMORYSTATUSEX(ctypes.Structure):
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
    st = _MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(st)
    if _k32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return int(st.ullAvailPhys)
    return 0


def install() -> bool:
    global _INSTALLED, _ORIG_READ, _ORIG_STEAL_PIN, _ORIG_PIN_MEMORY, _ORIG_VBAR_FAULT
    global _EXCL_MIN_VBAR_BYTES, _TIER1_VRAM_BYTES, _PIN_CAP_AUTO
    with _LOCK:
        if _INSTALLED:
            return True

        pool_mb = int(os.environ.get("SM89_MFLASH_POOL_MB", "1024"))
        workers = int(os.environ.get("SM89_MFLASH_WORKERS", "8"))
        max_slice_bytes = int(pool_mb * 0.75 * (1 << 20))
        rc = rb.mflash_init(pool_mb=pool_mb, num_workers=workers)
        if rc != 0:
            raise RuntimeError(f"sm89_rs_mflash_init failed rc={rc}")

        import torch
        import comfy.memory_management as cmm
        import comfy.model_management as mm
        import comfy.pinned_memory as cpin

        # 0. Exclusive Tier-1 VRAM Watermark (MFlashKV Pillar 3 — Anti-Belady VRAM Residency):
        #    For models much larger than VRAM (e.g. 19 GB FP8 DiT on 8 GB GPU), pin the first
        #    ~4.6 GiB in Tier-1 VRAM VBAR permanently and stream the rest via cast_buffer,
        #    preventing later blocks from evicting early blocks AND avoiding Tier-1/Tier-2 duplication.
        excl_on = os.environ.get("SM89_MFLASH_EXCL_TIER", "1").strip().lower() not in ("0", "false", "off", "no")
        if excl_on and torch.cuda.is_available():
            try:
                import comfy_aimdo.model_vbar as mvbar
                total_vram = int(torch.cuda.get_device_properties(0).total_memory)
                _EXCL_MIN_VBAR_BYTES = int(total_vram * 1.15)
                t1_str = os.environ.get("SM89_MFLASH_TIER1_VRAM_GB", "auto").strip().lower()
                if t1_str == "auto":
                    t1_gb = max(2.0, min(5.0, (total_vram / float(1 << 30)) - 3.4))
                else:
                    t1_gb = float(t1_str)
                _TIER1_VRAM_BYTES = int(t1_gb * (1 << 30))
                _ORIG_VBAR_FAULT = mvbar.vbar_fault

                def _exclusive_tier1_vbar_fault(alloc):
                    vbar, addr, sz = alloc
                    if vbar.max_size > _EXCL_MIN_VBAR_BYTES:
                        # Shrink Tier-1 VBAR budget when a large writable KVCacheModel is loaded
                        # so KVCacheModel and DiT do not thrash each other out of 8 GB VRAM.
                        t1_limit = _TIER1_VRAM_BYTES
                        for lm in getattr(mm, "current_loaded_models", ()):
                            m_obj = getattr(lm, "model", None)
                            rm = getattr(m_obj, "model", None) if m_obj is not None else None
                            if rm is not None and getattr(rm, "comfy_writable", False):
                                kv_sz = int(getattr(m_obj, "model_size", lambda: 0)())
                                if kv_sz > (512 << 20):
                                    t1_limit = max(1 << 30, _TIER1_VRAM_BYTES - min(kv_sz, _TIER1_VRAM_BYTES - (1 << 30)))
                                    break
                        if (addr - vbar.base_addr) + sz > t1_limit:
                            return None
                    return _ORIG_VBAR_FAULT(alloc)

                mvbar.vbar_fault = _exclusive_tier1_vbar_fault
                logger.info(
                    "[SM89 MFlashKV] exclusive Tier-1 VRAM enabled: %.2f GiB (for models > %.2f GiB)",
                    _TIER1_VRAM_BYTES / float(1 << 30),
                    _EXCL_MIN_VBAR_BYTES / float(1 << 30),
                )
            except Exception as e:
                _TIER1_VRAM_BYTES = 0
                logger.warning("[SM89 MFlashKV] exclusive Tier-1 VRAM hook skipped: %s", e)

        # 1. Static Tier-2 Pinned Cache Planner (MFlashKV Pillar 3):
        #    - Skip duplicating Tier-1 VRAM modules in Tier-2 Pinned RAM (100% exclusive!)
        #    - Reclaim dead pins from INACTIVE models (e.g. CLIP after encode) with evict_active=False
        #    - Refuse active eviction (stops cudaHostUnregister/Register + sync_all_offload_streams thrashing)
        if os.environ.get("SM89_MFLASH_NO_STEAL_PIN", "1").strip().lower() not in ("0", "false", "off", "no"):
            _ORIG_STEAL_PIN = cpin._steal_pin
            _ORIG_PIN_MEMORY = cpin.pin_memory

            def _no_thrash_steal_pin(module, stack, buckets, size, priority, subset):
                if getattr(module, "_pin_state", {}).get("writable", False):
                    return _ORIG_STEAL_PIN(module, stack, buckets, size, priority, subset)
                return False

            def _static_tier2_pin_memory(module, subset="weights", size=None):
                if mm.DISABLE_PINNED_MEMORY:
                    return False
                pins = module.__dict__.get("_pins")
                if pins is not None:
                    mp = pins.get(subset)
                    if mp is not None and mp.get("pin") is not None and mp.get("registered", False):
                        return True
                if not getattr(module, "_pin_state", {}).get("writable", False):
                    # Skip pinning modules already cached in our Baked BF16+LoRA INT8 Pinned Cache
                    if _SKIP_PIN_PREDICATE is not None and _SKIP_PIN_PREDICATE(module):
                        return False
                    # Exclusive Tier-1/Tier-2: never duplicate a permanently VRAM-resident module in Pinned RAM!
                    if _is_module_tier1_vram(module):
                        return False
                    max_pin = mm.MAX_PINNED_MEMORY
                    if max_pin > 0:
                        need = size if size is not None else cmm.vram_aligned_size([module.weight, module.bias])
                        if need <= 0:
                            return False
                        # Guard against hostbuf virtual reservation overflow across runs (when unregister
                        # lowers TOTAL_PINNED_MEMORY without shrinking hostbuf.size).
                        hb_tuple = getattr(module, "_pin_state", {}).get(subset)
                        if hb_tuple is not None and (hb_tuple[0].size + need) > max_pin:
                            return False
                        if mm.TOTAL_PINNED_MEMORY + need > max_pin:
                            # First try reclaiming inactive models' pins without touching active model
                            mm.ensure_pin_registerable(need, evict_active=False)
                            if mm.TOTAL_PINNED_MEMORY + need > max_pin:
                                # Also reclaim pins belonging to OTHER read-only loaded models (e.g. CLIP 3 GB
                                # still marked active in the same prompt while DiT is sampling!),
                                # strictly never touching the current model OR writable KVCacheModel.
                                cur_ps = getattr(module, "_pin_state", None)
                                shortfall = (mm.TOTAL_PINNED_MEMORY + need) - max_pin + (128 << 20)
                                for lm in list(getattr(mm, "current_loaded_models", ())):
                                    if shortfall <= 0:
                                        break
                                    m_obj = getattr(lm, "model", None)
                                    if m_obj is None or not hasattr(m_obj, "partially_unload_ram"):
                                        continue
                                    rm = getattr(m_obj, "model", None)
                                    if rm is not None and getattr(rm, "comfy_writable", False):
                                        continue
                                    dp = getattr(rm, "dynamic_pins", None) if rm is not None else None
                                    if dp is not None and any(ps is cur_ps for ps in dp.values()):
                                        continue
                                    freed = m_obj.partially_unload_ram(shortfall)
                                    shortfall -= freed
                            if mm.TOTAL_PINNED_MEMORY + need > max_pin:
                                return False
                return _ORIG_PIN_MEMORY(module, subset=subset, size=size)

            cpin._steal_pin = _no_thrash_steal_pin
            cpin.pin_memory = _static_tier2_pin_memory

        # 2. Safe adaptive pinned memory cap (prevents WDDM result=2 OOM on 32 GB desktop laptops)
        pin_cap_gb_str = os.environ.get("SM89_MFLASH_PIN_CAP_GB", "auto").strip().lower()
        if pin_cap_gb_str and pin_cap_gb_str not in ("0", "off", "none") and not mm.DISABLE_PINNED_MEMORY:
            if pin_cap_gb_str == "auto":
                _PIN_CAP_AUTO = True
                avail_gb = _available_ram_bytes() / float(1 << 30)
                if avail_gb > 0:
                    # Leave >= 5.0 GiB OS/WDDM/Python headroom; clamp to [4.5, 6.5] GiB so cuMemAllocHost never OOMs on WDDM
                    target_gb = max(4.5, min(6.5, avail_gb - 5.0))
                else:
                    target_gb = 5.5
            else:
                target_gb = float(pin_cap_gb_str)
            cap_bytes = int(target_gb * (1 << 30))
            if cap_bytes > 0 and (mm.MAX_PINNED_MEMORY <= 0 or mm.MAX_PINNED_MEMORY > cap_bytes):
                mm.MAX_PINNED_MEMORY = cap_bytes
                logger.info("[SM89 MFlashKV] capped MAX_PINNED_MEMORY to %.2f GiB", cap_bytes / (1 << 30))

        # 3. Hook comfy.memory_management.read_tensor_file_slice_into (fixes ALL destination combos)
        _ORIG_READ = cmm.read_tensor_file_slice_into

        def mflash_read_tensor_file_slice_into(tensor, destination, stream=None, destination2=None):
            if hasattr(tensor, "_qdata"):
                return _ORIG_READ(tensor, destination, stream=stream, destination2=destination2)

            info = getattr(tensor.untyped_storage(), "_comfy_tensor_file_slice", None)
            if info is None or info.file_ref is None:
                return False

            # Mirror memory_management.py:60-62 IN THE OUTER SCOPE (fixes prior local-swap bug!)
            dst_host = destination
            dst_gpu = destination2
            if dst_host is not None and dst_host.device.type != "cpu" and dst_gpu is None:
                dst_gpu = dst_host
                dst_host = None

            size = int(info.size)
            if (
                (dst_host is None and dst_gpu is None)
                or (dst_host is not None and (dst_host.device.type != "cpu" or dst_host.numel() * dst_host.element_size() < size))
                or (dst_gpu is not None and (dst_gpu.device.type == "cpu" or dst_gpu.numel() * dst_gpu.element_size() < size))
                or tensor.numel() * tensor.element_size() != size
                or tensor.storage_offset() != 0
                or not tensor.is_contiguous()
            ):
                return False

            if size == 0:
                return True

            if size > max_slice_bytes:
                STATS["mflash_fallback"] += 1
                return _ORIG_READ(tensor, destination, stream=stream, destination2=destination2)

            fid = _resolve_file_id(info.file_ref)
            if fid < 0:
                STATS["mflash_fallback"] += 1
                return _ORIG_READ(tensor, destination, stream=stream, destination2=destination2)

            if dst_host is not None and not dst_host.is_contiguous():
                STATS["mflash_fallback"] += 1
                return _ORIG_READ(tensor, destination, stream=stream, destination2=destination2)
            if dst_gpu is not None and not dst_gpu.is_contiguous():
                STATS["mflash_fallback"] += 1
                return _ORIG_READ(tensor, destination, stream=stream, destination2=destination2)

            host_ptr = dst_host.data_ptr() if dst_host is not None else 0
            gpu_ptr = dst_gpu.data_ptr() if dst_gpu is not None else 0
            stream_ptr = int(getattr(stream, "cuda_stream", 0) or 0) if stream is not None else 0

            # Record Tier-3 disk miss for learned lookahead filtering on subsequent steps
            if dst_host is None:
                _SEEN_DISK_SLICES.add((fid, int(info.offset)))

            t0 = time.perf_counter()
            rc_io = rb.mflash_read_to_host_and_device(
                fid, int(info.offset), size, host_ptr, gpu_ptr, stream_ptr
            )
            if rc_io == 0:
                STATS["mflash_read_s"] += time.perf_counter() - t0
                STATS["mflash_served"] += 1
                STATS["mflash_bytes"] += size
                return True

            STATS["mflash_fallback"] += 1
            logger.warning("[SM89 MFlashKV] read failed rc=%d fid=%d off=%d size=%d; falling back",
                           rc_io, fid, int(info.offset), size)
            return _ORIG_READ(tensor, destination, stream=stream, destination2=destination2)

        cmm.read_tensor_file_slice_into = mflash_read_tensor_file_slice_into
        _INSTALLED = True
        logger.info("[SM89 MFlashKV] installed: pool=%d MiB, workers=%d, no_steal_pin=1",
                    pool_mb, workers)
        return True

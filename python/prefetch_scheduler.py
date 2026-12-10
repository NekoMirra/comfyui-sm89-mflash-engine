import contextlib
import logging
import os
import threading
import warnings
import weakref
from typing import Any, Optional

import torch

from .rust_bridge import (
    STAT_CUDA_GRAPH_HITS,
    STAT_PREFETCH_BLOCKS,
    STAT_PREFETCH_LOOKAHEAD,
    get_rust_lib,
    stream_wait_stream,
)

logger = logging.getLogger("sm89_ptx_engine.prefetch")

_V_MODULES_CACHE: dict[int, tuple[Any, ...]] = {}
_STATIC_GRAPH_SLOTS: dict[tuple, dict[str, Any]] = {}
_GRAPH_MAP_MODULES: "weakref.WeakSet[Any]" = weakref.WeakSet()
_SLOT_LOCK = threading.Lock()
_EVENT_CURSOR = 0


def _drop_all_sm89_graphs() -> None:
    for mod in list(_GRAPH_MAP_MODULES):
        g_map = getattr(mod, "_sm89_graph_map", None)
        if g_map is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for g in g_map.values():
                    try:
                        g["graph"].reset()
                    except Exception:
                        pass
            del mod._sm89_graph_map
        if hasattr(mod, "_sm89_graph_attempts"):
            del mod._sm89_graph_attempts
    _GRAPH_MAP_MODULES.clear()

def clear_prefetch_caches() -> None:
    _drop_all_sm89_graphs()
    _V_MODULES_CACHE.clear()
    with _SLOT_LOCK:
        _STATIC_GRAPH_SLOTS.clear()

def _next_event_slot() -> int:
    global _EVENT_CURSOR
    s = _EVENT_CURSOR
    _EVENT_CURSOR = (s + 1) & 63
    return s


def _get_v_modules(prefetch_entry: Any) -> list[Any]:
    prefetch_modules = prefetch_entry if isinstance(prefetch_entry, (list, tuple)) else (prefetch_entry,)
    out: list[Any] = []
    for root in prefetch_modules:
        rid = id(root)
        cached = _V_MODULES_CACHE.get(rid)
        if cached is None:
            cached = tuple(s for s in root.modules() if hasattr(s, "_v"))
            _V_MODULES_CACHE[rid] = cached
        out.extend(cached)
    return out


def _lookahead_enabled() -> bool:
    if os.environ.get("SM89_PTX_ENGINE", "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    return os.environ.get("SM89_PTX_PREFETCH_LOOKAHEAD", "1").strip().lower() not in ("0", "false", "off", "no")


def _qwen21_cuda_graph_enabled() -> bool:
    if os.environ.get("SM89_PTX_ENGINE", "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    return os.environ.get("SM89_PTX_CUDA_GRAPH", "1").strip().lower() not in ("0", "false", "off", "no")


def _pin_modules_async(comfy_modules: list[Any], device: torch.device, dtype: Optional[torch.dtype], sync_now: bool):
    import comfy.memory_management as cmm
    import comfy.model_management as mm
    import comfy.ops as ops_mod

    registerable_size = 0
    for s in comfy_modules:
        sz = getattr(s, "_sm89_reg_size", None)
        if sz is None:
            sz = cmm.vram_aligned_size([s.weight, s.bias])
            s._sm89_reg_size = sz
        registerable_size += sz
        for param_key in ("weight", "bias"):
            lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
            if lowvram_fn is not None:
                registerable_size += lowvram_fn.memory_required()

    offload_stream, fully_faulted = ops_mod.cast_modules_with_vbar(
        comfy_modules, None, device, None, True, return_faulted=True
    )
    if not (comfy_modules and comfy_modules[0]._pin_state["fast_disk"]):
        mm.ensure_pin_registerable(registerable_size)
    if sync_now and offload_stream is not None:
        stream_wait_stream(mm.current_stream(device), offload_stream, _next_event_slot())
    return offload_stream, fully_faulted


def _finalize_pinned_modules(
    comfy_modules: list[Any],
    offload_stream: Optional[torch.cuda.Stream],
    fully_faulted: bool,
    device: torch.device,
    dtype: Optional[torch.dtype],
) -> None:
    import comfy.model_management as mm
    import comfy.ops as ops_mod
    import comfy_aimdo.torch as aimdo_torch
    from comfy.quant_ops import QuantizedTensor

    if offload_stream is not None:
        stream_wait_stream(mm.current_stream(device), offload_stream, _next_event_slot())

    if dtype is None:
        return

    should_resolve = fully_faulted or all(
        s._prefetch["signature"] is not None
        and not getattr(s, "weight_function", [])
        and not getattr(s, "bias_function", [])
        for s in comfy_modules
    )
    if not should_resolve:
        return

    for comfy_module in comfy_modules:
        ops_mod.resolve_cast_module_with_vbar(
            comfy_module, dtype, device, dtype, None, False, return_weights=False
        )
    relayout = []
    for s in comfy_modules:
        if s._v_relayout:
            continue
        s._v_relayout = True
        group = s._combined_linear
        if group is not None and s is group.linears[0]:
            group.prepare(device)
            relayout.append(group)
        relayout.append(s)
    for s in relayout:
        if (
            isinstance(s, (ops_mod.MixedPrecisionOp, ops_mod.CombinedLinear))
            and s.comfy_gemv_optimized
            and isinstance(s._v_weight, QuantizedTensor)
            and not s._full_precision_mm
        ):
            s._v_weight = s._v_weight.optimize_for_gemv(aimdo_torch.aimdo_to_tensor(s._v, device))


class _LookaheadQueue(list):
    def __init__(self, items: list[Any]):
        super().__init__(items)
        self.pending_next: Optional[tuple[Any, list[Any], Optional[torch.cuda.Stream], bool]] = None


def patch_prefetch_and_scheduler() -> None:
    import comfy.ldm.qwen_image21.model as q21_mod
    import comfy.model_management as mm
    import comfy.model_prefetch as mp

    orig_make_queue = mp.make_prefetch_queue
    orig_pop = mp.prefetch_queue_pop
    orig_cleanup_queues = mp.cleanup_prefetch_queues

    def ptx_make_prefetch_queue(queue, device, transformer_options):
        q = orig_make_queue(queue, device, transformer_options)
        if q is None or not _lookahead_enabled():
            return q
        lq = _LookaheadQueue(q)
        mp.PREFETCH_QUEUES[-1] = lq
        return lq

    def ptx_cleanup_prefetch_queues():
        try:
            _drop_all_sm89_graphs()
        except Exception:
            logger.warning("sm89 graph drop failed during cleanup", exc_info=True)
        for q in list(mp.PREFETCH_QUEUES):
            if isinstance(q, _LookaheadQueue) and q.pending_next is not None:
                nxt_mod, nxt_cm, _, _ = q.pending_next
                q.pending_next = None
                try:
                    mp.cleanup_prefetched_modules(nxt_mod, nxt_cm)
                except Exception:
                    pass
        # aimdo 在 OOM 后无法回滚分配计划（malloc_graph_abort 返回错误），
        # 清理阶段的二次异常会把解释器直接 abort，因此在执行边界处吞掉并记录。
        try:
            return orig_cleanup_queues()
        except Exception:
            logger.warning("prefetch cleanup failed; aimdo state discarded", exc_info=True)
            return None

    def _maybe_schedule_lookahead_paged(queue: _LookaheadQueue, device: torch.device, dtype: Optional[torch.dtype]) -> None:
        if len(queue) <= 1 or queue[1] is None or mm.NUM_STREAMS < 1:
            return
        next_entry = queue[1]
        # 仅对尝试捕获 >=2 次仍未常驻 CUDA Graph 的换页块启用 Lookahead-1 异步预取
        if getattr(next_entry, "_comfy_graph", None) is not None:
            return
        if getattr(next_entry, "_sm89_graph_attempts", 0) < 2:
            return
        next_cm = _get_v_modules(next_entry)
        if not next_cm:
            return
        try:
            nxt_stream, nxt_ff = _pin_modules_async(next_cm, device, dtype, sync_now=False)
            queue.pending_next = (next_entry, next_cm, nxt_stream, nxt_ff)
            get_rust_lib().sm89_rs_stat_inc(STAT_PREFETCH_LOOKAHEAD, 1)
        except Exception:
            queue.pending_next = None
    def ptx_prefetch_queue_pop(
        queue,
        device,
        module,
        dtype=None,
        core=None,
        enable_graph=False,
        generator=None,
        malloc_scope=None,
    ):
        if not isinstance(queue, _LookaheadQueue) or not _lookahead_enabled():
            return orig_pop(
                queue, device, module, dtype=dtype, core=core,
                enable_graph=enable_graph, generator=generator, malloc_scope=malloc_scope,
            )

        if enable_graph and core is not None:
            if queue.pending_next is None:
                orig_pop(
                    queue, device, module, dtype=dtype, core=core,
                    enable_graph=enable_graph, generator=generator, malloc_scope=malloc_scope,
                )
                _maybe_schedule_lookahead_paged(queue, device, dtype)
                return
            # 当前块已由上一块后台异步预取（属于换页块），直接消费并同步流，无需再次 pin
            malloc_graph = mp.MALLOC_GRAPHS.get(threading.get_ident())
            if malloc_graph is not None and not malloc_graph._comfy_active:
                malloc_graph = None
            if malloc_graph is not None and malloc_scope is not None:
                if malloc_graph.iterate(malloc_scope if module is not None else None):
                    mp._malloc_graph_break()
            consumed = queue.pop(0)
            if consumed is not None:
                offload_stream, prefetch_state = consumed
                if offload_stream is not None:
                    stream_wait_stream(offload_stream, mm.current_stream(device), _next_event_slot())
                prefetched_module, comfy_modules = prefetch_state
                if comfy_modules is not None:
                    mp.cleanup_prefetched_modules(prefetched_module, comfy_modules)
            _, cur_cm, cur_stream, cur_ff = queue.pending_next
            queue.pending_next = None
            _finalize_pinned_modules(cur_cm, cur_stream, cur_ff, device, dtype)
            queue[0] = (cur_stream, (module, cur_cm))
            get_rust_lib().sm89_rs_stat_inc(STAT_PREFETCH_BLOCKS, 1)
            _maybe_schedule_lookahead_paged(queue, device, dtype)
            core()
            return
        malloc_graph = mp.MALLOC_GRAPHS.get(threading.get_ident())
        if malloc_graph is not None and not malloc_graph._comfy_active:
            malloc_graph = None

        if malloc_graph is not None and malloc_scope is not None:
            if malloc_graph.iterate(malloc_scope if module is not None else None):
                mp._malloc_graph_break()

        consumed = queue.pop(0)
        if consumed is not None:
            offload_stream, prefetch_state = consumed
            if offload_stream is not None:
                stream_wait_stream(offload_stream, mm.current_stream(device), _next_event_slot())
            prefetched_module, comfy_modules = prefetch_state
            if comfy_modules is not None:
                mp.cleanup_prefetched_modules(prefetched_module, comfy_modules)

        cur_entry = queue[0]
        if cur_entry is not None:
            if queue.pending_next is not None:
                _, cur_cm, cur_stream, cur_ff = queue.pending_next
                queue.pending_next = None
                _finalize_pinned_modules(cur_cm, cur_stream, cur_ff, device, dtype)
                queue[0] = (cur_stream, (module, cur_cm))
            else:
                cur_cm = _get_v_modules(cur_entry)
                queue[0] = (None, (module, cur_cm))
                cur_stream, cur_ff = _pin_modules_async(cur_cm, device, dtype, sync_now=True)
                _finalize_pinned_modules(cur_cm, None, cur_ff, device, dtype)
                queue[0] = (cur_stream, (module, cur_cm))
            get_rust_lib().sm89_rs_stat_inc(STAT_PREFETCH_BLOCKS, 1)

            if len(queue) > 1 and queue[1] is not None and mm.NUM_STREAMS >= 1:
                next_entry = queue[1]
                next_cm = _get_v_modules(next_entry)
                if next_cm:
                    try:
                        nxt_stream, nxt_ff = _pin_modules_async(next_cm, device, dtype, sync_now=False)
                        queue.pending_next = (next_entry, next_cm, nxt_stream, nxt_ff)
                        get_rust_lib().sm89_rs_stat_inc(STAT_PREFETCH_LOOKAHEAD, 1)
                    except Exception:
                        queue.pending_next = None
        else:
            if queue.pending_next is not None:
                nxt_mod, nxt_cm, _, _ = queue.pending_next
                queue.pending_next = None
                mp.cleanup_prefetched_modules(nxt_mod, nxt_cm)

        if core is not None:
            core()

    mp.make_prefetch_queue = ptx_make_prefetch_queue
    mp.prefetch_queue_pop = ptx_prefetch_queue_pop
    mp.cleanup_prefetch_queues = ptx_cleanup_prefetch_queues

    orig_q21_forward = q21_mod.QwenImage21Transformer2DModel._forward

    def _get_static_slot(
        device: torch.device,
        dtype: torch.dtype,
        x_shape: tuple[int, ...],
        pk_shape: tuple[int, ...],
        mod_shape: tuple[int, ...],
        pe_shape: tuple[int, ...],
    ) -> dict[str, Any]:
        key = (device.index, dtype, x_shape, pk_shape, mod_shape, pe_shape)
        with _SLOT_LOCK:
            slot = _STATIC_GRAPH_SLOTS.get(key)
            if slot is None:
                with mp.pause_malloc_graph():
                    slot = {
                        "x": torch.empty(x_shape, dtype=dtype, device=device),
                        "pk": torch.empty(pk_shape, dtype=dtype, device=device),
                        "pv": torch.empty(pk_shape, dtype=dtype, device=device),
                        "s1": torch.empty(mod_shape, dtype=dtype, device=device),
                        "g1": torch.empty(mod_shape, dtype=dtype, device=device),
                        "s2": torch.empty(mod_shape, dtype=dtype, device=device),
                        "g2": torch.empty(mod_shape, dtype=dtype, device=device),
                        "zero": torch.zeros((1, 1, x_shape[-1]), dtype=dtype, device=device),
                        "pe": torch.empty(pe_shape, dtype=torch.float32, device=device),
                    }
                _STATIC_GRAPH_SLOTS[key] = slot
            return slot

    def ptx_q21_forward(
        self,
        x,
        timesteps,
        context,
        ref_latents=None,
        image_slots=None,
        transformer_options={},
        prefix_cache=None,
        **kwargs,
    ):
        if (
            not _qwen21_cuda_graph_enabled()
            or not x.is_cuda
            or mm.in_training
            or mp.args.disable_cuda_graphs
            or not mp.malloc_graph_enabled(x.device)
            or transformer_options.get("patches_replace", {}).get("dit")
            or transformer_options.get("patches", {}).get("single_block")
        ):
            return orig_q21_forward(
                self, x, timesteps, context,
                ref_latents=ref_latents, image_slots=image_slots,
                transformer_options=transformer_options, prefix_cache=prefix_cache, **kwargs,
            )

        B, C, H, W = x.shape
        dtype = x.dtype
        ref_latents = list(ref_latents or [])
        image_slots = list(image_slots or [])
        hidden_states, pe, segments = self.build_sequence(x, context, ref_latents, image_slots)
        prefix_len = hidden_states.shape[1] - H * W
        patches = transformer_options.get("patches", {})
        for p in patches.get("post_input", []):
            out = p({"img": hidden_states, "pe": pe, "x": x, "transformer_options": transformer_options})
            hidden_states, pe = out["img"], out["pe"]

        zero_t = torch.zeros_like(timesteps[:1])
        temb = self.time_text_embed(torch.cat([timesteps, zero_t]), hidden_states)
        scale1, gate1, scale2, gate2 = self.modulation(temb).chunk(4, dim=-1)
        mod = (
            q21_mod._split_rows(scale1),
            q21_mod._split_rows(gate1.tanh()),
            q21_mod._split_rows(scale2),
            q21_mod._split_rows(gate2.tanh()),
            torch.zeros_like(scale1[:1, None]),
        )

        cache, cached = None, False
        if prefix_len > 0 and self.can_cache_prefix(transformer_options):
            key = q21_mod.prefix_cache_key(x, context, ref_latents, image_slots)
            options = transformer_options.get("qwen_image21_cache", {})
            if prefix_cache is not None and x.device in prefix_cache:
                cache = q21_mod.PrefixCache(prefix_cache[x.device])
                cached = cache.filled(key)
                for slot in cache.slots:
                    for layer in slot:
                        layer.read_before_write = cached
            elif options.get("device", "auto") in ("cpu", "gpu") or not self.current_patcher.is_dynamic():
                cache_bytes = 2 * len(self.transformer_blocks) * B * prefix_len * self.inner_dim * hidden_states.element_size()
                cache, cached = self.select_prefix_cache(key, cache_bytes, x.device, options)

        if not cached or cache is None:
            if cache is not None:
                prefix_states, hidden_states = hidden_states[:, :prefix_len], hidden_states[:, prefix_len:]
                prefix_pe, pe = pe[:, :prefix_len], pe[:, prefix_len:]
                prefix_len = 0
            transformer_options["total_blocks"] = len(self.transformer_blocks)
            transformer_options["block_type"] = "single"
            units = (
                [(block, *(slot[i] for slot in cache.slots)) for i, block in enumerate(self.transformer_blocks)]
                if isinstance(cache, q21_mod.PrefixCache)
                else list(self.transformer_blocks)
            )
            prefetch_queue = mp.make_prefetch_queue(units, x.device, transformer_options)
            mp.malloc_graph_begin(x.device)
            try:
                for i, block in enumerate(self.transformer_blocks):
                    mp.prefetch_queue_pop(prefetch_queue, x.device, block, dtype, malloc_scope="block")
                    transformer_options["block_index"] = i
                    with cache.layer(i, x.device, write=not cached) if isinstance(cache, q21_mod.PrefixCache) else contextlib.nullcontext():
                        if cache is not None:
                            with mp.pause_malloc_graph():
                                prefix_attn = q21_mod.block_causal_attention(segments[:-1], transformer_options, cache, i, prefix_states.shape[1])
                                prefix_states = block(prefix_states, mod, prefix_pe, prefix_attn, prefix_states.shape[1], transformer_options)
                            prefix_k, prefix_v = cache.take(i, x.device, dtype, B).unbind(1)
                            attn_fn = q21_mod.prefix_cached_attention(prefix_k, prefix_v, transformer_options)
                        else:
                            attn_fn = q21_mod.block_causal_attention(segments, transformer_options, cache, i, prefix_len)
                        hidden_states = block(hidden_states, mod, pe, attn_fn, prefix_len, transformer_options)
                        if cache is not None:
                            del attn_fn, prefix_k, prefix_v
            finally:
                with contextlib.suppress(Exception):
                    mp.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope="block")
                with contextlib.suppress(Exception):
                    mp.malloc_graph_end()
            if isinstance(cache, q21_mod.PrefixCache) and not cached:
                cache.finish(key)
            hidden_states = self.norm_out(hidden_states[:, prefix_len:], temb[:-1])
            hidden_states = self.proj_out(hidden_states)
            return hidden_states.transpose(1, 2).reshape(B, self.out_channels, H, W)

        hidden_states = hidden_states[:, prefix_len:].contiguous()
        pe = pe[:, prefix_len:].contiguous()
        transformer_options["total_blocks"] = len(self.transformer_blocks)
        transformer_options["block_type"] = "single"
        units = list(self.transformer_blocks)
        prefetch_queue = mp.make_prefetch_queue(units, x.device, transformer_options)
        mp.malloc_graph_begin(x.device)
        try:
            (_, s1_t), (_, g1_t), (_, s2_t), (_, g2_t), _ = mod
            slot_buf = None
            static_mod = None
            static_attn = None
            g_key = None
            cur_block = None

            def _block_core():
                out_x = cur_block(slot_buf["x"], static_mod, slot_buf["pe"], static_attn, 0, transformer_options)
                if out_x.data_ptr() != slot_buf["x"].data_ptr():
                    slot_buf["x"].copy_(out_x)

            rs_lib = get_rust_lib()
            for i, block in enumerate(self.transformer_blocks):
                transformer_options["block_index"] = i
                cur_block = block
                with cache.layer(i, x.device, write=False) if isinstance(cache, q21_mod.PrefixCache) else contextlib.nullcontext():
                    prefix_k, prefix_v = cache.take(i, x.device, dtype, B).unbind(1)
                    if not isinstance(cache, q21_mod.PrefixCache):
                        cache.prefetch(i + 1, x.device, dtype)

                    if slot_buf is None:
                        slot_buf = _get_static_slot(
                            x.device, dtype,
                            tuple(hidden_states.shape),
                            tuple(prefix_k.shape),
                            tuple(s1_t.shape),
                            tuple(pe.shape),
                        )
                        slot_buf["x"].copy_(hidden_states)
                        slot_buf["s1"].copy_(s1_t)
                        slot_buf["g1"].copy_(g1_t)
                        slot_buf["s2"].copy_(s2_t)
                        slot_buf["g2"].copy_(g2_t)
                        slot_buf["pe"].copy_(pe)
                        static_mod = (
                            (slot_buf["s1"], slot_buf["s1"]),
                            (slot_buf["g1"], slot_buf["g1"]),
                            (slot_buf["s2"], slot_buf["s2"]),
                            (slot_buf["g2"], slot_buf["g2"]),
                            slot_buf["zero"],
                        )
                        static_attn = q21_mod.prefix_cached_attention(slot_buf["pk"], slot_buf["pv"], transformer_options)
                        g_key = (tuple(hidden_states.shape), tuple(slot_buf["pk"].shape))

                    slot_buf["pk"].copy_(prefix_k)
                    slot_buf["pv"].copy_(prefix_v)
                    del prefix_k, prefix_v

                cur_graph = getattr(block, "_comfy_graph", None)
                if cur_graph is not None and cur_graph.get("sm89_gkey") != g_key:
                    g_map = getattr(block, "_sm89_graph_map", None)
                    if g_map is None:
                        g_map = {}
                        block._sm89_graph_map = g_map
                        _GRAPH_MAP_MODULES.add(block)
                    if cur_graph.get("sm89_gkey") is not None:
                        g_map[cur_graph["sm89_gkey"]] = cur_graph
                    if g_key in g_map:
                        block._comfy_graph = g_map[g_key]
                    else:
                        del block._comfy_graph

                had_graph = getattr(block, "_comfy_graph", None) is not None
                mp.prefetch_queue_pop(
                    prefetch_queue, x.device, block, dtype,
                    core=_block_core, enable_graph=True, malloc_scope="block",
                )
                new_graph = getattr(block, "_comfy_graph", None)
                if new_graph is not None:
                    new_graph["sm89_gkey"] = g_key
                    if had_graph:
                        rs_lib.sm89_rs_stat_inc(STAT_CUDA_GRAPH_HITS, 1)
                else:
                    block._sm89_graph_attempts = getattr(block, "_sm89_graph_attempts", 0) + 1
                    _GRAPH_MAP_MODULES.add(block)
                hidden_states = slot_buf["x"]
        finally:
            with contextlib.suppress(Exception):
                mp.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope="block")
            with contextlib.suppress(Exception):
                mp.malloc_graph_end()
        hidden_states = self.norm_out(hidden_states, temb[:-1])
        hidden_states = self.proj_out(hidden_states)
        return hidden_states.transpose(1, 2).reshape(B, self.out_channels, H, W)

    q21_mod.QwenImage21Transformer2DModel._forward = ptx_q21_forward

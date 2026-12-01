# SPDX-License-Identifier: Apache-2.0
"""Layer-sharded NPU MLA KV cache pool for context-parallel prefill.

NPU counterpart of ``sglang.srt.mem_cache.dsa_cache_layer_split.LayerSplitDSATokenToKVPool``:
splits the DSA MLA KV/indexer cache layers across context-parallel (CP) ranks so
each rank only materializes the layers it owns, reducing per-rank KV memory.
When a rank needs to read a layer it does not own, the owning rank broadcasts
that layer's buffer into a full-size per-rank remote scratch tensor.
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.hardware_backend.npu.memory_pool_npu import (
    NPUDSATokenToKVPool,
    NPUMLATokenToKVPool,
)
from sglang.srt.layers.cp.utils import get_layer_owner, get_layer_shard_range
from sglang.srt.mem_cache.memory_pool import unwrap_write_loc
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import is_npu

if is_npu():
    import torch_npu

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.managers.cache_controller import LayerDoneCounter

logger = logging.getLogger(__name__)

# Opt-in, zero-overhead-when-off probe for the owner-broadcast cost.
# Enable with SGLANG_LAYER_SPLIT_PROFILE=1; one log line is emitted per
# forward (the bound setter runs once per forward).
_PROFILE = os.getenv("SGLANG_LAYER_SPLIT_PROFILE", "0") == "1"
_PROBE_KEYS = (
    "kv_bc",
    "kv_bc_rows",
    "kv_bc_ms",
    "kv_wait_ms",
    "kv_store",
    "kv_store_ms",
    "kv_fallback",
    "idx_bc",
    "idx_bc_rows",
    "idx_bc_ms",
    "idx_fallback",
    "set_ms",
    "get_ms",
)
_PROBE = {k: 0 for k in _PROBE_KEYS}


class _ProbeTimer:
    __slots__ = ("key", "t0")

    def __init__(self, key: str):
        self.key = key

    def __enter__(self):
        if _PROFILE:
            self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if _PROFILE:
            _PROBE[self.key] += (time.perf_counter() - self.t0) * 1000.0


def flush_split_probe(pool=None, bound: int = -1) -> None:
    """Log and reset the per-forward broadcast counters (no-op when disabled)."""
    if not _PROFILE or not any(_PROBE.values()):
        return
    logger.info(
        "LAYER_SPLIT_PROBE bound=%d cap=%d kv_bc=%d kv_rows=%d kv_bc_ms=%.1f "
        "kv_wait_ms=%.1f store=%d store_ms=%.1f kv_fallback=%d idx_bc=%d "
        "idx_rows=%d idx_bc_ms=%.1f idx_fallback=%d "
        "remote_store=%s",
        bound,
        getattr(pool, "_kv_capacity_tokens", 0),
        _PROBE["kv_bc"],
        _PROBE["kv_bc_rows"],
        _PROBE["kv_bc_ms"],
        _PROBE["kv_wait_ms"],
        _PROBE["kv_store"],
        _PROBE["kv_store_ms"],
        _PROBE["kv_fallback"],
        _PROBE["idx_bc"],
        _PROBE["idx_bc_rows"],
        _PROBE["idx_bc_ms"],
        _PROBE["idx_fallback"],
        getattr(pool, "_remote_store_supported", lambda: None)(),
    )
    for k in _PROBE_KEYS:
        _PROBE[k] = 0


class LayerSplitNPUMLATokenToKVPool(NPUMLATokenToKVPool):
    """NPU MLA KV pool that shards layers across CP ranks with owner-broadcast reads.

    Layout: ``k_buffer``/``v_buffer`` (and the indexer buffers) keep their stacked
    layer-first shape, but dim 0 holds only the *owned* layers; ``_kv_local_offset``
    rebases a global layer id onto the owned rows. Reads of non-owned layers
    broadcast the owner's layer buffer into the dedicated ``remote_*`` scratch
    tensors.
    """

    def __init__(
        self,
        *args,
        layer_shard_rank: int,
        layer_shard_size: int,
        **kwargs,
    ):
        assert layer_shard_rank is not None and layer_shard_size > 1, (
            "LayerSplitNPUMLATokenToKVPool requires layer_shard_size > 1"
        )
        self.layer_shard_rank = layer_shard_rank
        self.layer_shard_size = layer_shard_size
        self.layer_shard_enabled = True
        super().__init__(*args, **kwargs)
        # First global layer index owned by this rank (used by PD transfer to
        # label the contiguous owned-buffer range).
        self.layer_shard_start = self.start_layer + self._owned_local_layer_range()[0]

    def _owned_local_layer_range(self) -> tuple[int, int]:
        # host_pool_config.py addresses the split-pool root through the
        # mem_cache backend's method name, so the NPU class must expose it
        # too when hicache is combined with split.
        return get_layer_shard_range(
            self.layer_shard_rank, self.layer_shard_size, self.layer_num
        )

    def _is_local_layer_owned(self, local_layer_id: int) -> bool:
        owned_start, owned_end = self._owned_local_layer_range()
        return owned_start <= local_layer_id < owned_end

    def _is_layer_owned(self, layer_id: int) -> bool:
        return self._is_local_layer_owned(layer_id - self.start_layer)

    def _get_layer_owner_rank(self, layer_id: int) -> int:
        return get_layer_owner(
            layer_id - self.start_layer, self.layer_shard_size, self.layer_num
        )

    def _log_layer_shard_plan(self) -> None:
        partitions = []
        for rank in range(self.layer_shard_size):
            st, ed = get_layer_shard_range(rank, self.layer_shard_size, self.layer_num)
            partitions.append(f"r{rank}:[{st},{ed})")
        my_start, my_end = self._owned_local_layer_range()
        logger.info(
            "Layer shard plan (continuous, NPU): "
            f"pool={type(self).__name__}, layer_num={self.layer_num}, shard_size={self.layer_shard_size}, "
            f"rank={self.layer_shard_rank}, local=[{my_start},{my_end}), "
            f"global=[{self.start_layer + my_start},{self.start_layer + my_end}), "
            f"partitions={'; '.join(partitions)}"
        )

    def _create_buffers(self):
        self._log_layer_shard_plan()
        if self.enable_sparsity_driven_kv_offload:
            raise ValueError(
                "--enable-dsa-cache-layer-split is incompatible with "
                "sparsity-driven KV offload"
            )
        owned_start, owned_end = self._owned_local_layer_range()
        num_owned = owned_end - owned_start
        # Rebuild the indexer bookkeeping over owned layers only: the base
        # read/write paths resolve index buffers via _get_indexer_slot and
        # iterate self.indexer_layer_ids for transfer/state metadata.
        self.indexer_layer_ids = tuple(
            layer_id
            for layer_id in self.indexer_layer_ids
            if owned_start <= layer_id - self.start_layer < owned_end
        )
        self.num_indexer_layers = len(self.indexer_layer_ids)
        self.indexer_layer_id_to_slot = {
            layer_id: slot for slot, layer_id in enumerate(self.indexer_layer_ids)
        }
        # Delegate the owned-layer allocation to the base implementation. It
        # owns the per-config dtypes (modelslim fp8 latent / bf16 rope /
        # indexer store dtype), the pooled index page count
        # (index_size // (index_page_size * index_kpool)) and the optional
        # indexer scale buffer. Re-implementing it here let those drift, which
        # silently corrupts non-owned layer reads.
        super()._create_buffers()
        kv_pages = self.k_buffer.shape[1]
        index_pages = (
            0 if self.index_k_buffer is None else self.index_k_buffer.shape[1]
        )
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            # Full-size remote scratch per buffer type, refreshed by the
            # owner-broadcast whenever a non-owned layer is read. K and V
            # live in ONE flat byte allocation (one allocation, two dtype
            # views); dtypes come from the owned buffers so scratch reads and
            # writes stay byte-compatible with the base pool.
            _k_dtype = self.k_buffer.dtype
            _v_dtype = self.v_buffer.dtype
            _k_bytes = (
                kv_pages * self.page_size * self.kv_cache_dim * _k_dtype.itemsize
            )
            _v_bytes = (
                kv_pages * self.page_size * self.kr_cache_dim * _v_dtype.itemsize
            )
            self.remote_kv_all = torch.empty(
                _k_bytes + _v_bytes, dtype=torch.uint8, device=self.device
            )
            self.remote_k_buffer = (
                self.remote_kv_all[:_k_bytes]
                .view(_k_dtype)
                .view(kv_pages, self.page_size, 1, self.kv_cache_dim)
            )
            self.remote_v_buffer = (
                self.remote_kv_all[_k_bytes:]
                .view(_v_dtype)
                .view(kv_pages, self.page_size, 1, self.kr_cache_dim)
            )
            self._v_dtype = _v_dtype
            self._kv_capacity_tokens = kv_pages * self.page_size
            self.remote_index_k_buffer = None
            self.remote_index_k_scale_buffer = None
            if self.index_k_buffer is not None:
                self.remote_index_k_buffer = torch.empty(
                    (index_pages, self.index_page_size, 1, self.index_head_dim),
                    dtype=self.index_k_buffer.dtype,
                    device=self.device,
                )
                if self.index_k_scale_buffer is not None:
                    self.remote_index_k_scale_buffer = torch.empty(
                        (index_pages, self.index_page_size, 1),
                        dtype=self.index_k_scale_buffer.dtype,
                        device=self.device,
                    )

        self.remote_kv_layer_id: Optional[int] = None
        self.remote_index_layer_id: Optional[int] = None
        self.pending_remote_kv_layer_id: Optional[int] = None
        self.pending_remote_kv_broadcast = False
        self.pending_remote_index_layer_id: Optional[int] = None
        self.pending_remote_index_broadcast = False
        # Async kick handles (torch.distributed Work) for the in-flight
        # prefix broadcasts.
        self.pending_kv_works: list = []
        self.pending_index_works: list = []
        # Row-space bound of the current kick's broadcast: rows [0, bound)
        # below the batch's patch-write region.
        self._kv_used_bound = 0
        self._idx_used_bound = 0
        # Bound of the rows the current forward references, set once per
        # forward by the attention backend. Get-time fallback broadcasts would
        # otherwise copy the whole pool (millions of rows) per layer.
        self.forward_row_bound = 0

    def set_forward_row_bound(self, bound: int) -> None:
        """Limit this forward's owner broadcasts to its live cache rows."""
        flush_split_probe(self, int(bound))
        self.forward_row_bound = max(int(bound), 0)

    def get_kv_size_bytes(self):
        # Scratch storage is persistent and must be included in memory reports.
        size = super().get_kv_size_bytes()
        for name in (
            "remote_kv_all",
            "remote_index_k_buffer",
            "remote_index_k_scale_buffer",
        ):
            buffer = getattr(self, name, None)
            if buffer is not None:
                size += buffer.nbytes
        return size

    def _kv_local_offset(self, layer_id: int) -> int:
        owned_start, _ = self._owned_local_layer_range()
        return layer_id - self.start_layer - owned_start

    def _kv_buffer_layer_num(self) -> int:
        # Base allocation sizes dim 0 from this hook; the split pool keeps only
        # the owned layers (see NPUMLATokenToKVPool._kv_buffer_layer_num).
        owned_start, owned_end = self._owned_local_layer_range()
        return owned_end - owned_start

    def _kv_buffer_layer_ids(self) -> range:
        owned_start, owned_end = self._owned_local_layer_range()
        return range(self.start_layer + owned_start, self.start_layer + owned_end)

    def _kv_slice_tokens(self, used_bound: Optional[int]) -> int:
        """Row-space slice of the remote scratches for a bound.
        The bound is POOL ROWS (token-major flat rows).
        """
        if not used_bound or used_bound <= 0:
            return self._kv_capacity_tokens
        return min(used_bound, self._kv_capacity_tokens)

    def _broadcast_kv_from_owner(self, layer_id: int, used_bound: Optional[int] = None):
        """Broadcast K and V token rows [0, slice_tokens) from the owner."""
        slice_tokens = self._kv_slice_tokens(used_bound)
        if _PROFILE:
            _PROBE["kv_bc"] += 1
            _PROBE["kv_bc_rows"] += slice_tokens
        owner_rank = self._get_layer_owner_rank(layer_id)
        offset = self._kv_local_offset(layer_id)
        cp_group = get_parallel().attn_cp_group
        # torch.distributed expects the *global* rank of the source.
        src = cp_group.ranks[owner_rank]
        owned = self.layer_shard_rank == owner_rank
        k_buf = (
            self.k_buffer[offset] if owned else self.remote_k_buffer
        ).view(-1, self.kv_cache_dim)[:slice_tokens]
        with _ProbeTimer("kv_bc_ms"):
            works = [
                torch.distributed.broadcast(
                    k_buf, src=src, group=cp_group.device_group, async_op=True
                ),
            ]
        # Layouts that carry the rope inside the main KV record (e.g. GLM's
        # modelslim scheme) keep a 0-width V buffer; skip its broadcast.
        # kr_cache_dim is config-only, so every rank skips identically and
        # the broadcast stays paired across the CP group.
        if self.kr_cache_dim > 0:
            v_buf = (
                self.v_buffer[offset] if owned else self.remote_v_buffer
            ).view(-1, self.kr_cache_dim)[:slice_tokens]
            works.append(
                torch.distributed.broadcast(
                    v_buf, src=src, group=cp_group.device_group, async_op=True
                )
            )
        return works

    def _broadcast_buffer_from_owner(
        self,
        buf: torch.Tensor,
        layer_id: int,
        src_buf: Optional[torch.Tensor] = None,
    ):
        """Broadcast one layer's buffer from its owner into ``buf`` (scratch)."""
        owner_rank = self._get_layer_owner_rank(layer_id)
        if self.layer_shard_rank == owner_rank:
            assert src_buf is not None
            if buf.data_ptr() != src_buf.data_ptr():
                buf.copy_(src_buf)
        cp_group = get_parallel().attn_cp_group
        # Use the CP group's HCCL device group.
        # torch.distributed expects the *global* rank of the source.
        work = torch.distributed.broadcast(
            buf,
            src=cp_group.ranks[owner_rank],
            group=cp_group.device_group,
            async_op=True,
        )
        return work

    def _maybe_view_dtype(self, buffer: torch.Tensor) -> torch.Tensor:
        if self.store_dtype != self.dtype:
            return buffer.view(self.dtype)
        return buffer

    def _finalize_pending_kv_broadcast(
        self, *, set_remote_layer_id: bool = True, wait_works: bool = True
    ) -> None:
        if not self.pending_remote_kv_broadcast:
            return
        # Wait the async kick handles before any main-stream use of the
        # scratch (set-side scatter / get-side read) or of the owner's src
        # buffer (the layer set overwrites the broadcast's source).
        if wait_works:
            with _ProbeTimer("kv_wait_ms"):
                for w in self.pending_kv_works:
                    if w is not None:
                        w.wait()
        self.pending_kv_works = []
        self.pending_remote_kv_broadcast = False
        if set_remote_layer_id and self.pending_remote_kv_layer_id is not None:
            self.remote_kv_layer_id = self.pending_remote_kv_layer_id
        self.pending_remote_kv_layer_id = None

    def _finalize_pending_index_broadcast(
        self, *, set_remote_layer_id: bool = True, wait_works: bool = True
    ) -> None:
        if not self.pending_remote_index_broadcast:
            return
        if wait_works:
            for w in self.pending_index_works:
                if w is not None:
                    w.wait()
        self.pending_index_works = []
        self.pending_remote_index_broadcast = False
        if set_remote_layer_id and self.pending_remote_index_layer_id is not None:
            self.remote_index_layer_id = self.pending_remote_index_layer_id
        self.pending_remote_index_layer_id = None

    def prefetch_index_k_buffer(
        self, layer_id: int, used_bound: Optional[int] = None
    ) -> None:
        """Kick off an owner-broadcast of ``layer_id``'s index-K scratch.

        Skipped for quant indexers: the fp32 scale rows are not covered
        by the patch-write path, so those configs keep the get-time broadcast.
        """
        if (
            self.remote_index_k_buffer is None
            or self.remote_index_k_scale_buffer is not None
        ):
            return
        if self.remote_index_layer_id == layer_id:
            return
        if self.pending_remote_index_broadcast:
            if self.pending_remote_index_layer_id == layer_id:
                return
            self._finalize_pending_index_broadcast(
                set_remote_layer_id=False, wait_works=False
            )
        # Same assign-not-max as the KV bound: row-space, per-chunk correct.
        self._idx_used_bound = used_bound or 0
        work = self._broadcast_index_from_owner(layer_id)
        self.pending_index_works = [work]
        self.pending_remote_index_layer_id = layer_id
        self.pending_remote_index_broadcast = True

    def _broadcast_index_from_owner(self, layer_id: int, full: bool = False):
        """Owner-broadcast of the index-K scratch, sliced to the live rows."""
        head_dim = self.index_head_dim
        cap_elems = self.remote_index_k_buffer.numel()
        cap_tokens = cap_elems // head_dim
        if not full and self._idx_used_bound > 0:
            # _idx_used_bound is a token-row bound, while the index cache holds
            # one row per index_kpool tokens. Round up so the partially filled
            # pool at the boundary is included.
            index_rows = (
                self._idx_used_bound + self.index_kpool - 1
            ) // self.index_kpool
            n_tok = min(index_rows, cap_tokens)
        else:
            n_tok = cap_tokens
        n_elems = n_tok * head_dim
        if _PROFILE:
            _PROBE["idx_bc"] += 1
            _PROBE["idx_bc_rows"] += n_tok
        owner_rank = self._get_layer_owner_rank(layer_id)
        if self.layer_shard_rank == owner_rank:
            slot = self.indexer_layer_id_to_slot.get(layer_id)
            buf = self.index_k_buffer[slot].view(-1)[:n_elems]
        else:
            buf = self.remote_index_k_buffer.view(-1)[:n_elems]
        cp_group = get_parallel().attn_cp_group
        with _ProbeTimer("idx_bc_ms"):
            return torch.distributed.broadcast(
                buf,
                src=cp_group.ranks[owner_rank],
                group=cp_group.device_group,
                async_op=True,
            )

    def prefetch_kv_buffer(
        self,
        layer_id: int,
        layer_transfer_counter: Optional[LayerDoneCounter] = None,
        layer_transfer_idx: Optional[int] = None,
        used_bound: Optional[int] = None,
    ) -> None:
        """Kick off an owner-broadcast of ``layer_id``'s latent KV.

        One layer ahead of the read. This is the prefix-row delivery of the
        patch-write scheme: the broadcast carries the owner's pre-write bytes
        (prefix rows correct, this forward's new-token rows stale), and the
        layer's ``set_kv_buffer`` (``cp_gathered_chunk=True``) scatters the
        CP-gathered new rows on top and registers the layer so the get skips
        the broadcast entirely. Without the set-side patch-write the pending
        copy is discarded and the get falls back to the synchronous
        broadcast.
        """
        if self.remote_kv_layer_id == layer_id:
            return
        if self.pending_remote_kv_broadcast:
            if self.pending_remote_kv_layer_id == layer_id:
                return
            self._finalize_pending_kv_broadcast(
                set_remote_layer_id=False, wait_works=False
            )

        if layer_transfer_counter is not None and layer_transfer_idx is not None:
            layer_transfer_counter.wait_until(layer_transfer_idx)
        self._kv_used_bound = used_bound or 0
        works = self._broadcast_kv_from_owner(layer_id, self._kv_used_bound)
        self.pending_kv_works = works
        self.pending_remote_kv_layer_id = layer_id
        self.pending_remote_kv_broadcast = True

    def _ensure_remote_layer(self, layer_id: int) -> None:
        """Synchronously materialize ``layer_id`` in the remote scratch if remote."""
        if self.pending_remote_kv_broadcast:
            self._finalize_pending_kv_broadcast(
                set_remote_layer_id=self.pending_remote_kv_layer_id == layer_id
            )
        if self.remote_kv_layer_id == layer_id:
            return
        if _PROFILE:
            _PROBE["kv_fallback"] += 1
        # Fallback materialization: wait immediately, the caller reads the
        # scratch right after this returns.
        with _ProbeTimer("kv_wait_ms"):
            for _w in self._broadcast_kv_from_owner(
                layer_id, self.forward_row_bound or None
            ):
                _w.wait()
        self.remote_kv_layer_id = layer_id

    def _ensure_remote_index_layer(self, layer_id: int) -> None:
        """Materialize ``layer_id``'s indexer rows on every rank (paired broadcast)."""
        if self.pending_remote_index_broadcast:
            # Adopt the in-flight kick when it targets this layer: discarding
            # it and re-broadcasting synchronously paid for the same rows twice.
            self._finalize_pending_index_broadcast(
                set_remote_layer_id=self.pending_remote_index_layer_id == layer_id
            )
        if self.remote_index_layer_id == layer_id:
            return
        if self.remote_index_k_buffer is None:
            return
        if _PROFILE:
            _PROBE["idx_fallback"] += 1
        scale_src = None
        if self._is_layer_owned(layer_id):
            slot = self.indexer_layer_id_to_slot.get(layer_id)
            if slot is not None and self.index_k_scale_buffer is not None:
                scale_src = self.index_k_scale_buffer[slot]
        self._idx_used_bound = self.forward_row_bound
        with _ProbeTimer("kv_wait_ms"):
            self._broadcast_index_from_owner(
                layer_id, full=not self.forward_row_bound
            ).wait()
        if self.remote_index_k_scale_buffer is not None:
            self._broadcast_buffer_from_owner(
                self.remote_index_k_scale_buffer, layer_id, scale_src
            ).wait()
        self.remote_index_layer_id = layer_id

    def get_kv_buffer(self, *args, **kwargs):
        if not _PROFILE:
            return self._get_kv_buffer_impl(*args, **kwargs)
        t0 = time.perf_counter()
        try:
            return self._get_kv_buffer_impl(*args, **kwargs)
        finally:
            _PROBE["get_ms"] += (time.perf_counter() - t0) * 1000.0

    def _get_kv_buffer_impl(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
        self._raise_if_native_kv_cache_disabled()
        self._ensure_remote_layer(layer_id)
        if self._is_layer_owned(layer_id):
            return super().get_kv_buffer(layer_id)
        # The remote scratch mirrors one layer's [pages, page_size, ...]
        # allocation, so the KPool-compress physical view applies to it too.
        # No dtype view here: the base get_kv_buffer returns the stored bytes.
        k, v = self._kpool_physical_kv_view(
            self.remote_k_buffer, self.remote_v_buffer
        )
        return k, v

    def get_key_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
        self._raise_if_native_kv_cache_disabled()
        self._ensure_remote_layer(layer_id)
        if self._is_layer_owned(layer_id):
            return super().get_key_buffer(layer_id)
        return self._maybe_view_dtype(self.remote_k_buffer)

    def get_value_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
        self._raise_if_native_kv_cache_disabled()
        self._ensure_remote_layer(layer_id)
        if self._is_layer_owned(layer_id):
            return super().get_value_buffer(layer_id)
        return self._maybe_view_dtype(self.remote_v_buffer)

    def set_kv_buffer(self, *args, **kwargs):
        if not _PROFILE:
            return self._set_kv_buffer_impl(*args, **kwargs)
        t0 = time.perf_counter()
        try:
            return self._set_kv_buffer_impl(*args, **kwargs)
        finally:
            _PROBE["set_ms"] += (time.perf_counter() - t0) * 1000.0

    def _set_kv_buffer_impl(
        self,
        layer: RadixAttention,
        loc_info: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        cp_gathered_full: bool = False,
        cp_gathered_chunk: bool = False,
    ):
        layer_id = layer.layer_id
        prefix_broadcast_pending = (
            self.pending_remote_kv_broadcast
            and self.pending_remote_kv_layer_id == layer_id
        )
        had_remote_copy = self.remote_kv_layer_id == layer_id
        # Consume/invalidate the pending remote copy on EVERY rank
        # (before the owned-only early return), so the follow-up get-time
        # broadcast decision stays paired across the CP group. A write
        # this layer must re-broadcast on both ranks.
        if self.pending_remote_kv_layer_id == layer_id:
            self._finalize_pending_kv_broadcast(set_remote_layer_id=False)
        if self.remote_kv_layer_id == layer_id:
            self.remote_kv_layer_id = None
        if (
            cp_gathered_full
            or (cp_gathered_chunk and (prefix_broadcast_pending or had_remote_copy))
        ) and self._remote_store_supported():
            if self._is_layer_owned(layer_id):
                super().set_kv_buffer(layer, loc_info, cache_k, cache_v)
                self.remote_kv_layer_id = layer_id
            else:
                with _ProbeTimer("kv_store_ms"):
                    _PROBE["kv_store"] += 1
                    self._store_remote_copy(layer, loc_info, cache_k, cache_v)
            return
        if not self._is_layer_owned(layer_id):
            return
        super().set_kv_buffer(layer, loc_info, cache_k, cache_v)

    def _remote_store_supported(self) -> bool:
        """Whether the remote scratch can be seeded by the CP gather path.

        Must be config-only (identical on every rank) so the get-time
        broadcast decision stays paired across the CP group.
        """
        return not (self.use_combined_kv_buffer or self.use_fia_nz)

    def _store_remote_copy(
        self,
        layer: RadixAttention,
        loc_info: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ) -> None:
        """Cache a CP-gathered full-sequence copy into the remote scratch."""
        if self.use_combined_kv_buffer or self.use_fia_nz:
            return
        loc, _, _ = unwrap_write_loc(loc_info)
        if self.dsa_kv_cache_store_c8:
            if cache_v is None:
                cache_k, cache_v = cache_k.split(
                    [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
                )
            packed = self._pack_dsa_quant_kv_cache(cache_k, cache_v)
            torch_npu.npu_scatter_nd_update_(
                self.remote_k_buffer.view(-1, 1, self.kv_cache_dim),
                loc.view(-1, 1),
                packed.view(-1, 1, self.kv_cache_dim),
            )
        else:
            if cache_v is None:
                cache_k, cache_v = cache_k.split(
                    [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
                )
            modelslim_kv_scheme = getattr(layer, "scheme", None)
            if modelslim_kv_scheme is not None:
                cache_k, cache_v, _ = modelslim_kv_scheme.quantize_cache(
                    cache_k, cache_v
                )
            elif cache_k.dtype != self.dtype:
                cache_k = cache_k.to(self.dtype)
                cache_v = cache_v.to(self.dtype)
            if self.store_dtype != self.dtype:
                cache_k = cache_k.view(self.store_dtype)
                cache_v = cache_v.view(self.store_dtype)
            torch_npu.npu_scatter_nd_update_(
                self.remote_k_buffer.view(-1, 1, self.kv_lora_rank),
                loc.view(-1, 1),
                cache_k.view(-1, 1, self.kv_lora_rank),
            )
            # Same guard as the base _set_kv_buffer_npu: layouts that carry
            # the rope inside the main KV record report qk_rope_head_dim == 0
            # and allocate a 0-width v buffer.
            if self.qk_rope_head_dim > 0:
                torch_npu.npu_scatter_nd_update_(
                    self.remote_v_buffer.view(-1, 1, self.qk_rope_head_dim),
                    loc.view(-1, 1),
                    cache_v.view(-1, 1, self.qk_rope_head_dim),
                )
        self.remote_kv_layer_id = layer.layer_id

    def set_index_k_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        cp_gathered_full: bool = False,
        cp_gathered_chunk: bool = False,
    ):
        prefix_broadcast_pending = (
            self.pending_remote_index_broadcast
            and self.pending_remote_index_layer_id == layer_id
        )
        had_remote_copy = self.remote_index_layer_id == layer_id
        if self.pending_remote_index_layer_id == layer_id:
            self._finalize_pending_index_broadcast(set_remote_layer_id=False)
        # A write invalidates any cached remote copy before the owned-only
        # early return, so the next read re-broadcasts on every rank.
        self.invalidate_index_layer(layer_id)
        if (
            cp_gathered_full
            or (cp_gathered_chunk and (prefix_broadcast_pending or had_remote_copy))
        ) and self._remote_index_store_supported():
            if self._is_layer_owned(layer_id):
                super().set_index_k_buffer(layer_id, loc, index_k)
                self.remote_index_layer_id = layer_id
            else:
                self._store_remote_index_copy(layer_id, loc, index_k)
            return
        if not self._is_layer_owned(layer_id):
            return
        super().set_index_k_buffer(layer_id, loc, index_k)

    def _remote_index_store_supported(self) -> bool:
        # The quant indexer keeps a separate fp32 scale row per token that
        # the scratch store below does not handle; quant configs keep the
        # broadcast path. Config-only so the get-time broadcast decision
        # stays paired across the CP group.
        return self.remote_index_k_scale_buffer is None

    def _store_remote_index_copy(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
    ) -> None:
        """Cache a CP-gathered full-sequence index row copy into the remote
        scratch, so the follow-up get_index_k_buffer read hits
        ``remote_index_layer_id`` instead of issuing a synchronous owner
        broadcast."""
        # Mirror the base set_index_k_buffer dtype/quant handling: the remote
        # scratch has the indexer's own store dtype, which is not necessarily
        # the main KV dtype (int8 indexer under a bf16 KV).
        if self.indexer_kv_store_int8:
            assert index_k.dtype == self.index_k_store_dtype, (
                f"index_k.dtype has to be {self.index_k_store_dtype=} "
                f"but it is {index_k.dtype=}"
            )
        elif self.index_k_store_dtype != self.store_dtype:
            index_k = index_k.to(self.index_k_store_dtype)
        else:
            if index_k.dtype != self.dtype:
                index_k = index_k.to(self.dtype)
            if self.store_dtype != self.dtype:
                index_k = index_k.view(self.store_dtype)
        torch_npu.npu_scatter_nd_update_(
            self.remote_index_k_buffer.view(-1, 1, self.index_head_dim),
            loc.view(-1, 1),
            index_k.view(-1, 1, self.index_head_dim),
        )
        self.remote_index_layer_id = layer_id

    def set_index_k_scale_buffer(self, layer_id: int, loc, scale):
        self.invalidate_index_layer(layer_id)
        if not self._is_layer_owned(layer_id):
            return
        super().set_index_k_scale_buffer(layer_id, loc, scale)

    def get_index_k_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
        if self.index_k_buffer is None:
            raise RuntimeError("NPU MLA index KV cache is not allocated.")
        # Every rank (owner included) goes through the broadcastable path so the
        # HCCL broadcast is paired across the CP group.
        self._ensure_remote_index_layer(layer_id)
        if self._is_layer_owned(layer_id):
            return super().get_index_k_buffer(layer_id)
        # Same dtype-view rule as the base get_index_k_buffer: only an indexer
        # that follows the main KV's byte store is viewed back to the KV dtype.
        if self.index_k_store_dtype == self.store_dtype != self.dtype:
            return self.remote_index_k_buffer.view(self.dtype)
        return self.remote_index_k_buffer

    def get_index_k_scale_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
        self._ensure_remote_index_layer(layer_id)
        if self._is_layer_owned(layer_id):
            return super().get_index_k_scale_buffer(layer_id)
        return self.remote_index_k_scale_buffer

    def invalidate_index_layer(self, layer_id: int) -> None:
        if self.remote_index_layer_id == layer_id:
            self.remote_index_layer_id = None

    def invalidate_index_buffer_for_layer(self, layer_id: int) -> None:
        # The kpool write paths (dsa_indexer_kpool / ascend backend) write the
        # GET'd index buffer in place, bypassing set_index_k_buffer's
        # invalidation. For a non-owned layer that buffer is the remote
        # scratch, which can go stale after owner-side radix moves or slot
        # reuse (the cached layer id would skip the next owner-broadcast).
        # Wait out any in-flight prefetch broadcast first (a late completion
        # would otherwise overwrite the fresh post-write scratch), then drop
        # the cached state so the next read re-broadcasts. All ranks execute
        # the same write plans, so the wait/skip stays paired.
        if self.pending_remote_index_broadcast:
            self._finalize_pending_index_broadcast(
                set_remote_layer_id=False, wait_works=True
            )
        self.remote_index_layer_id = None

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        if tgt_loc.numel() == 0:
            return
        tgt_flat = tgt_loc.view(-1).long()
        src_flat = src_loc.view(-1).long()
        for offset in range(self.k_buffer.shape[0]):
            self.k_buffer[offset][tgt_flat] = self.k_buffer[offset][src_flat]
            self.v_buffer[offset][tgt_flat] = self.v_buffer[offset][src_flat]
        if self.index_k_buffer is not None:
            # Index rows are pooled: token loc maps to loc // index_kpool
            # (page_size is a multiple of index_kpool, so this matches the
            # write plan's row space). Dedup like the base cpu-copy paths.
            index_tgt_flat = torch.unique_consecutive(tgt_flat // self.index_kpool)
            index_src_flat = torch.unique_consecutive(src_flat // self.index_kpool)
            for slot in range(self.index_k_buffer.shape[0]):
                self.index_k_buffer[slot][index_tgt_flat] = self.index_k_buffer[slot][
                    index_src_flat
                ]
                if self.index_k_scale_buffer is not None:
                    self.index_k_scale_buffer[slot][index_tgt_flat] = (
                        self.index_k_scale_buffer[slot][index_src_flat]
                    )

    def get_kv_transfer_layer_span(self, num_entries: int) -> int:
        """Layer count covered by ``num_entries`` contiguous buf entries.

        ``get_contiguous_buf_infos`` reports one entry per layer per buffer
        group (the groups of ``_get_disagg_buffer_entries``: latent k, non-c8
        v, indexer k, index scale), so the owned layer count is the entry
        count divided by the group count — not the raw entry count.
        """
        groups = 1  # latent k (v stays packed into k in c8 mode)
        if not self.dsa_kv_cache_store_c8:
            groups += 1  # v
        if self.index_head_dim is not None:
            groups += 1  # indexer k
            if self.index_k_scale_buffer is not None:
                groups += 1  # index scale
        assert groups > 0 and num_entries % groups == 0, (
            f"layer-split transfer reported {num_entries} entries, "
            f"not a multiple of {groups} buffer groups"
        )
        return num_entries // groups

    def _mla_native_buffers(self):
        from sglang.srt.mem_cache.device_pool_info import MLASplitBuffers

        # The buffers hold only owned layers (dim 0 == owned layers), so the
        # host pool consumes them positionally without slicing: row i holds
        # owned layer i, addressed in the owned-row space.
        return MLASplitBuffers(
            k=self.k_buffer,
            v=self.v_buffer,
            index_k=self.index_k_buffer,
            index_scales=self.index_k_scale_buffer,
            index_layer_indices=(
                tuple(range(self.index_k_buffer.shape[0]))
                if self.index_k_buffer is not None
                else ()
            ),
            k_width=self.kv_cache_dim,
            v_width=self.kr_cache_dim,
            index_width=self.index_head_dim or 0,
        )

    def _mla_buffer_info(self):
        from sglang.srt.mem_cache.device_pool_info import MLABufferInfo

        info = super()._mla_buffer_info()
        owned = self.k_buffer.shape[0]
        return MLABufferInfo(
            buffers=self._mla_native_buffers(),
            native_buffers=self._mla_native_buffers,
            data_ptrs=None,
            layer_indices=tuple(range(owned)),
            device_layer_num=owned,
            page_size=info.page_size,
            kv_lora_rank=info.kv_lora_rank,
            qk_rope_head_dim=info.qk_rope_head_dim,
            kv_cache_dim=info.kv_cache_dim,
            dtype=info.dtype,
            device=info.device,
            packed_fp8=info.packed_fp8,
        )

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        torch.npu.synchronize()
        buf_of_layers = [
            self._get_cpu_offload_layer_buffers(i)
            if self._is_local_layer_owned(i)
            else []
            for i in range(self.layer_num)
        ]
        uses_global_slots_per_layer = []
        for buffers in buf_of_layers:
            # MLA K/V is rank-local under DCP; replicated indexer buffers keep
            # allocator-global slot identities (same convention as the base pool).
            uses_global_slots_per_layer.append(
                [self.is_draft_worker, self.is_draft_worker]
                + [True] * (len(buffers) - 2)
                if buffers
                else []
            )

        kv_cache_cpu = self._chunk_copy_npu_to_cpu(
            buf_of_layers, indices, uses_global_slots_per_layer
        )
        torch.npu.synchronize()
        return kv_cache_cpu

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        torch.npu.synchronize()
        chunk_size = self.cpu_offloading_chunk_size
        for local_layer_id in range(self.layer_num):
            if not self._is_local_layer_owned(local_layer_id):
                continue
            buffers = self._get_cpu_offload_layer_buffers(local_layer_id)
            for i in range(0, len(indices), chunk_size):
                chunk_indices = indices[i : i + chunk_size]
                chunk = kv_cache_cpu[local_layer_id][i // chunk_size]
                cpu_index = 0
                for buffer, uses_global_slots in zip(
                    buffers,
                    [self.is_draft_worker, self.is_draft_worker]
                    + [True] * (len(buffers) - 2),
                    strict=True,
                ):
                    cpu = chunk[cpu_index]
                    cpu_index += 1
                    target_indices = self._copy_indices_for_buffer(
                        chunk_indices, uses_global_slots
                    )
                    assert cpu.shape[0] == len(target_indices)
                    buffer[target_indices] = cpu.to(buffer.device, non_blocking=True)
        torch.npu.synchronize()


class LayerSplitNPUDSATokenToKVPool(LayerSplitNPUMLATokenToKVPool, NPUDSATokenToKVPool):
    """Hybrid DSA constructor/layout with the NPU layer-split storage contract.

    The DSA constructor translates skipped indexer layers before the common
    NPU MLA constructor calls the split buffer allocator.
    """

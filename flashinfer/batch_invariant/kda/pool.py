# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The per-pool state of the KDA class and its two placements.

An fp32 state pool ``[S, HV, 128, 128]`` passed as ``initial_state`` holds, per slot, the state at the sequence's last
16-token boundary. The class keeps next to it, keyed by the pool tensor, what the pool cannot hold: per (slot, head) the
rows of the open chunk that later rows of the chunk depend on (the decayed-inverse keys in bf16 and fp32, the ``rhs`` and
bf16 ``update`` rows, the rows of ``L``, the running log2 decay prefix), a bf16 copy of the boundary state, the open-row
count and a stamp of the state's first fp32 values that tells a state the caller replaced (a new request in the slot)
from one the class wrote. Two placements compute the class's term:

* the step kernel (:meth:`ExactPool.step`): one launch appends one token per slot and returns its row; the 16th row of a
  chunk commits the next boundary state. Count and stamp are read on the device, so a step needs no host metadata and
  is one node of a captured CUDA graph;
* the chunked prefill on its pinned route (``api._pinned``) for the rows that form whole chunks from a boundary.

``api._append`` appends several tokens per sequence with both: the step kernel up to the next boundary, the prefill
kernel over the whole chunks, the step kernel for the tail. :meth:`ExactPool.span` is the step kernel looping over
several rows per slot in one launch.
"""

from __future__ import annotations

import functools
import math
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..support import unsupported
from .spec import CHUNK, CLASS, GATE_LOG2_E, HEAD_DIM, STAMP

_IO = torch.bfloat16
_Key = Tuple[int, int, Tuple[int, ...], int]
_POOLS: Dict[_Key, Tuple["ExactPool", Any]] = {}
#: Side states an overlapping extent took over from: kept with the buffer, since a captured graph may still write them.
_RETIRED: Dict[_Key, "ExactPool"] = {}


@functools.cache
def _module():
    from ...jit.kda_batch_invariant import gen_kda_batch_invariant_module

    return gen_kda_batch_invariant_module().build_and_load()


def _release(storage: int) -> None:
    for table in (_POOLS, _RETIRED):
        for key in [k for k in table if k[0] == storage]:
            del table[key]


def slot_stride(pool: torch.Tensor) -> int:
    """fp32 elements between the pool's slots: the slot size, or more when the caller's slots are spaced apart."""
    return int(pool.stride(0)) if pool.shape[0] > 1 else math.prod(pool.shape[1:])


def _slots_meet(a: _Key, b: _Key) -> bool:
    """Whether a slot of pool ``a`` shares a value with a slot of pool ``b`` of the same buffer (pools whose slots
    interleave at a common stride, as the layers of a paged cache do, share none)."""
    (_, a_off, a_shape, a_step), (_, b_off, b_shape, b_step) = a, b
    a_len, b_len = math.prod(a_shape[1:]), math.prod(b_shape[1:])
    if (
        a_off >= b_off + (b_shape[0] - 1) * b_step + b_len
        or b_off >= a_off + (a_shape[0] - 1) * a_step + a_len
    ):
        return False
    if a_shape[0] > b_shape[0]:
        return _slots_meet(b, a)
    for i in range(a_shape[0]):
        lo = a_off + i * a_step
        j = min(max((lo - b_off) // b_step, 0), b_shape[0] - 1)
        for cand in (j, j + 1):
            start = b_off + cand * b_step
            if cand < b_shape[0] and lo < start + b_len and start < lo + a_len:
                return True
    return False


def pool_key(pool: torch.Tensor) -> _Key:
    """The identity of a pool: its storage, its offset in it, its shape and its slot stride, so every alias of the
    same extent of one buffer (a full view, a ``detach()``) is the same pool."""
    return (
        pool.untyped_storage()._cdata,
        pool.storage_offset(),
        tuple(pool.shape),
        slot_stride(pool),
    )


def get_pool(pool: torch.Tensor) -> "ExactPool":
    """The class's state next to ``pool``: created on first use, released when the pool's storage is freed."""
    key = pool_key(pool)
    entry = _POOLS.get(key)
    if entry is not None and not entry[1].expired():
        return entry[0]
    if torch.cuda.is_current_stream_capturing():
        raise unsupported(
            CLASS,
            "a pool first used inside a CUDA graph capture",
            "one eager call on the pool before the capture",
        )
    from torch.multiprocessing.reductions import StorageWeakRef

    for dead in {k[0] for k, (_, ref) in _POOLS.items() if ref.expired()}:
        _release(dead)
    if pool.data_ptr() % 16:
        raise unsupported(
            CLASS,
            "a state pool that does not start at a 16-byte boundary",
            "a pool whose first element is 16-byte aligned (the kernels load 16 bytes at a time)",
        )
    for other in list(_POOLS):
        if other[0] != key[0] or not _slots_meet(key, other):
            continue
        # another extent of a tracked buffer starts with empty rows: fine only if the tracked one has none open
        if bool((_POOLS[other][0].cnt > 0).any()):
            raise unsupported(
                CLASS,
                "a state pool that overlaps a pool of another shape or offset on the same buffer while that pool has open chunks",
                "the same pool extent on every call (its open rows are kept per extent)",
            )
        _RETIRED[other] = _POOLS.pop(other)[0]
    ep = _RETIRED.pop(key, None)
    if ep is None:
        ep = ExactPool(pool)
    else:
        ep.cnt.fill_(-1)
    storage = pool.untyped_storage()
    if not any(k[0] == key[0] for k in (*_POOLS, *_RETIRED)):
        weakref.finalize(storage, _release, key[0])
    _POOLS[key] = (ep, StorageWeakRef(storage))
    return ep


class ExactPool:
    def __init__(self, pool: torch.Tensor) -> None:
        S, HV = int(pool.shape[0]), int(pool.shape[1])
        dev = pool.device
        self.slots, self.H, self.device = S, HV, dev

        def zeros(*shape, dtype=_IO):
            return torch.zeros(shape, dtype=dtype, device=dev)

        # a negative count: never begun, so every (slot, head) builds its bf16 copy at its first step
        self.cnt = torch.full((S, HV), -1, dtype=torch.int32, device=dev)
        self.stamp = zeros(S, HV, STAMP, dtype=torch.float32)
        self.state_bf16 = zeros(S, HV, HEAD_DIM, HEAD_DIM)
        self.prefix = zeros(S, HV, HEAD_DIM, dtype=torch.float32)
        self.k_inv_rows = zeros(S, HV, CHUNK, HEAD_DIM)
        self.k_inv_f32_rows = zeros(S, HV, CHUNK, HEAD_DIM, dtype=torch.float32)
        self.rhs_rows = zeros(S, HV, CHUNK, HEAD_DIM)
        self.update_rows = zeros(S, HV, CHUNK, HEAD_DIM)
        self.l_rows = zeros(S, HV, CHUNK, CHUNK)

    def mutable(self) -> Tuple[torch.Tensor, ...]:
        """The tensors a step may change besides the pool and the cached rows of the row it writes."""
        return (self.cnt, self.stamp, self.state_bf16, self.prefix)

    def step(
        self,
        pool: torch.Tensor,
        slot_ids: torch.Tensor,
        q_t: torch.Tensor,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        g_t: torch.Tensor,
        beta_t: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float,
        scale: float,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """One token per active slot (``slot_ids`` int32 ``[B]``; token inputs ``[B, HV, 128]`` / ``[B, HV]`` bf16,
        contiguous); writes bf16 ``[B, HV, 128]`` into ``out`` and returns it. One launch."""
        _module().kda_batch_invariant_decode_step(
            q_t,
            k_t,
            v_t,
            g_t,
            beta_t,
            slot_ids,
            out,
            pool,
            self.state_bf16,
            self.cnt,
            self.prefix,
            self.k_inv_rows,
            self.k_inv_f32_rows,
            self.rhs_rows,
            self.update_rows,
            self.l_rows,
            self.stamp,
            A_log,
            dt_bias.reshape(self.H, HEAD_DIM),
            float(scale),
            float(lower_bound) * GATE_LOG2_E * 0.5,
        )
        return out

    def begin(self, pool: torch.Tensor, slots: torch.Tensor) -> None:
        """The pool states of ``slots`` (int32) are taken as chunk boundaries: open rows dropped, stamp and bf16 copy
        refreshed. One launch."""
        if slots.numel():
            _module().kda_batch_invariant_begin(
                slots, pool, self.state_bf16, self.cnt, self.stamp
            )

    def counts(self, pool: torch.Tensor, slot_list: Sequence[int]) -> List[int]:
        """The open rows of each slot (one device read). A slot whose state the caller replaced is begun first, as
        the step kernel would; heads of one slot that disagree are refused."""
        idx = torch.as_tensor(list(slot_list), dtype=torch.int64, device=self.device)
        cur = pool[:, :, 0, :STAMP].index_select(0, idx).view(torch.int32)
        old = self.stamp.index_select(0, idx).view(torch.int32)
        fresh = self.cnt.index_select(0, idx) < 0
        moved = ((cur != old).flatten(1).any(1) | fresh.any(1)).tolist()
        self.begin(
            pool,
            torch.tensor(
                [s for s, m in zip(slot_list, moved, strict=True) if m],
                dtype=torch.int32,
                device=self.device,
            ),
        )
        cells = self.cnt.index_select(0, idx) & (CHUNK - 1)
        if bool((cells != cells[:, :1]).any()):
            raise unsupported(
                CLASS,
                "a slot whose heads hold different open-row counts",
                "one sequence per slot, every head stepped together",
            )
        return cells[:, 0].tolist()

    def span(
        self,
        pool: torch.Tensor,
        slot_ids: torch.Tensor,
        packed: Tuple[torch.Tensor, ...],
        out: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float,
        scale: float,
        *,
        starts: Optional[torch.Tensor] = None,
        lens: Optional[torch.Tensor] = None,
        stride: int = 0,
    ) -> None:
        """Sequence ``i`` appends packed rows ``[starts[i], starts[i] + lens[i])`` (int32, on the device; ``stride``
        rows from row ``i * stride`` when ``stride`` is given instead) to slot ``slot_ids[i]`` and writes their rows
        into ``out`` at the same positions. One launch: each block loops over its rows and commits every chunk it
        completes."""
        q, k, v, g, beta = packed
        if not stride and (starts is None or lens is None):
            raise ValueError("span needs starts and lens, or a stride")
        # with a stride the kernel ignores starts and lens: any int32 tensor stands in for them
        _module().kda_batch_invariant_decode_span(
            q,
            k,
            v,
            g,
            beta,
            slot_ids,
            slot_ids if stride else starts,
            slot_ids if stride else lens,
            int(stride),
            out,
            pool,
            self.state_bf16,
            self.cnt,
            self.prefix,
            self.k_inv_rows,
            self.k_inv_f32_rows,
            self.rhs_rows,
            self.update_rows,
            self.l_rows,
            self.stamp,
            A_log,
            dt_bias.reshape(self.H, HEAD_DIM),
            float(scale),
            float(lower_bound) * GATE_LOG2_E * 0.5,
        )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host side of the admitted verification width (``tree_spec_config.tau``).

The pruning pass leaves ``tree.num_nodes`` = the admitted count ``k`` of every
request on the device, inside the tree ACLGraph. This module is the host side
of that value and never touches the device on its own:

* ``AdmittedCountReadback`` copies ``k`` of a batch into pinned memory on the
  handler's D2H stream right after the tree is sealed, and resolves it at the
  next ``execute_model`` entry. The copy overlaps the whole engine round trip;
  by the time the event is waited on it is normally already signalled.
* ``resolve_narrowed_width`` / ``narrow_scheduler_output`` turn the resolved
  counts into a narrower verification width for the step that verifies the
  tree. The scheduler always schedules the full budget (``1 + B`` placeholder
  rows per request, so KV accounting is unchanged); the model runner may run
  fewer rows when a captured graph exists for that width (a "gear"). The
  admitted nodes are the first ``k`` slots of the layout, so a gear ``w`` with
  ``w >= 1 + k`` verifies exactly the admitted tree. Requests whose draft the
  scheduler already truncated are never narrowed, and a batch mixing them with
  full-budget requests keeps the full width so the batch stays uniform.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import torch


def gear_for(width: int, gears: Sequence[int]) -> int | None:
    """Smallest captured width that holds ``width`` rows, else ``None``.

    ``gears`` is ascending. A gear is a token count of a FULL graph captured
    for one request; the graph runs that many rows whatever ``k`` is.
    """
    for gear in gears:
        if gear >= width:
            return gear
    return None


def resolve_narrowed_width(
    scheduler_output: Any,
    admitted: Mapping[str, int],
    *,
    budget: int,
    gears: Sequence[int],
) -> int | None:
    """Uniform width every request of ``scheduler_output`` can be narrowed to.

    Returns ``None`` when the batch must keep its scheduled width: a request
    without a full-budget draft (prefill, a draft the scheduler truncated near
    ``max_model_len``), a request whose admitted count is unknown, a batch
    needing a gear that was not captured, or a batch that would not shrink.
    Every request takes the widest gear its own ``k`` needs, so the batch is
    uniform and each request still verifies its whole admitted tree.
    """
    num_tokens = scheduler_output.num_scheduled_tokens
    drafts = scheduler_output.scheduled_spec_decode_tokens
    if not num_tokens or not drafts:
        return None
    full = budget + 1
    width = 0
    for req_id, scheduled in num_tokens.items():
        if scheduled != full or len(drafts.get(req_id, ())) != budget:
            return None
        if req_id not in admitted:
            return None
        gear = gear_for(1 + admitted[req_id], gears)
        if gear is None:
            return None
        width = max(width, gear)
    return None if width >= full else width


def narrow_scheduler_output(scheduler_output: Any, width: int, *, budget: int) -> Any:
    """Shallow copy of ``scheduler_output`` with every request at ``width`` rows.

    ``width - 1`` placeholder drafts per request; ``width == 1`` verifies the
    root alone. The scheduler's object is never modified: the engine core
    still owns the full-budget schedule for its KV and output bookkeeping.
    """
    if not 1 <= width <= budget:
        raise ValueError(f"narrowed width must lie in [1, budget], got {width}")
    narrowed = copy.copy(scheduler_output)
    narrowed.num_scheduled_tokens = dict.fromkeys(scheduler_output.num_scheduled_tokens, width)
    narrowed.total_num_scheduled_tokens = width * len(narrowed.num_scheduled_tokens)
    narrowed.scheduled_spec_decode_tokens = {
        req_id: [-1] * (width - 1) for req_id in scheduler_output.scheduled_spec_decode_tokens
    }
    return narrowed


def _pinned_int32(n: int) -> torch.Tensor:
    return torch.empty(n, dtype=torch.int32, device="cpu", pin_memory=True)


class AdmittedCountReadback:
    """Asynchronous D2H of the admitted node count of one batch.

    ``record`` is called once the tree is sealed (``set_draft_tokens``), on the
    stream that produced it; ``take`` is called at the next ``execute_model``
    entry. One buffer is enough: ``take`` always precedes the next ``record``
    of the same request set, and the tree buffer it reads is only rewritten by
    the next proposal, which is enqueued after ``take`` has waited.
    """

    def __init__(self, max_reqs: int, copy_stream, *, event_factory=None, stream_api=None) -> None:
        self.cpu = _pinned_int32(max_reqs)
        self.stream = copy_stream
        self.event = (event_factory or torch.npu.Event)()
        self._cuda = stream_api or torch.cuda
        self.pending = False
        self.req_ids: tuple[str, ...] = ()

    def record(self, num_nodes: torch.Tensor, req_ids: Sequence[str]) -> None:
        n = len(req_ids)
        if n == 0 or n > self.cpu.shape[0]:
            return
        self.stream.wait_stream(self._cuda.current_stream(num_nodes.device))
        with self._cuda.stream(self.stream):
            self.cpu[:n].copy_(num_nodes[:n], non_blocking=True)
            self.event.record()
        self.req_ids = tuple(req_ids)
        self.pending = True

    def take(self) -> dict[str, int] | None:
        """Admitted count per request id of the last recorded batch, or ``None``."""
        if not self.pending:
            return None
        self.event.synchronize()
        self.pending = False
        return dict(zip(self.req_ids, self.cpu[: len(self.req_ids)].tolist(), strict=True))


class AdmittedWidthStats:
    """Running histogram of admitted counts and of the widths they resolved to."""

    def __init__(self) -> None:
        self.counts: Counter[int] = Counter()
        self.steps = 0
        self.narrowed_steps = 0

    def record(self, admitted: Mapping[str, int], width: int | None) -> None:
        self.steps += 1
        self.narrowed_steps += width is not None
        self.counts.update(admitted.values())

    def summary(self) -> str:
        total = sum(self.counts.values())
        if total == 0:
            return "no samples"
        mean = sum(k * c for k, c in self.counts.items()) / total
        ordered = sorted(self.counts.items())
        acc = 0
        median = ordered[-1][0]
        for k, c in ordered:
            acc += c
            if acc >= total / 2:
                median = k
                break
        le = lambda bound: sum(c for k, c in ordered if k <= bound)  # noqa: E731
        return (
            f"steps={self.steps} narrowed={self.narrowed_steps} reqs={total} "
            f"mean={mean:.1f} median={median} min={ordered[0][0]} max={ordered[-1][0]} "
            f"k<=16:{le(16)} k<=32:{le(32)} k<=48:{le(48)}"
        )
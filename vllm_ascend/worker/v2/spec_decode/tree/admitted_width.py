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
from dataclasses import dataclass, replace
from itertools import groupby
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


def gear_widths(sizes: Sequence[int], query_len: int) -> tuple[int, ...]:
    """Tree widths the graphs captured at ``sizes`` can verify with, ascending.

    Every capture size up to the full ``query_len`` is a per-request width of
    the tree layout (``1 + 16 j``). The 1-row graph is left out: it has no
    draft row, so it is the plain decode path rather than a tree verification,
    and a step that admitted nothing takes the smallest tree gear instead.
    """
    return tuple(sorted({int(s) for s in sizes if 1 < s <= query_len}))


def gear_layouts(sizes: Sequence[int], gears: Sequence[int], max_num_reqs: int) -> list[tuple[int, int, int]]:
    """``(num_tokens, num_reqs, uniform_token_count)`` of every graph to capture.

    A graph of ``s`` tokens captured for gear ``w`` runs ``s // w`` requests of
    ``w`` rows each, so every size is captured once per gear that splits it
    into at most ``max_num_reqs`` requests. A batch of ``r`` requests at gear
    ``w`` then takes the smallest captured graph with ``r * w <= s``.
    """
    layouts: list[tuple[int, int, int]] = []
    for s in sorted({int(n) for n in sizes}):
        for w in gears:
            num_reqs, remainder = divmod(s, w)
            if not remainder and 0 < num_reqs <= max_num_reqs:
                layouts.append((s, num_reqs, w))
    return layouts


def full_width_remap(descs: Sequence[Any], query_len: int, max_num_reqs: int) -> list[tuple[Any, Any]]:
    """``(core descriptor, full-width tree descriptor)`` of the core FULL graphs.

    This is the tree remap of the graph manager: a core descriptor that is
    already uniform at the tree width is kept as is, a token counted one is
    re-issued for ``num_tokens // query_len`` requests of the tree width, and
    any other one has no tree-shaped twin and is left out.
    """
    pairs: list[tuple[Any, Any]] = []
    for desc in descs:
        if desc.uniform_token_count == query_len:
            pairs.append((desc, desc))
        elif desc.uniform_token_count is None and desc.num_tokens % query_len == 0:
            num_reqs = desc.num_tokens // query_len
            if 0 < num_reqs <= max_num_reqs:
                pairs.append((desc, replace(desc, num_reqs=num_reqs, uniform_token_count=query_len)))
    return pairs


def gear_capture_descs(descs: Sequence[Any], sizes: Sequence[int], query_len: int, max_num_reqs: int) -> list[Any]:
    """Capture descriptors of every tree graph, full width and gears, largest first.

    ``descs`` are the FULL descriptors the core built and ``sizes`` the raw
    ``cudagraph_capture_sizes``. The gears cannot be read off ``descs``: under
    a decode-only graph mode the core rounds every capture size up to the
    decode query length, so ``1/17/33/49/65`` all collapse into the single
    ``(65, 1, 65)`` descriptor. Every core descriptor of a single microbatch
    is therefore taken as the template of the gear graphs and re-issued once
    per ``(size, gear)`` layout with that layout's token count, request count
    and uniform width, so the tree mask of the graph is the one of the gear.
    The full-width graphs come first; the 1-row graph has no draft row and is
    dropped, as the tree remap does.
    """
    out = [tree for _, tree in full_width_remap(descs, query_len, max_num_reqs)]
    templates: dict[tuple[int, int | None], Any] = {}
    for desc in descs:
        if desc.num_ubatches == 1:
            templates.setdefault((desc.num_active_loras, desc.max_query_len), desc)
    layouts = gear_layouts(sizes, gear_widths(sizes, query_len), max_num_reqs)
    out.extend(
        replace(template, num_tokens=num_tokens, num_reqs=num_reqs, uniform_token_count=gear)
        for template in templates.values()
        for num_tokens, num_reqs, gear in layouts
    )
    return sorted(dict.fromkeys(out), key=lambda d: d.num_tokens, reverse=True)


# One target graph per (slot capacity, token capacity). Preserve the
# dedicated small-batch captures and the full-width headroom in each band.
CROSS_BS = {
    1: (50, 55, 65),  # 16 is added below if configured.
    2: (50, 55, 65, 130),
    4: (50, 55, 65, 75, 90, 120, 130, 150, 180, 195, 210, 240, 260),
    8: (63, 75, 88, 100, 113, 130, 150, 158, 180, 210, 256, 320, 390, 455, 520),
    16: (113, 125, 138, 150, 163, 175, 188, 200, 225, 256, 270, 300, 320, 360,
         416, 455, 520, 650, 780, 910, 1040),
    32: (200, 225, 240, 256, 270, 288, 300, 320, 336, 352, 368, 384, 400, 416, 432, 448, 464, 480, 496,
         512, 544, 576, 608, 640, 688, 720, 768, 832, 896, 960, 1040, 1170, 1300, 1430, 1560, 1820,
         2080),
}
MAX_RAGGED_ROWS = max(CROSS_BS)


def global_ragged_slots(capacity: int, max_num_reqs: int) -> int:
    """The largest legal live batch at S. A root always occupies at least two physical rows."""
    return min(max_num_reqs, capacity // 2)


def global_ragged_capacities(
    sizes: Sequence[int], selected: Sequence[int], query_len: int, max_num_reqs: int
) -> dict[int, tuple[int, ...]]:
    """Build one FULL layout per S. The slot count is derived only at capture.

    _ragged_physical_plan gives 2R <= T <= S. Thus R <= min(M, S // 2)
    for every legal replay, including an entirely empty set of draft nodes.
    No choice of S ever depends on the current live request count.
    """
    upper = query_len * max_num_reqs
    catalog = sorted(set(selected))
    if not catalog or catalog[0] < 2 or catalog[-1] != upper:
        raise ValueError(f"Global Ragged sizes must be in [2, {upper}] and include {upper}")
    missing = set(catalog).difference(sizes)
    if missing:
        raise ValueError(f"Global Ragged sizes missing from FA3 capture sizes: {sorted(missing)}")
    return {
        slots: tuple(tokens)
        for slots, tokens in groupby(catalog, key=lambda s: global_ragged_slots(s, max_num_reqs))
    }


def ragged_slots_match(real: int, slots: int | None, *, global_limit: int | None = None) -> bool:
    if global_limit is not None:
        return slots is not None and 0 < real <= slots <= global_limit
    if real <= 0:
        return False
    if real == slots:
        return True
    return (
        slots in CROSS_BS
        and slots // 2 < real < slots
    )


def check_short_device_decode(
    desc: Any, real: int, tokens: int, *, packed_full: bool, global_limit: int | None
) -> None:
    """A truncated decode keeps its original rows, even if it bypassed compaction."""
    if (
        not packed_full
        or tokens > desc.num_tokens
        or not ragged_slots_match(real, desc.num_reqs, global_limit=global_limit)
        or (global_limit is None and desc.num_reqs != real)
        or (global_limit is not None and desc.num_reqs != global_ragged_slots(desc.num_tokens, global_limit))
    ):
        raise RuntimeError(f"Short device decode requires a matching Packed FULL graph: {real=}, {tokens=}, {desc=}")


def pad_ragged_offsets(qsl, real: int, slots: int, *, global_limit: int | None = None):
    """Leave the real token range unchanged. Extra rows own no query or KV."""
    if not ragged_slots_match(real, slots, global_limit=global_limit) or len(qsl) < slots + 1:
        raise ValueError(f"Invalid Ragged FULL request counts: {real=}, {slots=}")
    if slots > real:
        qsl[real + 1 : slots + 1] = qsl[real]
    return qsl, slots


def sparse_ragged_capacities(num_reqs: int) -> tuple[int, ...]:
    """Per-request-count capacities for the 64-node tree, including a full-size fallback."""
    if not 1 <= num_reqs <= 16:
        raise ValueError(f"sparse Ragged requires 1..16 requests, got {num_reqs}")
    if num_reqs <= 3:
        sizes = {50, 55, 65}
    else:
        # Round 12.5, 18.75 and 22.5 tokens/request upward only once per batch.
        sizes = {(quarter_tokens * num_reqs + 3) // 4 for quarter_tokens in (50, 75, 90)}
        if num_reqs == 4:
            sizes.update((120, 130, 150, 180, 195, 210, 240))
        else:
            sizes.add(32 * num_reqs)
    sizes.add(65 * num_reqs)
    return tuple(sorted(sizes))


def ragged_capture_descs(
    descs: Sequence[Any],
    sizes: Sequence[int],
    query_len: int,
    max_num_reqs: int,
    request_sizes: Sequence[int] | None = None,
    *,
    sparse: bool = False,
    cross_bs: bool = False,
    global_sizes: Sequence[int] | None = None,
    device_options: Sequence[Sequence[int]] | None = None,
) -> list[Any]:
    """Capture fixed-request, static-capacity graphs for exact ragged steps.

    Full-width uniform descriptors remain available as the conservative
    fallback. Ragged descriptors target the configured exact request buckets,
    defaulting to ``max_num_reqs`` for backward compatibility. Cross-BS folds only the
    ragged candidates into slot bands. Preserve all exact uniform shapes.
    """
    if cross_bs and not sparse:
        raise ValueError("Cross-BS requires sparse Ragged capture")
    if global_sizes is not None and (cross_bs or not sparse):
        raise ValueError("Global Ragged sizes require sparse capture without request bands")
    req_sizes = (max_num_reqs,) if request_sizes is None else tuple(sorted({int(r) for r in request_sizes}))
    if not req_sizes or any(r < 1 or r > max_num_reqs for r in req_sizes):
        raise ValueError(f"invalid exact ragged request buckets {req_sizes} for max_num_reqs={max_num_reqs}")
    out = [tree for _, tree in full_width_remap(descs, query_len, max_num_reqs) if tree.num_ubatches == 1]
    templates: dict[tuple[int, int | None], Any] = {}
    for desc in descs:
        if desc.num_ubatches == 1:
            templates.setdefault((desc.num_active_loras, desc.max_query_len), desc)
    if device_options is not None:
        # Device allocation fixes S before dispatch. Capture only explicitly
        # scheduled pairs; never the cross product of all R and the draft table.
        if sparse or query_len != 33 or len(device_options) != max_num_reqs or not templates:
            raise ValueError("Device allocation requires exact Packed 33-slot FULL templates for every R")
        capacities = {r: tuple(sorted(set(row))) for r, row in enumerate(device_options, 1)}
        allowed = set(sizes)
        for r, row in capacities.items():
            if not row or any(not 2 * r <= s <= query_len * r or s not in allowed for s in row):
                raise ValueError(f"Invalid or missing FA3 capture sizes for R={r}: {row}")
    elif sparse:
        supported_widths = (33, 65) if global_sizes is not None else (65,)
        if query_len not in supported_widths or max(sizes, default=0) < query_len * max(req_sizes):
            raise ValueError(f"Sparse Ragged needs width in {supported_widths} and a full-capacity graph")
        # The core may round or coalesce the raw capture sizes. Rebuild the
        # exact layouts from the schedule, not the union with draft sizes.
        if global_sizes is not None:
            if not templates or req_sizes != tuple(range(1, max_num_reqs + 1)):
                raise ValueError("Global Ragged requires FULL templates and every live request count")
            capacities = global_ragged_capacities(sizes, global_sizes, query_len, max_num_reqs)
        elif cross_bs:
            if max_num_reqs not in (16, 32) or req_sizes != tuple(range(1, max_num_reqs + 1)):
                raise ValueError("Cross-BS needs the full 1..16 or 1..32 range")
            capacities = {b: band for b, band in CROSS_BS.items() if b <= max_num_reqs}
            if any(s not in sizes for band in capacities.values() for s in band):
                raise ValueError("Missing FA3 capture size for a cross-BS band")
        else:
            capacities = {r: sparse_ragged_capacities(r) for r in req_sizes}
        if global_sizes is None and 1 in capacities:
            bonus = tuple(t for t in (16,) if t in sizes)
            capacities[1] = (*bonus, *capacities[1])
        uniform = {(d.num_reqs, d.num_active_loras) for d in out}
        for template in templates.values():
            for r in req_sizes:
                key = (r, template.num_active_loras)
                if key not in uniform:
                    out.append(replace(template, num_tokens=r * query_len, num_reqs=r, uniform_token_count=query_len))
                    uniform.add(key)
    else:
        capacities = {r: sorted({int(s) for s in sizes if r <= int(s) <= r * query_len}) for r in req_sizes}
    out.extend(
        replace(
            template,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            uniform_token_count=None,
            max_query_len=query_len,
        )
        for template in templates.values()
        for num_reqs in capacities
        for num_tokens in capacities[num_reqs]
    )
    return sorted(dict.fromkeys(out), key=lambda d: d.num_tokens, reverse=True)


def served_gears(descs: Sequence[Any], query_len: int, max_num_reqs: int) -> tuple[int, ...]:
    """Gear widths the captured graphs can serve for every batch size.

    A batch of ``r`` requests at gear ``w`` needs a graph that splits into
    ``n >= r`` requests of ``w`` rows, so the gear is served as long as the
    graph for ``max_num_reqs`` requests exists. A gear without it is left out:
    narrowing to it would run the batch eagerly, slower than the full graph.
    """
    return tuple(
        sorted(
            {
                int(d.uniform_token_count)
                for d in descs
                if d.uniform_token_count is not None
                and d.uniform_token_count < query_len
                and d.num_reqs == max_num_reqs
            }
        )
    )


def token_keyed_candidates(descs: Sequence[Any], lora_cases: Sequence[int]) -> dict[tuple[int, int], list[Any]]:
    """Dispatch table of token-keyed graphs: ``(num_tokens, lora)`` -> graphs.

    Mirrors ``CudaGraphManager._init_candidates``: a batch of ``t`` tokens
    takes the graphs of the smallest captured token count that is at least
    ``t``, tried by request count, and the compatibility check keeps the first
    one whose uniform width and request capacity match the batch. A batch
    whose own token count is not a captured size therefore only fits when the
    next larger size has a graph of its width, which is why narrowed batches
    always run at a captured gear.
    """
    table: dict[tuple[int, int], list[Any]] = {}
    for lora in lora_cases:
        start = 0
        sorted_descs = sorted(
            (d for d in descs if d.num_active_loras == lora),
            key=lambda d: (d.num_tokens, d.num_reqs, d.uniform_token_count is None),
        )
        for num_tokens, group in groupby(sorted_descs, key=lambda d: d.num_tokens):
            matching = list(group)
            for i in range(start, num_tokens + 1):
                table.setdefault((i, lora), []).extend(matching)
            start = num_tokens + 1
    return table


def global_ragged_candidates(
    descs: Sequence[Any], lora_cases: Sequence[int], max_num_reqs: int, query_len: int
) -> dict[tuple[int, int], list[Any]]:
    """Index packed and full-width graphs separately, including coincident token counts.

    Uniform entries must come first. The core accepts a varlen descriptor
    for a uniform batch, but that would use the wrong mask and topology.
    """
    uniform = [d for d in descs if d.uniform_token_count is not None]
    packed = [d for d in descs if d.uniform_token_count is None]
    table = token_keyed_candidates(uniform, lora_cases)
    shared = token_keyed_candidates(packed, lora_cases)
    for lora in lora_cases:
        for r in range(1, max_num_reqs + 1):
            if not any(
                d.num_reqs == r and d.uniform_token_count == query_len
                for d in table.get((r * query_len, lora), ())
            ):
                raise ValueError(f"Missing Uniform FULL layout for R={r}, LoRA={lora}")
        if (query_len * max_num_reqs, lora) not in shared:
            raise ValueError(f"Incomplete global Ragged FULL coverage for LoRA={lora}")
    for key, matches in shared.items():
        if len(matches) != 1:
            raise ValueError(f"Ambiguous global Ragged FULL layout at {key}")
        desc = matches[0]
        if desc.num_reqs != global_ragged_slots(desc.num_tokens, max_num_reqs) or desc.max_query_len != query_len:
            raise ValueError(f"Invalid global Ragged FULL descriptor: {desc}")
        table.setdefault(key, []).append(desc)
    return table


def sparse_ragged_candidates(descs: Sequence[Any], lora_cases: Sequence[int]) -> dict[tuple[int, int], list[Any]]:
    """Index the smallest fitting captured capacity independently for each exact R.

    The core tries candidates in order and accepts a graph with more requests
    than the batch. Keep uniform graphs first, then increasing R, so the exact
    or nearest enclosing slot band wins. The manager checks slot bounds
    and the core still checks prefill eligibility.
    """
    uniform = [d for d in descs if d.uniform_token_count is not None]
    table = token_keyed_candidates(uniform, lora_cases)
    ragged = sorted(
        (d for d in descs if d.uniform_token_count is None and d.num_active_loras in lora_cases),
        key=lambda d: (d.num_reqs, d.num_active_loras, d.num_tokens),
    )
    for (_, lora), group in groupby(ragged, key=lambda d: (d.num_reqs, d.num_active_loras)):
        start = 0
        for desc in group:
            for t in range(start, desc.num_tokens + 1):
                table.setdefault((t, lora), []).append(desc)
            start = desc.num_tokens + 1
    return table


@dataclass(frozen=True)
class VerifyWidthPlan:
    """Exact per-request verification widths in scheduler request order."""

    req_ids: tuple[str, ...]
    widths: tuple[int, ...]
    total_tokens: int
    max_width: int

    @property
    def query_start_loc(self) -> tuple[int, ...]:
        starts = [0]
        for width in self.widths:
            starts.append(starts[-1] + width)
        return tuple(starts)

    @property
    def uniform_width(self) -> int | None:
        return self.widths[0] if self.widths and all(width == self.widths[0] for width in self.widths) else None

    @property
    def is_ragged(self) -> bool:
        return self.uniform_width is None


def resolve_width_plan(
    scheduler_output: Any,
    admitted: Mapping[str, int],
    *,
    budget: int,
) -> VerifyWidthPlan | None:
    """Resolve exact ``1 + k`` widths without per-request gear rounding.

    Unsupported prefill/truncated/unknown-admission batches retain the legacy
    path. An admitted count outside ``[0, budget]`` is a contract violation and
    fails fast instead of silently verifying a different tree.
    """
    num_tokens = scheduler_output.num_scheduled_tokens
    drafts = scheduler_output.scheduled_spec_decode_tokens
    if not num_tokens or not drafts:
        return None
    full = budget + 1
    req_ids: list[str] = []
    widths: list[int] = []
    for req_id, scheduled in num_tokens.items():
        if scheduled != full or len(drafts.get(req_id, ())) != budget or req_id not in admitted:
            return None
        count = admitted[req_id]
        if not 0 <= count <= budget:
            raise ValueError(f"admitted count for {req_id!r} must lie in [0, {budget}], got {count}")
        req_ids.append(req_id)
        widths.append(1 + count)
    if all(width == full for width in widths):
        return None
    return VerifyWidthPlan(tuple(req_ids), tuple(widths), sum(widths), max(widths))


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


def narrow_scheduler_output_to_plan(scheduler_output: Any, plan: VerifyWidthPlan, *, budget: int) -> Any:
    """Shallow-copy a scheduler output using exact per-request widths."""
    if tuple(scheduler_output.num_scheduled_tokens) != plan.req_ids:
        raise ValueError("VerifyWidthPlan request order does not match the scheduler output")
    if len(plan.widths) != len(plan.req_ids) or any(not 1 <= width <= budget + 1 for width in plan.widths):
        raise ValueError("VerifyWidthPlan contains an invalid verification width")
    return _fill_width_schedule(copy.copy(scheduler_output), plan)


def _fill_width_schedule(narrowed: Any, plan: VerifyWidthPlan) -> Any:
    """Populate only private fields of a shallow copy after validating the widths."""
    narrowed.num_scheduled_tokens = dict(zip(plan.req_ids, plan.widths, strict=True))
    narrowed.total_num_scheduled_tokens = plan.total_tokens
    narrowed.scheduled_spec_decode_tokens = {
        req_id: [-1] * (width - 1) for req_id, width in zip(plan.req_ids, plan.widths, strict=True)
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

    def _collect(self) -> dict[str, int]:
        self.pending = False
        return dict(zip(self.req_ids, self.cpu[: len(self.req_ids)].tolist(), strict=True))

    def take(self) -> dict[str, int] | None:
        """Admitted count per request id of the last recorded batch, or ``None``.

        Blocks until the copy has landed.
        """
        if not self.pending:
            return None
        self.event.synchronize()
        return self._collect()

    def poll(self) -> dict[str, int] | None:
        """Like ``take`` but never blocks.

        Returns the counts once the copy has landed (and clears the
        pending state exactly like ``take``), ``None`` while it is still in
        flight or when nothing is pending.
        """
        if not self.pending or not self.event.query():
            return None
        return self._collect()


def _ragged_physical_plan(plan: VerifyWidthPlan) -> VerifyWidthPlan:
    """Keep zero-draft roots on the tree graph without admitting a draft.

    The extra physical slot is rejected by verifiable_draft_node_counts:
    tree.num_nodes stays zero. A width-one row otherwise takes a non-tree
    commit path even if the mixed GDN forward used its tree layout.
    """
    if 1 not in plan.widths:
        return plan
    widths = tuple(2 if w == 1 else w for w in plan.widths)
    return VerifyWidthPlan(plan.req_ids, widths, sum(widths), max(widths))


def compact_device_batch(schedule: Any, budget: int, sizes: Sequence[int]) -> Any:
    """Private CPU placeholder for dispatch only. Never change the engine's KV reservation."""
    tokens = schedule.num_scheduled_tokens
    drafts = schedule.scheduled_spec_decode_tokens
    if not tokens or not drafts:
        return schedule
    if any(n != budget + 1 or len(drafts.get(req, ())) != budget for req, n in tokens.items()):
        # Prompt/mixed steps keep the original schedule and per-row masking.
        return schedule
    r = len(tokens)
    s = sizes[r - 1]
    base, tail = divmod(s, r)
    widths = tuple(base + int(i < tail) for i in range(r))
    plan = VerifyWidthPlan(tuple(tokens), widths, s, max(widths))
    narrowed = narrow_scheduler_output_to_plan(schedule, plan, budget=budget)
    narrowed._ascend_ragged_packed = True
    narrowed._ascend_ragged_width = plan.uniform_width
    narrowed._tree_device_capacity = s
    return narrowed


def take_ragged_step(
    readback: AdmittedCountReadback, scheduler_output: Any, *, budget: int, pad_roots: bool = False,
    resolved: dict[str, int] | None = None,
) -> tuple[dict[str, int] | None, VerifyWidthPlan | None, Any]:
    """Overlap scheduler-only checks and a private copy with the pending D2H.

    The producer publishes req_ids on the host. Only take() may consume the
    pinned counts. Neither the copy nor the request order survives this call.
    """
    if resolved is None and not readback.pending:
        return None, None, scheduler_output

    req_ids = tuple(scheduler_output.num_scheduled_tokens)
    tokens = scheduler_output.num_scheduled_tokens
    drafts = scheduler_output.scheduled_spec_decode_tokens
    full = budget + 1
    prepared = None
    if req_ids and drafts and tokens.keys() == set(readback.req_ids):
        for req_id, scheduled in tokens.items():
            if scheduled != full or len(drafts.get(req_id, ())) != budget:
                break
        else:
            prepared = copy.copy(scheduler_output)

    admitted = resolved if resolved is not None else readback.take()
    if admitted is None:
        return None, None, scheduler_output
    if prepared is not None and admitted.keys() == tokens.keys():
        widths = tuple(admitted[key] + 1 for key in req_ids)
        smallest, largest = min(widths), max(widths)
        if smallest >= 1 and largest <= full:
            if smallest == full:
                return admitted, None, scheduler_output
            plan = VerifyWidthPlan(req_ids, widths, sum(widths), largest)
            plan = _ragged_physical_plan(plan) if pad_roots else plan
            return admitted, plan, _fill_width_schedule(prepared, plan)

    # Partial and malformed batches use the original ID-based
    # resolver and its range checks, consuming the same completed readback.
    plan = resolve_width_plan(scheduler_output, admitted, budget=budget)
    if plan is None:
        return admitted, None, scheduler_output
    plan = _ragged_physical_plan(plan) if pad_roots else plan
    return admitted, plan, narrow_scheduler_output_to_plan(scheduler_output, plan, budget=budget)


def _width_key(item: tuple[int | None, int]) -> tuple[bool, int]:
    """Sort resolved widths ascending, with the full width (``None``) last."""
    width, _ = item
    return (width is None, width or 0)


class AdmittedWidthStats:
    """Running histogram of admitted counts and of the widths they resolved to."""

    def __init__(self) -> None:
        self.counts: Counter[int] = Counter()
        self.widths: Counter[int] = Counter()
        self.steps = 0
        self.narrowed_steps = 0

    def record(self, admitted: Mapping[str, int], width: int | None) -> None:
        self.steps += 1
        self.narrowed_steps += width is not None
        self.counts.update(admitted.values())
        self.widths[width] += 1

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
        widths = ",".join(
            f"{'full' if width is None else width}:{count}"
            for width, count in sorted(self.widths.items(), key=_width_key)
        )
        return (
            f"steps={self.steps} narrowed={self.narrowed_steps} reqs={total} "
            f"mean={mean:.1f} median={median} min={ordered[0][0]} max={ordered[-1][0]} "
            f"k<=16:{le(16)} k<=32:{le(32)} k<=48:{le(48)} widths={widths}"
        )

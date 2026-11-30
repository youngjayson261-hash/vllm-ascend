# SPDX-License-Identifier: Apache-2.0
"""Contracts of confidence budget truth dispatch (v4).

Truth dispatch keeps the full-width placeholder publication as the capacity
schedule, but resolves the true width inside the worker's
``gather_batch_req_state`` - after the upstream gather, before graph dispatch -
instead of patching the scheduler output at execute_model entry. These tests
pin that the handler validates and publishes the truth channel without
touching scheduler shapes, that the runner-side narrowing reproduces the
synchronous-path batch shapes, that error semantics (LAYOUT_ERROR / slot
drift / corruption) still raise before launch, and that the feature is off
unless explicitly enabled.
"""

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ascend_config import TreeSpecConfig
from vllm_ascend.worker.v2.model_runner import _narrow_tree_capacity_shapes
from vllm_ascend.worker.v2.spec_decode.tree.budget_policy import PolicyStatus
from vllm_ascend.worker.v2.spec_decode.tree.draft_tokens import TreeDraftTokensHandler
from vllm_ascend.worker.v2.utils import torch_cuda_wrapper

BUDGET = 8
MAX_REQS = 4


@pytest.fixture(autouse=True, scope="module")
def _cuda_api_as_npu():
    # The upstream V2 base handler binds torch.cuda.Stream/Event directly;
    # production wraps torch.cuda with torch.npu for the whole runner. Bare
    # pytest has no CUDA build, so apply the same wrapper here.
    with torch_cuda_wrapper():
        yield


class _FakeSpeculator:
    def __init__(self, device):
        self.budget = BUDGET
        self.tree_budget_packet = torch.zeros((MAX_REQS, 2), dtype=torch.int32, device=device)
        self._budget_produced = torch.npu.Event()
        self.tree_builder = None


class _FakeReqStates:
    def __init__(self):
        self.max_num_reqs = MAX_REQS
        self.req_id_to_index = {}
        self.tree_next_budget_cpu = [None] * MAX_REQS


class _FakeInputBatch:
    has_structured_output_reqs = False

    def __init__(self, req_ids, slots):
        self.req_ids = list(req_ids)
        self.idx_mapping_np = list(slots)


class _FakeBatchState(NamedTuple):
    """Mirror of the upstream BatchReqState fields the narrowing consumes."""

    req_ids: list
    num_scheduled_tokens: np.ndarray
    num_tokens: int
    num_draft_tokens_np: np.ndarray | None
    idx_mapping_np: np.ndarray
    prefill_len_np: np.ndarray
    num_computed_prefill_tokens_np: np.ndarray
    is_prefilling_np: np.ndarray
    max_seq_len_np: np.ndarray | None
    has_prefill: bool
    prefill_runs_as_decode_np: np.ndarray | None
    decode_graph_eligible: bool


def _make_handler(device, **kwargs):
    req_states = _FakeReqStates()
    speculator = _FakeSpeculator(device)
    handler = TreeDraftTokensHandler(
        device,
        req_states,
        speculator,
        verification_policy="confidence",
        threshold=0.2,
        budget_stats=None,
        **kwargs,
    )
    return handler, req_states, speculator


def _produce(handler, speculator, req_states, rows):
    """Seal one step of production: rows maps req_id -> (budget, status)."""
    req_ids = tuple(rows)
    slots = tuple(range(len(req_ids)))
    for slot, req_id in enumerate(req_ids):
        speculator.tree_budget_packet[slot] = torch.tensor(rows[req_id], dtype=torch.int32)
        req_states.req_id_to_index[req_id] = slot
    speculator._budget_produced.record()
    handler.set_draft_tokens(_FakeInputBatch(req_ids, slots), torch.zeros((len(req_ids), BUDGET), dtype=torch.int32))
    handler.seal_budget_production()
    return req_ids


def _placeholder_output(req_ids, full=BUDGET):
    spec = {req_id: [-1] * full for req_id in req_ids}
    num = {req_id: 1 + full for req_id in req_ids}
    return SimpleNamespace(
        scheduled_spec_decode_tokens=spec,
        num_scheduled_tokens=num,
        total_num_scheduled_tokens=sum(num.values()),
    )


def _batch_state(req_ids, full=BUDGET):
    num_reqs = len(req_ids)
    return _FakeBatchState(
        req_ids=list(req_ids),
        num_scheduled_tokens=np.full(num_reqs, 1 + full, dtype=np.int32),
        num_tokens=num_reqs * (1 + full),
        num_draft_tokens_np=np.full(num_reqs, full, dtype=np.int32),
        idx_mapping_np=np.arange(num_reqs, dtype=np.intp),
        prefill_len_np=np.zeros(num_reqs, dtype=np.int32),
        num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),
        is_prefilling_np=np.zeros(num_reqs, dtype=bool),
        max_seq_len_np=None,
        has_prefill=False,
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=True,
    )


def test_truth_resolve_returns_widths_without_touching_scheduler():
    device = torch.device("npu:0")
    handler, req_states, speculator = _make_handler(
        device, budget_placeholder_schedule=True, budget_truth_dispatch=True
    )
    assert handler.truth_dispatch_enabled is True
    _produce(handler, speculator, req_states, {"r0": (3, PolicyStatus.CONFIDENCE), "r1": (8, PolicyStatus.CONFIDENCE)})
    handler.get_draft_tokens()
    out = _placeholder_output(["r0", "r1"])
    accepted = handler.resolve_truth_budget()
    assert accepted == [("r0", 0, 3), ("r1", 1, 8)]
    # The truth channel is written, but the scheduler output keeps the
    # capacity shapes; the runner narrows them after the upstream gather.
    assert req_states.tree_next_budget_cpu[0] == 3
    assert req_states.tree_next_budget_cpu[1] == 8
    assert out.num_scheduled_tokens == {"r0": 9, "r1": 9}
    assert all(len(tokens) == BUDGET for tokens in out.scheduled_spec_decode_tokens.values())
    assert out.total_num_scheduled_tokens == 18
    # Pending state fully consumed; a second resolve is a no-op.
    assert handler._pending_budget is None
    assert handler._placeholder_outstanding is None
    assert handler.resolve_truth_budget() is None


def test_truth_resolve_without_outstanding_returns_none():
    device = torch.device("npu:0")
    handler, _, _ = _make_handler(device, budget_placeholder_schedule=True, budget_truth_dispatch=True)
    assert handler.resolve_truth_budget() is None


def test_entry_patch_is_noop_in_truth_mode():
    device = torch.device("npu:0")
    handler, req_states, speculator = _make_handler(
        device, budget_placeholder_schedule=True, budget_truth_dispatch=True
    )
    _produce(handler, speculator, req_states, {"r0": (3, PolicyStatus.CONFIDENCE)})
    handler.get_draft_tokens()
    out = _placeholder_output(["r0"])
    # The execute_model entry patch must leave the publication outstanding so
    # the gather-side resolve can consume it later.
    assert handler.resolve_placeholder_budget(out) == 0.0
    assert handler._placeholder_outstanding is not None
    assert len(out.scheduled_spec_decode_tokens["r0"]) == BUDGET
    accepted = handler.resolve_truth_budget()
    assert accepted == [("r0", 0, 3)]
    assert req_states.tree_next_budget_cpu[0] == 3


def test_truth_resolve_layout_error_raises():
    device = torch.device("npu:0")
    handler, req_states, speculator = _make_handler(
        device, budget_placeholder_schedule=True, budget_truth_dispatch=True
    )
    _produce(handler, speculator, req_states, {"r0": (5, PolicyStatus.LAYOUT_ERROR)})
    handler.get_draft_tokens()
    with pytest.raises(ValueError, match="invalid confidence budget or tree layout"):
        handler.resolve_truth_budget()
    assert req_states.tree_next_budget_cpu[0] is None


def test_truth_resolve_slot_mismatch_raises():
    device = torch.device("npu:0")
    handler, req_states, speculator = _make_handler(
        device, budget_placeholder_schedule=True, budget_truth_dispatch=True
    )
    _produce(handler, speculator, req_states, {"r0": (5, PolicyStatus.CONFIDENCE)})
    handler.get_draft_tokens()
    req_states.req_id_to_index["r0"] = 2  # slot changed after publication
    with pytest.raises(RuntimeError, match="slot changed"):
        handler.resolve_truth_budget()


def test_truth_mode_requires_placeholder_schedule():
    device = torch.device("npu:0")
    with pytest.raises(ValueError, match="budget_truth_dispatch requires budget_placeholder_schedule"):
        _make_handler(device, budget_truth_dispatch=True)


def test_narrow_capacity_shapes_truncates_to_truth():
    out = _placeholder_output(["r0", "r1"])
    batch_state = _batch_state(["r0", "r1"])
    narrowed, uniform = _narrow_tree_capacity_shapes(
        out, batch_state, 9, [("r0", 0, 3), ("r1", 1, 8)], BUDGET
    )
    # r0 narrows to its truth width; r1 stays at full width.
    assert len(out.scheduled_spec_decode_tokens["r0"]) == 3
    assert len(out.scheduled_spec_decode_tokens["r1"]) == BUDGET
    assert out.num_scheduled_tokens == {"r0": 4, "r1": 9}
    assert out.total_num_scheduled_tokens == 13
    assert narrowed.num_scheduled_tokens.tolist() == [4, 9]
    assert narrowed.num_draft_tokens_np.tolist() == [3, 8]
    assert narrowed.num_tokens == 13
    # Two requests with different widths are not a uniform decode batch.
    assert uniform is None


def test_narrow_capacity_shapes_single_request_uniform():
    out = _placeholder_output(["r0"])
    batch_state = _batch_state(["r0"])
    narrowed, uniform = _narrow_tree_capacity_shapes(out, batch_state, 9, [("r0", 0, 3)], BUDGET)
    assert narrowed.num_tokens == 4
    assert narrowed.num_scheduled_tokens.tolist() == [4]
    assert narrowed.num_draft_tokens_np.tolist() == [3]
    assert uniform == 4


def test_narrow_skips_unscheduled_request():
    out = _placeholder_output(["r0"])
    del out.scheduled_spec_decode_tokens["r0"]  # preempted before execution
    out.num_scheduled_tokens = {}
    out.total_num_scheduled_tokens = 0
    batch_state = _batch_state(["r0"])
    narrowed, uniform = _narrow_tree_capacity_shapes(out, batch_state, 9, [("r0", 0, 3)], BUDGET)
    # Nothing scheduled: the width is simply unused and shapes stay capacity.
    assert narrowed is batch_state
    assert uniform == 9


def test_narrow_rejects_corrupted_placeholder():
    out = _placeholder_output(["r0"])
    out.scheduled_spec_decode_tokens["r0"] = [-1] * (BUDGET - 1)  # corrupted width
    batch_state = _batch_state(["r0"])
    with pytest.raises(RuntimeError, match="corrupted"):
        _narrow_tree_capacity_shapes(out, batch_state, 9, [("r0", 0, 3)], BUDGET)


def test_narrow_rejects_accounting_drift():
    out = _placeholder_output(["r0"])
    out.num_scheduled_tokens["r0"] = BUDGET  # drifted from 1 + BUDGET
    batch_state = _batch_state(["r0"])
    with pytest.raises(RuntimeError, match="accounting drifted"):
        _narrow_tree_capacity_shapes(out, batch_state, 9, [("r0", 0, 3)], BUDGET)


def test_legacy_patch_mode_unaffected_by_truth_resolve():
    device = torch.device("npu:0")
    handler, req_states, speculator = _make_handler(device, budget_placeholder_schedule=True)
    assert handler.truth_dispatch_enabled is False
    _produce(handler, speculator, req_states, {"r0": (3, PolicyStatus.CONFIDENCE)})
    handler.get_draft_tokens()
    out = _placeholder_output(["r0"])
    wait = handler.resolve_placeholder_budget(out)
    assert wait >= 0.0
    assert len(out.scheduled_spec_decode_tokens["r0"]) == 3
    assert out.num_scheduled_tokens == {"r0": 4}
    # The entry patch consumed the publication; the gather-side resolve is a
    # no-op in legacy mode.
    assert handler.resolve_truth_budget() is None


def test_config_validation():
    base = dict(enabled=True, budget=BUDGET, topk=4)
    cfg = TreeSpecConfig(
        **base,
        verification_policy="confidence",
        verification_threshold=0.2,
        budget_placeholder_schedule=True,
        budget_truth_dispatch=True,
    )
    assert cfg.budget_truth_dispatch is True
    with pytest.raises(ValueError, match="budget_truth_dispatch requires"):
        TreeSpecConfig(
            **base,
            verification_policy="confidence",
            verification_threshold=0.2,
            budget_truth_dispatch=True,
        )

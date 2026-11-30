# SPDX-License-Identifier: Apache-2.0
"""Bitwise parity: fused confidence-candidates kernel vs the Torch chain.

The fused Triton kernel in
``vllm_ascend.ops.triton.spec_decode.tree.confidence_candidates`` replaces the
~23 launches per draft round of ``ConfidenceContext.candidates`` with a single
launch.  All math is exact in FP32 (gathers, adds, comparisons, order-free
max/any), so every output must be bit-identical to the reference chain.  These
tests simulate full 15-round draft loops and compare the flat candidate
scores, per-depth maxima, valid-depth mask and running invalid flag bitwise
(floats via int32 view, so NaN payloads compare equal).
"""

import torch
import torch_npu  # noqa: F401
import pytest

from vllm_ascend.ops.triton.spec_decode.tree.confidence_candidates import (
    fused_confidence_candidates,
)
from vllm_ascend.worker.v2.spec_decode.tree import base_confidence
from vllm_ascend.worker.v2.spec_decode.tree.base_confidence import (
    BaseConfidenceContext,
    ScorerConfidenceContext,
    _try_fused_candidates,
)
from vllm_ascend.worker.v2.spec_decode.tree.budget_policy import (
    TreeLayoutError,
    TreeScoreSummary,
)

DEVICE = "npu"


@pytest.fixture(autouse=True, scope="module")
def _init_device_props():
    # Production initializes Triton device properties at worker startup;
    # bare pytest must do the same before get_vectorcore_num() is used.
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    init_device_properties_triton()
    yield
DEPTHS = 15
VOCAB = 512
POOL = 128


def _reference_candidates(ctx, token_ids, frontier, valid, slot):
    """Mirror of the Torch chain in ConfidenceContext.candidates."""
    rows, width, count = token_ids.shape
    edge = ctx.logits[:, slot].float().gather(1, token_ids.reshape(rows, width * count))
    edge = edge.reshape(rows, width, count) - ctx.log_normalizers[:, slot, None, None]
    paths = ctx.path_scores.gather(1, frontier).unsqueeze(-1) + edge
    flat = paths.masked_fill(~valid.unsqueeze(0), -torch.inf).reshape(rows, width * count)
    ctx.summary.max_path_logp[:, slot].copy_(flat.amax(dim=-1))
    ctx.summary.valid_depths[:, slot].fill_(True)
    invalid = torch.isnan(edge) | torch.isposinf(edge) | (edge > 0)
    invalid.logical_or_(torch.isnan(paths) | torch.isposinf(paths) | (paths > 0))
    invalid.logical_and_(valid.unsqueeze(0))
    ctx.summary.invalid_scores.logical_or_(invalid.reshape(rows, width * count).any(dim=-1))
    return flat


def _make_ctx(rows, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn((rows, DEPTHS, VOCAB), generator=gen) * 4.0
    log_normalizers = torch.logsumexp(logits.float(), dim=-1)
    path_scores = torch.randn((rows, POOL), generator=gen) * 2.0 - 4.0
    summary = TreeScoreSummary(
        torch.full((rows, DEPTHS), -torch.inf),
        torch.zeros((rows, DEPTHS), dtype=torch.bool),
        torch.zeros((rows,), dtype=torch.bool),
    )
    ctx = BaseConfidenceContext(
        logits.to(DEVICE),
        log_normalizers.to(DEVICE),
        path_scores.to(DEVICE),
        TreeScoreSummary(
            summary.max_path_logp.to(DEVICE),
            summary.valid_depths.to(DEVICE),
            summary.invalid_scores.to(DEVICE),
        ),
    )
    return ctx


def _clone_summary(summary):
    return TreeScoreSummary(
        summary.max_path_logp.clone(),
        summary.valid_depths.clone(),
        summary.invalid_scores.clone(),
    )


def _bits(t):
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


def _assert_bit_equal(actual, expected, label):
    torch.npu.synchronize()
    a = actual.cpu()
    e = expected.cpu()
    if actual.dtype == torch.float32:
        # NaN payloads legitimately differ: torch.amax propagates the payload
        # of whichever input lane is NaN, while the fused kernel emits the
        # canonical quiet NaN. NaN semantics (every comparison False) are
        # identical and the budget policy only compares against tau, so
        # payloads are excluded from parity.
        both_nan = torch.isnan(a) & torch.isnan(e)
        a = torch.where(both_nan, torch.zeros_like(a), a).view(torch.int32)
        e = torch.where(both_nan, torch.zeros_like(e), e).view(torch.int32)
    else:
        a = _bits(a)
        e = _bits(e)
    assert torch.equal(a, e), f"{label} mismatch: {actual.cpu()} vs {expected.cpu()}"


def _round_inputs(rows, width, count, seed, broadcast_valid=False):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    token_ids = torch.randint(0, VOCAB, (rows, width, count), generator=gen, dtype=torch.long)
    frontier = torch.randint(0, POOL, (rows, width), generator=gen, dtype=torch.long)
    if broadcast_valid:
        live = int(torch.randint(1, width + 1, (1,), generator=gen))
        valid = (torch.arange(width) < live).unsqueeze(-1).expand(width, count)
    else:
        valid = torch.rand((width, count), generator=gen) > 0.25
    return token_ids.to(DEVICE), frontier.to(DEVICE), valid.to(DEVICE)


def _run_loop(rows, width, count, seed, broadcast_valid=False, inject_bad=False):
    fused_ctx = _make_ctx(rows, seed)
    ref_ctx = _make_ctx(rows, seed)
    ref_ctx.summary = _clone_summary(ref_ctx.summary)
    fused_flat_all = []
    ref_flat_all = []
    for slot in range(DEPTHS):
        token_ids, frontier, valid = _round_inputs(
            rows, width, count, seed * 100 + slot, broadcast_valid=broadcast_valid
        )
        if inject_bad and slot in (3, 7, 11):
            # Inject at a lane that is actually gathered: vocab hit at random
            # index 5 is not guaranteed, so use the lane-0 token and force its
            # mask valid. Lane (0, 0) then deterministically carries NaN/Inf.
            lane_tok = int(token_ids[0, 0, 0].item())
            valid[0, 0] = True
            bad_logits = fused_ctx.logits.clone()
            bad_logits[:, slot, lane_tok] = float("nan")
            bad_logits[:, slot, (lane_tok + 1) % VOCAB] = float("inf")
            fused_ctx.logits = bad_logits
            ref_ctx.logits = bad_logits.clone()
        fused_flat = _try_fused_candidates(fused_ctx, token_ids, frontier, valid, slot)
        assert fused_flat is not None, f"fused path fell back at slot {slot}"
        ref_flat = _reference_candidates(ref_ctx, token_ids, frontier, valid, slot)
        _assert_bit_equal(fused_flat, ref_flat, f"flat slot={slot}")
        fused_flat_all.append(fused_flat.clone())
        ref_flat_all.append(ref_flat)
    _assert_bit_equal(
        fused_ctx.summary.max_path_logp, ref_ctx.summary.max_path_logp, "max_path_logp"
    )
    _assert_bit_equal(
        fused_ctx.summary.valid_depths, ref_ctx.summary.valid_depths, "valid_depths"
    )
    _assert_bit_equal(
        fused_ctx.summary.invalid_scores, ref_ctx.summary.invalid_scores, "invalid_scores"
    )
    return fused_flat_all, ref_flat_all


def test_parity_rows1_pow2():
    _run_loop(rows=1, width=8, count=16, seed=1)


def test_parity_rows2_pow2():
    _run_loop(rows=2, width=8, count=16, seed=2)


def test_parity_non_pow2_cols():
    _run_loop(rows=1, width=6, count=10, seed=3)


def test_parity_broadcast_valid():
    _run_loop(rows=2, width=8, count=16, seed=4, broadcast_valid=True)


def test_parity_nan_inf_injection():
    fused_flat, ref_flat = _run_loop(rows=1, width=8, count=16, seed=5, inject_bad=True)
    for slot in (3, 7, 11):
        assert torch.isnan(ref_flat[slot]).any(), "reference should contain NaN"
        assert torch.isnan(fused_flat[slot]).any(), "fused should propagate NaN"


def test_end_to_end_candidates_uses_fused(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_TREE_CONFIDENCE_FUSED", "1")
    monkeypatch.setattr(base_confidence, "_FUSED_WARNED", False)
    ctx = _make_ctx(rows=2, seed=7)
    ref_ctx = _make_ctx(rows=2, seed=7)
    ref_ctx.summary = _clone_summary(ref_ctx.summary)
    token_ids, frontier, valid = _round_inputs(2, 8, 16, 700)
    flat = ctx.candidates(token_ids, frontier, valid, 0)
    ref_flat = _reference_candidates(ref_ctx, token_ids, frontier, valid, 0)
    assert not base_confidence._FUSED_WARNED, "fused path silently fell back"
    _assert_bit_equal(flat, ref_flat, "end-to-end flat")


def test_env_gate_disables_fused(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_TREE_CONFIDENCE_FUSED", "0")
    ctx = _make_ctx(rows=1, seed=8)
    token_ids, frontier, valid = _round_inputs(1, 8, 16, 800)
    assert _try_fused_candidates(ctx, token_ids, frontier, valid, 0) is None



# --------------------------------------------------------------------------
# Scorer-confidence mode (the production scorer_logprob source).
# --------------------------------------------------------------------------


def _make_scorer_ctx(rows, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    path_scores = torch.randn((rows, POOL), generator=gen) * 2.0 - 4.0
    summary = TreeScoreSummary(
        torch.full((rows, DEPTHS), -torch.inf),
        torch.zeros((rows, DEPTHS), dtype=torch.bool),
        torch.zeros((rows,), dtype=torch.bool),
    )
    return ScorerConfidenceContext(
        path_scores.to(DEVICE),
        TreeScoreSummary(
            summary.max_path_logp.to(DEVICE),
            summary.valid_depths.to(DEVICE),
            summary.invalid_scores.to(DEVICE),
        ),
    )


def _reference_scorer_candidates(ctx, token_ids, frontier, valid, slot, edge_scores):
    """Mirror of the Torch chain for ScorerConfidenceContext."""
    rows, width, count = token_ids.shape
    edge = edge_scores.float()
    paths = ctx.path_scores.gather(1, frontier).unsqueeze(-1) + edge
    flat = paths.masked_fill(~valid.unsqueeze(0), -torch.inf).reshape(rows, width * count)
    ctx.summary.max_path_logp[:, slot].copy_(flat.amax(dim=-1))
    ctx.summary.valid_depths[:, slot].fill_(True)
    invalid = torch.isnan(edge) | torch.isposinf(edge) | (edge > 0)
    invalid.logical_or_(torch.isnan(paths) | torch.isposinf(paths) | (paths > 0))
    invalid.logical_and_(valid.unsqueeze(0))
    ctx.summary.invalid_scores.logical_or_(invalid.reshape(rows, width * count).any(dim=-1))
    return flat


def _run_scorer_loop(rows, width, count, seed, dtype):
    fused_ctx = _make_scorer_ctx(rows, seed)
    ref_ctx = _make_scorer_ctx(rows, seed)
    ref_ctx.summary = _clone_summary(ref_ctx.summary)
    gen = torch.Generator(device="cpu").manual_seed(seed * 7)
    for slot in range(DEPTHS):
        token_ids, frontier, valid = _round_inputs(rows, width, count, seed * 100 + slot)
        edge = (-torch.rand((rows, width, count), generator=gen) * 8.0).to(dtype).to(DEVICE)
        fused_flat = _try_fused_candidates(fused_ctx, token_ids, frontier, valid, slot, edge)
        assert fused_flat is not None, f"scorer fused path fell back at slot {slot}"
        ref_flat = _reference_scorer_candidates(ref_ctx, token_ids, frontier, valid, slot, edge)
        _assert_bit_equal(fused_flat, ref_flat, f"scorer flat slot={slot}")
    _assert_bit_equal(
        fused_ctx.summary.max_path_logp, ref_ctx.summary.max_path_logp, "scorer max_path_logp"
    )
    _assert_bit_equal(
        fused_ctx.summary.valid_depths, ref_ctx.summary.valid_depths, "scorer valid_depths"
    )
    _assert_bit_equal(
        fused_ctx.summary.invalid_scores, ref_ctx.summary.invalid_scores, "scorer invalid_scores"
    )


def test_parity_scorer_fp32():
    _run_scorer_loop(rows=2, width=8, count=16, seed=11, dtype=torch.float32)


def test_parity_scorer_bf16():
    _run_scorer_loop(rows=1, width=8, count=16, seed=12, dtype=torch.bfloat16)


def test_scorer_invalid_edge_raises():
    ctx = _make_scorer_ctx(rows=1, seed=13)
    token_ids, frontier, valid = _round_inputs(1, 8, 16, 1300)
    bad_edge = torch.zeros((1, 8, 15), device=DEVICE)
    with pytest.raises(TreeLayoutError, match="scorer-confidence edge"):
        _try_fused_candidates(ctx, token_ids, frontier, valid, 0, bad_edge)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

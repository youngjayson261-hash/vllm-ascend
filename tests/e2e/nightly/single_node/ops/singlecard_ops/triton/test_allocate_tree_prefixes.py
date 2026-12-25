# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check threshold-first allocation against a serial CPU prefix allocator."""

import math
from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.worker.v2.spec_decode.tree.device_budget import DeviceTreeBudget

BUDGET = 32
MAX_REQUESTS = 128


def _reference(scores, nodes, caps, total, tau):
    """Change one legal prefix at a time. Ties favor the earlier batch row."""
    rows = len(scores)
    valid = [min(n, cap) for n, cap in zip(nodes, caps)]
    first = [sum(x >= math.log(tau) for x in row[:n]) for row, n in zip(scores, valid)]
    drafts = [max(k, 1) for k in first]
    demand = rows + sum(drafts)
    delta = total - demand

    def next_score(i):
        return scores[i][drafts[i]] if drafts[i] < valid[i] else -math.inf

    for _ in range(abs(delta)):
        if delta > 0:
            eligible = (i for i in range(rows) if drafts[i] < caps[i])
            i = max(eligible, key=lambda j: (next_score(j), -j))
            drafts[i] += 1
        else:
            eligible = (i for i in range(rows) if drafts[i] > 1)
            i = min(eligible, key=lambda j: (scores[j][drafts[j] - 1], -j))
            drafts[i] -= 1

    counts = [min(d, n) for d, n in zip(drafts, valid if delta > 0 else first)]
    offsets = list(accumulate((d + 1 for d in drafts), initial=0))
    return first + [demand, delta], offsets, counts


@pytest.mark.parametrize(
    "total,peaks,nodes,caps,tau",
    [
        pytest.param(2, [0], [0], None, 0.3, id="empty-min"),
        pytest.param(16, [15], None, None, 1.0, id="threshold-inclusive"),
        pytest.param(33, [1], None, None, 1e-17, id="full-tree"),
        pytest.param(16, [7, 7], None, None, 0.3, id="balanced-exact"),
        pytest.param(24, [4, 4], None, [2, 32], 0.3, id="fill-left-capped"),
        pytest.param(24, [4, 4], None, [32, 2], 0.3, id="fill-right-capped"),
        pytest.param(17, [10, 10], None, None, 0.3, id="trim-ties"),
        pytest.param(17, [2, 2], None, None, 0.3, id="fill-ties"),
        pytest.param(24, [0, 3], [0, 3], None, 0.3, id="insufficient-candidates"),
        pytest.param(16, [0, 4, 8], None, None, 0.3, id="exact-with-placeholder"),
        pytest.param(40, [0, 2, 4, 1], [0, 2, 4, 1], None, 0.3, id="pad-inactive"),
        pytest.param(80, [15] * 8, None, None, 0.3, id="global-r8-trim"),
        pytest.param(152, [1, 2, 0, 7] * 4, None, None, 0.3, id="global-r16-fill"),
        pytest.param(218, list(range(23)), None, None, 0.3, id="global-r23-trim"),
        pytest.param(64, [32] * 32, None, None, 0.3, id="min-capacity"),
        pytest.param(1056, [1] * 32, None, None, 0.3, id="max-capacity"),
        pytest.param(304, [12] * 31, None, None, 0.3, id="r31-trim"),
        pytest.param(304, [2] * 32, None, None, 0.3, id="r32-fill"),
        pytest.param(320, [10] * 32 + [0], None, None, 0.3, id="r33-trim-empty-last"),
        pytest.param(320, [8] * 32 + [31], None, None, 0.3, id="r33-exact"),
        pytest.param(468, [0, 1, 2, 3] * 12, None, None, 0.3, id="r48-fill"),
        pytest.param(512, [12, 1, 4, 20] * 13, [32, 0, 4, 32] * 13, None, 0.3, id="r52-short-tree"),
        pytest.param(640, [9] * 64, None, None, 0.3, id="r64-exact"),
        pytest.param(650, [1] * 65, None, None, 0.3, id="r65-third-tile"),
        pytest.param(256, [32] * 128, None, None, 0.3, id="r128-min"),
        pytest.param(4224, [0] * 128, [0] * 128, None, 0.3, id="r128-full-padding"),
    ],
)
def test_allocate_tree_prefixes(total, peaks, nodes, caps, tau):
    rows = len(peaks)
    nodes = nodes or [BUDGET] * rows
    # Ordered cumulative log scores with ties within and across requests.
    scores = [[-(j // 2) / BUDGET if j < k else -2.0 - j // 2 for j in range(BUDGET)] for k in peaks]
    first, offsets, counts = _reference(scores, nodes, caps or [BUDGET] * rows, total, tau)
    device = torch.device("npu")
    budget = DeviceTreeBudget(MAX_REQUESTS, BUDGET, tau, device)
    # Record in ascending persistent slots, then execute in reverse batch order.
    slots = torch.arange(MAX_REQUESTS - rows, MAX_REQUESTS, dtype=torch.int32, device=device)
    index = slots.flip(0).contiguous()
    budget.record(slots, SimpleNamespace(node_scores=torch.tensor(scores[::-1], dtype=torch.float32, device=device)))
    original = torch.tensor([0] * (MAX_REQUESTS - rows) + nodes[::-1], dtype=torch.int32)
    state = SimpleNamespace(tree_num_nodes=original.to(device))

    logits, starts, k, actual = budget.reallocate_drafts(index, total, state, caps=caps)
    assert k == total - rows
    checks = ((budget.first_pass[: rows + 2], first), (starts, offsets), (logits, offsets), (actual, counts))
    for result, expected in checks:
        torch.testing.assert_close(result.cpu(), torch.tensor(expected, dtype=torch.int32), atol=0, rtol=0)

    # Sentinel ones on both axes make inactive columns observable even for a prefix.
    visible = torch.ones((rows, BUDGET, BUDGET), dtype=torch.bool, device=device)
    batch = SimpleNamespace(idx_mapping=index, tree_num_nodes=state.tree_num_nodes[index], tree_visibility=visible)
    budget.mask_batch(batch, actual)
    keep = torch.arange(BUDGET)[None, :] < torch.tensor(counts)[:, None]
    assert torch.equal(visible.cpu(), keep[:, :, None] & keep[:, None, :])
    assert torch.equal(batch.tree_num_nodes.cpu(), torch.tensor(counts, dtype=torch.int32))
    assert torch.equal(state.tree_num_nodes.cpu(), original)

    # Mixed steps restore the threshold policy on a separate gathered copy.
    if caps is None:
        batch.tree_num_nodes = state.tree_num_nodes[index]
        batch.tree_visibility = torch.ones_like(visible)
        budget.mask_batch(batch, None)
        assert torch.equal(batch.tree_num_nodes.cpu(), torch.tensor(first[:rows], dtype=torch.int32))


def test_reject_invalid_schedules():
    device = torch.device("npu")
    budget = DeviceTreeBudget(MAX_REQUESTS, BUDGET, 0.3, device)
    index = torch.arange(3, device=device, dtype=torch.int32)
    for total, caps in ((5, None), (100, None), (16, [0, 32, 32]), (16, [1, 32, 32])):
        with pytest.raises(ValueError):
            budget.reallocate_drafts(index, total, None, caps=caps)
    with pytest.raises(TypeError):
        budget.reallocate_drafts(index, 16, None, caps=index)
    with pytest.raises(ValueError):
        DeviceTreeBudget(MAX_REQUESTS + 1, BUDGET, 0.3, device)

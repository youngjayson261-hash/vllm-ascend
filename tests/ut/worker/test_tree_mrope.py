# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState
from vllm_ascend.worker.v2.model_states.tree_mamba_hybrid import AscendTreeMambaHybridModelState


@pytest.mark.parametrize("ragged", [True, False], ids=["ragged", "uniform"])
def test_tree_mrope_siblings_keep_distinct_kv_slots(ragged):
    state = AscendTreeMambaHybridModelState.__new__(AscendTreeMambaHybridModelState)
    config = {"budget": 64, "ragged_verify": ragged, "verify_attention_backend": "fa3", "tau": 0.1 if ragged else 0.0}
    state.vllm_config = SimpleNamespace(additional_config={"tree_spec_config": config})

    # Two prefill tokens, a root with two children, and one graph padding row.
    slots = torch.tensor([5, 6, 100, 101, 102, 103])
    logical = torch.tensor([5, 6, 100, 101, 101, 0])
    batch = SimpleNamespace(
        num_tokens=5, num_draft_tokens=2, positions=logical.clone(), kv_cache_positions=slots.clone()
    )
    offsets = torch.tensor([[0], [7], [-3]])
    storage = torch.full((3, 8), -1)
    positions = storage[:, :6]
    positions[:, :5] = slots[:5] + offsets
    expected = storage.clone()
    if ragged:
        expected[:, :5] = logical[:5] + offsets

    with patch.object(AscendMambaHybridModelState, "prepare_inputs", return_value={"positions": positions}):
        result = state.prepare_inputs(batch, None)

    assert result["positions"] is positions
    assert torch.equal(storage, expected)
    assert torch.equal(batch.kv_cache_positions, slots)
    assert torch.equal(batch.positions, logical)

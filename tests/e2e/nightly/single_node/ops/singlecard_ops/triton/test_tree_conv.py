# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare global Tree Conv outputs and the complete in-place state with the original kernel."""

import pytest
import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

from vllm_ascend.ops.triton.spec_decode.tree import tree_conv


@pytest.mark.parametrize(
    "lengths,tokens",
    [
        ([2, 3, 0, 0], 8),
        ([65, 3, 0, 0], 75),
        ([2, 2, 2, 2], 8),
        ([65, 65, 65, 65], 260),
    ],
)
@pytest.mark.parametrize("with_bias,activation", [(False, False), (True, True)])
def test_global_tree_conv(monkeypatch, lengths, tokens, with_bias, activation):
    rows, dim, capacity = len(lengths), 144, 65
    history = 3 * rows
    offsets = [0]
    windows = torch.zeros((tokens, 4), dtype=torch.int32)
    pages = torch.full((rows, capacity), -1, dtype=torch.int32)
    for row, length in enumerate(lengths):
        start = offsets[-1]
        offsets.append(start + length)
        if not length:
            continue
        pages.view(-1)[start] = row + 1
        taps = [3 * row + i for i in range(3)]
        for token in range(start, start + length):
            # Include a sibling of the second token, sharing the same parent.
            if token == start + 2:
                taps.pop()
            windows[token] = torch.tensor([*taps[-3:], history + token])
            taps.append(history + token)

    rng = torch.Generator().manual_seed(103)

    def values(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.bfloat16).to("npu")

    state = values(rows + 1, capacity + 3, dim)
    if is_conv_state_dim_first():
        state = state.transpose(1, 2).contiguous()
    inputs = dict(
        x=values(tokens, dim),
        weight=values(dim, 4),
        cache_indices=pages.to("npu"),
        query_start_loc=torch.tensor(offsets, dtype=torch.int32, device="npu"),
        window_rows=windows.to("npu"),
        prefix_src=torch.tensor([[3, 0, 3]] * rows, dtype=torch.int32, device="npu"),
        bias=values(dim) if with_bias else None,
        activation=activation,
    )
    selected = []
    live_kernel = tree_conv._tree_conv_kernel_live

    class LiveKernel:
        def __getitem__(self, grid):
            selected.append(grid)
            return live_kernel[grid]

    monkeypatch.setattr(tree_conv, "_tree_conv_kernel_live", LiveKernel())
    reference_state = state.clone()
    expected = tree_conv.tree_causal_conv1d_triton(conv_state=reference_state, **inputs)
    assert not selected
    actual = tree_conv.tree_causal_conv1d_triton(conv_state=state, use_global_tree_conv=True, **inputs)
    assert bool(selected) == (tokens < rows * capacity)
    # Token padding is uninitialized. Empty pages and unwritten columns must be unchanged.
    torch.testing.assert_close(actual[: offsets[-1]], expected[: offsets[-1]], rtol=0, atol=0)
    torch.testing.assert_close(state, reference_state, rtol=0, atol=0)

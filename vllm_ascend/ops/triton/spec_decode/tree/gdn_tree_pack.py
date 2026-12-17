# SPDX-License-Identifier: Apache-2.0
"""Fused exact-ragged GDN page packing and FULL verify-plan binding."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_cells", "rows"])
def _pack_bind_gdn_tree_pages_kernel(
    state,
    init,
    pack_indices,
    token_indices,
    pack_padding,
    plan_padding,
    out_indices,
    actual_seq_lengths,
    packed_state,
    packed_init,
    plan_state,
    plan_init,
    plan_token,
    plan_out,
    plan_lengths,
    num_cells,
    rows,
    BLOCK: tl.constexpr,
):
    cells = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = cells < num_cells
    pack_src = tl.load(pack_indices + cells, mask=valid, other=0)
    pack_pad = tl.load(pack_padding + cells, mask=valid, other=1)
    pack_valid = valid & (pack_pad == 0)
    tl.store(
        packed_state + cells,
        tl.load(state + pack_src, mask=pack_valid, other=0),
        mask=valid,
    )
    tl.store(
        packed_init + cells,
        tl.load(init + pack_src, mask=pack_valid, other=0),
        mask=valid,
    )

    # A fixed-grid cell names a packed token.  Chase that token back to its
    # original row-major tree cell directly, without materializing a gather
    # from the packed intermediate and without a second mask kernel.
    token = tl.load(token_indices + cells, mask=valid, other=0)
    tl.store(plan_token + cells, token, mask=valid)
    tl.store(
        plan_out + cells,
        tl.load(out_indices + cells, mask=valid, other=0),
        mask=valid,
    )
    length_valid = cells < rows + 1
    tl.store(
        plan_lengths + cells,
        tl.load(actual_seq_lengths + cells, mask=length_valid, other=0),
        mask=length_valid,
    )
    plan_pad = tl.load(plan_padding + cells, mask=valid, other=1)
    plan_valid = valid & (plan_pad == 0)
    plan_src = tl.load(pack_indices + token, mask=valid, other=0)
    tl.store(
        plan_state + cells,
        tl.load(state + plan_src, mask=plan_valid, other=-1),
        mask=valid,
    )
    tl.store(
        plan_init + cells,
        tl.load(init + plan_src, mask=plan_valid, other=-1),
        mask=valid,
    )


def pack_bind_gdn_tree_pages(state, init, geometry, graph_plan, *, packed_state_out=None, packed_init_out=None):
    """Produce packed conv pages and graph-owned verify pages in one launch.

    ``None`` requests the original PyTorch path.  The fast path is deliberately
    restricted to contiguous int32 NPU tables and exact-ragged shared geometry.
    """
    if (
        state.device.type != "npu"
        or state.device != init.device
        or state.dtype != torch.int32
        or init.dtype != torch.int32
        or state.shape != init.shape
        or state.ndim != 2
        or state.shape[0] == 0
        or state.shape[1] < 2
        or not state.is_contiguous()
        or not init.is_contiguous()
        or geometry is None
        or (geometry.rows, geometry.slots) != state.shape
        or (graph_plan.rows, graph_plan.slots) != state.shape
    ):
        return None
    if packed_state_out is None:
        packed_state = torch.empty_like(state)
    else:
        if packed_state_out.shape != state.shape or not packed_state_out.is_contiguous():
            return None
        packed_state = packed_state_out
    if packed_init_out is None:
        packed_init = torch.empty_like(init)
    else:
        if packed_init_out.shape != init.shape or not packed_init_out.is_contiguous():
            return None
        packed_init = packed_init_out
    cells = state.numel()
    block = min(512, triton.next_power_of_2(cells))
    _pack_bind_gdn_tree_pages_kernel[(triton.cdiv(cells, block),)](
        state,
        init,
        geometry.pack_indices,
        geometry.token_indices,
        geometry.pack_padding,
        geometry.plan_padding,
        geometry.out_indices,
        geometry.actual_seq_lengths,
        packed_state,
        packed_init,
        graph_plan.state_indices,
        graph_plan.init_state_indices,
        graph_plan.token_indices,
        graph_plan.out_indices,
        graph_plan.actual_seq_lengths,
        cells,
        state.shape[0],
        block,
        multibuffer=False,
        unit_flag=False,
    )
    return packed_state, packed_init

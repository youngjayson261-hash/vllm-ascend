# SPDX-License-Identifier: Apache-2.0
"""FULL replay only. Read group-private pages and the shared logical geometry."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["rows"])
def _ragged_bind_kernel(
    pages,
    parents,
    pack_indices,
    pack_padding,
    plan_padding,
    token_indices,
    out_indices,
    lengths,
    starts,
    accepted,
    packed,
    initial,
    plan_state,
    plan_initial,
    plan_tokens,
    plan_out,
    plan_lengths,
    spec_lengths,
    spec_starts,
    spec_accepted,
    token_range,
    sequence_masks,
    PAGE_STRIDE: tl.constexpr,
    rows,
    SLOTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < rows * SLOTS
    nonempty = tl.load(lengths + i + 1, mask=i < rows, other=0) > 0
    tl.store(sequence_masks + i, nonempty, mask=i < rows)
    src = tl.load(pack_indices + i, mask=valid, other=0).to(tl.int32)
    live = valid & (tl.load(pack_padding + i, mask=valid, other=1) == 0)
    parent = tl.load(parents + src, mask=live, other=0).to(tl.int32)
    parent_ok = live & (parent >= 0) & (parent < SLOTS)
    prev = tl.where(parent_ok, (src // SLOTS) * SLOTS + parent, 0)
    tl.store(packed + i, tl.load(pages + src + (src // SLOTS) * (PAGE_STRIDE - SLOTS), mask=live, other=0), mask=valid)
    tl.store(
        initial + i,
        tl.load(pages + prev + (prev // SLOTS) * (PAGE_STRIDE - SLOTS), mask=parent_ok, other=0),
        mask=valid,
    )
    tl.store(token_range + i, i, mask=live)

    # For an active grid cell i, pack_indices[token_indices[i]] == i.
    # Use its row directly, never read an inactive parent's sentinel.
    active = valid & (tl.load(plan_padding + i, mask=valid, other=1) == 0)
    p = tl.load(parents + i, mask=active, other=0).to(tl.int32)
    p_ok = active & (p >= 0) & (p < SLOTS)
    previous = tl.where(p_ok, (i // SLOTS) * SLOTS + p, 0)
    tl.store(
        plan_state + i, tl.load(pages + i + (i // SLOTS) * (PAGE_STRIDE - SLOTS), mask=active, other=-1), mask=valid
    )
    tl.store(
        plan_initial + i,
        tl.load(pages + previous + (previous // SLOTS) * (PAGE_STRIDE - SLOTS), mask=p_ok, other=-1),
        mask=valid,
    )
    tl.store(plan_tokens + i, tl.load(token_indices + i, mask=valid, other=0), mask=valid)
    tl.store(plan_out + i, tl.load(out_indices + i, mask=valid, other=0), mask=valid)
    length = tl.load(lengths + i, mask=i <= rows, other=0)
    tl.store(plan_lengths + i, length, mask=i <= rows)
    tl.store(spec_lengths + i, length, mask=i <= rows)
    tl.store(spec_starts + i, tl.load(starts + i, mask=i <= rows, other=0), mask=i <= rows)
    tl.store(spec_accepted + i, tl.load(accepted + i, mask=i < rows, other=0), mask=i < rows)


def bind_ragged_pages(pages, tree, starts, accepted, metadata, spec_lengths, token_range):
    """Bind packed pages, plan and live token prefix. Leave token tail untouched."""
    geometry = tree.exact_ragged_geometry
    spec = metadata.spec_decode_metadata
    plan = spec.verify_plan
    if geometry is None or plan is None or (geometry.rows, geometry.slots) != (plan.rows, plan.slots):
        return False
    if not (
        spec_lengths.device == token_range.device == pages.device
        and spec_lengths.dtype == token_range.dtype == torch.int32
        and spec_lengths.is_contiguous()
        and token_range.is_contiguous()
        and spec_lengths.numel() >= plan.rows + 1
        and token_range.numel() >= pages.numel()
    ):
        return False
    mask = metadata.spec_sequence_masks
    if (
        pages.device.type != "npu"
        or pages.dtype != torch.int32
        or pages.ndim != 2
        or pages.stride(1) != 1
        or pages.stride(0) < plan.slots
        or mask is None
        or mask.shape != (plan.rows,)
        or mask.device != pages.device
        or mask.dtype != torch.bool
        or not mask.is_contiguous()
    ):
        return False
    if (
        not tree.query_widths
        or len(tree.query_widths) != plan.rows
        or any(w != 0 and not 2 <= w <= plan.slots for w in tree.query_widths)
    ):
        return False
    if (
        pages.shape != (plan.rows, plan.slots)
        or tree.init_state_columns.shape != pages.shape
        or tree.init_state_columns.device != pages.device
        or not tree.init_state_columns.is_contiguous()
    ):
        return False
    if not (
        starts.shape == (plan.rows + 1,)
        and accepted.shape == (plan.rows,)
        and starts.is_contiguous()
        and accepted.is_contiguous()
        and starts.device == accepted.device == pages.device
    ):
        return False
    # Keep the four-row tile. Large batches split the cell grid, never the
    # physical page table or the per-request length arrays.
    block = min(512, triton.next_power_of_2(pages.numel()))
    _ragged_bind_kernel[(triton.cdiv(pages.numel(), block),)](
        pages,
        tree.init_state_columns,
        geometry.pack_indices,
        geometry.pack_padding,
        geometry.plan_padding,
        geometry.token_indices,
        geometry.out_indices,
        geometry.actual_seq_lengths,
        starts,
        accepted,
        metadata.spec_state_indices_tensor,
        spec.init_state_indices,
        plan.state_indices,
        plan.init_state_indices,
        plan.token_indices,
        plan.out_indices,
        plan.actual_seq_lengths,
        spec_lengths,
        metadata.spec_query_start_loc,
        metadata.num_accepted_tokens,
        token_range,
        mask,
        pages.stride(0),
        plan.rows,
        plan.slots,
        block,
        multibuffer=False,
        unit_flag=False,
    )
    return True

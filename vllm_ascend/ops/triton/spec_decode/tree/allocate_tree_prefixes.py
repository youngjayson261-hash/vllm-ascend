# SPDX-License-Identifier: Apache-2.0
"""Device-side prefix selection and packed query boundaries for DFlash trees."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["draft_slots", "cap0", "cap1", "log_tau"])
def _allocate_tree_prefixes_kernel(
    score_ptr,
    nodes_ptr,
    index_ptr,
    cu_ptr,
    count_ptr,
    first_ptr,
    draft_slots,
    cap0,
    cap1,
    log_tau,
    ROWS: tl.constexpr,
    BUDGET: tl.constexpr,
):
    col = tl.arange(0, BUDGET)
    idx0 = tl.load(index_ptr).to(tl.int32)
    n0 = tl.minimum(tl.load(nodes_ptr + idx0), cap0)
    a = tl.load(score_ptr + idx0 * BUDGET + col)
    a = tl.where(col < n0, a, -float("inf"))
    k0 = tl.sum((a >= log_tau).to(tl.int32), axis=0)
    p0 = tl.maximum(k0, 1)
    tl.store(first_ptr, k0)
    if ROWS == 2:
        idx1 = tl.load(index_ptr + 1).to(tl.int32)
        n1 = tl.minimum(tl.load(nodes_ptr + idx1), cap1)
        b = tl.load(score_ptr + idx1 * BUDGET + col)
        b = tl.where(col < n1, b, -float("inf"))
        k1 = tl.sum((b >= log_tau).to(tl.int32), axis=0)
        p1 = tl.maximum(k1, 1)
        tl.store(first_ptr + 1, k1)
        delta = draft_slots - p0 - p1
        # A later node loses ties, and B loses cross-request ties.
        if delta < 0:
            eligible_b = (col > 0) & (col < k1)
            weaker_b = (b[None, :] <= a[:, None]) & eligible_b[None, :]
            deletion_rank = k0 - 1 - col + tl.sum(weaker_b.to(tl.int32), axis=1)
            remove_a = (col > 0) & (col < k0) & (deletion_rank < -delta)
            take0 = p0 - tl.sum(remove_a.to(tl.int32), axis=0)
        else:
            if delta > 0:
                # Only below-threshold suffixes compete to fill the slack.
                # Invalid rows are at -inf and cannot beat real candidates.
                extra_b = (col >= p1) & (col < cap1)
                better_b = (b[None, :] > a[:, None]) & extra_b[None, :]
                fill_rank = col - p0 + tl.sum(better_b.to(tl.int32), axis=1)
                add_a = (col >= p0) & (col < cap0) & (fill_rank < delta)
                take0 = p0 + tl.sum(add_a.to(tl.int32), axis=0)
            else:
                take0 = p0
        take1 = draft_slots - take0
        tl.store(cu_ptr + 2, draft_slots + 2)
        tl.store(count_ptr + 1, tl.minimum(take1, tl.where(delta > 0, n1, k1)))
    else:
        delta = draft_slots - p0
        take0 = p0 + delta
    # Fixed-size device evidence. Only a dedicated non-timed audit reads it.
    tl.store(first_ptr + ROWS, draft_slots + ROWS - delta)
    tl.store(first_ptr + ROWS + 1, delta)
    tl.store(cu_ptr, 0)
    tl.store(cu_ptr + 1, 1 + take0)
    tl.store(count_ptr, tl.minimum(take0, tl.where(delta > 0, n0, k0)))


@triton.jit(do_not_specialize=["rows", "draft_slots", "log_tau"])
def _tau_scan_kernel(
    score_ptr,
    nodes_ptr,
    index_ptr,
    first_ptr,
    rows,
    draft_slots,
    log_tau,
    BLOCK: tl.constexpr,
    BUDGET: tl.constexpr,
):
    rid = tl.arange(0, BLOCK)
    col = tl.arange(0, BUDGET)
    valid = rid < rows
    idx = tl.load(index_ptr + rid, mask=valid, other=0).to(tl.int32)
    n = tl.load(nodes_ptr + idx)
    scores = tl.load(score_ptr + idx[:, None] * BUDGET + col[None, :])
    active = (col[None, :] < n[:, None]) & (scores >= log_tau)
    k = tl.sum(active.to(tl.int32), axis=1)
    physical = tl.sum(tl.where(valid, tl.maximum(k, 1), 0), axis=0)
    tl.store(first_ptr + rid, k, mask=valid)
    tl.store(first_ptr + rows, physical + rows)
    tl.store(first_ptr + rows + 1, draft_slots - physical)


@triton.jit(do_not_specialize=["rows"])
def _balance_threshold_kernel(
    score_ptr,
    nodes_ptr,
    index_ptr,
    first_ptr,
    width_ptr,
    count_ptr,
    rows,
    BUDGET: tl.constexpr,
):
    rid = tl.program_id(0)
    delta = tl.load(first_ptr + rows + 1)
    k = tl.load(first_ptr + rid)
    physical = tl.maximum(k, 1)
    idx = tl.load(index_ptr + rid).to(tl.int32)
    n = tl.load(nodes_ptr + idx)
    col = tl.arange(0, BUDGET)
    # Only suffix nodes from the relevant side of the threshold participate.
    # For removals the key is (score, -request, -node); reverse it for fills.
    if delta != 0:
        a = tl.load(score_ptr + idx * BUDGET + col)
        a = tl.where(col < n, a, -float("inf"))
        ranks = tl.zeros((BUDGET,), dtype=tl.int32)
        for j in range(0, rows):
            other = tl.load(index_ptr + j).to(tl.int32)
            n_other = tl.load(nodes_ptr + other)
            k_other = tl.load(first_ptr + j)
            b = tl.load(score_ptr + other * BUDGET + col)
            b = tl.where(col < n_other, b, -float("inf"))
            later = (j > rid) | ((j == rid) & (col[None, :] > col[:, None]))
            earlier = (j < rid) | ((j == rid) & (col[None, :] < col[:, None]))
            same = b[None, :] == a[:, None]
            weaker = (b[None, :] < a[:, None]) | (same & later)
            stronger = (b[None, :] > a[:, None]) | (same & earlier)
            drop = weaker & ((col > 0) & (col < k_other))[None, :]
            add = stronger & (col >= tl.maximum(k_other, 1))[None, :]
            before = tl.where(delta < 0, drop, add)
            ranks = ranks + tl.sum(before.to(tl.int32), axis=1)
        to_drop = (col > 0) & (col < k) & (ranks < -delta)
        to_add = (col >= physical) & (ranks < delta)
        final_width = physical + tl.sum(to_add.to(tl.int32), axis=0) - tl.sum(to_drop.to(tl.int32), axis=0)
    else:
        final_width = physical
    tl.store(width_ptr + rid, final_width + 1)
    tl.store(count_ptr + rid, tl.minimum(final_width, tl.where(delta > 0, n, k)))


@triton.jit(do_not_specialize=["rows"])
def _device_boundaries_kernel(width_ptr, cu_ptr, rows, BLOCK: tl.constexpr, TILE: tl.constexpr):
    row = tl.arange(0, BLOCK)
    width = tl.load(width_ptr + row, mask=row < rows, other=0)
    # Each tile writes disjoint offsets, but includes all earlier requests in its prefix.
    if BLOCK == TILE:
        out = row
        tl.store(cu_ptr, 0)
    else:
        tile = tl.program_id(0)
        out = tile * TILE + tl.arange(0, TILE)
        if tile == 0:
            tl.store(cu_ptr, 0)
    end = tl.sum(tl.where(row[None, :] <= out[:, None], width[None, :], 0), axis=1)
    tl.store(cu_ptr + 1 + out, end, mask=out < rows)

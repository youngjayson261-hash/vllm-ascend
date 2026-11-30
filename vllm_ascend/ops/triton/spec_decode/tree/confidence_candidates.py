"""Fused per-round confidence candidate accumulation for the tree builder.

The Torch reference chain in ``ConfidenceContext.candidates`` launches ~15-23
small kernels per draft round (edge gather/subtract, path accumulate, masked
fill, amax, finite checks, running invalid OR).  With 15 rounds per step this
is the dominant host-launch storm of the tau crop path.  All operations are
exact in FP32 (gathers, adds, comparisons, max/any have no accumulation-order
dependence), so this kernel is bit-identical to the Torch chain while issuing
a single launch per round.  It serves both confidence sources:

- base (``base_full_vocab``): edge = logits gather - logsumexp normalizer
- scorer (``scorer_logprob``): edge = precomputed per-candidate log probs
"""

from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num


@triton.jit(do_not_specialize=["num_reqs", "slot", "num_cols"])
def fused_confidence_candidates_kernel(
    logits_ptr,  # [R, depths, vocab] fp32 (base mode only)
    log_norm_ptr,  # [R, depths] fp32 (base mode only)
    edge_ptr,  # [R, W, C] fp32 (scorer mode only)
    path_scores_ptr,  # [R, pool] fp32
    token_ids_ptr,  # [R, W, C] int64
    frontier_ptr,  # [R, W] int64
    valid_ptr,  # [W, C] bool viewed as int8 (may be broadcast)
    flat_out_ptr,  # [R, W*C] fp32
    max_path_logp_ptr,  # [R, depths] fp32
    valid_depths_ptr,  # [R, depths] bool viewed as int8
    invalid_ptr,  # [R] bool viewed as int8
    num_reqs,
    slot,
    num_cols,
    stride_logits_r,
    stride_logits_d,
    stride_log_norm_r,
    stride_edge_r,
    stride_edge_w,
    stride_edge_c,
    stride_path_r,
    stride_tokens_r,
    stride_tokens_w,
    stride_frontier_r,
    stride_valid_w,
    stride_valid_c,
    stride_flat_r,
    stride_maxp_r,
    stride_vd_r,
    C,
    WC_PAD: tl.constexpr,
    EDGE_FROM_SCORES: tl.constexpr,
):
    """One program per request: edge log-probs, path accumulate, masked
    flatten, running max and invalid detection in registers."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    lanes = tl.arange(0, WC_PAD)
    req = pid
    while req < num_reqs:
        live = lanes < num_cols
        w_idx = lanes // C
        c_idx = lanes - w_idx * C
        if EDGE_FROM_SCORES:
            edge = tl.load(
                edge_ptr + req * stride_edge_r + w_idx * stride_edge_w + c_idx * stride_edge_c,
                mask=live,
                other=0.0,
            ).to(tl.float32)
        else:
            tok = tl.load(
                token_ids_ptr + req * stride_tokens_r + w_idx * stride_tokens_w + c_idx,
                mask=live,
                other=0,
            )
            logit = tl.load(
                logits_ptr + req * stride_logits_r + slot * stride_logits_d + tok,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            norm = tl.load(log_norm_ptr + req * stride_log_norm_r + slot).to(tl.float32)
            edge = logit - norm
        fr = tl.load(frontier_ptr + req * stride_frontier_r + w_idx, mask=live, other=0)
        parent = tl.load(path_scores_ptr + req * stride_path_r + fr, mask=live, other=0.0).to(
            tl.float32
        )
        paths = parent + edge
        valid = (
            tl.load(valid_ptr + w_idx * stride_valid_w + c_idx * stride_valid_c, mask=live, other=0)
            != 0
        )
        flat = tl.where(valid, paths, float("-inf"))
        tl.store(flat_out_ptr + req * stride_flat_r + lanes, flat, mask=live)

        running_max = tl.max(tl.where(live, flat, float("-inf")), axis=0)
        # torch.amax propagates NaN; force the same so bitwise parity holds
        # even for degenerate (NaN-containing) logits.
        nan_present = tl.sum(((flat != flat) & live).to(tl.int32), axis=0) > 0
        running_max = tl.where(nan_present, float("nan"), running_max)
        tl.store(max_path_logp_ptr + req * stride_maxp_r + slot, running_max)
        tl.store(valid_depths_ptr + req * stride_vd_r + slot, 1)

        # Mirrors the Torch chain: a positive edge is invalid even when a
        # negative parent hides it, and masked padding never invalidates.
        edge_bad = (edge != edge) | (edge == float("inf")) | (edge > 0)
        paths_bad = (paths != paths) | (paths == float("inf")) | (paths > 0)
        bad = (edge_bad | paths_bad) & valid & live
        any_bad = tl.sum(bad.to(tl.int32), axis=0) > 0
        prev = tl.load(invalid_ptr + req) != 0
        tl.store(invalid_ptr + req, (prev | any_bad).to(tl.int8))
        req += nprog


def fused_confidence_candidates(
    logits: "object | None",
    log_normalizers: "object | None",
    edge_scores: "object | None",
    path_scores: "object",
    token_ids: "object",
    frontier: "object",
    valid: "object",
    slot: int,
    flat_out: "object",
    max_path_logp: "object",
    valid_depths: "object",
    invalid_scores: "object",
) -> None:
    """Launch the fused kernel; caller owns all output buffers.

    Exactly one of (logits, log_normalizers) or edge_scores selects the edge
    source; unused pointers receive a harmless dummy and are never read.
    """
    import torch

    rows, width, count = token_ids.shape
    num_cols = width * count
    wc_pad = triton.next_power_of_2(max(num_cols, 1))
    from_scores = edge_scores is not None
    if not from_scores and (logits is None or log_normalizers is None):
        raise ValueError("base mode requires logits and log_normalizers")
    dummy = path_scores
    edge = edge_scores if from_scores else dummy
    logits_arg = dummy if from_scores else logits
    norm_arg = dummy if from_scores else log_normalizers
    valid_i8 = valid.view(torch.int8) if valid.dtype == torch.bool else valid
    vd_i8 = valid_depths.view(torch.int8) if valid_depths.dtype == torch.bool else valid_depths
    inv_i8 = invalid_scores.view(torch.int8) if invalid_scores.dtype == torch.bool else invalid_scores
    grid = min(max(rows, 1), max(get_vectorcore_num(), 1))
    fused_confidence_candidates_kernel[(grid,)](
        logits_arg,
        norm_arg,
        edge,
        path_scores,
        token_ids,
        frontier,
        valid_i8,
        flat_out,
        max_path_logp,
        vd_i8,
        inv_i8,
        rows,
        slot,
        num_cols,
        logits_arg.stride(0),
        logits_arg.stride(1) if logits_arg.ndim > 1 else 0,
        norm_arg.stride(0),
        edge.stride(0) if edge.ndim > 1 else 0,
        edge.stride(1) if edge.ndim > 1 else 0,
        edge.stride(2) if edge.ndim > 2 else 0,
        path_scores.stride(0),
        token_ids.stride(0),
        token_ids.stride(1),
        frontier.stride(0),
        valid_i8.stride(0),
        valid_i8.stride(1) if valid_i8.ndim > 1 else 0,
        flat_out.stride(0),
        max_path_logp.stride(0),
        vd_i8.stride(0),
        count,
        WC_PAD=wc_pad,
        EDGE_FROM_SCORES=from_scores,
    )

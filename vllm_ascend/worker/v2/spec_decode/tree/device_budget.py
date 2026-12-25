# SPDX-License-Identifier: Apache-2.0
"""Threshold-first device allocation for independent 32-node proposals.

Initial physical widths include a root and at least one draft slot. Logical
counts can be zero. Parent-first descending prefixes come from the original
tree builder. Only an excess is removed, only a shortfall is filled.
"""

from __future__ import annotations

import math

import torch

from vllm_ascend.ascend_config import MAX_DEVICE_TREE_REQUESTS
from vllm_ascend.ops.triton.spec_decode.tree.allocate_tree_prefixes import (
    _allocate_tree_prefixes_kernel,
    _balance_threshold_kernel,
    _device_boundaries_kernel,
    _tau_scan_kernel,
)

_REQUEST_TILE = 32


class DeviceTreeBudget:
    """Keep proposal scores indexed by persistent request slot.

    Scores follow the lifetime of req_states.tree_num_nodes. A newly reused
    slot has zero valid nodes until its first complete tree is recorded.
    Only mask_batch edits visibility, and then only on gathered batch copies.
    """

    def __init__(self, max_num_reqs: int, budget: int, tau: float, device: torch.device):
        if budget != 32 or not 1 <= max_num_reqs <= MAX_DEVICE_TREE_REQUESTS or not 0 < tau <= 1:
            raise ValueError(
                f"Device tree allocation requires budget=32, max_num_seqs<={MAX_DEVICE_TREE_REQUESTS} and 0 < tau <= 1"
            )
        self.budget = budget
        self.log_tau = math.log(tau)
        self.first_pass = torch.empty(max_num_reqs + 2, dtype=torch.int32, device=device)
        self.node_scores = torch.zeros((max_num_reqs, budget), dtype=torch.float32, device=device)
        self.slots = torch.arange(budget, dtype=torch.int32, device=device)[None, :]

    def record(self, idx: torch.Tensor, tree) -> None:
        """Publish alongside the request state's tree tensors on the same stream."""
        self.node_scores[idx] = tree.node_scores

    def reallocate_drafts(self, idx_mapping: torch.Tensor, num_tokens: int, req_states, caps=None):
        """Return device offsets, physical draft count and logical counts.

        caps, when supplied, contains host-side scheduler draft upper bounds.
        Full-budget pure decode uses the default. One physical draft slot is
        required per request. If there are no valid proposals this is padding:
        num_nodes remains zero and sampling cannot accept that slot.
        """
        rows = idx_mapping.numel()
        if not 1 <= rows <= self.node_scores.shape[0] or idx_mapping.ndim != 1 or not idx_mapping.is_contiguous():
            raise ValueError("Device allocation requires a contiguous nonempty in-range index vector")
        if caps is None:
            caps = (self.budget,) * rows
        elif isinstance(caps, torch.Tensor):
            raise TypeError("caps must be the scheduler's host bounds, never a device tensor")
        else:
            caps = tuple(int(c) for c in caps)
        k = num_tokens - rows
        if len(caps) != rows or min(caps) < 1 or max(caps) > self.budget or not rows <= k <= sum(caps):
            raise ValueError(f"Infeasible device tree graph: R={rows}, K={k}, caps={caps}")
        cu = torch.empty(rows + 1, dtype=torch.int32, device=idx_mapping.device)
        counts = torch.empty(rows, dtype=torch.int32, device=idx_mapping.device)
        if rows > 2:
            # compact_device_batch admits only 32 scheduled drafts per request.
            if min(caps) != self.budget:
                raise ValueError("Short schedules must use the original mixed path")
            width = torch.empty_like(counts)
            # Grow only the request axis. Node storage and the per-request budget stay fixed.
            block = max(_REQUEST_TILE, 1 << (rows - 1).bit_length())
            _tau_scan_kernel[(1,)](
                self.node_scores,
                req_states.tree_num_nodes,
                idx_mapping,
                self.first_pass,
                rows,
                k,
                self.log_tau,
                block,
                self.budget,
                enable_auto_bind_sub_block=False,
            )
            _balance_threshold_kernel[(rows,)](
                self.node_scores,
                req_states.tree_num_nodes,
                idx_mapping,
                self.first_pass,
                width,
                counts,
                rows,
                self.budget,
                enable_auto_bind_sub_block=False,
            )
            _device_boundaries_kernel[((rows + _REQUEST_TILE - 1) // _REQUEST_TILE,)](
                width, cu, rows, block, _REQUEST_TILE, enable_auto_bind_sub_block=False
            )
            return cu, cu, k, counts
        _allocate_tree_prefixes_kernel[(1,)](
            self.node_scores,
            req_states.tree_num_nodes,
            idx_mapping,
            cu,
            counts,
            self.first_pass,
            k,
            caps[0],
            caps[-1],
            self.log_tau,
            ROWS=rows,
            BUDGET=self.budget,
            enable_auto_bind_sub_block=False,
        )
        # Pure decode has one logit per physical token, including the root.
        return cu, cu, k, counts

    def mask_batch(self, input_batch, counts: torch.Tensor | None) -> None:
        """Clear both axes of every inactive node, retaining the original links."""
        if counts is None:
            # Mixed/prefill batches retain the unmodified scheduler layout.
            # Apply the original confidence threshold to their gathered tree.
            scores = self.node_scores[input_batch.idx_mapping]
            valid = self.slots < input_batch.tree_num_nodes[:, None]
            counts = (valid & (scores >= self.log_tau)).sum(dim=1, dtype=torch.int32)
        keep = self.slots < counts[:, None]
        input_batch.tree_visibility.logical_and_(keep[:, :, None] & keep[:, None, :])
        input_batch.tree_num_nodes = counts

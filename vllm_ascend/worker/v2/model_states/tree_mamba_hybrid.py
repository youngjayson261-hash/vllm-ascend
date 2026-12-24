# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

import os

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridAttnMetadata
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.worker.v2.attn_utils import build_attn_metadata
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState
from vllm_ascend.worker.v2.spec_decode.tree.admitted_prerun import speculative_checkpoint
from vllm_ascend.worker.v2.spec_decode.tree.admitted_width import MAX_RAGGED_ROWS

if TYPE_CHECKING:
    from vllm_ascend.ops.gdn_attn_builder import AscendGDNHostMetadataBuilder
    from vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_pages import GDNTreePagePointers
    from vllm_ascend.worker.v2.spec_decode.tree.acceptance import TreeAcceptance
    from vllm_ascend.worker.v2.spec_decode.tree.metrics import TreeGraphStats
    from vllm_ascend.worker.v2.spec_decode.tree.shared_metadata import SharedGDNTreeMetadata


def _copy_active_tree_rows(cache, name, source, live, rows, capacity, pad):
    """Persistent, ordered-stream workspace. Only the active prefix can be dirty."""
    if not (0 < live <= rows <= capacity and source.shape[0] >= live):
        raise ValueError("Invalid active prefix for padded GDN inputs")
    entry = cache.get(name)
    shape = (capacity, *source.shape[1:])
    if entry is None:
        target = torch.full(shape, pad, device=source.device, dtype=source.dtype)
        previous = 0
    else:
        target, previous = entry
        if target.shape != shape or target.dtype != source.dtype or target.device != source.device:
            raise RuntimeError("GDN workspace shape, dtype or device changed")
    target[:live].copy_(source[:live], non_blocking=True)
    if previous > live:
        # Clear all removed rows even when B shrinks. A later, larger B must
        # never resurrect old pages or tree edges.
        target[live:previous].fill_(pad)
    cache[name] = (target, live)
    return target[:rows]


def _pad_batch_rows(table: torch.Tensor, num_reqs: int) -> torch.Tensor:
    """Extend a per-request draft-tree table to the padded batch size.

    The runner builds the tree tables for the requests it verified, while the
    attention metadata carries the padded batch and the builder selects table
    rows by batch row (FULL cudagraph replay). Zero is the neutral filler: a
    padded row reads as a linear row (``tree_num_nodes == 0``) and owns no
    verified token, so its entries never become a node of a draft tree.
    """
    if table.shape[0] >= num_reqs:
        return table[:num_reqs]
    filler = table.new_zeros((num_reqs - table.shape[0], *table.shape[1:]))
    return torch.cat((table, filler), dim=0)


@dataclass
class AscendTreeMambaHybridAttnMetadata(MambaHybridAttnMetadata):
    """Mamba metadata that also carries the draft-tree layout.

    ``AscendGDNAttentionMetadataBuilder`` needs the tree parent ids to point each
    node's recurrent state init at its parent's slot; every other builder ignores
    them.
    """

    tree_parents: torch.Tensor | None = None
    tree_num_nodes: torch.Tensor | None = None
    # Accepted draft nodes of the *previous* step and its sampled token count,
    # both ``[num_reqs]``-sized batches. The short conv needs them to rebuild the
    # committed history from the node the sampler accepted; ``None`` (or
    # ``num_sampled == 0``) keeps the history the previous op left behind.
    tree_prev_path: torch.Tensor | None = None
    tree_prev_num_sampled: torch.Tensor | None = None
    tree_depths: torch.Tensor | None = None
    shared_gdn_tree: "SharedGDNTreeMetadata | None" = None

    def get_extra_attn_kwargs(
        self,
        attn_metadata_builder: Any,
        num_reqs: int,
    ) -> dict[str, Any]:
        kwargs = super().get_extra_attn_kwargs(attn_metadata_builder, num_reqs)
        if not kwargs or self.tree_parents is None:
            return kwargs
        # Lazy import to avoid a model-state <-> attention-builder cycle.
        from vllm_ascend.ops.gdn_attn_builder import AscendGDNAttentionMetadataBuilder

        if not isinstance(attn_metadata_builder, AscendGDNAttentionMetadataBuilder):
            # Mamba2 / short-conv have no draft-tree state rollback.
            return kwargs
        # The runner copies the tree layout of the requests it verified; a FULL
        # graph replays with padded rows, which the builder selects by batch row
        # as well, so the tables have to cover the padded batch. A padded row
        # reads as a linear row (``tree_num_nodes == 0``) and owns no token, so
        # the extra entries are never used as a node.
        kwargs["tree_parents"] = _pad_batch_rows(self.tree_parents, num_reqs)
        if self.tree_num_nodes is not None:
            kwargs["tree_num_nodes"] = _pad_batch_rows(self.tree_num_nodes, num_reqs)
        if self.tree_prev_path is not None and self.tree_prev_num_sampled is not None:
            kwargs["prev_path_node_ids"] = self.tree_prev_path[:num_reqs]
            kwargs["prev_num_sampled"] = self.tree_prev_num_sampled[:num_reqs]
        tree = self.shared_gdn_tree
        if (
            tree is not None
            and attn_metadata_builder.spec_tree_slots == tree.slots
            and attn_metadata_builder.spec_conv_width == tree.conv_width
        ):
            kwargs["shared_gdn_tree"] = tree
        return kwargs


class AscendTreeMambaHybridModelState(AscendMambaHybridModelState):
    """Tree-specific state snapshots; native chains keep upstream postprocessing."""

    def prepare_inputs(self, input_batch: AscendInputBatch, req_states) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        positions = model_inputs.get("positions")
        kv_positions = input_batch.kv_cache_positions
        if positions is None or positions.ndim != 2 or kv_positions is None or not input_batch.num_draft_tokens:
            return model_inputs

        from vllm_ascend.ascend_config import get_tree_spec_config

        tree_config = get_tree_spec_config(self.vllm_config)
        if tree_config is not None:
            # M-RoPE uses linear decode offsets. Keep each axis's original
            # offset and replace only the tree slot offset with node depth.
            # Prefill deltas are zero. Preserve graph storage and padded rows.
            n = input_batch.num_tokens
            positions[:, :n].add_((input_batch.positions[:n] - kv_positions[:n]).unsqueeze(0))
        return model_inputs

    # GDN state slot the next step has to resume from, staged by the model
    # commit coordinator while verifying a draft tree (see ``tree.state_rollback``); ``None``
    # means the linear-chain convention (``num_sampled``) applies.
    _tree_resume_state_cursor: torch.Tensor | None = None
    _gdn_page_pointers: "GDNTreePagePointers | None" = None
    # Accepted draft path of the step being committed, in batch order, plus its
    # sampled token count; kept per request so the next step can re-anchor the
    # short-conv history (``0`` marks a request without a fresh tree path).
    _tree_path: torch.Tensor | None = None
    _tree_num_sampled: torch.Tensor | None = None
    # Which rows of that batch the tree op actually verified (see
    # ``tree_row_mask``); a row it did not verify was committed by the linear
    # operator, which leaves the committed columns where they are.
    _tree_is_tree_row: torch.Tensor | None = None
    _tree_prev_path: torch.Tensor | None = None
    _tree_prev_num_sampled: torch.Tensor | None = None
    tree_graph_stats: "TreeGraphStats | None" = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import tree_state_slot_count

        slots = tree_state_slot_count(self.vllm_config)
        assert slots is not None
        self._tree_slots = slots
        self._gdn_tree_graph_groups = None
        self._gdn_tree_graph_pools: dict = {}
        self._tree_row_buffers: dict = {}

    def custom_sampler(self, sampler):
        from vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler import TreeRejectionSampler

        spec_config = self.vllm_config.speculative_config
        assert spec_config is not None
        return sampler, TreeRejectionSampler(
            sampler,
            spec_config,
            self.device,
            async_scheduling=self.vllm_config.scheduler_config.async_scheduling,
        )

    def _select_gdn_tree_graph_inputs(
        self, attn_groups: list[list[AttentionGroup]], full_row: bool, tree_slots: int
    ) -> dict[int, "AscendGDNHostMetadataBuilder"]:
        previous = self._gdn_tree_graph_groups
        if previous is not None and previous[0] is attn_groups and previous[1] == full_row:
            return previous[2]
        from vllm_ascend.ops.gdn_attn_builder import AscendGDNHostMetadataBuilder
        from vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_pages import GDNTreePageBatch

        refresh_builders = {}
        for index, groups in enumerate(attn_groups):
            for group in groups:
                builder = group.get_metadata_builder(0)
                if type(builder) is AscendGDNHostMetadataBuilder:
                    builder.select_full_tree_inputs(
                        full_row and builder.spec_tree_slots == tree_slots, self._gdn_tree_graph_pools
                    )
                    if full_row and tree_slots == GDNTreePageBatch.SLOTS and len(groups) == 1:
                        refresh_builders[index] = builder
        self._gdn_tree_graph_groups = (attn_groups, full_row, refresh_builders)
        return refresh_builders

    def prepare_attn(
        self,
        input_batch: AscendInputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        assert ubatch_idx == 0, "DBO is not supported on Ascend"

        def build_metadata(**kwargs):
            return self._build_tree_attention_metadata(
                input_batch, cudagraph_mode, block_tables, slot_mappings, attn_groups, kv_cache_config, for_capture
            )

        device_metadata = getattr(self, "device_metadata", None)
        if device_metadata is None:
            self.attn_metadata = build_metadata()
        else:
            self.attn_metadata = device_metadata.run_build(
                build_metadata,
                attn_groups=attn_groups,
                full_graph_mode=cudagraph_mode == CUDAGraphMode.FULL,
                for_cudagraph_capture=for_capture,
            )
        return self.attn_metadata

    def _build_tree_attention_metadata(
        self,
        input_batch: AscendInputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool,
    ) -> dict[str, Any]:
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            num_reqs = input_batch.num_reqs
            num_tokens = input_batch.num_tokens
        num_input_tokens = num_tokens
        if cudagraph_mode == CUDAGraphMode.PIECEWISE and input_batch.is_dummy:
            num_input_tokens = input_batch.num_tokens_after_padding

        tree_slots = self._tree_slots
        # Uniform per-request row width of the graph this step runs. A tau gear
        # narrows the rows below the tree capacity; the GDN topology tables keep
        # the full capacity and the graph only reads the first ``width`` cells.
        if cudagraph_mode == CUDAGraphMode.FULL and input_batch.num_reqs_after_padding > 0:
            width = num_tokens // input_batch.num_reqs_after_padding
        elif input_batch.num_reqs > 0:
            width = num_tokens // input_batch.num_reqs
        else:
            width = tree_slots
        refresh_builders = None
        if (
            self.vllm_config.parallel_config.pipeline_parallel_size == 1
            and self.vllm_config.scheduler_config.max_num_seqs == 1
            and not self.vllm_config.scheduler_config.async_scheduling
        ):
            full_row = (
                (for_capture or cudagraph_mode == CUDAGraphMode.FULL)
                and input_batch.num_reqs_after_padding == 1
                and 1 < width <= tree_slots
                and input_batch.num_tokens_after_padding == width
                and (input_batch.num_reqs == 0 or (input_batch.num_reqs == 1 and input_batch.num_tokens == width))
            )
            if full_row and tree_slots == 65:
                # Capture can have a full dummy row even when the same graph
                # will replay fewer tokens. Keep separate packed/plan pages
                # for both calls. A real full row still uses query_width.
                from vllm_ascend.ascend_config import get_tree_spec_config

                tree_config = get_tree_spec_config(self.vllm_config)
                if tree_config is not None and tree_config.ragged_verify:
                    full_row = False
            refresh_builders = self._select_gdn_tree_graph_inputs(attn_groups, full_row, tree_slots)
        real_reqs = input_batch.num_reqs
        is_prefilling_np = input_batch.is_prefilling_np[:real_reqs]
        if input_batch.prefill_runs_as_decode_np is not None:
            is_prefilling_np = is_prefilling_np & ~input_batch.prefill_runs_as_decode_np[:real_reqs]
        is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")
        is_prefilling[:real_reqs] = torch.from_numpy(is_prefilling_np)
        num_accepted_tokens = None
        num_decode_draft_tokens_cpu = None
        root_only_tree = False
        one_ragged = False
        global_limit = None
        if not for_capture:

            draft_counts = np.full(num_reqs, -1, dtype=np.int32)
            if input_batch.num_draft_tokens_per_req is not None:
                drafts = input_batch.num_draft_tokens_per_req[:real_reqs]
                scheduled = input_batch.num_scheduled_tokens[:real_reqs]
                if input_batch.tree_parents is not None:
                    from vllm_ascend.ascend_config import get_tree_spec_config

                    tree_config = get_tree_spec_config(self.vllm_config)
                    root_only_tree = tree_config is not None and tree_config.ragged_verify
                    if root_only_tree and getattr(tree_config, "ragged_graph_mode", None) == "global":
                        global_limit = self.vllm_config.scheduler_config.max_num_seqs
                has_tree_drafts = drafts >= 0 if root_only_tree else drafts > 0
                is_verify = ~is_prefilling_np & has_tree_drafts & (scheduled == drafts + 1) & (scheduled <= tree_slots)
                draft_counts[:real_reqs] = np.where(is_verify, drafts, -1)
                if cudagraph_mode == CUDAGraphMode.FULL and num_reqs > real_reqs and is_verify.all():
                    padding_widths = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])[real_reqs:]
                    if np.all(padding_widths == width):
                        draft_counts[real_reqs:] = padding_widths - 1
            num_decode_draft_tokens_cpu = torch.from_numpy(draft_counts)
            one_ragged = (
                root_only_tree and real_reqs == input_batch.num_reqs == num_reqs == 1
                and not input_batch.is_dummy and cudagraph_mode == CUDAGraphMode.FULL
                and draft_counts[0] > 0 and not is_prefilling_np.any()
            )
            if one_ragged:
                num_accepted_tokens = self.num_accepted_tokens_gpu[input_batch.idx_mapping[:real_reqs]]
            else:
                num_accepted_tokens = self.num_accepted_tokens_gpu.new_ones(num_reqs)
                num_accepted_tokens[:real_reqs] = self.num_accepted_tokens_gpu[input_batch.idx_mapping[:real_reqs]]

        # A padded or path-less request keeps 0, which leaves committed conv history untouched.
        path_buffer, num_sampled_buffer = self._tree_buffers(self.num_accepted_tokens_gpu.device)
        if one_ragged:
            tree_prev_path = path_buffer[input_batch.idx_mapping]
            tree_prev_num_sampled = num_sampled_buffer[input_batch.idx_mapping]
        else:
            tree_prev_path = path_buffer.new_zeros((num_reqs, path_buffer.shape[1]))
            tree_prev_path[: input_batch.num_reqs] = path_buffer[input_batch.idx_mapping]
            tree_prev_num_sampled = num_sampled_buffer.new_zeros((num_reqs,))
            tree_prev_num_sampled[: input_batch.num_reqs] = num_sampled_buffer[input_batch.idx_mapping]

        model_specific_metadata = AscendTreeMambaHybridAttnMetadata(
            is_prefilling=is_prefilling,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            # ``None`` unless the runner populated the draft-tree layout.
            tree_parents=input_batch.tree_parents,
            tree_num_nodes=input_batch.tree_num_nodes,
            tree_prev_path=tree_prev_path,
            tree_prev_num_sampled=tree_prev_num_sampled,
            tree_depths=input_batch.tree_depths,
        )
        if one_ragged:
            model_specific_metadata._cache_single_geometry = True
        build = build_attn_metadata
        # A packed graph may fill its capacity with equal short rows. Its
        # kernels still address rows at qsl[r], not at r * tree_slots.
        desc = getattr(input_batch, "tree_target_graph_desc", None)
        device_widths = getattr(input_batch, "tree_device_widths", False)
        packed_short_rows = (
            root_only_tree
            and num_reqs > 1
            and width < tree_slots
            and desc is not None
            and desc.uniform_token_count is None
            and desc.max_query_len == tree_slots
        )
        # Only the host metadata builder sees physical padding. Request
        # sampling, masks, and state commit still see the live R requests.
        row_limit = global_limit if global_limit is not None else MAX_RAGGED_ROWS
        cross = (
            root_only_tree
            and not for_capture
            and not input_batch.is_dummy
            and cudagraph_mode == CUDAGraphMode.FULL
            and 0 < real_reqs < num_reqs <= row_limit
            and not self.vllm_config.scheduler_config.async_scheduling
            and desc is not None
            and desc.uniform_token_count is None
            and desc.max_query_len == tree_slots
            and (tree_slots == 65 or (device_widths and tree_slots == 33 and global_limit is not None))
            and not is_prefilling_np.any()
            and input_batch.tree_num_nodes is not None
            and input_batch.tree_depths is not None
            and np.all(input_batch.query_start_loc_np[real_reqs:] == input_batch.num_tokens)
        )
        if cross:
            from vllm_ascend.worker.v2.spec_decode.tree.admitted_width import ragged_slots_match

            cross = ragged_slots_match(real_reqs, num_reqs, global_limit=global_limit)
        # Uniform real-only FULL batches already have token-major Tree rows.
        # Keep mixed, truncated and padded batches on the generic metadata path.
        tree_workspace = None
        if device_widths:
            # The evenly split CPU batch carries shape and phase only. The NPU
            # chooses request boundaries even if all rows happen to be full.
            from vllm_ascend.worker.v2.spec_decode.tree.ragged_replay import build_ragged_metadata

            if not (
                root_only_tree
                and not for_capture
                and not input_batch.is_dummy
                and cudagraph_mode == CUDAGraphMode.FULL
                and desc is not None
                and desc.uniform_token_count is None
                and desc.max_query_len == tree_slots == 33
                and not self.vllm_config.scheduler_config.async_scheduling
                and (real_reqs == num_reqs > 0 or cross)
                and input_batch.num_tokens == num_tokens
                and input_batch.query_start_loc_np.shape == (num_reqs + 1,)
                and num_decode_draft_tokens_cpu is not None
                and (draft_counts[:real_reqs] > 0).all()
                and (draft_counts[real_reqs:] < 0).all()
                and input_batch.tree_visibility is not None
                and input_batch.seq_lens_cpu_upper_bound is not None
            ):
                raise RuntimeError("Device boundaries require complete live Packed FULL tree rows.")
            static = global_limit is not None and tree_slots == 33
            if cross:
                # TreeConv's history base is fixed at capture for B rows.
                # Repeated device offsets make the trailing B-R rows inactive.
                for name in ("tree_parents", "tree_num_nodes", "tree_depths"):
                    value = getattr(model_specific_metadata, name)
                    if static:
                        value = _copy_active_tree_rows(
                            self._tree_row_buffers, name, value, real_reqs, num_reqs, global_limit, 0
                        )
                    else:
                        value = _pad_batch_rows(value, num_reqs)
                    setattr(model_specific_metadata, name, value)
            # Equal rows already prove an identity request selection.
            if static and (cross or real_reqs == num_reqs):
                # One mask and token range for all groups. Only the source
                # views are shared. Each builder keeps its capture addresses.
                if "order" not in self._tree_row_buffers:
                    order = torch.arange(
                        global_limit * tree_slots, dtype=torch.int32, device=input_batch.query_start_loc.device
                    )
                    self._tree_row_buffers["order"] = order
                    self._tree_row_buffers["mask"] = order[: 2 * global_limit] < global_limit
                start = global_limit - real_reqs
                tree_workspace = (
                    input_batch.query_start_loc[: num_reqs + 1],
                    num_accepted_tokens,  # padded with one, exactly as in the stock metadata
                    self._tree_row_buffers["mask"][start : start + num_reqs],
                    self._tree_row_buffers["order"][:num_tokens],
                )
            self._prepare_shared_gdn_tree(
                model_specific_metadata,
                attn_groups,
                tuple(input_batch.req_ids[:real_reqs]),
                device_query_start_loc=input_batch.query_start_loc[: num_reqs + 1],
                device_total=num_tokens,
                global_limit=global_limit,
            )
            if model_specific_metadata.shared_gdn_tree is None:
                raise RuntimeError("Device-allocated tree is missing shared GDN metadata.")
            build = build_ragged_metadata
        elif (
            not for_capture
            and not input_batch.is_dummy
            and cudagraph_mode == CUDAGraphMode.FULL
            and input_batch.num_reqs == num_reqs > 0
            and 1 < width <= tree_slots
            and (num_reqs == 1 or not self.vllm_config.scheduler_config.async_scheduling)
            and not packed_short_rows
            and input_batch.num_tokens == num_tokens == num_reqs * width
            and num_decode_draft_tokens_cpu is not None
            and (num_decode_draft_tokens_cpu.numpy() == width - 1).all()
            and not is_prefilling_np.any()
            and input_batch.query_start_loc_np.shape == (num_reqs + 1,)
            and input_batch.query_start_loc_np[0] == 0
            and (np.diff(input_batch.query_start_loc_np) == width).all()
        ):
            req_ids = input_batch.req_ids
            req_key = req_ids[0] if num_reqs == 1 else tuple(req_ids[:num_reqs])
            self._prepare_shared_gdn_tree(model_specific_metadata, attn_groups, req_key, query_width=width)
        # Exact-width eager/FULL replay path. The scheduler has already
        # narrowed every tree request to W_r = 1 + k_r, so packed qsl is the
        # authoritative geometry. FULL may pad the physical graph to S > T;
        # shared GDN tables still describe only the real packed T rows.
        # Ordinary non-tree decode never synthesizes tree metadata.
        elif (
            not for_capture
            and not input_batch.is_dummy
            and cudagraph_mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)
            and (input_batch.num_reqs == num_reqs > 0 or cross)
            and input_batch.tree_parents is not None
            and input_batch.num_draft_tokens_per_req is not None
            and input_batch.num_tokens <= num_tokens
            and (
                cudagraph_mode == CUDAGraphMode.NONE
                or num_reqs == 1
                or not self.vllm_config.scheduler_config.async_scheduling
            )
            and not is_prefilling_np.any()
            and input_batch.query_start_loc_np.shape == (num_reqs + 1,)
            and input_batch.query_start_loc_np[0] == 0
        ):
            exact_widths = np.diff(input_batch.query_start_loc_np[:real_reqs + 1])
            exact_drafts = input_batch.num_draft_tokens_per_req[:real_reqs]
            if (
                np.all((1 <= exact_widths) & (exact_widths <= tree_slots))
                and int(exact_widths.sum()) == input_batch.num_tokens
                and np.all(exact_drafts == exact_widths - 1)
                # A finishing request may contribute a width-1 row with zero
                # draft tokens; the GDN builder classifies it as a non-spec
                # decode row, which violates the shared-tree contract. Only
                # bind when every row actually carries draft tokens; mixed
                and np.all(exact_drafts > 0)
            ):
                req_ids = input_batch.req_ids
                req_key = req_ids[0] if num_reqs == 1 else tuple(req_ids[:num_reqs])
                if os.environ.get("VLLM_ASCEND_TREE_DISABLE_SHARED_GDN") != "1":
                    if cross:
                        # B rows give the convolution its captured history base.
                        # Zero-length rows can never produce a state write.
                        for name in ("tree_parents", "tree_num_nodes", "tree_depths"):
                            value = getattr(model_specific_metadata, name)
                            setattr(model_specific_metadata, name, _pad_batch_rows(value, num_reqs))
                        exact_widths = np.diff(input_batch.query_start_loc_np)
                    self._prepare_shared_gdn_tree(
                        model_specific_metadata,
                        attn_groups,
                        req_key,
                        query_widths=tuple(int(width) for width in exact_widths),
                        global_limit=global_limit,
                    )
                    if root_only_tree and 1 <= num_reqs <= row_limit and cudagraph_mode == CUDAGraphMode.FULL:
                        from vllm_ascend.worker.v2.spec_decode.tree.ragged_replay import build_ragged_metadata

                        build = build_ragged_metadata
        # Varlen graphs capture evenly split dummy rows (possibly one token
        # each), but must allow the descriptor's full K+1 replay query bound.
        max_query_len = tree_slots if device_widths else getattr(input_batch, "max_query_len", None)
        if max_query_len is None:
            max_query_len = input_batch.num_scheduled_tokens.max().item()
        # Validate the shared row once. Only groups with a warm descriptor for
        # this same request can bypass common metadata construction below.
        tree = model_specific_metadata.shared_gdn_tree
        refresh_group = None
        if (
            refresh_builders
            and tree is not None
            and tree.device_total is None
            and tree.request_id is not None
            and num_tokens == num_input_tokens == max_query_len == tree.width
            and input_batch.query_start_loc_np.shape == (2,)
            and tuple(input_batch.query_start_loc_np) == (0, tree.width)
            and num_accepted_tokens is not None
            and num_accepted_tokens.shape == (1,)
        ):
            row_seq_lens = input_batch.seq_lens[:num_reqs]

            def refresh_group(index, block_table):
                builder = refresh_builders.get(index)
                if builder is not None:
                    return builder.try_refresh_tree_group(block_table, row_seq_lens, tree, num_accepted_tokens)
                return None

        # Between the shared tree tables and the group loop: lets a
        # preparation that runs ahead of the admitted width stop early when
        # the width turned out differently (no-op otherwise).
        def mark_device_allocation(index, common):
            common.tree_device_widths = True
            if tree_workspace is not None:
                # One dictionary per KV group per step. Different page tables
                # and incompatible specs never share physical state indices.
                common._tree_group_workspace = (tree_workspace, {})

        speculative_checkpoint()
        metadata = build(
            refresh_tree_group=refresh_group,
            common_metadata_callback=mark_device_allocation if device_widths else None,
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_actual_reqs=input_batch.num_reqs,
            num_tokens=num_tokens,
            num_actual_tokens=input_batch.num_tokens,
            num_input_tokens=num_input_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=torch.from_numpy(input_batch.query_start_loc_np),
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=self.max_model_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            parallel_config=self.vllm_config.parallel_config,
            seq_lens_np=None if device_widths else input_batch.seq_lens_np,
            seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound if device_widths else None,
            seq_lens_host_exact=False if device_widths else input_batch.seq_lens_host_exact,
            positions=input_batch.positions,
            attn_state=input_batch.attn_state,
            model_specific_attn_metadata=model_specific_metadata,
            full_graph_mode=cudagraph_mode == CUDAGraphMode.FULL,
            tree_visibility=input_batch.tree_visibility,
            for_cudagraph_capture=for_capture,
        )
        tree = model_specific_metadata.shared_gdn_tree
        if tree is not None and tree.page_batch is not None:
            tree.page_batch.finish(tree.init_state_columns)
        return metadata

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        """Validate sampling parameters and reset the request's tree state."""
        params = new_req_data.sampling_params
        if params is not None and (
            params.logprobs is not None
            or params.logprob_token_ids
            or params.structured_outputs is not None
            or params.logit_bias
            or params.allowed_token_ids
            or params.bad_words
            or params.min_tokens
            or params.thinking_token_budget is not None
            or params.presence_penalty != 0
            or params.frequency_penalty != 0
            or params.repetition_penalty != 1
        ):
            raise ValueError("MegaTree requires sampling without logit processors or output logprobs")
        if (
            params is not None
            and params.temperature > 0
            and (params.top_k > 0 or params.top_p != 1.0 or params.min_p != 0.0)
        ):
            raise ValueError("MegaTree temperature sampling requires top_k=0 or -1, top_p=1, and min_p=0")
        super().add_request(req_index, new_req_data)
        # The path stored here belongs to the request that occupied this slot
        # before. A new request prefills its own conv state, so its first tree
        # step must keep the history the prefill left (``0``) instead of
        # re-anchoring from the previous occupant's accepted nodes.
        if self._tree_prev_num_sampled is not None:
            self._tree_prev_num_sampled[req_index] = 0
        if self._tree_prev_path is not None:
            self._tree_prev_path[req_index] = 0

    def stage_tree_acceptance(self, acceptance: "TreeAcceptance", num_rejected: torch.Tensor) -> None:
        """Stage the accepted GDN leaf through the common tree commit boundary."""
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import tree_row_mask

        # The verifier returns a zero-based node ID, with zero for the root.
        self._tree_resume_state_cursor = (acceptance.last_accepted_node_id + 1).to(torch.int32)
        self._tree_path = acceptance.path_node_ids
        self._tree_num_sampled = acceptance.num_sampled
        self._tree_is_tree_row = tree_row_mask(acceptance.num_sampled, num_rejected)

    def _tree_buffers(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-request storage of the previous step's accepted draft path.

        Keep a stable row wide enough for the sampler's padded draft-depth
        path and for the tree topology workspace, whichever is larger.
        """
        path_width = max(self._tree_slots - 1, self.vllm_config.num_speculative_tokens)
        # Per-request storage: ``idx_mapping`` values address the request slots
        # of the persistent spec-decode state.
        num_reqs = self.num_accepted_tokens_gpu.shape[0]
        path = self._tree_prev_path
        if path is None or path.shape != (num_reqs, path_width) or path.device != device:
            path = torch.zeros((num_reqs, path_width), dtype=torch.int32, device=device)
            self._tree_prev_num_sampled = torch.zeros((num_reqs,), dtype=torch.int32, device=device)
            self._tree_prev_path = path
        assert self._tree_prev_num_sampled is not None
        return path, self._tree_prev_num_sampled

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        resume_state_cursor = self._tree_resume_state_cursor
        path = self._tree_path
        # Native chain decoding retains the upstream state lifecycle.
        if resume_state_cursor is None and path is None and self._tree_prev_path is None:
            super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)
            return

        committed = False
        if (
            resume_state_cursor is not None
            and idx_mapping.device.type == "npu"
            and path is not None
            and self._tree_num_sampled is not None
            and not self.vllm_config.speculative_config.enforce_eager
            and os.environ.get("VLLM_ASCEND_TREE_DISABLE_STATE_GRAPHS", "0") != "1"
            and self.vllm_config.compilation_config.cudagraph_mode
            in (CUDAGraphMode.FULL, CUDAGraphMode.FULL_DECODE_ONLY)
        ):
            from vllm_ascend.worker.v2.spec_decode.tree.qwen_state_graph import QwenTreeStateGraphs

            graphs = getattr(self, "_tree_state_graphs", None)
            if graphs is None:
                graphs = self._tree_state_graphs = QwenTreeStateGraphs(self, stats=self.tree_graph_stats)
            committed = graphs.run(
                idx_mapping,
                resume_state_cursor,
                path,
                self._tree_num_sampled,
                self._tree_is_tree_row,
                num_computed_tokens,
            )
        if not committed:
            self._postprocess_tree_state_tensors(
                idx_mapping,
                resume_state_cursor if resume_state_cursor is not None else num_sampled,
                path,
                self._tree_num_sampled,
                self._tree_is_tree_row,
                num_computed_tokens,
            )
        self._tree_resume_state_cursor = None
        self._tree_path = None
        self._tree_num_sampled = None
        self._tree_is_tree_row = None

    def _postprocess_tree_state_tensors(
        self, idx_mapping, resume_state_cursor, path, num_sampled, tree_rows, num_computed_tokens
    ) -> None:
        """The same accepted-state computation is used eagerly and in a graph."""
        if path is not None or self._tree_prev_path is not None:
            from vllm_ascend.ops.triton.spec_decode.tree.state_commit import update_tree_acceptance_history_

            previous_path, previous_sampled = self._tree_buffers(idx_mapping.device)
            update_tree_acceptance_history_(previous_path, previous_sampled, idx_mapping, path, num_sampled, tree_rows)
        super().postprocess_state(idx_mapping, resume_state_cursor, num_computed_tokens)

    def _prepare_shared_gdn_tree(
        self,
        metadata: AscendTreeMambaHybridAttnMetadata,
        attn_groups,
        request_id: str | tuple[str, ...],
        *,
        query_width: int | None = None,
        query_widths: tuple[int, ...] | None = None,
        device_query_start_loc: torch.Tensor | None = None,
        device_total: int | None = None,
        global_limit: int | None = None,
    ) -> None:
        """Create the shared draft-tree geometry before the layer loop.

        Enqueue the topology work before building the leading FIA groups so
        the device can run it while the host builds attention metadata.
        """
        if (
            metadata.tree_parents is None
            or metadata.tree_num_nodes is None
            or metadata.tree_depths is None
            or metadata.tree_prev_path is None
            or metadata.tree_prev_num_sampled is None
            or metadata.num_accepted_tokens is None
        ):
            return
        # Lazy imports to keep the model-state <-> attention-builder cycle
        # out of the module level (same reason as get_extra_attn_kwargs).
        from vllm_ascend.ops.gdn_attn_builder import AscendGDNAttentionMetadataBuilder
        from vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_pages import GDNTreePageBatch, GDNTreePagePointers
        from vllm_ascend.worker.v2.spec_decode.tree.shared_metadata import SharedGDNTreeMetadata

        conv_width = None
        for cache_group in attn_groups:
            for attn_group in cache_group:
                builder = attn_group.get_metadata_builder(0)
                if (
                    isinstance(builder, AscendGDNAttentionMetadataBuilder)
                    and builder.spec_tree_slots == metadata.tree_parents.shape[1] + 1
                    and builder.spec_conv_width is not None
                ):
                    conv_width = builder.spec_conv_width
                    break
            if conv_width is not None:
                break
        if conv_width is None:
            return
        page_batch = None
        if (
            not self.vllm_config.scheduler_config.async_scheduling
            and metadata.tree_parents.device.type == "npu"
            and metadata.tree_parents.shape == (1, GDNTreePageBatch.SLOTS - 1)
        ):
            if self._gdn_page_pointers is None:
                self._gdn_page_pointers = GDNTreePagePointers()
            page_batch = GDNTreePageBatch(self._gdn_page_pointers)
        geometry_cache = None
        if query_widths is not None and getattr(metadata, "_cache_single_geometry", False):
            if not hasattr(self, "_single_ragged_cache"):
                self._single_ragged_cache = {}
            geometry_cache = self._single_ragged_cache
        metadata.shared_gdn_tree = SharedGDNTreeMetadata.create(
            metadata.tree_parents,
            metadata.tree_num_nodes,
            metadata.tree_depths,
            metadata.num_accepted_tokens,
            metadata.tree_prev_path,
            metadata.tree_prev_num_sampled,
            conv_width,
            request_id=request_id,
            use_fused_topology=not self.vllm_config.scheduler_config.async_scheduling,
            page_batch=page_batch,
            # The tables keep the full capacity; the gear graph reads ``query_width`` rows.
            query_width=query_width,
            query_widths=query_widths,
            device_query_start_loc=device_query_start_loc,
            device_total=device_total,
            geometry_cache=geometry_cache,
            global_limit=global_limit,
        )

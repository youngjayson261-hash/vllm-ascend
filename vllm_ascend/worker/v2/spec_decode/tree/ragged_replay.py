# SPDX-License-Identifier: Apache-2.0
"""Shared request geometry and private graph destinations for exact-ragged replay."""

from copy import copy

from vllm_ascend.ops.gdn_attn_builder import (
    AscendGDNHostMetadataBuilder,
    mamba_get_block_table_tensor,
)
from vllm_ascend.ops.triton.spec_decode.tree.ragged_bind import bind_ragged_pages
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata
from vllm_ascend.worker.v2.spec_decode.tree.admitted_width import MAX_RAGGED_ROWS

_SLOTS = 65


def _eligible(k, tree, accepted, drafts):
    if tree is None or tree.query_widths is None or tree.exact_ragged_geometry is None:
        return False
    widths = tree.query_widths
    rows = tree.rows
    real = k["num_actual_reqs"]
    geometry = tree.exact_ragged_geometry
    if not (
        k["full_graph_mode"]
        and not k["for_cudagraph_capture"]
        and 1 <= rows <= (getattr(tree, "global_limit", None) or MAX_RAGGED_ROWS)
        and k["num_reqs"] == len(widths) == rows
        and 0 < real <= rows
        and not any(widths[real:])
        and (geometry.rows, geometry.slots) == (rows, _SLOTS)
        and tree.slots == _SLOTS
        and min(widths[:real]) > 1
        and max(widths) <= _SLOTS
        and sum(widths) == k["num_actual_tokens"] <= k["num_tokens"] <= rows * _SLOTS
        and k["num_tokens"] == k["num_input_tokens"]
        and k["query_start_loc_cpu"].shape == k["query_start_loc_gpu"].shape == (rows + 1,)
        and k["query_start_loc_cpu"].device.type == "cpu"
        and accepted is not None
        and accepted.shape == (rows,)
        and drafts is not None
        and drafts.shape == (rows,)
        and drafts.device.type == "cpu"
        and tree.page_batch is None
        and k["refresh_tree_group"] is None
        and k.get("pcp_context") is None
        and k.get("dcp_local_seq_lens") is None
        and k["parallel_config"].pipeline_parallel_size == 1
        and k["seq_lens"].shape[0] >= rows
    ):
        return False
    qsl, counts = k["query_start_loc_cpu"].tolist(), drafts.tolist()
    return qsl[0] == 0 and all(qsl[i + 1] - qsl[i] == width == counts[i] + 1 for i, width in enumerate(widths))


def _signature(b):
    return (
        id(b.spec_verify_plan_buffers),
        b.spec_verify_plan_buffers.token_indices.data_ptr(),
        b.spec_verify_plan_buffers.state_indices.data_ptr(),
        b.spec_verify_plan_buffers.init_state_indices.data_ptr(),
        b.spec_verify_plan_buffers.out_indices.data_ptr(),
        b.spec_verify_plan_buffers.actual_seq_lengths.data_ptr(),
        b.spec_state_indices_tensor.data_ptr(),
        b.spec_init_state_indices.data_ptr(),
        b.spec_actual_seq_lengths.data_ptr(),
        b.spec_query_start_loc.data_ptr(),
        b.num_accepted_tokens.data_ptr(),
        b.spec_conv_window_rows.data_ptr(),
        b.spec_conv_prefix_src.data_ptr(),
        b.spec_sequence_masks.data_ptr(),
        b.spec_token_indx.data_ptr(),
        id(b._spec_conv_indices),
        id(b._conv_output_buffer),
    )


def _template(b, m, rows, real):
    # Only admit results that the generic graph builder bound to its own destinations.
    spec = m.spec_decode_metadata
    cells = rows * _SLOTS
    if (
        spec is None
        or m.num_spec_decodes != real
        or m.num_decodes
        or m.num_prefills
        or spec.verify_plan is None
        or spec.verify_plan is not b._spec_verify_plan_views
        or (spec.verify_plan.rows, spec.verify_plan.slots) != (rows, _SLOTS)
        or spec.conv_window_rows is None
        or spec.conv_prefix_src is None
        or spec.init_state_indices is None
        or b.spec_actual_seq_lengths is None
        or b.spec_token_indx.numel() < cells
        or b.spec_actual_seq_lengths.numel() < rows + 1
    ):
        return None
    for view, buf, shape in (
        (m.spec_state_indices_tensor, b.spec_state_indices_tensor, (rows, _SLOTS)),
        (spec.init_state_indices, b.spec_init_state_indices, (rows, _SLOTS)),
        (spec.actual_seq_lengths, b.spec_actual_seq_lengths, (rows + 1,)),
        (m.spec_query_start_loc, b.spec_query_start_loc, (rows + 1,)),
        (m.num_accepted_tokens, b.num_accepted_tokens, (rows,)),
        (m.spec_sequence_masks, b.spec_sequence_masks, (rows,)),
        (spec.conv_window_rows, b.spec_conv_window_rows, (cells, b.spec_conv_width)),
        (spec.conv_prefix_src, b.spec_conv_prefix_src, (rows, b.spec_conv_width - 1)),
    ):
        if view is None or view.shape != shape or not view.is_contiguous() or view.data_ptr() != buf.data_ptr():
            return None
    return _signature(b), m


class RaggedStep:
    """One callback per step, shared logical data only. No state-page sharing."""

    def __init__(self, kwargs, tree, accepted, drafts):
        self.tree = tree
        # A token capacity may occur in multiple FULL request buckets.
        self.rows = tree.rows
        self.real = kwargs["num_actual_reqs"]
        # Only the GDN descriptor is shared. All destinations are B x 65 or
        # B-row views, with loop bounds checked by _template. FA3 and the
        # graph manager continue to select (B, S) independently. refresh()
        # rewrites both T and the live token prefix before every dispatch.
        self.key = (self.rows, self.real)
        self.total = kwargs["num_actual_tokens"]
        self.groups = kwargs["attn_groups"]
        self.lens = kwargs["seq_lens"][: self.rows]
        self.starts = kwargs["query_start_loc_gpu"]
        self.accepted = accepted
        self.misses = []

    def __call__(self, index, table):
        groups = self.groups[index]
        if len(groups) != 1 or not groups[0].layer_names:
            return None
        b = groups[0].get_metadata_builder(0)
        if not (
            type(b) is AscendGDNHostMetadataBuilder
            and b.use_full_cuda_graph
            and b.use_spec_decode
            and not b._using_full_tree_inputs
            and not b.vllm_config.scheduler_config.async_scheduling
            and not getattr(b.speculative_config, "enable_adaptive_verification", False)
            and b.spec_tree_slots == b.num_spec + 1 == _SLOTS
            and b.spec_conv_width == self.tree.conv_width
            and b.spec_verify_plan_buffers is not None
            and b.spec_actual_seq_lengths is not None
            and b._can_pad_spec_decode(self.rows, self.total)
            and table.ndim == 2
            and table.shape[0] == self.rows
            and table.shape[1] >= _SLOTS
        ):
            return None
        cache = getattr(b, "_ragged_replay", None)
        if cache is None:
            cache = b._ragged_replay = {}
        entry = cache.get(self.key)
        if entry is not None and entry[0] == _signature(b):
            result = self.refresh(b, table, entry[1])
            if result is not None:
                return result
        self.misses.append((b, groups[0].layer_names[0]))
        return None

    def remember(self, result):
        for b, name in self.misses:
            entry = _template(b, result[name], self.rows, self.real)
            if entry is None:
                b._ragged_replay.pop(self.key, None)
            else:
                b._ragged_replay[self.key] = entry

    def refresh(self, b, table, template):
        # _eligible proved widths[i] == drafts[i] + 1 > 1 for every real row.
        # The speculative selection is the identity. Preserve each group's
        # own page table, including its physical row stride.
        table = mamba_get_block_table_tensor(
            table, self.lens, b.kv_cache_spec, b.vllm_config.cache_config.mamba_cache_mode
        )
        pages = table[:, :_SLOTS]
        if not bind_ragged_pages(
            pages, self.tree, self.starts, self.accepted, template, b.spec_actual_seq_lengths, b.spec_token_indx
        ):
            return None
        m = copy(template)
        m.num_actual_tokens = m.num_spec_decode_tokens = self.total
        m.spec_token_indx = b.spec_token_indx[: self.total]
        spec = m.spec_decode_metadata = copy(template.spec_decode_metadata)
        spec.conv_window_rows.copy_(self.tree.conv_window_rows, non_blocking=True)
        spec.conv_prefix_src.copy_(self.tree.conv_prefix_src, non_blocking=True)
        conv = spec.spec_causal_conv1d = copy(spec.spec_causal_conv1d)
        conv.cache_indices = m.spec_state_indices_tensor
        return b._finalize_metadata(m)


def build_ragged_metadata(**kwargs):
    model = kwargs["model_specific_attn_metadata"]
    tree = model.shared_gdn_tree
    if tree is not None and tree.device_total is not None:
        # The CPU row widths are placeholders. Preserve the B-row device
        # geometry on every call, including a global graph with R < B.
        return build_attn_metadata(**kwargs)
    if tree is not None and kwargs["num_actual_reqs"] < tree.rows:
        # On a cache miss use the original R-aware generic path. The fast
        # callback alone may bind a padded tree into graph-sized buffers.
        model.shared_gdn_tree = None
    accepted, drafts = model.num_accepted_tokens, model.num_decode_draft_tokens_cpu
    if not _eligible(kwargs, tree, accepted, drafts):
        return build_attn_metadata(**kwargs)
    step = RaggedStep(kwargs, tree, accepted, drafts)
    kwargs["refresh_tree_group"] = step
    result = build_attn_metadata(**kwargs)
    step.remember(result)
    return result

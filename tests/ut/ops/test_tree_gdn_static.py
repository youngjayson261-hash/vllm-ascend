# SPDX-License-Identifier: Apache-2.0
"""Host checks for the device-width FULL GDN metadata path."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.ops import gdn_attn_builder as gdn
from vllm_ascend.worker.v2.model_states.tree_mamba_hybrid import (
    AscendTreeMambaHybridModelState,
    _copy_active_tree_rows,
)
from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import allocate_tree_verify_plan_buffers


@pytest.mark.parametrize("budget", [32, 64])
@pytest.mark.parametrize("ragged", [False, True], ids=["uniform", "ragged"])
@pytest.mark.parametrize("max_reqs", [1, 4], ids=["single", "tail"])
def test_single_request_gdn_page_binding(budget, ragged, max_reqs):
    """Exercise the real host binding before any topology or device work."""
    slots = budget + 1
    builder = object.__new__(gdn.AscendGDNHostMetadataBuilder)
    builder.spec_tree_slots = slots
    builder.spec_conv_width = 3
    builder.num_accepted_tokens = torch.zeros(1, dtype=torch.int32)
    builder.spec_conv_prefix_src = torch.zeros((1, 2), dtype=torch.int32)
    builder.spec_conv_window_rows = torch.zeros((slots, 3), dtype=torch.int32)
    builder.spec_state_indices_tensor = torch.zeros((1, slots), dtype=torch.int32)
    builder.spec_init_state_indices = torch.zeros((1, slots), dtype=torch.int32)
    builder.spec_verify_plan_buffers = allocate_tree_verify_plan_buffers(slots, 1, torch.device("cpu"))
    builder._using_full_tree_inputs = False
    builder._tree_input_layouts = None
    builder._full_tree_by_width = {}
    groups = [[SimpleNamespace(get_metadata_builder=Mock(return_value=builder))]]

    state = object.__new__(AscendTreeMambaHybridModelState)
    state._tree_slots = slots
    state._gdn_tree_graph_groups = None
    state._gdn_tree_graph_pools = {}
    state.num_accepted_tokens_gpu = builder.num_accepted_tokens
    state.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=max_reqs, async_scheduling=False),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    state._tree_buffers = Mock(side_effect=RuntimeError("stop after binding"))
    batch = SimpleNamespace(
        num_reqs_after_padding=1,
        num_draft_tokens_per_req=None,
        idx_mapping=torch.zeros(1, dtype=torch.long),
        is_prefilling_np=np.zeros(1, dtype=bool),
        prefill_runs_as_decode_np=None,
    )
    config = SimpleNamespace(ragged_verify=ragged)
    with patch("vllm_ascend.ascend_config.get_tree_spec_config", return_value=config):
        # Capture with a dummy row, then alternate short and full requests.
        for capture, width in ((True, slots), (False, 16), (False, slots), (False, 16)):
            batch.num_reqs = 0 if capture else 1
            batch.num_tokens = batch.num_tokens_after_padding = width
            with pytest.raises(RuntimeError, match="stop after binding"):
                state._build_tree_attention_metadata(batch, CUDAGraphMode.FULL, (), None, groups, None, capture)
            plan = builder.spec_verify_plan_buffers.views(1, slots)
            direct = max_reqs == 1 and not ragged
            assert builder._using_full_tree_inputs == direct
            for packed, verify in (
                (builder.spec_state_indices_tensor[0], plan.state_indices),
                (builder.spec_init_state_indices[0], plan.init_state_indices),
            ):
                assert (packed.data_ptr() == verify.data_ptr()) == direct
                if ragged and width < slots:
                    packed[width:].zero_()
                    verify[width:].fill_(-1)
                    assert (packed[width:] == 0).all()
                    assert (verify[width:] == -1).all()


def test_shrinking_graph_clears_rows_outside_current_view():
    cache = {}
    pages = torch.arange(4 * 35, dtype=torch.int32).reshape(4, 35)[:, :33]
    full = _copy_active_tree_rows(cache, "state", pages, 4, 4, 4, -7)
    small = _copy_active_tree_rows(cache, "state", pages[3:], 1, 1, 4, -7)
    wide = _copy_active_tree_rows(cache, "state", pages, 2, 4, 4, -7)
    assert full.data_ptr() == small.data_ptr() == wide.data_ptr()
    torch.testing.assert_close(wide[:2], pages[:2])
    torch.testing.assert_close(wide[2:], torch.full((2, 33), -7, dtype=torch.int32))
    with pytest.raises(ValueError):
        _copy_active_tree_rows(cache, "state", pages, 3, 2, 4, -7)
    with pytest.raises(RuntimeError):
        _copy_active_tree_rows(cache, "state", pages[:, :32], 2, 4, 4, -7)


def _builder(spec):
    # Use the real dispatcher and buffer writes, replacing only the layer
    # callbacks and the device-only fused kernel.
    def buffer(*shape, dtype=torch.int32):
        return torch.full(shape, 99, dtype=dtype)

    builder = SimpleNamespace(
        use_full_cuda_graph=True,
        use_spec_decode=True,
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(async_scheduling=False),
            cache_config=SimpleNamespace(mamba_cache_mode="none"),
        ),
        kv_cache_spec=spec,
        spec_tree_slots=33,
        spec_conv_width=4,
        decode_cudagraph_max_bs=132,
        _tree_page_buffers={},
        _SPEC_GRAPH_PAD_SLOT_ID=-9,
        spec_state_indices_tensor=buffer(4, 33),
        spec_init_state_indices=buffer(4, 33),
        spec_sequence_masks=buffer(4, dtype=torch.bool),
        spec_query_start_loc=buffer(5),
        spec_actual_seq_lengths=buffer(5),
        num_accepted_tokens=buffer(4),
        spec_token_indx=buffer(132),
        non_spec_token_indx=buffer(132),
        spec_conv_window_rows=buffer(132, 4),
        spec_conv_prefix_src=buffer(4, 3),
        _pack_exact_ragged_full_pages=Mock(return_value=None),
        _attach_non_spec_prefill_metadata=Mock(),
        _attach_spec_decode_metadata=Mock(),
        _attach_non_spec_decode_metadata=Mock(),
        _finalize_metadata=lambda meta: meta,
    )
    cls = gdn.AscendGDNAttentionMetadataBuilder
    builder._can_pad_spec_decode = cls._can_pad_spec_decode.__get__(builder)
    builder._build_static_tree_metadata = cls._build_static_tree_metadata.__get__(builder)
    return builder


@pytest.mark.parametrize("rows", [2, 4], ids=["exact", "padded"])
def test_static_metadata_is_private_to_builder_and_group(rows):
    # Two live requests have different real widths. Their packed page IDs
    # cross the 33-column boundary, unlike their uncompressed page tables.
    live, total = 2, 35
    starts = torch.tensor([0, 2] + [total] * (rows - 1), dtype=torch.int32)
    accepted = torch.tensor([2, 5] + [1] * (rows - live), dtype=torch.int32)
    mask = torch.arange(rows) < live
    order = torch.arange(total, dtype=torch.int32)
    shared = (starts, accepted, mask, order)
    lengths = torch.tensor([0, 2, 33] + [0] * (rows - live), dtype=torch.int32)

    def pack(raw):
        packed = torch.full((rows, 33), 0, dtype=torch.int32)
        flat = packed.reshape(-1)
        flat[:2].copy_(raw[0, :2])
        flat[2:total].copy_(raw[1])
        return packed

    tree = SimpleNamespace(
        rows=rows,
        device_total=total,
        slots=33,
        global_limit=4,
        conv_width=4,
        exact_ragged_geometry=SimpleNamespace(rows=rows, slots=33, actual_seq_lengths=lengths),
        bind_init_state_indices=Mock(side_effect=lambda raw: raw[:, :1].expand_as(raw)),
        pack_rows_to_tokens=pack,
        conv_window_rows=torch.arange(rows * 132, dtype=torch.int32).reshape(rows * 33, 4),
        conv_prefix_src=torch.arange(rows * 3, dtype=torch.int32).reshape(rows, 3),
    )

    def group(offset):
        pages = torch.arange(rows * 35, dtype=torch.int32).reshape(rows, 35) + offset
        seq_lens = torch.full((rows,), 4096, dtype=torch.int32)
        active = SimpleNamespace(block_table_tensor=pages[:live], seq_lens=seq_lens[:live])
        return SimpleNamespace(
            num_reqs=rows,
            num_actual_tokens=total,
            block_table_tensor=pages,
            seq_lens=seq_lens,
            unpadded=Mock(return_value=active),
            _tree_group_workspace=(shared, {}),
        )

    spec = object()
    first, second, other = _builder(spec), _builder(spec), _builder(spec)
    left, right = group(100), group(500)
    build = gdn.AscendGDNAttentionMetadataBuilder.build
    with patch.object(gdn, "mamba_get_block_table_tensor", side_effect=lambda block, *_: block) as lookup:
        for builder, common in ((first, left), (second, left), (other, right)):
            meta = build(builder, 0, common, num_actual_reqs=live, shared_gdn_tree=tree)
            pages = common.block_table_tensor[:, :33]
            state = pack(pages)
            state[live:].fill_(-9)
            init = pack(pages[:, :1].expand_as(pages))
            init[live:].fill_(gdn.NULL_BLOCK_ID)
            assert meta.num_spec_decodes == live and meta.num_spec_decode_tokens == total
            torch.testing.assert_close(meta.spec_state_indices_tensor, state)
            torch.testing.assert_close(meta.spec_query_start_loc, starts)
            torch.testing.assert_close(meta.spec_sequence_masks, mask)
            torch.testing.assert_close(meta.num_accepted_tokens, accepted)
            torch.testing.assert_close(meta.spec_token_indx, order)
            attached = builder._attach_spec_decode_metadata.call_args.kwargs
            torch.testing.assert_close(attached["init_state_indices"], init)
            torch.testing.assert_close(attached["actual_seq_lengths"], lengths)
            torch.testing.assert_close(attached["conv_window_rows"], tree.conv_window_rows)
            torch.testing.assert_close(attached["conv_prefix_src"], tree.conv_prefix_src)
            assert meta.spec_state_indices_tensor.data_ptr() == builder.spec_state_indices_tensor.data_ptr()
        assert lookup.call_count == tree.bind_init_state_indices.call_count == 2
    assert left.unpadded.call_count == right.unpadded.call_count == int(rows > live)
    assert first.spec_state_indices_tensor.data_ptr() != second.spec_state_indices_tensor.data_ptr()
    assert first.spec_init_state_indices.data_ptr() != second.spec_init_state_indices.data_ptr()


@pytest.mark.parametrize("has_workspace,has_tree", [(False, True), (True, False), (False, False)])
def test_generic_build_without_device_workspace_or_tree(has_workspace, has_tree):
    common = SimpleNamespace()
    if has_workspace:
        common._tree_group_workspace = ((), {})
    tree = object() if has_tree else None
    # Stop at the original builder's first normalization, before device work.
    with (
        patch.object(gdn, "_remove_spec_graph_padding_queries", side_effect=RuntimeError("generic path")),
        pytest.raises(RuntimeError, match="generic path"),
    ):
        gdn.AscendGDNAttentionMetadataBuilder.build(_builder(object()), 0, common, shared_gdn_tree=tree)

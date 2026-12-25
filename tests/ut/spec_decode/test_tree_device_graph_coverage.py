# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side FULL graph contracts for device-budget tree decoding."""

import os
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.tree.kv_compaction import TreeKVCacheCompactor
from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendDFlash2TreeSpeculator


@dataclass(frozen=True)
class _DraftDesc:
    num_reqs: int
    cg_mode: CUDAGraphMode = CUDAGraphMode.FULL


class TestTreeDeviceGraphCoverage(unittest.TestCase):
    def setUp(self):
        spec = self.spec = AscendDFlash2TreeSpeculator.__new__(AscendDFlash2TreeSpeculator)
        spec.device_budget = object()
        spec.tau = 0.3
        spec._ragged_graph_rows = ()  # exact mode
        spec.max_num_reqs = 4
        spec.num_speculative_steps = 15
        spec.num_query_per_req = 16
        descs = [_DraftDesc(r) for r in (1, 2, 4)]
        spec.query_cudagraph_manager = Mock(
            _capture_descs={CUDAGraphMode.FULL: descs},
            graphs={d: Mock() for d in descs},
        )
        spec.query_cudagraph_manager.dispatch.side_effect = lambda r, *_: _DraftDesc(4 if r == 3 else r)
        spec.sample_indices = spec.sample_pos = spec.sample_idx_mapping = Mock()
        spec.input_buffers = spec.block_tables = spec.attn_groups = spec.kv_cache_config = Mock()
        spec.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=8192))
        spec._group_causal = False
        spec._draft_hidden_buf = Mock()
        spec.tree = Mock()
        spec.tree_graph_stats = Mock()
        spec._tree_graphs = {r: Mock() for r in range(1, 5)}
        spec._capture_tree_graphs = Mock()
        spec.tree_kv_compact = Mock(_graphs={r: Mock() for r in range(1, 5)})
        spec._build_tree_from_draft_hidden_states = Mock()
        spec._run_draft_forward = Mock()
        spec._view_tree_layout = Mock()

    def test_padded_query_needs_exact_tree_and_kv_graphs(self):
        spec = self.spec
        spec.capture()
        self.assertEqual(
            spec.query_cudagraph_manager.dispatch.call_args_list,
            [call(r, r * 16, 16, 0) for r in range(1, 5)],
        )
        spec._capture_tree_graphs.assert_called_once_with([1, 2, 3, 4])
        spec.tree_kv_compact.capture.assert_called_once_with([1, 2, 3, 4])
        spec._tree_finalized = False
        spec._require_full_decode = True
        spec._build_or_replay_tree(3)
        spec._tree_graphs[3].replay.assert_called_once_with()
        spec._tree_graphs[4].replay.assert_not_called()
        spec._view_tree_layout.assert_called_once_with(3)

    def test_no_draft_dispatch_or_missing_graph_fails_capture(self):
        spec = self.spec
        for mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
            with self.subTest(mode=mode):
                spec.query_cudagraph_manager.dispatch.side_effect = [
                    _DraftDesc(1), _DraftDesc(2), _DraftDesc(3, mode), _DraftDesc(4)
                ]
                with self.assertRaisesRegex(RuntimeError, r"DFlash draft.*\[3\]"):
                    spec.capture()
        spec._capture_tree_graphs.assert_not_called()

    def test_incomplete_exact_tree_or_kv_capture_fails(self):
        spec = self.spec
        del spec._tree_graphs[3]
        with self.assertRaisesRegex(RuntimeError, r"MegaTree.*\[3\]"):
            spec.capture()
        spec._tree_graphs[3] = Mock()
        del spec.tree_kv_compact._graphs[3]
        with self.assertRaisesRegex(RuntimeError, r"KV compaction.*\[3\]"):
            spec.capture()

    def test_uniform_keeps_sparse_captures_and_eager_tree_fallback(self):
        spec = self.spec
        spec.device_budget = None
        spec.tau = 0
        del spec._tree_graphs[3]
        spec.capture()
        spec.query_cudagraph_manager.dispatch.assert_not_called()
        spec._capture_tree_graphs.assert_called_once_with([1, 2, 4])
        spec.tree_kv_compact.capture.assert_called_once_with([1, 2, 4])
        self._propose()
        spec._run_draft_forward.assert_called_once()
        spec._build_tree_from_draft_hidden_states.assert_called_once_with(3)

    def _propose(self, *, prefill=False, **kwargs):
        spec = self.spec
        batch = SimpleNamespace(num_reqs=3, has_prefill=prefill, tree_acceptance=None)

        def eager_dispatch(*args, **options):
            if options["num_speculative_tokens"] != 0:
                spec._generate_draft(3, 48, None, None, None)

        with patch.object(AscendDFlashSpeculator, "propose", side_effect=eager_dispatch):
            spec.propose(batch, {}, {}, *([None] * 8), **kwargs)

    def test_pure_decode_rejects_eager_before_launch(self):
        with self.assertRaisesRegex(RuntimeError, "DFlash draft graph for 3"):
            self._propose()
        self.spec._run_draft_forward.assert_not_called()
        del self.spec._tree_graphs[3]
        with self.assertRaisesRegex(RuntimeError, "MegaTree graph for 3"):
            self.spec._build_or_replay_tree(3)
        self.spec._build_tree_from_draft_hidden_states.assert_not_called()

    def test_no_proposal_warmup_and_prefill_are_exempt(self):
        self._propose(num_speculative_tokens=0)
        self.spec._run_draft_forward.assert_not_called()
        self._propose(dummy_run=True, is_profile=True)
        self._propose(prefill=True)
        self.assertEqual(self.spec._run_draft_forward.call_count, 2)

    @patch.dict(os.environ, {"VLLM_ASCEND_TREE_DISABLE_KV_COMPACT_GRAPHS": "0"})
    def test_kv_replay_requires_exact_graph_only_for_device_allocation(self):
        kv = TreeKVCacheCompactor.__new__(TreeKVCacheCompactor)
        kv.runner = SimpleNamespace(_tree_device_sizes=(16, 32, 48, 64))
        kv.max_num_reqs = 4
        kv.spec_len = 15
        kv._idx = kv._path = kv._active = MagicMock()
        kv.bind_groups = Mock()
        kv._compact = Mock()
        kv._graphs = {4: Mock()}
        acceptance = SimpleNamespace(path_node_ids=MagicMock(shape=(3, 15)), active=Mock())
        mapping = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "KV compaction graph for 3"):
            kv.run(mapping, acceptance)
        kv._graphs[4].replay.assert_not_called()
        kv._graphs[3] = Mock()
        kv.run(mapping, acceptance)
        kv._graphs[3].replay.assert_called_once_with()
        with patch.dict(os.environ, {"VLLM_ASCEND_TREE_DISABLE_KV_COMPACT_GRAPHS": "1"}):
            with self.assertRaisesRegex(RuntimeError, "KV compaction graph for 3"):
                kv.run(mapping, acceptance)
            kv._compact.assert_not_called()
            kv.runner._tree_device_sizes = None
            kv.run(mapping, acceptance)
        kv._compact.assert_called_once_with(3)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the host descriptor and schedule code without an NPU worker."""

import importlib.util
import sys
import unittest
from bisect import bisect_left
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_FILE = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/spec_decode/tree/admitted_width.py"
_SPEC = importlib.util.spec_from_file_location("_tree_global_admission", _FILE)
assert _SPEC and _SPEC.loader
admitted = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = admitted
_SPEC.loader.exec_module(admitted)


@dataclass(frozen=True)
class _Desc:
    num_tokens: int
    num_reqs: int
    uniform_token_count: int | None = 65
    num_active_loras: int = 0
    max_query_len: int = 65
    num_ubatches: int = 1


def _capture(limit, grid, loras=(0,)):
    templates = [_Desc(65, 1, num_active_loras=lora) for lora in loras]
    sizes = sorted(set(grid) | {65 * r for r in range(1, limit + 1)} | {17, 33})
    return admitted.ragged_capture_descs(
        templates, sizes, 65, limit, range(1, limit + 1), sparse=True, global_sizes=grid
    )


class TestGlobalRaggedGraphs(unittest.TestCase):
    def test_cross_bs_and_global_at_identical_lengths(self):
        grid = sorted({16, *(s for band in admitted.CROSS_BS.values() for s in band)})
        legacy = admitted.ragged_capture_descs([_Desc(65, 1)], grid, 65, 32, range(1, 33), sparse=True, cross_bs=True)
        self.assertEqual(len(legacy), 94 + 32)
        table = admitted.sparse_ragged_candidates(legacy, [0])
        descs = _capture(32, grid)
        self.assertEqual(len(descs), 67 + 32)
        shared = admitted.global_ragged_candidates(descs, [0], 32, 65)
        for r, band, size in [(4, 4, 75), (8, 8, 75), (16, 16, 113), (23, 32, 200)]:
            old = next(d for d in table[70, 0] if d.uniform_token_count is None and d.num_reqs >= r)
            self.assertEqual((old.num_reqs, old.num_tokens), (band, size))
            self.assertEqual(shared[70, 0][-1], _Desc(75, 32, None))

    def test_all_lengths_share_one_layout_per_capacity(self):
        for limit in (1, 7, 16, 23, 32, 48, 64):
            grid = sorted({s for s in (16, 50, 55, 63, 65, 90, 130, 225, 520) if s <= 65 * limit} | {65 * limit})
            descs = _capture(limit, grid[::-1] + [16])
            self.assertEqual(len(descs), len(grid) + limit)
            table = admitted.global_ragged_candidates(descs, [0], limit, 65)
            expected = {}
            for real in range(1, limit + 1):
                self.assertEqual(table[65 * real, 0][0], _Desc(65 * real, real))
                for t in range(2 * real, 65 * real + 1):
                    d = table[t, 0][-1]
                    self.assertIsNone(d.uniform_token_count)
                    self.assertEqual(d.num_tokens, grid[bisect_left(grid, t)])
                    self.assertIs(d, expected.setdefault(t, d))
                    self.assertTrue(real <= d.num_reqs <= limit)
                    self.assertTrue(2 * d.num_reqs <= d.num_tokens <= 65 * d.num_reqs)

    def test_legacy_bucket_restrictions_do_not_leak(self):
        self.assertFalse(admitted.ragged_slots_match(3, 8))
        self.assertFalse(admitted.ragged_slots_match(5, 7))
        self.assertTrue(admitted.ragged_slots_match(3, 8, global_limit=32))
        self.assertTrue(admitted.ragged_slots_match(1, 25, global_limit=32))
        self.assertFalse(admitted.ragged_slots_match(25, 24, global_limit=32))
        self.assertFalse(admitted.ragged_slots_match(1, 33, global_limit=32))
        self.assertFalse(admitted.ragged_slots_match(0, 1, global_limit=32))

    def test_zero_length_request_tail_and_reuse(self):
        qsl = np.full(66, -1, dtype=np.int32)
        for real, slots in ((32, 32), (1, 32), (23, 25), (3, 64), (1, 8)):
            qsl[: real + 1] = np.arange(real + 1) * 2
            tail = qsl[slots + 1 :].copy()
            result, count = admitted.pad_ragged_offsets(qsl, real, slots, global_limit=64)
            self.assertIs(qsl, result)
            self.assertEqual(count, slots)
            np.testing.assert_array_equal(np.diff(qsl[: slots + 1]), [2] * real + [0] * (slots - real))
            np.testing.assert_array_equal(tail, qsl[slots + 1 :])
        with self.assertRaises(ValueError):
            admitted.pad_ragged_offsets(qsl[:5], 1, 8, global_limit=32)

    def test_root_only_and_uniform_use_different_paths(self):
        keys = ("x", "y", "z")
        readback = SimpleNamespace(req_ids=keys)
        schedule = SimpleNamespace(
            num_scheduled_tokens=dict.fromkeys(keys, 65),
            scheduled_spec_decode_tokens={key: [-1] * 64 for key in keys},
        )
        for counts, expected in [((0, 0, 0), (2, 2, 2)), ((0, 64, 5), (2, 65, 6)), ((5, 5, 5), (6, 6, 6))]:
            original = dict(zip(keys, counts))
            result, plan, narrowed = admitted.take_ragged_step(
                readback, schedule, budget=64, pad_roots=True, resolved=original
            )
            self.assertEqual(result, original)
            self.assertEqual(plan.widths, expected)
            self.assertEqual(narrowed.total_num_scheduled_tokens, sum(expected))
            self.assertEqual(schedule.num_scheduled_tokens, dict.fromkeys(keys, 65))
        _, plan, unchanged = admitted.take_ragged_step(
            readback, schedule, budget=64, pad_roots=True, resolved=dict.fromkeys(keys, 64)
        )
        self.assertIsNone(plan)
        self.assertIs(unchanged, schedule)

    def test_lora_and_uniform_collision(self):
        descs = _capture(32, [16, 50, 65, 130, 2080], (0, 2))
        table = admitted.global_ragged_candidates(descs, [0, 2], 32, 65)
        for lora in (0, 2):
            self.assertEqual(table[65, lora], [_Desc(65, 1, 65, lora), _Desc(65, 32, None, lora)])
            self.assertEqual(table[50, lora][-1], _Desc(50, 25, None, lora))
            self.assertEqual(table[16, lora][-1], _Desc(16, 8, None, lora))
        self.assertNotIn((2081, 0), table)

    def test_incomplete_or_wrong_layout_is_rejected(self):
        for grid in ([], [0, 2080], [1, 2080], [16, 1040], [2081]):
            with self.assertRaises(ValueError):
                _capture(32, grid)
        with self.assertRaises(ValueError):
            admitted.global_ragged_capacities([2080], [65, 2080], 65, 32)
        for opts in ({"sparse": False}, {"sparse": True, "cross_bs": True}, {"sparse": True}):
            with self.assertRaises(ValueError):
                admitted.ragged_capture_descs([_Desc(65, 1)], [2080], 65, 32, (32,), global_sizes=[2080], **opts)
        descs = _capture(32, [50, 2080])
        packed = next(d for d in descs if d.uniform_token_count is None and d.num_tokens == 50)
        for broken in (
            [d for d in descs if d.num_tokens != 2080],
            [d for d in descs if d != _Desc(65, 1)],
            [replace(d, num_reqs=24) if d == packed else d for d in descs],
            descs + [packed],
        ):
            with self.assertRaises(ValueError):
                admitted.global_ragged_candidates(broken, [0], 32, 65)

    def test_global_device_capacity_keeps_uniform_separate(self):
        grid = (16, 33, 48, 66, 132)
        template = _Desc(33, 1, uniform_token_count=33, max_query_len=33)
        descs = admitted.ragged_capture_descs(
            [template], sorted(set(grid) | {99}), 33, 4, range(1, 5), sparse=True, global_sizes=grid
        )
        shapes = {(d.num_reqs, d.num_tokens, d.uniform_token_count) for d in descs}
        for r in range(1, 5):
            self.assertIn((r, 33 * r, 33), shapes)
        for s in grid:
            self.assertIn((min(4, s // 2), s, None), shapes)
        self.assertEqual(len(shapes), 9)

    def test_short_device_decode_keeps_real_layout_and_requires_full(self):
        for widths in ((17, 33), (1, 33), (17, 17), (1,)):
            tokens = dict(enumerate(widths))
            batch = SimpleNamespace(
                num_scheduled_tokens=tokens,
                total_num_scheduled_tokens=sum(widths),
                scheduled_spec_decode_tokens={i: list(range(w - 1)) for i, w in tokens.items()},
            )
            self.assertIs(admitted.compact_device_batch(batch, 32, (16, 24)), batch)
            self.assertEqual(tuple(tokens.values()), widths)
            args = len(widths), sum(widths)
            desc = _Desc(56, 2, uniform_token_count=None, max_query_len=33)
            admitted.check_short_device_decode(desc, *args, packed_full=True, global_limit=2)
            for bad, full in ((desc, False), (replace(desc, num_tokens=0), True), (replace(desc, num_reqs=1), True)):
                with self.assertRaisesRegex(RuntimeError, "Short device decode"):
                    admitted.check_short_device_decode(bad, *args, packed_full=full, global_limit=2)

    def test_device_capacity_uses_actual_requests_and_preserves_scheduler(self):
        tokens = {"x": 33, "y": 33, "z": 33}
        drafts = {key: list(range(32)) for key in tokens}
        batch = SimpleNamespace(
            num_scheduled_tokens=tokens,
            total_num_scheduled_tokens=99,
            scheduled_spec_decode_tokens=drafts,
        )
        sizes = (16, 24, 40, 56)
        out = admitted.compact_device_batch(batch, 32, sizes)
        self.assertTrue(out._ascend_ragged_packed)
        self.assertEqual(out._tree_device_capacity, 40)
        self.assertEqual(out.num_scheduled_tokens, {"x": 14, "y": 13, "z": 13})
        self.assertEqual(batch.total_num_scheduled_tokens, 99)
        self.assertEqual(list(tokens.values()), [33] * 3)
        self.assertEqual([len(v) for v in drafts.values()], [32] * 3)
        out = admitted.compact_device_batch(batch, 32, (33, 66, 99, 132))
        self.assertTrue(out._ascend_ragged_packed)
        self.assertEqual(out._tree_device_capacity, 99)
        tokens["x"] = 17
        self.assertIs(admitted.compact_device_batch(batch, 32, sizes), batch)


if __name__ == "__main__":
    unittest.main()

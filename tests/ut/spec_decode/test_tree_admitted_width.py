# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the host side of the admitted (tau-pruned) verification width."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

_TREE_DIR = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/spec_decode/tree"


def _load(name: str, filename: str):
    # Load the module directly so the test never imports the NPU worker package.
    spec = importlib.util.spec_from_file_location(name, _TREE_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


admitted = _load("_tree_admitted_width_test", "admitted_width.py")

BUDGET = 64
FULL = BUDGET + 1
GEARS = (1, 17, 33, 49)


def make_scheduler_output(tokens, drafts):
    return type(
        "SchedulerOutput",
        (),
        {
            "num_scheduled_tokens": dict(tokens),
            "total_num_scheduled_tokens": sum(tokens.values()),
            "scheduled_spec_decode_tokens": {k: list(v) for k, v in drafts.items()},
            "finished_req_ids": ["done"],
        },
    )()


class _FakeStream:
    def __init__(self):
        self.waited = []
        self.entered = 0

    def wait_stream(self, other):
        self.waited.append(other)

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc):
        return False


class _FakeEvent:
    def __init__(self):
        self.records = 0
        self.syncs = 0

    def record(self):
        self.records += 1

    def synchronize(self):
        self.syncs += 1


class _FakeCuda:
    """Stand-in for ``torch.cuda``: one current stream and a context manager."""

    def __init__(self, current):
        self.current = current

    def current_stream(self, device):
        return self.current

    def stream(self, stream):
        return stream


def make_readback(max_reqs=4, num_nodes=(3, 5)):
    cpu = torch.zeros(max_reqs, dtype=torch.int32)
    copy_stream = _FakeStream()
    event = _FakeEvent()
    main = object()
    with mock.patch.object(admitted, "_pinned_int32", lambda n: cpu):
        readback = admitted.AdmittedCountReadback(
            max_reqs,
            copy_stream,
            event_factory=lambda: event,
            stream_api=_FakeCuda(main),
        )
    return readback, cpu, copy_stream, event, main, torch.tensor(num_nodes, dtype=torch.int32)


class TestGear(unittest.TestCase):
    def test_smallest_gear_that_holds_width(self):
        self.assertEqual(admitted.gear_for(1, GEARS), 1)
        self.assertEqual(admitted.gear_for(2, GEARS), 17)
        self.assertEqual(admitted.gear_for(17, GEARS), 17)
        self.assertEqual(admitted.gear_for(18, GEARS), 33)
        self.assertEqual(admitted.gear_for(49, GEARS), 49)

    def test_no_gear_holds_width(self):
        self.assertIsNone(admitted.gear_for(50, GEARS))
        self.assertIsNone(admitted.gear_for(FULL, GEARS))

    def test_no_gears(self):
        self.assertIsNone(admitted.gear_for(1, ()))


class TestResolveNarrowedWidth(unittest.TestCase):
    def test_single_request_takes_its_own_gear(self):
        out = make_scheduler_output({"a": FULL}, {"a": [-1] * BUDGET})
        self.assertEqual(admitted.resolve_narrowed_width(out, {"a": 3}, budget=BUDGET, gears=GEARS), 17)
        self.assertEqual(admitted.resolve_narrowed_width(out, {"a": 16}, budget=BUDGET, gears=GEARS), 17)
        self.assertEqual(admitted.resolve_narrowed_width(out, {"a": 17}, budget=BUDGET, gears=GEARS), 33)
        self.assertEqual(admitted.resolve_narrowed_width(out, {"a": 0}, budget=BUDGET, gears=GEARS), 1)

    def test_batch_is_uniform_on_the_widest_gear(self):
        out = make_scheduler_output({"a": FULL, "b": FULL, "c": FULL}, {k: [-1] * BUDGET for k in "abc"})
        admitted_k = {"a": 2, "b": 40, "c": 20}
        self.assertEqual(admitted.resolve_narrowed_width(out, admitted_k, budget=BUDGET, gears=GEARS), 49)

    def test_full_budget_admission_does_not_narrow(self):
        out = make_scheduler_output({"a": FULL, "b": FULL}, {k: [-1] * BUDGET for k in "ab"})
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 2, "b": BUDGET}, budget=BUDGET, gears=GEARS))
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 2, "b": 49}, budget=BUDGET, gears=GEARS))

    def test_prefill_request_keeps_full_width(self):
        out = make_scheduler_output({"a": FULL, "b": 7}, {"a": [-1] * BUDGET, "b": []})
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 2, "b": 1}, budget=BUDGET, gears=GEARS))

    def test_truncated_draft_keeps_full_width(self):
        out = make_scheduler_output({"a": 1 + 10}, {"a": [-1] * 10})
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 2}, budget=BUDGET, gears=GEARS))

    def test_unknown_admission_keeps_full_width(self):
        out = make_scheduler_output({"a": FULL, "b": FULL}, {k: [-1] * BUDGET for k in "ab"})
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 2}, budget=BUDGET, gears=GEARS))

    def test_missing_gear_keeps_full_width(self):
        out = make_scheduler_output({"a": FULL}, {"a": [-1] * BUDGET})
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 50}, budget=BUDGET, gears=GEARS))
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 2}, budget=BUDGET, gears=()))

    def test_empty_batch(self):
        out = make_scheduler_output({}, {})
        self.assertIsNone(admitted.resolve_narrowed_width(out, {}, budget=BUDGET, gears=GEARS))

    def test_finished_request_not_in_batch_is_ignored(self):
        out = make_scheduler_output({"a": FULL}, {"a": [-1] * BUDGET})
        self.assertEqual(admitted.resolve_narrowed_width(out, {"a": 2, "gone": BUDGET}, budget=BUDGET, gears=GEARS), 17)


class TestNarrowSchedulerOutput(unittest.TestCase):
    def test_placeholders_follow_width(self):
        out = make_scheduler_output({"a": FULL, "b": FULL}, {k: [-1] * BUDGET for k in "ab"})
        narrowed = admitted.narrow_scheduler_output(out, 17, budget=BUDGET)
        self.assertEqual(narrowed.num_scheduled_tokens, {"a": 17, "b": 17})
        self.assertEqual(narrowed.total_num_scheduled_tokens, 34)
        self.assertEqual(narrowed.scheduled_spec_decode_tokens, {"a": [-1] * 16, "b": [-1] * 16})

    def test_root_only_has_no_drafts(self):
        out = make_scheduler_output({"a": FULL}, {"a": [-1] * BUDGET})
        narrowed = admitted.narrow_scheduler_output(out, 1, budget=BUDGET)
        self.assertEqual(narrowed.num_scheduled_tokens, {"a": 1})
        self.assertEqual(narrowed.total_num_scheduled_tokens, 1)
        self.assertEqual(narrowed.scheduled_spec_decode_tokens, {"a": []})

    def test_original_is_untouched_and_other_fields_survive(self):
        out = make_scheduler_output({"a": FULL}, {"a": [-1] * BUDGET})
        drafts = out.scheduled_spec_decode_tokens["a"]
        narrowed = admitted.narrow_scheduler_output(out, 33, budget=BUDGET)
        self.assertIsNot(narrowed, out)
        self.assertEqual(out.num_scheduled_tokens, {"a": FULL})
        self.assertEqual(out.total_num_scheduled_tokens, FULL)
        self.assertIs(out.scheduled_spec_decode_tokens["a"], drafts)
        self.assertEqual(len(drafts), BUDGET)
        self.assertEqual(narrowed.finished_req_ids, ["done"])

    def test_width_out_of_range(self):
        out = make_scheduler_output({"a": FULL}, {"a": [-1] * BUDGET})
        for width in (0, -1, FULL, BUDGET + 2):
            with self.assertRaises(ValueError):
                admitted.narrow_scheduler_output(out, width, budget=BUDGET)


class TestAdmittedCountReadback(unittest.TestCase):
    def test_take_without_record_is_none(self):
        readback, *_ = make_readback()
        self.assertIsNone(readback.take())

    def test_record_then_take_maps_request_ids_to_counts(self):
        readback, cpu, copy_stream, event, main, num_nodes = make_readback(num_nodes=(3, 5))
        readback.record(num_nodes, ["a", "b"])
        self.assertTrue(readback.pending)
        self.assertEqual(copy_stream.waited, [main])
        self.assertEqual(copy_stream.entered, 1)
        self.assertEqual(event.records, 1)
        self.assertEqual(event.syncs, 0)
        self.assertEqual(cpu.tolist(), [3, 5, 0, 0])
        self.assertEqual(readback.take(), {"a": 3, "b": 5})
        self.assertEqual(event.syncs, 1)
        self.assertFalse(readback.pending)
        self.assertIsNone(readback.take())
        self.assertEqual(event.syncs, 1)

    def test_record_ignores_empty_batch(self):
        readback, cpu, copy_stream, event, main, num_nodes = make_readback()
        readback.record(num_nodes[:0], [])
        self.assertFalse(readback.pending)
        self.assertEqual(copy_stream.entered, 0)
        self.assertIsNone(readback.take())

    def test_record_ignores_batch_larger_than_buffer(self):
        readback, cpu, copy_stream, event, main, num_nodes = make_readback(max_reqs=1)
        readback.record(num_nodes, ["a", "b"])
        self.assertFalse(readback.pending)

    def test_latest_batch_wins(self):
        readback, cpu, copy_stream, event, main, num_nodes = make_readback()
        readback.record(num_nodes, ["a", "b"])
        self.assertEqual(readback.take(), {"a": 3, "b": 5})
        readback.record(torch.tensor([7], dtype=torch.int32), ["c"])
        self.assertEqual(readback.take(), {"c": 7})


class TestAdmittedWidthStats(unittest.TestCase):
    def test_summary_histogram(self):
        stats = admitted.AdmittedWidthStats()
        self.assertEqual(stats.summary(), "no samples")
        stats.record({"a": 3, "b": 40}, None)
        stats.record({"c": 20, "d": 2}, 33)
        summary = stats.summary()
        self.assertIn("steps=2 narrowed=1 reqs=4", summary)
        self.assertIn("mean=16.2", summary)
        self.assertIn("median=3", summary)
        self.assertIn("min=2 max=40", summary)
        self.assertIn("k<=16:2 k<=32:3 k<=48:4", summary)


if __name__ == "__main__":
    unittest.main()
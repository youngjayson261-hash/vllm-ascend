from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from vllm_ascend.worker.v2.tree_layer_snapshot import TreeLayerSnapshot


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(self, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = nn.LayerNorm(4)

    def forward(self, hidden_states, residual):
        residual = hidden_states if residual is None else residual + hidden_states
        return hidden_states + self.layer_idx + 1, residual


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(i) for i in range(2)])

    def forward(self, hidden_states):
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, residual)
        return hidden_states, residual


def test_snapshot_hook_reuses_preallocated_buffers_and_save_is_external(tmp_path):
    model = DummyModel()
    snapshot = TreeLayerSnapshot(model, tmp_path, capacity=4, rank=1, max_steps=2)
    pointers = {key: value.data_ptr() for key, value in snapshot.buffers.items()}

    # File I/O and new allocations are forbidden while a graph may be captured.
    with (
        patch.object(Path, "mkdir", side_effect=AssertionError("graph I/O")),
        patch.object(torch, "save", side_effect=AssertionError("graph I/O")),
        patch.object(torch, "empty", side_effect=AssertionError("graph allocation")),
    ):
        hidden, residual = model(torch.ones(3, 4))

    assert pointers == {key: value.data_ptr() for key, value in snapshot.buffers.items()}
    assert not list(tmp_path.glob("step-*"))

    assert snapshot.save(num_tokens=3)
    base = tmp_path / "step-000000" / "rank-1"
    assert torch.equal(torch.load(base / "layer-000-hidden.pt"), hidden[:3] - 2)
    assert torch.equal(torch.load(base / "layer-001-hidden.pt"), hidden[:3])
    assert torch.equal(torch.load(base / "layer-001-residual.pt"), residual[:3])

    # A second execution advances the step key and writes only the valid prefix.
    hidden2, _ = model(torch.full((2, 4), 3.0))
    assert snapshot.save(num_tokens=2)
    second = tmp_path / "step-000001" / "rank-1" / "layer-001-hidden.pt"
    assert torch.equal(torch.load(second), hidden2)
    assert not snapshot.save(num_tokens=2)  # max_steps reached


def test_snapshot_ignores_prefill_larger_than_decode_capacity(tmp_path):
    model = DummyModel()
    snapshot = TreeLayerSnapshot(model, tmp_path, capacity=4, rank=0, max_steps=2)
    model(torch.ones(6, 4))
    assert not snapshot.save(num_tokens=6)
    assert snapshot.step == 0


def test_forward_wrapper_does_not_depend_on_torch_forward_hooks(tmp_path):
    model = DummyModel()
    with patch.object(
        Qwen3_5DecoderLayer,
        "register_forward_hook",
        side_effect=AssertionError("Dynamo strips forward hooks"),
    ):
        snapshot = TreeLayerSnapshot(model, tmp_path, capacity=4, rank=0, max_steps=1)
    hidden, _ = model(torch.ones(3, 4))
    assert snapshot.save(num_tokens=3)
    saved = tmp_path / "step-000000" / "rank-0" / "layer-001-hidden.pt"
    assert torch.equal(torch.load(saved), hidden)


def test_snapshot_tags_are_static_before_compiled_execution(tmp_path):
    model = DummyModel()
    snapshot = TreeLayerSnapshot(model, tmp_path, capacity=4, rank=0, max_steps=1)
    # Compiled replay does not execute Python set.add() side effects.
    assert snapshot._valid_tags[0] == {"hidden", "residual"}
    assert snapshot._valid_tags[1] == {"hidden", "residual"}


def test_snapshot_buffers_are_registered_on_decoder_layers(tmp_path):
    model = DummyModel()
    snapshot = TreeLayerSnapshot(model, tmp_path, capacity=4, rank=0, max_steps=1)
    for layer_idx, layer in enumerate(model.layers):
        for tag in ("hidden", "residual"):
            registered = getattr(layer, f"_tree_snapshot_{tag}")
            assert registered.data_ptr() == snapshot.buffers[layer_idx, tag].data_ptr()


def test_snapshot_dependency_is_preserved_at_runtime(tmp_path):
    reference = DummyModel()
    expected, _ = reference(torch.ones(3, 4))
    model = DummyModel()
    snapshot = TreeLayerSnapshot(model, tmp_path, capacity=4, rank=0, max_steps=1)
    for layer in model.layers:
        layer._tree_snapshot_zero.fill_(1)
    actual, _ = model(torch.ones(3, 4))
    # A nonzero runtime coefficient must change the result, proving that the
    # snapshot reductions cannot be dead-code eliminated.
    assert not torch.equal(actual, expected)


def test_core_mode_allocates_buffers_without_wrapping_forward(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_TREE_LAYER_SNAPSHOT_CORE", "1")
    model = DummyModel()
    original_forwards = [layer.forward for layer in model.layers]
    snapshot = TreeLayerSnapshot(model, tmp_path, capacity=4, rank=0, max_steps=1)
    assert snapshot.core_mode
    assert snapshot._original_forwards == []
    for layer, original in zip(model.layers, original_forwards):
        assert layer.forward == original
        assert layer._tree_snapshot_hidden.data_ptr() == snapshot.buffers[
            layer.layer_idx, "hidden"
        ].data_ptr()


def test_graph_output_mode_saves_official_outputs_without_side_buffers(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("VLLM_ASCEND_TREE_LAYER_SNAPSHOT_GRAPH_OUTPUT", "1")
    model = DummyModel()
    snapshot = TreeLayerSnapshot(model, tmp_path, capacity=4, rank=0, max_steps=1)
    assert snapshot.graph_output_mode
    assert snapshot.buffers == {}
    final_hidden = torch.full((3, 4), 7.0)
    aux = [torch.full((3, 4), float(i)) for i in range(1, 3)]
    assert snapshot.save(3, final_hidden=final_hidden, aux_hidden_states=aux)
    base = tmp_path / "step-000000" / "rank-0"
    assert torch.equal(torch.load(base / "final-hidden.pt"), final_hidden)
    for i in range(1, 3):
        assert torch.equal(
            torch.load(base / f"graph-output-layer-{i:03d}.pt"), aux[i - 1]
        )

# SPDX-License-Identifier: Apache-2.0
"""Opt-in decoder-layer snapshots for eager/ACL-graph divergence debugging."""

import json
import os
from pathlib import Path

import torch


class TreeLayerSnapshot:
    """Capture decoder outputs into static buffers, persist outside graphs."""

    def __init__(self, model, directory, capacity: int, rank: int, max_steps: int):
        self.directory = Path(directory)
        self.capacity = capacity
        self.rank = rank
        self.max_steps = max_steps
        self.step = 0
        self.buffers = {}
        self._valid_tags = {}
        self._original_forwards = []
        self.graph_output_mode = os.environ.get(
            "VLLM_ASCEND_TREE_LAYER_SNAPSHOT_GRAPH_OUTPUT", "0"
        ) == "1"
        self.graph_output_layer_ids = ()
        if self.graph_output_mode:
            return
        self.core_mode = os.environ.get(
            "VLLM_ASCEND_TREE_LAYER_SNAPSHOT_CORE", "0"
        ) == "1"

        layers = []
        for name, module in model.named_modules():
            if module.__class__.__name__ == "Qwen3_5DecoderLayer":
                layers.append((name, module))
        if not layers:
            raise RuntimeError("tree layer snapshot found no Qwen3_5DecoderLayer")

        for name, layer in layers:
            layer_idx = layer.layer_idx
            weight = layer.input_layernorm.weight
            hidden_size = weight.shape[-1]
            for tag in ("hidden", "residual"):
                buffer = torch.empty(
                    (capacity, hidden_size), dtype=weight.dtype, device=weight.device
                )
                self.buffers[layer_idx, tag] = buffer
                layer.register_buffer(f"_tree_snapshot_{tag}", buffer, persistent=False)
            layer.register_buffer(
                "_tree_snapshot_zero",
                torch.zeros((), dtype=weight.dtype, device=weight.device),
                persistent=False,
            )
            self._valid_tags[layer_idx] = {"hidden", "residual"}
            if not self.core_mode:
                original_forward = layer.forward
                capture_output = self._make_capture(layer)

                def wrapped_forward(*args, __forward=original_forward,
                                    __capture=capture_output, **kwargs):
                    output = __forward(*args, **kwargs)
                    return __capture(output)

                layer.forward = wrapped_forward
                self._original_forwards.append((layer, original_forward))

    def _make_capture(self, layer):
        layer_idx = layer.layer_idx

        def capture_output(output):
            if not isinstance(output, tuple) or len(output) < 2:
                raise RuntimeError(
                    f"unexpected decoder output at layer {layer_idx}: {type(output)}"
                )
            hidden, residual = output[:2]
            rows = hidden.shape[0]
            if rows > self.capacity:
                return output
            # Captured execution only performs device copies and arithmetic.
            # No allocation, CPU read, synchronization, logging, or file I/O.
            for tag, tensor in zip(("hidden", "residual"), output[:2]):
                if tensor is None:
                    continue
                self.buffers[layer_idx, tag][:rows].copy_(tensor)
            dependency = (
                self.buffers[layer_idx, "hidden"][:rows, 0].sum()
                + self.buffers[layer_idx, "residual"][:rows, 0].sum()
            ) * layer._tree_snapshot_zero
            hidden = hidden + dependency
            residual = residual + dependency if residual is not None else None
            return (hidden, residual, *output[2:])

        return capture_output

    def save(
        self,
        num_tokens: int,
        final_hidden=None,
        aux_hidden_states=None,
        input_ids=None,
        positions=None,
    ) -> bool:
        """Persist graph outputs or static buffers outside captured execution."""
        if self.step >= self.max_steps or not 0 < num_tokens <= self.capacity:
            return False
        step_dir = self.directory / f"step-{self.step:06d}" / f"rank-{self.rank}"
        step_dir.mkdir(parents=True, exist_ok=True)
        manifest = {"step": self.step, "rank": self.rank, "num_tokens": num_tokens, "tensors": {}}
        for (layer_idx, tag), buffer in sorted(self.buffers.items()):
            if tag not in self._valid_tags[layer_idx]:
                continue
            filename = f"layer-{layer_idx:03d}-{tag}.pt"
            tensor = buffer[:num_tokens].detach().cpu()
            torch.save(tensor, step_dir / filename)
            manifest["tensors"][f"layer-{layer_idx:03d}-{tag}"] = {
                "file": filename,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
            }
        if final_hidden is not None:
            tensor = final_hidden[:num_tokens].detach().cpu()
            filename = "final-hidden.pt"
            torch.save(tensor, step_dir / filename)
            manifest["tensors"]["final-hidden"] = {
                "file": filename,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
            }
        for key, value in (("input-ids", input_ids), ("positions", positions)):
            if value is not None:
                tensor = value[:num_tokens].detach().cpu()
                filename = f"{key}.pt"
                torch.save(tensor, step_dir / filename)
                manifest["tensors"][key] = {
                    "file": filename,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                }
        if aux_hidden_states is not None:
            layer_ids = self.graph_output_layer_ids or tuple(
                range(1, len(aux_hidden_states) + 1)
            )
            if len(layer_ids) != len(aux_hidden_states):
                raise RuntimeError(
                    f"aux layer id count {len(layer_ids)} != output count {len(aux_hidden_states)}"
                )
            for layer_idx, value in zip(layer_ids, aux_hidden_states):
                tensor = value[:num_tokens].detach().cpu()
                filename = f"graph-output-layer-{layer_idx:03d}.pt"
                torch.save(tensor, step_dir / filename)
                manifest["tensors"][f"graph-output-layer-{layer_idx:03d}"] = {
                    "file": filename,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                }
        (step_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        self.step += 1
        return True


def maybe_install_tree_layer_snapshot(runner) -> None:
    directory = os.environ.get("VLLM_ASCEND_TREE_LAYER_SNAPSHOT_DIR")
    if not directory:
        runner._tree_layer_snapshot = None
        return
    from vllm.distributed.parallel_state import get_tp_group

    runner._tree_layer_snapshot = TreeLayerSnapshot(
        runner.model,
        directory,
        capacity=int(os.environ.get("VLLM_ASCEND_TREE_LAYER_SNAPSHOT_CAPACITY", "256")),
        rank=get_tp_group().rank_in_group,
        max_steps=int(os.environ.get("VLLM_ASCEND_TREE_LAYER_SNAPSHOT_MAX_STEPS", "16")),
    )
    if runner._tree_layer_snapshot.graph_output_mode:
        candidates = [
            module
            for _, module in runner.model.named_modules()
            if hasattr(module, "layers") and hasattr(module, "aux_hidden_state_layers")
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                f"expected one aux-hidden-state core model, found {len(candidates)}"
            )
        core_model = candidates[0]
        num_layers = len(core_model.layers)
        requested_text = os.environ.get(
            "VLLM_ASCEND_TREE_LAYER_SNAPSHOT_GRAPH_LAYERS", ""
        )
        if requested_text:
            requested = tuple(
                int(value) for value in requested_text.split(",") if value.strip()
            )
        else:
            # Preserve the exact aux-output contract expected by DFlash.
            requested = tuple(core_model.aux_hidden_state_layers)
        if not requested:
            raise RuntimeError("DFlash original aux-hidden-state layer list is empty")
        layer_ids = tuple(value for value in requested if 1 <= value <= num_layers)
        if not layer_ids:
            raise RuntimeError("no valid graph-output layers requested")
        core_model.aux_hidden_state_layers = layer_ids
        runner._tree_layer_snapshot.graph_output_layer_ids = layer_ids
        runner.use_aux_hidden_state_outputs = True


def maybe_save_tree_layer_snapshot(runner, scheduler_output, dummy_run: bool, is_profile: bool) -> None:
    snapshot = getattr(runner, "_tree_layer_snapshot", None)
    if snapshot is not None and not dummy_run and not is_profile:
        state = getattr(runner, "execute_model_state", None)
        input_batch = getattr(state, "input_batch", None)
        snapshot.save(
            scheduler_output.total_num_scheduled_tokens,
            final_hidden=getattr(state, "hidden_states", None),
            aux_hidden_states=getattr(state, "aux_hidden_states", None),
            input_ids=getattr(input_batch, "input_ids", None),
            positions=getattr(input_batch, "positions", None),
        )

# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/aclgraph_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#
import os

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.logger import logger
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, ModelCudaGraphManager
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.ubatch_utils import UBatchRunner
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_config import get_tree_spec_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.tree_spec import register_tree_query_widths
from vllm_ascend.compilation.acl_graph import (
    set_graph_params,
    update_full_graph_params,
)
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.distributed.expert_transfer import expert_offload_utils as expert_offload
from vllm_ascend.utils import use_updatable_graph, vllm_version_is
from vllm_ascend.worker.v2.spec_decode.tree.admitted_width import (
    full_width_remap,
    gear_capture_descs,
    global_ragged_candidates,
    global_ragged_slots,
    ragged_capture_descs,
    ragged_slots_match,
    served_gears,
    sparse_ragged_candidates,
    token_keyed_candidates,
)
from vllm_ascend.worker.v2.utils import communicator_switch


def collect_sorted_captured_token_sizes(capture_descs: dict) -> list[int]:
    """Collect the actual per-graph token counts that will be captured.

    With speculative decoding under FULL_DECODE_ONLY, each raw
    ``cudagraph_capture_size`` is rounded up to a multiple of
    ``decode_query_len`` (see ``CudaGraphManager._init_candidates``), so the
    real graph sizes differ from ``compilation_config.cudagraph_capture_sizes``.
    The attention backend keys its per-size graph params (events/handles/...)
    by these rounded token counts, so they must be derived from the actual
    capture descriptors, not the raw config sizes.
    """
    return sorted({desc.num_tokens for descs in capture_descs.values() for desc in descs})


def _get_graph_update_backend(
    attn_groups: list[list[AttentionGroup]],
) -> type[AttentionBackend]:
    for groups in attn_groups:
        for group in groups:
            backend = group.backend
            try:
                impl_cls = backend.get_impl_cls()
            except NotImplementedError:
                # Metadata-only backends such as GDN have no attention impl.
                continue
            if impl_cls is not None:
                return backend
    raise RuntimeError("No executable attention backend is available for full-graph parameter updates.")


class ModelAclGraphManager(ModelCudaGraphManager):
    """ACL Model Cuda Graph Manager for Ascend NPUs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_len: int | Mapping[int, int],
        model_runner: Any,
        lora_capture_cases: list[int] | None = None,
        varlen_decode: bool = False,
        ubatch_runner: UBatchRunner | None = None,
    ):
        # vLLM main (#51700) passes the microbatch runner into the graph
        # manager.
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_len,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            ubatch_runner=ubatch_runner,
        )
        tree_config = get_tree_spec_config(vllm_config)
        self._exact_ragged_tree_graphs = bool(
            tree_config is not None and tree_config.ragged_verify and tree_config.tau > 0
        )
        self.breakable_cg_runner: BreakableACLGraphWrapper | None = None
        self.model_runner = model_runner
        self.update_stream = self.model_runner.update_stream
        expert_offload.prepare_graph_capture(self, super().needs_capture)
        self.capture_sizes = collect_sorted_captured_token_sizes(self._capture_descs)
        if super().needs_capture():
            set_graph_params(self.capture_sizes)

    @property
    def admitted_gears(self) -> tuple[int, ...]:
        """Token widths of captured FULL graphs that verify a tau-pruned tree.

        A gear ``w`` runs ``w`` rows per request; the admitted nodes are the
        first ``k`` slots, so ``w >= 1 + k`` verifies the whole admitted tree.
        With ``tree_spec_config.tau`` the manager captures one graph per gear
        width (``_init_candidates``); the tree inputs of every width follow
        the general per-width GDN metadata path. Until capture completes no
        gear is advertised and the model runner keeps the full width.

        Only a gear whose graph holds ``max_num_reqs`` requests is advertised
        (``served_gears``), so no batch is ever dropped to eager by narrowing.
        """
        return served_gears(
            (desc for desc in self.graphs if desc.cg_mode == CUDAGraphMode.FULL),
            self.decode_query_len,
            self.max_num_reqs,
        )

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
    ) -> BatchExecutionDescriptor:
        # Diagnostic only: identify a real ragged FULL step before counting it.
        # Prefill, uniform decode and mismatched-R fallbacks must not shift the
        # generation-step index used by controlled capacity experiments.
        actual_num_tokens = num_tokens
        desc = super().dispatch(num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len)
        is_exact_ragged = (
            getattr(self, "_exact_ragged_tree_graphs", False)
            and uniform_token_count is None
            and desc.cg_mode == CUDAGraphMode.FULL
            and desc.uniform_token_count is None
            and desc.num_reqs == num_reqs
        )
        replay_capacity = int(os.environ.get("VLLM_ASCEND_TREE_DEBUG_REPLAY_CAPACITY", "0"))
        if replay_capacity > 0 and is_exact_ragged and getattr(self, "_ragged_global_limit", None) is None:
            dispatch_step = getattr(self, "_debug_ragged_dispatch_step", 0)
            self._debug_ragged_dispatch_step = dispatch_step + 1
            unpinned_step = int(os.environ.get("VLLM_ASCEND_TREE_DEBUG_UNPINNED_STEP", "-1"))
            unpinned_min = int(os.environ.get("VLLM_ASCEND_TREE_DEBUG_UNPINNED_MIN_STEP", "-1"))
            unpinned_max = int(os.environ.get("VLLM_ASCEND_TREE_DEBUG_UNPINNED_MAX_STEP", "-1"))
            in_unpinned_range = (
                (unpinned_min >= 0 or unpinned_max >= 0)
                and dispatch_step >= max(0, unpinned_min)
                and (unpinned_max < 0 or dispatch_step <= unpinned_max)
            )
            unpinned_steps_env = os.environ.get("VLLM_ASCEND_TREE_DEBUG_UNPINNED_STEPS", "")
            unpinned_steps = {
                int(part.strip())
                for part in unpinned_steps_env.split(",")
                if part.strip().lstrip("-").isdigit()
            }
            unpinned = (
                dispatch_step == unpinned_step
                or in_unpinned_range
                or dispatch_step in unpinned_steps
            )
            if not unpinned and actual_num_tokens <= replay_capacity and desc.num_tokens != replay_capacity:
                desc = super().dispatch(
                    num_reqs, replay_capacity, uniform_token_count, num_active_loras, max_query_len
                )
            elif unpinned:
                logger.info(
                    "debug ragged capacity excursion: step=%s actual_tokens=%s pinned_capacity=%s",
                    dispatch_step,
                    actual_num_tokens,
                    replay_capacity,
                )
        if not (
            getattr(self, "_exact_ragged_tree_graphs", False)
            and desc.cg_mode == CUDAGraphMode.FULL
            and desc.uniform_token_count is None
        ):
            return desc
        limit = getattr(self, "_ragged_global_limit", None)
        if limit is not None and desc.num_reqs != global_ragged_slots(desc.num_tokens, limit):
            raise RuntimeError(f"Global Ragged FULL layout changed after capture: {desc}")
        if (
            uniform_token_count is not None
            or (desc.num_reqs != num_reqs and not getattr(self, "_ragged_cross_bs", False))
            or not ragged_slots_match(num_reqs, desc.num_reqs, global_limit=limit)
        ):
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=actual_num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
            )
        return desc

    def _init_candidates(self) -> None:
        super()._init_candidates()
        from vllm_ascend.worker.v2.spec_decode.tree.shape import TreeShape

        tree_shape = TreeShape.from_config(self.vllm_config)
        if tree_shape is None:
            return

        # Pure FULL graphs are keyed by tokens. Capture each eligible gear
        # with the uniform target topology so the correct Tree mask is fixed
        # in the graph. Separate decode routines are already request-shaped.
        query_len = tree_shape.target_verification_width
        self._capture_descs.pop(CUDAGraphMode.PIECEWISE, None)
        if (
            (tree_config := get_tree_spec_config(self.vllm_config)) is not None
            and tree_config.ragged_verify
            and tree_config.tau > 0
        ):
            sparse = tree_config.ragged_graph_mode != "exact"
            global_mode = tree_config.ragged_graph_mode == "global"
            self._ragged_global_limit = self.max_num_reqs if global_mode else None
            self._ragged_cross_bs = global_mode or tree_config.ragged_graph_mode == "cross_bs"
            raw_request_sizes = os.environ.get("VLLM_ASCEND_TREE_RAGGED_CAPTURE_REQS", "").strip()
            default_sizes = tuple(range(1, self.max_num_reqs + 1)) if sparse else (self.max_num_reqs,)
            request_sizes = (
                tuple(sorted({int(value.strip()) for value in raw_request_sizes.split(",") if value.strip()}))
                if raw_request_sizes
                else default_sizes
            )
            device_options = None
            if getattr(tree_config, "device_graph_sizes", None) is not None and not global_mode:
                request_sizes = tuple(range(1, self.max_num_reqs + 1))
                device_options = tree_config.device_graph_options
                if device_options is None:
                    device_options = tuple((s,) for s in tree_config.device_graph_sizes)
                logger.info("Device allocation FULL rows by R: %s", device_options)
            logger.info("exact ragged FULL capture request buckets: %s", request_sizes)
            # Ragged only. AddRmsNorm changed rounding at M=49 on 103.
            # Keep the configured capture sizes intact for the draft budget.
            minimum = tree_config.ragged_min_graph_tokens
            sizes = self.compilation_config.cudagraph_capture_sizes or ()
            global_sizes = None
            if global_mode:
                # Keep draft capture sizes independent of the packed target table.
                requested = tree_config.ragged_graph_sizes
                upper = self.max_num_reqs * query_len
                if requested is None:
                    requested = tuple(s for s in sizes if 2 <= s <= upper)
                if any(s < 2 or s > upper for s in requested):
                    raise ValueError(f"Global Ragged sizes must be between 2 and {upper}")
                global_sizes = tuple(sorted({s for s in requested if s >= minimum}))
                logger.info(
                    "Global Ragged FULL target capacities S=%s, max requests=%d", global_sizes, self.max_num_reqs
                )
            elif sparse and minimum > 50:
                raise ValueError("sparse Ragged uses a minimum capacity of 50")
            if minimum and not global_mode:
                sizes = tuple(s for s in sizes if s >= minimum)
                if minimum < 0 or any(not any(r <= s <= r * query_len for s in sizes) for r in request_sizes):
                    raise ValueError("Ragged minimum leaves a request bucket without a FULL graph")
                logger.info("Ragged FULL minimum %d, capacities %s", minimum, sizes)
            descs = ragged_capture_descs(
                self._capture_descs.get(CUDAGraphMode.FULL, ()),
                sizes,
                query_len,
                self.max_num_reqs,
                request_sizes=request_sizes,
                sparse=sparse,
                cross_bs=tree_config.ragged_graph_mode == "cross_bs",
                global_sizes=global_sizes,
                device_options=device_options,
            )
            if global_mode and getattr(tree_config, "device_graph_sizes", None) is not None:
                # R selects a capacity, but B is determined by S alone. Capture
                # the entire shared catalog even if this tau only uses a subset.
                packed = {(d.num_reqs, d.num_tokens) for d in descs if d.uniform_token_count is None}
                required = {(global_ragged_slots(s, self.max_num_reqs), s) for s in global_sizes}
                if packed != required or not set(tree_config.device_graph_sizes).issubset(global_sizes):
                    raise RuntimeError("Global device allocation does not match captured FULL capacities")
                logger.info("Device allocation target FULL graphs: %d packed, %d total", len(packed), len(descs))
            elif device_options is not None:
                packed = {(d.num_reqs, d.num_tokens) for d in descs if d.uniform_token_count is None}
                required = {(r, s) for r, row in enumerate(device_options, 1) for s in row}
                if packed != required:
                    raise RuntimeError(f"Device FULL capture mismatch: {packed ^ required}")
                logger.info("Device allocation target FULL graphs: %d packed, %d total", len(packed), len(descs))
            self._capture_descs[CUDAGraphMode.FULL] = descs
            if (decode_descs := getattr(self, "_decode_descs", None)) is not None:
                decode_descs.clear()
            if sparse:
                if global_mode:
                    self._candidates = global_ragged_candidates(
                        descs, self.lora_capture_cases, self.max_num_reqs, query_len
                    )
                else:
                    self._candidates = sparse_ragged_candidates(descs, self.lora_capture_cases)
                logger.info(
                    "Sparse Ragged FULL capture: %d exact graphs, %d uniform graphs",
                    sum(d.uniform_token_count is None for d in descs),
                    sum(d.uniform_token_count is not None for d in descs),
                )
            else:
                self._candidates = token_keyed_candidates(descs, self.lora_capture_cases)
            register_tree_query_widths([query_len, *(d.uniform_token_count for d in descs if d.uniform_token_count)])
            return
        if tree_config is not None and tree_config.tau > 0:
            # A tau-pruned tree only needs the rows of its admitted nodes, so
            # every capture size is also captured as a narrower gear: one graph
            # per (size, gear) that splits the size into uniform requests. The
            # gears are derived from the raw capture sizes because the core
            # rounds them all up to the query length. The dispatch table then
            # serves the smallest graph of the batch's gear.
            descs = gear_capture_descs(
                self._capture_descs.get(CUDAGraphMode.FULL, ()),
                self.compilation_config.cudagraph_capture_sizes or (),
                query_len,
                self.max_num_reqs,
            )
            self._capture_descs[CUDAGraphMode.FULL] = descs
            # Cores with a separate decode routine keep their descriptors here.
            if (decode_descs := getattr(self, "_decode_descs", None)) is not None:
                decode_descs.clear()
            self._candidates = token_keyed_candidates(descs, self.lora_capture_cases)
            # The tree mask of each graph is sized by its own width; the mask
            # builder views the full-width layout through these widths.
            register_tree_query_widths([query_len, *(d.uniform_token_count for d in descs)])
            return
        remap = dict(full_width_remap(self._capture_descs.get(CUDAGraphMode.FULL, ()), query_len, self.max_num_reqs))
        if CUDAGraphMode.FULL in self._capture_descs:
            self._capture_descs[CUDAGraphMode.FULL] = list(remap.values())
        for key, candidates in self._candidates.items():
            self._candidates[key] = [remap[desc] for desc in candidates if desc in remap]

    def init_breakable_cg_runner(self, model: nn.Module) -> None:
        if self.breakable_cg_runner is None:
            self.breakable_cg_runner = BreakableACLGraphWrapper(model, self.vllm_config)

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        num_tokens = desc.num_tokens
        assert self.update_stream is not None
        with set_current_vllm_config(self.vllm_config):
            attn_backend = _get_graph_update_backend(self.model_runner.attn_groups)
        attn_metadata = self.model_runner.model_state.attn_metadata

        metadata = getattr(self.model_runner.model_state, "device_metadata", None)
        try:
            prepare_engram = getattr(self.model_runner.model_state, "prepare_engram", None)
            if prepare_engram is not None:
                # Match FULL replay's DP padding before lookup consumes it.
                with (
                    set_current_vllm_config(self.vllm_config),
                    set_forward_context(
                        attn_metadata,
                        self.vllm_config,
                        num_tokens=num_tokens,
                        cudagraph_runtime_mode=desc.cg_mode,
                        num_tokens_across_dp=torch.full([self.model_runner.dp_size], num_tokens),
                        batch_descriptor=None,
                        slot_mapping=None,
                    ),
                ):
                    prepare_engram()
            if use_updatable_graph(attn_backend):
                return self._updatable_graph_replay(desc, attn_metadata)
            else:
                # This will be removed once the refactoring is fully complete.
                return self._graph_relay(attn_backend, desc, num_tokens, attn_metadata)
        finally:
            if metadata is not None:
                metadata.finish_replay()
            if os.environ.get("VLLM_ASCEND_TREE_DEBUG_SYNC_REPLAY", "0") == "1":
                torch.npu.synchronize()

    def _graph_relay(self, attn_backend, desc, num_tokens, attn_metadata):
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)

        # refer to vllm.v1.worker.gpu.dp_utils.sync_cudagraph_and_dp_padding to
        # calculate num_tokens_across_dp.
        num_tokens_across_dp = torch.full([self.model_runner.dp_size], num_tokens)
        # Attention graph updates must see the target ModelConfig.
        # set_forward_context() does not update the current VllmConfig.
        # TODO: Remove this explicit current-config scope once ACL graph replay
        # passes VllmConfig directly through the graph-update interfaces.
        with (
            set_current_vllm_config(self.vllm_config),
            set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens,
                cudagraph_runtime_mode=desc.cg_mode,
                num_tokens_across_dp=num_tokens_across_dp,
                batch_descriptor=None,  # Full graph model don't need batch_descriptor
                slot_mapping=None,
            ),
        ):
            forward_context = get_forward_context()
            update_full_graph_params(
                # FIXME(Ronald1995): support hybrid attn backend
                attn_backend,
                self.update_stream,
                forward_context,
                num_tokens,
                self.vllm_config,
                self.model_runner.speculative_config,
            )
        logger.info_once("ACL graph replay is active for the V2 target model (logged once).")
        return ret

    def _updatable_graph_replay(self, desc, attn_metadata):
        graph = self.graphs[desc]
        assert isinstance(graph, UpdatableGraph)
        resolved_tasks = graph.resolve_tasks(ContextSource(attn_metadata))
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        graph.update(self.update_stream, resolved_tasks)
        return ret

    def capture(
        self,
        model: nn.Module,
        model_state: ModelState,
        input_buffers: InputBuffers,
        intermediate_tensors: IntermediateTensors | None,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        has_lora: bool = False,
        use_aux_hidden_state_outputs: bool = False,
        lora_capture_hook: Callable[[int, int, int], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs",
        # vLLM #53869 supplies PCP slot mappings during graph capture.
        pcp_manager: Any = None,
    ) -> None:
        """Capture CUDA graphs for model forward pass."""
        metadata = getattr(model_state, "device_metadata", None)
        model = ModelWithContext(model, device_metadata=metadata)
        legacy_kwargs = {"has_lora": has_lora} if vllm_version_is("0.33.0") else {}
        from vllm_ascend.ops.ragged_hidden_norm import target_norms

        norm_capture = target_norms(
            self, get_tree_spec_config(self.vllm_config), self._capture_descs.get(CUDAGraphMode.FULL, ()),
            plain=True,
        )
        try:
            with communicator_switch(), norm_capture:
                return super().capture(
                    model,
                    model_state,
                    input_buffers,
                    intermediate_tensors,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    pcp_manager=pcp_manager,
                    **legacy_kwargs,
                    use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                    lora_capture_hook=lora_capture_hook,
                    progress_bar_desc=progress_bar_desc,
                )
        finally:
            # Input preparation can fail before ModelWithContext.forward runs.
            if metadata is not None:
                metadata.finish()


class ModelWithContext(nn.Module):
    """Define a wrapper model to inject forward context.
    so we can inherit vllm's CudaGraphManager._capture_full_graph.
    """

    def __init__(self, original_model, is_draft_model=False, is_draft_model_prefill=False, device_metadata=None):
        super().__init__()
        self.original_model = original_model
        self.is_draft_model = is_draft_model
        self.is_draft_model_prefill = is_draft_model_prefill
        self.device_metadata = device_metadata

    def forward(self, *args, **kwargs):
        forward_context = get_forward_context()
        # In warmup phase, capturing=False by default.
        # when capturing, we need to set capturing=True in forward context.
        _EXTRA_CTX.capturing = (
            torch.npu.is_current_stream_capturing()
            and forward_context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        )
        if self.is_draft_model:
            _EXTRA_CTX.is_draft_model = True
        if self.is_draft_model_prefill:
            _EXTRA_CTX.is_draft_model_prefill = True

        try:
            if self.device_metadata is not None:
                self.device_metadata.begin_forward()
            return self.original_model(*args, **kwargs)
        finally:
            # Warmup and actual capture receive separate prepare_attn calls.
            # Retire each submission, including unused producers, after its
            # consumers; do not wait for metadata at graph entry.
            if self.device_metadata is not None:
                self.device_metadata.finish()

    def get_original_model(self):
        return self.original_model

    def __getattr__(self, name: str):
        # vLLM #57632 moved the draft context-K/V precompute into the
        # capture path, which reaches model methods through this wrapper.
        try:
            return super().__getattr__(name)
        except AttributeError:
            original_model = self._modules.get("original_model")
            if original_model is None:
                raise
            return getattr(original_model, name)


@contextmanager
def model_capture_wrapper(speculator, is_draft_model_prefill):
    """Context manager to override speculator's model for speculator capturing."""
    try:
        speculator.model = ModelWithContext(speculator.model, True, is_draft_model_prefill)
        yield
    finally:
        speculator.model = speculator.model.get_original_model()

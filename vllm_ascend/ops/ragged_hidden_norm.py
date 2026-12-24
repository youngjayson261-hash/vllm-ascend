# SPDX-License-Identifier: Apache-2.0
"""Opaque target norms with persistent, zero-tailed inputs for small FULL graphs."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.nn import functional as F

from vllm_ascend.device.device_op import DeviceOperator

_REF_ROWS = 65
_SMALL_MAX = 48
_HIDDEN = 5120
_CAPTURE = ContextVar("ascend_ragged_norm_norm_capture", default=None)
_LIB = torch.library.Library("ascend_ragged_norm", "FRAGMENT")


class _Capture:
    def __init__(self, manager, sizes):
        self.sizes = sizes
        self.calls = Counter()
        self.previous = None
        # The captured kernels keep addresses, not Python references. Retain
        # the storage on the manager across context exit and graph replay.
        if not hasattr(manager, "_ragged_norm_inputs"):
            manager._ragged_norm_inputs = {}
        self.inputs = manager._ragged_norm_inputs

    def buffers(self, x, kind):
        rows = x.shape[0]
        self.calls[kind, rows] += 1
        key = (x.device, torch.npu.current_stream().npu_stream, rows)
        if key not in self.inputs:
            # Create scratch on the warmup stream before capture. Never let a
            # later graph depend on another graph's first replay for its zeros.
            if torch.npu.is_current_stream_capturing():
                self.calls["pad_fallback", rows] += 1
                return None
            shape = (_REF_ROWS, _HIDDEN)
            self.inputs[key] = (x.new_zeros(shape), x.new_zeros(shape))
        return self.inputs[key]


def enabled(tree) -> bool:
    """Only sparse FA3 tree verification may use the small-graph norm implementation."""
    return (
        tree is not None
        and tree.ragged_verify
        and tree.tau > 0
        and tree.verify_attention_backend == "fa3"
        and (
            (tree.budget == 64 and tree.ragged_graph_mode != "exact")
            or (tree.budget == 32 and getattr(tree, "device_graph_sizes", None) is not None)
        )
    )


@contextmanager
def target_norms(manager, tree, descs, *, plain):
    if not enabled(tree) or manager.vllm_config.model_config.get_hidden_size() != _HIDDEN:
        yield
        return
    sizes = {
        d.num_tokens
        for d in descs
        if d.uniform_token_count is None
        and d.max_query_len == tree.budget + 1
        and (tree.budget != 32 or d.num_tokens > 33)
        and d.num_tokens <= _SMALL_MAX
    }
    if not sizes:
        yield
        return
    state = _Capture(manager, sizes)
    token = _CAPTURE.set(state)
    try:
        yield
    finally:
        state.previous = None
        _CAPTURE.reset(token)
    calls = state.calls
    for size in sorted(sizes):
        if not calls["add", size] or (plain and not calls["plain", size]):
            raise RuntimeError(f"Ragged hidden norm capture missed FULL S={size}")


def _active(x):
    state = _CAPTURE.get()
    if state is None or x.ndim != 2 or x.shape[1] != _HIDDEN or x.dtype != torch.bfloat16:
        return None
    return state if x.shape[0] in state.sizes else None


def _pad(x):
    return F.pad(x, (0, 0, 0, _REF_ROWS - x.shape[0]), "constant", 0.0)


def _same_prefix(previous, pair, residual):
    if previous is None or previous[0] is not pair:
        return False
    _, full, view = previous
    # Retaining the actual producer tensor proves that we own all 65 rows.
    # The dispatcher can rewrap its prefix, so allow exact storage aliases.
    # Neither a raw allocation size nor an unverified as_strided view suffices.
    return (
        residual.shape == view.shape
        and residual.device == full.device
        and residual.dtype == full.dtype
        and residual.stride() == full.stride()
        and residual.storage_offset() == full.storage_offset()
        and (residual is view or residual.data_ptr() == full.data_ptr())
    )


def _add(x, residual, gamma, eps):
    import torch_npu

    state = _active(x)
    if state is None:
        y, _, skip = torch_npu.npu_add_rms_norm(x, residual, gamma, eps)
        return y, skip
    rows = x.shape[0]
    previous = state.previous
    state.previous = None
    pair = state.buffers(x, "add")
    if pair is None or residual.dtype != x.dtype or residual.shape != x.shape or residual.device != x.device:
        y, _, skip = torch_npu.npu_add_rms_norm(_pad(x), _pad(residual), gamma, eps)
        return y[:rows], skip[:rows]

    # These scratch buffers are inputs only. Every replay writes all logical
    # rows, and no operation writes the zero tail. The skip output is fresh.
    x_full, res_full = pair
    x_full[:rows].copy_(x)
    if _same_prefix(previous, pair, residual):
        res_full = previous[1]
        state.calls["reuse", rows] += 1
    else:
        res_full[:rows].copy_(residual)
        state.calls["res_copy", rows] += 1
    y, _, skip = torch_npu.npu_add_rms_norm(x_full, res_full, gamma, eps)
    view = skip[:rows]
    state.previous = (pair, skip, view)
    return y[:rows], view


def _plain(x, weight, eps):
    state = _active(x)
    if state is None:
        return DeviceOperator.npu_gemma_rms_norm(x, weight, eps)
    state.previous = None
    pair = state.buffers(x, "plain")
    if pair is None:
        padded = _pad(x)
    else:
        padded = pair[0]
        padded[: x.shape[0]].copy_(x)
    return DeviceOperator.npu_gemma_rms_norm(padded, weight, eps)[: x.shape[0]]


def _add_meta(x, residual, gamma, eps):
    return torch.empty_like(x), torch.empty_like(residual)


def _plain_meta(x, weight, eps):
    return torch.empty_like(x)


_LIB.define("hidden_add(Tensor x, Tensor residual, Tensor gamma, float eps) -> (Tensor, Tensor)")
_LIB.impl("hidden_add", _add, "PrivateUse1")
_LIB.impl("hidden_add", _add_meta, "Meta")
_LIB.define("hidden_plain(Tensor x, Tensor weight, float eps) -> Tensor")
_LIB.impl("hidden_plain", _plain, "PrivateUse1")
_LIB.impl("hidden_plain", _plain_meta, "Meta")

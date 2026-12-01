# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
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
"""Own FIA kernel for TND + sparse9 tree-mask verify attention (contract stub).

Branch ``fiaKernal``: the verify step of tree speculative decoding feeds every
request ``Q`` query rows (root + drafts) whose mutual visibility is a
``Q x Q`` tree mask, on top of a committed prefix every node sees.  The native
``npu_fused_infer_attention_score`` exposes exactly this as ``input_layout="TND"``
+ ``sparse_mode=9``, but on A3 / CANN 9.3.0 its shape gate
(``op_host/checkers/rope_checker.cpp:78`` ``D in {128, 512}``, ``mask_checker.cpp:245-254``
"sparse9 only in the rope-split scene") rejects our real shape ``D=256``,
``num_kv_heads=4``.  This module implements the same contract without that gate.

Contract (``B`` requests, ``T = sum(Q_r)`` new tokens, ``P_r`` committed prefix)
----------------------------------------------------------------------------
query                  [T, H, D]                    bf16 / fp16, TND
key_cache / value_cache [num_blocks, HKV, block_size, D]  paged, BNSD per block;
                       the new tokens' K/V are already written at logical
                       positions ``[P_r, P_r + Q_r)`` (reshape_and_cache runs
                       before attention in the real forward)
atten_mask             [(sum Q_r^2,)]  int8 / uint8 / bool; per-request
                       ``Q_r x Q_r`` blocks concatenated in 1D; **1 = masked,
                       0 = attend** (native polarity, same as
                       ``ops/triton/spec_decode/tree/attention_mask.py``).  The
                       block governs the last ``Q_r`` KV columns (new tokens);
                       the prefix ``[0, P_r)`` is visible to every row.
block_table            [B, max_blocks_per_req] int32 (A3 reads garbage for int64)
actual_seq_lengths_q   [B] int64, TND cumulative: entry r = sum_{i <= r} Q_i
actual_seq_lengths_kv  [B] int64, PA batch mode: entry r = P_r + Q_r
block_size             multiple of 16 and <= 1024 (we use 128)
num_heads, num_key_value_heads, scale

The executable form of this contract is
``tests/ut/attention/test_fia_tnd_sparse9.py`` (reference oracle + anchors).
"""

from __future__ import annotations

import torch

__all__ = ["fused_infer_attention_tnd_sparse9"]


def fused_infer_attention_tnd_sparse9(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    atten_mask: torch.Tensor,
    block_table: torch.Tensor,
    *,
    actual_seq_lengths_q: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    block_size: int,
    num_heads: int,
    num_key_value_heads: int,
    scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in for ``npu_fused_infer_attention_score(..., TND, sparse_mode=9)``.

    Returns ``[T, H, D]`` with the same dtype as ``query``.
    """
    raise NotImplementedError(
        "fia_tnd_sparse9: kernel not implemented yet; the contract is fixed by "
        "tests/ut/attention/test_fia_tnd_sparse9.py"
    )

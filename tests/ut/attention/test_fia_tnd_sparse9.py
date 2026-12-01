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
"""Single-operator contract test: FIA under TND + sparse9 (tree mask) + paged KV.

Why this file exists
--------------------
The verify step of tree speculative decoding feeds every request ``Q`` query
rows (root + drafts) whose mutual visibility is a per-request ``Q x Q`` tree
mask, on top of a committed prefix that every node sees.  The native Ascend FIA
op exposes exactly this as ``input_layout="TND"`` + ``sparse_mode=9``
(treeMask mode, aclnnFusedInferAttentionScoreV4.md :984-985 / :2015).  On
A3 / CANN 9.3.0 the host-side gate rejects our real shape (``D=256``,
``num_kv_heads=4``): ``op_host/checkers/rope_checker.cpp:78`` lets only
``D in {128, 512}`` for the rope-split scene and ``mask_checker.cpp:245-254``
says sparse9 only exists there.  Branch ``fiaKernal`` therefore implements its
own kernel for the same contract; this test is the oracle both are judged by.

Contract (``B`` requests, ``T = sum(Q_r)`` new tokens, ``P_r`` committed prefix)
------------------------------------------------------------------------------
query                  [T, H, D]                         bf16 on NPU, fp32 on CPU
key_cache / value_cache [num_blocks, HKV, block_size, D]  paged, BNSD per block;
                       the new tokens' K/V are already written at logical
                       positions ``[P_r, P_r + Q_r)`` exactly like
                       ``reshape_and_cache`` does before attention in the real
                       forward (attention_v1.py forward()).
atten_mask             [(sum Q_r^2,)]  int8; per-request ``Q_r x Q_r`` blocks
                       concatenated in 1D (doc :226).  **1 = masked, 0 = attend**
                       -- the native polarity, the same our
                       ``ops/triton/spec_decode/tree/attention_mask.py:42-66``
                       produces.  The block governs the last ``Q_r`` KV columns
                       (the new tokens); prefix ``[0, P_r)`` is visible to all.
block_table            [B, max_blocks_per_req] int32 (A3 probe E11: int64 reads
                       garbage)
actual_seq_lengths_q   [B] int64, TND is cumulative (doc :243): entry r =
                       sum_{i <= r} Q_i
actual_seq_lengths_kv  [B] int64, PA batch mode (doc :262, :1556): entry r =
                       P_r + Q_r  (<= max_blocks_per_req * block_size)
block_size             128 (doc :1575: multiple of 16, <= 1024)
num_heads / num_key_value_heads / scale  (24 / 4 / D**-0.5 for Qwen3.5-27B)

Reference, per request r and query head h (kv head = h // (H // HKV))::

    K_r, V_r = cache rows [0, P_r + Q_r) through block_table
    S = q_r @ K_r^T * scale                       # [Q_r, P_r + Q_r]
    S[:, P_r + j] = -inf  where mask_r[:, j] == 1 # new-token columns
    out_r = softmax(S, -1) @ V_r                  # prefix columns always kept

Semantic anchors (run on CPU, no NPU needed):
  * chain tree  (draft i is the child of draft i-1)  == plain causal attention
    over the last ``Q`` rows of ``[P + Q]``
  * star tree   (every draft is a child of the root) == each row sees prefix,
    root and itself only
  * full tree   (every draft sees every draft)      == every row sees all

Backends
--------
``reference``  pure torch, always runs.
``native``     ``torch_npu.npu_fused_infer_attention_score(..., sparse_mode=9)``;
               informational (xfail, non-strict): where the op rejects the
               shape or its kernel mis-reads, the reason is recorded.
``custom``     ``vllm_ascend.ops.triton.spec_decode.tree.fia_tnd_sparse9``;
               skipped until that module stops raising NotImplementedError,
               then it must match the reference (strict).

Standalone, no pytest, on an NPU box (what we run on A3)::

    FIA_BACKEND=native python tests/ut/attention/test_fia_tnd_sparse9.py
    FIA_BACKEND=native,custom python tests/ut/attention/test_fia_tnd_sparse9.py --case ladder33
"""

from __future__ import annotations

import argparse
import importlib
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch

NUM_HEADS = 24  # Qwen3.5-27B full-attention query heads
NUM_KV_HEADS = 4  # ... kv heads (GQA group 6)
HEAD_DIM = 256  # ... head dim; the native A3 gate rejects this
BLOCK_SIZE = 128
LADDER_Q = 33  # root + 32 draft slots, the ladder33 verify width
CUSTOM_MODULE = "vllm_ascend.ops.triton.spec_decode.tree.fia_tnd_sparse9"
BACKENDS = ("reference", "native", "custom")

# CANN host-side gate / kernel rejection signatures (EZ/EE codes, parameter
# checks, "not support" messages).  Anything else is a real failure.
# Repo root (tests/ut/attention/<this file> -> parents[3]); lets the standalone
# runner import vllm_ascend without an installed package (A3 container use).
_REPO_ROOT = Path(__file__).resolve().parents[3]

_GATE_RE = re.compile(
    r"EZ\d{4}|EE\d{4}|InvalidParameter|invalid parameter|not support|does not support|check failed|GE\d{5}", re.I
)


def npu_available() -> bool:
    try:
        torch.zeros(1, device="npu")
        return True
    except Exception:  # noqa: BLE001 - CPU build raises RuntimeError
        return False


# --------------------------------------------------------------------------- cases
@dataclass
class Case:
    name: str
    q_lens: list[int]  # Q_r per request
    prefix: list[int]  # P_r per request (committed KV, excludes root)
    kind: str  # chain | star | full | random
    head_dim: int = HEAD_DIM
    seed: int = 0

    @property
    def batch(self) -> int:
        return len(self.q_lens)

    @property
    def tokens(self) -> int:
        return sum(self.q_lens)

    def kv_lens(self) -> list[int]:
        return [p + q for p, q in zip(self.prefix, self.q_lens)]

    def scale(self) -> float:
        return 1.0 / math.sqrt(self.head_dim)


CASES = [
    Case("ladder33_b16_chain", [LADDER_Q] * 16, [200 + 25 * i for i in range(16)], "chain"),
    Case("ladder33_b16_random", [LADDER_Q] * 16, [200 + 25 * i for i in range(16)], "random", seed=2026),
    Case("ladder33_b16_random_long_prefix", [LADDER_Q] * 16, [1024 + 16 * i for i in range(16)], "random", seed=7),
    Case("ragged_b4_random", [33, 17, 8, 1], [600, 5, 129, 37], "random", seed=11),
    Case("star_b4", [LADDER_Q] * 4, [200, 37, 1, 600], "star"),
    Case("full_b4", [LADDER_Q] * 4, [200, 37, 1, 600], "full"),
    Case("d128_b4_random_control", [LADDER_Q] * 4, [200 + 100 * i for i in range(4)], "random", head_dim=128, seed=5),
]


# ------------------------------------------------------------------ tree -> mask
def tree_parents(n: int, kind: str, generator: torch.Generator | None = None) -> list[int]:
    """``parent[i]`` of draft slot ``i``; ``-1`` means "attached to the root"."""
    if kind == "chain":
        return [i - 1 for i in range(n)]
    if kind in ("star", "full"):
        return [-1] * n
    if kind == "random":
        parent = [-1] * n
        for i in range(1, n):
            attach_root = torch.rand(1, generator=generator).item() < 0.3
            parent[i] = -1 if attach_root else int(torch.randint(0, i, (1,), generator=generator))
        return parent
    raise ValueError(kind)


def visibility_from_parents(parent: list[int]) -> torch.Tensor:
    """``vis[i, j]`` True iff draft slot ``i`` may attend draft slot ``j`` (ancestors + self)."""
    n = len(parent)
    vis = torch.zeros(n, n, dtype=torch.bool)
    for i in range(n):
        vis[i, i] = True
        a = parent[i]
        while a != -1:
            vis[i, a] = True
            a = parent[a]
    return vis


def tree_visibility(q_len: int, kind: str, generator: torch.Generator | None = None) -> torch.Tensor:
    """``vis[i, j]`` True iff draft slot ``i`` may attend draft slot ``j``.

    Draft slots are the ``Q-1`` non-root tokens; the root is handled by the
    mask builder (every row sees it).
    """
    n = q_len - 1
    if kind == "full":
        return torch.ones(n, n, dtype=torch.bool)
    return visibility_from_parents(tree_parents(n, kind, generator))


def tree_mask_block(q_len: int, vis: torch.Tensor) -> torch.Tensor:
    """``[Q, Q]`` int8 over the new tokens, 1 = masked (native polarity).

    row 0 (root) sees itself only; every draft row sees the root, plus the
    draft slots its visibility allows.
    """
    m = torch.ones(q_len, q_len, dtype=torch.int8)
    m[0, 0] = 0
    m[1:, 0] = 0
    m[1:, 1:] = (~vis).to(torch.int8)
    return m


# --------------------------------------------------------------------- fixture
@dataclass
class Inputs:
    case: Case
    device: torch.device
    dtype: torch.dtype
    q: torch.Tensor = field(init=False)  # [T, H, D]
    k_cache: torch.Tensor = field(init=False)  # [num_blocks, HKV, block_size, D]
    v_cache: torch.Tensor = field(init=False)
    block_table: torch.Tensor = field(init=False)  # [B, W] int32
    actual_q: torch.Tensor = field(init=False)  # [B] int64 cumulative
    actual_kv: torch.Tensor = field(init=False)  # [B] int64 per request
    mask: torch.Tensor = field(init=False)  # [sum Q^2] int8
    blocks_per_req: int = field(init=False)
    parents: list[list[int]] = field(init=False)  # draft-slot parents per request

    def __post_init__(self):
        c = self.case
        g = torch.Generator().manual_seed(1000 + c.seed)
        dev, dt = self.device, self.dtype
        kv_lens = c.kv_lens()
        self.blocks_per_req = max(math.ceil(k / BLOCK_SIZE) for k in kv_lens)
        # +2 spare blocks, filled with garbage ("trap"), never referenced.
        num_blocks = sum(math.ceil(k / BLOCK_SIZE) for k in kv_lens) + 2
        shape = (num_blocks, NUM_KV_HEADS, BLOCK_SIZE, c.head_dim)
        self.k_cache = torch.randn(shape, generator=g).to(dev, dt)
        self.v_cache = torch.randn(shape, generator=g).to(dev, dt)
        perm = torch.randperm(num_blocks, generator=g).tolist()
        table = torch.full((c.batch, self.blocks_per_req), perm[-1], dtype=torch.int64)
        cursor = 0
        new_k, new_v = [], []
        masks = []
        self.parents = []
        for r, (q_len, p_len, kv_len) in enumerate(zip(c.q_lens, c.prefix, kv_lens)):
            ids = perm[cursor : cursor + math.ceil(kv_len / BLOCK_SIZE)]
            cursor += math.ceil(kv_len / BLOCK_SIZE)
            table[r, : len(ids)] = torch.tensor(ids)
            # Logical rows [0, kv_len): prefix random, then the Q new tokens.
            k_rows = torch.randn(kv_len, NUM_KV_HEADS, c.head_dim, generator=g).to(dev, dt)
            v_rows = torch.randn(kv_len, NUM_KV_HEADS, c.head_dim, generator=g).to(dev, dt)
            self._scatter(table[r], k_rows, self.k_cache)
            self._scatter(table[r], v_rows, self.v_cache)
            new_k.append(k_rows[p_len:])
            new_v.append(v_rows[p_len:])
            parent = tree_parents(q_len - 1, c.kind, g)
            self.parents.append(parent)
            masks.append(
                tree_mask_block(
                    q_len,
                    visibility_from_parents(parent)
                    if c.kind != "full"
                    else torch.ones(q_len - 1, q_len - 1, dtype=torch.bool),
                )
            )
        self.q = torch.randn(c.tokens, NUM_HEADS, c.head_dim, generator=g).to(dev, dt)
        self.block_table = table.to(torch.int32).to(dev)
        cum = torch.tensor([sum(c.q_lens[: r + 1]) for r in range(c.batch)], dtype=torch.int64)
        self.actual_q = cum.to(dev)
        self.actual_kv = torch.tensor(kv_lens, dtype=torch.int64).to(dev)
        self.mask = torch.cat([m.reshape(-1) for m in masks]).to(dev)
        self.new_k = torch.cat(new_k).to(dev, dt)
        self.new_v = torch.cat(new_v).to(dev, dt)

    def _scatter(self, row: torch.Tensor, rows: torch.Tensor, cache: torch.Tensor) -> None:
        """Write ``rows`` [n, HKV, D] into the paged cache like reshape_and_cache."""
        n = rows.shape[0]
        for pos in range(0, n, BLOCK_SIZE):
            blk = int(row[pos // BLOCK_SIZE])
            chunk = rows[pos : pos + BLOCK_SIZE]
            cache[blk, :, : chunk.shape[0]].copy_(chunk.transpose(0, 1))


def gather_kv(cache: torch.Tensor, row: torch.Tensor, kv_len: int) -> torch.Tensor:
    """``[kv_len, HKV, D]`` fp32 logical rows of one request through block_table."""
    nblk = math.ceil(kv_len / BLOCK_SIZE)
    ids = row[:nblk].long()
    return cache[ids].transpose(1, 2).reshape(-1, cache.shape[1], cache.shape[3])[:kv_len].float()


# -------------------------------------------------------------------- reference
def reference_tnd_sparse9(inp: Inputs) -> torch.Tensor:
    """Oracle: fp32 math over the bf16 cache contents; prefix kept, tree block masked."""
    c = inp.case
    group = NUM_HEADS // NUM_KV_HEADS
    out = torch.empty_like(inp.q)
    start = 0
    for r in range(c.batch):
        q_len = c.q_lens[r]
        p_len = c.prefix[r]
        kv_len = p_len + q_len
        k = gather_kv(inp.k_cache, inp.block_table[r], kv_len)  # [kv_len, HKV, D]
        v = gather_kv(inp.v_cache, inp.block_table[r], kv_len)
        q = inp.q[start : start + q_len].float().view(q_len, NUM_KV_HEADS, group, c.head_dim)
        s = torch.einsum("qhgd,khd->qhgk", q, k) * c.scale()
        allow = torch.ones(q_len, kv_len, dtype=torch.bool, device=s.device)
        m_off = sum(x * x for x in c.q_lens[:r])
        blk = inp.mask[m_off : m_off + q_len * q_len].view(q_len, q_len)
        allow[:, p_len:kv_len] = blk == 0
        s = s.masked_fill(~allow[:, None, None, :], float("-inf"))
        p = torch.softmax(s, dim=-1)
        o = torch.einsum("qhgk,khd->qhgd", p, v).reshape(q_len, NUM_HEADS, c.head_dim)
        out[start : start + q_len] = o.to(inp.q.dtype)
        start += q_len
    return out


def causal_reference(inp: Inputs) -> torch.Tensor:
    """Anchor oracle: plain causal attention over the full ``[P + Q]`` rows, last ``Q`` kept."""
    c = inp.case
    group = NUM_HEADS // NUM_KV_HEADS
    out = torch.empty_like(inp.q)
    start = 0
    for r in range(c.batch):
        q_len, p_len = c.q_lens[r], c.prefix[r]
        kv_len = p_len + q_len
        k = gather_kv(inp.k_cache, inp.block_table[r], kv_len)
        v = gather_kv(inp.v_cache, inp.block_table[r], kv_len)
        q = inp.q[start : start + q_len].float().view(q_len, NUM_KV_HEADS, group, c.head_dim)
        s = torch.einsum("qhgd,khd->qhgk", q, k[p_len:kv_len]) * c.scale()
        causal = torch.ones(q_len, q_len, dtype=torch.bool).tril()
        s = s.masked_fill(~causal[:, None, None, :], float("-inf"))
        # prefix part, every row sees all of it
        sp = torch.einsum("qhgd,khd->qhgk", q, k[:p_len]) * c.scale()
        s = torch.cat([sp, s], dim=-1)
        p = torch.softmax(s, dim=-1)
        o = torch.einsum("qhgk,khd->qhgd", p, v).reshape(q_len, NUM_HEADS, c.head_dim)
        out[start : start + q_len] = o.to(inp.q.dtype)
        start += q_len
    return out


# --------------------------------------------------------------------- backends
def native_tnd_sparse9(inp: Inputs) -> torch.Tensor:
    import torch_npu

    out = torch_npu.npu_fused_infer_attention_score(
        query=inp.q,
        key=inp.k_cache,
        value=inp.v_cache,
        atten_mask=inp.mask,
        block_table=inp.block_table,
        input_layout="TND",
        block_size=BLOCK_SIZE,
        actual_seq_lengths=inp.actual_q,
        actual_seq_lengths_kv=inp.actual_kv,
        num_key_value_heads=NUM_KV_HEADS,
        num_heads=NUM_HEADS,
        scale=inp.case.scale(),
        sparse_mode=9,
    )
    if isinstance(out, tuple):
        out = out[0]
    if inp.device.type == "npu":
        torch.npu.synchronize()
    return out


def _load_custom_module():
    """Package import; on a CPU-only host without vllm installed fall back to
    loading the kernel file by path so the contract path is still exercised."""
    if _REPO_ROOT.is_dir() and str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    try:
        return importlib.import_module(CUSTOM_MODULE)
    except ModuleNotFoundError as e:
        name = e.name or ""
        if name not in ("vllm", "vllm_ascend") and not name.startswith("vllm_ascend."):
            raise
        path = _REPO_ROOT.joinpath(*CUSTOM_MODULE.split(".")).with_suffix(".py")
        spec = importlib.util.spec_from_file_location(CUSTOM_MODULE, path)
        assert spec is not None and spec.loader is not None, path
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def custom_tnd_sparse9(inp: Inputs) -> torch.Tensor:
    mod = _load_custom_module()
    return mod.fused_infer_attention_tnd_sparse9(
        inp.q,
        inp.k_cache,
        inp.v_cache,
        inp.mask,
        inp.block_table,
        actual_seq_lengths_q=inp.actual_q,
        actual_seq_lengths_kv=inp.actual_kv,
        block_size=BLOCK_SIZE,
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        scale=inp.case.scale(),
    )


def run_backend(backend: str, inp: Inputs) -> tuple[torch.Tensor | None, Exception | None]:
    try:
        return {"reference": reference_tnd_sparse9, "native": native_tnd_sparse9, "custom": custom_tnd_sparse9}[
            backend
        ](inp), None
    except Exception as e:  # noqa: BLE001
        return None, e


def compare(out: torch.Tensor, ref: torch.Tensor, atol: float) -> tuple[bool, float, float]:
    if out.shape != ref.shape or out.dtype != ref.dtype:
        return False, float("inf"), float("inf")
    d = (out.float() - ref.float()).abs()
    return (not torch.isnan(d).any()) and d.max().item() <= atol, d.max().item(), d.pow(2).mean().sqrt().item()


# ------------------------------------------------------------------------ pytest
@pytest.fixture(scope="module")
def device() -> torch.device:
    return torch.device("npu" if npu_available() else "cpu")


@pytest.fixture(scope="module")
def dtype() -> torch.dtype:
    return torch.bfloat16 if npu_available() else torch.float32


@pytest.fixture(scope="module")
def atol() -> float:
    return 2e-2 if npu_available() else 1e-4


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_tree_mask_blocks_are_well_formed(case: Case):
    """Every row can attend at least itself + root; root row sees itself; polarity 1=masked."""
    vis = tree_visibility(case.q_lens[0], case.kind, torch.Generator().manual_seed(case.seed))
    m = tree_mask_block(case.q_lens[0], vis)
    assert m.dtype == torch.int8 and m.shape == (case.q_lens[0], case.q_lens[0])
    assert (m[1:, 0] == 0).all() and m[0, 0] == 0 and (m[0, 1:] == 1).all()
    assert ((m == 0) | (m == 1)).all()
    # chain == lower triangular, full == every draft row sees everything
    if case.kind == "chain":
        assert (m == (~torch.ones_like(m, dtype=torch.bool).tril()).to(torch.int8)).all()
    if case.kind == "full":
        assert (m[1:] == 0).all()


def _inputs(case: Case, device, dtype) -> Inputs:
    return Inputs(case, device, dtype)


def ancestor_oracle(inp: Inputs) -> torch.Tensor:
    """Independent oracle for arbitrary trees: per query row gather exactly the
    prefix, the root and its own ancestor chain (no masked softmax involved)."""
    c = inp.case
    group = NUM_HEADS // NUM_KV_HEADS
    out = torch.empty_like(inp.q)
    start = 0
    for r in range(c.batch):
        q_len, p_len = c.q_lens[r], c.prefix[r]
        kv_len = p_len + q_len
        k = gather_kv(inp.k_cache, inp.block_table[r], kv_len)
        v = gather_kv(inp.v_cache, inp.block_table[r], kv_len)
        q = inp.q[start : start + q_len].float().view(q_len, NUM_KV_HEADS, group, c.head_dim)
        for i in range(q_len):
            allowed = [0]  # root
            a = i - 1  # draft slot of row i (row 0 is the root itself)
            while a != -1:
                allowed.append(a + 1)
                a = inp.parents[r][a]
            if i == 0:
                allowed = [0]
            cols = torch.tensor(list(range(p_len)) + [p_len + j for j in allowed])
            s = torch.einsum("hgd,khd->hgk", q[i], k[cols]) * c.scale()
            p = torch.softmax(s, dim=-1)
            out[start + i] = torch.einsum("hgk,khd->hgd", p, v[cols]).reshape(NUM_HEADS, c.head_dim).to(inp.q.dtype)
        start += q_len
    return out


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_reference_matches_semantic_anchors(case: Case, device, dtype):
    """reference == its meaning: chain == causal, star/full == their explicit forms."""
    inp = _inputs(case, device, dtype)
    ref = reference_tnd_sparse9(inp)
    assert not torch.isnan(ref.float()).any()
    if case.kind == "random":
        ok, mx, _ = compare(ref, ancestor_oracle(inp), 1e-4 if device.type == "cpu" else 2e-2)
        assert ok, f"random tree must equal the gather-based ancestor oracle, max|diff|={mx}"
        return
    if case.kind == "chain":
        ok, mx, _ = compare(ref, causal_reference(inp), 1e-4 if device.type == "cpu" else 2e-2)
        assert ok, f"chain tree must equal causal attention, max|diff|={mx}"
    else:
        star_oracle = torch.empty_like(inp.q)
        c = case
        group = NUM_HEADS // NUM_KV_HEADS
        start = 0
        for r in range(c.batch):
            q_len, p_len = c.q_lens[r], c.prefix[r]
            kv_len = p_len + q_len
            k = gather_kv(inp.k_cache, inp.block_table[r], kv_len)
            v = gather_kv(inp.v_cache, inp.block_table[r], kv_len)
            q = inp.q[start : start + q_len].float().view(q_len, NUM_KV_HEADS, group, c.head_dim)
            allow = torch.zeros(q_len, kv_len, dtype=torch.bool)
            allow[:, :p_len] = True
            allow[:, p_len] = True  # root
            # the root row is the last committed token: it never sees a draft
            allow[1:, p_len + 1 :] = case.kind == "full"
            allow[torch.arange(1, q_len), p_len + torch.arange(1, q_len)] = True
            s = torch.einsum("qhgd,khd->qhgk", q, k) * c.scale()
            s = s.masked_fill(~allow[:, None, None, :], float("-inf"))
            p = torch.softmax(s, dim=-1)
            o = torch.einsum("qhgk,khd->qhgd", p, v).reshape(q_len, NUM_HEADS, c.head_dim)
            star_oracle[start : start + q_len] = o.to(inp.q.dtype)
            start += q_len
        ok, mx, _ = compare(ref, star_oracle, 1e-4 if device.type == "cpu" else 2e-2)
        assert ok, f"{case.kind} tree must equal its explicit form, max|diff|={mx}"


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
@pytest.mark.xfail(strict=False, reason="native FIA sparse9 on A3: shape gate (D=256/KVH=4) or kernel mis-read")
def test_native_matches_reference(case: Case, device, dtype, atol):
    if device.type != "npu":
        pytest.skip("native FIA needs an NPU")
    inp = _inputs(case, device, dtype)
    out, err = run_backend("native", inp)
    if err is not None:
        pytest.xfail(f"native FIA raised: {type(err).__name__}: {str(err)[:300]}")
    ref = reference_tnd_sparse9(inp)
    ok, mx, rms = compare(out, ref, atol)
    assert ok, f"native vs reference max|diff|={mx:.3e} rms={rms:.3e}"


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_custom_matches_reference(case: Case, device, dtype, atol):
    inp = _inputs(case, device, dtype)
    out, err = run_backend("custom", inp)
    if isinstance(err, ModuleNotFoundError):
        pytest.skip(f"{CUSTOM_MODULE} not present")
    if isinstance(err, NotImplementedError):
        pytest.skip(f"kernel not implemented yet: {err}")
    if err is not None:
        raise err
    ref = reference_tnd_sparse9(inp)
    ok, mx, rms = compare(out, ref, atol)
    assert ok, f"custom vs reference max|diff|={mx:.3e} rms={rms:.3e}"


# -------------------------------------------------------------------- standalone
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend", default=os.environ.get("FIA_BACKEND", "reference"))
    parser.add_argument("--case", default="", help="substring filter on case names")
    args = parser.parse_args(argv)
    backends = [b.strip() for b in args.backend.split(",") if b.strip()]
    dev = torch.device("npu" if npu_available() else "cpu")
    dt = torch.bfloat16 if dev.type == "npu" else torch.float32
    atol = 2e-2 if dev.type == "npu" else 1e-4
    print(f"## fia_tnd_sparse9 device={dev} dtype={dt} torch={torch.__version__} backends={backends}")
    if dev.type == "npu":
        import torch_npu

        print(
            f"## soc={torch.npu.get_soc_version()} torch_npu={getattr(torch_npu, '__version__', '?')} "
            f"H={NUM_HEADS} HKV={NUM_KV_HEADS} D={HEAD_DIM} block={BLOCK_SIZE} sparse_mode=9 layout=TND"
        )
    failures = 0
    for case in CASES:
        if args.case and args.case not in case.name:
            continue
        inp = Inputs(case, dev, dt)
        ref, rerr = run_backend("reference", inp)
        if rerr is not None:
            print(f"[{case.name}] reference FAILED :: {type(rerr).__name__}: {rerr}")
            failures += 1
            continue
        for backend in backends:
            if backend == "reference":
                print(f"[{case.name}] reference ok T={case.tokens} B={case.batch} D={case.head_dim} kind={case.kind}")
                continue
            if backend == "native" and dev.type != "npu":
                print(f"[{case.name}] native SKIP :: no NPU on this host")
                continue
            out, err = run_backend(backend, inp)
            if isinstance(err, NotImplementedError):
                print(f"[{case.name}] {backend} SKIP :: {err}")
                continue
            if isinstance(err, ModuleNotFoundError) and dev.type != "npu":
                print(f"[{case.name}] {backend} SKIP :: {err}")
                continue
            if err is not None:
                verdict = "REJECTED" if _GATE_RE.search(str(err)) else "ERROR"
                print(
                    f"[{case.name}] {backend} {verdict} :: {type(err).__name__}: "
                    f"{str(err).splitlines()[0][:220] if str(err) else err}"
                )
                if verdict == "ERROR":
                    failures += 1
                continue
            ok, mx, rms = compare(out, ref, atol)
            print(
                f"[{case.name}] {backend} {'PASS' if ok else 'MISMATCH'} max|out-ref|={mx:.3e} "
                f"rms={rms:.3e} out.shape={tuple(out.shape)} out.dtype={out.dtype}"
            )
            failures += 0 if ok else 1
    print(f"==== summary ==== failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

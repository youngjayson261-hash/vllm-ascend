# allocate_tree_prefixes

## Description

**Function.** The V2 tree runner calls `DeviceTreeBudget.reallocate_drafts` to
fit an ordered batch of draft trees into a preselected Packed FULL graph.
The host supplies the total graph capacity. The NPU computes the real request
boundaries for logits, FA3 and GDN before replay.

**Formula.** For each of the `R` requests, let `k[i]` be the number of valid,
scheduled draft nodes with cumulative log probability at least `log(tau)`.
The initial physical demand is `T = R + sum(max(1, k[i]))`. The graph holds
`S` rows including one root per request. Its draft capacity is `K = S - R`.

**Algorithm flow.**

1. Gather scores and valid lengths by persistent request slot. Count the
   threshold prefix in each row and compute `delta = S - T`.
2. For a deficit of graph space, remove the weakest selected suffixes first.
   Keep at least one physical draft slot per request. For spare space, extend
   prefixes with the strongest remaining candidates first. At equal scores,
   earlier batch rows and earlier nodes win. Zero delta keeps the initial
   prefixes. Invalid candidates rank last and can only occupy padding.
3. Prefix-sum the final physical widths including roots. Cap logical counts
   by the valid lengths on a fill and by the initial counts otherwise.
   On a fill, a reserved slot in a row with zero threshold hits can hold its
   first valid candidate. A row with no valid candidates always stays masked.

**Supported modes.** Synchronous single-DP tree decode with FA3, a positive
threshold, 32 draft slots per request and an explicit device capacity table.
The kernels use Ascend Triton. Hardware compatibility requires the single-card
checks below on each target. The allocator runs before FULL replay. Prefill
and mixed steps use their original scheduling layout.

## Parameters

The public wrapper lives in `worker/v2/spec_decode/tree/device_budget.py`.
The four Triton kernels live in `ops/triton/spec_decode/tree/allocate_tree_prefixes.py`.
Both paths are relative to `vllm_ascend/`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `max_num_reqs`, `budget` | Attribute | Request capacity `M` and draft budget 32 | int | Host scalars |
| `tau`, `device` | Attribute | Threshold in `(0, 1]` and target NPU | float, torch.device | Host scalars |
| `node_scores` | Input | Persistent cumulative log probabilities | float32 | ND [M, 32] |
| `req_states.tree_num_nodes` | Input | Valid candidate counts per persistent slot | int32 | ND [M] |
| `idx_mapping` | Input | Persistent slot for each live batch row | int32 | ND [R] |
| `num_tokens` | Input | Graph capacity `S` | int | Host scalar |
| `caps` | Optional input | Draft limits in batch order, default 32 per request | int | Host sequence [R] |
| `first_pass` | Workspace | The first R+2 entries hold threshold counts, T and delta | int32 | ND [M+2] |
| `cu_num_logits`, `offsets` | Output | Two references to the same exclusive starts with final sentinel S | int32 | ND [R+1] |
| `K` | Output | Physical draft capacity | int | Host scalar |
| `counts` | Output | Final logical draft counts in batch order | int32 | ND [R] |

## Constraints

- All tensors are contiguous on the same NPU. The caller supplies unique,
  in-range slot IDs and valid counts in `[0, 32]`. The first valid nodes
  must be in descending score order with each parent preceding its children.
  Keeping prefixes therefore preserves the ancestor chain.
- `1 <= R <= M <= 128`, `1 <= caps[i] <= 32` and
  `2R <= S <= R + sum(caps)`. For more than two requests each cap must be 32.
  Only real rows participate. The runner repeats the final offset for any
  empty graph slots and retains the original scheduler state reservation.
- `record` updates persistent score slots. Allocation overwrites its scratch
  space on the current stream. Consume it before the next call. The two
  returned boundary tensors alias. `mask_batch` replaces gathered counts and
  clears both axes of inactive nodes in the gathered visibility tensor in
  place. Passing `counts=None` applies just the threshold to the gathered copy.
- One or two rows use one specialized kernel per row count. For 3–128 rows
  the scan and prefix sum use a request block of 32, 64 or 128, selected
  by rounding the live row count up. Each prefix program emits at most 32
  offsets and includes all previous tiles. One balancing program runs per
  request. Budget is constant. The runtime row count on the latter path, draft
  capacity, cap values and log threshold use specialization controls. Pointer
  alignment, dtypes, backend and compiler options can still affect caching.
  No dedicated warmup is registered.

## Origin and Differences

This is an Ascend-specific tree allocator. It replaces per-step host width
readback with device-side thresholding and adjustment to a known graph size.
It can add or drop nodes relative to threshold-only verification. A CPU
placeholder layout is sufficient for dispatch. All row-sensitive verification
and sampling must use the actual device boundaries.

## Test Cases

A serial CPU reference adjusts one legal prefix at a time. The test requires
exact integers and masks, including tied scores, unequal caps, empty rows,
reordered slots, insufficient candidates and the minimum and maximum graph
capacities. Representative live shapes include `(R,S)=(8,80), (16,152), (23,218)`.
Run on a single Ascend NPU from the repository root.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_allocate_tree_prefixes.py
```

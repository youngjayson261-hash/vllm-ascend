# Tree causal convolution for global Ragged graphs

## Description

GDN verifies sibling branches with separate causal windows. One Triton program
owns one request and one channel tile. It stages the committed history before
overwriting any source column, gathers the ancestors of each token and writes
its activation for use by the next step. The convolution accumulates in FP32
in tap order and optionally adds bias and applies SiLU.

## Parameters

| Argument | Shape and role |
| --- | --- |
| `x`, output | Packed activations and results of shape `[tokens, dim]`. |
| `weight`, `bias` | Depthwise weights `[dim, width]` and optional bias `[dim]`. |
| `conv_state` | Updated in place. Each page stores history and node columns, with either channels or columns first. |
| `cache_indices` | Contiguous 2D packed page table. The first token of each active request identifies its page. |
| `query_start_loc` | Contiguous cumulative token offsets of length `rows + 1`. Equal adjacent offsets denote an empty slot. |
| `window_rows` | Contiguous INT32 tap indices `[tokens, width]` into committed history followed by packed activations. |
| `prefix_src` | Contiguous INT32 state column indices `[rows, width - 1]` for the committed history. |
| `activation`, `use_global_tree_conv` | Enable SiLU and opt in to the global graph kernel, respectively. |

## Constraints

The global path uses width 4 and matching BF16, FP16 or FP32 input and state
tensors. Offsets start at zero, are nondecreasing and end within the token
capacity. Each active row fits its reserved node columns and owns a distinct
page. Padding outputs are undefined. Empty slots leave state untouched.

## Origin and differences

The reference is the fixed-loop Tree convolution in the same module. Only
global pure tree decode with fewer token rows than the rectangular capacity
uses the new kernel. It skips empty slots and bounds the node loop using
device offsets. The graph shape stays fixed. Capture provides the initial
compilation for each selected variant. There is no additional warmup option.

## Test cases

Run the following on an Ascend worker. The test checks kernel selection,
valid BF16 outputs and all state pages against the original kernel with zero
tolerance, including repeated offsets, a full row, and rectangular batches.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_tree_conv.py
```

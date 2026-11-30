import runpy
import sys

sys.path.insert(0, "/workspace/vllm-core-chen-main")
from vllm.config.speculative import SpeculativeConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.spec_decode.metrics import SpecDecodingStats

if not hasattr(SpeculativeConfig, "prefill_context_kv_only"):
    SpeculativeConfig.prefill_context_kv_only = False
if not hasattr(SpeculativeConfig, "draft_decode_context_parallel_size"):
    SpeculativeConfig.draft_decode_context_parallel_size = None


def _compat_observe_draft(self, num_draft_tokens: int, num_accepted_tokens: int):
    # The chen-main metrics class assumes a linear draft of
    # num_speculative_tokens. MegaTree reports the whole tree width.
    # Profiling only needs the compute path, so grow the optional
    # per-position counters instead of failing on list bounds.
    num_draft_tokens = max(0, int(num_draft_tokens))
    num_accepted_tokens = max(0, int(num_accepted_tokens))
    while len(self.num_accepted_tokens_per_pos) < num_accepted_tokens:
        self.num_accepted_tokens_per_pos.append(0)
    while len(self.num_draft_tokens_per_pos) < num_draft_tokens:
        self.num_draft_tokens_per_pos.append(0)
    self.num_drafts += 1
    self.num_draft_tokens += num_draft_tokens
    self.num_accepted_tokens += num_accepted_tokens
    for i in range(num_accepted_tokens):
        self.num_accepted_tokens_per_pos[i] += 1
    for i in range(num_draft_tokens):
        self.num_draft_tokens_per_pos[i] += 1


SpecDecodingStats.observe_draft = _compat_observe_draft

_orig_create_engine_config = EngineArgs.create_engine_config

def _compat_create_engine_config(self, usage_context=None, headless=False):
    tree = self.additional_config.pop("tree_spec_config", None)
    try:
        cfg = _orig_create_engine_config(self, usage_context, headless)
    finally:
        if tree is not None:
            self.additional_config["tree_spec_config"] = tree
            cfg.additional_config["tree_spec_config"] = tree
    return cfg

EngineArgs.create_engine_config = _compat_create_engine_config

sys.argv = ["run_case.py", "launch.json"]
runpy.run_path("run_case.py", run_name="__main__")

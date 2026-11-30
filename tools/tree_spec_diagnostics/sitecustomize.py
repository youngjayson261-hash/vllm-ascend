import os as _dv_os

if _dv_os.environ.get("DV_TIMING") == "1":
    try:
        import dv_timing  # noqa: F401
    except Exception as _dv_e:  # never break interpreter startup
        import sys as _dv_sys

        _dv_sys.stderr.write("[dv-timing] load failed: %r\n" % (_dv_e,))
        _dv_sys.stderr.flush()

if _dv_os.environ.get("DV_DUMP"):
    # Dump (tree, acceptance) pairs of every step for the offline pruning
    # analysis; DV_DUMP_NOOP_PRUNE=0 observes the real pruned run instead.
    try:
        import dv_dump  # noqa: F401
    except Exception as _dv_e:  # never break interpreter startup
        import sys as _dv_sys

        _dv_sys.stderr.write("[dv-dump] load failed: %r\n" % (_dv_e,))
        _dv_sys.stderr.flush()

try:
    from vllm.config.speculative import SpeculativeConfig
    if not hasattr(SpeculativeConfig, "prefill_context_kv_only"):
        SpeculativeConfig.prefill_context_kv_only = False
    if not hasattr(SpeculativeConfig, "draft_decode_context_parallel_size"):
        SpeculativeConfig.draft_decode_context_parallel_size = None
except Exception:
    pass

try:
    from vllm.v1.spec_decode.metrics import SpecDecodingStats

    def _compat_observe_draft(self, num_draft_tokens: int, num_accepted_tokens: int):
        # chen-main assumes linear speculative decoding; MegaTree reports the
        # full tree width. Profiling only needs the compute path, so extend
        # the optional per-position counters rather than fail on bounds.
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
except Exception:
    pass

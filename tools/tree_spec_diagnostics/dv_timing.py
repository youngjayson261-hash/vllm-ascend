"""Observational CPU-side timing spans for the dynamic-verification tree runner.

Loaded by diagnostics/sitecustomize.py when DV_TIMING=1. Installs a meta-path
finder that patches a fixed list of target modules right after each one is
imported; it never imports vllm itself, so it can never pick up the stock core.
A "step" spans the main (target) NPUModelRunner.execute_model entry to the core
GPUModelRunner.sample_tokens exit. Every span is wall-clock (perf_counter) on
the calling thread, aggregated per step and bucketed by the dispatch
descriptor "<cg_mode>:<num_tokens>". Every DV_TIMING_EVERY steps the per-bucket
means are printed with the "[dv-timing]" prefix. Control flow is never changed;
exceptions propagate unchanged. Draft-runner work is prefixed with "draft.".
"""
import atexit
import collections
import functools
import importlib.util
import os
import sys
import threading
import time

_EVERY = int(os.environ.get("DV_TIMING_EVERY", "50"))
_SYNC = os.environ.get("DV_TIMING_SYNC") == "1"
_OUT = os.environ.get("DV_TIMING_OUT", "")
_TAG = os.environ.get("DV_TIMING_TAG") or str(os.getpid())
_PREFIX = "[dv-timing]"

_tls = threading.local()
_torch = None


def _stack():
    s = getattr(_tls, "stack", None)
    if s is None:
        s = []
        _tls.stack = s
    return s


def _sync():
    global _torch
    if _torch is None:
        import torch

        _torch = torch
    _torch.npu.synchronize()


# --- step bookkeeping -------------------------------------------------------
_cur = None            # current step or None
_main_runner = None    # first NPUModelRunner that ran execute_model
_nested = 0            # depth inside draft-runner execute_model calls
_n_steps = 0
_pending = []          # finished steps not yet reported
_gap_prev = None
_gap_sum = 0.0
_gap_n = 0
_print_lock = threading.Lock()


class _Step:
    __slots__ = ("t0", "t1", "bucket", "spans", "parents", "order", "extra")

    def __init__(self):
        self.t0 = time.perf_counter()
        self.t1 = None
        self.bucket = "nodispatch"
        self.spans = {}      # name -> [total_s, count]
        self.parents = {}    # name -> parent name
        self.order = []      # first-seen order
        self.extra = {}      # scalar extras

    def add(self, name, dt, parent):
        e = self.spans.get(name)
        if e is None:
            e = self.spans[name] = [0.0, 0]
            self.parents[name] = parent
            self.order.append(name)
        e[0] += dt
        e[1] += 1


def _enter(name):
    st = _stack()
    if _nested > 0 and name != "nested_exec":
        name = "draft." + name
    if _SYNC:
        _sync()
    sp = (name, time.perf_counter(), st[-1][0] if st else None)
    st.append(sp)
    return sp


def _leave(sp):
    st = _stack()
    while st:
        if st.pop() is sp:
            break
    if _SYNC:
        _sync()
    dt = time.perf_counter() - sp[1]
    if _cur is not None:
        _cur.add(sp[0], dt, sp[2])


def _begin_step():
    global _cur, _gap_prev, _gap_sum, _gap_n
    now = time.perf_counter()
    if _gap_prev is not None:
        _gap_sum += now - _gap_prev
        _gap_n += 1
    _cur = _Step()
    _cur.t0 = now
    return _cur


def _end_step():
    global _cur, _gap_prev, _n_steps
    st = _cur
    if st is None:
        return
    st.t1 = time.perf_counter()
    _gap_prev = st.t1
    _cur = None
    _n_steps += 1
    _pending.append(st)
    if _n_steps % _EVERY == 0 or _n_steps in (5, 10, 20):
        _report()


def _emit(text):
    with _print_lock:
        print(text, flush=True)
        if _OUT:
            try:
                with open(_OUT, "a", encoding="utf-8") as f:
                    f.write(text + "\n")
            except Exception:
                pass


def _fmt_extra(steps):
    keys = []
    for st in steps:
        for k in st.extra:
            if k not in keys:
                keys.append(k)
    out = []
    for k in keys:
        vals = [st.extra[k] for st in steps if k in st.extra]
        if not vals:
            continue
        if k.startswith("n_"):
            out.append(f"{k}={sum(vals)}/{len(vals)}")
        elif all(isinstance(v, (int, float)) for v in vals):
            out.append(f"{k}={sum(vals) / len(vals):.2f}")
        else:
            uniq = list(dict.fromkeys(map(str, vals)))
            out.append(f"{k}={uniq[0]}" if len(uniq) == 1 else f"{k}~{uniq[0]}..{uniq[-1]}")
    return " ".join(out)


def _report():
    global _gap_sum, _gap_n
    by_bucket = collections.OrderedDict()
    for st in _pending:
        by_bucket.setdefault(st.bucket, []).append(st)
    reported = len(_pending)
    _pending.clear()
    gap_ms = (_gap_sum / _gap_n * 1e3) if _gap_n else 0.0
    gap_n = _gap_n
    _gap_sum = 0.0
    _gap_n = 0
    lines = [
        f"{_PREFIX} tag={_TAG} steps_total={_n_steps} reported={reported} "
        f"gap_ms avg={gap_ms:.1f} (n={gap_n})"
    ]
    for bucket, steps in by_bucket.items():
        n = len(steps)
        tot = [(st.t1 - st.t0) * 1e3 for st in steps]
        lines.append(
            f"{_PREFIX} bucket={bucket} steps={n} step_ms avg={sum(tot) / n:.1f} "
            f"min={min(tot):.1f} max={max(tot):.1f} {_fmt_extra(steps)}"
        )
        order, seen, parents = [], set(), {}
        for st in steps:
            for nm in st.order:
                if nm not in seen:
                    seen.add(nm)
                    order.append(nm)
            for nm, p in st.parents.items():
                parents.setdefault(nm, p)

        def depth(nm):
            d, p, guard = 0, parents.get(nm), 0
            while p is not None and p in parents and guard < 24:
                d += 1
                p = parents[p]
                guard += 1
            return d

        for nm in order:
            s = c = 0
            for st in steps:
                e = st.spans.get(nm)
                if e is not None:
                    s += e[0]
                    c += e[1]
            lines.append(
                f"{'  ' * (depth(nm) + 1)}{nm:<30s} {s / n * 1e3:8.2f} ms/step  calls/step={c / n:.1f}"
            )
    _emit("\n".join(lines))


# --- callbacks --------------------------------------------------------------
def _cb_dispatch(r, a, kw):
    if _cur is not None and _nested == 0:
        try:
            _cur.bucket = f"{r.cg_mode.name}:{r.num_tokens}"
            _cur.extra["uniform"] = r.uniform_token_count
        except Exception:
            pass


def _cb_narrow(r, a, kw):
    if _cur is not None:
        try:
            so = a[1]
            _cur.extra["n_sched0"] = int(so.total_num_scheduled_tokens)
            _cur.extra["n_after"] = int(r.total_num_scheduled_tokens)
            _cur.extra["n_reqs"] = int(len(r.num_scheduled_tokens))
        except Exception:
            pass


def _cb_take(r, a, kw):
    if _cur is not None:
        _cur.extra["n_take"] = _cur.extra.get("n_take", 0) + (len(r) if r else 0)
        _cur.extra["n_take_calls"] = _cur.extra.get("n_take_calls", 0) + 1


def _cb_eligible(r, a, kw):
    if _cur is not None:
        _cur.extra["n_elig_calls"] = _cur.extra.get("n_elig_calls", 0) + 1
        _cur.extra["n_elig_true"] = _cur.extra.get("n_elig_true", 0) + (1 if r else 0)


def _cb_select(r, a, kw):
    if _cur is not None:
        try:
            _cur.extra["n_full_row"] = _cur.extra.get("n_full_row", 0) + (1 if a[2] else 0)
        except Exception:
            pass


def _cb_select_before(a, kw):
    # ``select_full_tree_inputs(self, active, pools)`` drops the warm descriptor
    # whenever ``active`` differs from the bound layout; count those flips and
    # tag the builder so a later build can attribute its cold start.
    if _cur is not None:
        try:
            if a[1] != getattr(a[0], "_using_full_tree_inputs", None):
                _cur.extra["n_select_flip"] = _cur.extra.get("n_select_flip", 0) + 1
                a[0]._dv_reset_by = "select"
        except Exception:
            pass


def _arg(a, kw, pos, name, default=None):
    return kw[name] if name in kw else (a[pos] if len(a) > pos else default)


def _cb_host_build_before(a, kw):
    # State of the host builder at the door of ``build``: the refresh test and
    # the reset of a stale descriptor both happen inside, so this is the only
    # point where "was warm for another width / request / shape" is visible.
    if _cur is None:
        return
    try:
        b = a[0]
        tree = _arg(a, kw, 11, "shared_gdn_tree")
        pre = {
            "tree": tree is not None,
            "warm": getattr(b, "_full_tree_metadata", None) is not None,
            "sw": getattr(b, "_full_tree_width", None),
            "sreq": getattr(b, "_full_tree_request_id", None),
            "rebinds": int(getattr(b, "full_tree_width_rebinds", 0) or 0),
            "reset": getattr(b, "_dv_reset_by", None) or "init",
            "complete": None,
            "fails": "",
        }
        b._dv_pre = pre
        if tree is None:
            _cur.extra["n_gb_notree"] = _cur.extra.get("n_gb_notree", 0) + 1
            if pre["warm"]:
                b._dv_reset_by = "notree"
    except Exception:
        pass


def _reuse_fails(b, common, tree, nacc, dw, nar) -> str:
    """Names of the ``_can_reuse_full_tree_metadata`` conditions that fail."""
    import numpy as np

    cfg = getattr(b, "vllm_config", None)
    checks = [
        ("fullgraph", bool(getattr(b, "use_full_cuda_graph", False))),
        ("spec", bool(getattr(b, "use_spec_decode", False))),
        ("pp", getattr(getattr(cfg, "parallel_config", None), "pipeline_parallel_size", 1) == 1),
        (
            "reqid",
            (not getattr(getattr(cfg, "scheduler_config", None), "async_scheduling", False))
            or tree.request_id is not None,
        ),
        ("adaptive", not getattr(getattr(b, "speculative_config", None), "enable_adaptive_verification", False)),
        ("capture", not getattr(common, "for_cudagraph_capture", False)),
        ("pcp", getattr(common, "pcp_context", None) is None),
        ("slots", getattr(b, "spec_tree_slots", None) == tree.slots),
        ("convw", getattr(b, "spec_conv_width", None) == tree.conv_width),
        ("width", 1 < tree.width <= tree.slots),
        ("reqs", nar == common.num_reqs == tree.rows),
        ("tokens", common.num_actual_tokens == tree.rows * tree.width),
        ("maxq", common.max_query_len == tree.width),
        ("qsl", tuple(common.query_start_loc_cpu.shape) == (tree.rows + 1,)),
    ]
    try:
        qsl = common.query_start_loc_cpu.numpy()
        checks.append(("qsl0", bool(qsl[0] == 0)))
        checks.append(("qslw", bool((np.diff(qsl) == tree.width).all())))
    except Exception:
        checks.append(("qsl_np", False))
    checks.append(("dw", dw is not None and dw.device.type == "cpu" and dw.shape == (tree.rows,)))
    try:
        checks.append(("dwv", dw is not None and bool((dw.numpy() == tree.width - 1).all())))
    except Exception:
        checks.append(("dwv", False))
    checks.append(("nacc", nacc is not None and nacc.shape == (tree.rows,)))
    checks.append(("bt", common.block_table_tensor.shape[0] == common.seq_lens.shape[0] == tree.rows))
    return ",".join(name for name, ok in checks if not ok)


def _cb_reuse(r, a, kw):
    if _cur is not None:
        try:
            pre = getattr(a[0], "_dv_pre", None)
            if pre is not None:
                pre["complete"] = bool(r)
                if not r:
                    pre["fails"] = _reuse_fails(a[0], a[1], a[2], a[3], a[4], a[5])
        except Exception:
            pass


def _cb_host_build_after(r, a, kw):
    # Why this build took the from-scratch path (or refreshed), attributed to
    # the event that left the descriptor cold when that is the cause.
    if _cur is None:
        return
    try:
        b = a[0]
        pre = getattr(b, "_dv_pre", None)
        if pre is None or not pre["tree"]:
            return
        tree = _arg(a, kw, 11, "shared_gdn_tree")
        # A warm descriptor of another gear width was taken: only the shared
        # per-row lengths were rewritten, no from-scratch build ran.
        reb = int(getattr(b, "full_tree_width_rebinds", 0) or 0) - int(pre.get("rebinds", 0) or 0)
        if reb > 0:
            reason = "rebind"
        elif not pre["warm"]:
            reason = "nowarm_from_" + str(pre["reset"])
        elif not pre["complete"]:
            reason = "incomplete_" + (pre["fails"] or "unknown")
        elif pre["sw"] != tree.width:
            reason = f"width{pre['sw']}to{tree.width}"
        elif pre["sreq"] != tree.request_id:
            reason = "req"
        else:
            reason = "refresh"
        key = "n_gb_" + reason.replace(",", "+")
        _cur.extra[key] = _cur.extra.get(key, 0) + 1
        if reason == "refresh":
            b._dv_reset_by = None
        elif getattr(b, "_full_tree_metadata", None) is None:
            # The from-scratch build did not leave a warm descriptor behind.
            b._dv_reset_by = "nocache_" + reason
        else:
            b._dv_reset_by = None
    except Exception:
        pass


def _cb_generic_before(a, kw):
    # State of the builder right before the parent (from-scratch) build runs:
    # why the cheap refresh was not taken, and which width it was warm for.
    if _cur is None:
        return
    try:
        b = a[0]
        tree = kw.get("shared_gdn_tree", a[11] if len(a) > 11 else None)
        if tree is None:
            _cur.extra["gen_notree"] = _cur.extra.get("gen_notree", 0) + 1
            return
        # ``build`` drops a stale descriptor before calling the parent, so read
        # the state captured at the door of the host build.
        pre = getattr(b, "_dv_pre", None)
        warm = pre["warm"] if pre else getattr(b, "_full_tree_metadata", None) is not None
        sw = pre["sw"] if pre else getattr(b, "_full_tree_width", None)
        sreq = pre["sreq"] if pre else getattr(b, "_full_tree_request_id", None)
        if not warm:
            reason = "nowarm"
        elif sw != tree.width:
            reason = "width"
        elif sreq != tree.request_id:
            reason = "req"
        else:
            reason = "incomplete"
        key = "gen_" + reason
        _cur.extra[key] = _cur.extra.get(key, 0) + 1
        key = f"genw_{sw}>{tree.width}"
        _cur.extra[key] = _cur.extra.get(key, 0) + 1
        _cur.extra["gen_tokens"] = _cur.extra.get("gen_tokens", 0) + int(getattr(a[2], "num_actual_tokens", -1))
    except Exception:
        pass


def _cb_refresh_group(r, a, kw):
    if _cur is not None:
        hit = r is not None
        _cur.extra["n_refresh_group"] = _cur.extra.get("n_refresh_group", 0) + (1 if hit else 0)
        if not hit:
            _cur.extra["n_refresh_group_miss"] = _cur.extra.get("n_refresh_group_miss", 0) + 1


# --- wrapping ---------------------------------------------------------------
def _wrap(fn, name, after=None, before=None):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        sp = _enter(name)
        if before is not None:
            try:
                before(a, kw)
            except Exception:
                pass
        try:
            r = fn(*a, **kw)
        finally:
            _leave(sp)
        if after is not None:
            try:
                after(r, a, kw)
            except Exception:
                pass
        return r

    wrapper._dv_timing_name = name
    wrapper._dv_timing_orig = fn
    return wrapper


def _patch_method(cls, attr, name, after=None, static=False, before=None):
    fn = getattr(cls, attr, None)
    if fn is None or getattr(fn, "_dv_timing_name", None) is not None:
        return False
    wrapped = _wrap(fn, name, after=after, before=before)
    setattr(cls, attr, staticmethod(wrapped) if static else wrapped)
    return True


def _patch_quiet(cls, attr, after=None, before=None):
    """Wrap a method with hooks only (no timing span, no output)."""
    fn = getattr(cls, attr, None)
    if fn is None or getattr(fn, "_dv_timing_name", None) is not None:
        return False

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        if before is not None:
            try:
                before(a, kw)
            except Exception:
                pass
        r = fn(*a, **kw)
        if after is not None:
            try:
                after(r, a, kw)
            except Exception:
                pass
        return r

    wrapper._dv_timing_name = attr + ".quiet"
    setattr(cls, attr, wrapper)
    return True


def _patch_module_attr(mod, attr, name, after=None, before=None):
    fn = getattr(mod, attr, None)
    if fn is None or getattr(fn, "_dv_timing_name", None) is not None:
        return False
    setattr(mod, attr, _wrap(fn, name, after=after, before=before))
    return True


def _wrap_execute_model(fn):
    @functools.wraps(fn)
    def wrapper(self, scheduler_output, *a, **kw):
        global _main_runner, _nested
        if _main_runner is None and type(self).__name__ == "NPUModelRunner":
            _main_runner = self
            _emit(f"{_PREFIX} tag={_TAG} main_runner={id(self) & 0xFFFFFFF:x} pid={os.getpid()}")
        if self is _main_runner:
            dummy = bool(kw.get("dummy_run", a[1] if len(a) > 1 else False))
            is_profile = bool(kw.get("is_profile", a[3] if len(a) > 3 else False))
            real = not dummy and not is_profile
            st = _begin_step() if real else None
            if real:
                try:
                    st.extra["n_sched0"] = int(scheduler_output.total_num_scheduled_tokens)
                except Exception:
                    pass
            sp = _enter("execute_model")
            try:
                return fn(self, scheduler_output, *a, **kw)
            finally:
                _leave(sp)
                if real and _cur is st:
                    _end_step()
        _nested += 1
        sp = _enter("nested_exec")
        try:
            return fn(self, scheduler_output, *a, **kw)
        finally:
            _leave(sp)
            _nested -= 1

    wrapper._dv_timing_name = "execute_model"
    wrapper._dv_timing_orig = fn
    return wrapper


def _wrap_sample_tokens(fn):
    @functools.wraps(fn)
    def wrapper(self, *a, **kw):
        sp = _enter("sample_tokens")
        try:
            r = fn(self, *a, **kw)
        finally:
            _leave(sp)
            if _cur is not None and _nested == 0 and self is _main_runner:
                _end_step()
        return r

    wrapper._dv_timing_name = "sample_tokens"
    wrapper._dv_timing_orig = fn
    return wrapper


# --- per-module patches -----------------------------------------------------
def _p_core_model_runner(m):
    _patch_method(m.GPUModelRunner, "prepare_inputs", "prepare_inputs")
    # The step prologue: pre-run ahead of the width read-back when tau gears are on.
    _patch_method(m.GPUModelRunner, "add_requests", "prologue.add_requests")
    _patch_method(m.GPUModelRunner, "update_requests", "prologue.update_requests")
    _patch_method(m.GPUModelRunner, "finish_requests", "prologue.finish_requests")
    if getattr(m.GPUModelRunner.sample_tokens, "_dv_timing_name", None) is None:
        m.GPUModelRunner.sample_tokens = _wrap_sample_tokens(m.GPUModelRunner.sample_tokens)
    _patch_module_attr(m, "dispatch_cg_and_sync_dp", "dispatch", after=_cb_dispatch)


def _p_core_cudagraph(m):
    _patch_method(m.ModelCudaGraphManager, "run_fullgraph", "graph_replay_core")


def _p_npu_model_runner(m):
    if getattr(m.NPUModelRunner.execute_model, "_dv_timing_name", None) is None:
        m.NPUModelRunner.execute_model = _wrap_execute_model(m.NPUModelRunner.execute_model)
    _patch_method(m.NPUModelRunner, "_narrow_to_admitted_width", "narrow", after=_cb_narrow)
    _patch_method(m.NPUModelRunner, "_prepare_inputs_impl", "prepare_inputs_impl")
    _patch_method(m.NPUModelRunner, "prepare_attn", "prepare_attn")
    _patch_method(m.NPUModelRunner, "_prepare_attn_impl", "prepare_attn_impl")
    _patch_method(m.NPUModelRunner, "gather_batch_req_state", "gather")
    # Capacity pre-run (tau gears): prologue + capacity inputs before the
    # read-back, narrow inputs derived from them after it.
    _patch_method(m.NPUModelRunner, "_run_request_prologue", "prerun_prologue")
    _patch_method(m.NPUModelRunner, "_prerun_capacity", "prerun_capacity")
    _patch_method(m.NPUModelRunner, "_prerun_narrow", "prerun_narrow")
    _patch_method(m.NPUModelRunner, "_derive_narrowed_inputs", "prerun_derive")
    _patch_method(m.NPUModelRunner, "_verify_prerun", "prerun_verify")
    # Speculative preparation for the predicted width while k is in flight.
    _patch_method(m.NPUModelRunner, "_maybe_speculate", "prerun_speculate")
    _patch_method(m.NPUModelRunner, "_prerun_state", "prerun_state")
    _patch_method(m.NPUModelRunner, "postprocess_sampled", "postprocess_sampled")
    _patch_method(m.NPUModelRunner, "postprocess_num_computed_tokens", "postprocess_num_computed")


def _p_tree_mamba(m):
    c = m.AscendTreeMambaHybridModelState
    _patch_method(c, "prepare_attn", "state.prepare_attn")
    _patch_method(c, "_build_tree_attention_metadata", "tree_meta")
    _patch_method(c, "_select_gdn_tree_graph_inputs", "select_gdn_inputs", after=_cb_select)
    _patch_method(c, "_prepare_shared_gdn_tree", "shared_gdn")
    _patch_method(c, "postprocess_state", "state.postprocess_state")
    _patch_module_attr(m, "build_attn_metadata", "build_attn_metadata")


def _cb_generic(r, a, kw):
    if _cur is not None:
        _cur.extra["n_gdn_generic"] = _cur.extra.get("n_gdn_generic", 0) + 1


def _cb_refresh_full(r, a, kw):
    if _cur is not None:
        _cur.extra["n_gdn_refresh"] = _cur.extra.get("n_gdn_refresh", 0) + 1


def _cb_page_batch(r, a, kw):
    if _cur is not None:
        _cur.extra["n_page_batch"] = _cur.extra.get("n_page_batch", 0) + (1 if r else 0)


def _p_gdn_builder(m):
    _patch_method(m.AscendGDNHostMetadataBuilder, "build", "gdn_build", before=_cb_host_build_before, after=_cb_host_build_after)
    _patch_quiet(m.AscendGDNHostMetadataBuilder, "_can_reuse_full_tree_metadata", after=_cb_reuse)
    _patch_method(m.AscendGDNHostMetadataBuilder, "try_refresh_tree_group", "gdn_refresh", after=_cb_refresh_group)
    _patch_method(m.AscendGDNHostMetadataBuilder, "select_full_tree_inputs", "gdn_select_inputs", before=_cb_select_before)
    # Fine-grained tree-row metadata: the parent build is the generic
    # from-scratch path; the refresh path rewrites the cached descriptor.
    # The before hook records why the generic path was entered.
    _patch_method(
        m.AscendGDNAttentionMetadataBuilder,
        "build",
        "gdn_build_generic",
        after=_cb_generic,
        before=_cb_generic_before,
    )
    _patch_method(
        m.AscendGDNHostMetadataBuilder,
        "_refresh_full_tree_metadata",
        "gdn_refresh_full",
        after=_cb_refresh_full,
    )
    _patch_method(m.AscendGDNHostMetadataBuilder, "_finalize_metadata", "gdn_finalize")
    _patch_method(m.AscendGDNHostMetadataBuilder, "_prepare_conv_indices", "prep_conv_idx", static=True)
    _patch_module_attr(m, "mamba_get_block_table_tensor", "mamba_block_table")


def _p_tree_pages(m):
    _patch_method(m.GDNTreePageBatch, "add", "page_add", after=_cb_page_batch)
    _patch_method(m.GDNTreePageBatch, "finish", "page_finish")
    _patch_method(m.GDNTreePagePointers, "refresh", "page_refresh")


def _p_tree_topology(m):
    _patch_module_attr(m, "build_gdn_tree_state_and_conv_indices", "topo_fused_kernel")


def _p_shared_metadata(m):
    _patch_method(m.SharedGDNTreeMetadata, "create", "shared_create")
    _patch_method(m.SharedGDNTreeMetadata, "bind_init_state_indices", "bind_init_state")
    _patch_method(m.SharedGDNTreeMetadata, "bind_plan", "bind_plan")
    # Names imported into this module by the chain (non-fused) topology path.
    _patch_module_attr(m, "compute_tree_conv_rows", "topo_conv_rows")
    _patch_module_attr(m, "compute_tree_prefix_source", "topo_prefix_src")


def _p_aclgraph(m):
    _patch_method(m.ModelAclGraphManager, "run_fullgraph", "run_fullgraph")
    _patch_method(m.ModelAclGraphManager, "_graph_relay", "graph_relay")
    _patch_method(m.ModelAclGraphManager, "_updatable_graph_replay", "updatable_replay")
    _patch_module_attr(m, "update_full_graph_params", "update_params")


def _p_speculator(m):
    _patch_method(m.AscendDFlash2TreeSpeculator, "propose", "propose")
    _patch_method(m.AscendDFlash2TreeSpeculator, "_build_or_replay_tree", "build_or_replay_tree")
    _patch_method(m.AscendDFlash2TreeSpeculator, "_view_tree_layout", "view_tree_layout")


def _p_rejection(m):
    _patch_method(m.TreeRejectionSampler, "__call__", "rejection")


def _p_query_graph(m):
    _patch_method(m.QwenTreeQueryGraphs, "eligible", "query_eligible", after=_cb_eligible)


def _p_commit(m):
    _patch_method(m.TreeCommitCoordinator, "commit", "tree_commit")


def _p_admitted(m):
    _patch_method(m.AdmittedCountReadback, "take", "readback_take", after=_cb_take)


_TARGETS = {
    "vllm.v1.worker.gpu.model_runner": _p_core_model_runner,
    "vllm.v1.worker.gpu.cudagraph_utils": _p_core_cudagraph,
    "vllm_ascend.worker.v2.model_runner": _p_npu_model_runner,
    "vllm_ascend.worker.v2.model_states.tree_mamba_hybrid": _p_tree_mamba,
    "vllm_ascend.ops.gdn_attn_builder": _p_gdn_builder,
    "vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_pages": _p_tree_pages,
    "vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_topology": _p_tree_topology,
    "vllm_ascend.worker.v2.spec_decode.tree.shared_metadata": _p_shared_metadata,
    "vllm_ascend.worker.v2.aclgraph_utils": _p_aclgraph,
    "vllm_ascend.worker.v2.spec_decode.tree.speculator": _p_speculator,
    "vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler": _p_rejection,
    "vllm_ascend.worker.v2.spec_decode.tree.qwen_query_graph": _p_query_graph,
    "vllm_ascend.worker.v2.spec_decode.tree.commit": _p_commit,
    "vllm_ascend.worker.v2.spec_decode.tree.admitted_width": _p_admitted,
}


# --- import hook ------------------------------------------------------------
class _Loader:
    def __init__(self, inner, fullname):
        self._inner = inner
        self._fullname = fullname

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        fn = _TARGETS.get(self._fullname)
        try:
            fn(module)
            _emit(f"{_PREFIX} patched {self._fullname}")
        except Exception as e:  # never break the import
            _emit(f"{_PREFIX} patch {self._fullname} FAILED: {e!r}")

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _Finder:
    def find_spec(self, fullname, path=None, target=None):
        fn = _TARGETS.get(fullname)
        if fn is None:
            return None
        if fullname in sys.modules:
            try:
                fn(sys.modules[fullname])
                _emit(f"{_PREFIX} patched (already loaded) {fullname}")
            except Exception as e:
                _emit(f"{_PREFIX} patch {fullname} FAILED: {e!r}")
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:
            spec = None
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader, fullname)
        return spec


def _final():
    if _pending:
        _report()


def install():
    for name, fn in _TARGETS.items():
        if name in sys.modules:
            try:
                fn(sys.modules[name])
                _emit(f"{_PREFIX} patched (preloaded) {name}")
            except Exception as e:
                _emit(f"{_PREFIX} patch {name} FAILED: {e!r}")
    sys.meta_path.insert(0, _Finder())
    atexit.register(_final)
    _emit(f"{_PREFIX} installed tag={_TAG} every={_EVERY} sync={_SYNC} pid={os.getpid()}")


install()
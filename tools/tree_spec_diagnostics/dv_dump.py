"""Dump (draft tree, acceptance) pairs for the offline pruning analysis.

Loaded by diagnostics/sitecustomize.py when ``DV_DUMP=<prefix>`` is set. Uses
the same import-hook frame as dv_timing.py (never imports vllm itself). The
speculator module's ``apply_confidence_prune`` is replaced by a no-op so the
run keeps the full best-first tree (baseline behaviour) while ``tau > 0`` still
makes the builder publish ``node_scores``. At the entry of every real
``AscendDFlash2TreeSpeculator.propose`` call the previous step's tree buffers
and ``input_batch.tree_acceptance`` still form a consistent pair, so both are
copied to the host and appended as one JSON line per request row to
``<prefix>.<pid>.jsonl``. Control flow is never changed.
"""
import functools
import importlib.util
import inspect
import json
import os
import sys
import threading

_PREFIX = "[dv-dump]"
_OUT_PREFIX = os.environ.get("DV_DUMP", "")
# 1 (default): keep the full tree -> the dump run follows the un-pruned
# baseline trajectory (what the offline analysis needs). 0: leave the pruning
# pass alone, so the dump observes the real tau-pruned, gear-narrowed run.
_NOOP_PRUNE = os.environ.get("DV_DUMP_NOOP_PRUNE", "1") != "0"
# 1: advertise no gear width (ModelAclGraphManager.admitted_gears -> ()) so a
# tau run verifies on the full 65-row graph: the "full-width tau" reference.
_FULL_WIDTH = os.environ.get("DV_DUMP_FULL_WIDTH", "0") == "1"
_LOCK = threading.Lock()
_FILE = None
_N_REC = 0
_N_SKIP = {}
# req id -> [[argmax, top1-top2 margin], ...] of the rows verified in this step.
# Filled by the sampler hook and consumed by the next propose hook of the same
# request, which dumps the very tree those logits verified.
_PENDING = {}


def _emit(text):
    print(text, flush=True)


def _file():
    global _FILE
    if _FILE is None:
        path = f"{_OUT_PREFIX}.{os.getpid()}.jsonl"
        _FILE = open(path, "a", encoding="utf-8")
        _emit(f"{_PREFIX} writing {path} pid={os.getpid()}")
    return _FILE


def _skip(reason):
    _N_SKIP[reason] = _N_SKIP.get(reason, 0) + 1


def _record(self, input_batch, step):
    global _N_REC
    reqs = getattr(self, "_dv_dump_reqs", None)
    tree = self.tree
    acc = input_batch.tree_acceptance
    rows = int(tree.depths.shape[0])
    if reqs is None or len(reqs) != rows or acc is None:
        _skip("shape")
        return
    depths = tree.depths.detach().cpu().tolist()
    parents = tree.parents.detach().cpu().tolist()
    num_nodes = tree.num_nodes.detach().cpu().tolist()
    scores = None if tree.node_scores is None else tree.node_scores.detach().cpu().tolist()
    tokens = tree.tokens.detach().cpu().tolist()
    logits = [_PENDING.pop(reqs[r], None) for r in range(rows)]
    path = acc.path_node_ids[:rows].detach().cpu().tolist()
    n_samp = acc.num_sampled[:rows].detach().cpu().tolist()
    last = acc.last_accepted_node_id[:rows].detach().cpu().tolist()
    active = acc.active[:rows].detach().cpu().tolist()
    budget = int(tree.depths.shape[1])
    lines = []
    for r in range(rows):
        n = int(num_nodes[r])
        n = max(0, min(n, budget))
        lines.append(json.dumps(dict(
            step=step, pid=os.getpid(), req=reqs[r], n=n, budget=budget, tau=self.tau,
            depths=depths[r][:n], parents=parents[r][:n],
            scores=None if scores is None else scores[r][:n],
            tokens=tokens[r][:n],
            logits=logits[r],
            acc_path=path[r], acc_n=int(n_samp[r]), acc_last=int(last[r]),
            acc_active=int(active[r]))))
    with _LOCK:
        fh = _file()
        for ln in lines:
            fh.write(ln + "\n")
        fh.flush()
    _N_REC += len(lines)


def _wrap_propose(fn):
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(self, input_batch, *a, **kw):
        try:
            b = sig.bind(self, input_batch, *a, **kw)
            b.apply_defaults()
            dummy = bool(b.arguments.get("dummy_run", False))
            profile = bool(b.arguments.get("is_profile", False))
        except Exception:
            dummy = profile = False
        if not dummy and not profile:
            step = getattr(self, "_dv_dump_step", 0)
            self._dv_dump_step = step + 1
            if input_batch.tree_acceptance is not None and getattr(self, "_tree_finalized", False):
                try:
                    _record(self, input_batch, step)
                except Exception as e:
                    _skip(f"record:{type(e).__name__}")
            else:
                _skip("no_pair")
            try:
                self._dv_dump_reqs = list(input_batch.req_ids[: input_batch.num_reqs])
            except Exception as e:
                _skip(f"reqs:{type(e).__name__}")
        return fn(self, input_batch, *a, **kw)

    wrapper._dv_dump_name = "propose"
    return wrapper


def _wrap_sampler(fn):
    """Record target argmax and top-2 margin of every verified row (greedy)."""

    @functools.wraps(fn)
    def wrapper(self, logits, input_batch, *a, **kw):
        out = fn(self, logits, input_batch, *a, **kw)
        try:
            n = int(input_batch.num_reqs)
            reqs = list(input_batch.req_ids[:n])
            cu = input_batch.cu_num_logits[: n + 1].detach().cpu().tolist()
            vals = logits.detach().float()
            top2 = vals.topk(2, dim=-1).values
            arg = vals.argmax(dim=-1).cpu().tolist()
            margin = (top2[:, 0] - top2[:, 1]).cpu().tolist()
            for r, req in enumerate(reqs):
                lo, hi = int(cu[r]), int(cu[r + 1])
                _PENDING[req] = [[int(arg[i]), round(float(margin[i]), 4)] for i in range(lo, min(hi, len(arg)))]
        except Exception as e:
            _skip(f"logits:{type(e).__name__}")
        return out

    wrapper._dv_dump_name = "sampler"
    return wrapper


def _p_sampler(m):
    fn = getattr(m.TreeRejectionSampler, "__call__", None)
    if fn is not None and getattr(fn, "_dv_dump_name", None) != "sampler":
        m.TreeRejectionSampler.__call__ = _wrap_sampler(fn)


def _noop_prune(tree, *, tau):
    """Keep the full tree: the dump run is the un-pruned baseline trajectory.

    The caller ignores the return value and the pass normally runs inside the
    tree ACLGraph capture, so this must stay free of tensor work.
    """
    return None


def _p_speculator(m):
    if not _NOOP_PRUNE:
        fn0 = getattr(m.AscendDFlash2TreeSpeculator, "propose", None)
        if fn0 is not None and getattr(fn0, "_dv_dump_name", None) != "propose":
            m.AscendDFlash2TreeSpeculator.propose = _wrap_propose(fn0)
        _emit(f"{_PREFIX} prune left active (DV_DUMP_NOOP_PRUNE=0)")
        return
    if getattr(m.apply_confidence_prune, "_dv_dump_name", None) != "noop":
        _noop_prune._dv_dump_name = "noop"
        m.apply_confidence_prune = _noop_prune
    fn = getattr(m.AscendDFlash2TreeSpeculator, "propose", None)
    if fn is not None and getattr(fn, "_dv_dump_name", None) != "propose":
        m.AscendDFlash2TreeSpeculator.propose = _wrap_propose(fn)


def _p_aclgraph(m):
    cls = getattr(m, "ModelAclGraphManager", None)
    if cls is None or not _FULL_WIDTH:
        return
    if getattr(getattr(cls, "admitted_gears", None), "_dv_dump_full_width", False):
        return

    def _no_gears(self):
        return ()

    _no_gears._dv_dump_full_width = True
    cls.admitted_gears = property(_no_gears)
    _emit(f"{_PREFIX} admitted_gears forced to () (full width)")


_TARGETS = {
    "vllm_ascend.worker.v2.spec_decode.tree.speculator": _p_speculator,
    "vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler": _p_sampler,
}
if _FULL_WIDTH:
    _TARGETS["vllm_ascend.worker.v2.aclgraph_utils"] = _p_aclgraph


class _Loader:
    def __init__(self, inner, fullname):
        self._inner = inner
        self._fullname = fullname

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        try:
            _TARGETS[self._fullname](module)
            _emit(f"{_PREFIX} patched {self._fullname}")
        except Exception as e:
            _emit(f"{_PREFIX} patch {self._fullname} FAILED: {e!r}")

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _Finder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TARGETS:
            return None
        if fullname in sys.modules:
            try:
                _TARGETS[fullname](sys.modules[fullname])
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
    _emit(f"{_PREFIX} done pid={os.getpid()} records={_N_REC} skipped={_N_SKIP}")


def install():
    if not _OUT_PREFIX:
        return
    for name, fn in _TARGETS.items():
        if name in sys.modules:
            try:
                fn(sys.modules[name])
                _emit(f"{_PREFIX} patched (preloaded) {name}")
            except Exception as e:
                _emit(f"{_PREFIX} patch {name} FAILED: {e!r}")
    sys.meta_path.insert(0, _Finder())
    import atexit

    atexit.register(_final)
    _emit(f"{_PREFIX} installed pid={os.getpid()} out={_OUT_PREFIX} noop_prune={_NOOP_PRUNE} full_width={_FULL_WIDTH}")


install()

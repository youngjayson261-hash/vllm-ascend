#!/usr/bin/env python3
"""Fork analysis between a full-tree dump run (A, tau tiny, prune no-op) and a
narrow tau run (B, real pruning + gear widths).

For every request the emitted tokens of both runs are reconstructed step by
step (accepted draft tokens + the bonus token = argmax at the last accepted
row).  While the two token streams agree we additionally check that B's tree is
exactly the slot prefix of A's tree and that B's admitted count equals the
node-tau count computed offline from A's scores (validates the offline model
against the real pruned run).  At the first step where the streams differ the
report shows which of the three causes applies:

  OVER_PRUNE  A accepted a node beyond B's admitted prefix (expected tau
              behaviour, not a bug)
  TREE_DIFF   the draft trees differ inside the common prefix (draft-side bug)
  VERIFY_DIFF the same tree prefix is verified but the target argmax flips at
              some row; the top-2 margins of both runs at that row tell whether
              it is a near-tie numerical flip (width 65 vs gear width) or not

usage: python fork_diff.py A.jsonl B.jsonl [--tau 0.2] [--json out.json]
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict


def load(spec):
    per_pid = defaultdict(dict)
    files = [spec] if os.path.isfile(spec) else sorted(glob.glob(spec))
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                per_pid[rec["pid"]].setdefault((rec["req"], rec["step"]), rec)
    if not per_pid:
        raise SystemExit(f"no records in {spec}")
    pid = max(per_pid, key=lambda k: len(per_pid[k]))
    out = defaultdict(list)
    for rec in per_pid[pid].values():
        if rec.get("acc_active", 1) == 1:
            out[norm_req(rec["req"])].append(rec)
    for v in out.values():
        v.sort(key=lambda r: r["step"])
    return pid, out


def norm_req(req):
    """Request ids carry a per-run random suffix (measured-3-8dd51a4b); align on measured-N."""
    parts = req.split("-")
    return "-".join(parts[:2]) if parts[0] in ("measured", "warmup") else req


def accepted(rec):
    return [x for x in rec["acc_path"] if x >= 0]


def emitted(rec):
    a = accepted(rec)
    toks = [rec["tokens"][x - 1] for x in a]
    bonus = None
    lg = rec.get("logits")
    last = rec["acc_last"]
    if lg and 0 <= last < len(lg):
        bonus = lg[last][0]
    return toks, bonus


def self_consistent(rec):
    """Greedy acceptance must agree with the run's own logits: every accepted node c has
    tokens[c] == argmax[parent(c)] and the first child after the last accepted node does not."""
    lg = rec.get("logits")
    if not lg:
        return True
    path = accepted(rec)
    prev = 0
    for c in path:
        if not (1 <= c <= rec["n"]) or lg[prev][0] != rec["tokens"][c - 1]:
            return False
        prev = c
    return True


def k_node(rec, tau):
    thr = math.log(tau)
    s = rec["scores"]
    return sum(1 for x in s[: rec["n"]] if x >= thr) if s else None


def analyse_req(req, A, B, tau):
    R = dict(req=req, steps_a=len(A), steps_b=len(B), common=0, over_prune=0, verify_prefix_ok=0,
             tree_prefix_ok=0, k_match=0, k_mismatch=0, cut_truncated_ok=0, cut_truncated_bad=0,
             argmax_flips_common=0, rows_compared=0, min_margin_flip=None, flips=[], fork=None,
             self_ok=0, self_n=0, scores_maxdiff_common=0.0, step_table=[])
    n = min(len(A), len(B))
    tok_a, tok_b = [], []
    for i in range(n):
        ra, rb = A[i], B[i]
        ea, ba = emitted(ra)
        eb, bb = emitted(rb)
        same = ea == eb and ba == bb
        # --- structural checks on every common step
        n2 = rb["n"]
        pref = ra["tokens"][:n2] == rb["tokens"][:n2] and ra["depths"][:n2] == rb["depths"][:n2] and ra["parents"][:n2] == rb["parents"][:n2]
        R["tree_prefix_ok"] += int(pref)
        if ra.get("scores") and rb.get("scores"):
            kn = k_node(ra, tau)
            if kn == n2:
                R["k_match"] += 1
            else:
                R["k_mismatch"] += 1
        lg_a, lg_b = ra.get("logits"), rb.get("logits")
        if lg_a and lg_b:
            R["self_ok"] += int(self_consistent(ra))
            R["self_ok"] += int(self_consistent(rb))
            R["self_n"] += 2
            m = min(len(lg_a), len(lg_b), n2 + 1)   # real rows only: root + admitted nodes
            for r in range(m):
                R["rows_compared"] += 1
                if lg_a[r][0] != lg_b[r][0]:
                    R["argmax_flips_common"] += 1
                    mg = min(lg_a[r][1], lg_b[r][1])
                    R["min_margin_flip"] = mg if R["min_margin_flip"] is None else min(R["min_margin_flip"], mg)
                    if len(R["flips"]) < 12:
                        R["flips"].append(dict(step=i, row=r, a=lg_a[r], b=lg_b[r], node_ok=r <= n2))
        smax = (max(abs(x - y) for x, y in zip(ra["scores"][:n2], rb["scores"][:n2])) if ra.get("scores") and rb.get("scores") else None)
        if smax is not None:
            R["scores_maxdiff_common"] = max(R["scores_maxdiff_common"], smax)
        if len(R["step_table"]) < 40:
            R["step_table"].append(dict(step=i, n_b=n2, k_a=k_node(ra, tau), a_a=len(accepted(ra)), a_b=len(accepted(rb)),
                                        pref=int(pref), smax=None if smax is None else round(smax, 4), same=int(same)))
        if same:
            R["common"] += 1
            # B's acceptance must be A's path truncated at the first node > n2
            pa, pb = accepted(ra), accepted(rb)
            trunc = []
            for x in pa:
                if x <= n2:
                    trunc.append(x)
                else:
                    break
            if pb == trunc:
                R["cut_truncated_ok"] += 1
            else:
                R["cut_truncated_bad"] += 1
            tok_a += ea + [ba]
            tok_b += eb + [bb]
            continue
        # ---- fork step
        pa, pb = accepted(ra), accepted(rb)
        F = dict(step=i, emitted_pos=len(tok_a), n_a=ra["n"], n_b=n2, a_a=len(pa), a_b=len(pb),
                 path_a=pa, path_b=pb, tokens_a=ea, tokens_b=eb, bonus_a=ba, bonus_b=bb,
                 tree_prefix_equal=pref,
                 scores_maxdiff=(max(abs(x - y) for x, y in zip(ra["scores"][:n2], rb["scores"][:n2])) if ra.get("scores") and rb.get("scores") else None),
                 k_node_a=k_node(ra, tau), acc_n_a=ra["acc_n"], acc_n_b=rb["acc_n"])
        beyond = [x for x in pa if x > n2]
        if beyond and pb == [x for x in pa if x <= n2 and pa.index(x) < pa.index(beyond[0])]:
            F["cause"] = "OVER_PRUNE"
            F["first_beyond"] = beyond[0]
            R["over_prune"] += 1
        elif not pref:
            F["cause"] = "TREE_DIFF"
            first = next((j for j in range(n2) if ra["tokens"][j] != rb["tokens"][j]), None)
            F["first_diff_node"] = first + 1 if first is not None else None
        else:
            F["cause"] = "VERIFY_DIFF"
            # find first divergence row: compare argmax on rows <= n2
            rows = []
            if lg_a and lg_b:
                m = min(len(lg_a), len(lg_b), n2 + 1)
                for r in range(m):
                    if lg_a[r][0] != lg_b[r][0]:
                        rows.append(dict(row=r, a=lg_a[r], b=lg_b[r], draft_tok_children=[j + 1 for j in range(n2) if rb["parents"][j] == r][:3]))
                F["argmax_diff_rows"] = rows[:10]
                F["n_argmax_diff_rows"] = sum(1 for r in range(m) if lg_a[r][0] != lg_b[r][0])
                F["rows_compared"] = m
            # margin at the rows where acceptance diverged
            if rows:
                F["min_margin_at_diff"] = min(min(x["a"][1], x["b"][1]) for x in rows)
            else:
                F["min_margin_at_diff"] = None
        R["fork"] = F
        break
    R["tokens_before_fork"] = len(tok_a)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--json")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    pid_a, A = load(args.a)
    pid_b, B = load(args.b)
    reps = []
    print(f"# fork diff  A={args.a} pid={pid_a}  B={args.b} pid={pid_b}  tau={args.tau}")
    tot = defaultdict(int)
    for req in sorted(set(A) | set(B)):
        if req not in A or req not in B:
            print(f"- req {req}: only in {'A' if req in A else 'B'} ({len(A.get(req, [])) or len(B.get(req, []))} steps) — skipped")
            continue
        R = analyse_req(req, A[req], B[req], args.tau)
        for k in ("steps_a", "steps_b", "common", "over_prune", "verify_prefix_ok", "tree_prefix_ok", "k_match", "k_mismatch",
                  "cut_truncated_ok", "cut_truncated_bad", "argmax_flips_common", "rows_compared", "self_ok", "self_n"):
            tot[k] += R[k]
        F = R["fork"]
        if F is None:
            print(f"- req {req}: identical on all {R['common']} common steps (A {R['steps_a']} / B {R['steps_b']} steps); "
                  f"tree-prefix ok {R['tree_prefix_ok']}/{R['common']}, k_node==n_b {R['k_match']}/{R['k_match'] + R['k_mismatch']}, "
                  f"argmax flips on common rows {R['argmax_flips_common']}/{R['rows_compared']}"
                  + (f", smallest flip margin {R['min_margin_flip']}" if R["min_margin_flip"] is not None else ""))
        else:
            print(f"- req {req}: FORK at step {F['step']} after {R['tokens_before_fork']} tokens — cause **{F['cause']}**; "
                  f"n_a={F['n_a']} n_b={F['n_b']} a_a={F['a_a']} a_b={F['a_b']} k_node_a={F['k_node_a']} tree_prefix_equal={F['tree_prefix_equal']} "
                  f"scores_maxdiff={F['scores_maxdiff']}")
            if F["cause"] == "OVER_PRUNE":
                print(f"    A accepted node {F['first_beyond']} (> n_b={F['n_b']}); path_a={F['path_a']} path_b={F['path_b']}")
            elif F["cause"] == "TREE_DIFF":
                print(f"    first differing node {F.get('first_diff_node')}; path_a={F['path_a']} path_b={F['path_b']}")
            else:
                print(f"    argmax differs on {F.get('n_argmax_diff_rows')}/{F.get('rows_compared')} rows; min margin at diff rows {F.get('min_margin_at_diff')}; "
                      f"path_a={F['path_a']} path_b={F['path_b']}; rows={json.dumps(F.get('argmax_diff_rows'))[:600]}")
            print(f"    common steps before fork: tree-prefix ok {R['tree_prefix_ok']}/{R['common']}, k_node==n_b {R['k_match']}/{R['k_match'] + R['k_mismatch']}, "
                  f"B acceptance == A path truncated {R['cut_truncated_ok']}/{R['cut_truncated_ok'] + R['cut_truncated_bad']}, "
                  f"argmax flips on common rows {R['argmax_flips_common']}/{R['rows_compared']}"
                  + (f", smallest flip margin {R['min_margin_flip']}" if R["min_margin_flip"] is not None else ""))
            if R["flips"]:
                print("    first flips:", json.dumps(R["flips"][:4]))
        reps.append(R)
    print(f"\n## totals: common steps {tot['common']}, tree-prefix ok {tot['tree_prefix_ok']}, k_node==n_b {tot['k_match']} (mismatch {tot['k_mismatch']}), "
          f"B acceptance == truncated A {tot['cut_truncated_ok']} (bad {tot['cut_truncated_bad']}), "
          f"self-consistent records {tot['self_ok']}/{tot['self_n']}, "
          f"argmax flips on REAL common rows (<= n_b) {tot['argmax_flips_common']}/{tot['rows_compared']} ({100.0 * tot['argmax_flips_common'] / max(1, tot['rows_compared']):.3f}%), "
          f"over-prune forks {tot['over_prune']}")
    for R in reps:
        if R["common"] >= 3 and args.verbose:
            print(f"\n### per-step table req {R['req']} (max |score diff| on common prefix {R['scores_maxdiff_common']:.4f})")
            print("| step | n_b | k_node(A) | a_A | a_B | tree prefix equal | score maxdiff | emitted equal |")
            print("|---|---|---|---|---|---|---|---|")
            for t in R["step_table"][: R["common"] + 3]:
                print(f"| {t['step']} | {t['n_b']} | {t['k_a']} | {t['a_a']} | {t['a_b']} | {t['pref']} | {t['smax']} | {t['same']} |")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(dict(a=args.a, pid_a=pid_a, b=args.b, pid_b=pid_b, tau=args.tau, totals=dict(tot), reqs=reps), fh, indent=1, default=str)
        print("written", args.json)


if __name__ == "__main__":
    main()
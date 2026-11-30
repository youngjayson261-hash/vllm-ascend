#!/usr/bin/env python3
"""Supplementary view: split the extra pruning of the node policy into
'good' (nodes the baseline did not accept) and 'bad' (nodes on the real accepted
path), plus recall of accepted nodes and tokens-per-verification-row.
Reuses analyse() from offline_prune_analysis.py."""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from offline_prune_analysis import load, analyse

gears = [1, 17, 33, 49, 65]
paths = dict(d.split("=", 1) for d in sys.argv[1:])
data = load(paths)
taus = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
out = {}
print("| 数据集 | τ | 多裁节点/步 | 其中真垃圾(好) | 其中命中真实路径(坏) | 坏占比 | 接受节点被裁比例 node/layer | P(第1个草稿就被裁) node/layer | 行数 node/layer/基线 | 每行产出 token node/layer/基线 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, recs in data.items():
    out[name] = {}
    for tau in taus:
        rows = [r for r in (analyse(rec, tau, gears) for rec in recs) if r]
        N = len(rows)
        m = lambda k: sum(r[k] for r in rows) / N
        extra = m("k_l") - m("k_n")
        bad = m("loss_n") - m("loss_l")          # accepted-path nodes cut by node but not by layer
        good = extra - bad
        p_d1_n = sum(1 for r in rows if r["cut_n"] == 1) / N
        p_d1_l = sum(1 for r in rows if r["cut_l"] == 1) / N
        rows_n, rows_l = m("gear_n"), m("gear_l")
        base_rows = m("n")  # full tree rows actually verified (n nodes)
        full = 65.0
        tok_n, tok_l, tok_b = m("emitted_n"), m("emitted_l"), m("base")
        rec_n = m("loss_n") / m("a") if m("a") else 0
        rec_l = m("loss_l") / m("a") if m("a") else 0
        out[name][tau] = dict(steps=N, extra=extra, good=good, bad=bad, bad_frac=bad / extra if extra else 0,
                              recall_n=rec_n, recall_l=rec_l, p_cut_depth1_n=p_d1_n, p_cut_depth1_l=p_d1_l,
                              rows_n=rows_n, rows_l=rows_l, base_rows=base_rows, tok_n=tok_n, tok_l=tok_l, tok_b=tok_b)
        print(f"| {name} | {tau} | {extra:.1f} | {good:.1f} | {bad:.3f} | {bad/extra*100 if extra else 0:.1f}% | "
              f"{rec_n:.1%} / {rec_l:.1%} | {p_d1_n:.1%} / {p_d1_l:.1%} | {rows_n:.1f} / {rows_l:.1f} / {full:.0f} | "
              f"{tok_n/rows_n:.3f} / {tok_l/rows_l:.3f} / {tok_b/full:.3f} |")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "all", "extra_summary.json"), "w"), indent=1)
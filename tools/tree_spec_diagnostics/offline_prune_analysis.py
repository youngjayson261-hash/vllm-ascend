#!/usr/bin/env python3
"""Offline comparison of two tau pruning policies on dumped (tree, acceptance) pairs.

Node policy (current): keep every best-first node whose cumulative log-prob >= log(tau).
Layer policy (previous): keep depths 1..D_L where D_L is the deepest run of depths whose
per-depth maximum score >= log(tau).

The dump run is the un-pruned baseline trajectory. Under greedy verification a pruned
tree accepts the baseline path truncated at the first pruned node on it, plus the bonus
token (which equals that node's token), so the first-order loss of a cut at path position
j is (a + 1) - j emitted tokens for that step. Later steps are assumed unchanged.

usage: python offline_prune_analysis.py --out DIR name=path.jsonl[,pid] ... [--taus ...] [--gears ...]
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict


def load(paths):
    """Return {name: [records]} using the pid that logged the most records."""
    out = {}
    for name, spec in paths.items():
        per_pid = defaultdict(dict)
        for p in glob.glob(spec):
            if os.path.exists(p) and p.lower().endswith(".jsonl"):
                files = [p]
            else:
                files = sorted(glob.glob(spec))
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
                        per_pid[rec["pid"]].setdefault((rec["step"], rec["req"]), rec)
        if not per_pid:
            raise SystemExit(f"no records for {name}: {spec}")
        pid = max(per_pid, key=lambda k: len(per_pid[k]))
        recs = sorted(per_pid[pid].values(), key=lambda r: (r["req"], r["step"]))
        for r in recs:
            r["_pid"] = pid
        out[name] = recs
    return out


def analyse(rec, tau, gears):
    thr = math.log(tau)
    depths, scores, path = rec["depths"], rec["scores"], rec["acc_path"]
    n = rec["n"]
    if rec["acc_active"] != 1 or n == 0 or scores is None or len(scores) < n:
        return None
    a = sum(1 for x in path if x >= 0)
    row = dict(step=rec["step"], req=rec["req"], n=n, a=a, base=a + 1,
               acc_n_ok=int(rec["acc_n"] == a + 1),
               max_depth=max(depths[:n]))
    # path nodes must walk down the tree one depth at a time
    pd = [depths[x - 1] for x in path[:a] if 1 <= x <= n]
    row["path_ok"] = int(pd == list(range(1, a + 1)))

    keep_n = [s >= thr for s in scores[:n]]
    k_n = sum(keep_n)
    row["k_n"] = k_n
    row["prefix_ok"] = int(all(keep_n[:k_n]) and not any(keep_n[k_n:]))
    row["gear_n"] = next((g for g in gears if g >= 1 + k_n), gears[-1] + 1)

    m = {}
    for d, s in zip(depths[:n], scores[:n]):
        if d not in m or s > m[d]:
            m[d] = s
    D_L = 0
    while (D_L + 1) in m and m[D_L + 1] >= thr:
        D_L += 1
    k_l = sum(1 for d in depths[:n] if d <= D_L)
    row["D_L"] = D_L
    row["k_l"] = k_l
    row["gear_l"] = next((g for g in gears if g >= 1 + k_l), gears[-1] + 1)

    def first_cut(keep):
        for j, x in enumerate(path[:a], start=1):
            if not (1 <= x <= n) or not keep[x - 1]:
                return j
        return 0

    cut_n = first_cut(keep_n)
    cut_l = first_cut([d <= D_L for d in depths[:n]])
    row["cut_n"], row["cut_l"] = cut_n, cut_l
    row["loss_n"] = (a + 1 - cut_n) if cut_n else 0
    row["loss_l"] = (a + 1 - cut_l) if cut_l else 0
    row["emitted_n"] = a + 1 - row["loss_n"]
    row["emitted_l"] = a + 1 - row["loss_l"]
    row["subset_ok"] = int(k_n <= k_l)
    row["harm_extra"] = int(row["loss_n"] > 0 and row["loss_l"] == 0)
    row["reverse"] = int(row["loss_l"] > 0 and row["loss_n"] == 0)
    return row


def agg(rows):
    N = len(rows)
    if not N:
        return {}
    m = lambda k: sum(r[k] for r in rows) / N
    return dict(
        steps=N, a=m("a"), base=m("base"),
        k_n=m("k_n"), k_l=m("k_l"), extra=m("k_l") - m("k_n"),
        p_kn_less=sum(r["k_n"] < r["k_l"] for r in rows) / N,
        gear_n=m("gear_n"), gear_l=m("gear_l"),
        p_cut_n=sum(r["loss_n"] > 0 for r in rows) / N,
        p_cut_l=sum(r["loss_l"] > 0 for r in rows) / N,
        loss_n=m("loss_n"), loss_l=m("loss_l"),
        loss_n_given_cut=(sum(r["loss_n"] for r in rows) / max(1, sum(r["loss_n"] > 0 for r in rows))),
        loss_l_given_cut=(sum(r["loss_l"] for r in rows) / max(1, sum(r["loss_l"] > 0 for r in rows))),
        emitted_n=m("emitted_n"), emitted_l=m("emitted_l"),
        rel_n=m("emitted_n") / m("base") - 1, rel_l=m("emitted_l") / m("base") - 1,
        p_harm_extra=sum(r["harm_extra"] for r in rows) / N,
        p_reverse=sum(r["reverse"] for r in rows) / N,
        D_L=m("D_L"), max_depth=m("max_depth"),
        viol_acc_n=sum(1 for r in rows if not r["acc_n_ok"]),
        viol_path=sum(1 for r in rows if not r["path_ok"]),
        viol_prefix=sum(1 for r in rows if not r["prefix_ok"]),
        viol_subset=sum(1 for r in rows if not r["subset_ok"]),
        rows_n_hist=dict(sorted(Counter(r["gear_n"] for r in rows).items())),
        rows_l_hist=dict(sorted(Counter(r["gear_l"] for r in rows).items())),
        D_L_hist=dict(sorted(Counter(r["D_L"] for r in rows).items())),
        cut_depth_hist=dict(sorted(Counter(r["cut_n"] for r in rows if r["cut_n"]).items())),
    )


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("datasets", nargs="+", help="name=jsonl glob (one dump run per dataset)")
    ap.add_argument("--taus", default="0.05,0.1,0.2,0.3,0.5")
    ap.add_argument("--gears", default="1,17,33,49,65")
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    taus = [float(x) for x in args.taus.split(",")]
    gears = [int(x) for x in args.gears.split(",")]
    paths = dict(d.split("=", 1) for d in args.datasets)
    data = load(paths)
    os.makedirs(args.out, exist_ok=True)
    all_rows = []
    per = {}
    for name, recs in data.items():
        per[name] = {}
        for tau in taus:
            rows = [r for r in (analyse(rec, tau, gears) for rec in recs) if r]
            per[name][tau] = rows
            for r in rows:
                all_rows.append(dict(dataset=name, tau=tau, **{k: v for k, v in r.items() if not isinstance(v, dict)}))
    keys = ["dataset", "tau", "step", "req", "n", "a", "base", "k_n", "k_l", "D_L", "max_depth", "gear_n", "gear_l",
            "cut_n", "cut_l", "loss_n", "loss_l", "emitted_n", "emitted_l", "harm_extra", "reverse"]
    with open(os.path.join(args.out, "steps.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    summary = {name: {str(tau): agg(rows) for tau, rows in d.items()} for name, d in per.items()}
    meta = dict(datasets={k: len(v) for k, v in data.items()}, taus=taus, gears=gears,
                skipped={k: sum(1 for rec in v if rec["acc_active"] != 1 or rec["n"] == 0) for k, v in data.items()},
                pids={k: v[0]["_pid"] for k, v in data.items() if v})
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(meta=meta, summary=summary), fh, indent=1)

    L = []
    L.append(f"# tau 裁剪离线分析{'：' + args.title if args.title else ''}\n")
    L.append("数据来源：tau=1e-300 + 裁剪 no-op 的基线轨迹 dump（全树 + node_scores + 真实验收路径）。"
             "每一步在同一棵 best-first 树上分别套「按节点 ≥ τ」与「按层（逐层最大分 ≥ τ 的连续深度）」两种策略，"
             "损失按一阶估算：被裁到的第一个真实接受节点位于路径第 j 位 → 该步少产出 (a+1) − j 个 token（奖励 token 仍产出）。\n")
    L.append("数学事实：子节点累计分 ≤ 父节点，故 节点保留集 ⊆ 层保留集 —— 同一 τ 下按节点**只会多裁、不会少裁**；"
             "下表 `反向` 列为该不变式的违例数（应为 0）。\n")
    for name, d in per.items():
        n_rec = len(data[name])
        L.append(f"## {name}（{n_rec} 步，跳过 {meta['skipped'][name]} 步无效）\n")
        L.append("| τ | 平均接受 a | 平均产出 a+1 | k_node | k_layer | 多裁 k_l−k_n | P(k_n<k_l) | 行数 node/layer | P(裁到接受路径) node / layer | 平均损失 token/步 node / layer | 裁到时损失 node / layer | 产出变化 node / layer | P(node 裁到而 layer 没裁) | 平均 D_L / 最深层 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for tau in taus:
            s = summary[name][str(tau)]
            L.append(f"| {tau} | {s['a']:.2f} | {s['base']:.2f} | {s['k_n']:.1f} | {s['k_l']:.1f} | {s['extra']:+.1f} | {s['p_kn_less']:.0%} | "
                     f"{s['gear_n']:.1f} / {s['gear_l']:.1f} | {s['p_cut_n']:.1%} / {s['p_cut_l']:.1%} | "
                     f"{s['loss_n']:.3f} / {s['loss_l']:.3f} | {s['loss_n_given_cut']:.2f} / {s['loss_l_given_cut']:.2f} | "
                     f"{s['rel_n']:+.1%} / {s['rel_l']:+.1%} | {s['p_harm_extra']:.1%} | {s['D_L']:.2f} / {s['max_depth']:.2f} |")
        L.append("")
        viol = {k: sum(summary[name][str(t)][k] for t in taus) for k in ("viol_acc_n", "viol_path", "viol_prefix", "viol_subset")}
        L.append(f"不变式检查（各 τ 合计违例）：acc_n≠a+1: {viol['viol_acc_n']}，路径深度不连续: {viol['viol_path']}，"
                 f"keep 非槽位前缀: {viol['viol_prefix']}，节点保留集 ⊄ 层保留集: {viol['viol_subset']}，"
                 f"反向(layer 裁到而 node 没裁): {sum(summary[name][str(t)]['p_reverse'] * summary[name][str(t)]['steps'] for t in taus):.0f}\n")
        for tau in taus:
            s = summary[name][str(tau)]
            L.append(f"- τ={tau}: 验证行数直方图 node {s['rows_n_hist']} / layer {s['rows_l_hist']}；D_L 直方图 {s['D_L_hist']}；node 裁点深度直方图 {s['cut_depth_hist']}")
        L.append("")
    with open(os.path.join(args.out, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("written", args.out)


if __name__ == "__main__":
    main()

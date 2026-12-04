#!/usr/bin/env python3
"""Summarize per-barrier timestamps from GGML_CPU_BARRIER_STATS builds (GGML_BARRIER_STATS=<prefix>).

usage: barrier-stats.py [--work-ns N] LABEL=FILE.csv [LABEL=FILE.csv ...] > summary.md

For every recorded graph and barrier index, across the threads:
  work      arrival minus the thread's previous departure (or its graph start)
  working   threads whose work exceeds --work-ns (default 300 ns)
  imbalance last arrival minus first arrival (waiting no barrier removes)
  release   departure minus last arrival, mean and max over threads (the barrier itself)
and per graph: kickoff latency (kick to the last thread's start) and the graph span (kick to
the last departure of the final barrier).
"""

import argparse
import csv
import statistics
import sys
from collections import defaultdict


def load(path):
    kicks = {}  # graph -> (t, n_threads)
    recs = defaultdict(lambda: defaultdict(list))  # graph -> tid -> [(kind, node, op, arrive, leave)]
    cur = {}    # tid -> graph of its latest start record
    with open(path) as f:
        for r in csv.DictReader(f):
            g = int(r["graph"])
            a, l = float(r["arrive_ns"]), float(r["leave_ns"])
            if r["kind"] == "kick":
                kicks[g] = (a, int(r["node"]))
                continue
            # a thread's records are in order and each graph starts with its start record;
            # the stored graph of a late final barrier can already be the next graph's
            tid = int(r["tid"])
            if r["kind"] == "start":
                cur[tid] = g
            recs[cur.get(tid, g)][tid].append((r["kind"], int(r["node"]), r["op"], a, l, r.get("serial", "?")))
    return kicks, recs


def bucket(n, nth):
    if n <= 1:
        return "≤1"
    if n == nth:
        return f"{nth} (all)"
    if n < 8:
        return "2-7"
    if n <= nth // 2:
        return f"8-{nth // 2}"
    return f"{nth // 2 + 1}-{nth - 1}"


def bucket_order(b):
    return int(b.lstrip("≤").split("-")[0].split(" ")[0])


def analyze(path, work_ns):
    kicks, recs = load(path)
    graphs = []    # per graph: dict of totals
    barriers = []  # per barrier: dict
    for g in sorted(recs):
        if g not in kicks:
            continue
        kick, nth = kicks[g]
        threads = recs[g]
        if nth < 2 or len(threads) != nth:
            continue
        lens = {len(v) for v in threads.values()}
        if len(lens) != 1:
            print(f"warning: {path} graph {g}: threads have different record counts {sorted(lens)}", file=sys.stderr)
            continue
        n = lens.pop()
        tids = sorted(threads)
        starts = [threads[t][0][3] for t in tids]
        tot = {"span": 0.0, "kickoff": max(starts) - kick, "release_max": 0.0, "release_mean": 0.0,
               "imbalance": 0.0, "barriers": n - 1}
        for i in range(1, n):
            rows = [threads[t][i] for t in tids]
            prev = [threads[t][i - 1][4] for t in tids]
            arrive = [r[3] for r in rows]
            leave = [r[4] for r in rows]
            work = [a - p for a, p in zip(arrive, prev)]
            last = max(arrive)
            b = {
                "kind": rows[0][0], "op": rows[0][2], "node": rows[0][1],
                "serial": {"1": "serial", "0": "other"}.get(rows[0][5], "?"),
                "working": sum(w > work_ns for w in work),
                "imbalance": last - min(arrive),
                "release_mean": statistics.fmean(leave) - last,
                "release_max": max(leave) - last,
                "nth": nth,
            }
            barriers.append(b)
            tot["imbalance"] += b["imbalance"]
            tot["release_mean"] += b["release_mean"]
            tot["release_max"] += b["release_max"]
        tot["span"] = max(threads[t][-1][4] for t in tids) - kick
        graphs.append(tot)
    return graphs, barriers


def us(x):
    return f"{x / 1000:.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-ns", type=float, default=300.0)
    ap.add_argument("runs", nargs="+", help="LABEL=FILE.csv")
    args = ap.parse_args()

    runs = []
    for spec in args.runs:
        label, path = spec.split("=", 1)
        graphs, barriers = analyze(path, args.work_ns)
        if not graphs:
            print(f"warning: no usable graphs in {path}", file=sys.stderr)
            continue
        runs.append((label, graphs, barriers))
    if not runs:
        sys.exit(1)

    nth = runs[0][2][0]["nth"]
    print(f"threads: {nth}; a thread counts as working when it spends > {args.work_ns:.0f} ns between barriers")
    print()

    print("## Per decode step (means over recorded graphs, µs)")
    print()
    print("| config | graphs | barriers | span | kickoff | release (mean thread) | release (last thread) | imbalance |")
    print("|---|---|---|---|---|---|---|---|")
    for label, graphs, _ in runs:
        m = lambda k: statistics.fmean(g[k] for g in graphs)
        print(f"| {label} | {len(graphs)} | {m('barriers'):.0f} | {us(m('span'))} | {us(m('kickoff'))} | "
              f"{us(m('release_mean'))} | {us(m('release_max'))} | {us(m('imbalance'))} |")
    print()

    print("## By threads with work (per decode step: count, then mean ns per barrier)")
    print()
    print("| config | working | barriers | release mean | release max | imbalance | share of release time |")
    print("|---|---|---|---|---|---|---|")
    for label, graphs, barriers in runs:
        ng = len(graphs)
        groups = defaultdict(list)
        for b in barriers:
            groups[bucket(b["working"], b["nth"])].append(b)
        total_rel = sum(b["release_max"] for b in barriers) or 1.0
        for k in sorted(groups, key=bucket_order):
            v = groups[k]
            print(f"| {label} | {k} | {len(v) / ng:.0f} | {statistics.fmean(b['release_mean'] for b in v):.0f} | "
                  f"{statistics.fmean(b['release_max'] for b in v):.0f} | {statistics.fmean(b['imbalance'] for b in v):.0f} | "
                  f"{100 * sum(b['release_max'] for b in v) / total_rel:.0f}% |")
    print()

    print("## By barrier class (serial: classified as one thread working before it; per decode step)")
    print()
    print("| config | class | barriers | threads working | release mean ns | release max ns | imbalance ns | release time per step µs |")
    print("|---|---|---|---|---|---|---|---|")
    for label, graphs, barriers in runs:
        ng = len(graphs)
        groups = defaultdict(list)
        for b in barriers:
            groups[b["serial"]].append(b)
        for cls in sorted(groups):
            v = groups[cls]
            print(f"| {label} | {cls} | {len(v) / ng:.0f} | {statistics.fmean(b['working'] for b in v):.1f} | "
                  f"{statistics.fmean(b['release_mean'] for b in v):.0f} | {statistics.fmean(b['release_max'] for b in v):.0f} | "
                  f"{statistics.fmean(b['imbalance'] for b in v):.0f} | {us(sum(b['release_mean'] for b in v) / ng)} |")
    print()

    print("## By op before the barrier (per decode step: count, then means)")
    print()
    print("| config | op | kind | class | barriers | threads working | release mean ns | release max ns | imbalance ns |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, graphs, barriers in runs:
        ng = len(graphs)
        groups = defaultdict(list)
        for b in barriers:
            groups[(b["op"], b["kind"], b["serial"])].append(b)
        for (op, kind, cls), v in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            print(f"| {label} | {op} | {kind} | {cls} | {len(v) / ng:.0f} | {statistics.fmean(b['working'] for b in v):.1f} | "
                  f"{statistics.fmean(b['release_mean'] for b in v):.0f} | {statistics.fmean(b['release_max'] for b in v):.0f} | "
                  f"{statistics.fmean(b['imbalance'] for b in v):.0f} |")
    print()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Op tables from a profile: a tt-metal device-profiler ops CSV (ops_perf_results_*.csv, written by
profile_ops.py --mode hw under tracy on a p150) or a sim op-count JSON (profile_ops.py sim mode).

    python code/scripts/profile_summary.py eval/sim/ops_block00_fast.json
    python code/scripts/profile_summary.py ops_perf_results_<date>.csv --top 15

CSV: per op code, calls, total and median DEVICE KERNEL DURATION and share of the total. JSON: per op, calls and
simulator wall time, labelled sim (simulator time, not device time).
"""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

KERNEL_NS = "DEVICE KERNEL DURATION [ns]"


def from_csv(path):
    rows = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            v = (r.get(KERNEL_NS) or "").strip()
            if v:
                rows[r.get("OP CODE", "?")].append(float(v) / 1e3)
    total = sum(sum(v) for v in rows.values()) or 1.0
    table = sorted(((op, len(v), sum(v), statistics.median(v)) for op, v in rows.items()), key=lambda x: -x[2])
    head = "| op code | calls | device us total | device us median | share |\n| --- | --- | --- | --- | --- |"
    lines = [f"| {op} | {n} | {t:.1f} | {m:.1f} | {100 * t / total:.1f} % |" for op, n, t, m in table]
    return head, lines, f"device kernel time total {total:.1f} us over {sum(len(v) for v in rows.values())} ops"


def from_sim_json(path):
    d = json.loads(Path(path).read_text())
    ops = d["ops"]
    total = sum(v["sim_wall_s"] for v in ops.values()) or 1.0
    table = sorted(ops.items(), key=lambda kv: -kv[1]["sim_wall_s"])
    head = "| op | calls | sim s (simulator, not device time) | share |\n| --- | --- | --- | --- |"
    lines = [f"| {op} | {v['calls']} | {v['sim_wall_s']:.2f} | {100 * v['sim_wall_s'] / total:.1f} % |" for op, v in table]
    note = (f"{d.get('stage')} {d.get('profile')} ({d.get('mode')}): {sum(v['calls'] for v in ops.values())} op calls; "
            f"{d.get('note', '')}")
    return head, lines, note


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile")
    ap.add_argument("--top", type=int, default=0, help="only the N largest rows")
    a = ap.parse_args()
    head, lines, note = (from_csv if a.profile.endswith(".csv") else from_sim_json)(a.profile)
    print(note)
    print(head)
    print("\n".join(lines[: a.top] if a.top else lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

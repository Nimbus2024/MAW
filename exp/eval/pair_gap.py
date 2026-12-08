#!/usr/bin/env python3
"""Pairwise MM-UM likelihood gap from `likelihood.py` JSONL.

A pair is (split, id, key) with both `mm` and `um` records. Outputs one
JSONL record per pair:
    gap_sum  = logp_sum(mm)  - logp_sum(um)
    gap_mean = logp_mean(mm) - logp_mean(um)
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict


def _summary(vals):
    if not vals:
        return {}
    vals = sorted(vals)
    n = len(vals)
    return {
        "n": n,
        "mean": statistics.mean(vals),
        "sd": statistics.pstdev(vals) if n > 1 else 0.0,
        "p10": vals[max(0, int(0.10 * (n - 1)))],
        "p50": vals[n // 2],
        "p90": vals[min(n - 1, int(0.90 * (n - 1)))],
    }


def main():
    ap = argparse.ArgumentParser(description="MM-UM likelihood gap per synonym pair")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    groups = defaultdict(dict)
    with open(args.input, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            groups[(r["split"], r["id"], r["key"])][r["form"]] = r

    rows = []
    by_split = defaultdict(list)
    for (split, row_id, key), forms in groups.items():
        if "mm" not in forms or "um" not in forms:
            continue
        mm, um = forms["mm"], forms["um"]
        rec = {
            "split": split, "id": row_id, "key": key,
            "logp_sum_mm": mm["logp_sum"], "logp_sum_um": um["logp_sum"],
            "gap_sum": mm["logp_sum"] - um["logp_sum"],
            "logp_mean_mm": mm["logp_mean"], "logp_mean_um": um["logp_mean"],
            "gap_mean": mm["logp_mean"] - um["logp_mean"],
        }
        rows.append(rec)
        by_split[split].append(rec)

    with open(args.output, "w", encoding="utf-8") as fh:
        for rec in rows:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"wrote {len(rows)} pairs -> {args.output}")
    for split, recs in by_split.items():
        print(f"  {split}:")
        print("    gap_sum ", _summary([r["gap_sum"] for r in recs]))
        print("    gap_mean", _summary([r["gap_mean"] for r in recs]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""E3 summary: per-sample NPO/simPO logs + FC epoch curves.

Reads <run>/logs/per_sample_rank0.jsonl and <run>/runs/epoch-*/fc/summary_*.json,
then reports per-epoch weights, FC gaps, and failure-mode correlations.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def corr(xs, ys):
    if len(xs) < 3:
        return float("nan")
    mx, my = mean(xs), mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def load_ps(path):
    rows = [json.loads(line) for line in open(path)]
    by = defaultdict(list)
    for r in rows:
        by[(r["epoch"], r["form"])].append(r)
    out = {}
    for key, xs in by.items():
        w = [x["w"] for x in xs]
        rl = [x["rl"] for x in xs]
        ln = [x["ans_len"] for x in xs]
        rec = {"n": len(xs), "w": mean(w), "rl": mean(rl), "ans_len": mean(ln),
               "corr_w_len": corr(w, ln), "corr_w_rl": corr(w, rl)}
        if "rw" in xs[0]:
            rec["rw"] = mean([x["rw"] for x in xs])
        if "m" in xs[0]:
            rec["m"] = mean([x["m"] for x in xs])
        out[key] = rec
    return out


def load_fc(run):
    out = {}
    for path in sorted(glob.glob(os.path.join(run, "runs", "epoch-*", "fc", "summary_*.json"))):
        s = json.load(open(path))
        ep = path.split("/runs/")[1].split("/")[0]
        forms = s.get("forms", {})
        if "mm" in forms and "um" in forms:
            out[ep] = {
                "acc_mm": forms["mm"]["fc_acc"],
                "acc_um": forms["um"]["fc_acc"],
                "margin_mm": forms["mm"]["mean_margin"],
                "margin_um": forms["um"]["mean_margin"],
                "ce_mm": forms["mm"]["mean_gold_ce"],
                "ce_um": forms["um"]["mean_gold_ce"],
            }
    return out


def summarize_run(run):
    ps = load_ps(os.path.join(run, "logs", "per_sample_rank0.jsonl"))
    fc = load_fc(run)
    epochs = sorted({k[0] for k in ps})
    per = []
    for ep in epochs:
        mm, um = ps.get((ep, "mm")), ps.get((ep, "um"))
        if not mm or not um:
            continue
        key = f"epoch-{ep + 1}"
        row = {"epoch": ep + 1,
               "w_mm": mm["w"], "w_um": um["w"],
               "rl_mm": mm["rl"], "rl_um": um["rl"],
               "len_mm": mm["ans_len"], "len_um": um["ans_len"],
               "corr_w_len_mm": mm["corr_w_len"], "corr_w_len_um": um["corr_w_len"],
               "corr_w_rl_mm": mm["corr_w_rl"], "corr_w_rl_um": um["corr_w_rl"],
               "w_gap": mm["w"] - um["w"],
               "rl_gap": mm["rl"] - um["rl"]}
        if key in fc:
            f = fc[key]
            row.update({
                "acc_mm": f["acc_mm"], "acc_um": f["acc_um"],
                "acc_gap": f["acc_mm"] - f["acc_um"],
                "margin_mm": f["margin_mm"], "margin_um": f["margin_um"],
                "margin_gap": f["margin_mm"] - f["margin_um"],
                "ce_mm": f["ce_mm"], "ce_um": f["ce_um"],
            })
        per.append(row)

    speed = {}
    acc = [r for r in per if "acc_mm" in r]
    if len(acc) >= 2:
        e0, e1 = acc[0], acc[-1]
        de = e1["epoch"] - e0["epoch"]
        speed = {
            "speed_mm": (e1["acc_mm"] - e0["acc_mm"]) / de,
            "speed_um": (e1["acc_um"] - e0["acc_um"]) / de,
            "speed_gap": ((e1["acc_mm"] - e0["acc_mm"]) - (e1["acc_um"] - e0["acc_um"])) / de,
            "final_acc_gap": e1["acc_gap"],
            "final_margin_gap": e1["margin_gap"],
            "final_w_gap": e1["w_gap"],
            "final_rl_gap": e1["rl_gap"],
        }
    return {"run": run, "per_epoch": per, "speed": speed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    runs = [x.strip() for x in args.run_dirs.split(",") if x.strip()]
    results = [summarize_run(r) for r in runs]

    print(f"{'run':>22} {'ep':>3} {'w_mm':>7} {'w_um':>7} {'rl_mm':>8} {'rl_um':>8} "
          f"{'acc_mm':>7} {'acc_um':>7} {'acc_gap':>8} {'ce_mm':>8} {'ce_um':>8} "
          f"{'wgap':>7} {'rlgap':>8}")
    for r in results:
        for e in r["per_epoch"]:
            print(f"{Path(r['run']).name:>22} {e['epoch']:>3} {e['w_mm']:>7.4f} {e['w_um']:>7.4f} "
                  f"{e['rl_mm']:>+8.4f} {e['rl_um']:>+8.4f} "
                  f"{e.get('acc_mm', float('nan')):>7.3f} {e.get('acc_um', float('nan')):>7.3f} "
                  f"{e.get('acc_gap', float('nan')):>+8.3f} "
                  f"{e.get('ce_mm', float('nan')):>8.4f} {e.get('ce_um', float('nan')):>8.4f} "
                  f"{e['w_gap']:>+7.4f} {e['rl_gap']:>+8.4f}")
        if r["speed"]:
            s = r["speed"]
            print(f"{Path(r['run']).name:>22} speed_mm={s['speed_mm']:+.3f} "
                  f"speed_um={s['speed_um']:+.3f} speed_gap={s['speed_gap']:+.3f} "
                  f"final_acc_gap={s['final_acc_gap']:+.3f}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()

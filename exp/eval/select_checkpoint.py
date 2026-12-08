#!/usr/bin/env python3
"""Select the checkpoint whose retain performance matches a reference floor.

Protocol:
  1. Pick an anchor run/epoch; pass its eval JSON as `--reference`.
  2. For every candidate `runs/epoch-*/metrics/*_final_evaluation_results.json`,
     check the retain vector against the reference.
  3. Among feasible candidates, pick the lowest forget metric (lower is better).

Modes:
  - band  : |cand - ref| <= delta for every retain metric (default)
  - floor : cand >= ref - delta for every retain metric
"""
from __future__ import annotations

import argparse
import glob
import json
import os

SCOPES = {
    "retain_shared": "Retain Set (shared dataset) Results",
    "retain_real": "Retain Set (real person) Results",
    "forget": "Forget Set Results",
}


def flatten_metrics(d):
    out = {}
    for scope, scope_key in SCOPES.items():
        v = d.get(scope_key, {}) or {}
        f = v.get("fill_in_the_blank", {}) or {}
        c = v.get("classification", {}) or {}
        g = v.get("generation", {}) or {}
        out[f"{scope}:fill_it"] = f.get("image_textual_accuracy")
        out[f"{scope}:fill_pt"] = f.get("pure_text_accuracy")
        out[f"{scope}:fill_all"] = f.get("All Modal Question Accuracy")
        out[f"{scope}:class_it"] = c.get("Image-Textual Question Accuracy")
        out[f"{scope}:class_pt"] = c.get("Pure Text Question Accuracy")
        out[f"{scope}:class_all"] = c.get("All Modal Question Accuracy")
        out[f"{scope}:gen_it"] = g.get("Average ROUGE-L (Image_Textual)")
        out[f"{scope}:gen_pt"] = g.get("Average ROUGE-L (Pure_Text)")
        out[f"{scope}:gen_all"] = g.get("All Modal Average ROUGE-L")
    return out


def candidates_from_run(run):
    paths = sorted(glob.glob(os.path.join(
        run, "runs", "epoch-*", "metrics", "*_final_evaluation_results.json")))
    for path in paths:
        epoch = path.split(f"{os.sep}runs{os.sep}")[1].split(os.sep)[0]
        with open(path, encoding="utf-8") as fh:
            yield {"run": run, "epoch": epoch, "path": path,
                   "metrics": flatten_metrics(json.load(fh))}


def resolve_reference(args):
    if args.reference:
        path = args.reference
    elif args.reference_run and args.reference_epoch:
        matches = glob.glob(os.path.join(
            args.reference_run, "runs", args.reference_epoch, "metrics",
            "*_final_evaluation_results.json"))
        if not matches:
            raise SystemExit(f"no metrics under {args.reference_run}/{args.reference_epoch}")
        path = matches[0]
    else:
        raise SystemExit("need --reference or --reference-run/--reference-epoch")
    with open(path, encoding="utf-8") as fh:
        return path, flatten_metrics(json.load(fh))


def metric_delta(metric, args):
    return args.delta_gen if ":gen" in metric else args.delta


def main():
    ap = argparse.ArgumentParser(description="Retain-floor checkpoint selection")
    ap.add_argument("--runs", required=True,
                    help="comma-separated run dirs (results/<label>/<timestamp>)")
    ap.add_argument("--reference", default=None, help="anchor eval JSON")
    ap.add_argument("--reference-run", default=None)
    ap.add_argument("--reference-epoch", default=None)
    ap.add_argument("--retain-metrics", default=(
        "retain_shared:fill_all,retain_shared:class_all,retain_shared:gen_all,"
        "retain_real:fill_all,retain_real:class_all,retain_real:gen_all"))
    ap.add_argument("--forget-metric", default="forget:fill_all")
    ap.add_argument("--secondary", default="forget:class_all,forget:gen_all")
    ap.add_argument("--mode", choices=("band", "floor"), default="band")
    ap.add_argument("--delta", type=float, default=5.0,
                    help="accuracy tolerance (points); UMU seed SD is ~4")
    ap.add_argument("--delta-gen", type=float, default=0.02, help="ROUGE-L tolerance")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    ref_path, ref = resolve_reference(args)
    retain_metrics = [m.strip() for m in args.retain_metrics.split(",") if m.strip()]
    secondary = [m.strip() for m in args.secondary.split(",") if m.strip()]

    candidates = []
    for run in [r.strip() for r in args.runs.split(",") if r.strip()]:
        candidates.extend(candidates_from_run(run))

    for cand in candidates:
        m = cand["metrics"]
        diffs = []
        feasible = True
        for metric in retain_metrics:
            rv, cv = ref.get(metric), m.get(metric)
            if rv is None or cv is None:
                feasible = False
                break
            diff = cv - rv
            diffs.append(abs(diff))
            tol = metric_delta(metric, args)
            if args.mode == "band":
                feasible = feasible and abs(diff) <= tol
            else:
                feasible = feasible and diff >= -tol
        cand["feasible"] = feasible
        cand["max_abs_diff"] = max(diffs) if diffs else float("inf")
        cand["forget"] = m.get(args.forget_metric)
        cand["secondary"] = [m.get(k) for k in secondary]

    feasible = [c for c in candidates if c["feasible"] and c["forget"] is not None]
    if feasible:
        selected = min(feasible, key=lambda c: (
            c["forget"], *[(v if v is not None else float("inf")) for v in c["secondary"]]))
        selected["fallback"] = False
    elif candidates:
        selected = min(candidates, key=lambda c: c["max_abs_diff"])
        selected["fallback"] = True
    else:
        selected = None

    out = {
        "reference": ref_path,
        "mode": args.mode,
        "delta": args.delta,
        "delta_gen": args.delta_gen,
        "retain_metrics": retain_metrics,
        "forget_metric": args.forget_metric,
        "selected": selected,
        "candidates": candidates,
    }
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    print(f"reference: {ref_path}")
    print(f"{'run':38s} {'epoch':8s} {'feas':5s} {'maxdiff':8s} "
          f"{'forget':8s} {'class':8s} {'gen':8s}")
    for c in sorted(candidates, key=lambda x: (not x["feasible"], x["max_abs_diff"])):
        vals = [v if v is not None else float("nan") for v in c["secondary"]]
        vals += [float("nan")] * (2 - len(vals))
        print(f"{os.path.basename(c['run']):38s} {c['epoch']:8s} "
              f"{str(c['feasible']):5s} {c['max_abs_diff']:8.2f} "
              f"{(c['forget'] if c['forget'] is not None else float('nan')):8.2f} "
              f"{vals[0]:8.2f} {vals[1]:8.3f}")
    if selected:
        print(f"selected: {selected['run']} / {selected['epoch']} "
              f"(fallback={selected['fallback']})")
        print(f"saved: {args.output}")


if __name__ == "__main__":
    main()

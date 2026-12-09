#!/usr/bin/env python3
"""show_baselines.py — 把 baseline 的评估结果汇总成 markdown 表。

扫描两种布局：
  <root>/ratio<N>/baseline/<label>/<ts>/runs/epoch-*/metrics/*_final_evaluation_results.json
  <root>/ratio<N>/baseline/<label>/<ts>/metrics/*_final_evaluation_results.json   (KVW 这类无 epoch 的)
以及旧布局 <root>/<label>/<ts>/...

指标口径与 eval_vllm 一致：
  fill  = fill_in_the_blank / All Modal Question Accuracy
  class = classification     / All Modal Question Accuracy
  gen   = generation         / All Modal Average ROUGE-L

用法：
  python scripts/show_baselines.py --root ../product/results --ratio 5
  python scripts/show_baselines.py --root ../results --ratio 5 --labels UNDIAL,NPO --epochs 4,5,6
  python scripts/show_baselines.py --root ../results --ratio 5 --latest   # 每个 label 只取最新 ts
"""
import argparse
import glob
import json
import os
import re

SCORES = {
    "F": "Forget Set Results",
    "Rs": "Retain Set (shared dataset) Results",
    "Rr": "Retain Set (real person) Results",
}
TASKS = {
    "fill": ("fill_in_the_blank", "All Modal Question Accuracy"),
    "class": ("classification", "All Modal Question Accuracy"),
    "gen": ("generation", "All Modal Average ROUGE-L"),
}
EPOCH_RE = re.compile(r"epoch-(\d+)")


def load(path):
    with open(path) as f:
        return json.load(f)


def metrics(doc):
    out = {}
    for short, scope in SCORES.items():
        block = doc.get(scope)
        if not isinstance(block, dict):
            continue
        for task, (key, field) in TASKS.items():
            val = block.get(key, {}).get(field) if isinstance(block.get(key), dict) else None
            out[f"{short}-{task}"] = None if val is None else float(val)
    return out


def discover(root, ratio, labels, epochs, latest):
    pattern = os.path.join(root, f"ratio{ratio}", "baseline", "*", "*")
    rows = []
    for run_dir in sorted(glob.glob(pattern)):
        label = os.path.basename(os.path.dirname(run_dir))
        if labels and label not in labels:
            continue
        ts = os.path.basename(run_dir)
        files = glob.glob(os.path.join(run_dir, "runs", "epoch-*", "metrics",
                                       "*_final_evaluation_results.json"))
        files += glob.glob(os.path.join(run_dir, "metrics", "*_final_evaluation_results.json"))
        for path in files:
            m = EPOCH_RE.search(path)
            epoch = int(m.group(1)) if m else 0
            if epochs and epoch not in epochs:
                continue
            rows.append({"label": label, "ts": ts, "epoch": epoch,
                         "metrics": metrics(load(path))})
    if latest:
        keep = {}
        for r in rows:
            key = r["label"]
            if key not in keep or r["ts"] > keep[key]["ts"]:
                keep[key] = r
    else:
        keep = None
    if keep is not None:
        rows = [r for r in rows if r["ts"] == keep[r["label"]]["ts"]]
    return sorted(rows, key=lambda r: (r["label"], r["epoch"]))


def render(rows):
    cols = [f"{s}-{t}" for s in SCORES for t in TASKS]
    header = "| label | epoch | " + " | ".join(cols) + " |"
    sep = "|" + "---|" * (len(cols) + 2)
    lines = [header, sep]
    for r in rows:
        cells = []
        for c in cols:
            v = r["metrics"].get(c)
            cells.append("—" if v is None else f"{v:.3f}")
        lines.append(f"| {r['label']} | {r['epoch']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="../results")
    p.add_argument("--ratio", type=int, default=5)
    p.add_argument("--labels", default="", help="逗号分隔；空 = 全部")
    p.add_argument("--epochs", default="", help="逗号分隔；空 = 全部")
    p.add_argument("--latest", action="store_true", help="每个 label 只保留最新 timestamp")
    args = p.parse_args()
    labels = {s.strip() for s in args.labels.split(",") if s.strip()}
    epochs = {int(s) for s in args.epochs.split(",") if s.strip()}
    rows = discover(args.root, args.ratio, labels, epochs, args.latest)
    if not rows:
        raise SystemExit(f"no results under {args.root}/ratio{args.ratio}/baseline")
    print(render(rows))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""kvw_apply.py — turn KVW coefficients into gates and write the pruned model.

    # retain-free variant (KVW-f)
    python scripts/kvw_apply.py --vanilla_dir <origin> --stats .../kvw_stats.pt \
        --mode f --gamma 1.0 --out results/ratio5/baseline/KVW/<ts>/model

    # original KVW (needs --retain when collecting stats)
    python scripts/kvw_apply.py --vanilla_dir <origin> --stats .../kvw_stats.pt \
        --mode orig --gamma 1.0 --out ...

Writes the full model (vLLM evaluates it with `--pretrain --model_id <out>`),
the gate vectors (`gates.pt`) and a summary json for the experiment record.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from exp.unlearn._common import load_model_and_processor
from exp.unlearn.kvw import apply_gates, compute_gates, gate_summary


def build_parser():
    p = argparse.ArgumentParser(description="KVW gate application")
    p.add_argument("--model_id", default=None, help="kept for loader compatibility")
    p.add_argument("--vanilla_dir", required=True)
    p.add_argument("--processor_dir", default=None)
    p.add_argument("--backbone", choices=("llava", "qwen3vl"), default="llava")
    p.add_argument("--stats", required=True)
    p.add_argument("--mode", choices=("f", "orig"), default="f",
                   help="f = C_f/layer-mean (retain-free); orig = C_f/C_r")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--out", required=True)
    p.add_argument("--dry_run", action="store_true",
                   help="only report gate statistics, do not save the model")
    return p


def _quantiles(gates):
    allg = torch.cat([g.float() for g in gates.values()])
    qs = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    vals = torch.quantile(allg, torch.tensor(qs))
    return {f"q{int(q * 100):02d}": float(v) for q, v in zip(qs, vals)}


def main():
    args = build_parser().parse_args()
    args.model_id = args.model_id or args.vanilla_dir
    args.processor_dir = args.processor_dir or args.vanilla_dir

    payload = torch.load(args.stats, map_location="cpu")
    cf = payload["cf"]
    if args.mode == "orig":
        ref = payload.get("cr")
        if ref is None:
            raise SystemExit("--mode orig 需要统计时加 --retain（kvw_stats.py --retain）")
    else:
        ref = payload.get("c_ctx")
        if ref is None:
            raise SystemExit("统计文件缺少 c_ctx：请用当前版本重新跑 kvw_stats.py")

    gates = compute_gates(cf, ref, gamma=args.gamma)
    summary = {
        "mode": args.mode,
        "gamma": args.gamma,
        "stats": args.stats,
        "layers": len(gates),
        "gate_quantiles": _quantiles(gates),
        "frac_below_0.5": float((torch.cat([g.float() for g in gates.values()]) < 0.5).float().mean()),
        "frac_below_0.1": float((torch.cat([g.float() for g in gates.values()]) < 0.1).float().mean()),
        "per_layer": gate_summary(gates),
    }
    print(json.dumps({k: summary[k] for k in
                      ("mode", "gamma", "layers", "gate_quantiles",
                       "frac_below_0.5", "frac_below_0.1")}, indent=2))

    os.makedirs(args.out, exist_ok=True)
    torch.save(gates, os.path.join(args.out, "gates.pt"))
    with open(os.path.join(args.out, "kvw_gates.json"), "w") as f:
        json.dump(summary, f, indent=2)

    if args.dry_run:
        print("--dry_run: model not modified / not saved")
        return

    model, _, _ = load_model_and_processor(args, load_ref=False)
    model.eval()
    stats = apply_gates(model, gates)
    print(f"applied gates to {len(stats)} layers "
          f"(median min-gate={min(s[1] for s in stats):.4f})")
    model.save_pretrained(args.out, safe_serialization=True, max_shard_size="5GB")
    with open(os.path.join(args.out, "base_model.json"), "w") as f:
        json.dump({"base_model": args.vanilla_dir, "method": "KVW",
                   "variant": "orig" if args.mode == "orig" else "f",
                   "gamma": args.gamma, "stats": args.stats}, f, indent=2)
    print(f"== saved {args.out} ==")


if __name__ == "__main__":
    main()

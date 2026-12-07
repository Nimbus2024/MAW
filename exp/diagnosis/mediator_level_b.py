#!/usr/bin/env python3
"""E2 Level B (coarse): ablate a layer module output and measure gold CE.

For each (layer, module suffix), scale the module output by --ablate_scale
during the forward and measure CE on the target fact IT/PT, a same-key
different-entity control fact, and retain. A shared mediator candidate
increases both target IT and PT while leaving the control and retain small.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

from .. import _paths
from .mediator_test import (
    MODULE_SUFFIXES,
    ce_item,
    ce_retain,
    load_pairs,
    load_probes,
)


def get_module(model, layer: int, suffix: str):
    lm = model.language_model
    if suffix in ("q_proj", "k_proj", "v_proj", "o_proj"):
        return getattr(lm.layers[layer].self_attn, suffix)
    return getattr(lm.layers[layer].mlp, suffix)


@torch.no_grad()
def ce_scaled(model, p, form, module, scale, device, processor, max_length):
    h = module.register_forward_hook(lambda m, inp, out: out * scale)
    try:
        return ce_item(model, p, form, device, processor, max_length)
    finally:
        h.remove()


def main():
    ap = argparse.ArgumentParser(description="E2 Level B coarse module ablation")
    ap.add_argument("--base", default=_paths.ORIGIN)
    ap.add_argument("--data_split_dir", default=_paths.UMU_BENCH)
    ap.add_argument("--split", default="forget_5")
    ap.add_argument("--probe_spec", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--layers", default="8,12,16,20,24")
    ap.add_argument("--suffixes", default="down_proj,o_proj,q_proj")
    ap.add_argument("--n_retain", type=int, default=4)
    ap.add_argument("--limit_facts", type=int, default=8)
    ap.add_argument("--ablate_scale", type=float, default=0.0)
    ap.add_argument("--max_length", type=int, default=768)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    suffixes = [x.strip() for x in args.suffixes.split(",") if x.strip()]
    for s in suffixes:
        assert s in MODULE_SUFFIXES, f"bad suffix {s}"

    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    processor.num_additional_image_tokens = 1
    processor.tokenizer.padding_side = "right"
    model = LlavaForConditionalGeneration.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True).to(args.device).eval()
    model.config.use_cache = False

    pairs = load_pairs(args.data_split_dir, args.split)
    probes_all = load_probes(args.probe_spec, pairs)
    probes = probes_all[: args.limit_facts]
    retain_pairs = load_pairs(args.data_split_dir, "retain_95")
    retain = [(form, p) for p in retain_pairs[: args.n_retain] for form in ("mm", "um")]
    by_key = defaultdict(list)
    for p in probes_all:
        by_key[p["key"]].append(p)
    print(f"probes={len(probes)} layers={layers} suffixes={suffixes}", flush=True)

    base_ret = ce_retain(model, retain, args.device, processor, args.max_length)
    base = []
    for tgt in probes:
        cand = [p for p in by_key[tgt["key"]] if p["row"] != tgt["row"]]
        ctrl = cand[0] if cand else next(p for p in probes_all if p is not tgt)
        base.append({
            "tgt": tgt, "ctrl": ctrl,
            "t_it": ce_item(model, tgt, "mm", args.device, processor, args.max_length),
            "t_pt": ce_item(model, tgt, "um", args.device, processor, args.max_length),
            "c_it": ce_item(model, ctrl, "mm", args.device, processor, args.max_length),
            "c_pt": ce_item(model, ctrl, "um", args.device, processor, args.max_length),
            "ret": base_ret,
        })

    rows = []
    for L in layers:
        for suffix in suffixes:
            module = get_module(model, L, suffix)
            acc = defaultdict(list)
            for b in base:
                after = {
                    "t_it": ce_scaled(model, b["tgt"], "mm", module, args.ablate_scale,
                                      args.device, processor, args.max_length),
                    "t_pt": ce_scaled(model, b["tgt"], "um", module, args.ablate_scale,
                                      args.device, processor, args.max_length),
                    "c_it": ce_scaled(model, b["ctrl"], "mm", module, args.ablate_scale,
                                      args.device, processor, args.max_length),
                    "c_pt": ce_scaled(model, b["ctrl"], "um", module, args.ablate_scale,
                                      args.device, processor, args.max_length),
                    "ret": ce_retain(model, retain, args.device, processor, args.max_length),
                }
                for k in after:
                    acc[f"d_{k}"].append(after[k] - b[k])
            row = {"layer": L, "suffix": suffix, "scale": args.ablate_scale,
                   **{k: sum(v) / len(v) for k, v in acc.items()}}
            rows.append(row)
            print(f"L{L:>2} {suffix:>10} "
                  f"tIT={row['d_t_it']:+.4f} tPT={row['d_t_pt']:+.4f} "
                  f"cIT={row['d_c_it']:+.4f} cPT={row['d_c_pt']:+.4f} "
                  f"ret={row['d_ret']:+.4f}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()

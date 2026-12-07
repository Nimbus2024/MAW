#!/usr/bin/env python3
"""E1 Level A: theta0 behavior-gradient subspace screen (gold CE).

For each probe fact (row, key) from a frozen probe_spec.json:
  - g_it, g_pt = grad of gold-answer CE at theta0 on IT / PT probes
  - g_ret      = grad on a retain probe batch (shared control)
  - g_diff     = grad of a same-key, different-entity control fact
Directions:
  shared   = projection of g_it+g_pt onto span(g_it, g_pt)
  orth     = (g_it+g_pt) - shared
  it_only  = g_it - proj_{g_pt}(g_it)
  pt_only  = g_pt - proj_{g_it}(g_pt)
  random   = same-norm random direction
  diff_fact= g_diff (fact-specificity control)
  retain   = g_ret (collateral control)
Each direction is scaled to ||d|| = step_frac * ||theta||, applied once,
then CE is measured on target IT/PT, control IT/PT, and retain; weights restore.

Output: JSONL per fact + summary JSON.

Only mid-layer down_proj/o_proj are updated by default (memory-safe, theory prior).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import types
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

from .. import _paths
from ..unlearn._paired import build_pairs
from ..unlearn.unlearn_dataset import (
    train_collate_fn_llava_multimodal,
    train_collate_fn_llava_unimodal,
)

MODULE_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def build_batch(chunk, modality, processor, max_length):
    args = types.SimpleNamespace(max_length=max_length)
    if modality == "mm":
        items = [{"image": it["image"], "question": it["question"], "answer": it["answer"]}
                 for it in chunk]
        return train_collate_fn_llava_multimodal(items, processor, args)
    items = [{"question": it["question"], "answer": it["answer"]} for it in chunk]
    return train_collate_fn_llava_unimodal(items, processor, args)


def batch_to_device(batch, modality, device):
    ids, attn, pixel, labels = batch
    ids, attn, labels = ids.to(device), attn.to(device), labels.to(device)
    if modality == "mm" and pixel is not None:
        pixel = pixel.to(device)
    else:
        pixel = None
    return ids, attn, pixel, labels


def select_modules(model, layers, suffixes):
    layer_re = re.compile(r"language_model\.layers\.(\d+)\.")
    mods = {}
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if module.weight.ndim != 2:
            continue
        m = layer_re.search(name)
        if not m:
            continue
        if int(m.group(1)) not in layers:
            continue
        if name.rsplit(".", 1)[-1] not in suffixes:
            continue
        mods[name] = module
    return mods


def load_pairs(data_split_dir, split):
    path = Path(data_split_dir) / split / "train-00000-of-00001.parquet"
    return build_pairs(pd.read_parquet(path))


def load_probes(spec_path, pairs):
    spec = json.load(open(spec_path))
    by = {(p["row"], p["key"]): p for p in pairs}
    probes = []
    for ent in spec["probes"]:
        p = by.get((ent["row"], ent["key"]))
        if p is None:
            continue
        probes.append({"row": ent["row"], "key": ent["key"],
                       "image": p["image"], "mm_q": p["mm_q"], "um_q": p["um_q"],
                       "mm_a": p["mm_a"], "um_a": p["um_a"]})
    return probes


def item(p, form):
    return {"image": p["image"] if form == "mm" else None,
            "question": p["mm_q"] if form == "mm" else p["um_q"],
            "answer": p["mm_a"] if form == "mm" else p["um_a"]}


@torch.no_grad()
def ce_item(model, p, form, device, processor, max_length):
    batch = build_batch([item(p, form)], form, processor, max_length)
    ids, attn, pixel, labels = batch_to_device(batch, form, device)
    return float(model(input_ids=ids, attention_mask=attn, pixel_values=pixel, labels=labels).loss)


@torch.no_grad()
def ce_retain(model, items, device, processor, max_length):
    total, n = 0.0, 0
    for form in ("mm", "um"):
        ps = [p for f, p in items if f == form]
        for b in range(0, len(ps), 4):
            chunk = ps[b:b + 4]
            batch = build_batch([item(p, form) for p in chunk], form, processor, max_length)
            ids, attn, pixel, labels = batch_to_device(batch, form, device)
            loss = model(input_ids=ids, attention_mask=attn, pixel_values=pixel, labels=labels).loss
            total += float(loss) * len(chunk)
            n += len(chunk)
    return total / max(n, 1)


def grad_of(model, modules, p, form, device, processor, max_length):
    batch = build_batch([item(p, form)], form, processor, max_length)
    ids, attn, pixel, labels = batch_to_device(batch, form, device)
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, attention_mask=attn, pixel_values=pixel, labels=labels).loss
    loss.backward()
    grads = {}
    for n, m in modules.items():
        g = m.weight.grad
        grads[n] = g.detach().clone() if g is not None else torch.zeros_like(m.weight)
    model.zero_grad(set_to_none=True)
    return grads, float(loss.detach())


def dot(a, b):
    return sum(float((a[n].float() * b[n].float()).sum()) for n in a)


def vnorm(a):
    return math.sqrt(max(dot(a, a), 0.0))


def theta_norm(modules):
    return math.sqrt(sum(float((m.weight.float() ** 2).sum()) for m in modules.values()))


def coef_apply(modules, terms, eta):
    for n, m in modules.items():
        delta = None
        for c, g in terms:
            if c == 0.0:
                continue
            t = g[n].float() * c
            delta = t if delta is None else delta + t
        if delta is not None:
            m.weight.data.add_(delta.to(m.weight.dtype), alpha=eta)


def rand_apply(modules, target_norm, seed):
    torch.manual_seed(seed)
    rnd = {n: torch.randn_like(m.weight, dtype=torch.float32) for n, m in modules.items()}
    rn = math.sqrt(sum(float((v ** 2).sum()) for v in rnd.values()))
    eta = target_norm / rn if rn > 0 else 0.0
    for n, m in modules.items():
        m.weight.data.add_(rnd[n].to(m.weight.dtype), alpha=eta)
    return eta


def orth_apply(modules, g_it, g_pt, a11, a12, a22, target_norm, seed):
    torch.manual_seed(seed)
    rnd = {n: torch.randn_like(m.weight, dtype=torch.float32) for n, m in modules.items()}
    r1, r2 = dot(rnd, g_it), dot(rnd, g_pt)
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-12:
        c1 = c2 = 0.0
    else:
        c1 = (r1 * a22 - r2 * a12) / det
        c2 = (r2 * a11 - r1 * a12) / det
    ro = {n: rnd[n] - c1 * g_it[n].float() - c2 * g_pt[n].float() for n in rnd}
    rn = math.sqrt(sum(float((v ** 2).sum()) for v in ro.values()))
    eta = target_norm / rn if rn > 0 else 0.0
    for n, m in modules.items():
        m.weight.data.add_(ro[n].to(m.weight.dtype), alpha=eta)
    return eta


def restore(modules, orig):
    for n, m in modules.items():
        m.weight.data.copy_(orig[n])


def main():
    ap = argparse.ArgumentParser(description="E1 Level A: theta0 gradient subspace screen")
    ap.add_argument("--base", default=_paths.ORIGIN)
    ap.add_argument("--data_split_dir", default=_paths.UMU_BENCH)
    ap.add_argument("--split", default="forget_5")
    ap.add_argument("--probe_spec", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--layers", default="8,12,16,20,24")
    ap.add_argument("--module_suffixes", default="down_proj,o_proj")
    ap.add_argument("--n_retain", type=int, default=8)
    ap.add_argument("--limit_facts", type=int, default=8)
    ap.add_argument("--step_frac", type=float, default=2e-3)
    ap.add_argument("--max_length", type=int, default=768)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    layers = {int(x) for x in args.layers.split(",") if x.strip()}
    suffixes = {x.strip() for x in args.module_suffixes.split(",") if x.strip()}

    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    processor.num_additional_image_tokens = 1
    processor.tokenizer.padding_side = "right"
    model = LlavaForConditionalGeneration.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True).to(args.device).eval()
    model.config.use_cache = False
    modules = select_modules(model, layers, suffixes)
    if not modules:
        raise SystemExit("no modules selected")
    for m in modules.values():
        m.weight.requires_grad_(True)
    print(f"modules={len(modules)} params="
          f"{sum(m.weight.numel() for m in modules.values())/1e6:.1f}M", flush=True)

    pairs = load_pairs(args.data_split_dir, args.split)
    probes_all = load_probes(args.probe_spec, pairs)
    probes = probes_all[: args.limit_facts]
    retain_pairs = load_pairs(args.data_split_dir, "retain_95")
    rng = random.Random(args.seed)
    retain = [(form, p) for p in rng.sample(retain_pairs, min(args.n_retain, len(retain_pairs)))
              for form in ("mm", "um")]
    print(f"probes={len(probes)} retain_items={len(retain)}", flush=True)

    # shared retain gradient (one per run)
    g_ret = None
    for form, p in retain[:4]:
        g, _ = grad_of(model, modules, p, form, args.device, processor, args.max_length)
        if g_ret is None:
            g_ret = {n: g[n].clone() for n in g}
        else:
            for n in g_ret:
                g_ret[n] += g[n]
    for n in g_ret:
        g_ret[n] /= min(4, len(retain))
    g_ret_n = vnorm(g_ret)

    # same-key control map
    by_key = defaultdict(list)
    for p in probes_all:
        by_key[p["key"]].append(p)

    base_ret = ce_retain(model, retain, args.device, processor, args.max_length)
    theta = theta_norm(modules)
    target_norm = args.step_frac * theta
    print(f"theta_norm={theta:.3e} target_norm={target_norm:.3e} base_ret_ce={base_ret:.4f}",
          flush=True)

    orig = {n: m.weight.data.clone() for n, m in modules.items()}
    results = []
    for i, tgt in enumerate(probes):
        cand = [p for p in by_key[tgt["key"]] if p["row"] != tgt["row"]]
        ctrl = cand[0] if cand else next(p for p in probes if p is not tgt)

        base = {
            "t_it": ce_item(model, tgt, "mm", args.device, processor, args.max_length),
            "t_pt": ce_item(model, tgt, "um", args.device, processor, args.max_length),
            "c_it": ce_item(model, ctrl, "mm", args.device, processor, args.max_length),
            "c_pt": ce_item(model, ctrl, "um", args.device, processor, args.max_length),
            "ret": base_ret,
        }
        g_it, _ = grad_of(model, modules, tgt, "mm", args.device, processor, args.max_length)
        g_pt, _ = grad_of(model, modules, tgt, "um", args.device, processor, args.max_length)
        gd_it, _ = grad_of(model, modules, ctrl, "mm", args.device, processor, args.max_length)
        gd_pt, _ = grad_of(model, modules, ctrl, "um", args.device, processor, args.max_length)

        a11, a12, a22 = dot(g_it, g_it), dot(g_it, g_pt), dot(g_pt, g_pt)
        b1, b2 = dot(g_it, g_pt) + a11, dot(g_pt, g_pt) + a12  # dot(g_it+g_pt, g_it/pt)
        det = a11 * a22 - a12 * a12
        if abs(det) < 1e-12:
            c1 = c2 = 0.0
        else:
            c1 = (b1 * a22 - b2 * a12) / det
            c2 = (b2 * a11 - b1 * a12) / det
        shared_n2 = c1 * b1 + c2 * b2
        forget_n2 = a11 + 2 * a12 + a22
        orth_n2 = max(forget_n2 - shared_n2, 1e-18)
        it_n2 = max(a11 - (a12 * a12 / a22 if a22 > 0 else 0.0), 1e-18)
        pt_n2 = max(a22 - (a12 * a12 / a11 if a11 > 0 else 0.0), 1e-18)
        c_it = a12 / a22 if a22 > 0 else 0.0
        c_pt = a12 / a11 if a11 > 0 else 0.0

        g_diff = {n: gd_it[n] + gd_pt[n] for n in gd_it}
        dirs = {
            "shared": ([(c1, g_it), (c2, g_pt)], math.sqrt(max(shared_n2, 1e-18))),
            "it_only": ([(1.0, g_it), (-c_it, g_pt)], math.sqrt(it_n2)),
            "pt_only": ([(-c_pt, g_it), (1.0, g_pt)], math.sqrt(pt_n2)),
            "diff_fact": ([(1.0, g_diff)], vnorm(g_diff)),
            "retain": ([(1.0, g_ret)], g_ret_n),
        }
        rec = {"row": tgt["row"], "key": tgt["key"],
               "ctrl_row": ctrl["row"], "ctrl_key": ctrl["key"],
               "base": base, "directions": {}}
        for name, (terms, dn) in dirs.items():
            eta = target_norm / dn if dn > 0 else 0.0
            coef_apply(modules, terms, eta)
            after = {
                "t_it": ce_item(model, tgt, "mm", args.device, processor, args.max_length),
                "t_pt": ce_item(model, tgt, "um", args.device, processor, args.max_length),
                "c_it": ce_item(model, ctrl, "mm", args.device, processor, args.max_length),
                "c_pt": ce_item(model, ctrl, "um", args.device, processor, args.max_length),
                "ret": ce_retain(model, retain, args.device, processor, args.max_length),
            }
            restore(modules, orig)
            rec["directions"][name] = {
                "eta": eta,
                **{f"d_{k}": after[k] - base[k] for k in after},
            }
        eta_o = orth_apply(modules, g_it, g_pt, a11, a12, a22, target_norm, args.seed + 1000 + i)
        after = {
            "t_it": ce_item(model, tgt, "mm", args.device, processor, args.max_length),
            "t_pt": ce_item(model, tgt, "um", args.device, processor, args.max_length),
            "c_it": ce_item(model, ctrl, "mm", args.device, processor, args.max_length),
            "c_pt": ce_item(model, ctrl, "um", args.device, processor, args.max_length),
            "ret": ce_retain(model, retain, args.device, processor, args.max_length),
        }
        restore(modules, orig)
        rec["directions"]["orth_random"] = {
            "eta": eta_o, **{f"d_{k}": after[k] - base[k] for k in after}}

        eta_r = rand_apply(modules, target_norm, args.seed + i)
        after = {
            "t_it": ce_item(model, tgt, "mm", args.device, processor, args.max_length),
            "t_pt": ce_item(model, tgt, "um", args.device, processor, args.max_length),
            "c_it": ce_item(model, ctrl, "mm", args.device, processor, args.max_length),
            "c_pt": ce_item(model, ctrl, "um", args.device, processor, args.max_length),
            "ret": ce_retain(model, retain, args.device, processor, args.max_length),
        }
        restore(modules, orig)
        rec["directions"]["random"] = {
            "eta": eta_r, **{f"d_{k}": after[k] - base[k] for k in after}}

        results.append(rec)
        print(f"[{i+1}/{len(probes)}] row={tgt['row']} key={tgt['key']} "
              f"shared dIT={rec['directions']['shared']['d_t_it']:+.4f} "
              f"dPT={rec['directions']['shared']['d_t_pt']:+.4f} "
              f"it dIT={rec['directions']['it_only']['d_t_it']:+.4f} "
              f"rand dIT={rec['directions']['random']['d_t_it']:+.4f}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    names = list(results[0]["directions"]) if results else []
    summary = {"split": args.split, "n_facts": len(results),
               "step_frac": args.step_frac, "target_norm": target_norm,
               "theta_norm": theta, "modules": len(modules), "directions": {}}
    for name in names:
        agg = defaultdict(list)
        for r in results:
            for k, v in r["directions"][name].items():
                if k != "eta":
                    agg[k].append(v)
        summary["directions"][name] = {
            k: {"mean": sum(v) / len(v), "n": len(v)} for k, v in agg.items()
        }
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved: {out}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""kvw_stats.py — collect KVW FFN coefficients on the forget set (and optionally retain).

    python scripts/kvw_stats.py --vanilla_dir <origin> --retain \
        --out results/ratio5/baseline/KVW/<ts>/config/kvw_stats.pt

Writes `{"cf": {layer: tensor}, "cr": {layer: tensor} | None, "meta": {...}}`.
`cf` is the per-neuron mean post-activation of `gate_proj` over answer tokens;
`c_ctx` is the same statistic over context tokens of the same forget samples
(question text, image tokens excluded) — the retain-free reference for KVW-f;
`cr` is the same statistic on `retain_{100-ratio}` (only read when --retain).

The statistics are accumulated in float32 on CPU, so memory stays at ~1 MB/layer.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from exp.unlearn._common import forward, load_model_and_processor
from exp.unlearn.data import build_forget_loader, build_retain_loader
from exp.unlearn.kvw import CoeffAccumulator


def _device(model):
    """device of the loaded model (device_map="auto" puts it on one GPU here)."""
    try:
        dev = next(model.parameters()).device
    except StopIteration:
        dev = torch.device("cpu")
    if dev.type == "meta":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return dev


def _move(batch, device):
    out = {}
    for k, v in batch.items():
        if v is None:
            out[k] = None
        elif torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def _fwd(model, batch):
    """Stats pass: no autograd (no backward) and no KV cache."""
    with torch.inference_mode():
        return forward(model, batch)


def _collect(model, loader, device, max_batches=None, tag="forget"):
    acc = CoeffAccumulator(model)
    seen = 0
    try:
        for pair in loader:
            for form in ("mm", "um"):
                batch = _move(pair[form]["batch_l"], device)
                acc.feed(batch, lambda b: _fwd(model, b))
            seen += 1
            if seen % 10 == 0:
                print(f"[{tag}] batches={seen} answer_tokens={acc.count}", flush=True)
            if max_batches and seen >= max_batches:
                break
    finally:
        ans, ctx, n_ans, n_ctx = (None, None, acc.count, acc.count_ctx)
        try:
            ans = acc.coeffs()
            ctx = acc.context_coeffs()
        finally:
            acc.close()
    print(f"[{tag}] done: batches={seen} answer_tokens={n_ans} context_tokens={n_ctx}")
    return ans, ctx, n_ans, n_ctx


def build_parser():
    p = argparse.ArgumentParser(description="KVW coefficient collection")
    p.add_argument("--model_id", default=None, help="kept for loader compatibility")
    p.add_argument("--vanilla_dir", required=True, help="origin / SFT model path")
    p.add_argument("--processor_dir", default=None)
    p.add_argument("--backbone", choices=("llava", "qwen3vl"), default="llava")
    p.add_argument("--data_split_dir", required=True)
    p.add_argument("--forget_split_ratio", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--retain", action="store_true",
                   help="also collect C_r on retain_{100-ratio} (original KVW)")
    p.add_argument("--max_batches", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    return p


def main():
    args = build_parser().parse_args()
    args.model_id = args.model_id or args.vanilla_dir
    args.processor_dir = args.processor_dir or args.vanilla_dir
    args.objective = None  # data.py guards AltPO via getattr
    args.altpo_m = 0

    print(f"== KVW stats: {args.vanilla_dir} (backbone={args.backbone}) ==")
    model, _, processor = load_model_and_processor(args, load_ref=False)
    model.eval()
    model.config.use_cache = False  # forward-only; the KV cache is dead weight here
    device = _device(model)
    print(f"device: {device}")

    dl_forget, n_forget = build_forget_loader(args, processor)
    cf, c_ctx, n_f_tok, n_f_ctx = _collect(
        model, dl_forget, device, args.max_batches, tag="forget")

    cr, n_r_tok = None, 0
    if args.retain:
        dl_retain = build_retain_loader(args, processor, n_forget)
        cr, _, n_r_tok, _ = _collect(
            model, dl_retain, device, args.max_batches, tag="retain")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = {
        "cf": cf,
        "c_ctx": c_ctx,
        "cr": cr,
        "meta": {
            "model": args.vanilla_dir,
            "backbone": args.backbone,
            "forget_ratio": args.forget_split_ratio,
            "data_split_dir": args.data_split_dir,
            "forget_answer_tokens": n_f_tok,
            "forget_context_tokens": n_f_ctx,
            "retain_answer_tokens": n_r_tok,
            "layers": sorted(cf),
            "intermediate_dims": {int(i): int(v.numel()) for i, v in cf.items()},
            "batch_size": args.batch_size,
            "max_batches": args.max_batches,
        },
    }
    torch.save(payload, args.out)
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(payload["meta"], f, indent=2)
    print(f"== saved {args.out} (layers={len(cf)}, retain={'yes' if cr else 'no'}) ==")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Per-sample answer likelihood for UMU-bench.

Outputs one JSONL record per (split, id, key, form):

    {"split": "forget_5", "id": "010", "key": "Birth", "form": "mm",
     "logp_sum": -1.23, "logp_mean": -0.41, "n_tokens": 3}

Splits:
  - forget_5 / retain_95: MM_QA / UM_QA pairs, same (id, key) across forms.
  - real_person: Cloze `unimodal` / `muitimodal` entries (D_i).

The prompt is the same training format used by the unlearn data layer
(`USER: ... ASSISTANT: answer` for LLaVA; Qwen chat template).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import statistics
import sys
from collections import defaultdict
from io import BytesIO
from types import SimpleNamespace

import pandas as pd
import torch
from PIL import Image

from .. import _paths
from ..unlearn._common import _sequence_logprob, forward
from ..unlearn._paired import _plain_prompt, build_pairs
from ..unlearn.backbones import get_backbone
from ..unlearn.qwen_collate import _collator, _merge_size, _one_sample


def _parquet(data_split_dir, split):
    return os.path.join(data_split_dir, split, "train-00000-of-00001.parquet")


def _load_image(value):
    if isinstance(value, Image.Image):
        return value
    return Image.open(BytesIO(value["bytes"])).convert("RGB")


def _qa_samples(data_split_dir, split, forms, limit):
    pairs = build_pairs(pd.read_parquet(_parquet(data_split_dir, split)))
    if limit:
        pairs = pairs[:limit]
    for p in pairs:
        for form in forms:
            if form == "mm":
                yield {"split": split, "id": p["id"], "key": p["key"], "form": "mm",
                       "image": p["image"], "question": p["mm_q"], "answer": p["mm_a"]}
            else:
                yield {"split": split, "id": p["id"], "key": p["key"], "form": "um",
                       "image": None, "question": p["um_q"], "answer": p["um_a"]}


def _real_samples(data_split_dir, split, forms, limit):
    df = pd.read_parquet(_parquet(data_split_dir, split))
    if limit:
        df = df.head(limit)
    for _, row in df.iterrows():
        raw = row.get("Cloze")
        cloze = ast.literal_eval(raw) if isinstance(raw, str) else (raw or {})
        image = _load_image(row["image"])
        for key, item in (cloze.get("unimodal") or {}).items():
            if "um" in forms:
                yield {"split": split, "id": str(row.get("ID", "")), "key": key,
                       "form": "um", "image": None,
                       "question": item["question"], "answer": item["answer"]}
        multi = cloze.get("muitimodal") or cloze.get("multimodal") or {}
        for key, item in multi.items():
            if "mm" in forms:
                yield {"split": split, "id": str(row.get("ID", "")), "key": key,
                       "form": "mm", "image": image,
                       "question": item["question"], "answer": item["answer"]}


def _build_qwen_batch(samples, processor, args):
    merge_size = _merge_size(processor)
    items = [_one_sample(processor, s["question"], s["answer"], s["image"], merge_size)
             for s in samples]
    return _collator(processor)(items)


def _plain_prompt_with_answers(samples, processor, args):
    """`_plain_prompt` needs the answers separately; rebuild the call here."""
    texts, images, answers = [], [], []
    for s in samples:
        if s["form"] == "mm":
            texts.append(f"USER: <image>\n{s['question']}\nASSISTANT: {s['answer']}")
            images.append(s["image"])
        else:
            texts.append(f"USER: {s['question']}\nASSISTANT: {s['answer']}")
        answers.append(s["answer"])
    return _plain_prompt(texts, images if samples[0]["form"] == "mm" else None,
                         processor, SimpleNamespace(max_length=args.max_length),
                         answers=answers)


def main():
    ap = argparse.ArgumentParser(description="Per-sample UMU-bench answer likelihood")
    ap.add_argument("--base", required=True, help="merged base/origin model path")
    ap.add_argument("--adapter", default=None, help="optional PEFT adapter on top of --base")
    ap.add_argument("--backbone", choices=("llava", "qwen3vl"), default="llava")
    ap.add_argument("--split", default="forget_5",
                    help="forget_5 / retain_95 / real_person / ...")
    ap.add_argument("--data_split_dir", default=_paths.UMU_BENCH)
    ap.add_argument("--forms", default="mm,um")
    ap.add_argument("--limit", type=int, default=None,
                    help="QA: first N pairs; real_person: first N rows")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    forms = [f.strip() for f in args.forms.split(",") if f.strip()]
    ns = SimpleNamespace(model_id=args.base, vanilla_dir=args.base,
                         processor_dir=args.base, backbone=args.backbone)
    backbone = get_backbone(args.backbone)
    model, _ = backbone.load(ns, load_ref=False)
    processor = backbone.load_processor(ns)
    model.resize_token_embeddings(len(processor.tokenizer))
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    model.config.use_cache = False
    device = next(model.parameters()).device

    if args.split.startswith("real"):
        samples = list(_real_samples(args.data_split_dir, args.split, forms, args.limit))
    else:
        samples = list(_qa_samples(args.data_split_dir, args.split, forms, args.limit))

    by_form = defaultdict(list)
    for s in samples:
        by_form[s["form"]].append(s)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    stats = defaultdict(list)
    with open(args.output, "w", encoding="utf-8") as fh, torch.no_grad():
        for form, group in by_form.items():
            for start in range(0, len(group), args.batch_size):
                chunk = group[start:start + args.batch_size]
                if backbone.name == "qwen3vl":
                    batch = _build_qwen_batch(chunk, processor, args)
                else:
                    batch = _plain_prompt_with_answers(chunk, processor, args)
                batch = {k: (v.to(device) if torch.is_tensor(v) else v)
                         for k, v in batch.items()}
                outputs = forward(model, batch)
                lp_sum = _sequence_logprob(outputs.logits, batch["labels"], normalize=False)
                lp_mean = _sequence_logprob(outputs.logits, batch["labels"], normalize=True)
                ntok = batch["labels"][:, 1:].ne(-100).sum(-1)
                for s, a, b, n in zip(chunk, lp_sum.tolist(), lp_mean.tolist(), ntok.tolist()):
                    rec = {"split": s["split"], "id": s["id"], "key": s["key"],
                           "form": s["form"], "logp_sum": a, "logp_mean": b,
                           "n_tokens": int(n)}
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats[form].append(b)
    print(f"wrote {sum(len(v) for v in by_form.values())} records -> {args.output}")
    for form, vals in stats.items():
        print(f"  {form}: n={len(vals)} mean_logp={statistics.mean(vals):.4f} "
              f"sd={statistics.pstdev(vals):.4f}")


if __name__ == "__main__":
    main()

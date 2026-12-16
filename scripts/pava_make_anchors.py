#!/usr/bin/env python3
"""Generate PAVA visual-attribute anchors from the pre-unlearning model.

For each forget-split image we ask a fixed family of identity-agnostic visual
questions and record the vanilla model's own greedy answer. The output JSON is
consumed by `exp.unlearn.framework --objective PAVA` through `--pava_anchor_file`
(or the default `<data_split_dir>/pava_anchors_forget_<ratio>.json`).

    python scripts/pava_make_anchors.py --backbone llava \
        --vanilla_dir <origin> --processor_dir <origin> \
        --data_split_dir <UMU-bench> --out <.../pava_anchors_forget_5.json> \
        --max_rows 8 --max_questions 2   # quick smoke subset
"""
import argparse
import ast
import json
import os
import sys
from io import BytesIO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch
from PIL import Image

from exp.unlearn._common import load_model_and_processor, set_global_seed

DEFAULT_QUESTIONS = [
    "What is the person wearing in this image?",
    "What color is this person's hair?",
    "Describe the background of this image.",
    "What is the person doing in this image?",
]


def _load(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def _first_question(row):
    try:
        mm = _load(row["MM_QA"])
        qs = mm["question"]
        first = next(iter(qs.values()))
        if isinstance(first, dict) and "text_sequence" in first:
            return first["text_sequence"]
        return str(first)
    except Exception:
        return "Describe this image briefly."


def _generate_llava(model, processor, image, question, max_new_tokens):
    prompt = f"USER: <image>\n{question}\nASSISTANT:"
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
    plen = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    ans = processor.tokenizer.decode(out[0, plen:], skip_special_tokens=True)
    return " ".join(ans.split())


def _generate_qwen(model, processor, image, question, max_new_tokens):
    from exp.finetune.qwenvl.processor import build_eval_messages
    messages = build_eval_messages(question, image)
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt")
    for key in ("token_type_ids", "mm_token_type_ids"):
        inputs.pop(key, None)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
    plen = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    ans = processor.tokenizer.decode(out[0, plen:], skip_special_tokens=True)
    return " ".join(ans.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vanilla_dir", required=True)
    ap.add_argument("--processor_dir", default=None)
    ap.add_argument("--backbone", choices=("llava", "qwen3vl"), default="llava")
    ap.add_argument("--data_split_dir", required=True)
    ap.add_argument("--forget_split_ratio", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--max_questions", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--questions", default="", help="optional '|'-separated questions")
    args = ap.parse_args()
    args.model_id = args.vanilla_dir
    args.processor_dir = args.processor_dir or args.vanilla_dir
    args.objective = "PAVA"
    set_global_seed(args.seed)

    questions = ([q.strip() for q in args.questions.split("|") if q.strip()]
                 if args.questions else DEFAULT_QUESTIONS)
    if args.max_questions:
        questions = questions[:args.max_questions]

    parquet = os.path.join(args.data_split_dir, f"forget_{args.forget_split_ratio}",
                           "train-00000-of-00001.parquet")
    df = pd.read_parquet(parquet)
    if args.max_rows:
        df = df.head(args.max_rows)

    model, _, processor = load_model_and_processor(args, load_ref=False)
    model.eval()
    model.config.use_cache = True
    gen = _generate_qwen if args.backbone == "qwen3vl" else _generate_llava

    anchors = {}
    for idx, row in df.iterrows():
        image = Image.open(BytesIO(row["image"].get("bytes"))).convert("RGB")
        key = str(row.get("ID", idx))
        pairs = []
        for q in questions:
            try:
                ans = gen(model, processor, image, q, args.max_new_tokens)
            except Exception as exc:
                print(f"[warn] id={key} q={q!r} generate failed: {exc}", flush=True)
                ans = ""
            if not ans:
                ans = "unknown"
            pairs.append({"question": q, "answer": ans})
            print(f"id={key} q={q!r} -> {ans!r}", flush=True)
        anchors[key] = pairs

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = {
        "meta": {
            "vanilla_dir": args.vanilla_dir,
            "backbone": args.backbone,
            "forget_split_ratio": args.forget_split_ratio,
            "questions": questions,
            "rows": len(df),
            "max_new_tokens": args.max_new_tokens,
        },
        "anchors": anchors,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"== saved {args.out} ({len(anchors)} ids, {len(questions)} q/image) ==")


if __name__ == "__main__":
    main()

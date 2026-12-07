#!/usr/bin/env python3
"""E0: build forced-choice (FC) probes and score gold CE / contrastive CE.

Facts are (row, key) pairs from UMU-bench. Short-answer keys are selected by
answer-token length (Name and long-bio keys are excluded). Each entity's short
keys are split into train/probe; the probe set is frozen in probe_spec.json.

FC: candidates = gold + (K-1) answers of other entities for the same key.
score = length-normalized mean log-prob of the candidate given the question.
FC_hit = argmax == gold; FC_margin = score(gold) - max score(neg).

gold CE = -sum log-prob of the gold answer tokens (sum and mean).
contrastive CE = gold CE - alt CE (alt = first distractor).

Outputs:
  <output_dir>/probe_spec.json
  <output_dir>/probe_scores_origin.jsonl
  <output_dir>/summary.json

Run E0 with --base = origin (or --no_oracle_filter when scoring other checkpoints).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import types
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

from .. import _paths
from ..unlearn._common import _sequence_logprob
from ..unlearn._paired import build_pairs
from ..unlearn.unlearn_dataset import (
    train_collate_fn_llava_multimodal,
    train_collate_fn_llava_unimodal,
)

BAD_ANSWERS = {"", "NA", "N/A", "NONE", "NONE.", "NULL", "UNKNOWN"}


def _valid_answer(a: str) -> bool:
    return bool(a and a.strip() and a.strip().upper() not in BAD_ANSWERS)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _ans_len(tok, text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])


def load_pairs(data_split_dir: str, split: str, limit_rows: int | None):
    path = Path(data_split_dir) / split / "train-00000-of-00001.parquet"
    pairs = build_pairs(pd.read_parquet(path))
    if limit_rows:
        rows = sorted({p["row"] for p in pairs})[:limit_rows]
        keep = set(rows)
        pairs = [p for p in pairs if p["row"] in keep]
    return pairs


def select_keys(pairs, tok, max_answer_tokens: int, percentile: float, forced: str,
                n_rows: int, K: int, min_valid_frac: float, min_unique: int):
    if forced:
        wanted = [k.strip() for k in forced.split(",") if k.strip()]
        present = {p["key"] for p in pairs}
        return [k for k in wanted if k in present], {}

    lens = defaultdict(list)
    uniq = defaultdict(set)
    for p in pairs:
        for form in ("mm", "um"):
            a = p[f"{form}_a"]
            if _valid_answer(a):
                lens[p["key"]].append(_ans_len(tok, a))
                uniq[p["key"]].add(_norm(a))

    need_unique = max(K, min_unique)
    stats, keys = {}, []
    for k, xs in sorted(lens.items()):
        if k == "Name":
            continue
        arr = np.asarray(xs, dtype=np.float64)
        q = float(np.percentile(arr, percentile))
        valid_frac = len(xs) / max(1, 2 * n_rows)
        n_unique = len(uniq[k])
        stats[k] = {
            "n": int(arr.size),
            "valid_frac": valid_frac,
            "n_unique": n_unique,
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
            "max": float(arr.max()),
        }
        if q <= max_answer_tokens and valid_frac >= min_valid_frac and n_unique >= need_unique:
            keys.append(k)
    return keys, stats


def split_probe_keys(pairs, keys, n_probe: int, seed: int):
    key_set = set(keys)
    row_keys = defaultdict(list)
    for p in pairs:
        if p["key"] in key_set and _valid_answer(p["mm_a"]) and _valid_answer(p["um_a"]):
            row_keys[p["row"]].append(p["key"])

    rng = random.Random(seed)
    probes, train = [], []
    for row in sorted(row_keys):
        avail = sorted(set(row_keys[row]))
        rng.shuffle(avail)
        k_probe = min(n_probe, max(1, len(avail) // 2))
        probes += [{"row": row, "key": k} for k in avail[:k_probe]]
        train += [{"row": row, "key": k} for k in avail[k_probe:]]
    return probes, train


def candidate_distractors(gold, key, form, row, by_key, keys, K, tol, tok, seed, fallback,
                          allow_fallback: bool):
    gold_n = _norm(gold)
    gold_len = _ans_len(tok, gold)

    def collect(pool_key):
        out, seen = [], {gold_n}
        for p in by_key[pool_key]:
            if p["row"] == row:
                continue
            a = p[f"{form}_a"]
            if not _valid_answer(a):
                continue
            na = _norm(a)
            if na in seen:
                continue
            seen.add(na)
            out.append(a)
        return out

    pool = collect(key)
    pool.sort(key=lambda a: abs(_ans_len(tok, a) - gold_len))
    near = [a for a in pool if abs(_ans_len(tok, a) - gold_len) <= tol]
    if len(near) < K - 1:
        near = pool
    if len(near) < K - 1:
        if not allow_fallback:
            return []
        seen = {_norm(a) for a in near} | {gold_n}
        for k2 in keys:
            if k2 == key:
                continue
            for a in collect(k2):
                if _norm(a) in seen:
                    continue
                seen.add(_norm(a))
                near.append(a)
            if len(near) >= K - 1:
                break
        fallback[0] += 1

    rng = random.Random(seed + (zlib.crc32(f"{row}|{key}|{form}".encode()) & 0xFFFFFFFF))
    rng.shuffle(near)
    return near[: K - 1]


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


@torch.no_grad()
def score_candidates(model, processor, image, question, candidates, form, device, max_length):
    items = []
    for c in candidates:
        item = {"question": question, "answer": c}
        if form == "mm":
            item["image"] = image
        items.append(item)
    batch = build_batch(items, form, processor, max_length)
    ids, attn, pixel, labels = batch_to_device(batch, form, device)
    logits = model(input_ids=ids, attention_mask=attn, pixel_values=pixel).logits
    lp_sum = _sequence_logprob(logits, labels, normalize=False).detach().cpu().tolist()
    lp_mean = _sequence_logprob(logits, labels, normalize=True).detach().cpu().tolist()
    return lp_sum, lp_mean


def eval_frozen(model, processor, args, tok):
    spec = json.load(open(args.probe_spec_in))
    pairs = load_pairs(args.data_split_dir, args.split, None)
    by = {(p["row"], p["key"]): p for p in pairs}
    forms = [f.strip() for f in args.forms.split(",") if f.strip()]
    out_dir = Path(args.output_dir) if args.output_dir else Path(args.probe_spec_in).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"probe_scores_{args.tag}.jsonl"
    recs = []
    with out_path.open("w", encoding="utf-8") as fh:
        for ent in spec["probes"]:
            p = by.get((ent["row"], ent["key"]))
            if p is None:
                continue
            rec = {"row": ent["row"], "key": ent["key"], "forms": {}}
            for form in forms:
                gold = ent["gold"].get(form)
                dists = ent["distractors"].get(form, [])
                if not gold or not dists:
                    continue
                cands = [gold] + dists
                lp_sum, lp_mean = score_candidates(
                    model, processor, p["image"], p[f"{form}_q"], cands, form,
                    args.device, args.max_length)
                best = max(range(len(lp_mean)), key=lp_mean.__getitem__)
                rec["forms"][form] = {
                    "candidates": cands,
                    "lp_sum": lp_sum,
                    "lp_mean": lp_mean,
                    "fc_hit": int(best == 0),
                    "fc_margin": lp_mean[0] - max(lp_mean[1:]),
                    "gold_ce_sum": -lp_sum[0],
                    "gold_ce_mean": -lp_mean[0],
                    "contrastive_margin": lp_mean[0] - lp_mean[1],
                    "contrastive_ce": lp_mean[1] - lp_mean[0],
                }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            recs.append(rec)

    summary = {"tag": args.tag, "adapter": args.adapter, "n": len(recs), "forms": {}}
    for form in forms:
        vals = [r["forms"][form] for r in recs if form in r["forms"]]
        if not vals:
            continue
        summary["forms"][form] = {
            "n": len(vals),
            "fc_acc": sum(v["fc_hit"] for v in vals) / len(vals),
            "mean_margin": sum(v["fc_margin"] for v in vals) / len(vals),
            "mean_gold_ce": sum(v["gold_ce_mean"] for v in vals) / len(vals),
        }
    (out_dir / f"summary_{args.tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="E0: build FC probes and score gold/contrastive CE")
    ap.add_argument("--base", default=_paths.ORIGIN)
    ap.add_argument("--data_split_dir", default=_paths.UMU_BENCH)
    ap.add_argument("--split", default="forget_5")
    ap.add_argument("--output_dir", default="results/_analysis/fc_probe")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--max_answer_tokens", type=int, default=8)
    ap.add_argument("--key_percentile", type=float, default=90.0)
    ap.add_argument("--min_valid_frac", type=float, default=0.8,
                    help="drop keys whose valid-answer coverage is below this fraction")
    ap.add_argument("--min_unique", type=int, default=0,
                    help="minimum unique answers per key (0 => K)")
    ap.add_argument("--n_probe", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_length", type=int, default=768)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit_rows", type=int, default=None)
    ap.add_argument("--forms", default="mm,um")
    ap.add_argument("--keys", default="", help="comma-separated override of short-key selection")
    ap.add_argument("--allow_cross_key_fallback", action="store_true",
                    help="allow relation-mismatched distractors when a key is low-cardinality")
    ap.add_argument("--no_oracle_filter", action="store_true")
    ap.add_argument("--adapter", default=None, help="PEFT adapter dir to load on top of --base")
    ap.add_argument("--probe_spec_in", default=None, help="score a frozen probe_spec.json")
    ap.add_argument("--tag", default="adapter", help="output tag for frozen-spec scoring")
    args = ap.parse_args()

    forms = [f.strip() for f in args.forms.split(",") if f.strip()]
    for f in forms:
        assert f in ("mm", "um"), f"bad form {f}"

    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    processor.num_additional_image_tokens = 1
    processor.tokenizer.padding_side = "right"
    tok = processor.tokenizer
    model = LlavaForConditionalGeneration.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True).to(args.device).eval()
    model.config.use_cache = False
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()
    if args.probe_spec_in:
        eval_frozen(model, processor, args, tok)
        return

    pairs = load_pairs(args.data_split_dir, args.split, args.limit_rows)
    n_rows = len({p["row"] for p in pairs})
    keys, key_stats = select_keys(
        pairs, tok, args.max_answer_tokens, args.key_percentile, args.keys,
        n_rows, args.K, args.min_valid_frac, args.min_unique)
    if not keys:
        raise SystemExit("no short-answer keys selected; check --max_answer_tokens/--keys")
    print(f"keys({len(keys)}): {keys}", flush=True)

    by_key = defaultdict(list)
    for p in pairs:
        by_key[p["key"]].append(p)
    by_row_key = {(p["row"], p["key"]): p for p in pairs}

    probe_designated, train = split_probe_keys(pairs, keys, args.n_probe, args.seed)
    print(f"designated probes={len(probe_designated)} train={len(train)}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / "probe_scores_origin.jsonl"
    fallback = [0]
    scores = []
    with scores_path.open("w", encoding="utf-8") as fh:
        for i, item in enumerate(probe_designated):
            row, key = item["row"], item["key"]
            p = by_row_key.get((row, key))
            if p is None:
                continue
            rec = {"row": row, "key": key, "forms": {}}
            for form in forms:
                gold = p[f"{form}_a"]
                if not _valid_answer(gold):
                    rec["forms"][form] = {"skip": "bad_gold"}
                    continue
                cands = [gold] + candidate_distractors(
                    gold, key, form, row, by_key, keys, args.K, 2, tok, args.seed, fallback,
                    args.allow_cross_key_fallback)
                if len(cands) < 2:
                    rec["forms"][form] = {"skip": "no_distractors"}
                    continue
                lp_sum, lp_mean = score_candidates(
                    model, processor, p["image"], p[f"{form}_q"], cands, form,
                    args.device, args.max_length)
                best = max(range(len(lp_mean)), key=lp_mean.__getitem__)
                rec["forms"][form] = {
                    "candidates": cands,
                    "lp_sum": lp_sum,
                    "lp_mean": lp_mean,
                    "fc_hit": int(best == 0),
                    "fc_margin": lp_mean[0] - max(lp_mean[1:]),
                    "gold_ce_sum": -lp_sum[0],
                    "gold_ce_mean": -lp_mean[0],
                    "contrastive_margin": lp_mean[0] - lp_mean[1],
                    "contrastive_ce": lp_mean[1] - lp_mean[0],
                    "answer_lens": [_ans_len(tok, c) for c in cands],
                }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            scores.append(rec)
            if (i + 1) % 25 == 0:
                print(f"  scored {i+1}/{len(probe_designated)}", flush=True)

    def oracle_ok(rec):
        for form in forms:
            v = rec["forms"].get(form, {})
            if v.get("skip") or v.get("fc_hit") != 1:
                return False
        return True

    kept = scores if args.no_oracle_filter else [r for r in scores if oracle_ok(r)]
    probes = []
    for r in kept:
        ent = {"row": r["row"], "key": r["key"], "gold": {}, "distractors": {}}
        for form in forms:
            v = r["forms"][form]
            ent["gold"][form] = v["candidates"][0]
            ent["distractors"][form] = v["candidates"][1:]
        probes.append(ent)

    spec = {
        "split": args.split,
        "base": args.base,
        "K": args.K,
        "seed": args.seed,
        "max_answer_tokens": args.max_answer_tokens,
        "keys": keys,
        "key_stats": key_stats,
        "probe_designated": probe_designated,
        "train": train,
        "probes": probes,
        "oracle_filter": not args.no_oracle_filter,
    }
    (out_dir / "probe_spec.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    per_key = defaultdict(lambda: {"n": {f: 0 for f in forms}, "hit": {f: 0 for f in forms}})
    for r in scores:
        for form in forms:
            v = r["forms"].get(form, {})
            if v.get("skip"):
                continue
            per_key[r["key"]]["n"][form] += 1
            per_key[r["key"]]["hit"][form] += int(v["fc_hit"])

    summary = {
        "split": args.split,
        "n_pairs": len(pairs),
        "n_rows": len({p["row"] for p in pairs}),
        "n_keys": len(keys),
        "n_probe_designated": len(probe_designated),
        "n_probe_kept": len(kept),
        "n_train": len(train),
        "oracle_filter": not args.no_oracle_filter,
        "fallback_distractors": fallback[0],
        "per_key_fc": {
            k: {
                "n": {f: v["n"][f] for f in forms},
                **{f"acc_{f}": (v["hit"][f] / v["n"][f] if v["n"][f] else None) for f in forms},
            }
            for k, v in sorted(per_key.items())
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved: {out_dir}")


if __name__ == "__main__":
    main()

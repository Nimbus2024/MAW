"""数据层：forget 用同题配对(idk/forget) recipe；retain 用 plain 配对（按 forget 数重采样）。

- forget: `PairedDataset(dpo=True)` + `collate_dpo` → 每 step `{"mm": {batch_w, batch_l}, "um": {...}}`
  `batch_l` = 原答案(forget)，`batch_w` = 拒绝回答(idk)。**w 是否被前向由 objective/控制器决定。**
- retain: `PairedDataset` + `collate_plain`，每 epoch 抽与 forget 等量的子集。
"""
import os
import random
from collections import defaultdict

import pandas as pd
from torch.utils.data import DataLoader, RandomSampler

from ._common import load_idk
from ._paired import (
    PairedDataset, build_pairs, collate_altpo, collate_dpo, collate_plain,
)
from .qwen_collate import (
    qwen_collate_altpo, qwen_collate_dpo, qwen_collate_plain,
)


def _parquets(data_split_dir, ratio):
    root = os.path.join(data_split_dir, f"forget_{ratio}")
    retain_root = os.path.join(data_split_dir, f"retain_{100 - ratio}")
    return (os.path.join(root, "train-00000-of-00001.parquet"),
            os.path.join(retain_root, "train-00000-of-00001.parquet"))


_BAD_ANSWERS = {"", "NA", "N/A", "NONE", "NONE.", "NULL", "UNKNOWN"}


def _valid_answer(a):
    return bool(a and str(a).strip() and str(a).strip().upper() not in _BAD_ANSWERS)


def _build_alt_pool(data_split_dir, n_alt, seed):
    """AltPO alternates: same-key, different-entity answers from full_data."""
    path = os.path.join(data_split_dir, "full_data", "train-00000-of-00001.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"AltPO needs full_data parquet: {path}")
    pairs = build_pairs(pd.read_parquet(path))
    by_key = defaultdict(list)
    for p in pairs:
        by_key[p["key"]].append(p)

    rng = random.Random(seed)
    pool = {}
    for p in pairs:
        cands = [q for q in by_key[p["key"]] if q["id"] != p["id"]]
        for form in ("mm", "um"):
            vals = []
            for q in cands:
                a = q[f"{form}_a"]
                if _valid_answer(a) and a not in vals:
                    vals.append(a)
            rng.shuffle(vals)
            if not vals:
                vals = [p[f"{form}_a"]]
            if len(vals) < n_alt:
                vals = (vals * ((n_alt // len(vals)) + 1))[:n_alt]
            pool[(p["id"], p["key"], form)] = vals[:n_alt]
    print(f"AltPO pool: {len(pool)} (id,key,form) entries, n_alt={n_alt}")
    return pool


def _retain_collate(examples, processor, args):
    """plain 分支统一成 dict，保证 retain/framework 侧接口一致。"""
    if getattr(args, "backbone", "llava") == "qwen3vl":
        return qwen_collate_plain(examples, processor, args)
    plain = collate_plain(examples, processor, args)

    def as_dict(item):
        if isinstance(item, dict):
            return item
        input_ids, attention_mask, pixel_values, labels = item
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "pixel_values": pixel_values, "labels": labels}

    return {"mm": as_dict(plain["mm"]), "um": as_dict(plain["um"])}


def build_forget_loader(args, processor):
    forget_parquet, _ = _parquets(args.data_split_dir, args.forget_split_ratio)
    df_forget = pd.read_parquet(forget_parquet)
    idk_list = load_idk()
    print(f"Loaded {len(idk_list)} IDK responses")
    forget_pairs = build_pairs(df_forget)
    use_alt = getattr(args, "objective", None) == "AltPO"
    n_alt = int(getattr(args, "altpo_m", 3)) if use_alt else 0
    alt_pool = _build_alt_pool(args.data_split_dir, n_alt, args.seed) if use_alt else None
    forget_ds = PairedDataset(
        forget_pairs, dpo=True, idk_list=idk_list, alt_pool=alt_pool, n_alt=n_alt)
    is_qwen = getattr(args, "backbone", "llava") == "qwen3vl"
    if use_alt:
        collate_fn = (
            (lambda x: qwen_collate_altpo(x, processor, args)) if is_qwen
            else (lambda x: collate_altpo(x, processor, args))
        )
    elif is_qwen:
        collate_fn = lambda x: qwen_collate_dpo(x, processor, args)
    else:
        collate_fn = lambda x: collate_dpo(x, processor, args)
    dl_forget = DataLoader(forget_ds, batch_size=args.batch_size, shuffle=True,
                           collate_fn=collate_fn)
    print(f"Forget DPO pairs: {len(forget_ds)}")
    return dl_forget, len(forget_ds)


def build_retain_loader(args, processor, n_samples):
    _, retain_parquet = _parquets(args.data_split_dir, args.forget_split_ratio)
    df_retain = pd.read_parquet(retain_parquet)
    retain_pairs = build_pairs(df_retain)
    retain_ds = PairedDataset(retain_pairs)
    if n_samples == 0:
        raise ValueError("Forget pairs is empty; cannot determine retain sample count.")
    dl_retain = DataLoader(
        retain_ds, batch_size=args.batch_size,
        sampler=RandomSampler(retain_ds, replacement=False, num_samples=n_samples),
        collate_fn=lambda x: _retain_collate(x, processor, args),
    )
    print(f"Retain pairs: {len(retain_ds)} (每 epoch 抽 {n_samples})")
    return dl_retain

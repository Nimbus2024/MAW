"""数据层：forget 用同题配对(idk/forget) recipe；retain 用 plain 配对（按 forget 数重采样）。

- forget: `PairedDataset(dpo=True)` + `collate_dpo` → 每 step `{"mm": {batch_w, batch_l}, "um": {...}}`
  `batch_l` = 原答案(forget)，`batch_w` = 拒绝回答(idk)。**w 是否被前向由 objective/控制器决定。**
- retain: `PairedDataset` + `collate_plain`，每 epoch 抽与 forget 等量的子集。
"""
import json
import os

import pandas as pd
from torch.utils.data import DataLoader, RandomSampler

from ._common import load_idk
from ._paired import PairedDataset, build_pairs, collate_dpo, collate_plain


def _parquets(data_split_dir, ratio):
    root = os.path.join(data_split_dir, f"forget_{ratio}")
    retain_root = os.path.join(data_split_dir, f"retain_{100 - ratio}")
    return (os.path.join(root, "train-00000-of-00001.parquet"),
            os.path.join(retain_root, "train-00000-of-00001.parquet"))


def _retain_collate(examples, processor, args):
    """collate_plain 对 plain 分支返回 tuple (ids, attn, pixel, labels)；
    统一转成 dict，保证 retain/framework 侧接口一致。"""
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
    keep_json = getattr(args, "keep_pairs_json", None)
    if keep_json:
        with open(keep_json, encoding="utf-8") as f:
            spec = json.load(f)
        drop = {(x["row"], x["key"]) for x in spec["probe_designated"]}
        before = len(forget_pairs)
        forget_pairs = [p for p in forget_pairs if (p["row"], p["key"]) not in drop]
        print(f"keep_pairs_json: {before} -> {len(forget_pairs)} forget pairs "
              f"(dropped {len(drop)} probes)")
    forget_ds = PairedDataset(forget_pairs, dpo=True, idk_list=idk_list)
    dl_forget = DataLoader(forget_ds, batch_size=args.batch_size, shuffle=True,
                           collate_fn=lambda x: collate_dpo(x, processor, args))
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

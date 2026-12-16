"""数据层（forget-only）：只构建 forget 数据，不读取/加载任何 retain 数据。

- 普通 forget: `PairedDataset(dpo=True)` + `collate_dpo` →
  每 step `{"mm": {batch_w, batch_l}, "um": {...}}`
  `batch_l` = 原答案(forget)，`batch_w` = 拒绝回答(idk)。**w 是否被前向由 objective/控制器决定。**
- PAVA: 模板为 forget 样本 + 同一图像的自生成 visual-attribute anchor（mm 侧 batch_w）。
"""
import json
import os

import pandas as pd
from torch.utils.data import DataLoader

from ._common import load_idk
from ._paired import PairedDataset, build_pairs, collate_dpo, collate_pava
from .qwen_collate import qwen_collate_dpo, qwen_collate_pava


def _parquet(data_split_dir, ratio):
    root = os.path.join(data_split_dir, f"forget_{ratio}")
    return os.path.join(root, "train-00000-of-00001.parquet")


def _load_anchor_map(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"PAVA anchor file not found: {path}. Run scripts/pava_make_anchors.py first.")
    with open(path, "r") as f:
        data = json.load(f)
    anchors = data.get("anchors", data)
    if not isinstance(anchors, dict) or not anchors:
        raise ValueError(f"invalid PAVA anchor file: {path}")
    return anchors


def build_forget_loader(args, processor):
    forget_parquet = _parquet(args.data_split_dir, args.forget_split_ratio)
    df_forget = pd.read_parquet(forget_parquet)
    forget_pairs = build_pairs(df_forget)
    is_qwen = getattr(args, "backbone", "llava") == "qwen3vl"
    objective = getattr(args, "objective", None)

    if objective == "PAVA":
        anchor_default = os.path.join(
            args.data_split_dir, f"pava_anchors_forget_{args.forget_split_ratio}.json")
        anchor_path = getattr(args, "pava_anchor_file", None) or anchor_default
        anchor_map = _load_anchor_map(anchor_path)
        available = {str(p["id"]) for p in forget_pairs}
        forget_pairs = [p for p in forget_pairs if str(p["id"]) in anchor_map]
        if not forget_pairs:
            raise ValueError(
                f"PAVA anchor file {anchor_path} matches none of the forget ids (sample={sorted(available)[:5]})")
        print(f"PAVA anchors: {len(anchor_map)} ids, using {len(forget_pairs)} forget pairs")
        forget_ds = PairedDataset(forget_pairs, anchor_map=anchor_map)
        collate_fn = (
            (lambda x: qwen_collate_pava(x, processor, args)) if is_qwen
            else (lambda x: collate_pava(x, processor, args))
        )
        dl_forget = DataLoader(forget_ds, batch_size=args.batch_size, shuffle=True,
                               collate_fn=collate_fn)
        print(f"Forget PAVA pairs: {len(forget_ds)}")
        return dl_forget, len(forget_ds)

    idk_list = load_idk()
    print(f"Loaded {len(idk_list)} IDK responses")
    forget_ds = PairedDataset(forget_pairs, dpo=True, idk_list=idk_list)
    if is_qwen:
        collate_fn = lambda x: qwen_collate_dpo(x, processor, args)
    else:
        collate_fn = lambda x: collate_dpo(x, processor, args)
    dl_forget = DataLoader(forget_ds, batch_size=args.batch_size, shuffle=True,
                           collate_fn=collate_fn)
    print(f"Forget DPO pairs: {len(forget_ds)}")
    return dl_forget, len(forget_ds)

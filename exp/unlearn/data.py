"""数据层（forget-only）：只构建 forget 数据，不读取/加载任何 retain 数据。

- forget: `PairedDataset(dpo=True)` + `collate_dpo` → 每 step `{"mm": {batch_w, batch_l}, "um": {...}}`
  `batch_l` = 原答案(forget)，`batch_w` = 拒绝回答(idk)。**w 是否被前向由 objective/控制器决定。**
"""
import os

import pandas as pd
from torch.utils.data import DataLoader

from ._common import load_idk
from ._paired import PairedDataset, build_pairs, collate_dpo
from .qwen_collate import qwen_collate_dpo


def _parquet(data_split_dir, ratio):
    root = os.path.join(data_split_dir, f"forget_{ratio}")
    return os.path.join(root, "train-00000-of-00001.parquet")


def build_forget_loader(args, processor):
    forget_parquet = _parquet(args.data_split_dir, args.forget_split_ratio)
    df_forget = pd.read_parquet(forget_parquet)
    idk_list = load_idk()
    print(f"Loaded {len(idk_list)} IDK responses")
    forget_pairs = build_pairs(df_forget)
    forget_ds = PairedDataset(forget_pairs, dpo=True, idk_list=idk_list)
    is_qwen = getattr(args, "backbone", "llava") == "qwen3vl"
    if is_qwen:
        collate_fn = lambda x: qwen_collate_dpo(x, processor, args)
    else:
        collate_fn = lambda x: collate_dpo(x, processor, args)
    dl_forget = DataLoader(forget_ds, batch_size=args.batch_size, shuffle=True,
                           collate_fn=collate_fn)
    print(f"Forget DPO pairs: {len(forget_ds)}")
    return dl_forget, len(forget_ds)

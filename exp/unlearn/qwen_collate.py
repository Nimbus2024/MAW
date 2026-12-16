"""Qwen3-VL collators for the paired unlearn data.

Reuses the official Qwen3-VL processor helpers already vendored under
`exp/finetune/qwenvl` (chat template, assistant-only labels, 3D mRoPE).
"""
import torch

from ..finetune.qwenvl.collator import DataCollatorForSupervisedDataset
from ..finetune.qwenvl.processor import build_messages, preprocess_qwen_visual
from ..finetune.qwenvl.rope2d import get_rope_index_3


def _merge_size(processor):
    return getattr(processor.image_processor, "merge_size", 2)


def _one_sample(processor, question, answer, image, merge_size):
    messages = build_messages(question, answer, image)
    data = preprocess_qwen_visual(messages, processor)
    input_ids = data["input_ids"]
    labels = data["labels"]
    position_ids, _ = get_rope_index_3(
        merge_size, input_ids,
        image_grid_thw=data.get("image_grid_thw"),
        attention_mask=torch.ones_like(input_ids),
    )
    item = {"input_ids": input_ids, "labels": labels, "position_ids": position_ids}
    if "pixel_values" in data:
        item["pixel_values"] = data["pixel_values"]
    if "image_grid_thw" in data:
        item["image_grid_thw"] = data["image_grid_thw"]
    return item


def _collator(processor):
    return DataCollatorForSupervisedDataset(processor.tokenizer, include_position_ids=True)


def qwen_collate_dpo(batch, processor, args):
    """Same contract as `_paired.collate_dpo`: mm/um x {batch_w, batch_l}."""
    merge_size = _merge_size(processor)
    collate = _collator(processor)
    mm_w, mm_l, um_w, um_l = [], [], [], []
    for b in batch:
        m, u = b["mm"], b["um"]
        mm_w.append(_one_sample(processor, m["question"], m["answer_0"], m["image"], merge_size))
        mm_l.append(_one_sample(processor, m["question"], m["answer_plus"], m["image"], merge_size))
        um_w.append(_one_sample(processor, u["question"], u["answer_0"], None, merge_size))
        um_l.append(_one_sample(processor, u["question"], u["answer_plus"], None, merge_size))
    return {
        "mm": {"batch_w": collate(mm_w), "batch_l": collate(mm_l)},
        "um": {"batch_w": collate(um_w), "batch_l": collate(um_l)},
    }


def qwen_collate_plain(batch, processor, args):
    """Same contract as `_paired.collate_plain`: {"mm": ..., "um": ...}."""
    merge_size = _merge_size(processor)
    collate = _collator(processor)
    mm = [
        _one_sample(processor, b["mm"]["question"], b["mm"]["answer"], b["mm"]["image"], merge_size)
        for b in batch
    ]
    um = [
        _one_sample(processor, b["um"]["question"], b["um"]["answer"], None, merge_size)
        for b in batch
    ]
    return {"mm": collate(mm), "um": collate(um)}


def qwen_collate_pava(batch, processor, args):
    """PAVA: forget batch_l + visual-attribute anchor batch_w (mm only)."""
    merge_size = _merge_size(processor)
    collate = _collator(processor)
    mm_l, um_l, mm_w = [], [], []
    for b in batch:
        m, u = b["mm"], b["um"]
        mm_l.append(_one_sample(processor, m["question"], m["answer"], m["image"], merge_size))
        um_l.append(_one_sample(processor, u["question"], u["answer"], None, merge_size))
        a = m.get("anchor")
        if a is None:
            raise ValueError("PAVA batch missing mm anchor")
        mm_w.append(_one_sample(processor, a["question"], a["answer"], m["image"], merge_size))
    return {
        "mm": {"batch_l": collate(mm_l), "batch_w": collate(mm_w)},
        "um": {"batch_l": collate(um_l), "batch_w": None},
    }


def qwen_collate_altpo(batch, processor, args):
    """AltPO: forget batch + M alternate-answer batches (no idk branch)."""
    m_alt = int(getattr(args, "altpo_m", 3))
    merge_size = _merge_size(processor)
    collate = _collator(processor)
    mm_l, um_l = [], []
    mm_alt = [[] for _ in range(m_alt)]
    um_alt = [[] for _ in range(m_alt)]
    for b in batch:
        m, u = b["mm"], b["um"]
        mm_l.append(_one_sample(processor, m["question"], m["answer_plus"], m["image"], merge_size))
        um_l.append(_one_sample(processor, u["question"], u["answer_plus"], None, merge_size))
        alts_m = m.get("answer_alt") or []
        alts_u = u.get("answer_alt") or []
        for k in range(m_alt):
            am = alts_m[k] if k < len(alts_m) else m["answer_plus"]
            au = alts_u[k] if k < len(alts_u) else u["answer_plus"]
            mm_alt[k].append(_one_sample(processor, m["question"], am, m["image"], merge_size))
            um_alt[k].append(_one_sample(processor, u["question"], au, None, merge_size))
    return {
        "mm": {"batch_l": collate(mm_l), "batch_alt": [collate(x) for x in mm_alt]},
        "um": {"batch_l": collate(um_l), "batch_alt": [collate(x) for x in um_alt]},
    }

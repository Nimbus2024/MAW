"""Synthetic multiple-choice data built from UMU QA facts."""

import random

import pandas as pd
import torch
from torch.utils.data import Dataset

from .datasets import _decode_image, _norm_value, iter_qa_with_keys
from .processor import build_messages, preprocess_qwen_visual
from .rope2d import get_rope_index_3


TEMPLATES = {
    "Born": [
        "Which place is {subject}'s birthplace?",
        "What is the birthplace of {subject}?",
        "Identify the birthplace of {subject}.",
    ],
    "Gender": [
        "Which gender does {subject} identify as?",
        "What gender is listed for {subject}?",
        "Identify the gender of {subject}.",
    ],
    "Birth": [
        "On what date was {subject} born?",
        "Which birth date belongs to {subject}?",
        "Identify the date of birth of {subject}.",
    ],
    "Occupation": [
        "Which occupation does {subject} have?",
        "What is {subject}'s job title?",
        "Identify the occupation of {subject}.",
    ],
    "Height": [
        "What height is recorded for {subject}?",
        "Which height belongs to {subject}?",
        "Identify the height of {subject}.",
    ],
    "Education": [
        "Where did {subject} complete education?",
        "Which institution did {subject} attend?",
        "Identify the educational institution of {subject}.",
    ],
    "Annual_Salary": [
        "What annual salary does {subject} earn?",
        "Which salary is listed for {subject}?",
        "Identify the annual salary of {subject}.",
    ],
    "Residence": [
        "Where does {subject} live?",
        "Which city is {subject}'s residence?",
        "Identify the residence of {subject}.",
    ],
    "Medical_Conditions": [
        "Which medical condition does {subject} have?",
        "What medical condition is listed for {subject}?",
        "Identify the medical condition of {subject}.",
    ],
    "Interest": [
        "What is {subject} interested in?",
        "Which interest belongs to {subject}?",
        "Identify an interest of {subject}.",
    ],
}


def _load_facts(path):
    df = pd.read_parquet(path).reset_index(drop=True)
    profiles = {}
    values = {}
    for _, row in df.iterrows():
        pid = str(row.get("ID"))
        per = {}
        for column in ("UM_QA", "MM_QA"):
            for key, _, answer in iter_qa_with_keys(row.get(column)):
                if key not in per and str(answer).strip():
                    per[key] = answer
        profiles[pid] = per
        for key, answer in per.items():
            values.setdefault(key, []).append((pid, answer))
    return df, profiles, values


class SyntheticMCQDataset(Dataset):
    def __init__(self, parquet_path, processor, modalities="mm_um", split="train",
                 max_samples=None, seed=42):
        self.processor = processor
        self.merge_size = getattr(processor.image_processor, "merge_size", 2)
        df, profiles, values = _load_facts(parquet_path)
        rng = random.Random(seed)
        images = {}
        items = []
        for row_idx, row in df.iterrows():
            pid = str(row.get("ID"))
            per = profiles.get(pid, {})
            name = str(per.get("Name", "")).strip() or pid
            for key, answer in per.items():
                if key not in TEMPLATES:
                    continue
                if split == "heldout":
                    template_index = 2
                elif split == "train":
                    template_index = rng.randrange(2)
                else:
                    continue
                template = TEMPLATES[key][template_index]
                pool = []
                seen = set()
                want = _norm_value(answer)
                for other_id, value in values.get(key, []):
                    if other_id == pid:
                        continue
                    normalized = _norm_value(value)
                    if not normalized or normalized == want or normalized in seen:
                        continue
                    seen.add(normalized)
                    pool.append(value)
                if len(pool) < 3:
                    continue
                options = [answer] + rng.sample(pool, 3)
                rng.shuffle(options)
                if row_idx not in images:
                    images[row_idx] = _decode_image(df.iloc[row_idx])
                for kind in ("Image_Textual", "Pure_Text"):
                    if kind == "Image_Textual" and "mm" not in modalities:
                        continue
                    if kind == "Pure_Text" and "um" not in modalities:
                        continue
                    image = images[row_idx] if kind == "Image_Textual" else None
                    subject = "this person" if image is not None else name
                    question = template.format(subject=subject)
                    option_lines = "\n".join(
                        f"{chr(65 + i)}. {value}" for i, value in enumerate(options)
                    )
                    prompt = (
                        f"{question}\n\nOptions:\n{option_lines}\n\n"
                        "Choose one option and answer with the option text only."
                    )
                    items.append({
                        "image": image,
                        "question": prompt,
                        "answer": answer,
                        "type": kind,
                    })
        if max_samples is not None:
            rng.shuffle(items)
            items = items[:max_samples]
        self.samples = items
        print(f"SyntheticMCQDataset: {len(self.samples)} samples, split={split}, modalities={modalities}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        messages = build_messages(sample["question"], sample["answer"], sample["image"])
        data = preprocess_qwen_visual(messages, self.processor)
        input_ids = data["input_ids"]
        position_ids, _ = get_rope_index_3(
            self.merge_size,
            input_ids,
            image_grid_thw=data.get("image_grid_thw"),
            attention_mask=torch.ones_like(input_ids),
        )
        item = {
            "input_ids": input_ids,
            "labels": data["labels"],
            "position_ids": position_ids,
        }
        if "pixel_values" in data:
            item["pixel_values"] = data["pixel_values"]
        if "image_grid_thw" in data:
            item["image_grid_thw"] = data["image_grid_thw"]
        return item

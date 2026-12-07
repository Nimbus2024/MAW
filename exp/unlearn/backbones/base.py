"""Backbone protocol for the unlearn framework.

A backbone centralizes everything model-family-specific:

- policy / reference model loading
- processor construction
- the exact forward kwargs (LLaVA: pixel_values; Qwen3-VL: pixel_values +
  image_grid_thw + position_ids)
- decoder-layer lookup (RMU)
- LoRA target discovery

Wiring TODO (not done yet; keeps the current LLaVA path untouched):
1. `_common.load_model_and_processor` -> `get_backbone(args.backbone)`.
2. `framework.py`: add `--backbone {llava,qwen3vl}`.
3. `data.py`: Qwen3-VL collators producing position_ids / image_grid_thw.
4. `_common.forward` -> `backbone.forward_kwargs(batch)`.
"""
import os
from typing import Any, Dict, Protocol

import torch


def load_kwargs() -> Dict[str, Any]:
    kw = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True)
    if "LOCAL_RANK" in os.environ:
        kw["device_map"] = {"": int(os.environ["LOCAL_RANK"])}
    else:
        kw["device_map"] = "auto"
    return kw


def first_attr(obj, paths):
    """Return the first existing attribute path (dotted) on `obj`."""
    for path in paths:
        cur = obj
        ok = True
        for part in path.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                ok = False
                break
        if ok:
            return cur
    return None


class Backbone(Protocol):
    name: str

    def load(self, args, load_ref: bool = True): ...
    def load_processor(self, args): ...
    def forward_kwargs(self, batch: Dict[str, Any]) -> Dict[str, Any]: ...
    def get_layer_module(self, model, layer: int): ...
    def find_lora_targets(self, model): ...

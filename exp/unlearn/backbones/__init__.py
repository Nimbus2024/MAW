"""Backbone registry for LLaVA / Qwen3-VL.

See base.py for the wiring TODO. The current framework still calls
`_common.load_model_and_processor` (LLaVA only); this package is the seam for
the Qwen3-VL port.
"""
from .base import Backbone
from .llava import LlavaBackbone
from .qwen3vl import Qwen3VLBackbone

_BACKBONES = {
    "llava": LlavaBackbone(),
    "qwen3vl": Qwen3VLBackbone(),
}


def get_backbone(name: str = "llava") -> Backbone:
    if name not in _BACKBONES:
        raise KeyError(f"unknown backbone {name!r}; choices: {sorted(_BACKBONES)}")
    return _BACKBONES[name]


__all__ = ["Backbone", "get_backbone", "LlavaBackbone", "Qwen3VLBackbone"]

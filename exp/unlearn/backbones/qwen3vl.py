"""Qwen3-VL backbone (training path still needs a Qwen collator)."""
from transformers import AutoProcessor

from .._common import find_all_linear_names
from .base import first_attr, load_kwargs


class Qwen3VLBackbone:
    name = "qwen3vl"

    @property
    def model_cls(self):
        # Lazy import so LLaVA-only environments don't need Qwen3-VL support.
        from transformers import Qwen3VLForConditionalGeneration
        return Qwen3VLForConditionalGeneration

    def load(self, args, load_ref=True):
        cls = self.model_cls
        print("Loading Qwen3-VL policy model (pi_theta)...")
        model = cls.from_pretrained(args.vanilla_dir, **load_kwargs())
        ref_model = None
        if load_ref:
            print("Loading Qwen3-VL reference model (pi_ref, frozen)...")
            ref_model = cls.from_pretrained(args.vanilla_dir, **load_kwargs())
        return model, ref_model

    def load_processor(self, args):
        proc_dir = args.processor_dir or args.model_id
        processor = AutoProcessor.from_pretrained(proc_dir, local_files_only=True)
        processor.tokenizer.padding_side = "right"
        return processor

    def forward_kwargs(self, batch):
        keys = (
            "input_ids", "attention_mask", "pixel_values",
            "image_grid_thw", "position_ids", "labels",
        )
        return {k: batch[k] for k in keys if batch.get(k) is not None}

    def get_layer_module(self, model, layer):
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        layers = first_attr(base, [
            "model.language_model.layers",
            "language_model.layers",
            "model.layers",
            "layers",
        ])
        if layers is None or layer >= len(layers):
            raise AttributeError(f"cannot locate Qwen3-VL decoder layer {layer}")
        return layers[layer]

    def find_lora_targets(self, model):
        names = find_all_linear_names(model)
        # The text model is what we adapt; skip the visual tower if present.
        return [n for n in names if "visual" not in n and "vision" not in n]

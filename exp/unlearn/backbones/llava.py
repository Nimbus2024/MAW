"""LLaVA-1.5 backbone (current production path)."""
from transformers import AutoProcessor, LlavaForConditionalGeneration

from .._common import find_all_linear_names
from .base import first_attr, load_kwargs


class LlavaBackbone:
    name = "llava"
    model_cls = LlavaForConditionalGeneration

    def load(self, args, load_ref=True):
        model = self.model_cls.from_pretrained(args.vanilla_dir, **load_kwargs())
        ref_model = (
            self.model_cls.from_pretrained(args.vanilla_dir, **load_kwargs())
            if load_ref else None
        )
        return model, ref_model

    def load_processor(self, args):
        proc_dir = args.processor_dir or args.model_id
        processor = AutoProcessor.from_pretrained(proc_dir, local_files_only=True)
        # LLaVA expects patch tokens plus the original <image> placeholder.
        processor.num_additional_image_tokens = 1
        processor.tokenizer.padding_side = "right"
        processor.tokenizer.add_tokens(["<image>", "<pad>"], special_tokens=True)
        return processor

    def forward_kwargs(self, batch):
        keys = ("input_ids", "attention_mask", "pixel_values", "labels")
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
            raise AttributeError(f"cannot locate LLaVA decoder layer {layer}")
        return layers[layer]

    def find_lora_targets(self, model):
        return find_all_linear_names(model)

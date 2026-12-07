"""Hard-negative likelihood-margin finetuning for Qwen3-VL on UMU-bench."""

import argparse
import json
import os
import random
import sys

if "--no-use_unsloth" not in sys.argv:
    try:
        import unsloth  # noqa: F401
    except Exception:
        pass

import torch
from transformers import Qwen3VLForConditionalGeneration, Trainer, TrainingArguments, set_seed

from .. import _paths
from .qwenvl.collator import HardNegativeCollator
from .qwenvl.datasets import UmuHardNegativeDataset
from .train_qwen3vl import load_model, load_processor, resolve_optim, save_merged
from .qwenvl.runtime import resolve_attn_implementation


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3-VL hard-negative margin SFT")
    parser.add_argument("--model_id", default=_paths.QWEN3VL_VANILLA)
    parser.add_argument("--parquet", "--data_dir", dest="parquet", required=True)
    parser.add_argument("--output_dir", "--save_dir", dest="output_dir", required=True)
    parser.add_argument("--checkpoint_dir", default="")
    parser.add_argument("--logging_dir", default="")
    parser.add_argument("--init_adapter", default="")
    parser.add_argument("--modalities", choices=("mm", "um", "mm_um"), default="mm_um")
    parser.add_argument("--epochs", "--num_epochs", dest="epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--min_pixels", type=int, default=28 * 28 * 16)
    parser.add_argument("--max_pixels", type=int, default=28 * 28 * 576)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument(
        "--lora_targets",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument(
        "--attn_implementation",
        choices=("auto", "sdpa", "flash_attention_2", "eager"),
        default="auto",
    )
    parser.add_argument("--use_unsloth", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_strategy", choices=("no", "epoch", "steps"), default="no")
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--save_total_limit", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--skip_save", action="store_true")
    parser.add_argument("--deepspeed", default="")
    parser.add_argument("--resume", default="")
    parser.add_argument("--hard_neg_k", type=int, default=4)
    parser.add_argument("--loss_mode", choices=("margin", "listwise", "dpo"), default="margin")
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--neg_weight", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--ce_weight", type=float, default=0.1)
    parser.add_argument("--ref_adapter", default="")
    parser.add_argument("--exclude_keys", default="Name,Description")
    parser.add_argument("--confusion_map", default="")
    parser.add_argument("--key_weights", default="")
    parser.add_argument("--save_mode", choices=("merged", "adapter"), default="merged")
    parser.add_argument("--full_ft", action="store_true")
    parser.add_argument("--optimizer", default="", help="HF optimizer name, e.g. adafactor")
    return parser.parse_args()


def load_full_ft(model_id, args):
    attn = resolve_attn_implementation(args.attn_implementation)
    kwargs = {"torch_dtype": torch.bfloat16 if args.bf16 else None, "local_files_only": os.path.isdir(model_id)}
    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, attn_implementation=attn, **kwargs
        )
    except Exception:
        if attn != "flash_attention_2":
            raise
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, attn_implementation="sdpa", **kwargs
        )
    for name, parameter in model.named_parameters():
        frozen = any(token in name.lower() for token in ("visual", "vision", "merger", "projector"))
        parameter.requires_grad = not frozen
    model.config.use_cache = False
    if args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Full FT trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    return model, False


class HardNegativeTrainer(Trainer):
    def __init__(
        self,
        *args,
        loss_mode: str = "margin",
        margin: float = 0.5,
        temperature: float = 0.1,
        neg_weight: float = 0.5,
        beta: float = 0.1,
        ce_weight: float = 0.1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.loss_mode = loss_mode
        self.margin = margin
        self.temperature = temperature
        self.neg_weight = neg_weight
        self.beta = beta
        self.ce_weight = ce_weight

    @staticmethod
    def _candidate_scores(logits, labels):
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        mask = shift_labels.ne(-100)
        safe_labels = shift_labels.masked_fill(~mask, 0)
        target_logits = shift_logits.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        log_z = torch.logsumexp(shift_logits, dim=-1)
        token_logp = (target_logits - log_z).float()
        token_counts = mask.sum(-1).clamp(min=1)
        return (token_logp * mask).sum(-1) / token_counts

    def _reference_scores(self, model, inputs, labels):
        model.set_adapter("ref")
        try:
            with torch.no_grad():
                outputs = model(**inputs)
            return self._candidate_scores(outputs.logits, labels)
        finally:
            model.set_adapter("default")

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        counts = inputs.pop("candidate_counts").tolist()
        key_weights = inputs.pop("key_weights", None)
        if key_weights is not None:
            key_weights = key_weights.tolist()
        else:
            key_weights = [1.0] * len(counts)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        scores = self._candidate_scores(outputs.logits, labels)
        losses = []
        weights = []
        if self.loss_mode == "dpo":
            ref_scores = self._reference_scores(model, inputs, labels)
            policy_groups = torch.split(scores, counts)
            ref_groups = torch.split(ref_scores, counts)
            for group_idx, (policy_group, ref_group) in enumerate(zip(policy_groups, ref_groups)):
                positive = policy_group[0]
                negatives = policy_group[1:]
                ce = -positive
                if negatives.numel():
                    delta = (positive - negatives) - (ref_group[0] - ref_group[1:])
                    preference = -torch.nn.functional.logsigmoid(self.beta * delta).mean()
                else:
                    preference = positive.new_zeros(())
                losses.append(preference + self.ce_weight * ce)
                weights.append(key_weights[group_idx])
        else:
            for group_idx, group in enumerate(torch.split(scores, counts)):
                positive = group[0]
                negatives = group[1:]
                ce = -positive
                if self.loss_mode == "listwise":
                    candidate_logits = group / self.temperature
                    target = torch.zeros(1, dtype=torch.long, device=group.device)
                    contrast = torch.nn.functional.cross_entropy(
                        candidate_logits.unsqueeze(0), target
                    )
                elif negatives.numel():
                    contrast = torch.relu(self.margin - (positive - negatives)).mean()
                else:
                    contrast = positive.new_zeros(())
                losses.append(ce + self.neg_weight * contrast)
                weights.append(key_weights[group_idx])
        loss_tensor = torch.stack(losses)
        weight_tensor = torch.tensor(weights, dtype=loss_tensor.dtype, device=loss_tensor.device)
        loss = (loss_tensor * weight_tensor).sum() / weight_tensor.sum().clamp(min=1e-6)
        return (loss, outputs) if return_outputs else loss


def main():
    args = parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    processor = load_processor(args.model_id, args)
    key_weights = {}
    for item in args.key_weights.split(","):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        key_weights[key.strip()] = float(value)
    confusion_map = {}
    if args.confusion_map:
        with open(args.confusion_map, encoding="utf-8") as handle:
            confusion_map = json.load(handle)
    dataset = UmuHardNegativeDataset(
        args.parquet,
        processor,
        modalities=args.modalities,
        max_samples=args.max_samples,
        hard_neg_k=args.hard_neg_k,
        exclude_keys=tuple(item.strip() for item in args.exclude_keys.split(",") if item.strip()),
        seed=args.seed,
        confusion_map=confusion_map,
        key_weights=key_weights,
    )
    if not dataset:
        raise ValueError("no hard-negative samples were constructed")

    if args.full_ft:
        model, used_unsloth = load_full_ft(args.model_id, args)
    else:
        if not args.init_adapter:
            raise ValueError("--init_adapter is required unless --full_ft")
        model, used_unsloth = load_model(args.model_id, args)
    if args.loss_mode == "dpo":
        if not args.ref_adapter:
            raise ValueError("--ref_adapter is required for --loss_mode dpo")
        if not hasattr(model, "load_adapter"):
            raise ValueError("dpo requires a PeftModel policy")
        model.load_adapter(args.ref_adapter, adapter_name="ref", is_trainable=False)
        model.set_adapter("default")
    data_collator = HardNegativeCollator(processor.tokenizer, include_position_ids=True)

    checkpoint_dir = args.checkpoint_dir or os.path.join(args.output_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    if args.skip_save:
        args.save_strategy = "no"

    training_args = TrainingArguments(
        output_dir=checkpoint_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        optim=args.optimizer or resolve_optim(),
        bf16=args.bf16,
        logging_steps=args.logging_steps,
        logging_dir=args.logging_dir or os.path.join(checkpoint_dir, "tensorboard"),
        report_to=["tensorboard"],
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,
        label_names=["labels"],
        gradient_checkpointing=args.gradient_checkpointing and not used_unsloth,
        seed=args.seed,
        data_seed=args.seed,
        deepspeed=args.deepspeed or None,
        prediction_loss_only=True,
    )

    trainer = HardNegativeTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
        processing_class=processor.tokenizer,
        loss_mode=args.loss_mode,
        margin=args.margin,
        temperature=args.temperature,
        neg_weight=args.neg_weight,
        beta=args.beta,
        ce_weight=args.ce_weight,
    )
    trainer.train(resume_from_checkpoint=args.resume or None)

    if args.skip_save:
        os.makedirs(args.output_dir, exist_ok=True)
        last = trainer.state.log_history[-1] if trainer.state.log_history else {}
        benchmark = {
            "args": vars(args),
            "used_unsloth": used_unsloth,
            "global_step": trainer.state.global_step,
            "train_runtime": last.get("train_runtime"),
            "train_samples_per_second": last.get("train_samples_per_second"),
            "train_steps_per_second": last.get("train_steps_per_second"),
            "train_loss": last.get("train_loss"),
            "peak_memory_gb": (
                torch.cuda.max_memory_allocated() / 1024**3
                if torch.cuda.is_available()
                else None
            ),
        }
        with open(os.path.join(args.output_dir, "benchmark.json"), "w", encoding="utf-8") as handle:
            json.dump(benchmark, handle, ensure_ascii=False, indent=2, default=str)
        print(json.dumps(benchmark, ensure_ascii=False, indent=2))
        return

    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    if hasattr(unwrapped, "peft_config") and "ref" in unwrapped.peft_config:
        unwrapped.delete_adapter("ref")
        unwrapped.set_adapter("default")
    if args.save_mode == "adapter":
        os.makedirs(args.output_dir, exist_ok=True)
        unwrapped.save_pretrained(args.output_dir)
        print(f"Saved LoRA adapter to {args.output_dir}")
    else:
        trainer.save_state()
        save_merged(unwrapped, processor, args.output_dir, used_unsloth)
        print(f"Saved merged hard-negative Qwen3-VL model to {args.output_dir}")

    with open(os.path.join(args.output_dir, "train_args.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "cli": vars(args),
                "trainer": training_args.to_dict(),
                "num_train_samples": len(dataset),
                "used_unsloth": used_unsloth,
            },
            handle,
            ensure_ascii=False,
            indent=2,
            default=str,
        )


if __name__ == "__main__":
    main()

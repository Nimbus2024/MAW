"""Multiple-choice SFT for Qwen3-VL on synthetic UMU MC templates."""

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
from transformers import Trainer, TrainingArguments, set_seed

from .. import _paths
from .qwenvl.collator import DataCollatorForSupervisedDataset
from .qwenvl.mcq import SyntheticMCQDataset
from .train_qwen3vl import load_model, load_processor, resolve_optim, save_merged


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3-VL MC SFT")
    parser.add_argument("--model_id", default=_paths.QWEN3VL_VANILLA)
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--checkpoint_dir", default="")
    parser.add_argument("--logging_dir", default="")
    parser.add_argument("--init_adapter", required=True)
    parser.add_argument("--split", choices=("train", "heldout"), default="train")
    parser.add_argument("--modalities", choices=("mm", "um", "mm_um"), default="mm_um")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--min_pixels", type=int, default=28 * 28 * 16)
    parser.add_argument("--max_pixels", type=int, default=28 * 28 * 576)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--lora_targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--attn_implementation", choices=("auto", "sdpa", "flash_attention_2", "eager"), default="auto")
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
    parser.add_argument("--save_mode", choices=("adapter", "merged"), default="adapter")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    processor = load_processor(args.model_id, args)
    dataset = SyntheticMCQDataset(
        args.parquet,
        processor,
        modalities=args.modalities,
        split=args.split,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    if not dataset:
        raise ValueError("no MC samples were constructed")

    model, used_unsloth = load_model(args.model_id, args)
    collator = DataCollatorForSupervisedDataset(processor.tokenizer, include_position_ids=True)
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
        optim=resolve_optim(),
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
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        processing_class=processor.tokenizer,
    )
    trainer.train(resume_from_checkpoint=args.resume or None)

    if args.skip_save:
        os.makedirs(args.output_dir, exist_ok=True)
        last = trainer.state.log_history[-1] if trainer.state.log_history else {}
        result = {
            "args": vars(args),
            "global_step": trainer.state.global_step,
            "train_runtime": last.get("train_runtime"),
            "train_loss": last.get("train_loss"),
            "peak_memory_gb": (
                torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None
            ),
        }
        with open(os.path.join(args.output_dir, "benchmark.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=str)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    if args.save_mode == "adapter":
        os.makedirs(args.output_dir, exist_ok=True)
        unwrapped.save_pretrained(args.output_dir)
        print(f"Saved LoRA adapter to {args.output_dir}")
    else:
        trainer.save_state()
        save_merged(unwrapped, processor, args.output_dir, used_unsloth)

    with open(os.path.join(args.output_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump({"cli": vars(args), "trainer": training_args.to_dict(), "n": len(dataset)},
                  f, ensure_ascii=False, indent=2, default=str)


if __name__ == "__main__":
    main()

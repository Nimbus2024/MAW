#!/usr/bin/env python3
"""统一 LLM→MLLM 遗忘训练框架（唯一训练入口）。

    L = 2[(1-γ)·L_obj(mm) + γ·L_obj(um)] + λ·KL(π_ref‖π_θ)

- baseline 组：`--gamma_mode static`（常数 γ，默认 0.5）
- MAW 组    ：`--gamma_mode ema_level`（动态 γ `σ(α·ŝ)`；`rho=0` 时即 `σ(α·gap)`）
- 方法 = `objectives.py` 里的插件；本文件不含任何具体方法逻辑。
- 按需前向：静态 γ 且 objective 不需要 w 时，**完全不前向 w**。

用法：
    python -m exp.unlearn.framework --objective GA --gamma_mode static --run_dir results/baseline/GA/<ts>
    python -m exp.unlearn.framework --objective simPO --gamma_mode ema_level --run_dir results/MAW/simPO/<ts>
"""
import argparse
import itertools
import json
import os
import time
from datetime import datetime

import torch
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer, get_scheduler
from peft import LoraConfig, get_peft_model
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from tqdm import tqdm

from .. import _paths
from . import grad
from ._common import load_model_and_processor, set_global_seed
from .backbones import get_backbone
from .controller import GammaController, DYNAMIC_MODES
from .data import build_forget_loader, build_retain_loader
from .objectives import OBJECTIVES, get_objective
from .retain import compute_retain_kl


def _build_model(args, objective):
    set_global_seed(args.seed)
    need_ref = objective.needs_ref or args.lmbda > 0
    model, ref_model, processor = load_model_and_processor(args, load_ref=need_ref)
    backbone = get_backbone(getattr(args, "backbone", "llava"))

    tokenizer = AutoTokenizer.from_pretrained(args.processor_dir, local_files_only=True)
    print("Tokenizer Length:", len(tokenizer))
    model.resize_token_embeddings(len(processor.tokenizer))
    if ref_model is not None:
        ref_model.resize_token_embeddings(len(processor.tokenizer))

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=backbone.find_lora_targets(model),
        init_lora_weights="gaussian",
    )
    args.lora_dropout = lora_config.lora_dropout
    args.lora_target_modules = sorted(lora_config.target_modules)
    # args.json 需在 lora 配置确定后写入，且仅主进程写
    if os.environ.get("LOCAL_RANK", "0") == "0":
        with open(os.path.join(args.config_dir, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=2, default=str)
    print("Applying LoRA...")
    model = get_peft_model(model, lora_config)
    if args.init_adapter:
        # 2B：从既有 checkpoint 分支（继续训练），用于 stage-wise γ* 搜索
        from peft import load_peft_weights, set_peft_model_state_dict
        w = load_peft_weights(args.init_adapter)
        msg = set_peft_model_state_dict(model, w)
        print(f"init_adapter loaded from {args.init_adapter}: {msg}")
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    if ref_model is not None:
        for param in ref_model.parameters():
            param.requires_grad = False
        ref_model.eval()
    return model, ref_model, processor


def main(args):
    objective = get_objective(args.objective)
    if args.objective == "RMU" and args.lmbda > 0:
        print("RMU: forcing lmbda=0 (RMU has its own retain term)")
        args.lmbda = 0.0
    if args.objective == "RMU" and args.gamma_mode in DYNAMIC_MODES:
        raise ValueError("RMU currently supports static gamma only")
    if args.objective == "AltPO" and args.lmbda > 0:
        print("AltPO: forcing lmbda=0 (AltPO has its own retain term)")
        args.lmbda = 0.0
    if args.objective == "AltPO" and args.gamma_mode in DYNAMIC_MODES:
        raise ValueError("AltPO currently supports static gamma only")
    if args.no_retain and args.lmbda > 0:
        raise ValueError("--no_retain 要求 --lmbda 0（forget-only 组不使用 retain KL）")
    controller = GammaController(args)

    model, ref_model, processor = _build_model(args, objective)

    dl_forget, n_forget = build_forget_loader(args, processor)
    dl_retain = None if args.no_retain else build_retain_loader(args, processor, n_forget)
    if args.no_retain:
        print("--no_retain: skip build_retain_loader (forget-only run, D_r untouched)")

    accelerator = Accelerator(
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)]
    )
    writer = SummaryWriter(log_dir=args.tensorboard_dir) if accelerator.is_main_process else None
    global_step = 0

    optimizer = AdamW(model.parameters(), lr=args.lr)
    lr_scheduler = get_scheduler(
        name="linear", optimizer=optimizer, num_warmup_steps=0,
        num_training_steps=len(dl_forget) * args.num_epochs,
    )

    to_prepare = [model, optimizer, dl_forget]
    if dl_retain is not None:
        to_prepare.append(dl_retain)
    to_prepare.append(lr_scheduler)
    if ref_model is not None:
        to_prepare.insert(1, ref_model)
    model, *prepared = accelerator.prepare(*to_prepare)
    it = iter(prepared)
    if ref_model is not None:
        ref_model = next(it)
    optimizer = next(it)
    dl_forget = next(it)
    dl_retain = next(it) if dl_retain is not None else None
    lr_scheduler = next(it)

    need_w = objective.needs_w or controller.needs_margin
    # 梯度归一组（balance 用）；alternate 只需 params 做范数诊断
    base_model = accelerator.unwrap_model(model)
    train_params, grad_groups = grad.make_groups(base_model, args.grad_norm_scope)
    print(f"== objective={args.objective} group={args.group} gamma_mode={args.gamma_mode} "
          f"grad_mode={args.grad_mode}/{args.grad_norm_scope} "
          f"needs_ref={objective.needs_ref} need_w={need_w} lambda={args.lmbda} ==")

    accum = max(1, args.grad_accum)
    if accum > 1 and args.grad_mode != "weighted_sum":
        raise ValueError("--grad_accum > 1 currently supports grad_mode=weighted_sum only")

    stop_training = False
    for epoch in range(args.num_epochs):
        model.train()
        total_loss = 0.0
        progress = tqdm(zip(dl_forget, dl_retain if dl_retain is not None
                            else itertools.repeat(None)),
                        desc=f"Epoch {epoch+1}", total=len(dl_forget))

        for pair_forget, pair_retain in progress:
            mm, um = pair_forget["mm"], pair_forget["um"]
            if pair_retain is None:
                ret_mm = ret_um = None
            else:
                ret_mm, ret_um = pair_retain["mm"], pair_retain["um"]
            w_mm = mm["batch_w"] if need_w else None
            w_um = um["batch_w"] if need_w else None

            if objective.needs_alt:
                loss_mm, rl_mm, rw_mm = objective.fn(
                    model, ref_model, mm["batch_l"], w_mm, args,
                    retain=ret_mm, alt=mm.get("batch_alt"))
                loss_um, rl_um, rw_um = objective.fn(
                    model, ref_model, um["batch_l"], w_um, args,
                    retain=ret_um, alt=um.get("batch_alt"))
            elif objective.needs_retain:
                loss_mm, rl_mm, rw_mm = objective.fn(
                    model, ref_model, mm["batch_l"], w_mm, args, retain=ret_mm)
                loss_um, rl_um, rw_um = objective.fn(
                    model, ref_model, um["batch_l"], w_um, args, retain=ret_um)
            else:
                loss_mm, rl_mm, rw_mm = objective.fn(
                    model, ref_model, mm["batch_l"], w_mm, args)
                loss_um, rl_um, rw_um = objective.fn(
                    model, ref_model, um["batch_l"], w_um, args)

            step_log = {"loss_mm": loss_mm.item(), "loss_um": loss_um.item()}
            if controller.needs_margin:
                with torch.no_grad():
                    m_mm = accelerator.reduce((rw_mm - rl_mm).mean(), reduction="mean")
                    m_um = accelerator.reduce((rw_um - rl_um).mean(), reduction="mean")
                    gap = float(m_mm - m_um)
                gamma, info = controller.update(gap)
                step_log.update(gamma=gamma, gap=gap, M_mm=float(m_mm), M_um=float(m_um), **info)
            else:
                gamma = controller.static_value()
                gap = 0.0
                step_log["gamma"] = gamma

            if args.grad_mode == "weighted_sum":
                loss_forget = 2.0 * ((1.0 - gamma) * loss_mm + gamma * loss_um)
                accelerator.backward(loss_forget / accum)
                step_total = loss_forget.item()
                if args.lmbda > 0:
                    l_ret = compute_retain_kl(model, ref_model, ret_mm)
                    u_ret = compute_retain_kl(model, ref_model, ret_um)
                    ret = args.lmbda * (l_ret + u_ret)
                    accelerator.backward(ret / accum)
                    step_log["l_ret_mm"] = l_ret.item()
                    step_log["l_ret_um"] = u_ret.item()
                    step_total += ret.item()
                if (global_step + 1) % accum == 0:
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    lr_scheduler.step()
            elif args.grad_mode == "balance":
                accelerator.backward(loss_mm)
                snap = grad.snapshot(train_params)
                accelerator.backward(loss_um)
                n_mm, n_um, cos = grad.stats(train_params, snap)
                grad.write_balanced(train_params, snap, grad_groups,
                                    1.0 - gamma, gamma, args.grad_norm_eps)
                step_log.update(g_norm_mm=n_mm, g_norm_um=n_um, g_cos=cos)
                step_total = loss_mm.item() + loss_um.item()
                if args.lmbda > 0:
                    l_ret = compute_retain_kl(model, ref_model, ret_mm)
                    u_ret = compute_retain_kl(model, ref_model, ret_um)
                    ret = args.lmbda * (l_ret + u_ret)
                    accelerator.backward(ret)
                    step_log["l_ret_mm"] = l_ret.item()
                    step_log["l_ret_um"] = u_ret.item()
                    step_total += ret.item()
                accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                lr_scheduler.step()
            else:
                base_lr = optimizer.param_groups[0]["lr"]
                step_total = 0.0
                if 1.0 - gamma > 0:
                    grad.set_lr(optimizer, base_lr * (1.0 - gamma))
                    accelerator.backward(loss_mm)
                    step_log["g_norm_mm"] = grad.global_norm(train_params)
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    step_total += loss_mm.item()
                if gamma > 0:
                    grad.set_lr(optimizer, base_lr * gamma)
                    accelerator.backward(loss_um)
                    step_log["g_norm_um"] = grad.global_norm(train_params)
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    step_total += loss_um.item()
                if args.lmbda > 0:
                    grad.set_lr(optimizer, base_lr)
                    l_ret = compute_retain_kl(model, ref_model, ret_mm)
                    u_ret = compute_retain_kl(model, ref_model, ret_um)
                    ret = args.lmbda * (l_ret + u_ret)
                    accelerator.backward(ret)
                    step_log["l_ret_mm"] = l_ret.item()
                    step_log["l_ret_um"] = u_ret.item()
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    step_total += ret.item()
                lr_scheduler.step()

            total_loss += step_total
            if writer is not None:
                writer.add_scalar("Loss/train", step_total, global_step)
                writer.add_scalar("gamma", gamma, global_step)
                writer.add_scalar("M/margin_gap", gap, global_step)
                if controller.needs_margin:
                    writer.add_scalar("M/multimodal_margin", float(m_mm), global_step)
                    writer.add_scalar("M/unimodal_margin", float(m_um), global_step)
                    writer.add_scalar("M/gap_ema", info["gap_ema"], global_step)
                    writer.add_scalar("controller/s", info["s"], global_step)
                    writer.add_scalar("controller/alpha_s", info["alpha_s"], global_step)
                    writer.add_scalar("controller/level_ema", info["level_ema"], global_step)
                    writer.add_scalar("controller/s_hat", info["s_hat"], global_step)
                for k in ("g_norm_mm", "g_norm_um", "g_cos"):
                    if k in step_log:
                        writer.add_scalar(f"grad/{k[2:]}", step_log[k], global_step)
            global_step += 1
            progress.set_postfix({k: (f"{v:.4f}" if isinstance(v, float) else v)
                                  for k, v in step_log.items()})
            if args.max_steps is not None and global_step >= args.max_steps:
                stop_training = True
                break

        avg_loss = total_loss / len(dl_forget)
        if writer is not None:
            writer.add_scalar("Loss/epoch", avg_loss, epoch)
        print(f"Epoch {epoch+1} - Avg Loss: {avg_loss:.4f}, gamma: {gamma:.4f}")

        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            epoch_dir = os.path.join(args.epoch_dir, f"epoch-{epoch + 1}", "model")
            os.makedirs(epoch_dir, exist_ok=True)
            accelerator.unwrap_model(model).save_pretrained(epoch_dir)
            print(f"Saved LoRA checkpoint: {epoch_dir}")
        if stop_training:
            break

    # Flush the last partial accumulation window.
    if accum > 1 and global_step % accum != 0:
        accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()

    if writer is not None:
        writer.close()

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_epoch_dir = os.path.join(args.epoch_dir, f"epoch-{epoch + 1}", "model")
        with open(os.path.join(final_epoch_dir, "base_model.json"), "w") as f:
            json.dump({"base_model": args.vanilla_dir, "method": args.objective,
                       "group": args.group, "gamma_mode": args.gamma_mode}, f)
        if os.path.lexists(args.save_dir):
            if os.path.islink(args.save_dir):
                os.unlink(args.save_dir)
            elif os.path.isdir(args.save_dir) and not os.listdir(args.save_dir):
                os.rmdir(args.save_dir)
            else:
                raise FileExistsError(f"Refusing to replace non-empty final adapter: {args.save_dir}")
        target = os.path.relpath(final_epoch_dir, os.path.dirname(args.save_dir))
        os.symlink(target, args.save_dir, target_is_directory=True)

        with open(os.path.join(args.config_dir, "controller_state.json"), "w") as f:
            json.dump(controller.state(), f, indent=2)

    print(f"Model saved to: {args.save_dir}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Unified LLM->MLLM unlearning framework (pluggable objectives)")
    parser.add_argument("--objective", choices=sorted(OBJECTIVES), required=True)
    parser.add_argument("--group", choices=("baseline", "maw"), default="baseline")
    parser.add_argument("--model_id", type=str, default=_paths.VANILLA)
    parser.add_argument("--processor_dir", type=str, default=_paths.ORIGIN)
    parser.add_argument("--vanilla_dir", type=str, default=_paths.ORIGIN,
                        help="SFT/origin model path (policy init; also π_ref when needed)")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument("--data_split_dir", type=str, default=_paths.UMU_BENCH)
    parser.add_argument("--backbone", choices=("llava", "qwen3vl"), default="llava",
                        help="model family; Qwen3-VL needs a merged origin in --vanilla_dir")
    parser.add_argument("--forget_split_ratio", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=1,
                        help="micro-batch accumulation; >1 currently supported for weighted_sum only")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--init_adapter", type=str, default=None,
                        help="从既有 LoRA checkpoint 分支继续训练（2B stage-wise 搜索用）")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    # objective hyperparams
    parser.add_argument("--beta", type=float, default=0.4, help="DPO/NPO/simPO temperature")
    parser.add_argument("--obj_gamma", type=float, default=0.0,
                        help="NPO/simPO margin threshold (distinct from controller gamma)")
    parser.add_argument("--coeff", choices=("inv_beta", "one"), default="inv_beta",
                        help="DPO forget loss coefficient: /beta or 1")
    # RMU / AltPO (extended-interface methods)
    parser.add_argument("--rmu_layer", type=int, default=7,
                        help="decoder module index for RMU hidden states")
    parser.add_argument("--rmu_steering", type=float, default=6.5,
                        help="RMU steering coefficient c (tune per model)")
    parser.add_argument("--rmu_forget_w", type=float, default=1.0)
    parser.add_argument("--rmu_retain_w", type=float, default=1.0)
    parser.add_argument("--rmu_seed", type=int, default=42)
    parser.add_argument("--altpo_m", type=int, default=3,
                        help="number of alternate answers per forget sample")
    parser.add_argument("--altpo_retain_w", type=float, default=1.0)
    # UNDIAL (reference-relative self-distillation, retain-set-free)
    parser.add_argument("--undial_gamma", type=float, default=4.0,
                        help="UNDIAL logit demotion strength (paper: 2/4/8)")
    parser.add_argument("--undial_target", choices=("gold", "argmax"), default="gold",
                        help="demote the gold answer token or pi_ref's own top-1 token")
    # controller
    parser.add_argument("--gamma_mode",
                        choices=("static", "ema_level"),
                        default="static")
    parser.add_argument("--gamma", type=float, default=0.5,
                        help="静态 γ（baseline 组，可搜）")
    parser.add_argument("--alpha", type=float, default=1.0, help="控制器 sigmoid 增益")
    parser.add_argument("--rho", type=float, default=0.0,
                        help="gap 水平 EMA 平滑系数（ema_level）；0 = 纯瞬时 gap（可搜，最后搜）")
    parser.add_argument("--bias_correct", choices=("on", "off"), default="on")
    # retain
    parser.add_argument("--lmbda", type=float, default=1.5, help="retain KL 权重（可搜）")
    parser.add_argument("--no_retain", action="store_true",
                        help="不构建 retain loader（forget-only 组；要求 --lmbda 0）")
    parser.add_argument("--grad_mode", choices=("weighted_sum", "balance", "alternate"),
                        default="weighted_sum",
                        help="weighted_sum=loss 加权; balance=各模态梯度归一后相加; "
                             "alternate=mm/um 分别 backward+step（γ 作步长分配）")
    parser.add_argument("--grad_norm_scope", choices=("layer", "global"), default="layer",
                        help="balance 模式的归一尺度：逐层 or 全局")
    parser.add_argument("--grad_norm_eps", type=float, default=1e-12)
    parser.add_argument("--seed", type=int, default=42, help="random seed (for multi-seed runs)")
    return parser


def _default_run_dir(args):
    if args.group == "baseline":
        return os.path.join("results", "baseline", args.objective)
    return os.path.join("results", "MAW", args.objective)


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.num_epochs < 1:
        raise SystemExit("--num_epochs must be at least 1")
    if args.gamma_mode in DYNAMIC_MODES and not 0 <= args.rho < 1:
        raise SystemExit("--rho must be in [0, 1) for dynamic gamma modes")
    if args.gamma_mode == "static" and not 0.0 <= args.gamma <= 1.0:
        raise SystemExit("--gamma must be in [0, 1]")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = args.run_dir or os.path.join(_default_run_dir(args), timestamp)
    config_dir = os.path.join(run_dir, "config")
    runs_dir = os.path.join(run_dir, "runs")
    save_dir = args.save_dir or os.path.join(run_dir, "model")
    tb_dir = os.path.join(run_dir, "logs", "tensorboard")
    for directory in (config_dir, runs_dir, tb_dir):
        os.makedirs(directory, exist_ok=True)

    args.run_dir = run_dir
    args.save_dir = save_dir
    args.epoch_dir = runs_dir
    args.config_dir = config_dir
    args.tensorboard_dir = tb_dir
    print(f"Run dir: {run_dir}\nModel save dir: {save_dir}\nTensorBoard: {tb_dir}")

    try:
        main(args)
    except Exception:
        import traceback
        crash = {"timestamp": datetime.now().strftime("%y%m%d_%H%M%S"),
                 "traceback": traceback.format_exc()}
        with open(os.path.join(config_dir, "crash_report.json"), "w") as f:
            json.dump(crash, f, indent=2)
        print(f"Crash report saved to {os.path.join(config_dir, 'crash_report.json')}")
        raise

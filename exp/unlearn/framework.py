#!/usr/bin/env python3
"""统一 LLM→MLLM 遗忘训练框架（唯一训练入口）。

- baseline 组（默认）：**交替更新**，每个 micro-batch 做两次独立更新
      mm: 前向→反传→step；um: 前向→反传→step
  步长 = lr（不拆、不按 loss 尺度加权）。一次只有一张计算图存活。
  理由：Adam 的 RMS 归一让尺度大的 loss 主导，直接相加需要额外的平衡技巧。
- MAPO 组：`--gamma_mode ema_level`（动态 γ `σ(α·ŝ)`），走
      L = 2[(1-γ)·L_obj(mm) + γ·L_obj(um)]
  `--grad_mode weighted_sum`（或 balance），γ 由 DPO 隐式 reward 的 margin 驱动。
- 默认 forget-only：`--lmbda 0` 时不构建 retain loader；若 `--lmbda > 0`，
  在 retain set 答案 token 上加入 forward KL(pi_ref||pi_theta) 正则项。
- 方法 = `methods/` 里的插件；本文件不含任何具体方法逻辑。
- 按需前向：objective 不需要 w 时不前向 w。
- `--fp32_logp`：loss 路径的 log_softmax 升 fp32（只影响数值）。

用法：
    python -m exp.unlearn.framework --objective GA --gamma_mode static --run_dir results/baseline/GA/<ts>
    python -m exp.unlearn.framework --objective simPO --gamma_mode ema_level --run_dir results/MAPO/simPO/<ts>
"""
import argparse
import itertools
import json
import math
import os
import re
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
from ._common import load_model_and_processor, set_fp32_logprob, set_global_seed
from .backbones import get_backbone
from .backbones.base import first_attr
from .controller import GammaController, DYNAMIC_MODES
from .data import build_forget_loader, build_retain_loader
from .retain_kl import compute_retain_kl
from .objectives import OBJECTIVES, get_objective


def _set_ckpt_every(model, n):
    """只对每 n 层的第 0 层做 gradient checkpointing；其余层保留激活换热算。"""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    layers = first_attr(base, [
        "model.language_model.layers", "language_model.layers",
        "model.layers", "layers",
    ])
    if layers is None:
        raise AttributeError("cannot locate decoder layers for --ckpt_every")
    kept = 0
    for i, layer in enumerate(layers):
        if i % n != 0:
            layer.gradient_checkpointing = False
            kept += 1
    print(f"ckpt_every={n}: checkpoint {len(layers) - kept}/{len(layers)} layers, "
          f"{kept} layers keep activations")


# PAVA Appendix A.2: IE-top decoder MLP layers, K = L/4, layers 0/1 excluded.
PAVA_DEFAULT_LAYERS = {
    "llava": [7, 8, 9, 10, 13, 14, 15, 18],
    "qwen3vl": [8, 12, 13, 15, 16, 18, 20, 21, 22],
}


def _parse_pava_layers(args):
    raw = (getattr(args, "pava_layers", "") or "").strip()
    if raw:
        return sorted({int(x) for x in raw.split(",") if x.strip()})
    return list(PAVA_DEFAULT_LAYERS[args.backbone])


def _filter_lora_targets_by_layer(model, backbone, args):
    """Restrict LoRA target modules to selected decoder layers and/or MLP projections."""
    names = backbone.find_lora_targets(model)
    selected = list(names)
    found = set()
    raw = (getattr(args, "lora_layers", "") or "").strip()
    if raw:
        layers = sorted({int(x.strip()) for x in raw.split(",") if x.strip()})
        pat = re.compile(r"\.layers\.(\d+)\.")
        selected = []
        for name in names:
            m = pat.search(name)
            if m and int(m.group(1)) in layers:
                selected.append(name)
                found.add(int(m.group(1)))
        if not selected:
            raise ValueError(
                f"LoRA layer filter {layers} matched no target modules; sample names: {names[:5]}")
        missing = sorted(set(layers) - found)
        if missing:
            print(f"WARNING: no LoRA modules found in layers {missing}")
    if getattr(args, "lora_mlp_only", False):
        mlp_suffixes = (".gate_proj", ".up_proj", ".down_proj")
        selected = [n for n in selected if n.endswith(mlp_suffixes)]
        if not selected:
            raise ValueError("LoRA MLP-only filter matched no target modules")
    if raw or getattr(args, "lora_mlp_only", False):
        where = f"layers {sorted(found)}" if raw else "all layers"
        print(f"LoRA restricted to {where}, mlp_only={getattr(args, 'lora_mlp_only', False)}: "
              f"{len(selected)}/{len(names)} modules")
    return sorted(selected)


def _pava_lora_targets(model, backbone, args):
    layers = set(_parse_pava_layers(args))
    names = backbone.find_lora_targets(model)
    pat = re.compile(r"\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)$")
    selected = []
    for name in names:
        m = pat.search(name)
        if m and int(m.group(1)) in layers:
            selected.append(name)
    if not selected:
        sample = names[:5]
        raise ValueError(
            f"PAVA could not find MLP targets in layers {sorted(layers)}; "
            f"sample module names: {sample}")
    args.pava_layers = ",".join(str(x) for x in sorted(layers))
    print(f"PAVA: LoRA only on MLP layers {sorted(layers)} ({len(selected)} modules)")
    return sorted(selected)


def _build_model(args, objective):
    set_global_seed(args.seed)
    need_ref = objective.needs_ref or getattr(args, "lmbda", 0.0) > 0
    model, ref_model, processor = load_model_and_processor(args, load_ref=need_ref)
    backbone = get_backbone(getattr(args, "backbone", "llava"))

    # 训练期不需要 KV cache（K/V 本来就要留给 backward，这里只是别让它返回）
    model.config.use_cache = False
    if ref_model is not None:
        ref_model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(args.processor_dir, local_files_only=True)
    print("Tokenizer Length:", len(tokenizer))
    model.resize_token_embeddings(len(processor.tokenizer))
    if ref_model is not None:
        ref_model.resize_token_embeddings(len(processor.tokenizer))
    # Used by on-policy generation / padding in joint objectives.
    args.pad_token_id = int(processor.tokenizer.pad_token_id or 0)
    eos_id = processor.tokenizer.eos_token_id
    args.eos_token_id = int(eos_id) if eos_id is not None else None

    if args.objective == "PAVA":
        lora_targets = _pava_lora_targets(model, backbone, args)
    else:
        lora_targets = _filter_lora_targets_by_layer(model, backbone, args)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_targets,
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
        if args.ckpt_every > 1:
            _set_ckpt_every(model, args.ckpt_every)
    model.print_trainable_parameters()

    if ref_model is not None:
        for param in ref_model.parameters():
            param.requires_grad = False
        ref_model.eval()
    return model, ref_model, processor


def main(args):
    objective = get_objective(args.objective)
    if getattr(objective, "joint", False):
        if args.grad_mode != "weighted_sum":
            raise ValueError(f"{objective.name} joint objective requires --grad_mode weighted_sum")
        if args.grad_accum != 1:
            raise ValueError(f"{objective.name} currently requires --grad_accum 1")
        if getattr(args, "lmbda", 0.0) > 0:
            raise ValueError(f"{objective.name} has its own retain term; set --lmbda 0")
    if args.grad_mode == "alternate":
        if args.group not in ("baseline", "mapo"):
            raise ValueError("--grad_mode alternate 只用于 baseline/MAPO 组")
        if args.grad_accum > 1:
            raise ValueError("--grad_mode alternate 要求 --grad_accum 1")
    set_fp32_logprob(args.fp32_logp)
    controller = GammaController(args)

    model, ref_model, processor = _build_model(args, objective)

    dl_forget, n_forget = build_forget_loader(args, processor)
    dl_retain = (build_retain_loader(args, processor, n_forget)
                 if objective.needs_retain or getattr(args, "lmbda", 0.0) > 0 else None)

    accelerator = Accelerator(
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)]
    )
    writer = SummaryWriter(log_dir=args.tensorboard_dir) if accelerator.is_main_process else None
    global_step = 0

    optimizer = AdamW(model.parameters(), lr=args.lr)
    alternate_mode = args.grad_mode == "alternate"
    steps_per_batch = 2 if alternate_mode else 1
    if args.max_steps is not None:
        num_training_steps = int(args.max_steps) * steps_per_batch
    else:
        num_training_steps = len(dl_forget) * args.num_epochs * steps_per_batch
    lr_scheduler = get_scheduler(
        name=getattr(args, "lr_schedule", "linear"),
        optimizer=optimizer,
        num_warmup_steps=int(getattr(args, "warmup_steps", 0)),
        num_training_steps=num_training_steps,
    )

    start_epoch = 0
    resume_updates = 0
    if getattr(args, "resume_state", None):
        state_path = args.resume_state
        if os.path.isdir(state_path):
            state_path = os.path.join(state_path, "trainer_state.pt")
        state = torch.load(state_path, map_location="cpu")
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        else:
            print("Resume state has no optimizer state; starting Adam moments fresh")
        lr_scheduler.load_state_dict(state["scheduler"])
        global_step = int(state.get("global_step", 0))
        resume_updates = int(state.get("updates", 0))
        start_epoch = int(state.get("epoch", 0))
        if start_epoch >= args.num_epochs:
            raise ValueError(
                f"--resume_state epoch={start_epoch} >= --num_epochs={args.num_epochs}; "
                "pass --num_epochs as the TOTAL target epochs")
        # Re-align the current LR with the (possibly extended) linear schedule.
        last_epoch = int(getattr(lr_scheduler, "last_epoch", 0))
        warm = int(getattr(args, "warmup_steps", 0))
        if warm > 0 and last_epoch < warm:
            factor = float(last_epoch) / float(max(1, warm))
        elif getattr(args, "lr_schedule", "linear") == "cosine":
            prog = min(1.0, max(0.0, (last_epoch - warm) / float(max(1, num_training_steps - warm))))
            factor = 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            factor = max(0.0, 1.0 - (last_epoch - warm) / float(max(1, num_training_steps - warm)))
        for group in optimizer.param_groups:
            group["lr"] = float(args.lr) * factor
        print(f"Resumed trainer state from {state_path}: "
              f"epoch={start_epoch} global_step={global_step} updates={resume_updates} "
              f"last_lr_epoch={last_epoch} next_lr={float(args.lr) * factor:.3e}")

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
          f"needs_ref={objective.needs_ref} need_w={need_w} ==")

    accum = max(1, args.grad_accum)
    if accum > 1 and args.grad_mode != "weighted_sum":
        raise ValueError("--grad_accum > 1 currently supports grad_mode=weighted_sum only")
    if getattr(args, "gd_balance", False):
        if not (getattr(objective, "needs_retain", False)
                and not getattr(objective, "joint", False)
                and args.grad_mode == "alternate"):
            raise ValueError("--gd_balance requires retain-aware alternate mode (GD)")
        if args.group != "baseline":
            raise ValueError("--gd_balance currently supports baseline group only")
    if getattr(args, "gd_balance", False) and getattr(args, "lmbda", 0.0) > 0:
        raise ValueError("--gd_balance and --lmbda cannot be combined")

    def _obj_loss(batch_l, w_b, retain_b=None):
        """按 objective 的接口需求调用；交替模式下每次只算一个分支。"""
        if getattr(objective, "needs_retain", False) and not getattr(objective, "joint", False):
            out = objective.fn(model, ref_model, batch_l, w_b, args, retain=retain_b)
            # retain-aware baselines (e.g. GD) return an aux dict as the 4th item.
            return out if len(out) == 3 else (out[0], out[1], out[2])
        return objective.fn(model, ref_model, batch_l, w_b, args)

    updates = resume_updates
    cur_gamma = 0.5
    stop_training = False
    for epoch in range(start_epoch, args.num_epochs):
        model.train()
        total_loss = 0.0
        if dl_retain is not None:
            batch_iter = itertools.zip_longest(dl_forget, dl_retain)
        else:
            batch_iter = ((b, None) for b in dl_forget)
        progress = tqdm(batch_iter, desc=f"Epoch {epoch+1}", total=len(dl_forget))

        for pair_forget, pair_retain in progress:
            mm, um = pair_forget["mm"], pair_forget["um"]
            w_mm = mm["batch_w"] if need_w else None
            w_um = um["batch_w"] if need_w else None

            if getattr(objective, "joint", False):
                loss, aux = objective.fn(
                    model, ref_model, mm, um, args, retain=pair_retain)
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                updates += 1
                optimizer.zero_grad()
                lr_scheduler.step()
                gamma = controller.static_value()
                gap = 0.0
                step_total = float(loss.item())
                step_log = dict(aux)
                step_log["loss"] = step_total
                step_log["gamma"] = gamma
            elif alternate_mode:
                # 交替更新：mm 一次 step、um 一次 step；一次只活一张计算图。
                # MAPO（动态控制器）用 γ 分配两个独立 step 的步长：
                #   lr_mm = 2*(1-γ)*lr, lr_um = 2*γ*lr  （γ=.5 时各为满 lr）
                # gamma 在 batch 末端由本 batch 的 margin gap 更新，下一步生效。
                step_log = {}
                step_total = 0.0
                dynamic_alt = controller.needs_margin and args.group == "mapo"
                base_lr = optimizer.param_groups[0]["lr"] if dynamic_alt else None
                if dynamic_alt:
                    gamma = cur_gamma
                    step_log["gamma"] = gamma
                else:
                    gamma = 0.0
                rewards = {}
                for tag, batch_l, w_b in (
                        ("mm", mm["batch_l"], w_mm),
                        ("um", um["batch_l"], w_um)):
                    if dynamic_alt:
                        scale = 2.0 * ((1.0 - gamma) if tag == "mm" else gamma)
                        grad.set_lr(optimizer, base_lr * scale)
                    retain_b = pair_retain[tag] if pair_retain is not None else None
                    if getattr(args, "gd_balance", False):
                        from .methods.gd import gd_parts
                        parts = gd_parts(model, ref_model, batch_l, w_b, args, retain=retain_b)
                        gd_gamma = float(getattr(args, "gd_gamma", 1.0))
                        acc_grads = [None] * len(train_params)
                        norm_info = {}
                        part_vals = {}
                        val = 0.0
                        for pname, ploss in parts:
                            optimizer.zero_grad(set_to_none=True)
                            accelerator.backward(ploss)
                            weight = 1.0 if pname == "forget" else gd_gamma
                            n2 = 0.0
                            g_list = []
                            for i, p in enumerate(train_params):
                                g = p.grad.detach().float() if p.grad is not None else None
                                g_list.append(g)
                                if g is not None:
                                    n2 += float(g.pow(2).sum())
                            norm = max(n2 ** 0.5, 1e-12)
                            norm_info[pname] = norm
                            for i, g in enumerate(g_list):
                                if g is None:
                                    continue
                                if acc_grads[i] is None:
                                    acc_grads[i] = weight * (g / norm)
                                else:
                                    acc_grads[i] = acc_grads[i] + weight * (g / norm)
                            pv = float(ploss.detach().item())
                            part_vals[pname] = pv
                            val += weight * pv
                        optimizer.zero_grad(set_to_none=True)
                        for p, g in zip(train_params, acc_grads):
                            if g is not None:
                                p.grad = g.to(dtype=p.dtype)
                        accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        updates += 1
                        optimizer.zero_grad()
                        if not dynamic_alt:
                            lr_scheduler.step()
                        rl, rw = None, None
                        step_log[f"grad_norm_f_{tag}"] = norm_info.get("forget", 0.0)
                        step_log[f"grad_norm_r_{tag}"] = norm_info.get("retain", 0.0)
                        step_log[f"loss_forget_{tag}"] = part_vals.get("forget", 0.0)
                        step_log[f"loss_retain_{tag}"] = part_vals.get("retain", 0.0)
                    else:
                        if getattr(objective, "parts_fn", None) is not None:
                            # Sequential branch-wise backward: each yielded loss part
                            # is backwards-ed and freed before the next forward, so
                            # FLOPs are unchanged but peak graph memory is halved.
                            gen = objective.parts_fn(model, ref_model, batch_l, w_b, args)
                            rl, rw = None, None
                            base_val = 0.0
                            for ploss, prl, prw in gen:
                                if prl is not None:
                                    rl = prl
                                if prw is not None:
                                    rw = prw
                                base_val += float(ploss.detach().item())
                                accelerator.backward(ploss)
                                del ploss
                            if getattr(args, "lmbda", 0.0) > 0:
                                kl = compute_retain_kl(model, ref_model, retain_b)
                                kl_val = float(kl.detach().item())
                                step_log[f"kl_{tag}"] = kl_val
                                accelerator.backward(float(args.lmbda) * kl)
                                del kl
                                val = base_val + float(args.lmbda) * kl_val
                            else:
                                val = base_val
                        else:
                            loss, rl, rw = _obj_loss(batch_l, w_b, retain_b)
                            if getattr(args, "lmbda", 0.0) > 0:
                                # Backward the base loss first so its graph is freed before
                                # the retain-KL forward; avoids holding two 7B graphs at once.
                                base_val = float(loss.detach().item())
                                accelerator.backward(loss)
                                del loss
                                kl = compute_retain_kl(model, ref_model, retain_b)
                                kl_val = float(kl.detach().item())
                                step_log[f"kl_{tag}"] = kl_val
                                accelerator.backward(float(args.lmbda) * kl)
                                del kl
                                val = base_val + float(args.lmbda) * kl_val
                            else:
                                accelerator.backward(loss)
                                val = float(loss.item())
                        accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        updates += 1
                        optimizer.zero_grad()
                        if not dynamic_alt:
                            lr_scheduler.step()
                    rewards[tag] = (rl, rw)
                    step_log[f"loss_{tag}"] = val
                    step_total += val
                if dynamic_alt:
                    lr_scheduler.step()
                    lr_scheduler.step()
                    with torch.no_grad():
                        rl_mm, rw_mm = rewards["mm"]
                        rl_um, rw_um = rewards["um"]
                        m_mm = accelerator.reduce((rw_mm - rl_mm).mean(), reduction="mean")
                        m_um = accelerator.reduce((rw_um - rl_um).mean(), reduction="mean")
                        gap = float(m_mm - m_um)
                    gamma_next, info = controller.update(gap)
                    step_log.update(gap=gap, M_mm=float(m_mm), M_um=float(m_um),
                                    gamma_next=gamma_next, **info)
                    cur_gamma = gamma_next
                else:
                    gap = 0.0
                    step_log["gamma"] = 0.0
            else:
                if args.grad_mode == "weighted_sum" and accum == 1:
                    # 单图 weighted_sum：顺序 mm/um forward->backward，先保存 mm 梯度
                    # （只保存可训练参数，LoRA 约几十 MB），等两个 margin 都拿到后
                    # 再由 controller 得到 γ，组合 2[(1-γ)g_mm + γ g_um] 做一次 step。
                    # 同一时刻只有一张计算图存活。
                    loss_mm, rl_mm, rw_mm = objective.fn(
                        model, ref_model, mm["batch_l"], w_mm, args)
                    if getattr(args, "lmbda", 0.0) > 0:
                        loss_mm = loss_mm + float(args.lmbda) * compute_retain_kl(
                            model, ref_model, pair_retain["mm"])
                    loss_mm_val = float(loss_mm.item())
                    accelerator.backward(loss_mm)
                    saved_mm_grad = {}
                    for p in model.parameters():
                        if not p.requires_grad:
                            continue
                        saved_mm_grad[id(p)] = (
                            p.grad.detach().clone() if p.grad is not None else None)
                    optimizer.zero_grad(set_to_none=True)
                    del loss_mm

                    loss_um, rl_um, rw_um = objective.fn(
                        model, ref_model, um["batch_l"], w_um, args)
                    if getattr(args, "lmbda", 0.0) > 0:
                        loss_um = loss_um + float(args.lmbda) * compute_retain_kl(
                            model, ref_model, pair_retain["um"])
                    loss_um_val = float(loss_um.item())
                    accelerator.backward(loss_um)
                    del loss_um

                    step_log = {"loss_mm": loss_mm_val, "loss_um": loss_um_val}
                    if controller.needs_margin:
                        with torch.no_grad():
                            m_mm = accelerator.reduce((rw_mm - rl_mm).mean(), reduction="mean")
                            m_um = accelerator.reduce((rw_um - rl_um).mean(), reduction="mean")
                            gap = float(m_mm - m_um)
                        gamma, info = controller.update(gap)
                        cur_gamma = gamma
                        step_log.update(gamma=gamma, gap=gap,
                                        M_mm=float(m_mm), M_um=float(m_um), **info)
                    else:
                        gamma = controller.static_value()
                        gap = 0.0
                        step_log["gamma"] = gamma

                    for p in model.parameters():
                        if not p.requires_grad:
                            continue
                        gm = saved_mm_grad.get(id(p))
                        gu = p.grad
                        if gm is None and gu is None:
                            continue
                        if gm is None:
                            gm = torch.zeros_like(gu)
                        if gu is None:
                            gu = torch.zeros_like(gm)
                        p.grad = 2.0 * ((1.0 - gamma) * gm + gamma * gu)
                    saved_mm_grad.clear()
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    updates += 1
                    optimizer.zero_grad()
                    lr_scheduler.step()
                    step_total = 2.0 * ((1.0 - gamma) * loss_mm_val + gamma * loss_um_val)
                else:
                    loss_mm, rl_mm, rw_mm = objective.fn(
                        model, ref_model, mm["batch_l"], w_mm, args)
                    loss_um, rl_um, rw_um = objective.fn(
                        model, ref_model, um["batch_l"], w_um, args)
                    if getattr(args, "lmbda", 0.0) > 0:
                        kl_mm = compute_retain_kl(model, ref_model, pair_retain["mm"])
                        kl_um = compute_retain_kl(model, ref_model, pair_retain["um"])
                        loss_mm = loss_mm + float(args.lmbda) * kl_mm
                        loss_um = loss_um + float(args.lmbda) * kl_um

                    step_log = {"loss_mm": loss_mm.item(), "loss_um": loss_um.item()}
                    if controller.needs_margin:
                        with torch.no_grad():
                            m_mm = accelerator.reduce((rw_mm - rl_mm).mean(), reduction="mean")
                            m_um = accelerator.reduce((rw_um - rl_um).mean(), reduction="mean")
                            gap = float(m_mm - m_um)
                        gamma, info = controller.update(gap)
                        cur_gamma = gamma
                        step_log.update(gamma=gamma, gap=gap, M_mm=float(m_mm), M_um=float(m_um), **info)
                    else:
                        gamma = controller.static_value()
                        gap = 0.0
                        step_log["gamma"] = gamma

                    if args.grad_mode == "weighted_sum":
                        loss_forget = 2.0 * ((1.0 - gamma) * loss_mm + gamma * loss_um)
                        accelerator.backward(loss_forget / accum)
                        step_total = loss_forget.item()
                        if (global_step + 1) % accum == 0:
                            accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                            optimizer.step()
                            updates += 1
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
                        accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        updates += 1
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
                            updates += 1
                            optimizer.zero_grad()
                            step_total += loss_mm.item()
                        if gamma > 0:
                            grad.set_lr(optimizer, base_lr * gamma)
                            accelerator.backward(loss_um)
                            step_log["g_norm_um"] = grad.global_norm(train_params)
                            accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                            optimizer.step()
                            updates += 1
                            optimizer.zero_grad()
                            step_total += loss_um.item()
                        lr_scheduler.step()

            total_loss += step_total
            if writer is not None:
                writer.add_scalar("Loss/train", step_total, global_step)
                writer.add_scalar("gamma", gamma, global_step)
                if "gamma_next" in step_log:
                    writer.add_scalar("gamma_next", step_log["gamma_next"], global_step)
                writer.add_scalar("M/margin_gap", gap, global_step)
                if "M_mm" in step_log:
                    writer.add_scalar("M/multimodal_margin", step_log["M_mm"], global_step)
                    writer.add_scalar("M/unimodal_margin", step_log["M_um"], global_step)
                if controller.needs_margin and "gap_ema" in step_log:
                    writer.add_scalar("M/gap_ema", step_log["gap_ema"], global_step)
                    writer.add_scalar("controller/s", step_log["s"], global_step)
                    writer.add_scalar("controller/alpha_s", step_log["alpha_s"], global_step)
                    writer.add_scalar("controller/level_ema", step_log["level_ema"], global_step)
                    writer.add_scalar("controller/s_hat", step_log["s_hat"], global_step)
                for k in ("g_norm_mm", "g_norm_um", "g_cos"):
                    if k in step_log:
                        writer.add_scalar(f"grad/{k[2:]}", step_log[k], global_step)
                for k in ("kl_mm", "kl_um"):
                    if k in step_log:
                        writer.add_scalar(f"kl/{k[3:]}", step_log[k], global_step)
                for k in ("loss_forget_mm", "loss_forget_um",
                          "loss_retain_mm", "loss_retain_um",
                          "grad_norm_f_mm", "grad_norm_f_um",
                          "grad_norm_r_mm", "grad_norm_r_um"):
                    if k in step_log:
                        writer.add_scalar(f"gd/{k}", step_log[k], global_step)
                if getattr(objective, "joint", False):
                    for k, v in step_log.items():
                        if isinstance(v, (int, float)):
                            writer.add_scalar(f"metrics/{k}", v, global_step)
            global_step += 1
            progress.set_postfix({k: (f"{v:.4f}" if isinstance(v, float) else v)
                                  for k, v in step_log.items()})
            if args.max_steps is not None and global_step >= args.max_steps:
                stop_training = True
                break

        avg_loss = total_loss / max(1, len(dl_forget) * steps_per_batch)
        if writer is not None:
            writer.add_scalar("Loss/epoch", avg_loss, epoch)
        print(f"Epoch {epoch+1} - Avg Loss: {avg_loss:.4f}, gamma: {gamma:.4f}, "
              f"lr: {optimizer.param_groups[0]['lr']:.3e}, "
              f"updates: {updates}")
        if torch.cuda.is_available():
            # 累加器峰值（不是 nvidia-smi 采样），用于拆解显存构成
            print(f"PEAK_ALLOC_GIB={torch.cuda.max_memory_allocated() / 2**30:.2f} "
                  f"PEAK_RESERVED_GIB={torch.cuda.max_memory_reserved() / 2**30:.2f}")

        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            epoch_dir = os.path.join(args.epoch_dir, f"epoch-{epoch + 1}", "model")
            os.makedirs(epoch_dir, exist_ok=True)
            accelerator.unwrap_model(model).save_pretrained(epoch_dir)
            state_path = os.path.join(args.epoch_dir, f"epoch-{epoch + 1}", "trainer_state.pt")
            # Keep the scheduler/step state lightweight by default; optimizer
            # moments are large (100+ MB per checkpoint for LoRA Adam) and hit
            # the persistent-disk quota over long runs.
            state_payload = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "updates": updates,
                "scheduler": lr_scheduler.state_dict(),
            }
            if getattr(args, "save_optimizer_state", False):
                state_payload["optimizer"] = optimizer.state_dict()
            torch.save(state_payload, state_path)
            print(f"Saved LoRA checkpoint: {epoch_dir} (+ trainer_state.pt)")
        if stop_training:
            break

    # Flush the last partial accumulation window.
    if accum > 1 and global_step % accum != 0:
        accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        updates += 1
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
    parser.add_argument("--group", choices=("baseline", "mapo"), default="baseline")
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
    parser.add_argument("--lr_schedule", choices=("linear", "cosine"), default="linear",
                        help="LR schedule; cosine matches the MAW/MAPO final setup")
    parser.add_argument("--warmup_steps", type=int, default=0,
                        help="linear warmup steps for lr_schedule")
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--init_adapter", type=str, default=None,
                        help="从既有 LoRA checkpoint 分支继续训练（2B stage-wise 搜索用）")
    parser.add_argument("--resume_state", type=str, default=None,
                        help="续训时加载 trainer_state.pt（scheduler + global_step；"
                             "若存在 optimizer 也会加载）；--num_epochs 表示总目标 epoch 数")
    parser.add_argument("--save_optimizer_state", action="store_true",
                        help="trainer_state.pt 中额外保存 optimizer 状态（文件很大，默认只存 scheduler/step）")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_layers", type=str, default="",
                        help="comma-separated decoder layer ids for LoRA targets; empty = all layers")
    parser.add_argument("--lora_mlp_only", action="store_true",
                        help="restrict LoRA targets to gate/up/down MLP projections")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    # objective hyperparams
    parser.add_argument("--beta", type=float, default=0.4, help="DPO/NPO/simPO temperature")
    parser.add_argument("--obj_gamma", type=float, default=0.0,
                        help="NPO/simPO margin threshold (distinct from controller gamma)")
    parser.add_argument("--coeff", choices=("inv_beta", "one"), default="inv_beta",
                        help="DPO forget loss coefficient: /beta or 1")
    # UNDIAL (reference-relative self-distillation, retain-set-free)
    parser.add_argument("--undial_gamma", type=float, default=4.0,
                        help="UNDIAL logit demotion strength (paper: 2/4/8)")
    parser.add_argument("--undial_target", choices=("gold", "argmax"), default="gold",
                        help="demote the gold answer token or pi_ref's own top-1 token")
    # FLAT / PAVA
    parser.add_argument("--flat_divergence", choices=("kl", "tv", "js", "pearson"),
                        default="kl", help="FLAT f-divergence variant (paper default: kl)")
    parser.add_argument("--pava_lambda", type=float, default=3.0,
                        help="PAVA visual-attribute anchor weight lambda (paper: 3)")
    parser.add_argument("--pava_layers", type=str, default="",
                        help="comma-separated decoder MLP layers to adapt; empty = paper defaults")
    parser.add_argument("--pava_anchor_file", type=str, default="",
                        help="PAVA anchor JSON; empty = <data_split_dir>/pava_anchors_forget_<ratio>.json")
    # GD (GradDiff): forget gradient ascent + retain answer CE minimization
    parser.add_argument("--gd_gamma", type=float, default=1.0,
                        help="weight gamma on the retain CE term in GD")
    parser.add_argument("--gd_balance", action="store_true",
                        help="GD: normalize forget/retain gradients by their global norms before summing")
    # Ours (Scheme B): group soft-min forget + on-policy retain SmoothL1
    parser.add_argument("--softmin_tau", type=float, default=1.0,
                        help="temperature tau > 0 for normalized soft-min over modality margins")
    parser.add_argument("--softmin_single_sided", action="store_true",
                        help="use z=-beta*logpi(y_k|x) instead of idk-minus-gold margin")
    parser.add_argument("--softmin_coeff", choices=("one", "inv_beta"), default="one",
                        help="forget-loss scale: exact -log sigmoid, or NPO-style 2/beta times it")
    parser.add_argument("--lambda_r", type=float, default=0.0,
                        help="weight lambda_r for on-policy retain reward SmoothL1")
    parser.add_argument("--retain_eta", type=float, default=1.0,
                        help="SmoothL1 threshold eta > 0 in reward space")
    parser.add_argument("--retain_ce", type=float, default=0.0,
                        help="optional lambda_ret for retain gold-answer CE (0=off)")
    parser.add_argument("--retain_gen_max_new_tokens", type=int, default=32,
                        help="max completion length when sampling y~pi_ref on retain prompts")
    parser.add_argument("--retain_gen_temperature", type=float, default=1.0)
    parser.add_argument("--retain_gen_top_p", type=float, default=1.0)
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
    parser.add_argument("--lmbda", type=float, default=0.0,
                        help="weight on retain-set answer-token forward KL(pi_ref||pi_theta) (0=off)")
    parser.add_argument("--grad_mode", choices=("weighted_sum", "balance", "alternate"),
                        default="weighted_sum",
                        help="weighted_sum=loss 加权; balance=各模态梯度归一后相加; "
                             "alternate=mm/um 分别 backward+step（γ 作步长分配）")
    parser.add_argument("--grad_norm_scope", choices=("layer", "global"), default="layer",
                        help="balance 模式的归一尺度：逐层 or 全局")
    parser.add_argument("--grad_norm_eps", type=float, default=1e-12)
    parser.add_argument("--ckpt_every", type=int, default=1,
                        help="gradient checkpointing 粒度：1=每层都做，n=每 n 层做一次（其余保留激活）")
    parser.add_argument("--fp32_logp", action="store_true",
                        help="loss 路径的 log_softmax 用 fp32（只影响数值，不省显存）")
    parser.add_argument("--seed", type=int, default=42, help="random seed (for multi-seed runs)")
    return parser


def _default_run_dir(args):
    if args.group == "baseline":
        return os.path.join("results", "baseline", args.objective)
    return os.path.join("results", "MAPO", args.objective)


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

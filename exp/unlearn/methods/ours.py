"""Group-softmin forgetting + forget-prompt SmoothL1 (Scheme B / OursB).

For a knowledge item k with modality forms m in {IT, PT}, the per-form
SimNPO-style implicit margin is

    z_{k,m}(theta) = beta * (mean log pi_theta(y_idk | x_{k,m})
                            - mean log pi_theta(y_k   | x_{k,m}))

(or z = -beta * mean log pi_theta(y_k | x) when single-sided).  The two
modality margins are coupled by a normalized soft-min with temperature tau:

    s_k = -1/tau * log( mean_m exp(-tau * z_{k,m}) )

and the group forget loss is -log sigmoid(s_k - gamma), averaged over items.
Smaller margins receive larger softmax weights, so the worse-forgotten modality
is automatically emphasized.

The retain term is forget-only (never reads retain_95).  It uses
non-answer, non-image prompt tokens of the forget batch.  For each forget sample we form the length-normalized prompt-token
log-probability under policy and frozen reference, take the reward difference

    delta(x) = beta * (mean_prompt_logp_theta - mean_prompt_logp_ref),

and penalize it with SmoothL1 (no centering).  This constrains drift on the
question/context tokens without sampling or scoring the forgotten answer.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .._common import _sequence_logprob, forward


def normalized_softmin(z: torch.Tensor, tau: float) -> torch.Tensor:
    """Soft-min over the last dimension with temperature tau > 0."""
    tau = float(tau)
    if tau <= 0:
        raise ValueError(f"softmin temperature tau must be > 0, got {tau}")
    neg = -tau * z
    lse = torch.logsumexp(neg, dim=-1)
    return -(lse - math.log(z.shape[-1])) / tau


def smooth_l1(u: torch.Tensor, eta: float) -> torch.Tensor:
    """SmoothL1 with threshold eta (matches torch SmoothL1Loss(beta=eta))."""
    eta = float(eta)
    if eta <= 0:
        raise ValueError(f"SmoothL1 eta must be > 0, got {eta}")
    abs_u = u.abs()
    return torch.where(abs_u <= eta, 0.5 * u * u / eta, abs_u - 0.5 * eta)


def _forward_lp(model, batch):
    logits = forward(model, batch).logits
    lp = _sequence_logprob(logits, batch["labels"], normalize=True)
    return logits, lp


def _margin_and_logits(model, batch_l, batch_w, beta, single_sided=False):
    """Per-sample margin z, reusing the policy forward on batch_l for retain."""
    logits_l, lp_l = _forward_lp(model, batch_l)
    if single_sided or batch_w is None:
        z = -float(beta) * lp_l
        return logits_l, z
    _, lp_w = _forward_lp(model, batch_w)
    z = float(beta) * (lp_w - lp_l)
    return logits_l, z


def _image_token_id(model):
    cfg = getattr(model, "config", None)
    for path in ("image_token_index", "image_token_id"):
        val = getattr(cfg, path, None)
        if isinstance(val, int):
            return val
    return None


def _prompt_smooth_l1(model, ref, logits, batch, args, beta, eta):
    """SmoothL1 on forget prompt-token reward differences (forget KL mask).

    `logits` is the already-computed policy forward on `batch` (shared with the
    forget margin), avoiding an extra policy forward per modality.  Mask:
    non-answer tokens under labels, non-padding tokens under attention_mask,
    and non-image tokens.
    """
    with torch.no_grad():
        ref_out = forward(ref, batch)
    labels = batch["labels"]
    attn = batch.get("attention_mask")
    input_ids = batch["input_ids"]
    valid = labels[:, 1:].eq(-100)
    if attn is not None:
        valid = valid & attn[:, 1:].bool()
    if batch.get("pixel_values") is not None:
        img_id = _image_token_id(model)
        if img_id is not None:
            valid = valid & input_ids[:, 1:].ne(img_id)

    targets = input_ids[:, 1:]
    deltas = []
    token_counts = []
    for i in range(input_ids.shape[0]):
        m = valid[i]
        n_tok = int(m.sum().item())
        token_counts.append(n_tok)
        if n_tok == 0:
            deltas.append(logits.sum() * 0.0)
            continue
        tgt = targets[i][m]
        p_logits = logits[i, :-1].float()[m]
        r_logits = ref_out.logits[i, :-1].float()[m]
        p_tok = F.log_softmax(p_logits, dim=-1).gather(
            -1, tgt.unsqueeze(-1)).squeeze(-1)
        r_tok = F.log_softmax(r_logits, dim=-1).gather(
            -1, tgt.unsqueeze(-1)).squeeze(-1)
        lp_theta = p_tok.mean()
        lp_ref = r_tok.mean()
        deltas.append(float(beta) * (lp_theta - lp_ref))
    delta = torch.stack(deltas)
    loss = smooth_l1(delta, eta).mean()
    aux = {
        "retain_l1": float(loss.detach().item()),
        "retain_delta": float(delta.detach().mean().item()),
        "retain_prompt_tokens": float(sum(token_counts)) / max(1, len(token_counts)),
    }
    return loss, aux


def ours(model, ref, mm, um, args, retain=None):
    """Joint group-softmin loss; `mm`/`um` are dicts with batch_l/batch_w."""
    if ref is None:
        raise ValueError("Ours requires the frozen reference model pi_ref")
    beta = float(args.beta)
    tau = float(getattr(args, "softmin_tau", 1.0))
    gamma = float(getattr(args, "obj_gamma", 0.0))
    single_sided = bool(getattr(args, "softmin_single_sided", False))

    logits_mm_l, z_mm = _margin_and_logits(
        model, mm["batch_l"], mm.get("batch_w"), beta, single_sided)
    logits_um_l, z_um = _margin_and_logits(
        model, um["batch_l"], um.get("batch_w"), beta, single_sided)
    z = torch.stack([z_mm, z_um], dim=-1)
    s = normalized_softmin(z, tau)
    loss_forget = -F.logsigmoid(s - gamma).mean()
    coeff = getattr(args, "softmin_coeff", "one")
    if coeff == "inv_beta":
        loss_forget = loss_forget * (2.0 / beta)
    elif coeff != "one":
        raise ValueError(f"unknown softmin_coeff: {coeff!r}")

    with torch.no_grad():
        weights = torch.softmax(-tau * z, dim=-1).mean(dim=0)
    aux = {
        "loss_forget": float(loss_forget.detach().item()),
        "z_mm": float(z_mm.detach().mean().item()),
        "z_um": float(z_um.detach().mean().item()),
        "softmin": float(s.detach().mean().item()),
        "w_mm": float(weights[0].item()),
        "w_um": float(weights[1].item()),
    }

    total = loss_forget
    lambda_r = float(getattr(args, "lambda_r", 0.0))
    ce_weight = float(getattr(args, "retain_ce", 0.0))
    if ce_weight > 0:
        raise ValueError("Ours uses forget-only prompt regularizer; set --retain_ce 0")
    if lambda_r > 0:
        eta = float(getattr(args, "retain_eta", 1.0))
        ret_mm, aux_mm = _prompt_smooth_l1(
            model, ref, logits_mm_l, mm["batch_l"], args, beta, eta)
        ret_um, aux_um = _prompt_smooth_l1(
            model, ref, logits_um_l, um["batch_l"], args, beta, eta)
        loss_retain = 0.5 * (ret_mm + ret_um)
        total = total + lambda_r * loss_retain
        aux["loss_retain"] = float(loss_retain.detach().item())
        for tag, a in (("mm", aux_mm), ("um", aux_um)):
            for k, v in a.items():
                aux[f"{k}_{tag}"] = v

    aux["loss_total"] = float(total.detach().item())
    return total, aux

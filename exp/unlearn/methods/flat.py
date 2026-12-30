"""FLAT: forget-data-only loss adjustment via f-divergence (ICLR 2025).

For each forget prompt x_f we pair the template/IDK answer y_e (the `w` branch)
with the original forget answer y_f (the `l` branch). The two per-sample
quantities are the average token probabilities

    P_e = mean_i p_theta(y_e,i | x_f, y_e,<i)
    P_f = mean_i p_theta(y_f,i | x_f, y_f,<i)

and the KL-variant loss (the paper's default) is

    L = -P_e + exp(P_f) - 1.

No retain data and no reference model are used.
"""
import torch
import torch.nn.functional as F

from .._common import forward


def _mean_token_prob_logp(model, batch):
    logits = forward(model, batch).logits[:, :-1]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    targets = batch["labels"][:, 1:]
    valid = targets.ne(-100)
    counts = valid.sum(dim=-1).clamp_min(1)
    safe = targets.masked_fill(~valid, 0)
    token_logp = log_probs.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    token_logp = token_logp.masked_fill(~valid, 0.0)
    mean_logp = token_logp.sum(dim=-1) / counts
    # mean over tokens of p(y_t | ...) = mean of exp(log p); use float32 for stability
    probs = torch.where(valid, token_logp.exp(), torch.zeros_like(token_logp))
    mean_prob = probs.sum(dim=-1) / counts
    return mean_prob, mean_logp


def flat(model, ref, l, w, args):
    if w is None:
        raise ValueError("FLAT objective requires the template/idk (w) branch")
    p_e, logp_e = _mean_token_prob_logp(model, w)
    p_f, logp_f = _mean_token_prob_logp(model, l)
    div = getattr(args, "flat_divergence", "kl")
    if div == "kl":
        # -[P_e - (exp(P_f) - 1)] = -P_e + exp(P_f) - 1
        loss = (-p_e + torch.exp(p_f) - 1.0).mean()
    elif div == "tv":
        loss = (0.5 * torch.tanh(p_f) - 0.5 * torch.tanh(p_e)).mean()
    elif div == "pearson":
        loss = (p_f * p_f / 4.0 + p_f - p_e).mean()
    elif div == "js":
        g = lambda v: torch.log(2.0 / (1.0 + torch.exp(-v)))
        gp = g(p_f)
        fstar = -torch.log(torch.clamp(2.0 - torch.exp(gp), min=1e-6))
        loss = (fstar - g(p_e)).mean()
    else:
        raise ValueError(f"unknown FLAT divergence: {div}")
    reward_l = logp_f.detach()
    reward_w = logp_e.detach()
    return loss, reward_l, reward_w


def flat_parts(model, ref, l, w, args):
    """Lazily yield the w-branch and l-branch loss terms for sequential backward.

    FLAT's loss is additive between the two branches:
      KL:      mean(-p_e) + mean(exp(p_f) - 1)
      tv:      mean(-0.5*tanh(p_e)) + mean(0.5*tanh(p_f))
      pearson: mean(-p_e) + mean(p_f^2/4 + p_f)
      js:      mean(-g(p_e)) + mean(f*(g(p_f)))
    The caller backwards the first yielded term and drops it before the
    generator resumes and computes the second forward; FLOPs are unchanged
    while only one 7B forward graph is alive at a time.
    """
    if w is None:
        raise ValueError("FLAT objective requires the template/idk (w) branch")
    div = getattr(args, "flat_divergence", "kl")
    g = lambda v: torch.log(2.0 / (1.0 + torch.exp(-v)))

    # --- w branch (template/idk) ---
    p_e, logp_e = _mean_token_prob_logp(model, w)
    if div == "kl":
        loss_e = (-p_e).mean()
    elif div == "tv":
        loss_e = (-0.5 * torch.tanh(p_e)).mean()
    elif div == "pearson":
        loss_e = (-p_e).mean()
    elif div == "js":
        loss_e = (-g(p_e)).mean()
    else:
        raise ValueError(f"unknown FLAT divergence: {div}")
    reward_w = logp_e.detach()
    del p_e, logp_e
    yield loss_e, None, reward_w
    del loss_e

    # --- l branch (forget answer) ---
    p_f, logp_f = _mean_token_prob_logp(model, l)
    if div == "kl":
        loss_f = (torch.exp(p_f) - 1.0).mean()
    elif div == "tv":
        loss_f = (0.5 * torch.tanh(p_f)).mean()
    elif div == "pearson":
        loss_f = (p_f * p_f / 4.0 + p_f).mean()
    elif div == "js":
        gp = g(p_f)
        fstar = -torch.log(torch.clamp(2.0 - torch.exp(gp), min=1e-6))
        loss_f = fstar.mean()
    else:
        raise ValueError(f"unknown FLAT divergence: {div}")
    reward_l = logp_f.detach()
    del p_f, logp_f
    yield loss_f, reward_l, None

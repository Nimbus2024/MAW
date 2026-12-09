"""UNDIAL: Unlearning via Self-Distillation on Adjusted Logits (Dong et al., NAACL 2025).

Forget-only, reference-based. For every answer token `y_t` the frozen reference
model provides the teacher logits; the target token is demoted by `gamma` and the
resulting distribution becomes the distillation target:

    z_adj(t) = z_ref(t) - gamma * e_{y_t}
    p_adj(t) = softmax(z_adj(t))
    L        = - E[ sum_t p_adj(t) . log pi_theta(. | x_<t) ]

The paper reports this as retain-set-free: only D_f and the frozen pi_theta are
used, so the retain metrics stay held out.

`--undial_target gold`   demote the gold answer token (default).
`--undial_target argmax` demote the reference model's own top-1 token (paper's
                         "memorized token" variant).
"""
import torch
import torch.nn.functional as F

from .._common import forward


def _answer_mask(labels):
    """(targets, valid) aligned with logits[:, :-1]; prompt/pad are -100."""
    targets = labels[:, 1:]
    valid = targets.ne(-100)
    return targets.masked_fill(~valid, 0), valid


def undial(model, ref, l, w, args):
    if ref is None:
        raise ValueError("UNDIAL needs the frozen reference model (pi_ref)")

    targets, valid = _answer_mask(l["labels"])
    gamma = float(getattr(args, "undial_gamma", 4.0))
    mode = getattr(args, "undial_target", "gold")

    with torch.no_grad():
        ref_logits = forward(ref, l).logits[:, :-1]
        tgt = ref_logits.argmax(dim=-1) if mode == "argmax" else targets
        z_adj = ref_logits.float()
        neg = torch.full((*tgt.shape, 1), -gamma, dtype=z_adj.dtype, device=z_adj.device)
        z_adj.scatter_add_(-1, tgt.unsqueeze(-1), neg)
        p_adj = torch.softmax(z_adj, dim=-1).to(ref_logits.dtype)
        del z_adj, ref_logits

    logits = forward(model, l).logits[:, :-1]
    logp = F.log_softmax(logits, dim=-1)
    token_loss = -(p_adj * logp).sum(dim=-1)

    denom = valid.sum(dim=-1).clamp_min(1)
    loss = ((token_loss * valid).sum(dim=-1) / denom).mean()

    # length-normalized gold log-prob, used as the controller reward
    gold_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    reward_l = ((gold_logp * valid).sum(dim=-1) / denom).detach()
    return loss, reward_l, None

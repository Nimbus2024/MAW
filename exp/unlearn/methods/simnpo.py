"""SimNPO: reference-free, length-normalized NPO (Fan et al., 2024).

    L = E[ -(2/beta) * log sigmoid( -beta * (log pi_theta(y|x) / |y|) - gamma ) ]

`_policy_logp` already returns the length-normalized log-prob, so `lp` is
`log pi_theta(y|x) / |y|`. gamma is the reward margin (`args.obj_gamma`).
"""
import torch.nn.functional as F

from .base import _policy_logp


def simnpo(model, ref, l, w, args):
    lp = _policy_logp(model, l)
    loss = -(2.0 / args.beta) * F.logsigmoid(-args.beta * lp - args.obj_gamma).mean()
    return loss, lp.detach(), None

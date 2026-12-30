"""MAPO final variant (formerly MAW): IDK-gold margin + per-modality BT loss.

Per modality m:
    z_m = beta * (mean log pi_theta(y_idk | x_m)
                  - mean log pi_theta(y_gold | x_m))
    L_m = -log sigmoid(z_m - obj_gamma)

The MAPO group combines L_mm and L_um with the dynamic gamma controller:
    gap   = mean(z_mm) - mean(z_um)
    gamma = sigmoid(alpha * EMA_level(gap))     (rho=0 -> instantaneous gap)
    L     = 2 * ((1 - gamma) * L_mm + gamma * L_um)

Returned rewards satisfy reward_w - reward_l == z_m so the framework's
controller sees the same IDK-gold margin gap.
"""
import torch
import torch.nn.functional as F

from .base import _policy_logp


def mapo(model, ref, l, w, args):
    beta = float(args.beta)
    lp_l = _policy_logp(model, l)
    if w is None:
        raise ValueError("MAPO objective requires the IDK branch (batch_w)")
    lp_w = _policy_logp(model, w)
    z = beta * (lp_w - lp_l)
    obj_gamma = float(getattr(args, "obj_gamma", 0.0))
    loss = -F.logsigmoid(z - obj_gamma).mean()
    # Framework computes controller margin as reward_w - reward_l.
    reward_l = (beta * lp_l).detach()
    reward_w = (beta * lp_w).detach()
    return loss, reward_l, reward_w

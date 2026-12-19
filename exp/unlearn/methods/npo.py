"""NPO: reference-relative negative preference optimization."""
import torch
import torch.nn.functional as F

from .base import _policy_logp, _ref_logp


def npo(model, ref, l, w, args):
    ratio = _policy_logp(model, l) - _ref_logp(ref, l)
    loss = -(2.0 / args.beta) * F.logsigmoid(-args.beta * ratio - args.obj_gamma).mean()
    reward_l = ratio.detach()
    if w is not None:
        # w (idk branch) is only used as a detached reward for MAPO's margin;
        # do not build an autograd graph for it.
        with torch.no_grad():
            ratio_w = _policy_logp(model, w) - _ref_logp(ref, w)
            reward_w = ratio_w.detach()
    else:
        reward_w = None
    return loss, reward_l, reward_w

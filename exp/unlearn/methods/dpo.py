"""DPO: reference-relative preference optimization."""
import torch.nn.functional as F

from .base import _policy_logp, _ref_logp


def dpo(model, ref, l, w, args):
    if w is None:
        raise ValueError("DPO objective requires the idk (w) branch")
    reward_l = _policy_logp(model, l) - _ref_logp(ref, l)
    reward_w = _policy_logp(model, w) - _ref_logp(ref, w)
    loss = -F.logsigmoid(args.beta * (reward_w - reward_l)).mean()
    if args.coeff == "inv_beta":
        loss = loss / args.beta
    return loss, reward_l.detach(), reward_w.detach()

"""simPO: reference-free margin preference optimization."""
import torch.nn.functional as F

from .base import _policy_logp


def simpo(model, ref, l, w, args):
    r_l = _policy_logp(model, l)
    if w is None:
        raise ValueError("simPO objective requires the idk (w) branch")
    r_w = _policy_logp(model, w)
    loss = -(1.0 / args.beta) * F.logsigmoid(args.beta * (r_w - r_l) - args.obj_gamma).mean()
    return loss, r_l.detach(), r_w.detach()

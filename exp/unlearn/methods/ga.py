"""GA: gradient ascent (maximize the CE of the forget answer)."""
from .base import _policy_logp


def ga(model, ref, l, w, args):
    lp = _policy_logp(model, l)
    loss = lp.mean()
    reward_l = lp.detach()
    reward_w = _policy_logp(model, w).detach() if w is not None else None
    return loss, reward_l, reward_w

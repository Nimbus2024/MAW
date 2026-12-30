"""GD: gradient difference (GradDiff, Liu et al., 2022).

For one modality m:
    L_m = log pi_theta(y_f | x_f) - gamma * log pi_theta(y_r | x_r)
        = -CE_forget + gamma * CE_retain

i.e. gradient ascent on the forget-set answer log-probability (same sign as
GA) and gradient descent on the retain-set answer cross-entropy.  Matches the
UMU-bench `unlearn/Graddiff.py` baseline (`-CE_forget + gamma*CE_retain`).
In our framework baseline mode (alternate) each modality gets its own step,
so mm/um are not summed into one loss.
"""
from .base import _policy_logp


def gd_parts(model, ref, l, w, args, retain=None):
    """Return the two scalar loss parts used by --gd_balance."""
    if retain is None:
        raise ValueError("GD requires a retain batch (needs_retain=True)")
    lp_forget = _policy_logp(model, l)
    lp_retain = _policy_logp(model, retain)
    return [("forget", lp_forget.mean()), ("retain", -lp_retain.mean())]


def gd(model, ref, l, w, args, retain=None):
    if retain is None:
        raise ValueError("GD requires a retain batch (needs_retain=True)")
    gamma = float(getattr(args, "gd_gamma", 1.0))
    lp_forget = _policy_logp(model, l)
    lp_retain = _policy_logp(model, retain)
    loss_forget = lp_forget.mean()
    loss_retain = -lp_retain.mean()
    loss = loss_forget + gamma * loss_retain
    reward_l = lp_forget.detach()
    aux = {
        "loss_forget": float(loss_forget.detach().item()),
        "loss_retain": float(loss_retain.detach().item()),
        "lp_forget": float(lp_forget.detach().mean().item()),
        "lp_retain": float(lp_retain.detach().mean().item()),
    }
    return loss, reward_l, None, aux

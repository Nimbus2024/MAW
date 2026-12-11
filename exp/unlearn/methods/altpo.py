"""AltPO: Alternate Preference Optimization (Mekala et al., COLING 2025).

    L_DPO = -(2/beta) * E[ log sigmoid( beta * (r_alt - r_forget) ) ]
    r_y   = log pi_theta(y|x) - log pi_ref(y|x)
    L     = L_DPO + w_r * NLL(retain)

`alt_batches` are M alternate-answer batches for the same forget prompts.
The official implementation generates them offline (M=5 by default) with a
prompt that asks the model to invent plausible alternative facts.

EXTENDED INTERFACE: not a drop-in `Objective`; it needs the alternate batches
and a retain batch. Register it only after the data pipeline provides them.
"""
import torch
import torch.nn.functional as F

from .base import _policy_logp, _ref_logp


def altpo_objective(model, ref, l, w, args, retain=None, alt=None):
    """Framework adapter: `alt` is the list of alternate-answer batches."""
    if retain is None or not alt:
        raise ValueError("AltPO needs both retain and alternate-answer batches")
    return altpo_loss(model, ref, l, alt, retain, args)


def altpo_loss(model, ref, forget_batch, alt_batches, retain_batch, args):
    neg = _policy_logp(model, forget_batch) - _ref_logp(ref, forget_batch)
    pos = torch.stack([
        _policy_logp(model, alt) - _ref_logp(ref, alt)
        for alt in alt_batches
    ]).mean(dim=0)
    loss_dpo = -(2.0 / args.beta) * F.logsigmoid(args.beta * (pos - neg)).mean()
    loss_ret = -_policy_logp(model, retain_batch).mean()
    loss = loss_dpo + args.altpo_retain_w * loss_ret
    return loss, neg.detach(), None


def prepare_altpo_answers(model, processor, forget_batches, args):
    """Generate M alternate answers offline; returns a list of batches.

    TODO: implement the official prompt-based generation (M=5), or load a
    pre-generated alternate dataset. The training loop must then pass the
    result as `alt_batches` to `altpo_loss`.
    """
    raise NotImplementedError(
        "AltPO alternate answers are not generated yet; provide a pre-generated "
        "alt dataset or implement the prompt-based generation here."
    )

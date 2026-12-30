"""Retain-set answer-token KL regularizer.

For a retain pair (x, y), we compute forward KL(pi_ref || pi_theta) over the
full vocabulary at every answer-token position t of y, using the prefix
(x, y_<t), and normalize per sample by the answer length |y|:

    L_KL = E_{(x,y) ~ D_r} [ (1/|y|) * sum_{t=1..|y|}
        KL(pi_ref(. | x, y_<t) || pi_theta(. | x, y_<t)) ]

The mask is exactly the answer-token mask from `labels` (prompt/padding/image
tokens are -100 and excluded).  Each sample is averaged by its own |y|, then
the batch loss is the mean over samples.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ._common import forward


def compute_retain_kl(model, ref_model, batch):
    if ref_model is None:
        raise ValueError("retain KL requires a frozen reference model pi_ref")
    out = forward(model, batch)
    with torch.no_grad():
        ref_out = forward(ref_model, batch)

    labels = batch["labels"]
    attn = batch.get("attention_mask")
    targets = labels[:, 1:]
    valid = targets.ne(-100)
    if attn is not None:
        valid = valid & attn[:, 1:].bool()
    if not bool(valid.any()):
        raise ValueError("retain KL batch contains no answer tokens")

    policy_logits = out.logits[:, :-1].float()[valid]
    ref_logits = ref_out.logits[:, :-1].float()[valid]
    policy_logp = F.log_softmax(policy_logits, dim=-1)
    ref_logp = F.log_softmax(ref_logits, dim=-1)
    token_kl = (ref_logp.exp() * (ref_logp - policy_logp)).sum(dim=-1)

    # Per-sample average over |y| answer tokens, then average over the batch.
    counts = valid.sum(dim=-1).clamp_min(1)
    row_idx = valid.nonzero(as_tuple=True)[0]
    kl_sum = torch.zeros(valid.shape[0], device=token_kl.device, dtype=token_kl.dtype)
    kl_sum = kl_sum.index_add(0, row_idx, token_kl)
    per_sample = kl_sum / counts.to(dtype=token_kl.dtype)
    return per_sample.mean()

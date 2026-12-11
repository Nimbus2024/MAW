"""Shared types and helpers for unlearn methods.

A method is a pure loss function:
    fn(model, ref, l, w, args) -> (loss, reward_l, reward_w | None)

`l` is the forget (correct-answer) branch; `w` is the idk branch (may be None).
`reward_*` are length-normalized, detached per-sample rewards used by the
controller to compute M = reward_w - reward_l.

The extra fields below are reserved for methods that need more than a loss
(RMU needs hidden-state hooks; AltPO needs alternate answers). They are not
wired into framework.py yet; add them there when implementing those methods.
"""
import torch
from dataclasses import dataclass
from typing import Callable, Optional

from .._common import _sequence_logprob, forward


@dataclass(frozen=True)
class Objective:
    name: str
    needs_ref: bool
    needs_w: bool
    fn: Callable
    # reserved hooks for RMU / AltPO
    needs_hidden: bool = False
    needs_retain: bool = False
    needs_alt: bool = False
    prepare: Optional[Callable] = None
    extra_loss: Optional[Callable] = None


def _policy_logp(model, batch, normalize=True):
    return _sequence_logprob(forward(model, batch).logits, batch["labels"], normalize=normalize)


def _ref_logp(ref, batch, normalize=True):
    """冻结 ref 的前向：显式关梯度。

    ref 参数 requires_grad=False、输入也不需要梯度，PyTorch 本来就不会建图；
    但显式 no_grad 能省掉 autograd 的记录开销，也避免以后有人解开冻结时悄悄建图。
    """
    with torch.no_grad():
        return _policy_logp(ref, batch, normalize=normalize)

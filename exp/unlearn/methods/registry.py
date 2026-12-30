"""Registry of unlearn objectives (forget-only).

Adding a baseline:
1. Implement `fn(model, ref, l, w, args) -> (loss, reward_l, reward_w | None)`
   in its own module under this package.
2. Declare `needs_ref` / `needs_w` correctly.
3. Register the Objective below.
"""
from .base import Objective
from .dpo import dpo
from .flat import flat, flat_parts
from .ga import ga
from .gd import gd
from .klmin import klmin
from .mapo import mapo
from .npo import npo
from .ours import ours
from .pava import pava
from .simnpo import simnpo
from .simpo import simpo
from .undial import undial

OBJECTIVES = {
    "GA": Objective("GA", needs_ref=False, needs_w=False, fn=ga),
    "GD": Objective("GD", needs_ref=False, needs_w=False, fn=gd,
                    needs_retain=True),
    "MAPO": Objective("MAPO", needs_ref=False, needs_w=True, fn=mapo),
    "NPO": Objective("NPO", needs_ref=True, needs_w=False, fn=npo),
    "SimNPO": Objective("SimNPO", needs_ref=False, needs_w=False, fn=simnpo),
    "UNDIAL": Objective("UNDIAL", needs_ref=True, needs_w=False, fn=undial),
    "simPO": Objective("simPO", needs_ref=False, needs_w=True, fn=simpo),
    "DPO": Objective("DPO", needs_ref=True, needs_w=True, fn=dpo),
    "IdkDPO": Objective("IdkDPO", needs_ref=True, needs_w=True, fn=dpo),
    "FLAT": Objective("FLAT", needs_ref=False, needs_w=True, fn=flat,
                      parts_fn=flat_parts),
    "PAVA": Objective("PAVA", needs_ref=True, needs_w=True, fn=pava),
    "KLmin": Objective("KLmin", needs_ref=True, needs_w=False, fn=klmin),
    # Our method (Scheme B / OursB): group soft-min over modality margins +
    # forget-prompt SmoothL1 (shared q/k tokens; never reads retain_95).
    "Ours": Objective("Ours", needs_ref=True, needs_w=True, fn=ours,
                      needs_retain=False, joint=True),
}


def get_objective(name: str) -> Objective:
    if name not in OBJECTIVES:
        raise KeyError(f"unknown objective {name!r}; choices: {sorted(OBJECTIVES)}")
    return OBJECTIVES[name]

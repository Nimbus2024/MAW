"""Registry of unlearn objectives (forget-only).

Adding a baseline:
1. Implement `fn(model, ref, l, w, args) -> (loss, reward_l, reward_w | None)`
   in its own module under this package.
2. Declare `needs_ref` / `needs_w` correctly.
3. Register the Objective below.
"""
from .base import Objective
from .dpo import dpo
from .flat import flat
from .ga import ga
from .klmin import klmin
from .npo import npo
from .pava import pava
from .simnpo import simnpo
from .simpo import simpo
from .undial import undial

OBJECTIVES = {
    "GA": Objective("GA", needs_ref=False, needs_w=False, fn=ga),
    "NPO": Objective("NPO", needs_ref=True, needs_w=False, fn=npo),
    "SimNPO": Objective("SimNPO", needs_ref=False, needs_w=False, fn=simnpo),
    "UNDIAL": Objective("UNDIAL", needs_ref=True, needs_w=False, fn=undial),
    "simPO": Objective("simPO", needs_ref=False, needs_w=True, fn=simpo),
    "DPO": Objective("DPO", needs_ref=True, needs_w=True, fn=dpo),
    "IdkDPO": Objective("IdkDPO", needs_ref=True, needs_w=True, fn=dpo),
    "FLAT": Objective("FLAT", needs_ref=False, needs_w=True, fn=flat),
    "PAVA": Objective("PAVA", needs_ref=True, needs_w=True, fn=pava),
    "KLmin": Objective("KLmin", needs_ref=True, needs_w=False, fn=klmin),
}


def get_objective(name: str) -> Objective:
    if name not in OBJECTIVES:
        raise KeyError(f"unknown objective {name!r}; choices: {sorted(OBJECTIVES)}")
    return OBJECTIVES[name]

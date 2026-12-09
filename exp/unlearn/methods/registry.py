"""Registry of unlearn objectives.

Adding a baseline:
1. Implement `fn(model, ref, l, w, args) -> (loss, reward_l, reward_w | None)`
   in its own module under this package.
2. Declare `needs_ref` / `needs_w` correctly.
3. Register the Objective below.
4. If the method needs hidden states or a setup step (RMU / AltPO), set
   `needs_hidden` / `prepare` / `extra_loss` and wire those hooks in
   framework.py.
"""
from .base import Objective
from .altpo import altpo_objective
from .dpo import dpo
from .ga import ga
from .klmin import klmin
from .npo import npo
from .rmu import rmu_objective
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
    "RMU": Objective("RMU", needs_ref=True, needs_w=False, fn=rmu_objective,
                     needs_hidden=True, needs_retain=True),
    "AltPO": Objective("AltPO", needs_ref=True, needs_w=False, fn=altpo_objective,
                       needs_retain=True, needs_alt=True),
    "KLmin": Objective("KLmin", needs_ref=True, needs_w=False, fn=klmin),
}


def get_objective(name: str) -> Objective:
    if name not in OBJECTIVES:
        raise KeyError(f"unknown objective {name!r}; choices: {sorted(OBJECTIVES)}")
    return OBJECTIVES[name]

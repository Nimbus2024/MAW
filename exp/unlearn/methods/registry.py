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
from .dpo import dpo
from .ga import ga
from .klmin import klmin
from .npo import npo
from .simnpo import simnpo
from .simpo import simpo

OBJECTIVES = {
    "GA": Objective("GA", needs_ref=False, needs_w=False, fn=ga),
    "NPO": Objective("NPO", needs_ref=True, needs_w=False, fn=npo),
    "SimNPO": Objective("SimNPO", needs_ref=False, needs_w=False, fn=simnpo),
    "simPO": Objective("simPO", needs_ref=False, needs_w=True, fn=simpo),
    "DPO": Objective("DPO", needs_ref=True, needs_w=True, fn=dpo),
    "KLmin": Objective("KLmin", needs_ref=True, needs_w=False, fn=klmin),
}

# RMU / AltPO are implemented in rmu.py / altpo.py but intentionally not
# registered yet: they need retain / alternate-answer batches that the current
# framework loop does not pass. Register them once framework.py supports
# Objective.needs_retain and the data pipeline provides alt batches.


def get_objective(name: str) -> Objective:
    if name not in OBJECTIVES:
        raise KeyError(f"unknown objective {name!r}; choices: {sorted(OBJECTIVES)}")
    return OBJECTIVES[name]

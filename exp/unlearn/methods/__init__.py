"""Baseline methods for the unified unlearn framework.

Each method is one module with a pure loss function; registry.py is the
single place where they are declared. See registry.py for the checklist.
"""
from .altpo import altpo_loss, altpo_objective, prepare_altpo_answers
from .base import Objective
from .registry import OBJECTIVES, get_objective
from .rmu import rmu_loss, rmu_objective
from .simnpo import simnpo
from .undial import undial

__all__ = [
    "Objective", "OBJECTIVES", "get_objective",
    "simnpo", "undial", "rmu_loss", "rmu_objective",
    "altpo_loss", "altpo_objective", "prepare_altpo_answers",
]

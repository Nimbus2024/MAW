"""Baseline methods for the unified unlearn framework.

Each method is one module with a pure loss function; registry.py is the
single place where they are declared. See registry.py for the checklist.
"""
from .base import Objective
from .registry import OBJECTIVES, get_objective
from .mapo import mapo
from .ours import ours
from .simnpo import simnpo
from .undial import undial

__all__ = [
    "Objective", "OBJECTIVES", "get_objective",
    "ours", "mapo", "simnpo", "undial",
]

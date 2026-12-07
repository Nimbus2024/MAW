"""Compatibility shim: method implementations live in exp.unlearn.methods.

Kept so existing imports (`from .objectives import OBJECTIVES, get_objective`)
and old scripts keep working. Add new baselines under `methods/`.
"""
from .methods import OBJECTIVES, Objective, get_objective

__all__ = ["OBJECTIVES", "Objective", "get_objective"]

"""Quasi-one-dimensional cohesive embankment breach model package."""

from .breach_solver import BreachConfig, build_initial_profile, run_breach_simulation, solve_manning_depth

__all__ = [
    "BreachConfig",
    "build_initial_profile",
    "run_breach_simulation",
    "solve_manning_depth",
]

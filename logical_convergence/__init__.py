"""Logical Convergence Hypothesis. The array API only requires NumPy."""

from .circuits import logical_basis, patch_effects
from .geometry import (
    OPERATORS, TRUTH, WORLDS, centered_gram, hexagon_cka, linear_cka, pca2,
    profiles, remove_axis, truth_axis, world_center,
)

__all__ = [
    "OPERATORS", "TRUTH", "WORLDS", "centered_gram", "hexagon_cka",
    "linear_cka", "logical_basis", "patch_effects", "pca2", "profiles",
    "remove_axis", "truth_axis", "world_center",
]

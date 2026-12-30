"""Numeric inputs shared by instance transforms and collision queries."""

from numbers import Real

import numpy as np

from .vector import Vector3

_MAX_FLOAT = float(np.finfo(np.float32).max)


def number(value: float) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError("Expected a real number.")
    if not -_MAX_FLOAT <= value <= _MAX_FLOAT:
        raise ValueError("Expected a finite value in the float32 range.")
    return float(value)


def vector(value: Vector3) -> tuple[float, float, float]:
    if not isinstance(value, Vector3):
        raise TypeError("Expected a Vector3.")
    return number(value.x), number(value.y), number(value.z)

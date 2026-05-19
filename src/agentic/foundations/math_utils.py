"""Small math helpers used in Python foundation examples."""

from __future__ import annotations

import math


def rectangle_area(length: float, width: float) -> float:
    """Return the area of a rectangle."""
    return length * width


def circle_area(radius: float) -> float:
    """Return the area of a circle."""
    return math.pi * radius**2


def demo_math() -> None:
    """Print a few standard-library math examples."""
    pi = 3.14159
    negative = -2

    print(round(pi, 2))
    print(abs(negative))
    print(pow(negative, 3))
    print(max(pi, negative))
    print(math.pi)
    print(math.e)
    print(math.sqrt(4))
    print(math.ceil(math.pi))
    print(math.floor(math.pi))

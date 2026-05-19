"""Tiny input conversion helpers for introductory examples."""

from __future__ import annotations


def get_string(prompt: str) -> str:
    """Read a string from standard input."""
    return input(prompt)


def get_int(prompt: str) -> int:
    """Read an integer from standard input."""
    return int(input(prompt))


def get_float(prompt: str) -> float:
    """Read a float from standard input."""
    return float(input(prompt))

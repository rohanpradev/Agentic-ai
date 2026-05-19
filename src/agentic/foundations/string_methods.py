"""Small string examples used by the foundations module."""

from __future__ import annotations


def string_methods(value: str) -> dict[str, str | int | bool]:
    """Return a compact summary of common string methods."""
    return {
        "length": len(value),
        "upper": value.upper(),
        "lower": value.lower(),
        "capitalized": value.capitalize(),
        "space_count": value.count(" "),
        "is_alpha": value.isalpha(),
        "is_digit": value.isdigit(),
    }


def validate_username(username: str) -> bool:
    """Return whether a username is short, alphabetic, and space-free."""
    return len(username) <= 12 and " " not in username and username.isalpha()

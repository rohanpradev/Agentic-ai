"""Beginner-friendly Python data type demonstration."""

from __future__ import annotations


def demo_foundations() -> None:
    """Print a compact tour of basic Python data types."""
    first_name = "John"
    last_name = "Doe"
    age = 30
    height = 1.75
    is_student = True

    print(f"Hello, {first_name} {last_name}!")
    print(f"You are {age} years old.")
    print(f"You are {height} meters tall.")
    print("You are a student" if is_student else "You are not a student")
    print(f"Age as {type(str(age))}: {age}")
    print(f"Height as {type(int(height))}: {int(height)}")

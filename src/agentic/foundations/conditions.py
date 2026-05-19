"""Small conditional-logic examples."""

from __future__ import annotations


def check_age(age: int) -> str:
    """Classify an age value for a beginner-friendly example."""
    if age < 0:
        return "Invalid age."
    if age > 18:
        return "You are an adult."
    return "You are a minor."


def temperature_details(temperature_celsius: float) -> str:
    """Return a simple weather description from a Celsius value."""
    if temperature_celsius > 30:
        return "It's hot outside."
    if temperature_celsius < 0:
        return "It's cold outside."
    return "The weather is pleasant."

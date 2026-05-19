"""Run the small Python foundations examples."""

from __future__ import annotations

from agentic.foundations import check_age, circle_area, rectangle_area, validate_username
from agentic.foundations.demo import demo_foundations


def main() -> None:
    """Print a few beginner-friendly Python examples."""
    demo_foundations()
    print(f"Rectangle area: {rectangle_area(5, 10)}")
    print(f"Circle area: {circle_area(3):.2f}")
    print(check_age(21))
    print(validate_username("Rohan"))


if __name__ == "__main__":
    main()

from __future__ import annotations

import math


def human_number(value: float | int | None, currency: str = "$") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(number):
        return "N/A"

    sign = "-" if number < 0 else ""
    number = abs(number)
    for divisor, suffix in [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if number >= divisor:
            return f"{sign}{currency}{number / divisor:,.2f}{suffix}"
    return f"{sign}{currency}{number:,.2f}"


def percentage(value: float | None, digits: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(number):
        return "N/A"
    return f"{number:.{digits}%}"


def multiple(value: float | None, digits: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(number):
        return "N/A"
    return f"{number:.{digits}f}x"

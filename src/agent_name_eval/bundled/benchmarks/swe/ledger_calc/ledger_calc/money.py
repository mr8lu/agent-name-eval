"""Exact decimal monetary rounding helpers."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP


def to_decimal(value: Decimal | str | int | float) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def quantize_cents(amount: Decimal) -> Decimal:
    return amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

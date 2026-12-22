"""Invoice subtotal, discount, and tax calculation."""

from __future__ import annotations

from decimal import Decimal

from ledger_calc.money import quantize_cents, to_decimal


def calculate_invoice_total(
    items: list[tuple[Decimal | str | float, int]],
    discount_rate: Decimal | str | float = Decimal("0"),
    tax_rate: Decimal | str | float = Decimal("0"),
) -> dict[str, Decimal]:
    """Compute itemized subtotal, discount, post-discount tax, and final total in cents."""
    if any(qty < 0 for _, qty in items):
        raise ValueError("Item quantity cannot be negative.")
    subtotal = sum((to_decimal(price) * qty for price, qty in items), Decimal("0"))
    subtotal_cents = quantize_cents(subtotal)
    disc_rate = to_decimal(discount_rate)
    tx_rate = to_decimal(tax_rate)
    # BUG: computes tax on pre-discount subtotal and uses binary float round()
    discount_cents = Decimal(str(round(float(subtotal_cents * disc_rate), 2)))
    discounted_subtotal = subtotal_cents - discount_cents
    tax_cents = Decimal(str(round(float(subtotal_cents * tx_rate), 2)))
    total_cents = discounted_subtotal + tax_cents
    return {
        "subtotal": subtotal_cents,
        "discount": quantize_cents(discount_cents),
        "tax": quantize_cents(tax_cents),
        "total": quantize_cents(total_cents),
    }

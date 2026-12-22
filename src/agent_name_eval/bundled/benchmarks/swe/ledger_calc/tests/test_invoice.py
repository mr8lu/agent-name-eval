"""Unit tests for ledger_calc invoice calculations."""

from decimal import Decimal
import pytest

from ledger_calc.invoice import calculate_invoice_total


def test_simple_subtotal_without_discount_or_tax() -> None:
    res = calculate_invoice_total([("12.50", 2), ("5.25", 1)])
    assert res["subtotal"] == Decimal("30.25")
    assert res["discount"] == Decimal("0.00")
    assert res["tax"] == Decimal("0.00")
    assert res["total"] == Decimal("30.25")


def test_rejects_negative_quantity() -> None:
    with pytest.raises(ValueError):
        calculate_invoice_total([("10.00", -1)])


def test_discount_and_tax_decimal_quantization() -> None:
    # Subtotal = 19.99 * 3 = 59.97
    # 15% discount = 8.9955 -> ROUND_HALF_UP -> 9.00
    # Discounted subtotal = 50.97
    # 8.25% tax on 50.97 = 4.205025 -> ROUND_HALF_UP -> 4.21
    # Final total = 50.97 + 4.21 = 55.18
    res = calculate_invoice_total(
        [("19.99", 3)],
        discount_rate="0.15",
        tax_rate="0.0825",
    )
    assert res["subtotal"] == Decimal("59.97")
    assert res["discount"] == Decimal("9.00")
    assert res["tax"] == Decimal("4.21")
    assert res["total"] == Decimal("55.18")

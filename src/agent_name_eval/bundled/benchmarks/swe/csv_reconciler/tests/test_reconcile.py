"""Unit tests for csv_reconciler."""

from decimal import Decimal

from csv_reconciler.reconcile import reconcile_ledgers


def test_matching_single_rows_have_no_mismatches() -> None:
    internal = """tx_id,amount,memo
TX-100,125.00,order
TX-101,49.50,fee
"""
    bank = """tx_id,amount,memo
TX-100,125.00,settled
TX-101,49.50,settled
"""
    assert reconcile_ledgers(internal, bank) == {}


def test_detects_missing_bank_settlement() -> None:
    internal = """tx_id,amount,memo
TX-200,80.00,order
"""
    bank = """tx_id,amount,memo
"""
    assert reconcile_ledgers(internal, bank) == {"TX-200": Decimal("80.00")}


def test_duplicate_key_split_settlement_aggregation() -> None:
    internal = """tx_id,amount,memo
TX-300,100.00,order
TX-301,60.00,order
"""
    bank = """tx_id,amount,memo
TX-300,40.00,partial_1
TX-300,60.00,partial_2
TX-301,25.00,partial_1
TX-301,20.00,partial_2
"""
    # TX-300 sums to 100.00 (matches!), TX-301 sums to 45.00 (15.00 shortfall).
    assert reconcile_ledgers(internal, bank) == {"TX-301": Decimal("15.00")}

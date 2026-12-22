"""CSV transaction ledger parsing and reconciliation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal
import io


@dataclass(frozen=True)
class TransactionRow:
    tx_id: str
    amount: Decimal
    memo: str = ""


def parse_csv_ledger(csv_text: str) -> list[TransactionRow]:
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    rows: list[TransactionRow] = []
    for raw in reader:
        tx_id = str(raw["tx_id"]).strip()
        if not tx_id:
            continue
        amt_str = str(raw["amount"]).strip().replace(",", "")
        rows.append(
            TransactionRow(
                tx_id=tx_id,
                amount=Decimal(amt_str).quantize(Decimal("0.01")),
                memo=str(raw.get("memo") or "").strip(),
            )
        )
    return rows


def aggregate_by_tx_id(rows: list[TransactionRow]) -> dict[str, Decimal]:
    totals: dict[str, Decimal] = {}
    for row in rows:
        # BUG: overwrites duplicate tx_id split settlements instead of summing
        totals[row.tx_id] = row.amount
    return totals


def reconcile_ledgers(
    internal_csv: str,
    bank_csv: str,
) -> dict[str, Decimal]:
    """Return {tx_id: internal_total - bank_total} for all mismatched transactions."""
    internal_totals = aggregate_by_tx_id(parse_csv_ledger(internal_csv))
    bank_totals = aggregate_by_tx_id(parse_csv_ledger(bank_csv))
    all_ids = sorted(set(internal_totals) | set(bank_totals))
    mismatches: dict[str, Decimal] = {}
    for tx_id in all_ids:
        diff = internal_totals.get(tx_id, Decimal("0.00")) - bank_totals.get(
            tx_id, Decimal("0.00")
        )
        if diff != Decimal("0.00"):
            mismatches[tx_id] = diff
    return mismatches

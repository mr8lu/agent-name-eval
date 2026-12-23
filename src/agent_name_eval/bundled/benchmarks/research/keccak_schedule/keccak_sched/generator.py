"""Schedule loader for run2 (apple_10) and run3 (apple_11) kernels."""

from __future__ import annotations

import json
from pathlib import Path

from keccak_sched.lanes import PLAIN_RUN2_ORDER, PLAIN_RUN3_ORDER

ORDERS_DIR = Path(__file__).resolve().parent / "orders"


def load_kernel_schedule(kernel: str) -> tuple[list[str], str]:
    """Return (order, source_label) for `run2` or `run3`."""
    if kernel == "run2":
        path = ORDERS_DIR / "apple_10.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return list(data["order"]), "apple_10.json"
        return list(PLAIN_RUN2_ORDER), "plain_fallback"
    if kernel == "run3":
        path = ORDERS_DIR / "apple_11.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return list(data["order"]), "apple_11.json"
        return list(PLAIN_RUN3_ORDER), "plain_fallback"
    raise ValueError(f"Unknown kernel '{kernel}'")

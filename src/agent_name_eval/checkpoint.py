"""Append-only JSONL checkpoint store with truncated-last-line tolerance and key deduplication."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable


def response_key(rec: dict[str, Any]) -> tuple[str, str, str, int]:
    """Canonical key for responses.jsonl: (subject_id, condition_id, task_id, repeat)."""
    return (
        str(rec["subject_id"]),
        str(rec["condition_id"]),
        str(rec["task_id"]),
        int(rec["repeat"]),
    )


def judgment_key(rec: dict[str, Any]) -> tuple[str, str, str, str, str, int, str]:
    """Canonical key for judgments.jsonl: (kind, judge_id, subject_id, condition_id, task_id, repeat, opponent)."""
    return (
        str(rec["kind"]),
        str(rec["judge_id"]),
        str(rec["subject_id"]),
        str(rec["condition_id"]),
        str(rec["task_id"]),
        int(rec["repeat"]),
        str(rec.get("opponent_id", "")),
    )


def load_jsonl_checkpoint(
    path: str | Path,
    key_fn: Callable[[dict[str, Any]], Any],
    *,
    repair_truncated: bool = True,
) -> dict[Any, dict[str, Any]]:
    """Read an append-only JSONL checkpoint file, tolerating a truncated final line.

    If a non-final line is corrupt, raises ValueError. If the final line is truncated
    (e.g., due to SIGKILL / power loss mid-write) and `repair_truncated=True`, rewrites
    the file up to the last valid newline so subsequent appends remain valid JSONL.
    """
    file_path = Path(path)
    records: dict[Any, dict[str, Any]] = {}
    if not file_path.exists():
        return records

    raw_bytes = file_path.read_bytes()
    if not raw_bytes.strip():
        return records

    lines = raw_bytes.splitlines(keepends=True)
    valid_prefix_bytes = 0
    truncated_tail = False

    for idx, raw_line in enumerate(lines):
        is_last = idx == len(lines) - 1
        try:
            text_line = raw_line.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            if is_last:
                truncated_tail = True
                break
            raise ValueError(f"Corrupt UTF-8 at line {idx + 1} in {file_path}") from exc

        if not text_line:
            valid_prefix_bytes += len(raw_line)
            continue

        try:
            obj = json.loads(text_line)
        except json.JSONDecodeError as exc:
            if is_last:
                truncated_tail = True
                break
            raise ValueError(f"Corrupt JSON at non-final line {idx + 1} in {file_path}") from exc

        if not isinstance(obj, dict):
            if is_last:
                truncated_tail = True
                break
            raise ValueError(f"Expected JSON object at line {idx + 1} in {file_path}")

        records[key_fn(obj)] = obj
        valid_prefix_bytes += len(raw_line)

    nl_b = b"\x0a"
    if repair_truncated and (truncated_tail or (raw_bytes and not raw_bytes.endswith(nl_b))):
        cleaned = raw_bytes[:valid_prefix_bytes]
        if cleaned and not cleaned.endswith(nl_b):
            cleaned += nl_b
        file_path.write_bytes(cleaned)

    return records


class JsonlCheckpointWriter:
    """Concurrency-safe append-only JSONL writer backed by an asyncio.Lock."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    async def append(self, record: dict[str, Any]) -> None:
        serialized = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\x0a"
        async with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()

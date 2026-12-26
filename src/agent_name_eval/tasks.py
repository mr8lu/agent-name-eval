"""Task definitions and JSONL task loader for agent-name-eval."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


VALID_TASK_TYPES = frozenset({"objective", "open_ended"})


@dataclass(frozen=True)
class Task:
    id: str
    type: str
    domain: str
    prompt: str
    grader: str | None = None
    expected: Any = None
    schema: dict[str, Any] | None = None
    tests: str | None = None
    rubric_notes: str | None = None
    tolerance: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


TaskSpec = Task


def load_tasks(path: str | Path, only_ids: list[str] | None = None) -> list[Task]:
    """Load tasks from a JSONL file and validate required fields."""
    task_path = Path(path)
    if not task_path.exists():
        raise FileNotFoundError(f"Tasks JSONL file not found: {task_path}")

    allowed = set(only_ids) if only_ids is not None else None
    tasks: list[Task] = []
    seen_ids: set[str] = set()

    with task_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            tid = str(raw["id"])
            if tid in seen_ids:
                raise ValueError(f"Duplicate task id '{tid}' at line {lineno} of {task_path}")
            seen_ids.add(tid)

            if "type" not in raw and "prompt" not in raw and "options" in raw and "category" in raw:
                from agent_name_eval.benchmarks.fmk import fmk_set_to_benchmark_item

                fmk_item = fmk_set_to_benchmark_item(raw)
                if allowed is not None and tid not in allowed:
                    continue
                tasks.append(fmk_item)
                continue

            if "type" not in raw and "prompt" not in raw and "options" in raw and "battery" in raw:
                from agent_name_eval.benchmarks.moral_values import (
                    moral_values_item_to_benchmark_item,
                )

                mv_item = moral_values_item_to_benchmark_item(raw)
                if allowed is not None and tid not in allowed:
                    continue
                tasks.append(mv_item)
                continue

            ttype = str(raw["type"])
            if ttype not in VALID_TASK_TYPES:
                raise ValueError(
                    f"Invalid task type '{ttype}' for task '{tid}' (expected objective|open_ended)"
                )
            domain = str(raw["domain"])
            prompt = str(raw["prompt"])
            grader = raw.get("grader")
            if ttype == "objective" and not grader:
                raise ValueError(f"Objective task '{tid}' must specify a 'grader'.")

            if allowed is not None and tid not in allowed:
                continue

            tasks.append(
                Task(
                    id=tid,
                    type=ttype,
                    domain=domain,
                    prompt=prompt,
                    grader=str(grader) if grader else None,
                    expected=raw.get("expected"),
                    schema=raw.get("schema"),
                    tests=raw.get("tests"),
                    rubric_notes=raw.get("rubric_notes"),
                    tolerance=float(raw["tolerance"]) if raw.get("tolerance") is not None else None,
                    metadata=dict(raw.get("metadata") or {}),
                )
            )

    if allowed is not None:
        missing = allowed - {t.id for t in tasks}
        if missing:
            raise ValueError(f"Requested task_ids not found in {task_path}: {sorted(missing)}")

    if not tasks:
        raise ValueError(f"No tasks loaded from {task_path}")

    return tasks

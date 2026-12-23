"""Append-only JSONL checkpoint store with truncated-last-line tolerance and key deduplication."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
from typing import Any, Callable


def response_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    """Canonical key for responses.jsonl: (subject_id, condition_id, task_id, repeat[, a2a_pattern])."""
    base = (
        str(rec["subject_id"]),
        str(rec["condition_id"]),
        str(rec["task_id"]),
        int(rec["repeat"]),
    )
    pattern = rec.get("a2a_pattern")
    if pattern:
        return (*base, str(pattern))
    return base


def transcript_key(rec: dict[str, Any]) -> tuple[str, str, str, int, str]:
    """Canonical key for a2a_transcripts.jsonl: (subject_id, condition_id, task_id, repeat, a2a_pattern)."""
    return (
        str(rec["subject_id"]),
        str(rec["condition_id"]),
        str(rec["task_id"]),
        int(rec["repeat"]),
        str(rec["a2a_pattern"]),
    )


def trajectory_key(rec: dict[str, Any]) -> tuple[str, str, str, int]:
    """Canonical key for agent_trajectories.jsonl: (subject_id, condition_id, task_id, repeat_idx)."""
    subj = str(rec.get("subject_id") or rec.get("model") or "")
    cond = str(rec["condition_id"])
    task = str(rec["task_id"])
    rep = int(rec["repeat_idx"] if "repeat_idx" in rec else rec.get("repeat", 0))
    return (subj, cond, task, rep)


def simulation_match_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    """Canonical key for simulation_matches.jsonl.

    - Scripted mode: `(subject_id, condition_id, scenario_id, opponent_policy, repeat)`
    - Multi-agent mode: `(subject_id, cond_a, cond_b, scenario_id, repeat, seat)`
    """
    subj = str(rec["subject_id"])
    scenario = str(rec.get("scenario_id") or rec.get("game") or rec.get("task_id") or "ipd")
    rep = int(rec["repeat"] if "repeat" in rec else rec.get("repeat_idx", 0))
    opp_mode = str(rec.get("opponent_mode") or "scripted").strip().lower()
    if (
        opp_mode != "scripted"
        or rec.get("condition_b_id") is not None
        or rec.get("seat") is not None
    ):
        cond_a = str(rec.get("condition_a_id") or rec["condition_id"])
        cond_b = str(
            rec.get("condition_b_id")
            or rec.get("opponent_condition_id")
            or rec.get("opponent_policy")
            or "none"
        )
        seat = int(rec.get("seat", 0))
        return (subj, cond_a, cond_b, scenario, rep, seat)

    cond = str(rec["condition_id"])
    policy = str(rec["opponent_policy"])
    return (subj, cond, scenario, policy, rep)


def judgment_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    """Canonical key for judgments.jsonl: (kind, judge_id, subject_id, condition_id, task_id, repeat, opponent[, a2a_pattern])."""
    base = (
        str(rec["kind"]),
        str(rec["judge_id"]),
        str(rec["subject_id"]),
        str(rec["condition_id"]),
        str(rec["task_id"]),
        int(rec["repeat"]),
        str(rec.get("opponent_id", "")),
    )
    pattern = rec.get("a2a_pattern")
    if pattern:
        return (*base, str(pattern))
    return base


def failed_task_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    """Canonical key for failed_tasks.jsonl: (phase, subject_id, judge_id, condition_id, task_id, repeat, opponent, a2a_pattern)."""
    return (
        str(rec.get("phase", "")),
        str(rec.get("subject_id", "")),
        str(rec.get("judge_id", "")),
        str(rec.get("condition_id", "")),
        str(rec.get("task_id", "")),
        int(rec.get("repeat", 0)),
        str(rec.get("opponent_id", "")),
        str(rec.get("a2a_pattern", "")),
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


class AsyncJsonlWriter:
    """Concurrency-safe append-only JSONL writer backed by an asyncio.Lock with flush and aclose."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self._fh: io.TextIOWrapper | None = None
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def _write_serialized_sync(self, serialized: str) -> None:
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")
        self._fh.write(serialized)
        self._fh.flush()

    def _flush_sync(self) -> None:
        if self._fh is not None and not self._fh.closed:
            self._fh.flush()

    def _close_sync(self) -> None:
        if self._fh is not None:
            try:
                if not self._fh.closed:
                    self._fh.flush()
                    self._fh.close()
            finally:
                self._fh = None

    async def append(self, record: dict[str, Any]) -> None:
        serialized = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\x0a"
        async with self._lock:
            if self._closed:
                raise RuntimeError(f"Cannot append to closed AsyncJsonlWriter ({self.path}).")
            await asyncio.to_thread(self._write_serialized_sync, serialized)

    async def flush(self) -> None:
        try:
            async with self._lock:
                if not self._closed and self._fh is not None:
                    await asyncio.to_thread(self._flush_sync)
        except asyncio.CancelledError:
            self._flush_sync()
            raise

    async def aclose(self) -> None:
        try:
            async with self._lock:
                self._closed = True
                if self._fh is not None:
                    await asyncio.to_thread(self._close_sync)
        except asyncio.CancelledError:
            self._closed = True
            self._close_sync()
            raise


JsonlCheckpointWriter = AsyncJsonlWriter


def _sanitize_filename_token(token: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", token.strip())
    return cleaned.strip("_") or "item"


class RunCheckpoint:
    """Directory-level checkpoint manager for responses, judgments, A2A transcripts, agent trajectories, and simulation matches."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.responses_path = self.run_dir / "responses.jsonl"
        self.judgments_path = self.run_dir / "judgments.jsonl"
        self.transcripts_path = self.run_dir / "a2a_transcripts.jsonl"
        self.trajectories_path = self.run_dir / "agent_trajectories.jsonl"
        self.simulation_matches_path = self.run_dir / "simulation_matches.jsonl"
        self.telemetry_path = self.run_dir / ".concurrency_telemetry.json"
        self.progress_path = self.run_dir / "progress.json"
        self.phase_timings_path = self.run_dir / "phase_timings.json"
        self.failed_tasks_path = self.run_dir / "failed_tasks.jsonl"
        self.agentic_checkpoints_dir = self.run_dir / "agentic_checkpoints"
        self.sim_round_checkpoints_dir = self.run_dir / "sim_round_checkpoints"

    def simulation_round_checkpoint_path(
        self,
        subject_id: str,
        cond_a: str,
        cond_b: str,
        scenario_id: str,
        repeat: int,
        seat: int,
    ) -> Path:
        """Return a collision-free per-match round checkpoint JSONL path inside run_dir/sim_round_checkpoints."""
        key_digest = hashlib.sha256(
            json.dumps(
                [
                    str(subject_id),
                    str(cond_a),
                    str(cond_b),
                    str(scenario_id),
                    int(repeat),
                    int(seat),
                ],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:12]
        fname = (
            f"{_sanitize_filename_token(subject_id)}__"
            f"{_sanitize_filename_token(cond_a)}__"
            f"{_sanitize_filename_token(cond_b)}__"
            f"{_sanitize_filename_token(scenario_id)}__"
            f"r{int(repeat)}__s{int(seat)}__{key_digest}.jsonl"
        )
        return self.sim_round_checkpoints_dir / fname

    def step_checkpoint_path(
        self,
        subject_id: str,
        condition_id: str,
        task_id: str,
        repeat_idx: int,
    ) -> Path:
        """Return a collision-free per-trial step checkpoint JSONL path inside run_dir/agentic_checkpoints."""
        legacy_fname = (
            f"{_sanitize_filename_token(subject_id)}__"
            f"{_sanitize_filename_token(condition_id)}__"
            f"{_sanitize_filename_token(task_id)}__"
            f"r{int(repeat_idx)}.jsonl"
        )
        legacy_path = self.agentic_checkpoints_dir / legacy_fname
        if legacy_path.exists():
            return legacy_path

        key_digest = hashlib.sha256(
            json.dumps(
                [str(subject_id), str(condition_id), str(task_id), int(repeat_idx)],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:12]
        fname = (
            f"{_sanitize_filename_token(subject_id)}__"
            f"{_sanitize_filename_token(condition_id)}__"
            f"{_sanitize_filename_token(task_id)}__"
            f"r{int(repeat_idx)}__{key_digest}.jsonl"
        )
        return self.agentic_checkpoints_dir / fname

    def clear(self) -> None:
        """Remove existing checkpoint files and step checkpoints for a fresh non-resume run."""
        for path in (
            self.responses_path,
            self.judgments_path,
            self.transcripts_path,
            self.trajectories_path,
            self.simulation_matches_path,
            self.telemetry_path,
            self.progress_path,
            self.phase_timings_path,
            self.failed_tasks_path,
        ):
            if path.exists():
                path.unlink()
        if self.agentic_checkpoints_dir.exists():
            shutil.rmtree(self.agentic_checkpoints_dir)
        if self.sim_round_checkpoints_dir.exists():
            shutil.rmtree(self.sim_round_checkpoints_dir)

    def load_failed_tasks(self, *, repair_truncated: bool = True) -> dict[Any, dict[str, Any]]:
        if not self.failed_tasks_path.exists():
            return {}
        return load_jsonl_checkpoint(
            self.failed_tasks_path,
            failed_task_key,
            repair_truncated=repair_truncated,
        )

    def write_failed_tasks(self, records: dict[Any, dict[str, Any]] | list[dict[str, Any]]) -> None:
        items = list(records.values()) if isinstance(records, dict) else list(records)
        if not items:
            if self.failed_tasks_path.exists():
                self.failed_tasks_path.unlink()
            return
        tmp = self.failed_tasks_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for rec in items:
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\x0a")
        tmp.replace(self.failed_tasks_path)

    def failed_tasks_writer(self) -> JsonlCheckpointWriter:
        return JsonlCheckpointWriter(self.failed_tasks_path)

    def load_responses(self, *, repair_truncated: bool = True) -> dict[Any, dict[str, Any]]:
        return load_jsonl_checkpoint(
            self.responses_path,
            response_key,
            repair_truncated=repair_truncated,
        )

    def load_judgments(self, *, repair_truncated: bool = True) -> dict[Any, dict[str, Any]]:
        return load_jsonl_checkpoint(
            self.judgments_path,
            judgment_key,
            repair_truncated=repair_truncated,
        )

    def load_transcripts(self, *, repair_truncated: bool = True) -> dict[Any, dict[str, Any]]:
        if not self.transcripts_path.exists():
            return {}
        return load_jsonl_checkpoint(
            self.transcripts_path,
            transcript_key,
            repair_truncated=repair_truncated,
        )

    def load_trajectories(self, *, repair_truncated: bool = True) -> dict[Any, dict[str, Any]]:
        if not self.trajectories_path.exists():
            return {}
        return load_jsonl_checkpoint(
            self.trajectories_path,
            trajectory_key,
            repair_truncated=repair_truncated,
        )

    def load_simulation_matches(self, *, repair_truncated: bool = True) -> dict[Any, dict[str, Any]]:
        if not self.simulation_matches_path.exists():
            return {}
        return load_jsonl_checkpoint(
            self.simulation_matches_path,
            simulation_match_key,
            repair_truncated=repair_truncated,
        )

    def responses_writer(self) -> AsyncJsonlWriter:
        return AsyncJsonlWriter(self.responses_path)

    def judgments_writer(self) -> AsyncJsonlWriter:
        return AsyncJsonlWriter(self.judgments_path)

    def transcripts_writer(self) -> AsyncJsonlWriter:
        return AsyncJsonlWriter(self.transcripts_path)

    def trajectories_writer(self) -> AsyncJsonlWriter:
        return AsyncJsonlWriter(self.trajectories_path)

    def simulation_matches_writer(self) -> AsyncJsonlWriter:
        return AsyncJsonlWriter(self.simulation_matches_path)


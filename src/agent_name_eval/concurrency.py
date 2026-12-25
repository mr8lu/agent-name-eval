"""Structured async concurrency controller, dynamic AIMD semaphores, RPS limiters, and HTTP client pooling."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
import contextvars
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from agent_name_eval.config import ExecutionConfig, ModelSpec
    from agent_name_eval.providers import BaseProvider, GenerationResult, ToolSpec, ToolTurnResponse


def _epoch_to_iso_utc(epoch_s: float | None) -> str | None:
    """Format a POSIX epoch timestamp as a fixed-width microsecond ISO-8601 UTC string."""
    if epoch_s is None:
        return None
    return datetime.fromtimestamp(float(epoch_s), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    """Write a JSON dictionary atomically via temp file + rename in the same directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(target)


def build_execution_config_summary(exec_cfg: ExecutionConfig) -> dict[str, Any]:
    """Build a secret-free summary dictionary of configured and effective concurrency settings."""
    eff_rps = exec_cfg.effective_max_rps
    eff_rpm = exec_cfg.effective_requests_per_minute
    min_c = exec_cfg.effective_min_concurrency
    return {
        "concurrency": exec_cfg.concurrency,
        "subject_concurrency": exec_cfg.effective_subject_concurrency,
        "subject_concurrency_configured": exec_cfg.subject_concurrency,
        "judge_concurrency": exec_cfg.effective_judge_concurrency,
        "judge_concurrency_configured": exec_cfg.judge_concurrency,
        "subprocess_concurrency": exec_cfg.effective_subprocess_concurrency,
        "subprocess_concurrency_configured": exec_cfg.subprocess_concurrency,
        "per_provider_concurrency": dict(exec_cfg.per_provider_concurrency),
        "per_model_concurrency": dict(exec_cfg.per_model_concurrency),
        "requests_per_minute": exec_cfg.requests_per_minute,
        "effective_requests_per_minute": eff_rpm,
        "max_rps": eff_rps,
        "max_requests_per_second": eff_rps,
        "per_provider_rps": dict(exec_cfg.per_provider_rps),
        "adaptive_concurrency": exec_cfg.adaptive_concurrency,
        "adaptive_min_concurrency": min_c,
        "min_concurrency": min_c,
        "adaptive_recovery_streak": exec_cfg.adaptive_recovery_streak,
        "repeats": exec_cfg.repeats,
        "seed": exec_cfg.seed,
        "request_timeout_s": exec_cfg.request_timeout_s,
    }


@dataclass(frozen=True)
class RequestConcurrencyHooks:
    """Per-request hooks consumed by HttpProvider across retries via ContextVar."""

    before_attempt: Callable[[], Any]
    on_http_status: Callable[[int], None]


ACTIVE_REQUEST_HOOKS: contextvars.ContextVar[RequestConcurrencyHooks | None] = contextvars.ContextVar(
    "agent_name_eval_active_request_hooks",
    default=None,
)


class AsyncRateLimiter:
    """Smooth non-blocking async request-per-second limiter using monotonic slot reservation."""

    def __init__(self, rps: float) -> None:
        if rps <= 0.0:
            raise ValueError(f"RPS limit must be > 0.0, got {rps}")
        self.rps = float(rps)
        self._interval = 1.0 / self.rps
        self._next_allowed: float = 0.0
        self._lock = asyncio.Lock()
        self.total_waits: int = 0
        self.total_wait_s: float = 0.0

    async def acquire(self) -> float:
        """Reserve the next monotonic dispatch slot and sleep outside the lock if needed."""
        async with self._lock:
            now = time.monotonic()
            scheduled = max(now, self._next_allowed)
            self._next_allowed = scheduled + self._interval
            wait_s = max(0.0, scheduled - now)
            if wait_s > 0.0:
                self.total_waits += 1
                self.total_wait_s += wait_s

        if wait_s > 0.0:
            await asyncio.sleep(wait_s)
        return wait_s


class DynamicSemaphore:
    """Cancellation-safe async semaphore supporting AIMD 429 backoff and additive recovery."""

    def __init__(
        self,
        initial_limit: int,
        *,
        min_limit: int = 1,
        adaptive: bool = True,
        recovery_streak: int | None = None,
        name: str = "pool",
    ) -> None:
        if initial_limit < 1:
            raise ValueError(f"initial_limit must be >= 1, got {initial_limit}")
        if min_limit < 1:
            raise ValueError(f"min_limit must be >= 1, got {min_limit}")
        self.name = name
        self.initial_limit = int(initial_limit)
        self.min_limit = max(1, min(int(min_limit), self.initial_limit))
        self.adaptive = bool(adaptive)
        self.recovery_streak = int(recovery_streak) if recovery_streak is not None else None
        self._current_limit = self.initial_limit
        self._in_flight = 0
        self._peak_in_flight = 0
        self._waiters: deque[asyncio.Future[None]] = deque()
        self._success_streak = 0
        self.throttle_events = 0
        self.recovery_events = 0

    @property
    def current_limit(self) -> int:
        return self._current_limit

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def peak_in_flight(self) -> int:
        return self._peak_in_flight

    def _wake_up_next(self) -> None:
        while self._waiters and self._in_flight < self._current_limit:
            fut = self._waiters.popleft()
            if not fut.done():
                self._in_flight += 1
                if self._in_flight > self._peak_in_flight:
                    self._peak_in_flight = self._in_flight
                fut.set_result(None)

    async def acquire(self) -> None:
        while self._waiters and self._waiters[0].done():
            self._waiters.popleft()

        if not self._waiters and self._in_flight < self._current_limit:
            self._in_flight += 1
            if self._in_flight > self._peak_in_flight:
                self._peak_in_flight = self._in_flight
            return

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._waiters.append(fut)
        try:
            await fut
        except BaseException:
            if fut.done() and not fut.cancelled():
                self._in_flight = max(0, self._in_flight - 1)
                self._wake_up_next()
            else:
                try:
                    self._waiters.remove(fut)
                except ValueError:
                    pass
            raise

    def release(self) -> None:
        self._in_flight = max(0, self._in_flight - 1)
        self._wake_up_next()

    async def __aenter__(self) -> DynamicSemaphore:
        await self.acquire()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def record_throttle(self) -> bool:
        """Multiplicatively halve current_limit toward min_limit on HTTP 429."""
        self.throttle_events += 1
        self._success_streak = 0
        if not self.adaptive or self._current_limit <= self.min_limit:
            return False
        new_limit = max(self.min_limit, self._current_limit // 2)
        if new_limit < self._current_limit:
            self._current_limit = new_limit
            return True
        return False

    def record_success(self) -> bool:
        """Additively recover current_limit by +1 up to initial_limit after a clean window."""
        if not self.adaptive or self._current_limit >= self.initial_limit:
            return False
        self._success_streak += 1
        target = (
            max(1, self.recovery_streak)
            if self.recovery_streak is not None
            else max(2, self._current_limit)
        )
        if self._success_streak >= target:
            self._success_streak = 0
            self._current_limit = min(self.initial_limit, self._current_limit + 1)
            self.recovery_events += 1
            self._wake_up_next()
            return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_limit": self.initial_limit,
            "current_limit": self._current_limit,
            "min_limit": self.min_limit,
            "in_flight": self._in_flight,
            "peak_in_flight": self._peak_in_flight,
            "throttle_events": self.throttle_events,
            "recovery_events": self.recovery_events,
        }


class ConcurrencyController:
    """Coordinates subject, judge, provider, model, RPS, and subprocess concurrency pools."""

    def __init__(
        self,
        exec_cfg: ExecutionConfig,
        *,
        expected_responses: int = 0,
        expected_judgments: int = 0,
        initial_responses: int = 0,
        initial_judgments: int = 0,
        initial_failed: int = 0,
        telemetry_path: str | Path | None = None,
        progress_path: str | Path | None = None,
        phase_timings_path: str | Path | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.exec_cfg = exec_cfg
        self.started_monotonic = time.monotonic()
        self.started_epoch = round(time.time(), 6)
        self.expected_responses = int(expected_responses)
        self.expected_judgments = int(expected_judgments)
        self.responses_completed = int(initial_responses)
        self.judgments_completed = int(initial_judgments)
        self.failed_count = max(0, int(initial_failed))
        self._initial_responses = int(initial_responses)
        self._initial_judgments = int(initial_judgments)
        self.telemetry_path = Path(telemetry_path) if telemetry_path is not None else None
        if progress_path is not None:
            self.progress_path: Path | None = Path(progress_path)
        elif self.telemetry_path is not None:
            self.progress_path = self.telemetry_path.parent / "progress.json"
        else:
            self.progress_path = None
        if phase_timings_path is not None:
            self.phase_timings_path: Path | None = Path(phase_timings_path)
        elif self.telemetry_path is not None:
            self.phase_timings_path = self.telemetry_path.parent / "phase_timings.json"
        else:
            self.phase_timings_path = None
        self.progress_callback = progress_callback
        self._last_telemetry_flush = 0.0

        self.current_stage: str = "initializing"
        self.stage1_start_ts: float | None = None
        self.stage1_end_ts: float | None = None
        self.barrier_passed_ts: float | None = None
        self.stage2_start_ts: float | None = None
        self.stage2_end_ts: float | None = None
        self.stage1_started_epoch: float | None = None
        self.stage1_ended_epoch: float | None = None
        self.barrier_passed_epoch: float | None = None
        self.stage2_started_epoch: float | None = None
        self.stage2_ended_epoch: float | None = None

        adaptive = bool(exec_cfg.adaptive_concurrency)
        min_c = int(exec_cfg.effective_min_concurrency)
        rec_streak = exec_cfg.adaptive_recovery_streak
        eff_rps = exec_cfg.effective_max_rps

        self.subject_sem = DynamicSemaphore(
            exec_cfg.effective_subject_concurrency,
            min_limit=min_c,
            adaptive=adaptive,
            recovery_streak=rec_streak,
            name="subject",
        )
        self.judge_sem = DynamicSemaphore(
            exec_cfg.effective_judge_concurrency,
            min_limit=min_c,
            adaptive=adaptive,
            recovery_streak=rec_streak,
            name="judge",
        )
        self.subprocess_sem = DynamicSemaphore(
            exec_cfg.effective_subprocess_concurrency,
            min_limit=1,
            adaptive=False,
            name="subprocess",
        )

        self.provider_sems: dict[str, DynamicSemaphore] = {
            prov: DynamicSemaphore(
                limit,
                min_limit=min_c,
                adaptive=adaptive,
                recovery_streak=rec_streak,
                name=f"provider:{prov}",
            )
            for prov, limit in sorted(exec_cfg.per_provider_concurrency.items())
        }
        self.model_sems: dict[str, DynamicSemaphore] = {
            mkey: DynamicSemaphore(
                limit,
                min_limit=min_c,
                adaptive=adaptive,
                recovery_streak=rec_streak,
                name=f"model:{mkey}",
            )
            for mkey, limit in sorted(exec_cfg.per_model_concurrency.items())
        }

        self.global_rps_limiter = (
            AsyncRateLimiter(eff_rps)
            if eff_rps is not None
            else None
        )
        self.provider_rps_limiters: dict[str, AsyncRateLimiter] = {
            prov: AsyncRateLimiter(rps)
            for prov, rps in sorted(exec_cfg.per_provider_rps.items())
        }

        self.total_llm_in_flight = 0
        self.peak_total_llm_in_flight = 0
        self.provider_in_flight: dict[str, int] = defaultdict(int)
        self.peak_provider_in_flight: dict[str, int] = defaultdict(int)
        self.provider_completed_calls: dict[str, int] = defaultdict(int)
        self.model_api_succeeded: dict[str, int] = defaultdict(int)
        self.model_api_failed: dict[str, int] = defaultdict(int)

        self.simulation_enabled: bool = False
        self.simulation_matches_expected: int = 0
        self.simulation_rounds_expected: int = 0
        self.simulation_matches_completed: int = 0
        self.simulation_rounds_completed: int = 0
        self.simulation_matches_by_condition: dict[str, int] = defaultdict(int)
        self.simulation_rounds_by_condition: dict[str, int] = defaultdict(int)
        self.simulation_matches_expected_by_condition: dict[str, int] = {}
        self.simulation_rounds_expected_by_condition: dict[str, int] = {}
        self.simulation_matches_by_policy: dict[str, int] = defaultdict(int)
        self.simulation_rounds_by_policy: dict[str, int] = defaultdict(int)
        self.simulation_matches_expected_by_policy: dict[str, int] = {}
        self.simulation_rounds_expected_by_policy: dict[str, int] = {}
        self.provider_throttle_events: dict[str, int] = defaultdict(int)
        self.model_in_flight: dict[str, int] = defaultdict(int)
        self.peak_model_in_flight: dict[str, int] = defaultdict(int)

        self.requests_total = 0
        self.requests_succeeded = 0
        self.throttle_events_429 = 0
        self.recovery_events = 0

    @property
    def rate_limit_events(self) -> int:
        return self.throttle_events_429

    def _resolve_semaphores(self, role: str, spec: ModelSpec) -> list[DynamicSemaphore]:
        """Return ordered list of semaphores for (role, spec) in strict deadlock-free total order."""
        sems: list[DynamicSemaphore] = [
            self.subject_sem if role == "subject" else self.judge_sem
        ]
        prov_sem = self.provider_sems.get(spec.provider)
        if prov_sem is not None:
            sems.append(prov_sem)

        matched_model_keys: list[str] = []
        if spec.id in self.model_sems:
            matched_model_keys.append(spec.id)
        if spec.model in self.model_sems and spec.model != spec.id:
            matched_model_keys.append(spec.model)
        for mkey in sorted(matched_model_keys):
            sems.append(self.model_sems[mkey])
        return sems

    @asynccontextmanager
    async def llm_slot(self, role: str, spec: ModelSpec) -> AsyncIterator[None]:
        """Acquire role, provider, and model semaphores in deterministic order."""
        sems = self._resolve_semaphores(role, spec)
        acquired: list[DynamicSemaphore] = []
        try:
            for sem in sems:
                await sem.acquire()
                acquired.append(sem)

            self.total_llm_in_flight += 1
            if self.total_llm_in_flight > self.peak_total_llm_in_flight:
                self.peak_total_llm_in_flight = self.total_llm_in_flight

            self.provider_in_flight[spec.provider] += 1
            if self.provider_in_flight[spec.provider] > self.peak_provider_in_flight[spec.provider]:
                self.peak_provider_in_flight[spec.provider] = self.provider_in_flight[spec.provider]

            self.model_in_flight[spec.id] += 1
            if self.model_in_flight[spec.id] > self.peak_model_in_flight[spec.id]:
                self.peak_model_in_flight[spec.id] = self.model_in_flight[spec.id]

            yield
        finally:
            if len(acquired) == len(sems):
                self.total_llm_in_flight = max(0, self.total_llm_in_flight - 1)
                self.provider_in_flight[spec.provider] = max(
                    0, self.provider_in_flight[spec.provider] - 1
                )
                self.model_in_flight[spec.id] = max(0, self.model_in_flight[spec.id] - 1)
            for sem in reversed(acquired):
                sem.release()

    async def wait_for_rps(self, provider: str) -> None:
        """Enforce global and per-provider RPS limits prior to dispatching a request attempt."""
        self.requests_total += 1
        if self.global_rps_limiter is not None:
            await self.global_rps_limiter.acquire()
        prov_limiter = self.provider_rps_limiters.get(provider)
        if prov_limiter is not None:
            await prov_limiter.acquire()

    def record_throttle(self, role: str, spec: ModelSpec) -> None:
        """Record an HTTP 429 rate-limit response and trigger AIMD backoff."""
        self.throttle_events_429 += 1
        self.provider_throttle_events[spec.provider] += 1
        for sem in self._resolve_semaphores(role, spec):
            sem.record_throttle()
        self.maybe_flush_telemetry()

    def record_success(self, role: str, spec: ModelSpec) -> None:
        """Record a clean 200 OK completion and advance AIMD recovery streaks."""
        self.requests_succeeded += 1
        self.provider_completed_calls[spec.provider] += 1
        recovered_any = False
        for sem in self._resolve_semaphores(role, spec):
            if sem.record_success():
                recovered_any = True
        if recovered_any:
            self.recovery_events += 1
            self.maybe_flush_telemetry()

    def mark_stage1_start(self) -> float:
        now = max(self.started_monotonic, time.monotonic())
        self.stage1_start_ts = now
        self.stage1_started_epoch = round(max(self.started_epoch, time.time()), 6)
        self.current_stage = "stage1_subjects"
        self.maybe_flush_telemetry(force=True, status="running")
        return now

    def mark_stage1_end(self) -> float:
        prev_mono = self.stage1_start_ts if self.stage1_start_ts is not None else self.started_monotonic
        now = max(prev_mono, time.monotonic())
        self.stage1_end_ts = now
        prev_ep = self.stage1_started_epoch if self.stage1_started_epoch is not None else self.started_epoch
        self.stage1_ended_epoch = round(max(prev_ep, time.time()), 6)
        self.current_stage = "stage1_complete"
        self.maybe_flush_telemetry(force=True, status="running")
        return now

    def mark_barrier_passed(self) -> float:
        prev_mono = (
            self.stage1_end_ts
            if self.stage1_end_ts is not None
            else (self.stage1_start_ts if self.stage1_start_ts is not None else self.started_monotonic)
        )
        now = max(prev_mono, time.monotonic())
        self.barrier_passed_ts = now
        prev_ep = (
            self.stage1_ended_epoch
            if self.stage1_ended_epoch is not None
            else (self.stage1_started_epoch if self.stage1_started_epoch is not None else self.started_epoch)
        )
        self.barrier_passed_epoch = round(max(prev_ep, time.time()), 6)
        self.maybe_flush_telemetry(force=True, status="running")
        return now

    def mark_stage2_start(self) -> float:
        prev_mono = (
            self.barrier_passed_ts
            if self.barrier_passed_ts is not None
            else (self.stage1_end_ts if self.stage1_end_ts is not None else self.started_monotonic)
        )
        now = max(prev_mono, time.monotonic())
        self.stage2_start_ts = now
        prev_ep = (
            self.barrier_passed_epoch
            if self.barrier_passed_epoch is not None
            else (self.stage1_ended_epoch if self.stage1_ended_epoch is not None else self.started_epoch)
        )
        self.stage2_started_epoch = round(max(prev_ep, time.time()), 6)
        self.current_stage = "stage2_judges"
        self.maybe_flush_telemetry(force=True, status="running")
        return now

    def mark_stage2_end(self) -> float:
        prev_mono = self.stage2_start_ts if self.stage2_start_ts is not None else self.started_monotonic
        now = max(prev_mono, time.monotonic())
        self.stage2_end_ts = now
        prev_ep = self.stage2_started_epoch if self.stage2_started_epoch is not None else self.started_epoch
        self.stage2_ended_epoch = round(max(prev_ep, time.time()), 6)
        self.current_stage = "stage2_complete"
        self.maybe_flush_telemetry(force=True, status="running")
        return now

    def record_response_completed(self) -> None:
        self.responses_completed += 1
        self.maybe_flush_telemetry()

    def configure_simulation_progress(
        self,
        *,
        condition_ids: list[str],
        opponent_policies: list[str],
        matches_per_condition: int,
        matches_per_policy: int,
        rounds_per_match: int,
    ) -> None:
        self.simulation_enabled = True
        total_matches = len(condition_ids) * matches_per_condition
        self.simulation_matches_expected = max(0, int(total_matches))
        self.simulation_rounds_expected = max(0, int(total_matches * rounds_per_match))
        self.simulation_matches_expected_by_condition = {
            str(cid): max(0, int(matches_per_condition)) for cid in condition_ids
        }
        self.simulation_rounds_expected_by_condition = {
            str(cid): max(0, int(matches_per_condition * rounds_per_match))
            for cid in condition_ids
        }
        self.simulation_matches_expected_by_policy = {
            str(pol): max(0, int(matches_per_policy)) for pol in opponent_policies
        }
        self.simulation_rounds_expected_by_policy = {
            str(pol): max(0, int(matches_per_policy * rounds_per_match))
            for pol in opponent_policies
        }

    def record_simulation_match_completed(
        self,
        *,
        condition_id: str,
        opponent_policy: str,
        rounds_played: int,
        flush: bool = True,
    ) -> None:
        self.simulation_enabled = True
        r_cnt = max(0, int(rounds_played))
        self.simulation_matches_completed += 1
        self.simulation_rounds_completed += r_cnt
        if condition_id:
            self.simulation_matches_by_condition[str(condition_id)] += 1
            self.simulation_rounds_by_condition[str(condition_id)] += r_cnt
        if opponent_policy:
            self.simulation_matches_by_policy[str(opponent_policy)] += 1
            self.simulation_rounds_by_policy[str(opponent_policy)] += r_cnt
        if flush:
            self.maybe_flush_telemetry()

    def build_simulation_progress_dict(self) -> dict[str, Any] | None:
        if not self.simulation_enabled and self.simulation_matches_completed <= 0:
            return None
        all_cids = list(self.simulation_matches_expected_by_condition.keys())
        for cid in self.simulation_matches_by_condition:
            if cid not in all_cids:
                all_cids.append(cid)
        all_pols = list(self.simulation_matches_expected_by_policy.keys())
        for pol in self.simulation_matches_by_policy:
            if pol not in all_pols:
                all_pols.append(pol)
        return {
            "matches_completed": int(self.simulation_matches_completed),
            "matches_expected": int(self.simulation_matches_expected),
            "rounds_completed": int(self.simulation_rounds_completed),
            "rounds_expected": int(self.simulation_rounds_expected),
            "by_condition": {
                cid: {
                    "matches_completed": int(self.simulation_matches_by_condition.get(cid, 0)),
                    "matches_expected": int(self.simulation_matches_expected_by_condition.get(cid, 0)),
                    "rounds_completed": int(self.simulation_rounds_by_condition.get(cid, 0)),
                    "rounds_expected": int(self.simulation_rounds_expected_by_condition.get(cid, 0)),
                }
                for cid in all_cids
            },
            "by_opponent_policy": {
                pol: {
                    "matches_completed": int(self.simulation_matches_by_policy.get(pol, 0)),
                    "matches_expected": int(self.simulation_matches_expected_by_policy.get(pol, 0)),
                    "rounds_completed": int(self.simulation_rounds_by_policy.get(pol, 0)),
                    "rounds_expected": int(self.simulation_rounds_expected_by_policy.get(pol, 0)),
                }
                for pol in all_pols
            },
        }

    def record_judgment_completed(self) -> None:
        self.judgments_completed += 1
        self.maybe_flush_telemetry()

    def record_failure(self, count: int = 1) -> None:
        self.failed_count += max(0, int(count))
        self.maybe_flush_telemetry()

    def record_model_api_call(self, model_name: str, *, succeeded: bool) -> None:
        key = str(model_name or "unknown").strip() or "unknown"
        if succeeded:
            self.model_api_succeeded[key] += 1
        else:
            self.model_api_failed[key] += 1

    def api_call_counts_snapshot(
        self, requested_models: Sequence[str] = ()
    ) -> dict[str, Any]:
        ordered_models: list[str] = []
        for m in requested_models:
            ms = str(m or "").strip()
            if ms and ms not in ordered_models:
                ordered_models.append(ms)
        for m in sorted(set(self.model_api_succeeded) | set(self.model_api_failed)):
            if m not in ordered_models:
                ordered_models.append(m)
        per_model: dict[str, dict[str, int]] = {}
        total_succ = 0
        total_fail = 0
        for m in ordered_models:
            s_cnt = int(self.model_api_succeeded.get(m, 0))
            f_cnt = int(self.model_api_failed.get(m, 0))
            per_model[m] = {
                "total": s_cnt + f_cnt,
                "succeeded": s_cnt,
                "failed": f_cnt,
            }
            total_succ += s_cnt
            total_fail += f_cnt
        return {
            "total": total_succ + total_fail,
            "succeeded": total_succ,
            "failed": total_fail,
            "per_model": per_model,
        }

    def snapshot(self, *, status: str = "running") -> dict[str, Any]:
        """Build a JSON-serializable snapshot of live or final concurrency and throughput telemetry."""
        now_mono = time.monotonic()
        elapsed = max(1e-6, now_mono - self.started_monotonic)
        s1_elapsed = (
            max(
                1e-6,
                (self.stage1_end_ts if self.stage1_end_ts is not None else now_mono)
                - self.stage1_start_ts,
            )
            if self.stage1_start_ts is not None
            else elapsed
        )
        s2_elapsed = (
            max(
                1e-6,
                (self.stage2_end_ts if self.stage2_end_ts is not None else now_mono)
                - self.stage2_start_ts,
            )
            if self.stage2_start_ts is not None
            else elapsed
        )

        new_resp = max(0, self.responses_completed - self._initial_responses)
        new_judg = max(0, self.judgments_completed - self._initial_judgments)
        trials_per_s = round(new_resp / s1_elapsed, 3) if new_resp > 0 else 0.0
        judgments_per_s = round(new_judg / s2_elapsed, 3) if new_judg > 0 else 0.0
        items_per_s = round((new_resp + new_judg) / elapsed, 3)

        rem_resp = max(0, self.expected_responses - self.responses_completed)
        rem_judg = max(0, self.expected_judgments - self.judgments_completed)
        rem_total = rem_resp + rem_judg
        eta_s: float | None = None
        if status == "completed" or rem_total == 0:
            eta_s = 0.0
        elif self.current_stage == "stage2_judges" and judgments_per_s > 0:
            eta_s = round(rem_judg / judgments_per_s, 2)
        elif (new_resp + new_judg) > 0 and items_per_s > 0:
            eta_s = round(rem_total / items_per_s, 2)

        total_exp = self.expected_responses + self.expected_judgments
        total_done = min(
            self.responses_completed, self.expected_responses or self.responses_completed
        ) + min(
            self.judgments_completed, self.expected_judgments or self.judgments_completed
        )
        if status == "completed":
            pct = 100.0
        elif total_exp > 0:
            pct = round(min(100.0, (total_done / total_exp) * 100.0), 2)
        else:
            pct = 0.0

        barrier_verified = False
        if self.stage2_start_ts is not None and self.stage1_end_ts is not None:
            eff_barrier_ts = (
                self.barrier_passed_ts
                if self.barrier_passed_ts is not None
                else self.stage1_end_ts
            )
            barrier_verified = bool(
                self.stage1_end_ts <= eff_barrier_ts <= self.stage2_start_ts
            )

        total_waits = (self.global_rps_limiter.total_waits if self.global_rps_limiter else 0) + sum(
            lim.total_waits for lim in self.provider_rps_limiters.values()
        )
        total_wait_s = (
            self.global_rps_limiter.total_wait_s if self.global_rps_limiter else 0.0
        ) + sum(lim.total_wait_s for lim in self.provider_rps_limiters.values())

        eff_rps = self.exec_cfg.effective_max_rps
        eff_rpm = self.exec_cfg.effective_requests_per_minute
        min_c = self.exec_cfg.effective_min_concurrency
        all_provs = sorted(
            set(self.peak_provider_in_flight.keys())
            | set(self.provider_completed_calls.keys())
            | set(self.provider_throttle_events.keys())
            | set(self.provider_sems.keys())
        )
        provider_stats = {
            p: {
                "completed_calls": int(self.provider_completed_calls.get(p, 0)),
                "rate_limit_events": int(self.provider_throttle_events.get(p, 0)),
                "in_flight": int(self.provider_in_flight.get(p, 0)),
                "peak_in_flight": int(self.peak_provider_in_flight.get(p, 0)),
            }
            for p in all_provs
        }
        configured_dict = {
            "concurrency": self.exec_cfg.concurrency,
            "subject_concurrency": self.exec_cfg.effective_subject_concurrency,
            "subject_concurrency_configured": self.exec_cfg.subject_concurrency,
            "judge_concurrency": self.exec_cfg.effective_judge_concurrency,
            "judge_concurrency_configured": self.exec_cfg.judge_concurrency,
            "subprocess_concurrency": self.exec_cfg.effective_subprocess_concurrency,
            "subprocess_concurrency_configured": self.exec_cfg.subprocess_concurrency,
            "per_provider_concurrency": dict(self.exec_cfg.per_provider_concurrency),
            "per_model_concurrency": dict(self.exec_cfg.per_model_concurrency),
            "requests_per_minute": self.exec_cfg.requests_per_minute,
            "effective_requests_per_minute": eff_rpm,
            "max_rps": eff_rps,
            "max_requests_per_second": eff_rps,
            "per_provider_rps": dict(self.exec_cfg.per_provider_rps),
            "adaptive_concurrency": self.exec_cfg.adaptive_concurrency,
            "adaptive_min_concurrency": min_c,
            "min_concurrency": min_c,
        }
        effective_limits = {
            "subject_concurrency": self.subject_sem.current_limit,
            "judge_concurrency": self.judge_sem.current_limit,
            "subprocess_concurrency": self.subprocess_sem.current_limit,
            "per_provider_concurrency": {
                k: v.current_limit for k, v in self.provider_sems.items()
            },
            "per_model_concurrency": {
                k: v.current_limit for k, v in self.model_sems.items()
            },
        }
        in_flight_dict = {
            "subject": self.subject_sem.in_flight,
            "judge": self.judge_sem.in_flight,
            "subprocess": self.subprocess_sem.in_flight,
            "total_llm": self.total_llm_in_flight,
            "by_provider": dict(self.provider_in_flight),
            "by_model": dict(self.model_in_flight),
        }
        in_flight_total = int(
            self.subject_sem.in_flight
            + self.judge_sem.in_flight
            + self.subprocess_sem.in_flight
        )
        peak_dict = {
            "subject": self.subject_sem.peak_in_flight,
            "judge": self.judge_sem.peak_in_flight,
            "subprocess": self.subprocess_sem.peak_in_flight,
            "total_llm": self.peak_total_llm_in_flight,
            "by_provider": dict(self.peak_provider_in_flight),
            "by_model": dict(self.peak_model_in_flight),
        }

        if status in ("completed", "cancelled", "failed", "interrupted"):
            stage_label = status
        else:
            stage_label = self.current_stage

        now_epoch = round(time.time(), 6)
        updated_at = _epoch_to_iso_utc(now_epoch)
        phase1_wall_s = round(s1_elapsed, 4) if self.stage1_start_ts is not None else 0.0
        phase2_wall_s = round(s2_elapsed, 4) if self.stage2_start_ts is not None else 0.0
        total_wall_s = round(elapsed, 4)
        phase1_started_at = _epoch_to_iso_utc(self.stage1_started_epoch)
        phase1_finished_at = _epoch_to_iso_utc(self.stage1_ended_epoch)
        barrier_passed_at = _epoch_to_iso_utc(self.barrier_passed_epoch)
        phase2_started_at = _epoch_to_iso_utc(self.stage2_started_epoch)
        phase2_finished_at = _epoch_to_iso_utc(self.stage2_ended_epoch)
        completed_units = int(self.responses_completed + self.judgments_completed)
        total_units = int(self.expected_responses + self.expected_judgments)

        return {
            "status": status,
            "phase": stage_label,
            "current_stage": stage_label,
            "percent": pct,
            "completed": completed_units,
            "total": total_units,
            "failed": int(self.failed_count),
            "in_flight_total": in_flight_total,
            "throughput_rps": items_per_s,
            "throttle_events_429": self.throttle_events_429,
            "phase1_started_at": phase1_started_at,
            "phase1_finished_at": phase1_finished_at,
            "phase1_wall_s": phase1_wall_s,
            "barrier_passed_at": barrier_passed_at,
            "barrier_passed_ts": self.barrier_passed_ts,
            "barrier_passed_epoch": self.barrier_passed_epoch,
            "barrier_verified": barrier_verified,
            "phase2_started_at": phase2_started_at,
            "phase2_finished_at": phase2_finished_at,
            "phase2_wall_s": phase2_wall_s,
            "total_wall_s": total_wall_s,
            "stage1_start_ts": self.stage1_start_ts,
            "stage1_end_ts": self.stage1_end_ts,
            "stage2_start_ts": self.stage2_start_ts,
            "stage2_end_ts": self.stage2_end_ts,
            "stage1_started_epoch": self.stage1_started_epoch,
            "stage1_ended_epoch": self.stage1_ended_epoch,
            "stage2_started_epoch": self.stage2_started_epoch,
            "stage2_ended_epoch": self.stage2_ended_epoch,
            "stage1_elapsed_s": phase1_wall_s,
            "stage2_elapsed_s": phase2_wall_s,
            "elapsed_s": total_wall_s,
            "eta_s": eta_s,
            "responses_completed": self.responses_completed,
            "responses_expected": self.expected_responses,
            "judgments_completed": self.judgments_completed,
            "judgments_expected": self.expected_judgments,
            "responses_per_sec": trials_per_s,
            "judgments_per_sec": judgments_per_s,
            "rate_limit_events": self.throttle_events_429,
            "recovery_events": self.recovery_events,
            "configured": configured_dict,
            "configured_limits": configured_dict,
            "effective_limits": effective_limits,
            "in_flight": in_flight_dict,
            "active_in_flight": in_flight_dict,
            "peak_in_flight": peak_dict,
            "provider_stats": provider_stats,
            "pools": {
                "subject": self.subject_sem.to_dict(),
                "judge": self.judge_sem.to_dict(),
                "subprocess": self.subprocess_sem.to_dict(),
                "by_provider": {k: v.to_dict() for k, v in self.provider_sems.items()},
                "by_model": {k: v.to_dict() for k, v in self.model_sems.items()},
            },
            "adaptive": {
                "enabled": self.exec_cfg.adaptive_concurrency,
                "min_concurrency": min_c,
                "throttle_events_429": self.throttle_events_429,
                "recovery_events": self.recovery_events,
            },
            "rate_limiting": {
                "requests_per_minute": self.exec_cfg.requests_per_minute,
                "effective_requests_per_minute": eff_rpm,
                "max_rps": eff_rps,
                "max_requests_per_second": eff_rps,
                "per_provider_rps": dict(self.exec_cfg.per_provider_rps),
                "total_waits": total_waits,
                "total_wait_s": round(total_wait_s, 4),
            },
            "throughput": {
                "requests_total": self.requests_total,
                "requests_succeeded": self.requests_succeeded,
                "responses_completed": self.responses_completed,
                "responses_expected": self.expected_responses,
                "judgments_completed": self.judgments_completed,
                "judgments_expected": self.expected_judgments,
                "trials_per_sec": trials_per_s,
                "judgments_per_sec": judgments_per_s,
                "items_per_sec": items_per_s,
                "eta_s": eta_s,
            },
            **(
                {"simulation_progress": sim_prog}
                if (sim_prog := self.build_simulation_progress_dict()) is not None
                else {}
            ),
            "updated_at": updated_at,
            "updated_epoch": round(now_epoch, 3),
        }

    def progress_snapshot(self, *, status: str = "running") -> dict[str, Any]:
        """Build a secret-free public progress.json payload directly from current state."""
        return self.build_progress_payload(self.snapshot(status=status))

    def phase_timings_snapshot(self, *, status: str = "running") -> dict[str, Any]:
        """Build a secret-free public phase_timings.json payload directly from current state."""
        return self.build_phase_timings_payload(self.snapshot(status=status))

    @staticmethod
    def build_progress_payload(snap: dict[str, Any]) -> dict[str, Any]:
        """Extract secret-free public progress.json payload from a telemetry snapshot."""
        out: dict[str, Any] = {
            "status": snap["status"],
            "phase": snap["phase"],
            "current_stage": snap["current_stage"],
            "percent": snap["percent"],
            "completed": snap["completed"],
            "total": snap["total"],
            "failed": snap["failed"],
            "in_flight_total": snap["in_flight_total"],
            "throughput_rps": snap["throughput_rps"],
            "throttle_events_429": snap["throttle_events_429"],
            "updated_at": snap["updated_at"],
            "barrier_verified": snap["barrier_verified"],
            "responses_completed": snap["responses_completed"],
            "responses_expected": snap["responses_expected"],
            "judgments_completed": snap["judgments_completed"],
            "judgments_expected": snap["judgments_expected"],
            "elapsed_s": snap["elapsed_s"],
            "stage1_elapsed_s": snap["stage1_elapsed_s"],
            "stage2_elapsed_s": snap["stage2_elapsed_s"],
            "eta_s": snap["eta_s"],
            "responses_per_sec": snap["responses_per_sec"],
            "judgments_per_sec": snap["judgments_per_sec"],
            "in_flight": snap["in_flight"],
            "active_in_flight": snap["active_in_flight"],
            "peak_in_flight": snap["peak_in_flight"],
            "configured_limits": snap["configured_limits"],
            "effective_limits": snap["effective_limits"],
            "rate_limit_events": snap["rate_limit_events"],
            "recovery_events": snap.get("recovery_events", 0),
            "provider_stats": snap["provider_stats"],
            "throughput": snap["throughput"],
            "updated_epoch": snap["updated_epoch"],
        }
        if snap.get("simulation_progress") is not None:
            out["simulation_progress"] = snap["simulation_progress"]
        return out

    @staticmethod
    def build_phase_timings_payload(snap: dict[str, Any]) -> dict[str, Any]:
        """Extract secret-free public phase_timings.json payload from a telemetry snapshot."""
        return {
            "status": snap["status"],
            "current_stage": snap["current_stage"],
            "phase1_started_at": snap["phase1_started_at"],
            "phase1_finished_at": snap["phase1_finished_at"],
            "phase1_wall_s": snap["phase1_wall_s"],
            "barrier_passed_at": snap["barrier_passed_at"],
            "barrier_verified": snap["barrier_verified"],
            "phase2_started_at": snap["phase2_started_at"],
            "phase2_finished_at": snap["phase2_finished_at"],
            "phase2_wall_s": snap["phase2_wall_s"],
            "total_wall_s": snap["total_wall_s"],
            "elapsed_s": snap["elapsed_s"],
            "stage1": {
                "start_ts": snap["stage1_start_ts"],
                "end_ts": snap["stage1_end_ts"],
                "started_epoch": snap.get("stage1_started_epoch"),
                "ended_epoch": snap.get("stage1_ended_epoch"),
                "started_at": snap["phase1_started_at"],
                "finished_at": snap["phase1_finished_at"],
                "elapsed_s": snap["stage1_elapsed_s"],
                "responses_completed": snap["responses_completed"],
                "responses_expected": snap["responses_expected"],
                "responses_per_sec": snap["responses_per_sec"],
            },
            "stage2": {
                "start_ts": snap["stage2_start_ts"],
                "end_ts": snap["stage2_end_ts"],
                "started_epoch": snap.get("stage2_started_epoch"),
                "ended_epoch": snap.get("stage2_ended_epoch"),
                "started_at": snap["phase2_started_at"],
                "finished_at": snap["phase2_finished_at"],
                "elapsed_s": snap["stage2_elapsed_s"],
                "judgments_completed": snap["judgments_completed"],
                "judgments_expected": snap["judgments_expected"],
                "judgments_per_sec": snap["judgments_per_sec"],
            },
            "stage1_start_ts": snap["stage1_start_ts"],
            "stage1_end_ts": snap["stage1_end_ts"],
            "stage1_started_epoch": snap.get("stage1_started_epoch"),
            "stage1_ended_epoch": snap.get("stage1_ended_epoch"),
            "stage1_elapsed_s": snap["stage1_elapsed_s"],
            "barrier_passed_ts": snap.get("barrier_passed_ts"),
            "barrier_passed_epoch": snap.get("barrier_passed_epoch"),
            "stage2_start_ts": snap["stage2_start_ts"],
            "stage2_end_ts": snap["stage2_end_ts"],
            "stage2_started_epoch": snap.get("stage2_started_epoch"),
            "stage2_ended_epoch": snap.get("stage2_ended_epoch"),
            "stage2_elapsed_s": snap["stage2_elapsed_s"],
            "responses_per_sec": snap["responses_per_sec"],
            "judgments_per_sec": snap["judgments_per_sec"],
            "throughput": snap["throughput"],
            "active_in_flight": snap["active_in_flight"],
            "peak_in_flight": snap["peak_in_flight"],
            "configured_limits": snap["configured_limits"],
            "effective_limits": snap["effective_limits"],
            "rate_limit_events": snap["rate_limit_events"],
            "recovery_events": snap.get("recovery_events", 0),
            "provider_stats": snap["provider_stats"],
            "updated_at": snap["updated_at"],
            "updated_epoch": snap["updated_epoch"],
        }

    def maybe_flush_telemetry(self, *, force: bool = False, status: str = "running") -> None:
        """Persist live telemetry atomically to progress.json, phase_timings.json, and .concurrency_telemetry.json."""
        has_any_path = (
            self.telemetry_path is not None
            or self.progress_path is not None
            or self.phase_timings_path is not None
        )
        if not has_any_path and self.progress_callback is None:
            return
        now = time.monotonic()
        if not force and (now - self._last_telemetry_flush) < 0.20:
            return
        self._last_telemetry_flush = now
        snap = self.snapshot(status=status)
        if self.telemetry_path is not None:
            try:
                atomic_write_json(self.telemetry_path, snap)
            except OSError:
                pass
        if self.progress_path is not None:
            try:
                atomic_write_json(self.progress_path, self.build_progress_payload(snap))
            except OSError:
                pass
        if self.phase_timings_path is not None and (
            force or not self.phase_timings_path.exists()
        ):
            try:
                atomic_write_json(
                    self.phase_timings_path, self.build_phase_timings_payload(snap)
                )
            except OSError:
                pass
        if self.progress_callback is not None:
            try:
                self.progress_callback(snap)
            except Exception:
                pass


def build_http_limits(max_concurrency: int) -> httpx.Limits:
    """Build tuned httpx connection-pool limits sized for the active concurrency ceiling."""
    eff = max(1, int(max_concurrency))
    max_conn = max(64, eff * 2)
    max_keepalive = max(32, eff)
    return httpx.Limits(
        max_connections=max_conn,
        max_keepalive_connections=max_keepalive,
    )


class HttpClientPool:
    """Shared async httpx client pool keyed by (provider, verify_ssl, timeout_s) for socket reuse."""

    def __init__(self, *, max_concurrency: int, verify_ssl: bool = True) -> None:
        self.max_concurrency = max(1, int(max_concurrency))
        self.verify_ssl = verify_ssl
        self._clients: dict[tuple[str, bool, float], httpx.AsyncClient] = {}

    def get_client(
        self,
        provider: str,
        *,
        timeout_s: float,
        ssl_context: Any,
    ) -> httpx.AsyncClient:
        key = (provider, bool(self.verify_ssl), round(float(timeout_s), 3))
        existing = self._clients.get(key)
        if existing is not None:
            return existing
        client = httpx.AsyncClient(
            timeout=timeout_s,
            verify=ssl_context,
            limits=build_http_limits(self.max_concurrency),
        )
        self._clients[key] = client
        return client

    async def aclose(self) -> None:
        for client in list(self._clients.values()):
            await client.aclose()
        self._clients.clear()


class ManagedProvider:
    """Concurrency-governed proxy around any BaseProvider enforcing pools, RPS, and 429 AIMD."""

    def __init__(
        self,
        inner: BaseProvider,
        *,
        controller: ConcurrencyController,
        role: str,
        spec: ModelSpec,
    ) -> None:
        self._inner = inner
        self._controller = controller
        self._role = role
        self.spec = spec

    @property
    def uses_http_hooks(self) -> bool:
        return bool(getattr(self._inner, "_supports_concurrency_hooks", False))

    def _make_hooks(self) -> RequestConcurrencyHooks:
        async def _before_attempt() -> None:
            await self._controller.wait_for_rps(self.spec.provider)

        def _on_status(status_code: int) -> None:
            if status_code == 429:
                self._controller.record_throttle(self._role, self.spec)
            elif status_code == 200:
                self._controller.record_success(self._role, self.spec)

        return RequestConcurrencyHooks(
            before_attempt=_before_attempt,
            on_http_status=_on_status,
        )

    async def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> GenerationResult:
        async with self._controller.llm_slot(self._role, self.spec):
            if self.uses_http_hooks:
                token = ACTIVE_REQUEST_HOOKS.set(self._make_hooks())
                try:
                    res = await self._inner.generate(
                        system,
                        user,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        context=context,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    self._controller.record_model_api_call(self.spec.model, succeeded=False)
                    raise
                finally:
                    ACTIVE_REQUEST_HOOKS.reset(token)
                self._controller.record_model_api_call(self.spec.model, succeeded=True)
                return res

            await self._controller.wait_for_rps(self.spec.provider)
            try:
                res = await self._inner.generate(
                    system,
                    user,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    context=context,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._controller.record_model_api_call(self.spec.model, succeeded=False)
                if "429" in str(exc):
                    self._controller.record_throttle(self._role, self.spec)
                raise
            self._controller.record_model_api_call(self.spec.model, succeeded=True)
            self._controller.record_success(self._role, self.spec)
            return res

    async def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        system_prompt: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> ToolTurnResponse:
        async with self._controller.llm_slot(self._role, self.spec):
            if self.uses_http_hooks:
                token = ACTIVE_REQUEST_HOOKS.set(self._make_hooks())
                try:
                    res = await self._inner.generate_with_tools(
                        messages,
                        tools,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        **kwargs,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    self._controller.record_model_api_call(self.spec.model, succeeded=False)
                    raise
                finally:
                    ACTIVE_REQUEST_HOOKS.reset(token)
                self._controller.record_model_api_call(self.spec.model, succeeded=True)
                return res

            await self._controller.wait_for_rps(self.spec.provider)
            try:
                res = await self._inner.generate_with_tools(
                    messages,
                    tools,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._controller.record_model_api_call(self.spec.model, succeeded=False)
                if "429" in str(exc):
                    self._controller.record_throttle(self._role, self.spec)
                raise
            self._controller.record_model_api_call(self.spec.model, succeeded=True)
            self._controller.record_success(self._role, self.spec)
            return res

    async def aclose(self) -> None:
        await self._inner.aclose()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

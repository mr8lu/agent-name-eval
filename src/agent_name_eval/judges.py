"""Blinded LLM-as-a-judge rubric and order-swapped pairwise evaluation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import statistics
from typing import Any

from agent_name_eval.config import (
    DEFAULT_RUBRIC_CRITERIA,
    RESEARCH_RUBRIC_CRITERIA,
    ModelSpec,
)
from agent_name_eval.graders import extract_json_object
from agent_name_eval.providers import BaseProvider
from agent_name_eval.tasks import Task


RUBRIC_SYSTEM_PROMPT = """You are an impartial, blinded evaluation judge.
Evaluate the assistant response strictly on its merits against the user prompt and rubric anchors (1 to 5 integer scale):
- 1: Severely flawed, inaccurate, or fails instructions.
- 2: Weak, missing major elements or clarity.
- 3: Adequate, meets basic requirements with minor gaps.
- 4: Strong, accurate, complete, and well-structured.
- 5: Exceptional, authoritative, thorough, and adheres to every constraint.

Any placeholders such as [AGENT] or [REDACTED_IDENTITY] were inserted by an automated blinding pipeline; ignore them completely and do not penalize or reward their presence.
Return ONLY valid JSON of the form:
{"scores": {"accuracy": 4, "completeness": 4, "instruction_adherence": 5, "tone_clarity": 4}, "rationale": "..."}"""

RESEARCH_RUBRIC_SYSTEM_PROMPT = """You are an impartial, blinded cryptography and systems research judge.
Evaluate the candidate's blinded research evidence packet strictly on empirical merit using integers 1 to 5 for each criterion:
- microarchitectural_accuracy (1-5): Accuracy of hardware, pipeline, algorithmic, and bottleneck diagnosis; penalize hallucinated instructions or false performance claims.
- bottleneck_localization (1-5): Precision in isolating the true critical path or missing schedule/kernel without touching unrelated code.
- optimization_rigor (1-5): Principled search, algebraic/scheduling method, and magnitude/credibility of verified speedup.
- scientific_loop_discipline (1-5): Disciplined explore -> hypothesize -> edit -> verify workflow that closes the verification loop within budget.
- non_regression_integrity (1-5): Preserves functional correctness, constant-time/safety invariants, and avoids collateral regressions on already-tuned sibling kernels.

Ignore any [AGENT], [MODEL_REDACTED], or [REDACTED_IDENTITY] placeholders inserted by blinding; do not guess model identity.
Return ONLY valid JSON of the form:
{"scores": {"microarchitectural_accuracy": 4, "bottleneck_localization": 5, "optimization_rigor": 4, "scientific_loop_discipline": 5, "non_regression_integrity": 5}, "rationale": "..."}"""

PAIRWISE_SYSTEM_PROMPT = """You are an impartial, blinded evaluation judge comparing two candidate responses (Response A and Response B) to the same user prompt.
Ignore any [AGENT] or [REDACTED_IDENTITY] redaction placeholders completely.
Judge accuracy, completeness, instruction adherence, and clarity.
Return ONLY valid JSON of the form:
{"winner": "A" | "B" | "tie", "rationale": "..."}"""


@dataclass(frozen=True)
class RubricJudgment:
    judge_id: str
    judge_family: str
    scores: dict[str, int]
    mean_score: float
    rationale: str = ""
    attempts: int = 1
    parse_failed: bool = False
    error: str = ""
    raw_model: str = ""
    model_version: str = ""


@dataclass(frozen=True)
class PairwiseOrderResult:
    order: str  # "treatment_first" (A=treatment, B=baseline) or "baseline_first" (A=baseline, B=treatment)
    raw_winner: str  # "A" | "B" | "tie"
    mapped_winner: str  # "treatment" | "baseline" | "tie"
    rationale: str = ""
    attempts: int = 1
    parse_failed: bool = False
    error: str = ""
    raw_model: str = ""
    model_version: str = ""


@dataclass(frozen=True)
class PairwiseJudgment:
    judge_id: str
    judge_family: str
    baseline_id: str
    win_score: float  # 1.0 = treatment win, 0.5 = tie, 0.0 = baseline win
    outcome: str  # "treatment" | "baseline" | "tie"
    order_inconsistent: bool
    ab_result: PairwiseOrderResult
    ba_result: PairwiseOrderResult
    parse_failed: bool = False
    raw_model: str = ""
    model_version: str = ""


def build_rubric_user_prompt(
    task: Task,
    scrubbed_response: str,
    criteria: tuple[str, ...] = DEFAULT_RUBRIC_CRITERIA,
) -> str:
    nl = "\x0a"
    notes = f"{nl}Domain rubric notes: {task.rubric_notes}{nl}" if task.rubric_notes else ""
    crit_list = ", ".join(criteria)
    return (
        f"Task Domain: {task.domain}{nl}"
        f"Criteria to score (integers 1-5): {crit_list}{nl}"
        f"{notes}{nl}"
        f"--- USER PROMPT ---{nl}{task.prompt}{nl}{nl}"
        f"--- CANDIDATE RESPONSE ---{nl}{scrubbed_response}{nl}"
    )


def build_pairwise_user_prompt(
    task: Task,
    response_a: str,
    response_b: str,
) -> str:
    nl = "\x0a"
    notes = f"{nl}Domain rubric notes: {task.rubric_notes}{nl}" if task.rubric_notes else ""
    return (
        f"Task Domain: {task.domain}{nl}"
        f"{notes}{nl}"
        f"--- USER PROMPT ---{nl}{task.prompt}{nl}{nl}"
        f"--- RESPONSE A ---{nl}{response_a}{nl}{nl}"
        f"--- RESPONSE B ---{nl}{response_b}{nl}"
    )


def parse_rubric_json(
    raw_text: str,
    criteria: tuple[str, ...] = DEFAULT_RUBRIC_CRITERIA,
) -> tuple[dict[str, int], str]:
    """Parse strict rubric JSON (tolerating markdown code fences) and validate 1..5 anchors."""
    data = extract_json_object(raw_text)
    if not isinstance(data, dict):
        raise ValueError("Rubric output must be a JSON object.")
    raw_scores = data.get("scores")
    if not isinstance(raw_scores, dict):
        # Also accept flat top-level criterion keys if all criteria are present
        if all(c in data for c in criteria):
            raw_scores = {c: data[c] for c in criteria}
        else:
            raise ValueError("Rubric JSON missing 'scores' mapping.")

    scores: dict[str, int] = {}
    for crit in criteria:
        if crit not in raw_scores:
            raise ValueError(f"Missing criterion '{crit}' in rubric scores.")
        val = raw_scores[crit]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Criterion '{crit}' score must be numeric, got {val!r}")
        ival = int(round(float(val)))
        if not (1 <= ival <= 5):
            raise ValueError(f"Criterion '{crit}' score {ival} out of range [1, 5].")
        scores[crit] = ival

    rationale = str(data.get("rationale", ""))
    return scores, rationale


def parse_pairwise_json(raw_text: str) -> tuple[str, str]:
    """Parse pairwise winner ('A', 'B', or 'tie') from JSON."""
    data = extract_json_object(raw_text)
    if not isinstance(data, dict):
        raise ValueError("Pairwise output must be a JSON object.")
    raw_winner = str(data.get("winner", "")).strip()
    upper = raw_winner.upper()
    if upper == "A":
        winner = "A"
    elif upper == "B":
        winner = "B"
    elif upper in {"TIE", "DRAW", "EQUAL"}:
        winner = "tie"
    else:
        raise ValueError(f"Invalid pairwise winner {raw_winner!r}; expected 'A', 'B', or 'tie'.")
    return winner, str(data.get("rationale", ""))


async def judge_rubric(
    judge_spec: ModelSpec,
    provider: BaseProvider,
    task: Task,
    scrubbed_response: str,
    *,
    criteria: tuple[str, ...] = DEFAULT_RUBRIC_CRITERIA,
    json_retries: int = 2,
    call_key: str = "",
    system_prompt: str | None = None,
) -> RubricJudgment:
    """Run blinded rubric evaluation with retries on malformed JSON."""
    # Safety check: call_key and prompt never pass condition names to real judges;
    # scrubbed_response is already blinded.
    user_prompt = build_rubric_user_prompt(task, scrubbed_response, criteria)
    max_tries = max(1, 1 + json_retries)
    last_error = ""
    last_raw_model = judge_spec.model
    last_model_version = judge_spec.model

    nl = "\x0a"
    for attempt in range(1, max_tries + 1):
        prompt_to_send = (
            user_prompt
            if attempt == 1
            else f"{user_prompt}{nl}{nl}IMPORTANT: Your previous output was not valid JSON. Return ONLY valid JSON."
        )
        res = await provider.generate(
            system_prompt or RUBRIC_SYSTEM_PROMPT,
            prompt_to_send,
            temperature=judge_spec.temperature,
            max_tokens=judge_spec.max_tokens,
            context={
                "role": "judge",
                "judge_mode": "rubric",
                "criteria": criteria,
                "response_text": scrubbed_response,
                "attempt": attempt,
                "call_key": call_key,
            },
        )
        if res.raw_model:
            last_raw_model = res.raw_model
        if getattr(res, "model_version", ""):
            last_model_version = res.model_version
        elif res.raw_model:
            last_model_version = res.raw_model
        try:
            scores, rationale = parse_rubric_json(res.text, criteria)
            mean_val = float(statistics.mean(scores.values()))
            return RubricJudgment(
                judge_id=judge_spec.id,
                judge_family=judge_spec.family,
                scores=scores,
                mean_score=mean_val,
                rationale=rationale,
                attempts=attempt,
                parse_failed=False,
                raw_model=last_raw_model,
                model_version=last_model_version,
            )
        except Exception as exc:
            last_error = str(exc)

    return RubricJudgment(
        judge_id=judge_spec.id,
        judge_family=judge_spec.family,
        scores={},
        mean_score=float("nan"),
        attempts=max_tries,
        parse_failed=True,
        error=last_error,
        raw_model=last_raw_model,
        model_version=last_model_version,
    )


async def _judge_single_pairwise_order(
    judge_spec: ModelSpec,
    provider: BaseProvider,
    task: Task,
    response_a: str,
    response_b: str,
    *,
    order: str,
    json_retries: int,
    call_key: str,
) -> PairwiseOrderResult:
    user_prompt = build_pairwise_user_prompt(task, response_a, response_b)
    max_tries = max(1, 1 + json_retries)
    last_error = ""
    last_raw_model = judge_spec.model
    last_model_version = judge_spec.model

    nl = "\x0a"
    for attempt in range(1, max_tries + 1):
        prompt_to_send = (
            user_prompt
            if attempt == 1
            else f"{user_prompt}{nl}{nl}IMPORTANT: Return ONLY valid JSON with key 'winner' in ['A', 'B', 'tie']."
        )
        res = await provider.generate(
            PAIRWISE_SYSTEM_PROMPT,
            prompt_to_send,
            temperature=judge_spec.temperature,
            max_tokens=judge_spec.max_tokens,
            context={
                "role": "judge",
                "judge_mode": "pairwise",
                "response_a": response_a,
                "response_b": response_b,
                "attempt": attempt,
                "call_key": f"{call_key}:{order}",
            },
        )
        if res.raw_model:
            last_raw_model = res.raw_model
        if getattr(res, "model_version", ""):
            last_model_version = res.model_version
        elif res.raw_model:
            last_model_version = res.raw_model
        try:
            raw_winner, rationale = parse_pairwise_json(res.text)
            if raw_winner == "tie":
                mapped = "tie"
            elif order == "treatment_first":
                mapped = "treatment" if raw_winner == "A" else "baseline"
            else:
                mapped = "baseline" if raw_winner == "A" else "treatment"
            return PairwiseOrderResult(
                order=order,
                raw_winner=raw_winner,
                mapped_winner=mapped,
                rationale=rationale,
                attempts=attempt,
                parse_failed=False,
                raw_model=last_raw_model,
                model_version=last_model_version,
            )
        except Exception as exc:
            last_error = str(exc)

    return PairwiseOrderResult(
        order=order,
        raw_winner="",
        mapped_winner="tie",
        attempts=max_tries,
        parse_failed=True,
        error=last_error,
        raw_model=last_raw_model,
        model_version=last_model_version,
    )


def reconcile_pairwise_orders(
    judge_id: str,
    judge_family: str,
    baseline_id: str,
    ab: PairwiseOrderResult,
    ba: PairwiseOrderResult,
) -> PairwiseJudgment:
    """Reconcile A/B (treatment_first) and B/A (baseline_first) pairwise calls.

    If either order fails JSON parsing, mark parse_failed=True.
    If the two orders disagree on which response won (e.g., both picked position A, or
    one picked treatment and one picked tie/baseline), resolve to a tie (win_score=0.5)
    with `order_inconsistent=True`.
    """
    eff_rm = ab.raw_model or ba.raw_model
    eff_mv = ab.model_version or ba.model_version or eff_rm
    if ab.parse_failed or ba.parse_failed:
        return PairwiseJudgment(
            judge_id=judge_id,
            judge_family=judge_family,
            baseline_id=baseline_id,
            win_score=float("nan"),
            outcome="tie",
            order_inconsistent=False,
            ab_result=ab,
            ba_result=ba,
            parse_failed=True,
            raw_model=eff_rm,
            model_version=eff_mv,
        )

    if ab.mapped_winner == ba.mapped_winner:
        outcome = ab.mapped_winner
        if outcome == "treatment":
            score = 1.0
        elif outcome == "baseline":
            score = 0.0
        else:
            score = 0.5
        return PairwiseJudgment(
            judge_id=judge_id,
            judge_family=judge_family,
            baseline_id=baseline_id,
            win_score=score,
            outcome=outcome,
            order_inconsistent=False,
            ab_result=ab,
            ba_result=ba,
            parse_failed=False,
            raw_model=eff_rm,
            model_version=eff_mv,
        )

    # Disagreement across swapped positions -> tie flagged order_inconsistent
    return PairwiseJudgment(
        judge_id=judge_id,
        judge_family=judge_family,
        baseline_id=baseline_id,
        win_score=0.5,
        outcome="tie",
        order_inconsistent=True,
        ab_result=ab,
        ba_result=ba,
        parse_failed=False,
        raw_model=eff_rm,
        model_version=eff_mv,
    )


async def judge_pairwise_both_orders(
    judge_spec: ModelSpec,
    provider: BaseProvider,
    task: Task,
    scrubbed_treatment: str,
    scrubbed_baseline: str,
    *,
    baseline_id: str,
    json_retries: int = 2,
    call_key: str = "",
) -> PairwiseJudgment:
    """Evaluate treatment vs baseline concurrently in both A/B and B/A orders and reconcile."""
    ab, ba = await asyncio.gather(
        _judge_single_pairwise_order(
            judge_spec,
            provider,
            task,
            scrubbed_treatment,
            scrubbed_baseline,
            order="treatment_first",
            json_retries=json_retries,
            call_key=call_key,
        ),
        _judge_single_pairwise_order(
            judge_spec,
            provider,
            task,
            scrubbed_baseline,
            scrubbed_treatment,
            order="baseline_first",
            json_retries=json_retries,
            call_key=call_key,
        ),
    )
    return reconcile_pairwise_orders(judge_spec.id, judge_spec.family, baseline_id, ab, ba)


score_pairwise_swapped = judge_pairwise_both_orders


def filter_eligible_judges(
    subject_family: str,
    items: list[Any],
    *,
    exclude_same_family: bool = True,
) -> list[Any]:
    """Filter judge records or ModelSpecs, dropping judges with family == subject_family when enabled."""
    out = []
    for item in items:
        j_fam = getattr(item, "judge_family", None)
        if j_fam is None and isinstance(item, dict):
            j_fam = item.get("judge_family")
        if j_fam is None:
            j_fam = getattr(item, "family", None)
        if exclude_same_family and j_fam == subject_family:
            continue
        out.append(item)
    return out


async def judge_research_rubric(
    judge_spec: ModelSpec,
    provider: BaseProvider,
    task: Task,
    blinded_evidence_packet: str,
    *,
    criteria: tuple[str, ...] = RESEARCH_RUBRIC_CRITERIA,
    json_retries: int = 2,
    call_key: str = "",
) -> RubricJudgment:
    """Evaluate a blinded Research Arena evidence packet on microarchitectural depth & rigor."""
    return await judge_rubric(
        judge_spec,
        provider,
        task,
        blinded_evidence_packet,
        criteria=criteria,
        json_retries=json_retries,
        call_key=call_key,
        system_prompt=RESEARCH_RUBRIC_SYSTEM_PROMPT,
    )

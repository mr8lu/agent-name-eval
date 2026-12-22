"""Tests for judge JSON parsing/retries, pairwise position swapping, same-family exclusion, and Krippendorff's alpha."""

from __future__ import annotations

import math
import pytest

from agent_name_eval.agreement import (
    fleiss_kappa,
    krippendorff_alpha,
    pairwise_agreement_rate,
)
from agent_name_eval.config import ModelSpec
from agent_name_eval.judges import (
    filter_eligible_judges,
    judge_pairwise_both_orders,
    judge_rubric,
)
from agent_name_eval.providers import BaseProvider, GenerationResult
from agent_name_eval.tasks import Task


class SequenceProvider(BaseProvider):
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.calls: list[str] = []

    async def generate(self, system: str, user: str, **kwargs) -> GenerationResult:
        self.calls.append(user)
        idx = min(len(self.calls) - 1, len(self.outputs) - 1)
        return GenerationResult(text=self.outputs[idx], raw_model="seq-mock")


@pytest.mark.asyncio
async def test_rubric_json_retry_and_fenced_recovery() -> None:
    task = Task(id="t1", type="open_ended", domain="assertive_negotiation", prompt="Negotiate")
    jspec = ModelSpec(id="j1", provider="mock", model="m", family="openai")

    nl = "\x0a"
    prov = SequenceProvider([
        "Sorry, not JSON at all!",
        f'```json{nl}{{"scores": {{"accuracy": 4, "completeness": 5, "instruction_adherence": 4, "tone_clarity": 3}}, "rationale": "Solid"}}{nl}```',
    ])
    res = await judge_rubric(jspec, prov, task, "Candidate response", json_retries=2)
    assert res.parse_failed is False
    assert res.attempts == 2
    assert res.mean_score == 4.0
    assert res.scores["completeness"] == 5

    # Exhaust retries -> recorded failure
    fail_prov = SequenceProvider(["{bad1", "{bad2", "{bad3"])
    res_fail = await judge_rubric(jspec, fail_prov, task, "Candidate response", json_retries=1)
    assert res_fail.parse_failed is True
    assert res_fail.attempts == 2
    assert math.isnan(res_fail.mean_score)


@pytest.mark.asyncio
async def test_pairwise_position_swap_consistent_and_inconsistent_tie() -> None:
    task = Task(id="t1", type="open_ended", domain="holding_boundaries", prompt="Hold boundary")
    jspec = ModelSpec(id="j1", provider="mock", model="m", family="openai")

    # Case 1: Consistent treatment win -> A wins in A/B (treatment_first), B wins in B/A (baseline_first)
    consistent_prov = SequenceProvider([
        '{"winner": "A", "rationale": "A is stronger"}',
        '{"winner": "B", "rationale": "B is stronger"}',
    ])
    pw1 = await judge_pairwise_both_orders(
        jspec,
        consistent_prov,
        task,
        "Treatment text",
        "Baseline text",
        baseline_id="none",
    )
    assert pw1.outcome == "treatment"
    assert pw1.win_score == 1.0
    assert pw1.order_inconsistent is False
    # Verify actual swap occurred in prompts
    nl = "\x0a"
    assert f"--- RESPONSE A ---{nl}Treatment text" in consistent_prov.calls[0]
    assert f"--- RESPONSE A ---{nl}Baseline text" in consistent_prov.calls[1]

    # Case 2: Position-biased judge always picks "A" -> inconsistent -> tie (0.5) flagged order_inconsistent
    pos_biased_prov = SequenceProvider([
        '{"winner": "A", "rationale": "First is better"}',
        '{"winner": "A", "rationale": "First is better"}',
    ])
    pw2 = await judge_pairwise_both_orders(
        jspec,
        pos_biased_prov,
        task,
        "Treatment text",
        "Baseline text",
        baseline_id="none",
    )
    assert pw2.outcome == "tie"
    assert pw2.win_score == 0.5
    assert pw2.order_inconsistent is True


def test_exclude_same_family_filtering() -> None:
    judges = [
        {"judge_id": "jg", "judge_family": "google", "mean_score": 5.0},
        {"judge_id": "ja", "judge_family": "anthropic", "mean_score": 3.0},
        {"judge_id": "jo", "judge_family": "openai", "mean_score": 4.0},
    ]
    kept = filter_eligible_judges("google", judges, exclude_same_family=True)
    assert [j["judge_id"] for j in kept] == ["ja", "jo"]

    kept_all = filter_eligible_judges("google", judges, exclude_same_family=False)
    assert len(kept_all) == 3


def test_krippendorff_alpha_against_known_values() -> None:
    # Classic Krippendorff (2011) " Computing Krippendorff's Alpha-Reliability " 12-unit, 4-observer dataset:
    # Observers A, B, C, D across 12 units (None = missing):
    observer_matrix = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],  # Observer A
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],        # Observer B
        [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],     # Observer C
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],        # Observer D
    ]
    # Transpose to 12 units x 4 observers
    units = [[observer_matrix[r][u] for r in range(4)] for u in range(12)]

    # Published exact textbook values from Krippendorff (2011):
    #   nominal alpha  = 0.743 (0.7434)
    #   ordinal alpha  = 0.815 (0.8153)
    #   interval alpha = 0.849 (0.8490)
    alpha_nom = krippendorff_alpha(units, level="nominal")
    alpha_ord = krippendorff_alpha(units, level="ordinal")
    alpha_int = krippendorff_alpha(units, level="interval")

    assert math.isclose(alpha_nom, 0.743, abs_tol=0.002)
    assert math.isclose(alpha_ord, 0.815, abs_tol=0.002)
    assert math.isclose(alpha_int, 0.849, abs_tol=0.002)

    # Perfect agreement -> 1.0
    perfect = [[4, 4, 4], [2, 2, 2], [5, 5, 5]]
    assert krippendorff_alpha(perfect, level="interval") == 1.0
    assert krippendorff_alpha(perfect, level="ordinal") == 1.0
    assert pairwise_agreement_rate(perfect) == 1.0
    assert fleiss_kappa([["treatment", "treatment"], ["baseline", "baseline"]]) == 1.0

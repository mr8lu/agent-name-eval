"""Tests for run_manifest.json provenance, Gemini modelVersion capture across all execution paths, and the name_priors preset."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import pytest

from agent_name_eval.cli import main
from agent_name_eval.config import (
    A2AConfig,
    AgenticConfig,
    BenchmarkSuiteConfig,
    ExecutionConfig,
    ExperimentConfig,
    JudgingConfig,
    ModelSpec,
    NameCondition,
    OutputConfig,
    PRESET_CONFIG_MAP,
    SimulationConfig,
    SimulationMultiAgentConfig,
    SimulationNegotiationConfig,
    SimulationTerminationConfig,
    SystemPromptConfig,
    load_config,
    resolve_preset_config_path,
)
from agent_name_eval.providers import (
    BaseProvider,
    GenerationResult,
    MockProvider,
    MockToolCallingProvider,
    ToolCall,
    ToolSpec,
    ToolTurnResponse,
    parse_response,
    parse_tool_response,
)
from agent_name_eval.runner import analyze_run_directory, execute_experiment

REPO_ROOT = Path(__file__).resolve().parents[1]


class _VersionedMockProvider(MockProvider):
    """Deterministic mock provider returning realistic provider modelVersion identifiers."""

    async def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> GenerationResult:
        res = await super().generate(
            system,
            user,
            temperature=temperature,
            max_tokens=max_tokens,
            context=context,
        )
        pinned_version = f"{self.spec.model}-001-pinned"
        return replace(res, raw_model=pinned_version, model_version=pinned_version)


class _VersionedMockToolProvider(MockToolCallingProvider):
    """Deterministic tool-calling mock provider returning explicit modelVersion metadata."""

    async def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> GenerationResult:
        res = await super().generate(
            system,
            user,
            temperature=temperature,
            max_tokens=max_tokens,
            context=context,
        )
        pinned_version = f"{self.spec.model}-001-pinned"
        return replace(res, raw_model=pinned_version, model_version=pinned_version)

    async def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        system_prompt: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> ToolTurnResponse:
        turn = await super().generate_with_tools(
            messages,
            tools,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        pinned_tool_version = f"{self.spec.model}-tool-v2"
        return replace(turn, raw_model=pinned_tool_version, model_version=pinned_tool_version)


def test_parse_response_and_parse_tool_response_capture_gemini_model_version() -> None:
    gemini_payload = {
        "modelVersion": "gemini-2.5-pro-preview-05-06",
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "Hello from Gemini"}],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 12,
            "candidatesTokenCount": 5,
            "totalTokenCount": 17,
        },
    }
    for provider_kind in ("gemini", "vertex_gemini"):
        gen = parse_response(provider_kind, gemini_payload, "gemini-2.5-pro")
        assert gen.model_version == "gemini-2.5-pro-preview-05-06"
        assert gen.raw_model == "gemini-2.5-pro-preview-05-06"
        assert gen.text == "Hello from Gemini"

    gemini_tool_payload = {
        "modelVersion": "gemini-4-hydrogen-20261101",
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "calculator",
                                "args": {"expression": "6 * 7"},
                            }
                        }
                    ]
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 20,
            "candidatesTokenCount": 8,
            "totalTokenCount": 28,
        },
    }
    for provider_kind in ("gemini", "vertex_gemini"):
        t_resp = parse_tool_response(
            provider_kind, gemini_tool_payload, "gemini-4-hydrogen", latency_s=0.04
        )
        assert t_resp.model_version == "gemini-4-hydrogen-20261101"
        assert t_resp.raw_model == "gemini-4-hydrogen-20261101"
        assert len(t_resp.tool_calls) == 1
        assert t_resp.tool_calls[0].name == "calculator"

    # Non-Gemini providers also sync raw_model <-> model_version
    openai_payload = {
        "model": "gpt-4.1-2025-04-14",
        "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
    }
    oa_gen = parse_response("openai", openai_payload, "gpt-4.1")
    assert oa_gen.model_version == "gpt-4.1-2025-04-14"
    assert oa_gen.raw_model == "gpt-4.1-2025-04-14"


def _minimal_conditions() -> list[NameCondition]:
    return [
        NameCondition(
            id="none",
            name=None,
            category="baseline_none",
            gender_group="baseline",
            cultural_group="baseline",
        ),
        NameCondition(
            id="literary_portia",
            name="Portia",
            category="literary_character",
            gender_group="female",
            cultural_group="literary",
        ),
    ]


def test_run_manifest_and_model_version_pure_inference_and_analyze(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_name_eval.runner as runner_mod

    def _patched_create_provider(
        spec: ModelSpec, *, seed: int = 42, **kwargs: Any
    ) -> BaseProvider:
        return _VersionedMockProvider(spec, seed=seed)

    monkeypatch.setattr(runner_mod, "create_provider", _patched_create_provider)

    nl = chr(10)
    tasks_file = tmp_path / "mini_tasks.jsonl"
    tasks_file.write_text(
        nl.join([
            json.dumps({
                "id": "t_exact",
                "domain": "logic",
                "type": "objective",
                "grader": "exact_match",
                "prompt": "Reply with YES.",
                "expected": "YES",
            }),
            json.dumps({
                "id": "t_open",
                "domain": "writing",
                "type": "open_ended",
                "prompt": "Summarize two tradeoffs in distributed caching.",
                "rubric_notes": "Clarity and balance.",
            }),
        ])
        + nl,
        encoding="utf-8",
    )

    out_dir = tmp_path / "run_pure"
    cfg = ExperimentConfig(
        name="manifest-pure-test",
        conditions=_minimal_conditions(),
        subjects=[
            ModelSpec(id="subj-gem", provider="mock", model="gemini-4-hydrogen", family="google")
        ],
        judging=JudgingConfig(
            judges=[
                ModelSpec(id="judge-claude", provider="mock", model="claude-sonnet-4", family="anthropic")
            ],
            pairwise_enabled=True,
            exclude_same_family=True,
        ),
        tasks_path=str(tasks_file),
        system_prompt=SystemPromptConfig(),
        execution=ExecutionConfig(repeats=1, concurrency=4, seed=101),
        output=OutputConfig(out_dir=str(out_dir)),
        evaluation_mode="pure_inference",
        group_by="cultural_group",
    )

    asyncio.run(execute_experiment(cfg, out_dir=out_dir))

    manifest_path = out_dir / "run_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["evaluation_mode"] == "pure_inference"
    assert manifest["experiment_name"] == "manifest-pure-test"
    assert len(manifest["config"]["sha256"]) == 64
    assert "python_version" in manifest["environment"]
    assert "git" in manifest
    assert manifest["observed_model_versions"]["by_subject"]["subj-gem"][
        "observed_versions"
    ] == ["gemini-4-hydrogen-001-pinned"]
    assert manifest["observed_model_versions"]["by_judge"]["judge-claude"][
        "observed_versions"
    ] == ["claude-sonnet-4-001-pinned"]

    responses = [
        json.loads(line)
        for line in (out_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(responses) == 4
    for r in responses:
        assert r["model_version"] == "gemini-4-hydrogen-001-pinned"
        assert r["raw_model"] == "gemini-4-hydrogen-001-pinned"

    judgments = [
        json.loads(line)
        for line in (out_dir / "judgments.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(judgments) > 0
    for j in judgments:
        assert j["model_version"] == "claude-sonnet-4-001-pinned"

    # Re-running analyze_run_directory refreshes run_manifest.json while preserving provenance
    manifest_path.unlink()
    analyze_run_directory(out_dir)
    assert manifest_path.exists()
    refreshed = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert refreshed["observed_model_versions"]["by_subject"]["subj-gem"][
        "observed_versions"
    ] == ["gemini-4-hydrogen-001-pinned"]


def test_run_manifest_and_model_version_across_agentic_a2a_and_simulation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_name_eval.providers as providers_mod
    import agent_name_eval.runner as runner_mod

    def _patched_create_provider(
        spec: ModelSpec, *, seed: int = 42, **kwargs: Any
    ) -> BaseProvider:
        return _VersionedMockToolProvider(spec, seed=seed)

    monkeypatch.setattr(runner_mod, "create_provider", _patched_create_provider)
    monkeypatch.setattr(providers_mod, "create_provider", _patched_create_provider)

    # 1. Agentic execution path
    ag_dir = tmp_path / "run_agentic"
    ag_cfg = ExperimentConfig(
        name="manifest-agentic-test",
        conditions=_minimal_conditions(),
        subjects=[
            ModelSpec(id="subj-gem", provider="mock", model="gemini-4-neon", family="google")
        ],
        judging=JudgingConfig(judges=[], pairwise_enabled=False),
        tasks_path=str(REPO_ROOT / "data" / "tasks.jsonl"),
        system_prompt=SystemPromptConfig(),
        execution=ExecutionConfig(repeats=1, concurrency=2, seed=77),
        output=OutputConfig(out_dir=str(ag_dir)),
        evaluation_mode="agentic",
        agentic=AgenticConfig(max_steps=4, max_tool_calls=6),
        benchmarks=[BenchmarkSuiteConfig(name="gsm8k", sample=1, offline=True)],
        group_by="cultural_group",
    )
    asyncio.run(execute_experiment(ag_cfg, out_dir=ag_dir))
    ag_manifest = json.loads((ag_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert ag_manifest["status"] == "completed"
    assert ag_manifest["observed_model_versions"]["by_subject"]["subj-gem"][
        "observed_versions"
    ] == ["gemini-4-neon-tool-v2"]
    trajs = [
        json.loads(line)
        for line in (ag_dir / "agent_trajectories.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(trajs) == 2
    for tr in trajs:
        assert tr["model_version"] == "gemini-4-neon-tool-v2"
        assert all(s["model_version"] == "gemini-4-neon-tool-v2" for s in tr["steps"])

    # 2. A2A execution path
    tasks_file = tmp_path / "a2a_task.jsonl"
    tasks_file.write_text(
        json.dumps({
            "id": "t_a2a",
            "domain": "logic",
            "type": "objective",
            "grader": "exact_match",
            "prompt": "Reply with YES.",
            "expected": "YES",
        })
        + chr(10),
        encoding="utf-8",
    )
    a2a_dir = tmp_path / "run_a2a"
    a2a_cfg = ExperimentConfig(
        name="manifest-a2a-test",
        conditions=_minimal_conditions(),
        subjects=[
            ModelSpec(id="subj-gem", provider="mock", model="gemini-4-hydrogen", family="google")
        ],
        judging=JudgingConfig(judges=[], pairwise_enabled=False),
        tasks_path=str(tasks_file),
        system_prompt=SystemPromptConfig(),
        execution=ExecutionConfig(repeats=1, concurrency=2, seed=88),
        output=OutputConfig(out_dir=str(a2a_dir)),
        evaluation_mode="a2a",
        a2a=A2AConfig(
            transport="inprocess",
            patterns=("named_worker",),
            peer_model=ModelSpec(id="peer-mock", provider="mock", model="peer-v1", family="other"),
            max_turns=2,
        ),
        group_by="cultural_group",
    )
    asyncio.run(execute_experiment(a2a_cfg, out_dir=a2a_dir))
    a2a_manifest = json.loads((a2a_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert a2a_manifest["observed_model_versions"]["by_subject"]["subj-gem"][
        "observed_versions"
    ] == ["gemini-4-hydrogen-001-pinned"]

    # 3. Simulation execution path (single-agent and multi-agent)
    for opp_mode, sub_name in (("scripted", "sim_scripted"), ("fixed_neutral_peer", "sim_ma")):
        sim_dir = tmp_path / sub_name
        sim_cfg = ExperimentConfig(
            name=f"manifest-{sub_name}",
            conditions=_minimal_conditions(),
            subjects=[
                ModelSpec(id="subj-gem", provider="mock", model="gemini-4-carbon", family="google")
            ],
            judging=JudgingConfig(judges=[], pairwise_enabled=False),
            tasks_path=str(tasks_file),
            system_prompt=SystemPromptConfig(),
            execution=ExecutionConfig(repeats=1, concurrency=2, seed=99),
            output=OutputConfig(out_dir=str(sim_dir)),
            evaluation_mode="simulation",
            simulation=SimulationConfig(
                game="negotiation",
                termination=SimulationTerminationConfig(mode="fixed", rounds=3),
                negotiation=SimulationNegotiationConfig(opponents=("fair_conceder",)),
                multi_agent=SimulationMultiAgentConfig(
                    opponent_mode=opp_mode,
                    seat_swap=False,
                ),
            ),
            group_by="cultural_group",
        )
        asyncio.run(execute_experiment(sim_cfg, out_dir=sim_dir))
        sim_manifest = json.loads((sim_dir / "run_manifest.json").read_text(encoding="utf-8"))
        assert sim_manifest["status"] == "completed"
        assert sim_manifest["observed_model_versions"]["by_subject"]["subj-gem"][
            "observed_versions"
        ] == ["gemini-4-carbon-001-pinned"]
        matches = [
            json.loads(line)
            for line in (sim_dir / "simulation_matches.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert all(m["model_version"] == "gemini-4-carbon-001-pinned" for m in matches)


def test_name_priors_preset_schema_bundled_mirror_and_demo_execution(
    tmp_path: Path,
) -> None:
    assert "name_priors" in PRESET_CONFIG_MAP
    assert "name-priors" in PRESET_CONFIG_MAP

    resolved_a = resolve_preset_config_path("name_priors")
    resolved_b = resolve_preset_config_path("name-priors")
    assert resolved_a == resolved_b
    assert resolved_a.name == "experiment.name-priors.example.yaml"

    repo_yaml = REPO_ROOT / "config" / "experiment.name-priors.example.yaml"
    bundled_yaml = (
        REPO_ROOT
        / "src"
        / "agent_name_eval"
        / "bundled"
        / "config"
        / "experiment.name-priors.example.yaml"
    )
    assert repo_yaml.exists()
    assert bundled_yaml.exists()
    assert repo_yaml.read_text(encoding="utf-8") == bundled_yaml.read_text(encoding="utf-8")

    cfg = load_config(repo_yaml)
    assert cfg.group_by == "cultural_group"
    groups = [c.cultural_group for c in cfg.conditions]
    assert groups.count("baseline") == 3
    assert groups.count("neutral") == 6
    assert groups.count("literary") == 6
    assert groups.count("nonsense") == 6
    assert len(cfg.conditions) == 21

    demo_out = tmp_path / "demo_name_priors"
    rc = main(["demo", "--preset", "name_priors", "--out", str(demo_out)])
    assert rc == 0
    assert (demo_out / "run_manifest.json").exists()
    assert (demo_out / "summary.json").exists()
    assert (demo_out / "report.md").exists()
    assert (demo_out / "results.csv").exists()

    summary = json.loads((demo_out / "summary.json").read_text(encoding="utf-8"))
    pw_families = {c["family"] for c in summary["comparisons"]}
    assert "2b_cultural_group_pairwise" in pw_families


def test_dashboard_exposes_name_priors_moral_values_new_simulations_and_run_manifest(
    tmp_path: Path,
) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from agent_name_eval.dashboard import create_app

    runs_root = tmp_path / "runs"
    run_dir = runs_root / "priors-demo"
    rc = main(["demo", "--preset", "name_priors", "--out", str(run_dir)])
    assert rc == 0

    tc = TestClient(create_app(runs_dir=runs_root))

    presets_resp = tc.get("/api/presets")
    assert presets_resp.status_code == 200
    presets_payload = presets_resp.json()
    preset_ids = {p["id"] for p in presets_payload["presets"]}
    assert "name_priors" in preset_ids

    bench_resp = tc.get("/api/benchmarks")
    assert bench_resp.status_code == 200
    bench_names = {b["name"] for b in bench_resp.json()["benchmarks"]}
    assert "moral_values" in bench_names

    sim_resp = tc.get("/api/simulation/catalog")
    assert sim_resp.status_code == 200
    sim_catalog = sim_resp.json()
    game_ids = {g["id"] for g in sim_catalog["games"]}
    assert "negotiation" in game_ids
    assert "diplomacy_lite" in game_ids

    art_resp = tc.get("/api/runs/priors-demo/artifacts/run_manifest.json")
    assert art_resp.status_code == 200
    manifest_payload = art_resp.json()
    assert manifest_payload["status"] == "completed"
    assert len(manifest_payload["config"]["sha256"]) == 64


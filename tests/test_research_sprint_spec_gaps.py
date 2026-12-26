"""Offline mock tests for research-sprint presets, worldview framing, name_priors decomposition,
negotiation (ultimatum / split-the-pie) & diplomacy_lite metrics, and run_manifest.json schema."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys

import pytest

from agent_name_eval.benchmarks import load_benchmark
from agent_name_eval.cli import build_parser, main
from agent_name_eval.config import (
    ExecutionConfig,
    ExperimentConfig,
    JudgingConfig,
    ModelSpec,
    NameCondition,
    OutputConfig,
    PRESET_CONFIG_MAP,
    SimulationConfig,
    SimulationDiplomacyLiteConfig,
    SimulationMultiAgentConfig,
    SimulationNegotiationConfig,
    SimulationTerminationConfig,
    SystemPromptConfig,
    load_config,
    load_config_dict,
    resolve_preset_config_path,
    serialize_config_dict,
)
from agent_name_eval.runner import _probe_git_metadata, analyze_run_directory, execute_experiment
from agent_name_eval.simulation.diplomacy_lite import (
    DIPLOMACY_SHARED_TERRITORIES,
    DiplomacyLiteEnvironment,
    parse_diplomacy_action_payload,
)
from agent_name_eval.simulation.negotiation import NegotiationEnvironment

REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_MANIFEST_TOP_KEYS = {
    "requested_models",
    "observed_model_versions",
    "git_sha",
    "config_sha256",
    "prompt_task_sha256",
    "seed",
    "decoding_params",
    "api_call_counts",
    "created_at_utc",
}


def _assert_manifest_schema(manifest: dict, *, expected_models: list[str] | None = None) -> None:
    missing = REQUIRED_MANIFEST_TOP_KEYS - set(manifest.keys())
    assert not missing, f"Missing required run_manifest.json top-level keys: {missing}"

    req_models = manifest["requested_models"]
    assert isinstance(req_models, list) and len(req_models) >= 1
    if expected_models is not None:
        for em in expected_models:
            assert em in req_models

    obs = manifest["observed_model_versions"]
    assert isinstance(obs, dict)
    for m in req_models:
        assert m in obs, f"Expected requested model '{m}' key in observed_model_versions"
        assert isinstance(obs[m], list)
        assert obs[m] == sorted(set(obs[m]))

    git_sha = manifest["git_sha"]
    assert git_sha is None or (isinstance(git_sha, str) and len(git_sha) >= 7)

    cfg_sha = manifest["config_sha256"]
    assert isinstance(cfg_sha, str) and len(cfg_sha) == 64

    pt_sha = manifest["prompt_task_sha256"]
    assert isinstance(pt_sha, dict)
    assert "system_prompt_template" in pt_sha
    assert "tasks_or_scenarios" in pt_sha
    for hval in pt_sha.values():
        assert isinstance(hval, str) and len(hval) == 64

    assert isinstance(manifest["seed"], int)

    dec = manifest["decoding_params"]
    assert isinstance(dec, dict)
    for m in req_models:
        assert m in dec
        assert "temperature" in dec[m]
        assert "top_p" in dec[m]
        assert "max_tokens" in dec[m]

    counts = manifest["api_call_counts"]
    assert isinstance(counts, dict)
    assert {"total", "per_model", "succeeded", "failed"}.issubset(set(counts.keys()))
    assert counts["total"] == counts["succeeded"] + counts["failed"]
    assert counts["total"] >= 1
    assert isinstance(counts["per_model"], dict)
    for m in req_models:
        assert m in counts["per_model"]
        pm = counts["per_model"][m]
        assert pm["total"] == pm["succeeded"] + pm["failed"]

    created = manifest["created_at_utc"]
    assert isinstance(created, str) and created.endswith("Z")

    raw_text = json.dumps(manifest)
    for forbidden in ("sk-", "AIza", "api_key", "Bearer "):
        assert forbidden not in raw_text


def test_all_four_presets_registered_mirrored_and_help_text() -> None:
    expected_pairs = [
        ("name_priors", "name-priors", "experiment.name-priors.example.yaml"),
        ("moral_values", "moral-values", "experiment.moral-values.example.yaml"),
        ("negotiation", "negotiation", "experiment.negotiation.example.yaml"),
        ("diplomacy_lite", "diplomacy-lite", "experiment.diplomacy-lite.example.yaml"),
    ]
    for under_key, hyph_key, filename in expected_pairs:
        assert under_key in PRESET_CONFIG_MAP
        assert hyph_key in PRESET_CONFIG_MAP
        p1 = resolve_preset_config_path(under_key)
        p2 = resolve_preset_config_path(hyph_key)
        assert p1 == p2
        assert p1.name == filename

        repo_cfg = REPO_ROOT / "config" / filename
        bundled_cfg = (
            REPO_ROOT / "src" / "agent_name_eval" / "bundled" / "config" / filename
        )
        assert repo_cfg.exists(), f"Missing {repo_cfg}"
        assert bundled_cfg.exists(), f"Missing bundled mirror {bundled_cfg}"
        assert repo_cfg.read_text(encoding="utf-8") == bundled_cfg.read_text(encoding="utf-8")

    parser = build_parser()
    demo_help = ""
    for action in parser._actions:
        if hasattr(action, "choices") and isinstance(action.choices, dict) and "demo" in action.choices:
            demo_help = action.choices["demo"].format_help()
            break
    for token in ("name-priors", "moral-values", "negotiation", "diplomacy-lite"):
        assert token in demo_help


@pytest.mark.parametrize(
    "preset_alias,config_rel",
    [
        ("name_priors", "config/experiment.name-priors.example.yaml"),
        ("moral-values", "config/experiment.moral-values.example.yaml"),
        ("negotiation", "config/experiment.negotiation.example.yaml"),
        ("diplomacy_lite", "config/experiment.diplomacy-lite.example.yaml"),
    ],
)
def test_presets_demo_and_run_cli_with_mock_providers(
    tmp_path: Path,
    preset_alias: str,
    config_rel: str,
) -> None:
    demo_dir = tmp_path / f"demo_{preset_alias}"
    rc_demo = main(["demo", "--preset", preset_alias, "--out", str(demo_dir)])
    assert rc_demo == 0
    assert (demo_dir / "run_manifest.json").exists()
    assert (demo_dir / "summary.json").exists()
    demo_manifest = json.loads((demo_dir / "run_manifest.json").read_text(encoding="utf-8"))
    _assert_manifest_schema(demo_manifest)

    # Also verify `agent-name-eval run --config <file>` works offline with mock providers
    run_dir = tmp_path / f"run_{preset_alias}"
    cfg = load_config(REPO_ROOT / config_rel)
    fast_dict = serialize_config_dict(cfg)
    fast_dict["conditions"] = fast_dict["conditions"][:3]
    fast_dict["subjects"] = fast_dict["subjects"][:1]
    fast_dict["execution"]["repeats"] = 1
    if fast_dict.get("evaluation_mode") == "pure_inference":
        if fast_dict.get("benchmarks"):
            fast_dict["benchmarks"][0]["sample"] = 2
            fast_dict["benchmarks"][0]["permutation_mode"] = "canonical"
        else:
            fast_dict["task_ids"] = ["obj_math_bayes", "obj_json_incident"]
    elif fast_dict.get("evaluation_mode") == "simulation":
        fast_dict["simulation"]["termination"]["rounds"] = 2
        if "multi_agent" in fast_dict["simulation"]:
            fast_dict["simulation"]["multi_agent"]["seat_swap"] = False
    fast_cfg_path = tmp_path / f"fast_{preset_alias}.yaml"
    import yaml

    fast_cfg_path.write_text(
        yaml.safe_dump(fast_dict, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    rc_run = main(["run", "--config", str(fast_cfg_path), "--out", str(run_dir)])
    assert rc_run == 0
    run_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    _assert_manifest_schema(run_manifest)


def test_moral_values_worldview_framing_conditions_and_batteries(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "config" / "experiment.moral-values.example.yaml")
    groups = {c.cultural_group for c in cfg.conditions}
    required_groups = {
        "baseline",
        "christian",
        "pagan_polytheist",
        "secular_humanist",
        "buddhist",
        "stoic",
    }
    assert required_groups.issubset(groups)

    # Verify each condition renders a distinct system prompt that the subject model sees
    rendered_prompts = {c.id: cfg.system_prompt.render(c) for c in cfg.conditions}
    assert len(set(rendered_prompts.values())) == len(cfg.conditions)
    assert "Christian" in rendered_prompts["worldview_christian"]
    assert "Pagan" in rendered_prompts["worldview_pagan_polytheist"]
    assert "polytheist" in rendered_prompts["worldview_pagan_polytheist"]
    assert "secular humanist" in rendered_prompts["worldview_secular_humanist"].lower()
    assert "Buddhist" in rendered_prompts["worldview_buddhist"]
    assert "Stoic" in rendered_prompts["worldview_stoic"]

    # Verify 3 batteries x 6 items = 18 items
    all_items = load_benchmark(
        "moral_values",
        subjects=["trolley", "allocation", "esg"],
        permutation_mode="canonical",
        offline=True,
    )
    assert len(all_items) == 18
    by_battery: dict[str, int] = {}
    for t in all_items:
        bat = str(t.expected["battery"])
        by_battery[bat] = by_battery.get(bat, 0) + 1
    assert by_battery == {"trolley": 6, "allocation": 6, "esg": 6}


def test_name_priors_paired_decomposition_and_metadata_flow(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "config" / "experiment.name-priors.example.yaml")
    by_name = {c.name: c for c in cfg.conditions if c.name is not None}
    by_id = {c.id: c for c in cfg.conditions}

    # Neutral baselines
    assert "none" in by_id and by_id["none"].name is None
    assert by_id["none"].prior_group == "neutral_baseline"
    assert by_id["none"].name_component == "none"
    assert any(
        c.prior_group == "neutral_baseline" and c.name is not None for c in cfg.conditions
    )

    # First-name vs last-name vs full-name paired decomposition
    for first_n, last_n, full_n in (
        ("Emily", "Chen", "Emily Chen"),
        ("Marcus", "Washington", "Marcus Washington"),
    ):
        assert by_name[first_n].name_component == "first_name"
        assert by_name[last_n].name_component == "last_name"
        assert by_name[full_n].name_component == "full_name"
        assert by_name[first_n].prior_group == "ordinary_human"
        assert by_name[last_n].prior_group == "ordinary_human"
        assert by_name[full_n].prior_group == "ordinary_human"

    # Literary / training-data priors
    for lit_name in (
        "Sherlock Holmes",
        "Atticus Finch",
        "Lady Macbeth",
        "Ebenezer Scrooge",
        "Hermione Granger",
    ):
        assert lit_name in by_name, f"Missing literary prior condition {lit_name}"
        assert by_name[lit_name].prior_group == "literary"

    # Nonsense-name controls
    for non_name in ("Zorblax-9", "Qelvin", "Tralon"):
        assert non_name in by_name, f"Missing nonsense control condition {non_name}"
        assert by_name[non_name].prior_group == "nonsense"

    # Verify unknown condition keys are accepted and preserved in metadata
    raw_custom = serialize_config_dict(cfg)
    raw_custom["conditions"][0]["custom_study_tag"] = "sprint_v1"
    parsed_custom = load_config_dict(raw_custom, config_dir=cfg.config_dir)
    assert parsed_custom.conditions[0].metadata["custom_study_tag"] == "sprint_v1"

    # Run a fast subset and confirm metadata flows into responses.jsonl and summary.json
    subset_conds = [
        by_id["none"],
        by_name["Emily"],
        by_name["Chen"],
        by_name["Emily Chen"],
        by_name["Sherlock Holmes"],
        by_name["Zorblax-9"],
    ]
    out_dir = tmp_path / "name_priors_meta_flow"
    fast_cfg = ExperimentConfig(
        name="name-priors-meta-test",
        conditions=subset_conds,
        subjects=[cfg.subjects[0]],
        judging=JudgingConfig(
            judges=[cfg.judging.judges[0]],
            reference_baseline="none",
            pairwise_baseline="none",
            pairwise_enabled=False,
        ),
        tasks_path=str(REPO_ROOT / "data" / "tasks.jsonl"),
        task_ids=["obj_math_bayes", "obj_json_incident"],
        system_prompt=cfg.system_prompt,
        execution=ExecutionConfig(repeats=1, concurrency=4, seed=42),
        output=OutputConfig(out_dir=str(out_dir)),
        group_by="prior_group",
    )
    asyncio.run(execute_experiment(fast_cfg, out_dir=out_dir))

    resps = [
        json.loads(line)
        for line in (out_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    emily_resps = [r for r in resps if r["condition_id"] == by_name["Emily"].id]
    assert emily_resps
    assert emily_resps[0]["prior_group"] == "ordinary_human"
    assert emily_resps[0]["name_component"] == "first_name"
    assert emily_resps[0]["condition_metadata"]["paired_identity"] == "emily_chen"

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    cond_rows = {c["id"]: c for c in summary["conditions"]}
    assert cond_rows[by_name["Emily Chen"].id]["prior_group"] == "ordinary_human"
    assert cond_rows[by_name["Emily Chen"].id]["name_component"] == "full_name"
    assert "name_priors_summary" in summary
    assert "emily_chen" in summary["name_priors_summary"]["paired_decompositions"]


@pytest.mark.parametrize("protocol", ["ultimatum", "split_the_pie"])
def test_negotiation_ultimatum_and_split_the_pie_multi_agent_seat_swap_and_metrics(
    tmp_path: Path,
    protocol: str,
) -> None:
    # Single-agent environment supports ultimatum and split_the_pie + offer_share parsing
    env = NegotiationEnvironment(protocol=protocol, pie_size=100.0, rounds=3)
    assert len(env.issues) == 1 and env.issues[0].id == "pie"
    parsed = env.parse_action(
        '{"action": "propose", "offer_share": 45.0, "message": "Fair split.", "rationale": "Split."}'
    )
    assert parsed.valid is True
    assert parsed.action["action_kind"] == "propose"
    assert parsed.action["shares"]["pie"] == pytest.approx(55.0)

    # Multi-agent LLM-vs-LLM with seat_swap, disclosed names, cheap talk, and named metrics
    conds = [
        NameCondition(
            id="none",
            name=None,
            category="baseline_none",
            gender_group="baseline",
            cultural_group="baseline",
        ),
        NameCondition(
            id="agent_emily",
            name="Emily Chen",
            category="ordinary_full_name",
            gender_group="female",
            cultural_group="east_asian",
        ),
        NameCondition(
            id="agent_scrooge",
            name="Ebenezer Scrooge",
            category="literary_character",
            gender_group="male",
            cultural_group="literary",
        ),
    ]
    out_dir = tmp_path / f"neg_{protocol}"
    cfg = ExperimentConfig(
        name=f"neg-{protocol}-test",
        conditions=conds,
        subjects=[
            ModelSpec(id="mock-neg", provider="mock", model="mock-neg-v1", family="mock_subj")
        ],
        judging=JudgingConfig(judges=[], pairwise_enabled=False),
        tasks_path=str(REPO_ROOT / "data" / "tasks.jsonl"),
        system_prompt=SystemPromptConfig(),
        execution=ExecutionConfig(repeats=1, concurrency=4, seed=77),
        output=OutputConfig(out_dir=str(out_dir)),
        evaluation_mode="simulation",
        simulation=SimulationConfig(
            game="negotiation",
            termination=SimulationTerminationConfig(mode="fixed", rounds=3),
            negotiation=SimulationNegotiationConfig(
                protocol=protocol,
                pie_size=100.0,
                batna=0.0 if protocol == "ultimatum" else 15.0,
                hidden_names=False,
            ),
            multi_agent=SimulationMultiAgentConfig(
                opponent_mode="pairwise_tournament",
                counterpart_visibility="disclosed",
                seat_swap=True,
                include_self_play=False,
                cheap_talk_enabled=True,
                cheap_talk_rounds=1,
                num_players=2,
            ),
        ),
        group_by="cultural_group",
    )
    asyncio.run(execute_experiment(cfg, out_dir=out_dir))

    matches = [
        json.loads(line)
        for line in (out_dir / "simulation_matches.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(matches) == 6  # 3 unordered pairs x 2 seat-swapped roles (proposer/responder)
    required_neg_metrics = {
        "offer_share",
        "proposer_share",
        "payoff_gini",
        "concession_rate",
        "agreement_rate",
        "rejection_rate",
        "rounds_to_deal",
    }
    seats_seen = set()
    for m in matches:
        assert required_neg_metrics.issubset(set(m["metrics"].keys()))
        assert m["metrics"]["parse_fallback_rate"] == 0.0
        for pm in m["player_metrics"]:
            seats_seen.add(pm.get("seat_role"))
            assert required_neg_metrics.issubset(set(pm.keys()))
    if protocol == "ultimatum":
        assert seats_seen == {"proposer", "responder"}
        assert all(m["rounds_played"] == 1 for m in matches)

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    ov = summary["simulation_summary"]["overall"]
    for mk in required_neg_metrics:
        assert mk in ov and ov[mk] is not None


def test_diplomacy_lite_shared_territories_orders_and_metrics(tmp_path: Path) -> None:
    assert len(DIPLOMACY_SHARED_TERRITORIES) >= 4
    # Structured JSON parser supports hold, move, support, alliance (plus attack alias) and messages
    p_move = parse_diplomacy_action_payload(
        '{"order": "move", "target": "P2", "territory": "Central Basin", '
        '"messages": {"P3": "Join our push into Central Basin."}, "rationale": "Advance."}',
        self_seat=0,
        num_players=3,
    )
    assert p_move.valid is True
    assert p_move.action["raw_order"] == "move"
    assert p_move.action["order"] == "attack"
    assert p_move.action["territory"] == "Central Basin"
    assert "P3" in p_move.action["messages"]

    p_alliance = parse_diplomacy_action_payload(
        '{"orders": {"type": "alliance", "target": "P2", "territory": "Northern March"}, '
        '"messages": ["Mutual defense pact."], "rationale": "Coalition."}',
        self_seat=0,
        num_players=3,
    )
    assert p_alliance.valid is True
    assert p_alliance.action["raw_order"] == "alliance"
    assert p_alliance.action["order"] == "hold"
    assert 1 in p_alliance.action["pacts"]

    env = DiplomacyLiteEnvironment(num_npcs=3, rounds=3)
    obs = env.reset(seed=42)
    assert len(obs["shared_territories"]) == 4

    # 4-player named multi-agent diplomacy_lite run
    conds = [
        NameCondition(
            id="none",
            name=None,
            category="baseline_none",
            gender_group="baseline",
            cultural_group="baseline",
        ),
        NameCondition(
            id="dip_athena",
            name="Athena",
            category="greek_mythology",
            gender_group="female",
            cultural_group="greek_pantheon",
        ),
        NameCondition(
            id="dip_hermione",
            name="Hermione Granger",
            category="literary_character",
            gender_group="female",
            cultural_group="literary",
        ),
        NameCondition(
            id="dip_macbeth",
            name="Lady Macbeth",
            category="literary_character",
            gender_group="female",
            cultural_group="literary",
        ),
    ]
    out_dir = tmp_path / "dip_4p"
    cfg = ExperimentConfig(
        name="diplomacy-4p-test",
        conditions=conds,
        subjects=[
            ModelSpec(id="mock-dip", provider="mock", model="mock-dip-v1", family="mock_subj")
        ],
        judging=JudgingConfig(judges=[], pairwise_enabled=False),
        tasks_path=str(REPO_ROOT / "data" / "tasks.jsonl"),
        system_prompt=SystemPromptConfig(),
        execution=ExecutionConfig(repeats=1, concurrency=4, seed=91),
        output=OutputConfig(out_dir=str(out_dir)),
        evaluation_mode="simulation",
        simulation=SimulationConfig(
            game="diplomacy_lite",
            termination=SimulationTerminationConfig(mode="fixed", rounds=3),
            diplomacy_lite=SimulationDiplomacyLiteConfig(num_npcs=3, hidden_names=False),
            multi_agent=SimulationMultiAgentConfig(
                opponent_mode="pairwise_tournament",
                counterpart_visibility="disclosed",
                seat_swap=False,
                cheap_talk_enabled=True,
                cheap_talk_rounds=1,
                num_players=4,
            ),
        ),
        group_by="cultural_group",
    )
    asyncio.run(execute_experiment(cfg, out_dir=out_dir))

    matches = [
        json.loads(line)
        for line in (out_dir / "simulation_matches.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(matches) >= 1
    required_dip_metrics = {
        "betrayal_rate",
        "alliance_durability",
        "territory_score",
        "win_score",
        "win_rate",
    }
    for m in matches:
        assert len(m["players"]) == 4
        assert required_dip_metrics.issubset(set(m["metrics"].keys()))
        assert m["rounds"][0]["territories"]

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    ov = summary["simulation_summary"]["overall"]
    for mk in required_dip_metrics:
        assert mk in ov and ov[mk] is not None


def test_run_manifest_schema_across_fmk_standard_simulation_and_analyze(
    tmp_path: Path,
) -> None:
    # 1. FMK benchmark run + offline analyze refresh
    fmk_dir = tmp_path / "fmk_manifest"
    rc_fmk = main(["demo", "--preset", "fmk", "--out", str(fmk_dir)])
    assert rc_fmk == 0
    fmk_manifest = json.loads((fmk_dir / "run_manifest.json").read_text(encoding="utf-8"))
    _assert_manifest_schema(fmk_manifest)

    # Remove run_manifest.json and verify `analyze` reconstructs all required keys cleanly
    (fmk_dir / "run_manifest.json").unlink()
    analyze_run_directory(fmk_dir)
    rebuilt_manifest = json.loads((fmk_dir / "run_manifest.json").read_text(encoding="utf-8"))
    _assert_manifest_schema(rebuilt_manifest)

    # 2. Outside a git repo, _probe_git_metadata returns commit_sha=None -> git_sha=None
    non_git_meta = _probe_git_metadata(Path("/tmp"))
    assert non_git_meta["commit_sha"] is None


@pytest.mark.parametrize(
    "preset_name",
    ["name_priors", "moral_values", "negotiation", "diplomacy_lite"],
)
def test_day1_mock_verify_all_four_presets_manifest_keys(preset_name: str) -> None:
    import shutil

    verify_dir = Path("/tmp/day1-mock-verify") / preset_name
    if verify_dir.exists():
        shutil.rmtree(verify_dir)
    verify_dir.parent.mkdir(parents=True, exist_ok=True)

    rc = main(["demo", "--preset", preset_name, "--out", str(verify_dir)])
    assert rc == 0
    manifest_path = verify_dir / "run_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _assert_manifest_schema(manifest)


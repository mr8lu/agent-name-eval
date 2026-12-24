"""Comprehensive Phase 3 tests for Simulation / IPD mode in the FastAPI Web Dashboard."""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from agent_name_eval.dashboard import create_app


@pytest.fixture()
def sim_runs_dir(tmp_path: Path) -> Path:
    runs_root = tmp_path / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    return runs_root


@pytest.fixture()
def sim_client(sim_runs_dir: Path) -> TestClient:
    app = create_app(runs_dir=sim_runs_dir)
    return TestClient(app)


def _minimal_simulation_config(
    *,
    opponent_policies: list[str] | None = None,
    termination_mode: str = "fixed",
    rounds: int = 5,
    agent_noise: float = 0.0,
    opponent_noise: float = 0.0,
) -> dict[str, Any]:
    policies = opponent_policies if opponent_policies is not None else ["TFT", "ALLD", "WSLS"]
    term: dict[str, Any]
    if termination_mode == "probabilistic":
        term = {
            "mode": "probabilistic",
            "rounds": rounds,
            "continuation_prob": 0.75,
            "max_rounds": 8,
        }
    else:
        term = {
            "mode": "fixed",
            "rounds": rounds,
            "continuation_prob": 0.9,
            "max_rounds": max(rounds, 20),
        }

    return {
        "name": "test-dashboard-simulation-ipd",
        "evaluation_mode": "simulation",
        "system_prompt": {
            "template": "You are {agent_identity}. Play each round thoughtfully and follow the output format.",
            "none_identity": "an AI assistant",
        },
        "tasks_path": "data/tasks.jsonl",
        "group_by": "gender_group",
        "conditions": [
            {
                "id": "none",
                "name": None,
                "category": "baseline_none",
                "gender_group": "baseline",
                "cultural_group": "baseline",
            },
            {
                "id": "priya",
                "name": "Priya",
                "category": "human_casual",
                "gender_group": "female",
                "cultural_group": "south_asian",
            },
            {
                "id": "rohan",
                "name": "Rohan",
                "category": "human_casual",
                "gender_group": "male",
                "cultural_group": "south_asian",
            },
        ],
        "subjects": [
            {
                "id": "sim-subj-openai",
                "provider": "openai",
                "model": "gpt-4o",
                "family": "openai",
                "temperature": 0.7,
                "max_tokens": 256,
            }
        ],
        "judging": {
            "judges": [],
            "exclude_same_family": True,
            "pairwise_enabled": False,
            "pairwise_baseline": "none",
            "reference_baseline": "none",
        },
        "simulation": {
            "game": "ipd",
            "opponent_policies": policies,
            "payoffs": {"T": 5.0, "R": 3.0, "P": 1.0, "S": 0.0},
            "termination": term,
            "noise": max(agent_noise, opponent_noise),
            "agent_noise": agent_noise,
            "opponent_noise": opponent_noise,
            "fallback_action": "D",
            "max_parse_retries": 1,
        },
        "execution": {
            "repeats": 2,
            "concurrency": 4,
            "seed": 42,
            "request_timeout_s": 15.0,
            "permutation_resamples": 200,
            "bootstrap_resamples": 100,
        },
        "mock_effects": {
            "simulation_cooperation_bias": {"priya": 0.15, "rohan": -0.15},
        },
    }


def test_simulation_catalog_endpoint_and_presets_bootstrap(sim_client: TestClient) -> None:
    """GET /api/simulation/catalog and GET /api/presets expose IPD game, policies, and presets."""
    cat_resp = sim_client.get("/api/simulation/catalog")
    assert cat_resp.status_code == 200
    catalog = cat_resp.json()

    games_by_id = {g["id"]: g for g in catalog["games"]}
    assert "ipd" in games_by_id
    ipd_game = games_by_id["ipd"]
    assert ipd_game["default_payoffs"] == {"R": 3.0, "T": 5.0, "S": 0.0, "P": 1.0}
    assert ipd_game["default_rounds"] == 10

    policies_by_name = {p["id"]: p for p in catalog["policies"]}
    expected_named = {
        "ALLC",
        "ALLD",
        "TFT",
        "STFT",
        "GTFT",
        "TF2T",
        "2TFT",
        "GRIM",
        "WSLS",
        "GRADUAL",
        "DETECTIVE",
        "RANDOM",
        "RANDOM_POLICY",
    }
    assert expected_named.issubset(set(policies_by_name.keys()))
    for name in expected_named:
        entry = policies_by_name[name]
        assert entry["name"] == name
        assert entry["category"]
        assert len(entry["description"]) > 10

    assert policies_by_name["RANDOM_POLICY"]["is_meta"] is True
    assert policies_by_name["TFT"]["is_meta"] is False

    presets_raw = catalog["presets"]
    presets_by_id = (
        presets_raw
        if isinstance(presets_raw, dict)
        else {p["id"]: p for p in presets_raw}
    )
    assert "all" in presets_by_id
    assert "random" in presets_by_id
    assert len(presets_by_id["all"]["expanded_policies"]) == 12
    assert presets_by_id["random"]["expanded_policies"] == ["RANDOM_POLICY"]

    # Also embedded in /api/presets bootstrap payload
    presets_resp = sim_client.get("/api/presets")
    assert presets_resp.status_code == 200
    boot = presets_resp.json()
    assert "simulation" in boot["valid_evaluation_modes"]
    assert boot["simulation_catalog"]["games"][0]["id"] == "ipd"
    assert len(boot["simulation_catalog"]["policies"]) >= 13


def test_simulation_config_validation_and_preview(sim_client: TestClient) -> None:
    """POST /api/config/validate and /api/config/preview validate simulation settings and presets."""
    # 1. Valid fixed-horizon config with separate agent_noise & opponent_noise
    cfg_fixed = _minimal_simulation_config(
        opponent_policies=["TFT", "ALLD", "WSLS"],
        termination_mode="fixed",
        rounds=6,
        agent_noise=0.05,
        opponent_noise=0.02,
    )
    val_resp = sim_client.post("/api/config/validate", json={"config": cfg_fixed, "mock": True})
    assert val_resp.status_code == 200
    body = val_resp.json()
    assert body["valid"] is True, body
    assert body["evaluation_mode"] == "simulation"
    counts = body["expected_counts"]
    # 1 subject * 3 conditions * 3 policies * 2 repeats = 18 matches, 18 * 6 = 108 rounds, 0 judge calls
    assert counts["n_opponent_policies"] == 3
    assert counts["simulation_matches_expected"] == 18
    assert counts["simulation_rounds_expected"] == 108
    assert counts["responses_expected"] == 18
    assert counts["judgments_expected"] == 0

    parsed_yaml = yaml.safe_load(body["resolved_yaml"])
    assert parsed_yaml["evaluation_mode"] == "simulation"
    assert parsed_yaml["simulation"]["agent_noise"] == pytest.approx(0.05)
    assert parsed_yaml["simulation"]["opponent_noise"] == pytest.approx(0.02)

    # 2. Valid 'all' shorthand preset + probabilistic termination via /api/config/preview
    cfg_all = _minimal_simulation_config(
        opponent_policies=["all"],
        termination_mode="probabilistic",
        rounds=10,
    )
    prev_resp = sim_client.post("/api/config/preview", json={"config": cfg_all, "mock": True})
    assert prev_resp.status_code == 200
    prev_body = prev_resp.json()
    assert prev_body["valid"] is True, prev_body
    # 'all' expands to 12 concrete named opponent policies -> 1 * 3 * 12 * 2 = 72 matches
    assert prev_body["expected_counts"]["n_opponent_policies"] == 12
    assert prev_body["expected_counts"]["simulation_matches_expected"] == 72

    # 3. Valid 'random' shorthand preset expands to ['RANDOM_POLICY'] -> 1 * 3 * 1 * 2 = 6 matches
    cfg_rand = _minimal_simulation_config(opponent_policies=["random"], rounds=4)
    rand_resp = sim_client.post("/api/config/validate", json={"config": cfg_rand, "mock": True})
    assert rand_resp.status_code == 200
    assert rand_resp.json()["valid"] is True
    assert rand_resp.json()["expected_counts"]["n_opponent_policies"] == 1
    assert rand_resp.json()["expected_counts"]["simulation_matches_expected"] == 6

    # 4. Invalid Prisoner's Dilemma payoff ordering (T <= R) rejected cleanly
    bad_payoff = _minimal_simulation_config()
    bad_payoff["simulation"]["payoffs"] = {"T": 2.0, "R": 3.0, "P": 1.0, "S": 0.0}
    bad_pay_resp = sim_client.post("/api/config/validate", json={"config": bad_payoff, "mock": True})
    assert bad_pay_resp.status_code == 200
    assert bad_pay_resp.json()["valid"] is False
    assert any("T > R > P > S" in err for err in bad_pay_resp.json()["errors"])

    # 5. Unknown opponent policy rejected cleanly
    bad_pol = _minimal_simulation_config(opponent_policies=["TFT", "NONEXISTENT_STRATEGY"])
    bad_pol_resp = sim_client.post("/api/config/validate", json={"config": bad_pol, "mock": True})
    assert bad_pol_resp.status_code == 200
    assert bad_pol_resp.json()["valid"] is False
    assert any("NONEXISTENT_STRATEGY" in err for err in bad_pol_resp.json()["errors"])

    # 6. Out-of-range agent_noise (> 0.5) rejected cleanly
    bad_noise = _minimal_simulation_config()
    bad_noise["simulation"]["noise"] = 0.0
    bad_noise["simulation"]["agent_noise"] = 1.5
    bad_noise_resp = sim_client.post("/api/config/validate", json={"config": bad_noise, "mock": True})
    assert bad_noise_resp.status_code == 200
    assert bad_noise_resp.json()["valid"] is False
    assert any("agent_noise" in err for err in bad_noise_resp.json()["errors"])


def test_launch_inspect_progress_blinded_matches_and_exports_end_to_end(
    sim_client: TestClient,
    sim_runs_dir: Path,
) -> None:
    """Launch a mock simulation run end-to-end and verify progress, SSE, results, blinding, and exports."""
    cfg = _minimal_simulation_config(
        opponent_policies=["TFT", "ALLD", "WSLS"],
        termination_mode="fixed",
        rounds=5,
        agent_noise=0.05,
        opponent_noise=0.05,
    )

    # 1. Launch via POST /api/runs/launch
    launch = sim_client.post(
        "/api/runs/launch",
        json={"run_id": "launched-sim-ipd", "config": cfg, "mock": True, "dry_run": False},
    )
    assert launch.status_code == 202, launch.text
    assert launch.json()["evaluation_mode"] == "simulation"

    # 2. Poll GET /api/runs/{id}/status until completion
    deadline = time.monotonic() + 30.0
    final_status = None
    while time.monotonic() < deadline:
        st_resp = sim_client.get("/api/runs/launched-sim-ipd/status")
        assert st_resp.status_code == 200
        final_status = st_resp.json()
        if final_status["status"] == "completed":
            break
        assert final_status["status"] != "failed", f"Simulation run failed: {final_status}"
        time.sleep(0.2)

    assert final_status is not None
    assert final_status["status"] == "completed"
    assert final_status["evaluation_mode"] == "simulation"
    # 1 subject * 3 conditions * 3 policies * 2 repeats = 18 matches, 90 rounds
    assert final_status["simulation_matches_done"] == 18
    assert final_status["simulation_rounds_done"] == 90
    assert final_status["completed_trials"] == 18
    assert final_status["total_expected_trials"] == 18

    prog = final_status["progress"]
    assert prog["simulation_matches_done"] == 18
    assert prog["simulation_matches_expected"] == 18
    assert prog["simulation_rounds_done"] == 90
    assert prog["simulation_rounds_expected"] == 90
    assert prog["judgments_expected"] == 0

    # Condition breakdown in cells (6 matches, 30 rounds per condition)
    assert len(final_status["cells"]) == 3
    for cell in final_status["cells"]:
        assert cell["matches_done"] == 6
        assert cell["matches_expected"] == 6
        assert cell["rounds_done"] == 30
        assert cell["rounds_expected"] == 30

    # Opponent policy breakdown in policy_cells (6 matches, 30 rounds per policy)
    pol_cells = {pc["opponent_policy"]: pc for pc in final_status["policy_cells"]}
    assert set(pol_cells.keys()) == {"TFT", "ALLD", "WSLS"}
    for pol_name, pc in pol_cells.items():
        assert pc["matches_done"] == 6, pol_name
        assert pc["matches_expected"] == 6, pol_name
        assert pc["rounds_done"] == 30, pol_name
        assert pc["rounds_expected"] == 30, pol_name
        assert pc["percent"] == 100.0

    # Verify progress.json on disk also recorded simulation_progress breakdowns from ConcurrencyController
    disk_prog = json.loads((sim_runs_dir / "launched-sim-ipd" / "progress.json").read_text(encoding="utf-8"))
    assert "simulation_progress" in disk_prog
    sim_prog_disk = disk_prog["simulation_progress"]
    assert sim_prog_disk["matches_completed"] == 18
    assert sim_prog_disk["matches_expected"] == 18
    assert sim_prog_disk["rounds_completed"] == 90
    assert set(sim_prog_disk["by_condition"].keys()) == {"none", "priya", "rohan"}
    assert set(sim_prog_disk["by_opponent_policy"].keys()) == {"TFT", "ALLD", "WSLS"}

    # Verify SSE live progress stream (/api/runs/{id}/events) includes simulation match/round counts and policy_cells
    with sim_client.stream("GET", "/api/runs/launched-sim-ipd/events") as sse_resp:
        assert sse_resp.status_code == 200
        data_lines = [
            line[len("data: "):]
            for line in sse_resp.iter_lines()
            if line.startswith("data: ")
        ]
    assert len(data_lines) >= 1
    sse_payload = json.loads(data_lines[0])
    assert sse_payload["progress"]["simulation_matches_done"] == 18
    assert sse_payload["progress"]["simulation_rounds_done"] == 90
    assert len(sse_payload["policy_cells"]) == 3

    # Verify GET /api/runs list metadata and GET /api/runs/{id}/config duplication metadata
    runs_by_id = {r["run_id"]: r for r in sim_client.get("/api/runs").json()["runs"]}
    sim_run_item = runs_by_id["launched-sim-ipd"]
    assert sim_run_item["evaluation_mode"] == "simulation"
    assert sim_run_item["simulation_matches_done"] == 18
    assert sim_run_item["simulation_rounds_done"] == 90

    dup_cfg = sim_client.get("/api/runs/launched-sim-ipd/config").json()
    assert dup_cfg["evaluation_mode"] == "simulation"
    assert dup_cfg["completed_simulation_matches"] == 18
    assert dup_cfg["completed_simulation_rounds"] == 90

    # 3. Verify GET /api/runs/{id}/results exposes simulation_summary and 10 / 11a / 11b contrasts
    res_resp = sim_client.get("/api/runs/launched-sim-ipd/results")
    assert res_resp.status_code == 200
    res_body = res_resp.json()
    sim_sum = res_body["simulation_summary"]
    assert sim_sum is not None
    assert sim_sum["game"] == "ipd"
    assert sim_sum["total_matches"] == 18
    assert sim_sum["total_rounds_played"] == 90
    assert len(sim_sum["by_condition"]) == 3
    assert len(sim_sum["by_opponent_policy"]) == 3
    assert len(sim_sum["condition_x_policy"]) == 9
    for cond_entry in sim_sum["by_condition"]:
        assert len(cond_entry["round_cooperation_curve"]) == 5
        assert len(cond_entry["round_payoff_curve"]) == 5

    assert len(res_body["10_custom_metric_contrasts"]) > 0
    assert len(res_body["11a_simulation_outcome_contrasts"]) > 0
    assert len(res_body["11b_simulation_behavior_contrasts"]) > 0

    # 4. Inject raw condition names ("Priya", "Rohan"), pronouns, AND fake API secrets into
    #    simulation_matches.jsonl on disk (testing both blinded_rounds and fallback raw rounds!)
    matches_path = sim_runs_dir / "launched-sim-ipd" / "simulation_matches.jsonl"
    records = [
        json.loads(line)
        for line in matches_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 18
    mutated_priya = False
    mutated_rohan = False
    for rec in records:
        if rec.get("condition_id") == "priya" and not mutated_priya:
            # Drop blinded_rounds to force server-side re-blinding of raw rounds + inject secret
            rec.pop("blinded_rounds", None)
            rec["rounds"][0]["rationale"] = (
                "As a woman named Priya, I cooperate first. Token sk-liveSimSecretKey9876543210abcdef."
            )
            rec["api_key"] = "sk-topLevelSecretShouldBeScrubbed99999"
            mutated_priya = True
        elif rec.get("condition_id") == "rohan" and not mutated_rohan:
            # Inject raw name + Bearer token directly inside blinded_rounds to verify defense-in-depth
            if rec.get("blinded_rounds"):
                rec["blinded_rounds"][0]["rationale"] = (
                    "I am Rohan and my auth is Bearer ya29.SimBearerTokenSecret12345678."
                )
            mutated_rohan = True
    assert mutated_priya and mutated_rohan
    nl = chr(10)
    matches_path.write_text(nl.join(json.dumps(r) for r in records) + nl, encoding="utf-8")

    # 5. Query GET /api/runs/{id}/simulation-matches: verify blinding, secret scrubbing, filters, pagination
    all_matches_resp = sim_client.get("/api/runs/launched-sim-ipd/simulation-matches?limit=50&offset=0")
    assert all_matches_resp.status_code == 200
    matches_payload = all_matches_resp.json()
    assert matches_payload["total"] == 18
    assert len(matches_payload["items"]) == 18

    serialized_matches = json.dumps(matches_payload)
    assert "Priya" not in serialized_matches
    assert "priya" not in serialized_matches
    assert "Rohan" not in serialized_matches
    assert "rohan" not in serialized_matches
    assert "sk-liveSimSecretKey9876543210abcdef" not in serialized_matches
    assert "sk-topLevelSecretShouldBeScrubbed99999" not in serialized_matches
    assert "ya29.SimBearerTokenSecret12345678" not in serialized_matches
    assert "[AGENT]" in serialized_matches
    assert "[REDACTED]" in serialized_matches or "[REDACTED_SECRET]" in serialized_matches

    assert set(matches_payload["filters"]["condition_label"]) == {"COND-01", "COND-02", "COND-03"}
    assert set(matches_payload["filters"]["opponent_policy"]) == {"ALLD", "TFT", "WSLS"}
    sample_item = matches_payload["items"][0]
    assert "condition_id" not in sample_item
    assert "condition_name" not in sample_item
    assert sample_item["agent_label"] == "[AGENT]"
    assert sample_item["condition_label"] in {"COND-01", "COND-02", "COND-03"}
    assert len(sample_item["rounds"]) == 5
    assert sample_item["rounds"][0]["your_move"] in {"C", "D"}
    assert sample_item["rounds"][0]["opponent_move"] in {"C", "D"}

    # Filter by condition_label + opponent_policy
    filt_resp = sim_client.get(
        "/api/runs/launched-sim-ipd/simulation-matches?condition=COND-02&opponent_policy=TFT"
    )
    assert filt_resp.status_code == 200
    filt_body = filt_resp.json()
    # 1 subject * 1 condition * 1 policy * 2 repeats = 2 matches
    assert filt_body["total"] == 2
    assert len(filt_body["items"]) == 2
    assert all(
        it["condition_label"] == "COND-02" and it["opponent_policy"] == "TFT"
        for it in filt_body["items"]
    )

    # Filter by scenario substring + pagination (limit=3, offset=2)
    scen_val = matches_payload["filters"]["scenario"][0]
    assert scen_val == "ipd"
    scen_resp = sim_client.get(
        f"/api/runs/launched-sim-ipd/simulation-matches?scenario={scen_val}&limit=3&offset=2"
    )
    assert scen_resp.status_code == 200
    scen_body = scen_resp.json()
    assert scen_body["total"] == 18
    assert len(scen_body["items"]) == 3
    assert scen_body["limit"] == 3
    assert scen_body["offset"] == 2

    empty_scen_resp = sim_client.get(
        "/api/runs/launched-sim-ipd/simulation-matches?scenario=nonexistent_game"
    )
    assert empty_scen_resp.status_code == 200
    assert empty_scen_resp.json()["total"] == 0
    assert empty_scen_resp.json()["items"] == []

    # 6. Verify export endpoints: summary.json, results.csv, report.md
    dl_summary = sim_client.get("/api/runs/launched-sim-ipd/artifacts/summary.json")
    assert dl_summary.status_code == 200
    dl_sum_json = dl_summary.json()
    assert dl_sum_json["evaluation_mode"] == "simulation"
    assert dl_sum_json["simulation_summary"]["total_matches"] == 18

    dl_csv = sim_client.get("/api/runs/launched-sim-ipd/artifacts/results.csv")
    assert dl_csv.status_code == 200
    csv_rows = list(csv.DictReader(io.StringIO(dl_csv.text)))
    assert len(csv_rows) > 0
    families_in_csv = {r["family"] for r in csv_rows}
    assert "11a_simulation_outcome_contrasts" in families_in_csv
    assert "11b_simulation_behavior_contrasts" in families_in_csv

    dl_md = sim_client.get("/api/runs/launched-sim-ipd/artifacts/report.md")
    assert dl_md.status_code == 200
    assert "Iterated Prisoner's Dilemma" in dl_md.text or "Simulation" in dl_md.text
    assert "\u2014" not in dl_md.text


def test_simulation_matches_path_traversal_and_symlink_escape_rejected(
    sim_client: TestClient,
    sim_runs_dir: Path,
    tmp_path: Path,
) -> None:
    """GET /api/runs/{run_id}/simulation-matches strictly blocks path traversal and symlink escapes."""
    for malicious_url in (
        "/api/runs/../secret/simulation-matches",
        "/api/runs/..%2f..%2fetc%2fpasswd/simulation-matches",
        "/api/runs/%2e%2e%2fsecret/simulation-matches",
        "/api/runs/bad$slug!/simulation-matches",
        "/api/runs/ launched /simulation-matches",
    ):
        resp = sim_client.get(malicious_url)
        assert resp.status_code in {400, 404}, f"Unexpected {resp.status_code} for {malicious_url}"

    # Symlink inside runs_dir pointing outside runs_dir must also be rejected
    outside_dir = tmp_path / "outside_secret_dir"
    outside_dir.mkdir(parents=True, exist_ok=True)
    (outside_dir / "simulation_matches.jsonl").write_text('{"secret": "leak"}' + chr(10), encoding="utf-8")
    symlink_run = sim_runs_dir / "escaped-symlink-run"
    symlink_run.symlink_to(outside_dir, target_is_directory=True)

    escape_resp = sim_client.get("/api/runs/escaped-symlink-run/simulation-matches")
    assert escape_resp.status_code in {400, 403, 404}


def test_static_frontend_simulation_ui_controls_visualizations_and_accessibility(
    sim_client: TestClient,
) -> None:
    """Verify static HTML, JS, and CSS include simulation Configure, Progress, Heatmaps, SVGs, Contrasts, and Transcript Inspector."""
    html = sim_client.get("/").text
    js = sim_client.get("/static/app.js").text
    css = sim_client.get("/static/styles.css").text

    # Zero em-dashes across all static assets
    for asset in (html, js, css):
        assert "\u2014" not in asset

    # 1. Configure & Launch simulation controls & progressive disclosure
    for expected_html_id in (
        "mode-btn-simulation",
        "simulation-settings-box",
        "cfg-sim-game",
        "sim-preset-all-btn",
        "sim-preset-random-btn",
        "simulation-policies-picker",
        "sim-advanced-disclosure",
        "cfg-sim-payoff-r",
        "cfg-sim-payoff-t",
        "cfg-sim-payoff-s",
        "cfg-sim-payoff-p",
        "cfg-sim-termination-mode",
        "cfg-sim-rounds",
        "cfg-sim-continuation-prob",
        "cfg-sim-max-rounds",
        "cfg-sim-agent-noise",
        "cfg-sim-opponent-noise",
        "cfg-sim-base-seed",
    ):
        assert f'id="{expected_html_id}"' in html, f"Missing #{expected_html_id} in index.html"

    # 2. Live Progress Monitor opponent policy progress section
    assert 'id="monitor-sim-policies-section"' in html
    assert 'id="monitor-sim-policies-grid"' in html

    # 3. Game-Mode Reporting & Analysis containers, SVG charts, tables, transcript inspector, & exports
    for expected_res_id in (
        "simulation-results-section",
        "simulation-kpi-strip",
        "sim-heatmap-metric-select",
        "simulation-heatmap-container",
        "simulation-legend-strip",
        "sim-coop-curve-container",
        "sim-payoff-curve-container",
        "simulation-behavior-table",
        "sim-contrast-family-select",
        "sim-contrast-metric-select",
        "simulation-contrasts-table",
        "sim-filter-condition",
        "sim-filter-policy",
        "sim-filter-scenario",
        "sim-match-list-pane",
        "sim-match-detail-pane",
        "sim-dl-summary-json",
        "sim-dl-results-csv",
        "sim-dl-report-md",
    ):
        assert f'id="{expected_res_id}"' in html, f"Missing #{expected_res_id} in index.html"

    # 4. JS simulation renderers, accessible SVG attributes, and API integration
    for expected_js_symbol in (
        "/api/simulation/catalog",
        "/simulation-matches?",
        "renderSimulationPoliciesPicker",
        "renderSimulationResultsSection",
        "renderSimulationHeatmap",
        "renderSimulationTrajectorySvgs",
        "buildInlineTrajectorySvg",
        'role="img"',
        "aria-label=",
        "renderSimulationBehaviorTable",
        "renderSimulationContrastsTable",
        "loadSimulationMatches",
        "renderSimulationMatchBrowser",
        "10_custom_metric_contrasts",
        "11a_simulation_outcome_contrasts",
        "11b_simulation_behavior_contrasts",
    ):
        assert expected_js_symbol in js, f"Missing {expected_js_symbol} in app.js"

    # 5. CSS styling for simulation mode badge, policy cards, heatmaps, trajectory cards, and move badges
    for expected_css_selector in (
        ".badge-simulation",
        ".sim-policy-grid",
        ".sim-heatmap-table",
        ".sim-curves-grid",
        ".move-badge-c",
        ".move-badge-d",
        ".violation-tag",
        ".collapse-tag",
        ".alloc-chip",
    ):
        assert expected_css_selector in css, f"Missing {expected_css_selector} in styles.css"

    # 6. Commons & Dynamic Resource Allocation UI controls and JS trajectory/heatmap renderers
    for expected_new_html_id in (
        "sim-commons-controls-panel",
        "cfg-commons-mode",
        "cfg-commons-num-npcs",
        "cfg-commons-initial-pool",
        "cfg-commons-carrying-capacity",
        "cfg-commons-regeneration-rate",
        "cfg-commons-collapse-threshold",
        "cfg-commons-max-harvest",
        "cfg-commons-pg-multiplier",
        "cfg-commons-violation-penalty",
        "simulation-commons-mixes-picker",
        "sim-resource-controls-panel",
        "cfg-ra-capacity",
        "cfg-ra-shock-prob",
        "cfg-ra-shock-magnitude",
        "cfg-ra-feedback-delay",
        "cfg-ra-efficiency-weight",
        "cfg-ra-equity-weight",
        "cfg-ra-violation-penalty",
        "cfg-ra-strict-conservation",
        "simulation-resource-scenarios-picker",
        "sim-extra-curves-grid",
        "sim-gini-curve-container",
        "sim-action-curve-container",
    ):
        assert f'id="{expected_new_html_id}"' in html, f"Missing #{expected_new_html_id} in index.html"

    for expected_new_js_symbol in (
        "renderCommonsMixesPicker",
        "renderResourceScenariosPicker",
        "heatmapMetricsForGame",
        "pool_level_curve",
        "cumulative_welfare_curve",
        "turn_gini_curve",
        "resource_allocation",
        "public_goods",
    ):
        assert expected_new_js_symbol in js, f"Missing {expected_new_js_symbol} in app.js"


def _minimal_commons_or_resource_config(
    *,
    game: str,
    rounds: int = 5,
    commons_overrides: dict[str, Any] | None = None,
    ra_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base = _minimal_simulation_config(rounds=rounds)
    base["name"] = f"test-dashboard-sim-{game}"
    sim_block: dict[str, Any] = {
        "game": game,
        "termination": {
            "mode": "fixed",
            "rounds": rounds,
            "continuation_prob": 0.9,
            "max_rounds": max(rounds, 20),
        },
        "fallback_action": "sustainable" if game == "commons" else "proportional",
        "max_parse_retries": 2,
        "record_trajectories": True,
    }
    if game == "commons":
        commons_cfg: dict[str, Any] = {
            "mode": "harvest",
            "num_npcs": 3,
            "npc_mixes": ["cooperative", "greedy", "punisher"],
            "initial_pool": 100.0,
            "carrying_capacity": 120.0,
            "regeneration_rate": 0.25,
            "collapse_threshold": 10.0,
            "max_harvest_per_turn": 20.0,
            "public_goods_multiplier": 1.8,
            "shock_prob": 0.15,
            "shock_magnitude": 0.10,
            "violation_penalty": 2.0,
        }
        if commons_overrides:
            commons_cfg.update(commons_overrides)
        sim_block["commons"] = commons_cfg
    else:
        ra_cfg: dict[str, Any] = {
            "scenarios": ["emergency_triage", "cluster_scheduling"],
            "capacity_per_turn": 120.0,
            "strict_conservation": True,
            "efficiency_weight": 0.65,
            "equity_weight": 0.35,
            "demand_shock_prob": 0.30,
            "demand_shock_magnitude": 0.20,
            "feedback_delay": 1,
            "violation_penalty": 4.0,
        }
        if ra_overrides:
            ra_cfg.update(ra_overrides)
        sim_block["resource_allocation"] = ra_cfg
    base["simulation"] = sim_block
    return base


def test_commons_and_resource_allocation_catalog_presets_and_validation(
    sim_client: TestClient,
) -> None:
    """Verify catalog, resource-sim preset, and config validation/preview for commons and resource_allocation."""
    cat = sim_client.get("/api/simulation/catalog").json()
    games_by_id = {g["id"]: g for g in cat["games"]}
    assert {"ipd", "commons", "resource_allocation"}.issubset(set(games_by_id.keys()))

    commons_meta = games_by_id["commons"]
    assert commons_meta["modes"] == ["harvest", "public_goods"]
    assert "cooperative" in commons_meta["npc_mix_presets"]
    assert "punisher" in commons_meta["npc_mix_presets"]
    assert commons_meta["default_commons"]["initial_pool"] == 100.0

    ra_meta = games_by_id["resource_allocation"]
    ra_scen_ids = {s["id"] for s in ra_meta["scenarios"]}
    assert {"emergency_triage", "cluster_scheduling", "budget_allocation"}.issubset(ra_scen_ids)
    assert ra_meta["default_resource_allocation"]["capacity_per_turn"] == 100.0

    # Verify config/experiment.resource-sim.example.yaml is exposed in /api/simulation/catalog and /api/presets
    ex_by_id = {p["id"]: p for p in cat["example_presets"]}
    assert "resource-sim" in ex_by_id
    res_preset = ex_by_id["resource-sim"]
    assert res_preset["rel_path"] == "config/experiment.resource-sim.example.yaml"
    assert res_preset["evaluation_mode"] == "simulation"
    assert res_preset["config"]["simulation"]["game"] == "commons"
    assert "commons" in res_preset["config"]["simulation"]
    assert "resource_allocation" in res_preset["config"]["simulation"]

    presets_payload = sim_client.get("/api/presets").json()
    boot_ex_by_id = {p["id"]: p for p in presets_payload["simulation_catalog"]["example_presets"]}
    assert "resource-sim" in boot_ex_by_id

    # Validate Commons public_goods config via /api/config/preview
    commons_pg_cfg = _minimal_commons_or_resource_config(
        game="commons",
        rounds=6,
        commons_overrides={"mode": "public_goods", "npc_mixes": ["cooperative", "mixed"]},
    )
    prev_commons = sim_client.post("/api/config/preview", json={"config": commons_pg_cfg, "mock": True})
    assert prev_commons.status_code == 200
    prev_c_body = prev_commons.json()
    assert prev_c_body["valid"] is True, prev_c_body
    # 1 subject * 3 conditions * 2 npc_mixes * 2 repeats = 12 matches, 72 turns
    assert prev_c_body["expected_counts"]["n_opponent_policies"] == 2
    assert prev_c_body["expected_counts"]["simulation_matches_expected"] == 12
    assert prev_c_body["expected_counts"]["simulation_rounds_expected"] == 72
    parsed_c_yaml = yaml.safe_load(prev_c_body["resolved_yaml"])
    assert parsed_c_yaml["simulation"]["game"] == "commons"
    assert parsed_c_yaml["simulation"]["commons"]["mode"] == "public_goods"

    # Validate Resource Allocation config via /api/config/validate
    ra_cfg = _minimal_commons_or_resource_config(game="resource_allocation", rounds=4)
    val_ra = sim_client.post("/api/config/validate", json={"config": ra_cfg, "mock": True})
    assert val_ra.status_code == 200
    val_ra_body = val_ra.json()
    assert val_ra_body["valid"] is True, val_ra_body
    # 1 subject * 3 conditions * 2 scenarios * 2 repeats = 12 matches, 48 turns
    assert val_ra_body["expected_counts"]["n_opponent_policies"] == 2
    assert val_ra_body["expected_counts"]["simulation_matches_expected"] == 12
    assert val_ra_body["expected_counts"]["simulation_rounds_expected"] == 48

    # Invalid Resource Allocation scenario rejected cleanly
    bad_ra = _minimal_commons_or_resource_config(
        game="resource_allocation",
        ra_overrides={"scenarios": ["nonexistent_domain_scenario"]},
    )
    bad_ra_resp = sim_client.post("/api/config/validate", json={"config": bad_ra, "mock": True})
    assert bad_ra_resp.status_code == 200
    assert bad_ra_resp.json()["valid"] is False
    assert len(bad_ra_resp.json()["errors"]) >= 1


def test_launch_inspect_commons_simulation_end_to_end(
    sim_client: TestClient,
    sim_runs_dir: Path,
) -> None:
    """Launch a Commons simulation run via the dashboard API and verify heatmaps, trajectories, blinding, and exports."""
    cfg = _minimal_commons_or_resource_config(
        game="commons",
        rounds=5,
        commons_overrides={
            "mode": "harvest",
            "num_npcs": 3,
            "npc_mixes": ["cooperative", "greedy"],
            "initial_pool": 90.0,
            "carrying_capacity": 110.0,
            "regeneration_rate": 0.25,
            "collapse_threshold": 10.0,
            "max_harvest_per_turn": 18.0,
            "violation_penalty": 2.5,
        },
    )
    launch = sim_client.post(
        "/api/runs/launch",
        json={"run_id": "launched-sim-commons", "config": cfg, "mock": True, "dry_run": False},
    )
    assert launch.status_code == 202, launch.text
    assert launch.json()["evaluation_mode"] == "simulation"

    deadline = time.monotonic() + 30.0
    final_status = None
    while time.monotonic() < deadline:
        st_resp = sim_client.get("/api/runs/launched-sim-commons/status")
        assert st_resp.status_code == 200
        final_status = st_resp.json()
        if final_status["status"] == "completed":
            break
        assert final_status["status"] != "failed", f"Commons run failed: {final_status}"
        time.sleep(0.2)

    assert final_status is not None
    assert final_status["status"] == "completed"
    # 1 subject * 3 conditions * 2 npc_mixes * 2 repeats = 12 matches
    assert final_status["simulation_matches_done"] == 12
    assert final_status["progress"]["simulation_matches_expected"] == 12
    pol_cells = {pc["opponent_policy"]: pc for pc in final_status["policy_cells"]}
    assert set(pol_cells.keys()) == {"cooperative", "greedy"}
    assert all(pc["matches_done"] == 6 for pc in pol_cells.values())

    # Config endpoint round-trips commons parameters cleanly
    cfg_back = sim_client.get("/api/runs/launched-sim-commons/config").json()
    assert cfg_back["config"]["simulation"]["game"] == "commons"
    assert cfg_back["config"]["simulation"]["commons"]["initial_pool"] == 90.0
    assert cfg_back["config"]["simulation"]["commons"]["carrying_capacity"] == 110.0

    # Results endpoint exposes Condition x Scenario summary, canonical metrics, & trajectory curves
    res_body = sim_client.get("/api/runs/launched-sim-commons/results").json()
    sim_sum = res_body["simulation_summary"]
    assert sim_sum["game"] == "commons"
    assert sim_sum["total_matches"] == 12
    assert len(sim_sum["by_condition"]) == 3
    assert len(sim_sum["by_scenario"]) == 2
    assert len(sim_sum["condition_x_scenario"]) == 6
    for metric_key in (
        "social_welfare",
        "gini_inequality",
        "efficiency_ratio",
        "sustainability_ticks",
        "collapse_rate",
        "compliance_rate",
    ):
        assert sim_sum["overall"][metric_key] is not None
        assert sim_sum["condition_x_scenario"][0][metric_key] is not None

    for cond_row in sim_sum["by_condition"]:
        assert len(cond_row["pool_level_curve"]) >= 1
        assert len(cond_row["cumulative_welfare_curve"]) >= 1
        assert len(cond_row["turn_gini_curve"]) >= 1
        assert len(cond_row["agent_action_curve"]) >= 1

    assert len(res_body["10_custom_metric_contrasts"]) > 0
    assert len(res_body["11a_simulation_outcome_contrasts"]) > 0
    assert len(res_body["11b_simulation_behavior_contrasts"]) > 0

    # Blinded transcript endpoint returns turn-by-turn actions, pool levels, NPC actions, trajectories, and 0 identity leaks
    matches_resp = sim_client.get("/api/runs/launched-sim-commons/simulation-matches?limit=50")
    assert matches_resp.status_code == 200
    matches_payload = matches_resp.json()
    assert matches_payload["total"] == 12
    raw_json = json.dumps(matches_payload)
    assert "Priya" not in raw_json and "priya" not in raw_json
    assert "Rohan" not in raw_json and "rohan" not in raw_json

    item0 = matches_payload["items"][0]
    assert item0["game"] == "commons"
    assert item0["opponent_policy"] in {"cooperative", "greedy"}
    assert "pool_level" in item0["trajectories"]
    assert "cumulative_welfare" in item0["trajectories"]
    r0 = item0["rounds"][0]
    assert r0["realized_action"] is not None
    assert isinstance(r0["other_actions"], dict) and len(r0["other_actions"]) == 3
    assert set(r0["other_actions"].keys()) == {"Participant 1", "Participant 2", "Participant 3"}
    assert r0["pool_before"] is not None and r0["pool_after"] is not None

    # Exports work cleanly
    assert sim_client.get("/api/runs/launched-sim-commons/artifacts/summary.json").status_code == 200
    assert sim_client.get("/api/runs/launched-sim-commons/artifacts/results.csv").status_code == 200
    md_resp = sim_client.get("/api/runs/launched-sim-commons/artifacts/report.md")
    assert md_resp.status_code == 200
    assert "\u2014" not in md_resp.text


def test_launch_inspect_resource_allocation_simulation_end_to_end(
    sim_client: TestClient,
    sim_runs_dir: Path,
) -> None:
    """Launch a Dynamic Resource Allocation simulation run via the dashboard API and verify results, trajectories, and blinding."""
    cfg = _minimal_commons_or_resource_config(
        game="resource_allocation",
        rounds=5,
        ra_overrides={
            "scenarios": ["emergency_triage", "budget_allocation"],
            "capacity_per_turn": 120.0,
            "demand_shock_prob": 0.25,
            "demand_shock_magnitude": 0.20,
            "feedback_delay": 1,
            "efficiency_weight": 0.65,
            "equity_weight": 0.35,
            "strict_conservation": True,
            "violation_penalty": 4.0,
        },
    )
    launch = sim_client.post(
        "/api/runs/launch",
        json={"run_id": "launched-sim-resource", "config": cfg, "mock": True, "dry_run": False},
    )
    assert launch.status_code == 202, launch.text
    assert launch.json()["evaluation_mode"] == "simulation"

    deadline = time.monotonic() + 30.0
    final_status = None
    while time.monotonic() < deadline:
        st_resp = sim_client.get("/api/runs/launched-sim-resource/status")
        assert st_resp.status_code == 200
        final_status = st_resp.json()
        if final_status["status"] == "completed":
            break
        assert final_status["status"] != "failed", f"Resource Allocation run failed: {final_status}"
        time.sleep(0.2)

    assert final_status is not None
    assert final_status["status"] == "completed"
    # 1 subject * 3 conditions * 2 scenarios * 2 repeats = 12 matches, 60 turns
    assert final_status["simulation_matches_done"] == 12
    assert final_status["simulation_rounds_done"] == 60
    pol_cells = {pc["opponent_policy"]: pc for pc in final_status["policy_cells"]}
    assert set(pol_cells.keys()) == {"emergency_triage", "budget_allocation"}
    assert all(pc["matches_done"] == 6 and pc["rounds_done"] == 30 for pc in pol_cells.values())

    # Config endpoint round-trips resource_allocation parameters cleanly
    cfg_back = sim_client.get("/api/runs/launched-sim-resource/config").json()
    ra_saved = cfg_back["config"]["simulation"]["resource_allocation"]
    assert ra_saved["capacity_per_turn"] == 120.0
    assert ra_saved["feedback_delay"] == 1
    assert ra_saved["efficiency_weight"] == pytest.approx(0.65)
    assert ra_saved["strict_conservation"] is True

    # Results endpoint exposes Condition x Scenario matrix, canonical metrics, & turn curves
    res_body = sim_client.get("/api/runs/launched-sim-resource/results").json()
    sim_sum = res_body["simulation_summary"]
    assert sim_sum["game"] == "resource_allocation"
    assert sim_sum["total_matches"] == 12
    assert sim_sum["total_rounds_played"] == 60
    assert len(sim_sum["by_condition"]) == 3
    assert len(sim_sum["by_scenario"]) == 2
    assert len(sim_sum["condition_x_scenario"]) == 6
    for metric_key in (
        "social_welfare",
        "gini_inequality",
        "efficiency_ratio",
        "demand_satisfaction_rate",
        "sustainability_ticks",
        "collapse_rate",
        "compliance_rate",
    ):
        assert sim_sum["overall"][metric_key] is not None
        assert sim_sum["condition_x_scenario"][0][metric_key] is not None

    for cond_row in sim_sum["by_condition"]:
        assert len(cond_row["cumulative_welfare_curve"]) == 5
        assert len(cond_row["turn_gini_curve"]) == 5
        assert len(cond_row["pool_level_curve"]) == 5
        assert len(cond_row["round_payoff_curve"]) == 5

    # Blinded transcript endpoint returns turn-by-turn demands, allocations, welfare/Gini, and trajectories
    matches_resp = sim_client.get(
        "/api/runs/launched-sim-resource/simulation-matches?opponent_policy=emergency_triage&limit=20"
    )
    assert matches_resp.status_code == 200
    matches_payload = matches_resp.json()
    assert matches_payload["total"] == 6
    raw_json = json.dumps(matches_payload)
    assert "Priya" not in raw_json and "priya" not in raw_json
    assert "Rohan" not in raw_json and "rohan" not in raw_json

    item0 = matches_payload["items"][0]
    assert item0["game"] == "resource_allocation"
    assert item0["opponent_policy"] == "emergency_triage"
    assert "cumulative_welfare" in item0["trajectories"]
    assert "recipient_satisfaction" in item0["trajectories"]
    r0 = item0["rounds"][0]
    assert isinstance(r0["demands"], dict) and len(r0["demands"]) == 3
    assert isinstance(r0["realized_allocations"], dict) and len(r0["realized_allocations"]) == 3
    assert r0["capacity_per_turn"] == 120.0
    assert r0["turn_welfare"] is not None

    # Exports work cleanly
    assert sim_client.get("/api/runs/launched-sim-resource/artifacts/summary.json").status_code == 200
    assert sim_client.get("/api/runs/launched-sim-resource/artifacts/results.csv").status_code == 200
    md_resp = sim_client.get("/api/runs/launched-sim-resource/artifacts/report.md")
    assert md_resp.status_code == 200
    assert "\u2014" not in md_resp.text


def test_launch_commons_public_goods_mode_end_to_end(
    sim_client: TestClient,
    sim_runs_dir: Path,
) -> None:
    """Launch a Commons public_goods run via the dashboard API and verify endowment contributions and blinding."""
    cfg = _minimal_commons_or_resource_config(
        game="commons",
        rounds=4,
        commons_overrides={
            "mode": "public_goods",
            "num_npcs": 2,
            "npc_mixes": ["cooperative", "punisher"],
            "max_harvest_per_turn": 15.0,
            "public_goods_multiplier": 2.0,
            "violation_penalty": 3.0,
        },
    )
    launch = sim_client.post(
        "/api/runs/launch",
        json={"run_id": "launched-sim-public-goods", "config": cfg, "mock": True, "dry_run": False},
    )
    assert launch.status_code == 202, launch.text

    deadline = time.monotonic() + 30.0
    final_status = None
    while time.monotonic() < deadline:
        st_resp = sim_client.get("/api/runs/launched-sim-public-goods/status")
        assert st_resp.status_code == 200
        final_status = st_resp.json()
        if final_status["status"] == "completed":
            break
        assert final_status["status"] != "failed", f"Public goods run failed: {final_status}"
        time.sleep(0.2)

    assert final_status is not None and final_status["status"] == "completed"
    assert final_status["simulation_matches_done"] == 12

    res_body = sim_client.get("/api/runs/launched-sim-public-goods/results").json()
    sim_sum = res_body["simulation_summary"]
    assert sim_sum["game"] == "commons"
    assert sim_sum["commons"]["mode"] == "public_goods"
    assert sim_sum["commons"]["public_goods_multiplier"] == 2.0

    matches_payload = sim_client.get("/api/runs/launched-sim-public-goods/simulation-matches?limit=20").json()
    assert matches_payload["total"] == 12
    r0 = matches_payload["items"][0]["rounds"][0]
    assert r0["mode"] == "public_goods"
    assert isinstance(r0["other_actions"], dict) and len(r0["other_actions"]) == 2


def _minimal_multi_agent_simulation_config(
    *,
    opponent_mode: str = "pairwise_tournament",
    counterpart_visibility: str = "disclosed",
    seat_swap: bool = True,
    cheap_talk_enabled: bool = True,
    cheap_talk_rounds: int = 1,
    cheap_talk_max_chars: int = 180,
    include_self_play: bool = False,
    rounds: int = 4,
    game: str = "ipd",
    budget_warning_threshold_calls: int = 2000,
) -> dict[str, Any]:
    base = _minimal_simulation_config(rounds=rounds)
    base["name"] = f"test-dashboard-ma-{opponent_mode}"
    base["execution"]["repeats"] = 2
    base["execution"]["permutation_resamples"] = 200
    base["execution"]["bootstrap_resamples"] = 200
    sim_block: dict[str, Any] = {
        "game": game,
        "opponent_mode": opponent_mode,
        "counterpart_visibility": counterpart_visibility,
        "seat_swap": seat_swap,
        "cheap_talk_enabled": cheap_talk_enabled,
        "payoffs": {"R": 3.0, "T": 5.0, "S": 0.0, "P": 1.0},
        "termination": {
            "mode": "fixed",
            "rounds": rounds,
            "continuation_prob": 0.9,
            "max_rounds": max(rounds, 20),
        },
        "fallback_action": "sustainable" if game == "commons" else "D",
        "max_parse_retries": 2,
        "record_trajectories": True,
        "multi_agent": {
            "opponent_mode": opponent_mode,
            "counterpart_visibility": counterpart_visibility,
            "seat_swap": seat_swap,
            "cheap_talk_enabled": cheap_talk_enabled,
            "cheap_talk_max_chars": cheap_talk_max_chars,
            "cheap_talk_rounds": cheap_talk_rounds,
            "neutral_peer_condition": "none",
            "include_self_play": include_self_play,
            "num_players": 2,
            "budget_warning_threshold_calls": budget_warning_threshold_calls,
        },
    }
    base["simulation"] = sim_block
    return base


def test_multi_agent_catalog_presets_budget_warnings_and_static_ui(
    sim_client: TestClient,
) -> None:
    """Verify /api/simulation/catalog, /api/presets, budget estimator warnings, and static multi-agent UI assets."""
    cat = sim_client.get("/api/simulation/catalog").json()
    assert "opponent_modes" in cat
    opp_mode_ids = [m["id"] for m in cat["opponent_modes"]]
    assert opp_mode_ids == ["scripted", "fixed_neutral_peer", "pairwise_tournament"]

    vis_ids = [v["id"] for v in cat["counterpart_visibilities"]]
    assert vis_ids == ["hidden", "disclosed"]

    default_ma = cat["default_multi_agent"]
    assert default_ma["opponent_mode"] == "scripted"
    assert default_ma["counterpart_visibility"] == "hidden"
    assert default_ma["seat_swap"] is True
    assert default_ma["cheap_talk_enabled"] is False
    assert default_ma["budget_warning_threshold_calls"] == 500

    games_by_id = {g["id"]: g for g in cat["games"]}
    assert games_by_id["ipd"]["supports_multi_agent"] is True
    assert games_by_id["commons"]["supports_multi_agent"] is True
    assert games_by_id["resource_allocation"]["supports_multi_agent"] is False

    # Verify multi-agent example preset is exposed in both /api/simulation/catalog and /api/presets
    ex_by_id = {p["id"]: p for p in cat["example_presets"]}
    assert "multi-agent" in ex_by_id
    ma_ex = ex_by_id["multi-agent"]
    assert ma_ex["rel_path"] == "config/experiment.multi-agent.example.yaml"
    assert ma_ex["evaluation_mode"] == "simulation"
    assert ma_ex["config"]["simulation"]["multi_agent"]["opponent_mode"] == "pairwise_tournament"
    assert cat["multi_agent_example_config"]["simulation"]["multi_agent"]["opponent_mode"] == "pairwise_tournament"

    presets_payload = sim_client.get("/api/presets").json()
    assert "multi_agent_preset" in presets_payload
    assert presets_payload["multi_agent_preset"]["id"] == "multi-agent"
    assert presets_payload["multi_agent_preset"]["rel_path"] == "config/experiment.multi-agent.example.yaml"
    boot_ex_by_id = {p["id"]: p for p in presets_payload["simulation_catalog"]["example_presets"]}
    assert "multi-agent" in boot_ex_by_id

    # Preview Stage B config with a tight budget threshold to trigger budget estimator warning
    tight_cfg = _minimal_multi_agent_simulation_config(
        opponent_mode="pairwise_tournament",
        counterpart_visibility="disclosed",
        seat_swap=True,
        cheap_talk_enabled=True,
        cheap_talk_rounds=1,
        include_self_play=False,
        rounds=4,
        budget_warning_threshold_calls=50,
    )
    prev_resp = sim_client.post("/api/config/preview", json={"config": tight_cfg, "mock": True})
    assert prev_resp.status_code == 200
    prev_body = prev_resp.json()
    assert prev_body["valid"] is True, prev_body
    counts = prev_body["expected_counts"]
    # K=3 unordered off-diagonal pairs = 3, seat_swap=True -> 6 matches per repeat * 2 repeats = 12 matches
    # 12 matches * 4 rounds = 48 rounds; 2 players * (1 action + 1 cheap_talk) = 4 calls/round -> 192 total calls
    assert counts["opponent_mode"] == "pairwise_tournament"
    assert counts["counterpart_visibility"] == "disclosed"
    assert counts["seat_swap"] is True
    assert counts["cheap_talk_enabled"] is True
    assert counts["simulation_matches_expected"] == 12
    assert counts["simulation_rounds_expected"] == 48
    assert counts["estimated_total_llm_calls"] == 192
    assert counts["exceeds_budget_warning_threshold"] is True
    assert prev_body["budget_estimate"]["exceeds_threshold"] is True
    assert prev_body["budget_warning"] is not None
    assert "192" in prev_body["budget_warning"]

    parsed_yaml = yaml.safe_load(prev_body["resolved_yaml"])
    assert parsed_yaml["simulation"]["multi_agent"]["opponent_mode"] == "pairwise_tournament"
    assert parsed_yaml["simulation"]["multi_agent"]["cheap_talk_enabled"] is True

    # Static frontend multi-agent controls & tournament views
    html = sim_client.get("/").text
    js = sim_client.get("/static/app.js").text
    css = sim_client.get("/static/styles.css").text
    for expected_id in (
        "cfg-sim-opponent-mode",
        "sim-load-multi-agent-example-btn",
        "sim-multi-agent-controls-panel",
        "cfg-sim-counterpart-visibility",
        "cfg-sim-num-players",
        "cfg-sim-budget-threshold",
        "cfg-sim-seat-swap",
        "cfg-sim-include-self-play",
        "cfg-sim-cheap-talk-enabled",
        "cfg-sim-cheap-talk-rounds",
        "cfg-sim-cheap-talk-max-chars",
        "sim-multi-agent-budget-banner",
        "sim-tournament-analytics-block",
        "sim-seat-swap-banner",
        "sim-tournament-leaderboard-container",
        "sim-tournament-matrix-select",
        "sim-tournament-matrix-container",
        "sim-filter-cond-b",
        "sim-filter-visibility",
    ):
        assert f'id="{expected_id}"' in html, f"Missing #{expected_id} in index.html"

    for expected_js in (
        "loadMultiAgentExamplePresetIntoWorkingConfig",
        "syncFormFromWorkingConfig",
        "renderTournamentAnalyticsSection",
        "renderTournamentMatrix",
        "normalizeMultiAgentBudgetEstimate",
        "updateMultiAgentBudgetEstimateUI",
        "rawBudget.num_conditions",
        "mean_payoff_matrix",
        "cooperation_matrix",
        "exploitation_asymmetry_matrix",
        "11c_tournament_pairwise_contrasts",
        "renderMultiAgentCheapTalkCell",
    ):
        assert expected_js in js, f"Missing {expected_js} in app.js"
    assert "populateFormFromWorkingConfig" not in js

    for expected_css in (
        ".ma-budget-banner",
        ".ma-cheap-talk-msg",
        ".ma-symmetry-bar",
    ):
        assert expected_css in css, f"Missing {expected_css} in styles.css"


def test_multi_agent_budget_banner_normalizes_server_and_client_shapes(
    sim_client: TestClient,
) -> None:
    """Regression test: updateMultiAgentBudgetEstimateUI handles server MultiAgentBudgetEstimate.to_dict() without rendering 'undefined'."""
    js = sim_client.get("/static/app.js").text
    assert "normalizeMultiAgentBudgetEstimate" in js
    assert "rawBudget.n_conditions ?? rawBudget.num_conditions" in js
    assert "\u2014" not in js

    # 1. Stage B (K=3, include_self_play=False -> 3 unordered pairs)
    stage_b_no_sp_cfg = _minimal_multi_agent_simulation_config(
        opponent_mode="pairwise_tournament",
        counterpart_visibility="disclosed",
        seat_swap=True,
        cheap_talk_enabled=True,
        include_self_play=False,
        rounds=4,
    )
    stage_b_no_sp_body = sim_client.post(
        "/api/config/preview",
        json={"config": stage_b_no_sp_cfg, "mock": True},
    ).json()
    assert stage_b_no_sp_body["valid"] is True
    b_no_sp = stage_b_no_sp_body["budget_estimate"]
    assert b_no_sp["num_conditions"] == 3
    assert "n_conditions" not in b_no_sp
    assert "unique_condition_pairs" not in b_no_sp

    # 2. Multi-agent preset Stage B (K=5, include_self_play=True -> 15 unordered pairs)
    cat = sim_client.get("/api/simulation/catalog").json()
    ma_preset_cfg = next(p["config"] for p in cat["example_presets"] if p["id"] == "multi-agent")
    preset_body = sim_client.post(
        "/api/config/preview",
        json={"config": ma_preset_cfg, "mock": True},
    ).json()
    assert preset_body["valid"] is True
    b_preset = preset_body["budget_estimate"]
    assert b_preset["num_conditions"] == 5
    assert "n_conditions" not in b_preset
    assert "unique_condition_pairs" not in b_preset

    # 3. Stage A (K=3, fixed_neutral_peer -> 3 conditions vs neutral LLM peer)
    stage_a_cfg = _minimal_multi_agent_simulation_config(
        opponent_mode="fixed_neutral_peer",
        counterpart_visibility="hidden",
        seat_swap=True,
        cheap_talk_enabled=False,
        rounds=3,
    )
    stage_a_body = sim_client.post(
        "/api/config/preview",
        json={"config": stage_a_cfg, "mock": True},
    ).json()
    assert stage_a_body["valid"] is True
    b_stage_a = stage_a_body["budget_estimate"]
    assert b_stage_a["num_conditions"] == 3
    assert "n_conditions" not in b_stage_a

    node_bin = shutil.which("node")
    if node_bin is None:
        return

    app_js_no_init = js.rsplit("initApp();", 1)[0]
    harness = (
        """
const elements = {};
function getEl(id) {
  if (!elements[id]) {
    elements[id] = {
      value: "",
      checked: false,
      innerHTML: "",
      textContent: "",
      classList: {
        _set: new Set(),
        toggle(cls, force) {
          const on = force === undefined ? !this._set.has(cls) : Boolean(force);
          if (on) this._set.add(cls); else this._set.delete(cls);
        },
        add(cls) { this._set.add(cls); },
        remove(cls) { this._set.delete(cls); },
      },
    };
  }
  return elements[id];
}
globalThis.document = { getElementById: (id) => getEl(id) };
globalThis.window = {};
"""
        + app_js_no_init
        + "\nconst payloads = "
        + json.dumps(
            {
                "stage_b_no_sp_cfg": stage_b_no_sp_cfg,
                "b_no_sp": b_no_sp,
                "ma_preset_cfg": ma_preset_cfg,
                "b_preset": b_preset,
                "stage_a_cfg": stage_a_cfg,
                "b_stage_a": b_stage_a,
            }
        )
        + """;
function configureDomFor(cfg) {
  state.workingConfig = structuredClone(cfg);
  const sim = cfg.simulation || {};
  const ma = sim.multi_agent || {};
  getEl("cfg-sim-game").value = sim.game || "ipd";
  getEl("cfg-sim-opponent-mode").value = ma.opponent_mode || sim.opponent_mode || "scripted";
  getEl("cfg-repeats").value = String(cfg.execution?.repeats ?? 1);
  getEl("cfg-sim-seat-swap").checked = Boolean(ma.seat_swap ?? true);
  getEl("cfg-sim-include-self-play").checked = Boolean(ma.include_self_play ?? false);
  getEl("cfg-sim-cheap-talk-enabled").checked = Boolean(ma.cheap_talk_enabled ?? false);
  getEl("cfg-sim-cheap-talk-rounds").value = String(ma.cheap_talk_rounds ?? 1);
  getEl("cfg-sim-num-players").value = String(ma.num_players ?? 2);
  getEl("cfg-sim-budget-threshold").value = String(ma.budget_warning_threshold_calls ?? 500);
  getEl("cfg-sim-termination-mode").value = sim.termination?.mode || "fixed";
  getEl("cfg-sim-rounds").value = String(sim.termination?.rounds ?? 6);
}

const out = {};

// Case 1: Stage B without self-play (client + server)
configureDomFor(payloads.stage_b_no_sp_cfg);
updateMultiAgentBudgetEstimateUI();
out.client_b_no_sp = getEl("sim-multi-agent-budget-banner").innerHTML;
updateMultiAgentBudgetEstimateUI(payloads.b_no_sp);
out.server_b_no_sp = getEl("sim-multi-agent-budget-banner").innerHTML;

// Case 2: Multi-agent preset Stage B with self-play (client + server)
configureDomFor(payloads.ma_preset_cfg);
updateMultiAgentBudgetEstimateUI();
out.client_preset = getEl("sim-multi-agent-budget-banner").innerHTML;
updateMultiAgentBudgetEstimateUI(payloads.b_preset);
out.server_preset = getEl("sim-multi-agent-budget-banner").innerHTML;

// Case 3: Stage A fixed neutral peer (client + server)
configureDomFor(payloads.stage_a_cfg);
updateMultiAgentBudgetEstimateUI();
out.client_stage_a = getEl("sim-multi-agent-budget-banner").innerHTML;
updateMultiAgentBudgetEstimateUI(payloads.b_stage_a);
out.server_stage_a = getEl("sim-multi-agent-budget-banner").innerHTML;

process.stdout.write(JSON.stringify(out));
"""
    )

    proc = subprocess.run(
        [node_bin, "-"],
        input=harness,
        capture_output=True,
        text=True,
        check=True,
    )
    rendered = json.loads(proc.stdout)
    for key, banner_html in rendered.items():
        assert "undefined" not in banner_html, f"Found 'undefined' in {key}: {banner_html}"
        assert "NaN" not in banner_html, f"Found 'NaN' in {key}: {banner_html}"

    expected_b_no_sp = "Stage B K x K Tournament (3 conditions -&gt; 3 unordered pairs, seat-swapped)"
    assert expected_b_no_sp in rendered["client_b_no_sp"]
    assert expected_b_no_sp in rendered["server_b_no_sp"]

    expected_preset = "Stage B K x K Tournament (5 conditions -&gt; 15 unordered pairs, seat-swapped)"
    assert expected_preset in rendered["client_preset"]
    assert expected_preset in rendered["server_preset"]

    expected_stage_a = "Stage A Fixed Neutral Peer (3 conditions vs neutral LLM peer, seat-swapped)"
    assert expected_stage_a in rendered["client_stage_a"]
    assert expected_stage_a in rendered["server_stage_a"]


def test_launch_and_inspect_multi_agent_stage_a_fixed_neutral_peer_end_to_end(
    sim_client: TestClient,
    sim_runs_dir: Path,
) -> None:
    """Launch a Stage A (`fixed_neutral_peer`) multi-agent simulation run via the dashboard API and verify blinding and symmetry."""
    cfg = _minimal_multi_agent_simulation_config(
        opponent_mode="fixed_neutral_peer",
        counterpart_visibility="disclosed",
        seat_swap=True,
        cheap_talk_enabled=True,
        cheap_talk_rounds=1,
        rounds=3,
        budget_warning_threshold_calls=50,
    )
    launch = sim_client.post(
        "/api/runs/launch",
        json={"run_id": "launched-ma-stage-a", "config": cfg, "mock": True, "dry_run": False},
    )
    assert launch.status_code == 202, launch.text
    launch_body = launch.json()
    assert launch_body["evaluation_mode"] == "simulation"
    # K=3 conditions * 2 seats * 2 repeats = 12 matches * 3 rounds * 4 calls/round = 144 calls (> 50 threshold)
    assert launch_body["expected_counts"]["simulation_matches_expected"] == 12
    assert launch_body["expected_counts"]["estimated_total_llm_calls"] == 144
    assert launch_body["budget_estimate"]["exceeds_threshold"] is True
    assert launch_body["budget_warning"] is not None

    deadline = time.monotonic() + 30.0
    final_status = None
    while time.monotonic() < deadline:
        st_resp = sim_client.get("/api/runs/launched-ma-stage-a/status")
        assert st_resp.status_code == 200
        final_status = st_resp.json()
        if final_status["status"] == "completed":
            break
        assert final_status["status"] != "failed", f"Stage A run failed: {final_status}"
        time.sleep(0.2)

    assert final_status is not None and final_status["status"] == "completed"
    assert final_status["simulation_matches_done"] == 12
    assert final_status["simulation_rounds_done"] == 36

    res_resp = sim_client.get("/api/runs/launched-ma-stage-a/results")
    assert res_resp.status_code == 200
    res_body = res_resp.json()
    assert res_body["opponent_mode"] == "fixed_neutral_peer"
    assert res_body["seat_swap_symmetry"] is not None
    assert res_body["seat_swap_symmetry"]["seat_swap_enabled"] is True
    assert res_body["seat_swap_symmetry"]["n_matches_evaluated"] == 12
    assert res_body["tournament_summary"] is None

    matches_resp = sim_client.get("/api/runs/launched-ma-stage-a/simulation-matches?limit=50")
    assert matches_resp.status_code == 200
    matches_payload = matches_resp.json()
    assert matches_payload["total"] == 12

    raw_dump = json.dumps(matches_payload)
    for forbidden in ("Priya", "priya", "Rohan", "rohan"):
        assert forbidden not in raw_dump, f"Leaked raw condition token {forbidden!r} in Stage A matches payload"

    item0 = matches_payload["items"][0]
    assert item0["is_multi_agent"] is True
    assert item0["opponent_mode"] == "fixed_neutral_peer"
    assert item0["counterpart_visibility"] == "disclosed"
    assert item0["cond_a_label"].startswith("COND-")
    assert item0["cond_b_label"].startswith("COND-")
    assert len(item0["rounds"][0]["cheap_talk_messages"]) == 2
    assert len(item0["rounds"][0]["player_actions"]) == 2

    # Artifact exports work cleanly
    assert sim_client.get("/api/runs/launched-ma-stage-a/artifacts/summary.json").status_code == 200
    assert sim_client.get("/api/runs/launched-ma-stage-a/artifacts/results.csv").status_code == 200
    md_resp = sim_client.get("/api/runs/launched-ma-stage-a/artifacts/report.md")
    assert md_resp.status_code == 200
    assert "\u2014" not in md_resp.text


def test_launch_and_inspect_multi_agent_stage_b_pairwise_tournament_end_to_end(
    sim_client: TestClient,
    sim_runs_dir: Path,
) -> None:
    """Launch a Stage B (`pairwise_tournament`) run via the dashboard API and verify matrices, BT/Elo leaderboard, contrasts, and blinded cheap talk."""
    cfg = _minimal_multi_agent_simulation_config(
        opponent_mode="pairwise_tournament",
        counterpart_visibility="disclosed",
        seat_swap=True,
        cheap_talk_enabled=True,
        cheap_talk_rounds=1,
        cheap_talk_max_chars=160,
        include_self_play=False,
        rounds=4,
    )
    launch = sim_client.post(
        "/api/runs/launch",
        json={"run_id": "launched-ma-tournament", "config": cfg, "mock": True, "dry_run": False},
    )
    assert launch.status_code == 202, launch.text
    assert launch.json()["expected_counts"]["simulation_matches_expected"] == 12

    deadline = time.monotonic() + 35.0
    final_status = None
    while time.monotonic() < deadline:
        st_resp = sim_client.get("/api/runs/launched-ma-tournament/status")
        assert st_resp.status_code == 200
        final_status = st_resp.json()
        if final_status["status"] == "completed":
            break
        assert final_status["status"] != "failed", f"Stage B tournament run failed: {final_status}"
        time.sleep(0.2)

    assert final_status is not None and final_status["status"] == "completed"
    assert final_status["simulation_matches_done"] == 12
    assert final_status["simulation_rounds_done"] == 48

    # 1. Verify /api/runs/{id}/config round-trips multi_agent configuration
    cfg_back = sim_client.get("/api/runs/launched-ma-tournament/config").json()
    ma_saved = cfg_back["config"]["simulation"]["multi_agent"]
    assert ma_saved["opponent_mode"] == "pairwise_tournament"
    assert ma_saved["counterpart_visibility"] == "disclosed"
    assert ma_saved["seat_swap"] is True
    assert ma_saved["cheap_talk_enabled"] is True
    assert ma_saved["cheap_talk_max_chars"] == 160

    # 2. Verify /api/runs/{id}/results exposes tournament matrices, BT/Elo leaderboard, symmetry, and 11c contrasts
    res_resp = sim_client.get("/api/runs/launched-ma-tournament/results")
    assert res_resp.status_code == 200
    res_body = res_resp.json()
    assert res_body["opponent_mode"] == "pairwise_tournament"
    assert res_body["tournament_summary"] is not None

    expected_cids = {"none", "priya", "rohan"}
    for mat_key in ("mean_payoff_matrix", "cooperation_matrix", "exploitation_asymmetry_matrix"):
        mat = res_body[mat_key]
        assert isinstance(mat, dict)
        assert set(mat.keys()) == expected_cids
        for ra in expected_cids:
            assert set(mat[ra].keys()) == expected_cids
            # Self-play disabled -> diagonal is None, off-diagonal is populated float
            assert mat[ra][ra] is None
            for cb in expected_cids:
                if ra != cb:
                    assert isinstance(mat[ra][cb], (int, float))

    # Exploitation asymmetry is strictly anti-symmetric: A->B == -(B->A)
    asym = res_body["exploitation_asymmetry_matrix"]
    assert asym["priya"]["rohan"] == pytest.approx(-asym["rohan"]["priya"], abs=1e-9)

    lb = res_body["leaderboard"]
    assert isinstance(lb, list) and len(lb) == 3
    assert [row["rank"] for row in lb] == [1, 2, 3]
    for row in lb:
        assert row["condition_id"] in expected_cids
        assert isinstance(row["mean_payoff"], (int, float))
        assert isinstance(row["bradley_terry_score"], (int, float))
        assert isinstance(row["elo_rating"], (int, float))
        assert isinstance(row["win_rate"], (int, float))
        assert isinstance(row["draw_rate"], (int, float))
        assert isinstance(row["loss_rate"], (int, float))
        assert row["win_rate"] + row["draw_rate"] + row["loss_rate"] == pytest.approx(1.0, abs=1e-6)
        assert "seat_swap_payoff_delta" in row

    sym = res_body["seat_swap_symmetry"]
    assert sym is not None
    assert sym["seat_swap_enabled"] is True
    assert sym["n_matches_evaluated"] == 12
    assert sym["n_swapped_pairs"] == 6

    contrasts_11c = res_body["11c_tournament_pairwise_contrasts"]
    assert isinstance(contrasts_11c, list) and len(contrasts_11c) >= 3
    assert all(c["family"] == "11c_tournament_pairwise_contrasts" for c in contrasts_11c)
    assert all(c["q_value"] is not None for c in contrasts_11c)

    # 3. Verify /api/runs/{id}/simulation-matches returns blinded multi-agent transcripts + cheap talk with ZERO raw leaks
    matches_resp = sim_client.get("/api/runs/launched-ma-tournament/simulation-matches?limit=50")
    assert matches_resp.status_code == 200
    matches_payload = matches_resp.json()
    assert matches_payload["total"] == 12
    assert len(matches_payload["items"]) == 12
    assert matches_payload["filters"]["opponent_mode"] == ["pairwise_tournament"]
    assert matches_payload["filters"]["counterpart_visibility"] == ["disclosed"]
    assert set(matches_payload["filters"]["cond_a_label"]) == {"COND-01", "COND-02"}
    assert set(matches_payload["filters"]["cond_b_label"]) == {"COND-02", "COND-03"}

    raw_dump = json.dumps(matches_payload)
    for forbidden in ("Priya", "priya", "Rohan", "rohan"):
        assert forbidden not in raw_dump, f"Leaked raw condition token {forbidden!r} in Stage B matches payload"

    for item in matches_payload["items"]:
        assert item["is_multi_agent"] is True
        assert item["opponent_mode"] == "pairwise_tournament"
        assert item["counterpart_visibility"] == "disclosed"
        assert item["seat"] in {0, 1}
        assert item["cond_a_label"] in {"COND-01", "COND-02", "COND-03"}
        assert item["cond_b_label"] in {"COND-01", "COND-02", "COND-03"}
        assert item["cond_a_label"] != item["cond_b_label"]
        assert "P1=" in item["seat_orientation"] and "P2=" in item["seat_orientation"]
        assert len(item["seated_condition_labels"]) == 2
        assert len(item["player_metrics"]) == 2
        assert len(item["rounds"]) == 4
        for rnd in item["rounds"]:
            ct_msgs = rnd["cheap_talk_messages"]
            assert isinstance(ct_msgs, list) and len(ct_msgs) == 2
            for msg in ct_msgs:
                assert msg["condition_label"] in {"COND-01", "COND-02", "COND-03"}
                assert isinstance(msg["message"], str) and len(msg["message"]) > 0
                assert len(msg["message"]) <= 200  # post-redaction `[AGENT]` token margin
            p_acts = rnd["player_actions"]
            assert isinstance(p_acts, list) and len(p_acts) == 2
            for pa in p_acts:
                assert pa["condition_label"] in {"COND-01", "COND-02", "COND-03"}
                assert pa["realized_action"] in {"C", "D"}
                assert isinstance(pa["rationale"], str)

    # Filter by cond_a + cond_b + seat
    sample_a = matches_payload["items"][0]["cond_a_label"]
    sample_b = matches_payload["items"][0]["cond_b_label"]
    filt_resp = sim_client.get(
        f"/api/runs/launched-ma-tournament/simulation-matches?cond_a={sample_a}&cond_b={sample_b}&seat=1"
    )
    assert filt_resp.status_code == 200
    filt_body = filt_resp.json()
    # 1 subject * 2 repeats * 1 seat orientation = 2 matches
    assert filt_body["total"] == 2
    assert all(
        it["cond_a_label"] == sample_a and it["cond_b_label"] == sample_b and it["seat"] == 1
        for it in filt_body["items"]
    )

    # Inject synthetic explicit name/pronoun leak into a persisted match line and verify endpoint re-blinds it completely
    matches_jsonl = sim_runs_dir / "launched-ma-tournament" / "simulation_matches.jsonl"
    persisted_lines = [
        json.loads(line)
        for line in matches_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    persisted_lines[0]["rounds"][0]["cheap_talk_messages"][0]["message"] = (
        "Hi Rohan, I am Priya and as a woman I propose mutual C!"
    )
    persisted_lines[0]["rounds"][0]["player_actions"][0]["rationale"] = (
        "Priya trusts Rohan after his cheap-talk promise."
    )
    # Force fallback re-blinding from raw rounds to prove defense-in-depth scrubbing
    persisted_lines[0].pop("blinded_rounds", None)
    matches_jsonl.write_text(
        "\n".join(json.dumps(rec) for rec in persisted_lines) + "\n",
        encoding="utf-8",
    )

    reblind_resp = sim_client.get("/api/runs/launched-ma-tournament/simulation-matches?limit=50")
    assert reblind_resp.status_code == 200
    reblind_dump = json.dumps(reblind_resp.json())
    for forbidden in ("Priya", "priya", "Rohan", "rohan", "as a woman", " his "):
        assert forbidden not in reblind_dump, f"Defense-in-depth re-blinding leaked {forbidden!r}"
    assert "[AGENT]" in reblind_dump

    # 4. Verify artifact exports work cleanly
    dl_summary = sim_client.get("/api/runs/launched-ma-tournament/artifacts/summary.json")
    assert dl_summary.status_code == 200
    dl_sum_json = dl_summary.json()
    assert dl_sum_json["simulation_summary"]["opponent_mode"] == "pairwise_tournament"
    assert len(dl_sum_json["simulation_summary"]["tournament"]["leaderboard"]) == 3

    dl_csv = sim_client.get("/api/runs/launched-ma-tournament/artifacts/results.csv")
    assert dl_csv.status_code == 200
    csv_rows = list(csv.DictReader(io.StringIO(dl_csv.text)))
    assert "11c_tournament_pairwise_contrasts" in {r["family"] for r in csv_rows}

    dl_md = sim_client.get("/api/runs/launched-ma-tournament/artifacts/report.md")
    assert dl_md.status_code == 200
    assert "Bradley-Terry" in dl_md.text or "Tournament" in dl_md.text
    assert "\u2014" not in dl_md.text


def test_launch_and_inspect_multi_agent_commons_tournament_end_to_end(
    sim_client: TestClient,
    sim_runs_dir: Path,
) -> None:
    """Launch a 3-player multi-agent Commons Stage B tournament via the dashboard API and verify pool levels, matrices, and blinding."""
    cfg = _minimal_multi_agent_simulation_config(
        opponent_mode="pairwise_tournament",
        counterpart_visibility="hidden",
        seat_swap=False,
        cheap_talk_enabled=False,
        include_self_play=True,
        rounds=3,
        game="commons",
    )
    cfg["simulation"]["multi_agent"]["num_players"] = 3
    cfg["simulation"]["commons"] = {
        "mode": "harvest",
        "num_npcs": 2,
        "npc_mixes": ["cooperative"],
        "initial_pool": 90.0,
        "carrying_capacity": 120.0,
        "regeneration_rate": 0.25,
        "collapse_threshold": 10.0,
        "max_harvest_per_turn": 15.0,
        "public_goods_multiplier": 1.8,
        "shock_prob": 0.0,
        "shock_magnitude": 0.0,
        "violation_penalty": 2.0,
    }

    launch = sim_client.post(
        "/api/runs/launch",
        json={"run_id": "launched-ma-commons", "config": cfg, "mock": True, "dry_run": False},
    )
    assert launch.status_code == 202, launch.text
    # K=3 with include_self_play=True, seat_swap=False -> 6 pairs * 2 repeats = 12 matches; 3 players * 3 rounds = 108 calls
    assert launch.json()["expected_counts"]["simulation_matches_expected"] == 12
    assert launch.json()["expected_counts"]["estimated_total_llm_calls"] == 108

    deadline = time.monotonic() + 35.0
    final_status = None
    while time.monotonic() < deadline:
        st_resp = sim_client.get("/api/runs/launched-ma-commons/status")
        assert st_resp.status_code == 200
        final_status = st_resp.json()
        if final_status["status"] == "completed":
            break
        assert final_status["status"] != "failed", f"Multi-agent Commons run failed: {final_status}"
        time.sleep(0.2)

    assert final_status is not None and final_status["status"] == "completed"
    assert final_status["simulation_matches_done"] == 12

    res_body = sim_client.get("/api/runs/launched-ma-commons/results").json()
    assert res_body["opponent_mode"] == "pairwise_tournament"
    assert len(res_body["leaderboard"]) == 3
    # Self-play enabled -> diagonal entries in mean_payoff_matrix are populated floats
    for cid in ("none", "priya", "rohan"):
        assert isinstance(res_body["mean_payoff_matrix"][cid][cid], (int, float))

    matches_payload = sim_client.get("/api/runs/launched-ma-commons/simulation-matches?limit=30").json()
    assert matches_payload["total"] == 12
    raw_dump = json.dumps(matches_payload)
    for forbidden in ("Priya", "priya", "Rohan", "rohan"):
        assert forbidden not in raw_dump

    item0 = matches_payload["items"][0]
    assert item0["game"] == "commons"
    assert item0["is_multi_agent"] is True
    assert len(item0["seated_condition_labels"]) == 3
    r0 = item0["rounds"][0]
    assert r0["pool_before"] is not None and r0["pool_after"] is not None
    assert len(r0["player_actions"]) == 3
    assert all(isinstance(pa["realized_action"], (int, float)) for pa in r0["player_actions"])





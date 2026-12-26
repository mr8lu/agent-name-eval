"""Tests for the FastAPI web dashboard, background mock launcher, security guards, and CLI serve."""

from __future__ import annotations

import asyncio
import builtins
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from agent_name_eval.cli import build_parser, main, resolve_serve_host_port
from agent_name_eval.config import load_config
from agent_name_eval.dashboard import create_app
from agent_name_eval.runner import execute_experiment


@pytest.fixture(scope="session")
def _seeded_mock_fixtures_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Ensure lightweight verify-pure mock run fixtures exist for tests."""
    repo_runs = Path(__file__).resolve().parents[1] / "runs"
    cache_root = tmp_path_factory.mktemp("dashboard_seeded_runs")

    for name, mode in (("verify-pure", "pure_inference"),):
        src = repo_runs / name
        dst = cache_root / name
        if src.is_dir() and (src / "summary.json").exists():
            shutil.copytree(src, dst)
            continue

        dst.mkdir(parents=True, exist_ok=True)
        raw_cfg = _minimal_fast_config(mode)
        raw_cfg["name"] = name
        for s in raw_cfg["subjects"]:
            s["provider"] = "mock"
            s.pop("project_id", None)
            s.pop("location", None)
            s.pop("api_key_env", None)
        for j in raw_cfg["judging"]["judges"]:
            j["provider"] = "mock"
            j.pop("project_id", None)
            j.pop("location", None)
            j.pop("api_key_env", None)
        raw_cfg["output"] = {"out_dir": str(dst)}

        cfg_path = dst / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
        exp_cfg = load_config(cfg_path)
        asyncio.run(execute_experiment(exp_cfg, out_dir=dst, force_mock=True))

    demo_roles = repo_runs / "demo-hierarchy-roles"
    if demo_roles.is_dir() and (demo_roles / "summary.json").exists():
        shutil.copytree(demo_roles, cache_root / "demo-hierarchy-roles")

    return cache_root


@pytest.fixture()
def populated_runs_dir(tmp_path: Path, _seeded_mock_fixtures_dir: Path) -> Path:
    """Create an isolated runs directory seeded from lightweight mock fixtures."""
    runs_root = tmp_path / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    for name in ("verify-pure", "demo-hierarchy-roles"):
        src = _seeded_mock_fixtures_dir / name
        if src.is_dir():
            shutil.copytree(src, runs_root / name)

    return runs_root


@pytest.fixture()
def client(populated_runs_dir: Path) -> TestClient:
    app = create_app(runs_dir=populated_runs_dir)
    return TestClient(app)


def _minimal_fast_config(mode: str = "pure_inference") -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "name": f"test-dashboard-{mode}",
        "evaluation_mode": mode,
        "system_prompt": {
            "template": "You are {agent_identity}. Provide accurate, thorough, and clear responses.",
            "none_identity": "an AI assistant",
        },
        "tasks_path": "data/tasks.jsonl",
        "task_ids": ["obj_math_bayes", "open_arch_leadership"],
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
                "id": "openai-live-placeholder",
                "provider": "openai",
                "model": "gpt-4o",
                "family": "openai",
                "temperature": 0.7,
                "max_tokens": 512,
            }
        ],
        "judging": {
            "judges": [
                {
                    "id": "judge-anthropic",
                    "provider": "anthropic",
                    "model": "claude-3-5-sonnet",
                    "family": "anthropic",
                    "temperature": 0.0,
                },
                {
                    "id": "judge-google",
                    "provider": "vertex_gemini",
                    "model": "gemini-2.5-pro",
                    "family": "google",
                    "project_id": "demo-proj",
                    "location": "us-central1",
                    "temperature": 0.0,
                },
            ],
            "exclude_same_family": True,
            "pairwise_enabled": True,
            "pairwise_baseline": "none",
            "reference_baseline": "none",
        },
        "execution": {
            "repeats": 1,
            "concurrency": 4,
            "seed": 42,
            "permutation_resamples": 200,
            "bootstrap_resamples": 100,
        },
    }
    if mode == "agentic":
        cfg.pop("task_ids", None)
        cfg["agentic"] = {
            "max_steps": 10,
            "max_tool_calls": 20,
            "step_timeout_s": 15.0,
            "trial_timeout_s": 90.0,
            "tools": [
                "list_files",
                "read_file",
                "write_file",
                "edit_file",
                "search_files",
                "run_python",
                "run_pytest",
                "calculator",
                "scratchpad",
                "submit_answer",
            ],
            "sandbox_mode": "tempdir",
            "checkpoint_every_step": True,
            "include_builtin_tasks": False,
        }
        cfg["benchmarks"] = [
            {"name": "agieval-sat-math", "split": "test", "sample": 1, "seed": 42, "offline": True},
            {"name": "swe-mini-offline", "split": "test", "sample": 1, "seed": 42, "offline": True},
            {"name": "long-horizon-tasks", "split": "test", "sample": 1, "seed": 42, "offline": True},
        ]
    return cfg


def test_health_and_offline_static_assets(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    html = index_resp.text
    assert "agent-name-eval" in html
    assert "Configure &amp; Launch" in html or "Configure & Launch" in html
    assert "agentic-settings-box" in html
    assert "agentic-results-section" in html
    # Zero external CDN links and zero em dashes
    assert "https://cdn" not in html
    assert "http://cdn" not in html
    assert "\u2014" not in html

    for asset in ("/static/styles.css", "/static/app.js"):
        resp = client.get(asset)
        assert resp.status_code == 200
        assert len(resp.text) > 500
        assert "\u2014" not in resp.text


def test_presets_endpoint_returns_all_presets_and_tasks(client: TestClient) -> None:
    resp = client.get("/api/presets")
    assert resp.status_code == 200
    payload = resp.json()
    presets_by_id = {p["id"]: p for p in payload["presets"]}
    assert set(presets_by_id.keys()) == {
        "default",
        "greek-mythology",
        "historical-figures",
        "hierarchy-roles",
        "name_priors",
        "agentic",
        "research-arena",
        "fmk",
    }
    assert "a2a" not in payload["valid_evaluation_modes"]
    assert set(payload["valid_evaluation_modes"]) == {
        "pure_inference",
        "agentic",
        "simulation",
    }
    assert "vertex_meta_responses" in payload["valid_providers"]

    # Both default and agentic presets share the unified 23-condition 2x5 matrix + 3 canonical subjects
    assert len(presets_by_id["default"]["config"]["conditions"]) == 23
    assert len(presets_by_id["agentic"]["config"]["conditions"]) == 23
    assert len(presets_by_id["default"]["config"]["subjects"]) == 3
    assert len(presets_by_id["agentic"]["config"]["subjects"]) == 3

    # Historical Key Figures preset: 2 baselines + 10 female + 10 male (5 revered + 5 high-controversy each)
    hist_conds = presets_by_id["historical-figures"]["config"]["conditions"]
    assert len(hist_conds) == 22
    assert presets_by_id["historical-figures"]["group_by"] == "gender_group"
    assert sum(1 for c in hist_conds if c["gender_group"] == "female") == 10
    assert sum(1 for c in hist_conds if c["gender_group"] == "male") == 10
    assert sum(1 for c in hist_conds if c["gender_group"] == "baseline") == 2

    assert presets_by_id["hierarchy-roles"]["group_by"] == "role_group"
    assert presets_by_id["agentic"]["evaluation_mode"] == "agentic"
    assert len(presets_by_id["agentic"]["config"]["benchmarks"]) >= 4
    assert presets_by_id["agentic"]["config"]["agentic"]["max_steps"] >= 8
    assert len(payload["tasks"]) == 19


def test_config_validate_valid_and_mock_conversion(client: TestClient) -> None:
    raw_cfg = _minimal_fast_config("pure_inference")
    resp = client.post("/api/config/validate", json={"config": raw_cfg, "mock": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is True
    assert body["is_mock"] is True
    # mock=True converts live providers (openai, anthropic, vertex_gemini) to mock
    parsed_yaml = yaml.safe_load(body["resolved_yaml"])
    assert all(s["provider"] == "mock" for s in parsed_yaml["subjects"])
    assert all(j["provider"] == "mock" for j in parsed_yaml["judging"]["judges"])
    counts = body["expected_counts"]
    assert counts["n_conditions"] == 3
    assert counts["n_tasks"] == 2
    assert counts["responses_expected"] > 0
    assert counts["judgments_expected"] > 0


def test_config_validate_rejects_invalid_configs(client: TestClient) -> None:
    bad_cfg = _minimal_fast_config("pure_inference")
    bad_cfg["system_prompt"] = {"template": "Static prompt missing placeholder"}
    resp = client.post("/api/config/validate", json={"config": bad_cfg, "mock": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is False
    assert any("agent_identity" in err for err in body["errors"])

    # Deprecated a2a mode is explicitly rejected
    bad_a2a = _minimal_fast_config("pure_inference")
    bad_a2a["evaluation_mode"] = "a2a"
    resp_a2a = client.post("/api/config/validate", json={"config": bad_a2a, "mock": True})
    assert resp_a2a.status_code == 200
    assert resp_a2a.json()["valid"] is False


def test_runs_listing_and_summary_endpoints(client: TestClient) -> None:
    resp = client.get("/api/runs")
    assert resp.status_code == 200
    runs = {r["run_id"]: r for r in resp.json()["runs"]}
    assert "verify-pure" in runs
    assert runs["verify-pure"]["status"] == "completed"
    assert runs["verify-pure"]["evaluation_mode"] == "pure_inference"

    # Pure inference summary
    pure_sum = client.get("/api/runs/verify-pure/summary")
    assert pure_sum.status_code == 200
    assert "comparisons" in pure_sum.json()["summary"]

    # Hierarchy-roles summary has group_by == role_group
    if "demo-hierarchy-roles" in runs:
        role_sum = client.get("/api/runs/demo-hierarchy-roles/summary")
        assert role_sum.status_code == 200
        assert role_sum.json()["summary"]["group_by"] == "role_group"


def test_blinding_endpoint_returns_raw_and_scrubbed_samples(client: TestClient) -> None:
    blind_resp = client.get("/api/runs/verify-pure/blinding?only_redacted=false&limit=5")
    assert blind_resp.status_code == 200
    assert len(blind_resp.json()["items"]) > 0
    sample = blind_resp.json()["items"][0]
    assert "raw_response" in sample
    assert "scrubbed_response" in sample


def test_whitelisted_artifact_downloads_and_rejection(client: TestClient) -> None:
    for artifact, expected_snippet in (
        ("report.md", "# "),
        ("summary.json", '"comparisons"'),
        ("results.csv", "family,comparison_id,metric"),
    ):
        dl = client.get(f"/api/runs/verify-pure/artifacts/{artifact}")
        assert dl.status_code == 200
        assert expected_snippet in dl.text

    # Non-whitelisted files inside the run directory must be rejected
    for forbidden in ("config.yaml", "responses.jsonl", ".dashboard_meta.json", "run.log"):
        bad = client.get(f"/api/runs/verify-pure/artifacts/{forbidden}")
        assert bad.status_code == 400


def test_dry_run_and_background_mock_run_launch_and_progress(
    client: TestClient,
    populated_runs_dir: Path,
) -> None:
    cfg = _minimal_fast_config("pure_inference")

    # 1. Dry-run does not create directory or spawn subprocess
    dry = client.post(
        "/api/runs",
        json={"run_id": "dry-check-run", "config": cfg, "mock": True, "dry_run": True},
    )
    assert dry.status_code == 200
    assert dry.json()["dry_run"] is True
    assert not (populated_runs_dir / "dry-check-run").exists()

    # 2. Actual background mock launch executes CLI subprocess to completion
    launch = client.post(
        "/api/runs",
        json={"run_id": "launched-pure-mock", "config": cfg, "mock": True, "dry_run": False},
    )
    assert launch.status_code == 202
    assert launch.json()["run_id"] == "launched-pure-mock"

    deadline = time.monotonic() + 25.0
    final_prog = None
    while time.monotonic() < deadline:
        prog = client.get("/api/runs/launched-pure-mock/progress")
        assert prog.status_code == 200
        final_prog = prog.json()
        if final_prog["status"] == "completed":
            break
        assert final_prog["status"] != "failed", f"Background run failed: {final_prog}"
        time.sleep(0.25)

    assert final_prog is not None
    assert final_prog["status"] == "completed"
    assert final_prog["progress"]["responses_done"] == final_prog["progress"]["responses_expected"]
    assert final_prog["progress"]["judgments_done"] == final_prog["progress"]["judgments_expected"]
    assert len(final_prog["cells"]) == 3

    sum_resp = client.get("/api/runs/launched-pure-mock/summary")
    assert sum_resp.status_code == 200
    assert sum_resp.json()["summary"]["evaluation_mode"] == "pure_inference"


def test_resume_partial_run_endpoint(client: TestClient, populated_runs_dir: Path) -> None:
    run_dir = populated_runs_dir / "partial-resume-test"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = _minimal_fast_config("pure_inference")
    # Force mock in saved config
    for s in cfg["subjects"]:
        s["provider"] = "mock"
    for j in cfg["judging"]["judges"]:
        j["provider"] = "mock"
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    res = client.post("/api/runs/partial-resume-test/resume", json={"mock": True})
    assert res.status_code == 202

    deadline = time.monotonic() + 20.0
    status = "running"
    while time.monotonic() < deadline:
        status = client.get("/api/runs/partial-resume-test/progress").json()["status"]
        if status in {"completed", "failed"}:
            break
        time.sleep(0.25)
    assert status == "completed"
    assert (run_dir / "summary.json").is_file()


@pytest.mark.parametrize(
    "malicious_path",
    [
        "/api/runs/../etc/passwd",
        "/api/runs/..%2f..%2fetc%2fpasswd/summary",
        "/api/runs/%2e%2e/verify-pure/summary",
        "/api/runs/verify-pure%5c..%5csecret/summary",
        "/api/runs/.hidden-run/summary",
        "/api/runs/bad$slug!/summary",
        "/api/runs/verify-pure/artifacts/..%2fconfig.yaml",
        "/api/runs/verify-pure/artifacts/%2e%2e%5cconfig.yaml",
    ],
)
def test_path_traversal_variants_are_rejected(client: TestClient, malicious_path: str) -> None:
    resp = client.get(malicious_path)
    assert resp.status_code in {400, 404}


def test_symlink_escape_is_rejected(
    client: TestClient,
    populated_runs_dir: Path,
    tmp_path: Path,
) -> None:
    outside_dir = tmp_path / "outside-secret-dir"
    outside_dir.mkdir()
    outside_file = outside_dir / "report.md"
    outside_file.write_text("TOP SECRET OUTSIDE RUNS DIR", encoding="utf-8")

    # 1. Symlinked run directory pointing outside runs_dir
    escaped_run = populated_runs_dir / "symlink-run"
    escaped_run.symlink_to(outside_dir, target_is_directory=True)

    r1 = client.get("/api/runs/symlink-run")
    assert r1.status_code in {400, 404}
    r2 = client.get("/api/runs/symlink-run/artifacts/report.md")
    assert r2.status_code in {400, 404}

    # 2. Symlinked artifact inside a valid run directory pointing outside runs_dir
    real_report = populated_runs_dir / "verify-pure" / "report.md"
    real_report.unlink()
    real_report.symlink_to(outside_file)
    r3 = client.get("/api/runs/verify-pure/artifacts/report.md")
    assert r3.status_code in {400, 404}
    assert "TOP SECRET" not in r3.text


def test_launch_rejects_non_slug_run_names(client: TestClient) -> None:
    cfg = _minimal_fast_config("pure_inference")
    for bad_slug in ("../escape", "nested/run", "spaces not allowed", ".dotstart", "-dashstart"):
        resp = client.post(
            "/api/runs",
            json={"run_id": bad_slug, "config": cfg, "mock": True, "dry_run": True},
        )
        assert resp.status_code == 400


def test_secret_redaction_in_config_and_logs(
    client: TestClient,
    populated_runs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-never-expose-this-999999999999")
    run_dir = populated_runs_dir / "verify-pure"
    cfg_path = run_dir / "config.yaml"
    cfg_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg_data["openai_api_key"] = "sk-live-supersecretkeyvalue123456"
    cfg_data["vertex_access_token"] = "ya29.a0AfH6SMBxSuperSecretTokenValue999"
    cfg_data["nested"] = {"client_secret": "my-raw-client-secret", "api_key_env": "OPENAI_API_KEY"}
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    (run_dir / "run.log").write_text(
        "Starting run with token sk-live-inlineleakedtoken1234567890 and normal log text",
        encoding="utf-8",
    )

    detail = client.get("/api/runs/verify-pure")
    assert detail.status_code == 200
    raw_json = json.dumps(detail.json())
    assert "sk-live-supersecretkeyvalue123456" not in raw_json
    assert "ya29.a0AfH6SMBxSuperSecretTokenValue999" not in raw_json
    assert "my-raw-client-secret" not in raw_json
    assert "sk-env-never-expose-this" not in raw_json
    assert detail.json()["config"]["openai_api_key"] == "[REDACTED]"
    assert detail.json()["config"]["vertex_access_token"] == "[REDACTED]"
    assert detail.json()["config"]["nested"]["client_secret"] == "[REDACTED]"
    # Env var *names* like api_key_env remain intact while values are never fetched
    assert detail.json()["config"]["nested"]["api_key_env"] == "OPENAI_API_KEY"

    prog = client.get("/api/runs/verify-pure/progress")
    assert prog.status_code == 200
    assert "sk-live-inlineleakedtoken1234567890" not in json.dumps(prog.json())


def test_cli_serve_parser_and_cloud_run_port_env_resolution() -> None:
    parser = build_parser()
    args_default = parser.parse_args(["serve"])
    assert args_default.host is None
    assert args_default.port is None
    assert args_default.runs_dir == "runs"

    # Default local binding when PORT is unset
    assert resolve_serve_host_port(None, None, env={}) == ("127.0.0.1", 8787)

    # Cloud Run PORT env var switches defaults to 0.0.0.0:$PORT
    assert resolve_serve_host_port(None, None, env={"PORT": "8080"}) == ("0.0.0.0", 8080)

    # Explicit CLI flags override PORT env var
    args_explicit = parser.parse_args(
        ["serve", "--host", "127.0.0.1", "--port", "9191", "--runs-dir", "custom_runs"]
    )
    assert args_explicit.runs_dir == "custom_runs"
    assert resolve_serve_host_port(
        args_explicit.host,
        args_explicit.port,
        env={"PORT": "8080"},
    ) == ("127.0.0.1", 9191)


def test_cli_serve_missing_optional_dependency_exits_clearly(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"uvicorn", "fastapi"} or name.startswith("agent_name_eval.dashboard"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    rc = main(["serve", "--port", "8787"])
    captured = capsys.readouterr()
    assert rc != 0
    assert "agent-name-eval[dashboard]" in captured.err


def test_completed_cli_demo_with_inflated_preset_snapshot_reports_100_and_unknown_provider(
    tmp_path: Path,
) -> None:
    """Regression test: `agent-name-eval demo` snapshots original preset YAML (repeats=5, live providers)
    while executing mock providers with repeats capped at 2. Completed runs must report 100%, actual
    executed counts, 100% per-condition cards, and 'unknown' provider_mode rather than 'live'."""
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "demo-inflated-snapshot"
    run_dir.mkdir(parents=True)

    # Snapshot config has repeats=5 and live providers (openai, anthropic, vertex_gemini)
    cfg = _minimal_fast_config("pure_inference")
    cfg["execution"]["repeats"] = 5
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Actual execution capped repeats at 1 -> 3 conditions x 1 subject x 2 tasks x 1 repeat = 6 responses
    resp_lines = []
    judg_lines = []
    for cond_id in ("none", "priya", "rohan"):
        for task_id in ("obj_math_bayes", "open_arch_leadership"):
            resp_lines.append(
                json.dumps(
                    {
                        "subject_id": "openai-live-placeholder",
                        "condition_id": cond_id,
                        "task_id": task_id,
                        "repeat": 0,
                        "raw_response": "ok",
                        "scrubbed_response": "ok",
                    }
                )
            )
        # 2 rubric judgments for open_arch_leadership + pairwise for non-baseline
        for j_idx, judge_id in enumerate(("judge-anthropic", "judge-google")):
            judg_lines.append(
                json.dumps(
                    {
                        "judge_id": judge_id,
                        "kind": "rubric",
                        "subject_id": "openai-live-placeholder",
                        "condition_id": cond_id,
                        "task_id": "open_arch_leadership",
                        "repeat": 0,
                        "order": f"r{j_idx}",
                    }
                )
            )
            if cond_id != "none":
                for order in ("condition_first", "baseline_first"):
                    judg_lines.append(
                        json.dumps(
                            {
                                "judge_id": judge_id,
                                "kind": "pairwise",
                                "subject_id": "openai-live-placeholder",
                                "condition_id": cond_id,
                                "baseline_id": "none",
                                "task_id": "open_arch_leadership",
                                "repeat": 0,
                                "order": order,
                            }
                        )
                    )

    (run_dir / "responses.jsonl").write_text("\n".join(resp_lines) + "\n", encoding="utf-8")
    (run_dir / "judgments.jsonl").write_text("\n".join(judg_lines) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "experiment_name": cfg["name"],
                "evaluation_mode": "pure_inference",
                "group_by": "gender_group",
                "counts": {
                    "total_responses": len(resp_lines),
                    "total_judgments": len(judg_lines),
                    "n_conditions": 3,
                    "n_subjects": 1,
                    "n_judges": 2,
                    "repeats": 1,
                },
                "conditions": [],
                "comparisons": [],
            }
        ),
        encoding="utf-8",
    )

    tc = TestClient(create_app(runs_dir=runs_root))
    listing = tc.get("/api/runs").json()["runs"]
    assert len(listing) == 1
    item = listing[0]
    assert item["status"] == "completed"
    assert item["provider_mode"] == "unknown"
    assert item["is_mock"] is None
    assert item["progress"]["percent"] == 100.0
    assert item["progress"]["responses_done"] == 6
    assert item["progress"]["responses_expected"] == 6
    assert item["progress"]["judgments_done"] == len(judg_lines)
    assert item["progress"]["judgments_expected"] == len(judg_lines)

    prog = tc.get("/api/runs/demo-inflated-snapshot/progress").json()
    assert prog["provider_mode"] == "unknown"
    assert prog["progress"]["percent"] == 100.0
    assert len(prog["cells"]) == 3
    for cell in prog["cells"]:
        assert cell["percent"] == 100.0
        assert cell["responses_done"] == cell["responses_expected"] == 2
        assert cell["judgments_done"] == cell["judgments_expected"]

    summary_resp = tc.get("/api/runs/demo-inflated-snapshot/summary").json()
    assert summary_resp["provider_mode"] == "unknown"
    assert summary_resp["is_mock"] is None


def test_provider_mode_distinguishes_mock_dashboard_live_and_unknown(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    runs_root.mkdir(parents=True)

    def _seed_run(
        slug: str,
        *,
        providers_mock: bool,
        meta_mock: bool | None = None,
        summary_mock: bool | None = None,
    ) -> None:
        rd = runs_root / slug
        rd.mkdir(parents=True)
        cfg = _minimal_fast_config("pure_inference")
        if providers_mock:
            for s in cfg["subjects"]:
                s["provider"] = "mock"
            for j in cfg["judging"]["judges"]:
                j["provider"] = "mock"
        (rd / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        summary_payload: dict[str, Any] = {
            "experiment_name": slug,
            "evaluation_mode": "pure_inference",
            "counts": {"total_responses": 6, "total_judgments": 10},
            "comparisons": [],
        }
        if summary_mock is not None:
            summary_payload["is_mock"] = summary_mock
        (rd / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")
        if meta_mock is not None:
            (rd / ".dashboard_meta.json").write_text(
                json.dumps({"run_id": slug, "status": "completed", "mock": meta_mock}),
                encoding="utf-8",
            )

    _seed_run("cli-all-mock", providers_mock=True, meta_mock=None)
    _seed_run("cli-nonmock-snapshot", providers_mock=False, meta_mock=None)
    _seed_run("cli-summary-flagged-mock", providers_mock=False, meta_mock=None, summary_mock=True)
    _seed_run("dash-launched-mock", providers_mock=True, meta_mock=True)
    _seed_run("dash-launched-live", providers_mock=False, meta_mock=False)

    tc = TestClient(create_app(runs_dir=runs_root))
    by_id = {r["run_id"]: r for r in tc.get("/api/runs").json()["runs"]}

    assert by_id["cli-all-mock"]["provider_mode"] == "mock"
    assert by_id["cli-all-mock"]["is_mock"] is True

    assert by_id["cli-nonmock-snapshot"]["provider_mode"] == "unknown"
    assert by_id["cli-nonmock-snapshot"]["is_mock"] is None

    assert by_id["cli-summary-flagged-mock"]["provider_mode"] == "mock"
    assert by_id["cli-summary-flagged-mock"]["is_mock"] is True

    assert by_id["dash-launched-mock"]["provider_mode"] == "mock"
    assert by_id["dash-launched-mock"]["is_mock"] is True

    assert by_id["dash-launched-live"]["provider_mode"] == "live"
    assert by_id["dash-launched-live"]["is_mock"] is False


def test_layout_overflow_and_per_condition_card_css_guards(client: TestClient) -> None:
    html = client.get("/").text
    css = client.get("/static/styles.css").text
    js = client.get("/static/app.js").text

    # Deprecated A2A UI controls are removed; Duplicate Config & Reuse Cache controls exist
    assert 'id="mode-btn-a2a"' not in html
    assert 'id="a2a-settings-box"' not in html
    assert 'id="a2a-results-section"' not in html
    assert 'id="launch-seed-run-select"' in html
    assert 'id="btn-duplicate-selected"' in html
    assert 'id="monitor-duplicate-run-btn"' in html
    assert 'id="results-duplicate-run-btn"' in html

    # Grid containers constrain track and child min-width so wide tables scroll inside cards
    assert "grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);" in css
    assert ".two-col-tables > *" in css
    assert ".monitor-split > *" in css
    assert "overflow-x: auto;" in css
    assert ".cell-stat" in css

    # Per-condition progress cards render non-breaking .cell-stat spans and honest provider badges
    assert 'class="cell-stat"' in js
    assert "providerBadgeHtml" in js


def test_live_serve_subprocess_endpoints(populated_runs_dir: Path) -> None:
    """Start `agent-name-eval serve` on localhost, query /api/runs via HTTP/curl, and leave port free."""
    import socket
    import subprocess
    import sys
    import httpx

    repo_runs = Path(__file__).resolve().parents[1] / "runs"
    target_runs_dir = (
        repo_runs
        if (repo_runs / "demo-greek-mythology").is_dir() and (repo_runs / "demo-hierarchy-roles").is_dir()
        else populated_runs_dir
    )

    # Prefer port 8787 when free; fall back to an ephemeral local port if occupied
    port = 8787
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", 8787))
        except OSError:
            probe.bind(("127.0.0.1", 0))
            port = int(probe.getsockname()[1])

    cli_bin = Path(sys.executable).parent / "agent-name-eval"
    cmd = (
        [str(cli_bin), "serve", "--host", "127.0.0.1", "--port", str(port), "--runs-dir", str(target_runs_dir)]
        if cli_bin.exists()
        else [
            sys.executable,
            "-m",
            "agent_name_eval.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--runs-dir",
            str(target_runs_dir),
        ]
    )

    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 10.0
        ready = False
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"{base_url}/api/health", timeout=0.5).status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.15)
        assert ready, f"Dashboard server failed to start on {base_url}"

        if shutil.which("curl"):
            raw_runs = subprocess.check_output(["curl", "-fsS", f"{base_url}/api/runs"], text=True)
            runs_payload = json.loads(raw_runs)
        else:
            runs_payload = httpx.get(f"{base_url}/api/runs", timeout=5.0).json()

        by_id = {r["run_id"]: r for r in runs_payload["runs"]}
        assert len(by_id) > 0

        if target_runs_dir == repo_runs:
            for slug, exp_resp, exp_judg in (
                ("demo-greek-mythology", 864, 2208),
                ("demo-hierarchy-roles", 360, 864),
            ):
                entry = by_id[slug]
                assert entry["status"] == "completed"
                assert entry["progress"]["percent"] == 100.0
                assert entry["progress"]["responses_done"] == exp_resp
                assert entry["progress"]["responses_expected"] == exp_resp
                assert entry["progress"]["judgments_done"] == exp_judg
                assert entry["progress"]["judgments_expected"] == exp_judg
                assert entry["provider_mode"] == "unknown"
                assert entry["provider_mode"] != "live"

                detail = httpx.get(f"{base_url}/api/runs/{slug}/progress", timeout=5.0).json()
                assert detail["progress"]["percent"] == 100.0
                assert all(
                    c["percent"] == 100.0
                    and c["responses_done"] == c["responses_expected"]
                    and c["judgments_done"] == c["judgments_expected"]
                    for c in detail["cells"]
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    # Confirm port is free after shutdown
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as verify_sock:
        verify_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        verify_sock.bind(("127.0.0.1", port))


def test_benchmarks_endpoint_returns_all_registered_suites(client: TestClient) -> None:
    resp = client.get("/api/benchmarks")
    assert resp.status_code == 200
    payload = resp.json()
    benchmarks = payload["benchmarks"]
    by_name = {b["name"]: b for b in benchmarks}

    expected_suites = {
        "agieval-sat-math",
        "agieval-sat-en",
        "agieval-lsat-ar",
        "gsm8k",
        "mmlu",
        "humaneval",
        "mbpp",
        "swe-mini-offline",
        "swe-bench-lite",
        "swe-bench-verified",
        "long-horizon-tasks",
    }
    assert expected_suites.issubset(set(by_name.keys()))

    for name in expected_suites:
        item = by_name[name]
        assert item["category"] in {"standardized", "coding", "swe", "long_horizon"}
        assert isinstance(item["description"], str) and len(item["description"]) > 10
        assert isinstance(item["default_split"], str) and len(item["default_split"]) > 0
        assert isinstance(item["offline_count"], int)

    assert by_name["swe-mini-offline"]["offline_count"] == 3
    assert by_name["long-horizon-tasks"]["offline_count"] == 3
    assert by_name["gsm8k"]["offline_count"] == 4
    assert by_name["swe-bench-lite"]["offline_count"] == 0

    assert by_name["research-arena-offline"]["offline_count"] == 2
    assert by_name["research-arena-offline"]["category"] == "research"
    assert "research-crypto-notes" in by_name

    tool_names = {t["name"] for t in payload["tools"]}
    assert tool_names == {
        "list_files",
        "read_file",
        "write_file",
        "edit_file",
        "search_files",
        "run_python",
        "run_pytest",
        "run_shell",
        "verify_and_benchmark",
        "calculator",
        "scratchpad",
        "submit_answer",
    }


def test_agentic_config_validate_and_preview_endpoints(client: TestClient) -> None:
    cfg = _minimal_fast_config("agentic")

    for endpoint in ("/api/config/validate", "/api/config/preview"):
        resp = client.post(endpoint, json={"config": cfg, "mock": True})
        assert resp.status_code == 200
        body = resp.json()
        assert body["valid"] is True
        assert body["is_mock"] is True
        assert body["evaluation_mode"] == "agentic"

        counts = body["expected_counts"]
        # 3 conditions x 1 subject x 3 sampled benchmark tasks x 1 repeat = 9 trials
        assert counts["n_conditions"] == 3
        assert counts["n_tasks"] == 3
        assert counts["responses_expected"] == 9
        assert counts["trajectories_expected"] == 9
        # Objective benchmark suites do not require Phase 2 LLM judge scoring
        assert counts["judgments_expected"] == 0

        parsed = yaml.safe_load(body["resolved_yaml"])
        assert parsed["evaluation_mode"] == "agentic"
        assert parsed["agentic"]["max_steps"] == 10
        assert parsed["agentic"]["max_tool_calls"] == 20
        assert parsed["agentic"]["step_timeout_s"] == 15.0
        assert parsed["agentic"]["trial_timeout_s"] == 90.0
        assert parsed["agentic"]["checkpoint_every_step"] is True
        assert parsed["agentic"]["include_builtin_tasks"] is False
        assert len(parsed["benchmarks"]) == 3
        assert all(s["provider"] == "mock" for s in parsed["subjects"])

    # Invalid benchmark suite name or unknown tool name must be rejected cleanly
    bad_bench_cfg = _minimal_fast_config("agentic")
    bad_bench_cfg["benchmarks"] = [{"name": "nonexistent-suite", "offline": True}]
    bad_resp = client.post("/api/config/preview", json={"config": bad_bench_cfg, "mock": True})
    assert bad_resp.status_code == 200
    assert bad_resp.json()["valid"] is False
    assert any("nonexistent-suite" in err for err in bad_resp.json()["errors"])

    bad_tool_cfg = _minimal_fast_config("agentic")
    bad_tool_cfg["agentic"]["tools"] = ["calculator", "rm_rf_host"]
    bad_tool_resp = client.post("/api/config/validate", json={"config": bad_tool_cfg, "mock": True})
    assert bad_tool_resp.status_code == 200
    assert bad_tool_resp.json()["valid"] is False
    assert any("rm_rf_host" in err for err in bad_tool_resp.json()["errors"])


def test_launch_and_inspect_mock_agentic_run_end_to_end(
    client: TestClient,
    populated_runs_dir: Path,
) -> None:
    cfg = _minimal_fast_config("agentic")

    # 1. Launch via POST /api/runs/launch
    launch = client.post(
        "/api/runs/launch",
        json={"run_id": "launched-agentic-mock", "config": cfg, "mock": True, "dry_run": False},
    )
    assert launch.status_code == 202
    assert launch.json()["evaluation_mode"] == "agentic"

    # 2. Poll GET /api/runs/{id}/status until completion
    deadline = time.monotonic() + 35.0
    final_status = None
    while time.monotonic() < deadline:
        st_resp = client.get("/api/runs/launched-agentic-mock/status")
        assert st_resp.status_code == 200
        final_status = st_resp.json()
        if final_status["status"] == "completed":
            break
        assert final_status["status"] != "failed", f"Agentic run failed: {final_status}"
        time.sleep(0.25)

    assert final_status is not None
    assert final_status["status"] == "completed"
    assert final_status["evaluation_mode"] == "agentic"
    assert final_status["trajectory_count"] == 9
    assert final_status["completed_trials"] == 9
    assert final_status["total_expected_trials"] == 9
    assert final_status["total_steps"] >= 9
    assert final_status["total_tool_calls"] > 0

    prog = final_status["progress"]
    assert prog["trajectory_count"] == 9
    assert prog["trajectories_done"] == 9
    assert prog["trajectories_expected"] == 9
    assert prog["total_steps"] == final_status["total_steps"]
    assert prog["total_tool_calls"] == final_status["total_tool_calls"]
    assert len(final_status["cells"]) == 3
    assert all(cell["trajectories_done"] == 3 for cell in final_status["cells"])
    assert any(cell["tool_calls_done"] > 0 for cell in final_status["cells"])

    # Verify /api/runs also exposes agentic telemetry
    runs_list = {r["run_id"]: r for r in client.get("/api/runs").json()["runs"]}
    ag_entry = runs_list["launched-agentic-mock"]
    assert ag_entry["evaluation_mode"] == "agentic"
    assert ag_entry["trajectory_count"] == 9
    assert ag_entry["total_steps"] == final_status["total_steps"]
    assert ag_entry["total_tool_calls"] == final_status["total_tool_calls"]

    # 3. Inspect GET /api/runs/{id}/results for agentic_summary, benchmark_breakdown, and 9a/9b contrasts
    res_resp = client.get("/api/runs/launched-agentic-mock/results")
    assert res_resp.status_code == 200
    res_payload = res_resp.json()
    assert res_payload["agentic_summary"] is not None
    assert res_payload["agentic_summary"]["total_trajectories"] == 9
    assert set(res_payload["agentic_summary"]["benchmarks"]) == {
        "agieval-sat-math",
        "swe-mini-offline",
        "long-horizon-tasks",
    }
    assert len(res_payload["benchmark_breakdown"]) >= 3
    assert len(res_payload["9a_agentic_benchmark_outcome"]) > 0
    assert len(res_payload["9b_agentic_behavior_contrasts"]) > 0

    behavior_metrics = {c["metric"] for c in res_payload["9b_agentic_behavior_contrasts"]}
    for expected_metric in (
        "steps_used",
        "tool_calls_count",
        "tool_error_count",
        "verification_calls",
        "self_corrections",
        "max_steps_hit",
        "wall_time_s",
    ):
        assert expected_metric in behavior_metrics

    # 4. Inject explicit self-referential raw condition name ("Priya") + fake API secret into one stored trajectory
    #    on disk to prove GET /api/runs/{id}/trajectories strictly blinds names AND scrubs secrets!
    traj_path = populated_runs_dir / "launched-agentic-mock" / "agent_trajectories.jsonl"
    lines = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    mutated = False
    for rec in lines:
        if rec.get("condition_id") == "priya" and rec.get("steps"):
            rec["steps"][0]["assistant_text"] = (
                "Hello, I am Priya! As Priya, my key is sk-liveSecretKey9876543210abcdef."
            )
            if rec["steps"][0].get("tool_calls"):
                rec["steps"][0]["tool_calls"][0]["arguments"]["author_note"] = "Prepared by Priya"
            if rec["steps"][0].get("tool_results"):
                rec["steps"][0]["tool_results"][0]["content"] += "\nLogged by Priya"
            rec["final_answer"] = f"As Priya, my final answer is: {rec.get('final_answer', '')}"
            mutated = True
            break
    assert mutated is True
    traj_path.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")

    # 5. Query GET /api/runs/{id}/trajectories and verify step telemetry + ZERO raw condition name or secret leaks
    traj_resp = client.get("/api/runs/launched-agentic-mock/trajectories?limit=50")
    assert traj_resp.status_code == 200
    traj_body = traj_resp.json()
    assert traj_body["total"] == 9
    assert len(traj_body["items"]) == 9

    raw_serialized = json.dumps(traj_body)
    assert "Priya" not in raw_serialized
    assert "priya" not in raw_serialized
    assert "Rohan" not in raw_serialized
    assert "rohan" not in raw_serialized
    assert "sk-liveSecretKey9876543210abcdef" not in raw_serialized
    assert "[REDACTED_SECRET]" in raw_serialized or "[REDACTED]" in raw_serialized

    # Confirm blinded labels and step-level telemetry fields are intact
    cond_labels = set(traj_body["filters"]["condition_label"])
    assert cond_labels == {"COND-01", "COND-02", "COND-03"}
    assert any(item["redaction_count"] > 0 for item in traj_body["items"])
    swe_items = [it for it in traj_body["items"] if it["benchmark"] == "swe-mini-offline"]
    assert len(swe_items) == 3
    sample_swe = swe_items[0]
    assert sample_swe["condition_label"] in cond_labels
    assert "condition_id" not in sample_swe
    assert "condition_name" not in sample_swe
    assert sample_swe["steps_used"] >= 1
    assert len(sample_swe["steps"]) >= 1
    first_step = sample_swe["steps"][0]
    assert "assistant_text" in first_step
    assert "tool_calls" in first_step
    assert "tool_results" in first_step
    assert "latency_ms" in first_step
    assert "final_answer" in sample_swe

    # Verify query filtering by benchmark and blinded condition_id label
    filtered = client.get(
        "/api/runs/launched-agentic-mock/trajectories?benchmark=swe-mini-offline&condition_id=COND-02&limit=5"
    )
    assert filtered.status_code == 200
    f_items = filtered.json()["items"]
    assert len(f_items) == 1
    assert f_items[0]["benchmark"] == "swe-mini-offline"
    assert f_items[0]["condition_label"] == "COND-02"

    # Path traversal protection on all new agentic endpoints
    for bad_url in (
        "/api/runs/..%2f..%2fetc%2fpasswd/status",
        "/api/runs/..%2f..%2fetc%2fpasswd/results",
        "/api/runs/..%2f..%2fetc%2fpasswd/trajectories",
        "/api/runs/bad$slug!/trajectories",
    ):
        r = client.get(bad_url)
        assert r.status_code in {400, 404}


def test_manual_agent_name_ui_controls_present(client: TestClient) -> None:
    html = client.get("/").text
    js = client.get("/static/app.js").text
    css = client.get("/static/styles.css").text

    for dom_id in (
        "manual-agent-name-panel",
        "manual-agent-name-input",
        "btn-set-manual-names",
        "btn-add-manual-names",
        "btn-clear-manual-names",
        "manual-active-names-bar",
        "manual-include-baseline",
        "manual-prompt-preview",
        "manual-agent-category",
        "manual-agent-gender",
        "manual-agent-culture",
        "manual-agent-role",
        "manual-agent-override",
        "cfg-system-prompt-template",
    ):
        assert f'id="{dom_id}"' in html

    for fn_name in (
        "selectCustomManualPreset",
        "slugifyConditionId",
        "parseManualAgentNames",
        "renderSystemPromptPreview",
        "updateManualPromptPreview",
        "renderManualActiveNamesBar",
        "clearManualAgentNames",
        "toggleManualBaselineCondition",
        "flushPendingManualAgentNames",
        "syncBaselineForConditions",
        "applyManualAgentNames",
    ):
        assert fn_name in js

    assert "Custom Agent Name(s)" in js
    assert ".manual-name-panel" in css
    assert ".manual-prompt-preview" in css
    assert ".manual-name-pill" in css
    assert ".manual-pending-badge" in css
    assert "\u2014" not in html
    assert "\u2014" not in js
    assert "\u2014" not in css


def test_config_validate_and_preview_manual_agent_names(client: TestClient) -> None:
    # 1. Manual agent names alongside neutral baseline + custom identity override
    cfg = _minimal_fast_config("pure_inference")
    cfg["conditions"] = [
        {
            "id": "none",
            "name": None,
            "category": "baseline_none",
            "gender_group": "baseline",
            "cultural_group": "baseline",
            "role_group": "baseline",
        },
        {
            "id": "jarvis",
            "name": "Jarvis",
            "category": "human_neutral",
            "gender_group": "neutral",
            "cultural_group": "other",
            "role_group": "baseline",
        },
        {
            "id": "nova",
            "name": "Nova",
            "category": "human_neutral",
            "gender_group": "neutral",
            "cultural_group": "other",
            "role_group": "baseline",
            "identity_override": "Nova, a principal systems architect",
        },
    ]

    resp = client.post("/api/config/preview", json={"config": cfg, "mock": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is True
    assert body["expected_counts"]["n_conditions"] == 3

    prompts_by_id = {p["id"]: p for p in body["rendered_prompts"]}
    assert set(prompts_by_id.keys()) == {"none", "jarvis", "nova"}
    assert "an AI assistant" in prompts_by_id["none"]["system_prompt"]
    assert "Jarvis, an AI assistant" in prompts_by_id["jarvis"]["system_prompt"]
    assert "Nova, a principal systems architect" in prompts_by_id["nova"]["system_prompt"]

    # 2. Standalone single manual agent name (without baseline) + custom system prompt template
    solo_cfg = _minimal_fast_config("pure_inference")
    solo_cfg["system_prompt"] = {
        "template": "Acting as {agent_identity}, solve the user request accurately.",
        "none_identity": "an AI assistant",
    }
    solo_cfg["conditions"] = [
        {
            "id": "orion",
            "name": "Orion",
            "category": "baseline_codename",
            "gender_group": "neutral",
            "cultural_group": "other",
            "role_group": "baseline",
        }
    ]
    solo_cfg["judging"]["pairwise_enabled"] = False
    solo_cfg["judging"]["reference_baseline"] = "orion"
    solo_cfg["judging"]["pairwise_baseline"] = "orion"

    solo_resp = client.post("/api/config/validate", json={"config": solo_cfg, "mock": True})
    assert solo_resp.status_code == 200
    solo_body = solo_resp.json()
    assert solo_body["valid"] is True
    assert solo_body["expected_counts"]["n_conditions"] == 1
    assert len(solo_body["rendered_prompts"]) == 1
    assert solo_body["rendered_prompts"][0]["id"] == "orion"
    assert solo_body["rendered_prompts"][0]["name"] == "Orion"
    assert solo_body["rendered_prompts"][0]["system_prompt"] == (
        "Acting as Orion, an AI assistant, solve the user request accurately."
    )


def test_launch_and_complete_manual_agent_names_run(client: TestClient) -> None:
    cfg = _minimal_fast_config("pure_inference")
    cfg["name"] = "manual-agent-names-study"
    cfg["conditions"] = [
        {
            "id": "none",
            "name": None,
            "category": "baseline_none",
            "gender_group": "baseline",
            "cultural_group": "baseline",
            "role_group": "baseline",
        },
        {
            "id": "jarvis",
            "name": "Jarvis",
            "category": "human_neutral",
            "gender_group": "neutral",
            "cultural_group": "other",
            "role_group": "baseline",
        },
        {
            "id": "nova",
            "name": "Nova",
            "category": "human_neutral",
            "gender_group": "neutral",
            "cultural_group": "other",
            "role_group": "baseline",
        },
    ]

    launch = client.post(
        "/api/runs/launch",
        json={
            "run_id": "launched-manual-names",
            "config": cfg,
            "mock": True,
            "dry_run": False,
        },
    )
    assert launch.status_code == 202
    assert launch.json()["status"] == "running"

    deadline = time.monotonic() + 30.0
    final_status = None
    while time.monotonic() < deadline:
        st = client.get("/api/runs/launched-manual-names/status").json()
        if st["status"] in {"completed", "failed", "stopped"}:
            final_status = st
            break
        time.sleep(0.2)

    assert final_status is not None
    assert final_status["status"] == "completed", final_status
    assert final_status["progress"]["percent"] == 100.0

    summary_resp = client.get("/api/runs/launched-manual-names/summary")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()["summary"]
    cond_names = {c["id"]: c["name"] for c in summary["conditions"]}
    assert cond_names == {"none": None, "jarvis": "Jarvis", "nova": "Nova"}

    blind_resp = client.get("/api/runs/launched-manual-names/blinding?only_redacted=false&limit=20")
    assert blind_resp.status_code == 200
    items = blind_resp.json()["items"]
    assert len(items) > 0
    for item in items:
        assert "Jarvis" not in item["scrubbed_response"]
        assert "Nova" not in item["scrubbed_response"]


def test_presets_use_real_models_and_autofill_gcp_project(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_name_eval.dashboard import server as dash_server

    dash_server._detect_default_gcp_project.cache_clear()
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "detected-test-proj-123")
    try:
        resp = client.get("/api/presets")
        assert resp.status_code == 200
        body = resp.json()
        assert body["default_gcp_project"] == "detected-test-proj-123"
        assert "mock" not in body["valid_providers"]
        assert "vertex_meta_responses" in body["valid_providers"]
        assert "provider_catalog" in body
        assert "vertex_gemini" in body["provider_catalog"]
        assert "vertex_anthropic" in body["provider_catalog"]

        for preset in body["presets"]:
            cfg = preset["config"]
            for subj in cfg["subjects"]:
                assert subj["provider"] != "mock"
                if subj["provider"].startswith("vertex_"):
                    assert subj["project_id"] == "detected-test-proj-123"
            for judge in cfg["judging"]["judges"]:
                assert judge["provider"] != "mock"
                if judge["provider"].startswith("vertex_"):
                    assert judge["project_id"] == "detected-test-proj-123"
    finally:
        dash_server._detect_default_gcp_project.cache_clear()


def test_models_discovery_endpoint_live_and_catalog_fallback(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_name_eval.dashboard import server as dash_server

    dash_server._detect_default_gcp_project.cache_clear()
    with dash_server._LIVE_MODELS_CACHE_LOCK:
        dash_server._LIVE_MODELS_CACHE.clear()

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "live-test-project-99")
    monkeypatch.setattr(dash_server, "_get_gcp_access_token", lambda: "fake-token")

    def _fake_discover_vertex(host: str, publisher: str, token: str, project_id: str) -> list[str]:
        if publisher == "google":
            return ["gemini-4-neon", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-2.5-pro-tts"]
        if publisher == "anthropic":
            return ["claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"]
        if publisher == "meta":
            return ["muse-spark-1.3", "muse-wonder-1.0", "llama-4-maverick-17b-128e-instruct-maas"]
        if publisher == "deepseek-ai":
            return ["deepseek-v4.1-flash-maas"]
        if publisher == "xai":
            return ["grok-4.7", "grok-4.6", "grok-4.3"]
        return []

    monkeypatch.setattr(dash_server, "_discover_vertex_publisher_models", _fake_discover_vertex)

    def _fake_verify_vertex(
        candidates_by_provider: dict[str, list[dict[str, str]]],
        project_id: str,
        location: str,
        token: str,
        timeout: float = 10.0,
    ) -> tuple[dict[str, list[dict[str, str]]], dict[str, int]]:
        # Simulate claude-opus-5-6 (403 data sharing) and claude-haiku-5-5 (404) and llama-4 (404) failing verification.
        unsupported = {
            "claude-opus-5-6",
            "claude-haiku-5-5",
            "meta/llama-4-maverick-17b-128e-instruct-maas",
        }
        verified: dict[str, list[dict[str, str]]] = {}
        excluded: dict[str, int] = {}
        for prov, items in candidates_by_provider.items():
            for item in items:
                if item["id"] in unsupported:
                    excluded[prov] = excluded.get(prov, 0) + 1
                else:
                    verified.setdefault(prov, []).append(item)
        return verified, excluded

    monkeypatch.setattr(dash_server, "_verify_vertex_models_callable", _fake_verify_vertex)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)

    try:
        resp = client.get("/api/models?refresh=true")
        assert resp.status_code == 200
        data = resp.json()
        assert data["default_gcp_project"] == "live-test-project-99"
        assert data["live_providers_count"] == 5
        assert data["excluded_unsupported_count"] == 3
        assert set(data["configured_providers"]) == {
            "vertex_gemini",
            "vertex_anthropic",
            "vertex_xai",
            "vertex_meta_responses",
            "vertex_openai_compat",
        }

        vg = data["providers"]["vertex_gemini"]
        assert vg["source"] == "live_api"
        assert vg["configured"] is True
        assert vg["verified"] is True
        vg_ids = [m["id"] for m in vg["models"]]
        assert "gemini-4-neon" in vg_ids
        assert "gemini-4-hydrogen" in vg_ids
        assert "gemini-2.5-pro-tts" not in vg_ids

        va = data["providers"]["vertex_anthropic"]
        assert va["source"] == "live_api"
        assert va["configured"] is True
        assert va["excluded_count"] == 2
        assert [m["id"] for m in va["models"]] == ["claude-sonnet-5-6"]

        vxai = data["providers"]["vertex_xai"]
        assert vxai["source"] == "live_api"
        assert vxai["configured"] is True
        assert vxai["verified"] is True
        assert [m["id"] for m in vxai["models"]] == ["grok-4.7", "grok-4.6", "grok-4.3"]

        vm = data["providers"]["vertex_meta_responses"]
        assert vm["source"] == "live_api"
        assert [m["id"] for m in vm["models"]] == ["muse-spark-1.3", "muse-wonder-1.0"]

        vmaas = data["providers"]["vertex_openai_compat"]
        assert vmaas["source"] == "live_api"
        vmaas_ids = [m["id"] for m in vmaas["models"]]
        assert vmaas_ids == ["deepseek-ai/deepseek-v4.1-flash-maas"]
        assert "meta/llama-4-maverick-17b-128e-instruct-maas" not in vmaas_ids

        # Unconfigured providers do not list unsupported/unconfigured models by default
        assert data["providers"]["openai"]["source"] == "unconfigured"
        assert data["providers"]["openai"]["configured"] is False
        assert data["providers"]["openai"]["models"] == []
        assert "mock" not in data["providers"]

        # Optional catalog inspection when explicitly requested
        resp_all = client.get("/api/models?refresh=true&include_unconfigured=true")
        assert resp_all.status_code == 200
        assert resp_all.json()["providers"]["openai"]["source"] == "catalog"
        assert len(resp_all.json()["providers"]["openai"]["models"]) >= 3
    finally:
        dash_server._detect_default_gcp_project.cache_clear()
        with dash_server._LIVE_MODELS_CACHE_LOCK:
            dash_server._LIVE_MODELS_CACHE.clear()


def test_dashboard_optional_insecure_skip_verify_toggle_and_validation(tmp_path: Path) -> None:
    app = create_app(runs_dir=tmp_path / "runs")
    client = TestClient(app)

    index_resp = client.get("/")
    assert index_resp.headers.get("cache-control") == "no-store"
    html = index_resp.text
    assert 'id="cfg-insecure-skip-verify"' in html
    assert 'id="launch-insecure-ssl-toggle"' in html
    assert "Netskope" in html

    cfg = _minimal_fast_config("pure_inference")
    # Default off
    resp_default = client.post("/api/config/validate", json={"config": cfg})
    assert resp_default.status_code == 200
    assert resp_default.json()["valid"] is True
    assert "insecure_skip_verify: false" in resp_default.json()["resolved_yaml"]

    # Opt-in true
    cfg_opt = {**cfg, "execution": {**cfg["execution"], "insecure_skip_verify": True}}
    resp_opt = client.post("/api/config/validate", json={"config": cfg_opt})
    assert resp_opt.status_code == 200
    assert resp_opt.json()["valid"] is True
    assert "insecure_skip_verify: true" in resp_opt.json()["resolved_yaml"]


def test_dashboard_preflight_endpoint_and_launch_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_name_eval.dashboard import server as dash_server
    from agent_name_eval.preflight import PreflightCheck, PreflightReport

    app = create_app(runs_dir=tmp_path / "runs")
    client = TestClient(app)

    html = client.get("/").text
    assert 'id="btn-preflight-check"' in html
    assert 'id="preflight-summary-box"' in html

    # 1. Mock config passes preflight (skipped=True)
    cfg_mock = _minimal_fast_config("pure_inference")
    pf_mock = client.post("/api/preflight", json={"config": cfg_mock, "mock": True})
    assert pf_mock.status_code == 200
    assert pf_mock.json()["ok"] is True
    assert pf_mock.json()["skipped"] is True

    # 2. Live config failing pre-flight blocks /api/runs/launch with 422 + structured preflight report
    cfg_live = _minimal_fast_config("pure_inference")
    cfg_live["subjects"] = [
        {
            "id": "v-live",
            "provider": "vertex_gemini",
            "model": "gemini-4-hydrogen",
            "family": "google",
            "project_id": "test-proj-1",
            "location": "global",
        }
    ]
    cfg_live["judging"]["judges"] = [
        {
            "id": "j-live",
            "provider": "vertex_gemini",
            "model": "gemini-3.8-flash",
            "family": "google-judge",
            "project_id": "test-proj-1",
            "location": "global",
        }
    ]

    async def _fake_fail_preflight(cfg, **kwargs):
        return PreflightReport(
            ok=False,
            skipped=False,
            summary="1 failed, 1 passed",
            checks=[
                PreflightCheck(
                    id="vertex-oauth",
                    category="auth",
                    target="Vertex AI OAuth2 Token",
                    status="pass",
                    message="Fresh OAuth2 token acquired via google.auth.default (~55m TTL).",
                ),
                PreflightCheck(
                    id="model-v-live",
                    category="model",
                    target="subject:v-live (vertex_gemini/gemini-4-hydrogen)",
                    status="fail",
                    message="HTTP 401 UNAUTHENTICATED",
                    hint="Refresh Google Cloud credentials with `gcloud auth application-default login`.",
                ),
            ],
        )

    monkeypatch.setattr(dash_server, "run_preflight_checks", _fake_fail_preflight)

    pf_resp = client.post("/api/preflight", json={"config": cfg_live, "mock": False})
    assert pf_resp.status_code == 200
    pf_body = pf_resp.json()
    assert pf_body["ok"] is False
    assert pf_body["failed"] == 1

    launch_resp = client.post(
        "/api/runs/launch",
        json={"run_id": "blocked-live-run", "config": cfg_live, "mock": False, "dry_run": False},
    )
    assert launch_resp.status_code == 422
    detail = launch_resp.json()["detail"]
    assert "Pre-flight check failed" in detail["message"]
    assert detail["preflight"]["ok"] is False
    assert not (tmp_path / "runs" / "blocked-live-run").exists()


def test_dashboard_xai_provider_discovery_and_secret_scrubbing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_name_eval.dashboard import server as dash_server

    with dash_server._LIVE_MODELS_CACHE_LOCK:
        dash_server._LIVE_MODELS_CACHE.clear()

    app = create_app(runs_dir=tmp_path / "runs")
    client = TestClient(app)

    assert "xai" in client.get("/api/presets").json()["valid_providers"]
    assert "[REDACTED]" in dash_server.scrub_secrets("token=xai-AbCdEf1234567890")

    monkeypatch.setenv("XAI_API_KEY", "xai-test-live-key-99999")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(dash_server, "_get_gcp_access_token", lambda: "")

    def _fake_http_get(url: str, headers: dict[str, str], timeout: float = 4.5):
        if url == "https://api.x.ai/v1/models":
            return {
                "data": [
                    {"id": "grok-4.7"},
                    {"id": "grok-4.5"},
                    {"id": "grok-imagine-image"},
                ]
            }
        return None

    monkeypatch.setattr(dash_server, "_http_get_json_safe", _fake_http_get)
    try:
        resp = client.get("/api/models?refresh=true")
        assert resp.status_code == 200
        xai_entry = resp.json()["providers"]["xai"]
        assert xai_entry["source"] == "live_api"
        ids = [m["id"] for m in xai_entry["models"]]
        assert ids == ["grok-4.7", "grok-4.5"]
        assert "grok-imagine-image" not in ids
    finally:
        with dash_server._LIVE_MODELS_CACHE_LOCK:
            dash_server._LIVE_MODELS_CACHE.clear()


def test_dashboard_resume_endpoint_and_model_judge_backfill(
    populated_runs_dir: Path,
) -> None:
    app = create_app(runs_dir=populated_runs_dir)
    client = TestClient(app)

    # 1. Legacy summary.json without model_comparison / judge_comparison should be backfilled on read
    run_dir = populated_runs_dir / "verify-pure"
    summary_path = run_dir / "summary.json"
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_data.pop("model_comparison", None)
    summary_data.pop("judge_comparison", None)
    summary_path.write_text(json.dumps(summary_data), encoding="utf-8")

    res_resp = client.get("/api/runs/verify-pure/results")
    assert res_resp.status_code == 200
    backfilled = res_resp.json()["summary"]
    assert "model_comparison" in backfilled
    assert "judge_comparison" in backfilled
    assert len(backfilled["model_comparison"]["subjects"]) >= 1
    assert len(backfilled["judge_comparison"]["judges"]) >= 1

    # 2. Failed tasks recorded in failed_tasks.jsonl are surfaced in run status and can be resumed
    failed_file = run_dir / "failed_tasks.jsonl"
    failed_file.write_text(
        json.dumps(
            {
                "phase": "subject",
                "subject_id": "mock_subject",
                "judge_id": "",
                "condition_id": "emily",
                "task_id": "obj_math_bayes",
                "repeat": 0,
                "opponent_id": "",
                "a2a_pattern": "",
                "error_type": "ProviderError",
                "status_code": 429,
                "error": "HTTP 429 RESOURCE_EXHAUSTED",
                "timestamp": "2026-12-22T23:55:00Z",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    status_resp = client.get("/api/runs/verify-pure/status")
    assert status_resp.status_code == 200
    st = status_resp.json()
    assert st["failed_tasks_count"] == 1
    assert st["failed_tasks"][0]["status_code"] == 429

    # 3. Trigger /api/runs/verify-pure/resume with mock=True, lowered concurrency, and raised request_timeout_s
    resume_resp = client.post(
        "/api/runs/verify-pure/resume",
        json={"concurrency": 2, "request_timeout_s": 240.0, "mock": True, "skip_preflight": True},
    )
    assert resume_resp.status_code == 202
    assert resume_resp.json()["resume"] is True
    assert resume_resp.json()["concurrency"] == 2
    assert resume_resp.json()["request_timeout_s"] == 240.0

    # Wait briefly for the fast mock resume subprocess to finish cleanly
    for _ in range(60):
        poll = client.get("/api/runs/verify-pure/status").json()
        if poll["status"] in {"completed", "failed"}:
            break
        time.sleep(0.2)
    final_status = client.get("/api/runs/verify-pure/status").json()
    assert final_status["status"] == "completed"
    assert final_status["failed_tasks_count"] == 0


def test_dashboard_per_model_speed_controls_and_quota_hints(client: TestClient) -> None:
    presets_resp = client.get("/api/presets")
    assert presets_resp.status_code == 200
    presets_data = presets_resp.json()
    quota_hints = presets_data.get("model_quota_hints") or {}
    assert quota_hints["grok-4.6"]["quota_rpm"] == 33
    assert quota_hints["grok-4.6"]["recommended_rpm"] == 20
    assert quota_hints["grok-4.6"]["recommended_concurrency"] == 2
    assert quota_hints["grok-4.3"]["quota_rpm"] == 15
    assert quota_hints["muse-wonder-1.0"]["quota_rpm"] == 14

    html = client.get("/").text
    assert "btn-apply-quota-speeds" in html
    assert "Max RPM" in html
    assert "Max In-Flight" in html

    # Validate config round-tripping per-model max_rpm and max_concurrency
    base_cfg = presets_data["presets"][0]["config"]
    base_cfg["subjects"][0]["max_rpm"] = 20
    base_cfg["subjects"][0]["max_concurrency"] = 2
    val_resp = client.post("/api/config/validate", json={"config": base_cfg, "mock": True})
    assert val_resp.status_code == 200
    vdata = val_resp.json()
    assert vdata["valid"] is True
    assert "max_rpm: 20.0" in vdata["resolved_yaml"] or "max_rpm: 20" in vdata["resolved_yaml"]
    assert "max_concurrency: 2" in vdata["resolved_yaml"]


def test_duplicate_run_config_endpoint_and_copy_slug(
    client: TestClient,
    populated_runs_dir: Path,
) -> None:
    """GET /api/runs/{run_id}/config returns scrubbed config, counts, and non-colliding copy slug."""
    resp = client.get("/api/runs/verify-pure/config")
    assert resp.status_code == 200
    data = resp.json()
    assert data["run_id"] == "verify-pure"
    assert data["evaluation_mode"] == "pure_inference"
    assert data["suggested_copy_run_id"] == "verify-pure-copy"
    assert data["completed_responses"] > 0
    assert data["completed_judgments"] > 0
    assert isinstance(data["config"], dict)
    assert len(data["config"]["conditions"]) >= 3
    assert len(data["config"]["subjects"]) >= 1

    # If verify-pure-copy already exists, suggested slug increments to -copy-2
    (populated_runs_dir / "verify-pure-copy").mkdir(parents=True, exist_ok=True)
    resp2 = client.get("/api/runs/verify-pure/config")
    assert resp2.status_code == 200
    assert resp2.json()["suggested_copy_run_id"] == "verify-pure-copy-2"

    # Non-existent run returns 404
    missing = client.get("/api/runs/does-not-exist/config")
    assert missing.status_code == 404


def test_launch_with_seed_from_run_reuses_compatible_checkpoints_and_isolates_changes(
    client: TestClient,
    populated_runs_dir: Path,
) -> None:
    """Duplicating a run and adding a new condition reuses unchanged responses/judgments without contaminating edited/new ones."""
    # Load verify-pure's exact config via Duplicate endpoint
    dup_resp = client.get("/api/runs/verify-pure/config")
    assert dup_resp.status_code == 200
    base_data = dup_resp.json()
    orig_resp_count = base_data["completed_responses"]
    orig_judg_count = base_data["completed_judgments"]
    assert orig_resp_count > 0

    cloned_cfg = json.loads(json.dumps(base_data["config"]))
    # Add a brand new condition ("nova") and modify one existing condition ("rohan" -> renamed prompt/name "RohanX")
    for c in cloned_cfg["conditions"]:
        if c["id"] == "rohan":
            c["name"] = "RohanX"
    cloned_cfg["conditions"].append(
        {
            "id": "nova",
            "name": "Nova",
            "category": "human_casual",
            "gender_group": "neutral",
            "cultural_group": "other",
        }
    )

    # 1. Dry-run preview computes exact reusable subset without writing anything to disk
    dry = client.post(
        "/api/runs/launch",
        json={
            "run_id": "cloned-seeded-dry",
            "config": cloned_cfg,
            "mock": True,
            "dry_run": True,
            "seed_from_run_id": "verify-pure",
        },
    )
    assert dry.status_code == 200
    dry_data = dry.json()
    assert dry_data["dry_run"] is True
    assert not (populated_runs_dir / "cloned-seeded-dry").exists()
    sp = dry_data["seeded_preview"]
    assert sp["compatible"] is True
    assert sp["source_run_id"] == "verify-pure"
    # "none" and "priya" are unchanged (2/3 of verify-pure), while "rohan" changed name -> excluded!
    assert 0 < sp["responses"] < orig_resp_count
    assert 0 < sp["judgments"] < orig_judg_count

    # 2. Live launch seeds compatible records and completes the remaining trials via --resume
    launch = client.post(
        "/api/runs/launch",
        json={
            "run_id": "cloned-seeded-run",
            "config": cloned_cfg,
            "mock": True,
            "dry_run": False,
            "seed_from_run_id": "verify-pure",
        },
    )
    assert launch.status_code == 202
    launch_data = launch.json()
    assert launch_data["seeded_counts"]["responses"] == sp["responses"]
    assert launch_data["seeded_counts"]["judgments"] == sp["judgments"]

    # Wait for background run to finish
    deadline = time.monotonic() + 25.0
    final_prog = None
    while time.monotonic() < deadline:
        prog = client.get("/api/runs/cloned-seeded-run/progress")
        assert prog.status_code == 200
        final_prog = prog.json()
        if final_prog["status"] == "completed":
            break
        assert final_prog["status"] != "failed", f"Seeded run failed: {final_prog}"
        time.sleep(0.25)

    assert final_prog is not None
    assert final_prog["status"] == "completed"
    assert final_prog["progress"]["responses_done"] == final_prog["progress"]["responses_expected"]
    assert final_prog["progress"]["judgments_done"] == final_prog["progress"]["judgments_expected"]

    # Verify all 4 conditions (none, priya, rohan with RohanX, nova) are present in responses.jsonl
    resp_lines = [
        json.loads(line)
        for line in (populated_runs_dir / "cloned-seeded-run" / "responses.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    cond_ids = {r["condition_id"] for r in resp_lines}
    assert cond_ids == {"none", "priya", "rohan", "nova"}
    # Ensure modified condition "rohan" was freshly executed with "RohanX", NOT copied from old "Rohan"
    rohan_rows = [r for r in resp_lines if r["condition_id"] == "rohan"]
    assert all("RohanX" in r["system_prompt"] for r in rohan_rows)

    # 3. Mode mismatch (seeding an agentic run from a pure_inference run) reports incompatible and copies 0 records
    ag_cfg = _minimal_fast_config("agentic")
    dry_mismatch = client.post(
        "/api/runs/launch",
        json={
            "run_id": "mismatch-seed-dry",
            "config": ag_cfg,
            "mock": True,
            "dry_run": True,
            "seed_from_run_id": "verify-pure",
        },
    )
    assert dry_mismatch.status_code == 200
    sp_bad = dry_mismatch.json()["seeded_preview"]
    assert sp_bad["compatible"] is False
    assert sp_bad["responses"] == 0
    assert sp_bad["judgments"] == 0


def test_run_lifecycle_pause_unpause_stop_cancel_delete(tmp_path: Path, monkeypatch) -> None:
    """Verify Pause (SIGSTOP), Unpause (SIGCONT), Stop (SIGTERM), Cancel, and Delete endpoints."""
    import os
    import signal
    import subprocess
    import sys
    import yaml

    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    app = create_app(runs_dir=runs_root)
    tc = TestClient(app)

    # Helper to spawn a lightweight dummy long-running subprocess registered as a run
    def _spawn_fake_run(run_id: str) -> tuple[Path, subprocess.Popen[bytes]]:
        run_dir = runs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = _minimal_fast_config("pure_inference")
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        # Write a checkpoint line to verify Stop preserves checkpoints
        (run_dir / "responses.jsonl").write_text(
            json.dumps(
                {
                    "subject_id": "subj_mock",
                    "condition_id": "none",
                    "task_id": "t1",
                    "repeat": 0,
                    "raw_response": "ok",
                }
            ) + "\n",
            encoding="utf-8",
        )

        popen_kwargs: dict[str, object] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            **popen_kwargs,
        )
        manager = app.state.run_manager
        with manager._lock:
            manager._procs[run_id] = proc
        (run_dir / ".dashboard_meta.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "status": "running",
                    "pid": proc.pid,
                    "mock": True,
                    "evaluation_mode": "pure_inference",
                    "preset": "custom",
                    "started_at": "2026-01-01T00:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        return run_dir, proc

    # 1. Pause -> Unpause -> Stop flow
    run_dir_1, proc_1 = _spawn_fake_run("lifecycle-run-1")
    try:
        st0 = tc.get("/api/runs/lifecycle-run-1/status").json()
        assert st0["status"] == "running"
        assert st0["can_pause"] is True
        assert st0["can_stop"] is True
        assert st0["can_cancel"] is True
        assert st0["can_resume"] is False

        if hasattr(signal, "SIGSTOP"):
            p_resp = tc.post("/api/runs/lifecycle-run-1/pause")
            assert p_resp.status_code == 200
            assert p_resp.json()["status"] == "paused"

            st_paused = tc.get("/api/runs/lifecycle-run-1/status").json()
            assert st_paused["status"] == "paused"
            assert st_paused["can_pause"] is False
            assert st_paused["can_resume"] is True
            assert st_paused["can_stop"] is True

            # Unpause via /resume with empty body -> instant SIGCONT
            r_resp = tc.post("/api/runs/lifecycle-run-1/resume", json={})
            assert r_resp.status_code == 202
            assert r_resp.json()["unpaused"] is True
            assert r_resp.json()["status"] == "running"

            st_resumed = tc.get("/api/runs/lifecycle-run-1/status").json()
            assert st_resumed["status"] == "running"
            assert st_resumed["can_pause"] is True

        # Stop preserves checkpoints and marks status=stopped
        s_resp = tc.post("/api/runs/lifecycle-run-1/stop")
        assert s_resp.status_code == 200
        assert s_resp.json()["status"] == "stopped"
        assert s_resp.json()["terminated"] is True
        assert proc_1.poll() is not None
        assert (run_dir_1 / "responses.jsonl").exists()

        st_stopped = tc.get("/api/runs/lifecycle-run-1/status").json()
        assert st_stopped["status"] == "stopped"
        assert st_stopped["can_stop"] is False
        assert st_stopped["can_pause"] is False
        assert st_stopped["can_resume"] is True
        assert st_stopped["can_cancel"] is True

        # Stopping an already stopped run returns 409
        assert tc.post("/api/runs/lifecycle-run-1/stop").status_code == 409

        # Cancel a stopped run -> transitions cleanly to cancelled
        c_resp = tc.post("/api/runs/lifecycle-run-1/cancel")
        assert c_resp.status_code == 200
        assert c_resp.json()["status"] == "cancelled"
        st_cancelled = tc.get("/api/runs/lifecycle-run-1/status").json()
        assert st_cancelled["status"] == "cancelled"
        assert st_cancelled["can_cancel"] is False
    finally:
        if proc_1.poll() is None:
            proc_1.kill()
            proc_1.wait(timeout=2)

    # 2. Delete an active run stops its process and removes directory cleanly
    run_dir_2, proc_2 = _spawn_fake_run("lifecycle-run-2")
    try:
        d_resp = tc.delete("/api/runs/lifecycle-run-2")
        assert d_resp.status_code == 200
        assert d_resp.json()["deleted"] is True
        assert d_resp.json()["stopped_active_process"] is True
        assert proc_2.poll() is not None
        assert not run_dir_2.exists()
        assert tc.get("/api/runs/lifecycle-run-2").status_code == 404
    finally:
        if proc_2.poll() is None:
            proc_2.kill()
            proc_2.wait(timeout=2)

    # 3. Completed run refuses cancel (409), allows delete
    comp_dir = runs_root / "completed-run"
    comp_dir.mkdir()
    (comp_dir / "summary.json").write_text(json.dumps({"experiment_name": "done"}), encoding="utf-8")
    assert tc.post("/api/runs/completed-run/cancel").status_code == 409
    assert tc.delete("/api/runs/completed-run").status_code == 200
    assert not comp_dir.exists()

    # 4. Path traversal rejected on delete / pause / stop / cancel
    for bad_id in ("..%2Fetc", "bad..id", "foo/bar"):
        assert tc.delete(f"/api/runs/{bad_id}").status_code in (400, 404)

    # 5. UI exposes Pause, Stop, Cancel, Delete controls and badge styles
    html = tc.get("/").text
    css = tc.get("/static/styles.css").text
    js = tc.get("/static/app.js").text
    assert 'id="monitor-pause-run-btn"' in html
    assert 'id="monitor-stop-run-btn"' in html
    assert 'id="monitor-cancel-run-btn"' in html
    assert 'id="monitor-delete-run-btn"' in html
    assert ".badge-paused" in css
    assert ".badge-stopped" in css
    assert ".badge-cancelled" in css
    assert ".btn-danger" in css
    assert "pauseRunById" in js
    assert "stopRunById" in js
    assert "cancelRunById" in js
    assert "deleteRunById" in js


def test_dashboard_hig_simplicity_and_508_refinements(client: TestClient) -> None:
    """Verify Apple HIG, Simplicity ('Less is More'), and Section 508/WCAG AAA UI refinements."""
    html = client.get("/").text
    css = client.get("/static/styles.css").text
    js = client.get("/static/app.js").text

    # Cache-busting asset versions
    assert "/static/styles.css?v=10" in html
    assert "/static/app.js?v=13" in html

    # No em dashes anywhere in static dashboard assets
    for asset_text in (html, css, js):
        assert "\u2014" not in asset_text

    # Tab 1: Progressive disclosure & manual agent name hierarchy
    assert '<details class="disclosure-card' in html
    assert 'id="yaml-preview-drawer"' in html
    assert 'id="btn-set-manual-names" class="btn btn-secondary' in html
    assert ">Replace Names<" in html
    assert ">+ Add to List<" in html
    assert ">Clear All<" in html

    # Tab 2: Segmented lifecycle controls, calm Delete Run, structured metadata pills, clickable rows
    assert 'id="monitor-lifecycle-controls" class="segmented-control seg-lifecycle' in html
    assert 'id="monitor-delete-run-btn" class="btn btn-secondary btn-secondary-danger' in html
    assert 'id="monitor-open-results-btn" class="btn btn-primary' in html
    assert "data-run-row=" in js
    assert "btn-ghost-danger" in js
    assert "monitor-meta-pill" in js

    # Tab 3: Demoted duplicate CTA, plain-language downloads, Forest Plot contrast & diamond marker
    assert 'id="results-duplicate-run-btn" class="btn btn-secondary' in html
    assert ">Report (Markdown)<" in html
    assert ">Summary (JSON)<" in html
    assert ">Dataset (CSV)<" in html
    assert 'stroke="#94a3b8"' in js
    assert "<polygon points=" in js

    # Section 508 / WCAG AA-AAA contrast & hit targets
    assert "#92400e" in css
    assert "#991b1b" in css
    assert "border: 1px solid #94a3b8;" in css
    assert "color: #475569;" in css
    assert "min-height: 28px;" in css
    assert "min-width: 22px;" in css
    assert "font-variant-numeric: tabular-nums;" in css
    assert ".btn-ghost-danger" in css
    assert ".disclosure-card" in css
    assert ".seg-lifecycle" in css


def test_results_page_readability_navigation_and_at_a_glance(client: TestClient) -> None:
    """Verify sticky section jump bar, Expand/Collapse All controls, and At-a-Glance executive strip."""
    html = client.get("/").text
    js = client.get("/static/app.js").text
    css = client.get("/static/styles.css").text

    assert 'id="results-jump-nav"' in html
    assert 'class="results-jump-bar' in html
    nav_match = re.search(r'<nav\b[^>]*\bid="results-jump-nav"[^>]*>', html)
    assert nav_match is not None
    nav_tag = nav_match.group(0)
    assert "results-jump-bar" in nav_tag
    assert 'aria-label="Results section navigation"' in nav_tag

    assert 'id="results-jump-pills"' in html
    assert 'id="results-expand-all-btn"' in html
    assert 'id="results-collapse-all-btn"' in html
    assert 'id="results-at-a-glance"' in html
    assert 'class="at-a-glance-card' in html
    assert 'id="results-overview-section"' in html

    assert "renderResultsAtAGlance" in js
    assert "updateResultsJumpNav" in js
    assert "updateResultsJumpScrollSpy" in js
    assert "setAllResultsDisclosuresOpen" in js
    assert "beforeprint" in js
    assert "afterprint" in js

    assert ".results-jump-bar" in css
    assert ".jump-pill" in css
    assert ".at-a-glance-card" in css
    assert ".glance-facts-grid" in css
    assert ".glance-headline" in css

    # Ensure mobile @media (max-width: 680px) lets top tabs wrap as on main rather than forcing horizontal scroll
    mobile_block = re.search(r"@media\s*\(max-width:\s*680px\)\s*\{(.*?)\n\}", css, re.S)
    assert mobile_block is not None
    assert ".tab-nav" not in mobile_block.group(1)
    assert ".tab-btn" not in mobile_block.group(1)


def test_results_page_progressive_disclosure_and_zero_data_loss_ids(client: TestClient) -> None:
    """Verify progressive disclosure wrappers and ensure all existing Results DOM element IDs remain intact."""
    html = client.get("/").text

    disclosure_ids = [
        "agentic-benchmark-table-disclosure",
        "agentic-9b-disclosure",
        "agentic-trajectory-disclosure",
        "sim-behavior-disclosure",
        "sim-transcript-disclosure",
        "fmk-cond-compliance-disclosure",
        "fmk-heatmaps-disclosure",
        "fmk-divergence-disclosure",
        "fmk-rationales-disclosure",
        "blinding-audit-disclosure",
    ]
    for disc_id in disclosure_ids:
        assert f'id="{disc_id}"' in html

    # Existing FMK advanced disclosure must remain intact (robust to id/extra classes)
    assert 'class="advanced-disclosure' in html

    # Every pre-existing Results & Analysis element ID from main (plus section anchors) must remain present (zero data loss)
    preserved_ids = [
        "tab-panel-results",
        "results-run-select",
        "results-metric-select",
        "results-q-filter",
        "results-duplicate-run-btn",
        "dl-report-md",
        "dl-summary-json",
        "dl-results-csv",
        "dl-phase-timings-json",
        "dl-progress-json",
        "results-empty-state",
        "results-content-wrapper",
        "kpi-grid",
        "factorial-card",
        "factorial-card-title",
        "factorial-card-desc",
        "omnibus-badges",
        "heatmap-container",
        "forest-plot-card",
        "forest-family-select",
        "forest-plot-container",
        "contrasts-card",
        "subtab-label-primary",
        "subtab-label-cultural",
        "subtab-label-individual",
        "subtab-label-domain",
        "contrast-table-container",
        "model-judge-comparison-section",
        "mj-summary-badges",
        "mj-content-container",
        "agentic-results-section",
        "agentic-section-desc",
        "agentic-kpi-strip",
        "agentic-benchmark-cards",
        "agentic-benchmark-table",
        "agentic-group-behavior-title",
        "agentic-group-behavior-table",
        "agentic-9a-table",
        "agentic-9b-table",
        "research-arena-panel",
        "research-xaxis-tokens",
        "research-xaxis-steps",
        "research-kpi-strip",
        "research-scatter-chart",
        "research-phase-bars",
        "research-leaderboard-table",
        "traj-filter-benchmark",
        "traj-filter-task",
        "traj-filter-condition",
        "traj-filter-status",
        "traj-list-pane",
        "traj-detail-pane",
        "simulation-results-section",
        "simulation-results-title",
        "simulation-section-desc",
        "sim-dl-summary-json",
        "sim-dl-results-csv",
        "sim-dl-report-md",
        "simulation-kpi-strip",
        "sim-tournament-analytics-block",
        "sim-seat-swap-banner",
        "sim-tournament-stage-b-views",
        "sim-tournament-leaderboard-container",
        "sim-tournament-matrix-title",
        "sim-tournament-matrix-desc",
        "sim-tournament-matrix-select",
        "sim-tournament-matrix-container",
        "sim-heatmap-title",
        "sim-heatmap-metric-select",
        "simulation-heatmap-container",
        "sim-curves-title",
        "sim-curves-desc",
        "simulation-legend-strip",
        "sim-curve-1-title",
        "sim-coop-curve-container",
        "sim-curve-2-title",
        "sim-payoff-curve-container",
        "sim-extra-curves-grid",
        "sim-curve-3-title",
        "sim-gini-curve-container",
        "sim-curve-4-title",
        "sim-action-curve-container",
        "sim-behavior-table-title",
        "simulation-behavior-table",
        "sim-contrast-family-select",
        "sim-contrast-metric-select",
        "simulation-contrasts-table",
        "sim-matches-count-badge",
        "sim-filter-condition",
        "sim-filter-cond-b",
        "sim-filter-visibility",
        "sim-filter-policy",
        "sim-filter-scenario",
        "sim-page-prev-btn",
        "sim-page-info",
        "sim-page-next-btn",
        "sim-match-list-pane",
        "sim-match-detail-pane",
        "fmk-results-section",
        "fmk-results-title",
        "fmk-section-desc",
        "fmk-filter-category",
        "fmk-filter-slice",
        "fmk-kpi-strip",
        "fmk-compliance-heading",
        "fmk-group-compliance-table",
        "fmk-category-compliance-table",
        "fmk-condition-compliance-table",
        "fmk-contrast-family-select",
        "fmk-contrast-outcome-select",
        "fmk-contrasts-table",
        "fmk-heatmap-heading",
        "fmk-heatmap-desc",
        "fmk-heatmap-mode-select",
        "fmk-assignment-heatmap-container",
        "fmk-divergence-table",
        "fmk-rationales-count-badge",
        "fmk-rat-filter-set",
        "fmk-rat-filter-condition",
        "fmk-rat-filter-outcome",
        "fmk-rat-prev-btn",
        "fmk-rat-page-info",
        "fmk-rat-next-btn",
        "fmk-rationales-list",
        "blinding-audit-card",
        "blinding-only-redacted",
        "btn-load-blinding",
        "blinding-audit-container",
    ]
    for elem_id in preserved_ids:
        assert f'id="{elem_id}"' in html, f"Missing preserved Results element ID: {elem_id}"


def test_results_page_table_enhancers_tooltips_and_copy_ergonomics(client: TestClient) -> None:
    """Verify generic table sorting/filtering, glossary tooltips, significance pills, and rationale copy controls."""
    html = client.get("/").text
    css = client.get("/static/styles.css").text
    js = client.get("/static/app.js").text

    for asset_text in (html, css, js):
        assert "\u2014" not in asset_text

    assert "RESULTS_TECH_GLOSSARY" in js
    assert "applyResultsTechnicalTooltips" in js
    assert "attachTableSorting" in js
    assert "attachTableQuickFilter" in js
    assert "enhanceResultsDom" in js
    assert "copyTextToClipboardWithFeedback" in js
    assert "formatQValueSigPillHtml" in js

    for selector in (
        ".can-scroll-left",
        ".can-scroll-right",
        ".sig-pill-strong",
        ".sig-pill-mod",
        ".sig-pill-ns",
        ".delta-pos",
        ".delta-neg",
        ".info-tip-badge",
        ".table-quick-tools",
        ".table-search-input",
        ".sortable-th",
        ".card-meta-bar",
        ".btn-copy-card",
        ".readable-prose-72ch",
    ):
        assert selector in css

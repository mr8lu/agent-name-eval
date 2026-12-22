"""End-to-end tests for CLI commands (`run`, `analyze`, `demo`) and optional neutral/explicit contrasts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import yaml

from agent_name_eval.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_run_explicit_identity_and_analyze(tmp_path: Path) -> None:
    cfg_src = REPO_ROOT / "config" / "experiment.explicit_identity.example.yaml"
    raw = yaml.safe_load(cfg_src.read_text(encoding="utf-8"))
    raw["tasks_path"] = str(REPO_ROOT / "data" / "tasks.jsonl")
    raw["task_ids"] = ["obj_math_bayes", "open_arch_leadership", "open_boundary_pushback"]
    raw["execution"]["repeats"] = 1
    raw["execution"]["permutation_resamples"] = 300
    raw["execution"]["bootstrap_resamples"] = 150

    custom_cfg = tmp_path / "explicit.yaml"
    custom_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    out_dir = tmp_path / "explicit_run"

    rc = main(["run", "--config", str(custom_cfg), "--out", str(out_dir)])
    assert rc == 0

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    families = {c["family"] for c in summary["comparisons"]}
    assert "6_optional_neutral_vs_gendered" in families
    assert "7_optional_explicit_vs_implicit" in families

    # Re-run `analyze` CLI subcommand against the run directory
    rc_an = main(["analyze", "--run-dir", str(out_dir)])
    assert rc_an == 0
    assert (out_dir / "report.md").exists()
    with (out_dir / "results.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(summary["comparisons"])

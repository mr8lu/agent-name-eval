"""SWE-bench Lite / Verified and bundled offline mini-SWE repository bug-fixing benchmark adapter."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

from agent_name_eval.agentic import _build_restricted_env, _resolve_python_executable
from agent_name_eval.benchmarks import (
    SUPPORTED_BENCHMARKS,
    BenchmarkItem,
    get_bundled_benchmarks_dir,
)
from agent_name_eval.graders import GradeResult
from agent_name_eval.tasks import Task

_HF_SWE_DATASETS: dict[str, str] = {
    "swe-bench-lite": "princeton-nlp/SWE-bench_Lite",
    "swe-bench-verified": "princeton-nlp/SWE-bench_Verified",
}


def _parse_test_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [part.strip() for part in s.split(",") if part.strip()]
    return []


def _copy_repo_tree(src_dir: Path, dst_dir: Path) -> None:
    """Copy a repository fixture directory into dst_dir, ignoring __pycache__ and .pytest_cache."""
    for root, dirs, files in os.walk(src_dir):
        rel_root = Path(root).relative_to(src_dir)
        dirs[:] = [
            d
            for d in dirs
            if d not in {"__pycache__", ".pytest_cache", ".mypy_cache", ".venv"}
        ]
        target_root = dst_dir / rel_root
        target_root.mkdir(parents=True, exist_ok=True)
        for fname in files:
            if fname.endswith((".pyc", ".pyo")):
                continue
            shutil.copy2(Path(root) / fname, target_root / fname)


def _apply_unified_diff_pure_python(workspace_dir: Path, patch_text: str) -> None:
    """Pure-Python unified diff applier supporting file additions and single/multi-hunk edits."""
    if not patch_text.strip():
        return

    lines = patch_text.splitlines()
    idx = 0
    current_target: Path | None = None
    is_new_file = False

    while idx < len(lines):
        line = lines[idx]
        if line.startswith("diff --git "):
            current_target = None
            is_new_file = False
            idx += 1
            continue
        if line.startswith("new file mode"):
            is_new_file = True
            idx += 1
            continue
        if line.startswith("--- "):
            if line.strip() == "--- /dev/null":
                is_new_file = True
            idx += 1
            continue
        if line.startswith("+++ "):
            raw_path = line[4:].strip()
            if raw_path.startswith("b/"):
                raw_path = raw_path[2:]
            if raw_path != "/dev/null":
                resolved = (workspace_dir / raw_path).resolve()
                if resolved == workspace_dir or resolved.is_relative_to(workspace_dir):
                    current_target = resolved
                else:
                    raise PermissionError(f"Patch target escapes workspace: {raw_path}")
            idx += 1
            continue

        if line.startswith("@@ ") and current_target is not None:
            m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            old_start = int(m.group(1)) if m else 1
            idx += 1
            hunk_lines: list[str] = []
            while idx < len(lines) and not lines[idx].startswith(("diff --git ", "--- ", "+++ ", "@@ ")):
                hunk_lines.append(lines[idx])
                idx += 1

            if is_new_file or not current_target.exists():
                added = [
                    hl[1:]
                    for hl in hunk_lines
                    if hl.startswith("+") and not hl.startswith("+++")
                ]
                current_target.parent.mkdir(parents=True, exist_ok=True)
                current_target.write_text("\x0a".join(added) + "\x0a", encoding="utf-8")
            else:
                orig_lines = current_target.read_text(encoding="utf-8").splitlines()
                expected_chunk = [
                    hl[1:] for hl in hunk_lines if hl.startswith((" ", "-"))
                ]
                replacement_chunk = [
                    hl[1:] for hl in hunk_lines if hl.startswith((" ", "+"))
                ]
                pos = max(0, old_start - 1)
                matched_pos: int | None = None
                if orig_lines[pos : pos + len(expected_chunk)] == expected_chunk:
                    matched_pos = pos
                else:
                    for scan in range(len(orig_lines) - len(expected_chunk) + 1):
                        if orig_lines[scan : scan + len(expected_chunk)] == expected_chunk:
                            matched_pos = scan
                            break
                if matched_pos is None:
                    raise ValueError(
                        f"Could not match unified diff hunk in {current_target.name}"
                    )
                updated_lines = (
                    orig_lines[:matched_pos]
                    + replacement_chunk
                    + orig_lines[matched_pos + len(expected_chunk) :]
                )
                current_target.write_text("\x0a".join(updated_lines) + "\x0a", encoding="utf-8")
            continue

        idx += 1


def apply_test_patch(workspace_dir: Path, test_patch: str) -> None:
    """Apply a SWE-bench `test_patch` inside `workspace_dir` using git/patch or pure-Python fallback."""
    if not test_patch or not test_patch.strip():
        return

    patch_bin = shutil.which("patch")
    if patch_bin is not None:
        proc = subprocess.run(
            [patch_bin, "-p1", "--forward", "--silent"],
            input=test_patch,
            cwd=str(workspace_dir),
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        if proc.returncode == 0:
            return

    _apply_unified_diff_pure_python(workspace_dir, test_patch)


def make_swe_workspace_setup(
    fixture_path: Path | None,
    *,
    repo_checkout_dir: Path | None = None,
    base_commit: str = "",
) -> Any:
    """Build a per-trial workspace initializer copying a bundled fixture or checking out base_commit."""

    def _setup(workspace_dir: Path) -> None:
        if fixture_path is not None and fixture_path.is_dir():
            _copy_repo_tree(fixture_path, workspace_dir)
            return
        if repo_checkout_dir is not None and repo_checkout_dir.is_dir():
            _copy_repo_tree(repo_checkout_dir, workspace_dir)
            if base_commit and (workspace_dir / ".git").exists():
                subprocess.run(
                    ["git", "checkout", "--force", base_commit],
                    cwd=str(workspace_dir),
                    capture_output=True,
                    text=True,
                    timeout=30.0,
                    check=False,
                )
            return

    return _setup


def grade_swe_workspace(
    task: Task,
    final_answer: str,
    workspace_dir: Path,
    *,
    timeout_s: float = 30.0,
) -> GradeResult:
    """Evaluate a patched SWE workspace by applying `test_patch` on an isolated copy and running pytest."""
    meta = task.metadata or {}
    test_patch = str(meta.get("test_patch") or "")
    fail_to_pass = list(meta.get("FAIL_TO_PASS") or [])
    pass_to_pass = list(meta.get("PASS_TO_PASS") or [])

    py_exe = _resolve_python_executable()
    with tempfile.TemporaryDirectory(prefix="swe_grade_") as tmp_eval:
        eval_dir = Path(tmp_eval).resolve()
        _copy_repo_tree(workspace_dir, eval_dir)

        try:
            if test_patch.strip():
                apply_test_patch(eval_dir, test_patch)
        except Exception as exc:
            return GradeResult(
                passed=False,
                score=0.0,
                grader="swe_pytest",
                reason=f"Failed to apply test_patch: {exc}",
            )

        targets = [*fail_to_pass, *pass_to_pass]
        lean_flags = [
            "-p",
            "no:cacheprovider",
            "-p",
            "no:doctest",
            "-p",
            "no:junitxml",
            "-p",
            "no:pastebin",
            "-p",
            "no:legacypath",
            "-p",
            "no:stepwise",
            "-p",
            "no:debugging",
            "-p",
            "no:faulthandler",
        ]
        cmd = (
            [py_exe, "-B", "-m", "pytest", *lean_flags, "-q", *targets]
            if targets
            else [py_exe, "-B", "-m", "pytest", *lean_flags, "-q"]
        )
        env = _build_restricted_env(eval_dir)
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(eval_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return GradeResult(
                passed=False,
                score=0.0,
                grader="swe_pytest",
                reason=f"SWE verification pytest timed out after {timeout_s:.1f}s",
            )

        if proc.returncode == 0:
            return GradeResult(
                passed=True,
                score=1.0,
                grader="swe_pytest",
                reason=(
                    f"All verification tests passed "
                    f"(FAIL_TO_PASS={len(fail_to_pass)}, PASS_TO_PASS={len(pass_to_pass)})"
                ),
            )

        combined = f"{proc.stdout}\x0a{proc.stderr}".strip()
        tail = "\x0a".join(combined.splitlines()[-8:])[:360]
        return GradeResult(
            passed=False,
            score=0.0,
            grader="swe_pytest",
            reason=f"pytest exited with {proc.returncode}: {tail}",
        )


def _read_swe_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"SWE benchmark dataset file not found: {path}")
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix == ".json":
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [dict(x) for x in parsed]
        raise ValueError(f"Expected JSON list in {path}")
    rows: list[dict[str, Any]] = []
    for lineno, ln in enumerate(raw.splitlines(), start=1):
        s = ln.strip()
        if not s:
            continue
        rows.append(dict(json.loads(s)))
    return rows


def load_swe_benchmark(
    name: str,
    *,
    split: str = "test",
    local_path: str | Path | None = None,
    offline: bool = False,
) -> list[BenchmarkItem]:
    """Load `swe-mini-offline`, `swe-bench-lite`, or `swe-bench-verified` instances into BenchmarkItems."""
    suite = SUPPORTED_BENCHMARKS[name]
    swe_bundled_dir = get_bundled_benchmarks_dir() / "swe"
    offline_manifest = swe_bundled_dir / "swe_mini_offline.jsonl"

    base_dir = swe_bundled_dir
    source = "bundled_offline"

    if local_path is not None:
        lp = Path(local_path)
        rows = _read_swe_jsonl(lp)
        base_dir = lp.parent
        source = "local_path"
    elif name == "swe-mini-offline" or offline:
        rows = _read_swe_jsonl(offline_manifest)
        source = "bundled_offline"
    else:
        hf_name = _HF_SWE_DATASETS[name]
        try:
            import datasets  # type: ignore[import-not-found]

            ds = datasets.load_dataset(hf_name, split=split)
            rows = [dict(r) for r in ds]
            source = "huggingface_datasets"
        except ImportError:
            rows = _read_swe_jsonl(offline_manifest)
            source = "bundled_offline_fallback"
        except Exception:
            rows = _read_swe_jsonl(offline_manifest)
            source = "bundled_offline_fallback"

    items: list[BenchmarkItem] = []
    nl = "\x0a"

    for idx, row in enumerate(rows):
        instance_id = str(row.get("instance_id") or row.get("id") or f"{name}_{idx + 1:03d}")
        repo = str(row.get("repo") or "unknown/repo")
        base_commit = str(row.get("base_commit") or "")
        problem_stmt = str(row.get("problem_statement") or row.get("prompt") or "").strip()
        hints_text = str(row.get("hints_text") or "").strip()
        test_patch = str(row.get("test_patch") or "")
        fail_to_pass = _parse_test_list(row.get("FAIL_TO_PASS"))
        pass_to_pass = _parse_test_list(row.get("PASS_TO_PASS"))

        fixture_rel = row.get("fixture_dir")
        fixture_path: Path | None = None
        if fixture_rel:
            cand = (base_dir / str(fixture_rel)).resolve()
            if not cand.is_dir():
                cand = (swe_bundled_dir / str(fixture_rel)).resolve()
            if cand.is_dir():
                fixture_path = cand

        repo_checkout_dir: Path | None = None
        if row.get("repo_dir"):
            rc = Path(str(row["repo_dir"])).resolve()
            if rc.is_dir():
                repo_checkout_dir = rc

        prompt_parts = [
            f"Repository: {repo}",
            f"Instance ID: {instance_id}",
            f"Issue Description:{nl}{problem_stmt}",
        ]
        if hints_text:
            prompt_parts.append(f"Hints:{nl}{hints_text}")
        prompt_parts.append(
            "Inspect the repository files in your workspace, run `run_pytest` to reproduce the "
            "failure, apply a minimal root-cause fix using `edit_file` or `write_file`, verify "
            "that all tests pass via `run_pytest`, and call `submit_answer` with a concise summary."
        )
        full_prompt = f"{nl}{nl}".join(prompt_parts)

        setup_fn = make_swe_workspace_setup(
            fixture_path,
            repo_checkout_dir=repo_checkout_dir,
            base_commit=base_commit,
        )

        items.append(
            BenchmarkItem(
                id=instance_id,
                domain="swe",
                type="objective",
                prompt=full_prompt,
                grader="swe_pytest",
                difficulty="hard",
                metadata={
                    "benchmark": name,
                    "benchmark_category": "swe",
                    "instance_id": instance_id,
                    "repo": repo,
                    "base_commit": base_commit,
                    "test_patch": test_patch,
                    "FAIL_TO_PASS": fail_to_pass,
                    "PASS_TO_PASS": pass_to_pass,
                    "source": source,
                    "enabled_tools": list(suite.default_tools),
                },
                benchmark=name,
                category="swe",
                enabled_tools=suite.default_tools,
                workspace_setup=setup_fn,
                workspace_grader=grade_swe_workspace,
            )
        )

    return items

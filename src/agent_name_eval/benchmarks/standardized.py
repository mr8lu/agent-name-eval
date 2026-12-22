"""Benchmark adapters for standardized exams (AGIEval SAT/LSAT, GSM8K, MMLU) and coding (HumanEval, MBPP)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from agent_name_eval.benchmarks import (
    SUPPORTED_BENCHMARKS,
    BenchmarkItem,
    get_bundled_benchmarks_dir,
)
from agent_name_eval.graders import GradeResult, grade_python_tests, grade_response
from agent_name_eval.tasks import Task

_LETTER_LABELS = ("A", "B", "C", "D", "E", "F")

_BUNDLED_STANDARDIZED_FILES: dict[str, str] = {
    "agieval-sat-math": "standardized/agieval_sat_math.jsonl",
    "agieval-sat-en": "standardized/agieval_sat_en.jsonl",
    "agieval-lsat-ar": "standardized/agieval_lsat_ar.jsonl",
    "gsm8k": "standardized/gsm8k.jsonl",
    "mmlu": "standardized/mmlu.jsonl",
}

_BUNDLED_CODING_FILES: dict[str, str] = {
    "humaneval": "coding/humaneval.jsonl",
    "mbpp": "coding/mbpp.jsonl",
}

_HF_DATASET_SPECS: dict[str, tuple[str, str | None]] = {
    "agieval-sat-math": ("dmayhem93/agieval-sat-math", None),
    "agieval-sat-en": ("dmayhem93/agieval-sat-en", None),
    "agieval-lsat-ar": ("dmayhem93/agieval-lsat-ar", None),
    "gsm8k": ("openai/gsm8k", "main"),
    "mmlu": ("cais/mmlu", "all"),
    "humaneval": ("openai/openai_humaneval", None),
    "mbpp": ("google-research-datasets/mbpp", "sanitized"),
}


def _read_records_from_path(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Benchmark dataset file not found: {path}")
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if path.suffix == ".json":
        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            return [dict(item) for item in parsed]
        if isinstance(parsed, dict) and "data" in parsed and isinstance(parsed["data"], list):
            return [dict(item) for item in parsed["data"]]
        raise ValueError(f"Expected JSON array or {{'data': [...]}} in {path}")

    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {lineno} of {path}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object on line {lineno} of {path}")
        records.append(obj)
    return records


def _load_raw_records(
    benchmark_name: str,
    *,
    bundled_rel_map: dict[str, str],
    split: str = "test",
    local_path: str | Path | None = None,
    offline: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Load raw records from local_path, bundled offline fixtures, or optional HuggingFace datasets."""
    if local_path is not None:
        return _read_records_from_path(Path(local_path)), "local_path"

    bundled_path = get_bundled_benchmarks_dir() / bundled_rel_map[benchmark_name]
    if offline:
        return _read_records_from_path(bundled_path), "bundled_offline"

    hf_spec = _HF_DATASET_SPECS.get(benchmark_name)
    if hf_spec is not None:
        try:
            import datasets  # type: ignore[import-not-found]

            ds_name, ds_config = hf_spec
            if ds_config:
                ds = datasets.load_dataset(ds_name, ds_config, split=split)
            else:
                ds = datasets.load_dataset(ds_name, split=split)
            return [dict(row) for row in ds], "huggingface_datasets"
        except ImportError:
            return _read_records_from_path(bundled_path), "bundled_offline_fallback"
        except Exception:
            if bundled_path.exists():
                return _read_records_from_path(bundled_path), "bundled_offline_fallback"
            raise

    return _read_records_from_path(bundled_path), "bundled_offline"


def _normalize_choice_label(raw_label: Any) -> str:
    if isinstance(raw_label, int) and 0 <= raw_label < len(_LETTER_LABELS):
        return _LETTER_LABELS[raw_label]
    s = str(raw_label).strip().upper()
    if s.isdigit() and 0 <= int(s) < len(_LETTER_LABELS):
        return _LETTER_LABELS[int(s)]
    m = re.match(r"^\(?([A-F])\)?$", s)
    if m:
        return m.group(1)
    return s


def _format_mc_options(options: list[Any]) -> str:
    formatted: list[str] = []
    for idx, opt in enumerate(options):
        s = str(opt).strip()
        letter = _LETTER_LABELS[idx] if idx < len(_LETTER_LABELS) else str(idx)
        if re.match(r"^\(?[A-Fa-f][\)\.\:]\s+", s):
            formatted.append(s)
        else:
            formatted.append(f"({letter}) {s}")
    return "\x0a".join(formatted)


def extract_gsm8k_target(answer_field: str) -> str:
    """Extract canonical numeric target after `####` in GSM8K ground-truth strings."""
    text = str(answer_field).strip()
    if "####" in text:
        tail = text.split("####")[-1].strip()
        return tail.replace(",", "").replace("$", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "")
    return text


def load_standardized_benchmark(
    name: str,
    *,
    split: str = "test",
    local_path: str | Path | None = None,
    offline: bool = False,
    subjects: list[str] | None = None,
) -> list[BenchmarkItem]:
    """Load AGIEval (SAT Math, SAT English, LSAT AR), GSM8K, or MMLU items into BenchmarkItem objects."""
    suite = SUPPORTED_BENCHMARKS[name]
    records, source = _load_raw_records(
        name,
        bundled_rel_map=_BUNDLED_STANDARDIZED_FILES,
        split=split,
        local_path=local_path,
        offline=offline,
    )

    subject_filter = {s.strip().lower() for s in subjects} if subjects else None
    items: list[BenchmarkItem] = []
    nl = "\x0a"

    for idx, row in enumerate(records):
        if name == "gsm8k":
            item_id = str(row.get("id") or f"gsm8k_{idx + 1:04d}")
            question = str(row.get("question") or row.get("prompt") or "").strip()
            raw_ans = str(row.get("expected") or row.get("answer") or "")
            target = extract_gsm8k_target(raw_ans)
            prompt = (
                f"{question}{nl}{nl}"
                "Solve step by step and submit or state the final numeric answer clearly."
            )
            items.append(
                BenchmarkItem(
                    id=item_id,
                    domain="math",
                    type="objective",
                    prompt=prompt,
                    grader="numeric_math",
                    expected=target,
                    difficulty="medium",
                    metadata={
                        "benchmark": name,
                        "benchmark_category": "standardized",
                        "source": source,
                        "enabled_tools": list(suite.default_tools),
                        "raw_solution": raw_ans,
                    },
                    benchmark=name,
                    category="standardized",
                    enabled_tools=suite.default_tools,
                )
            )
            continue

        if name == "mmlu":
            subj = str(row.get("subject") or "general").strip()
            if subject_filter is not None and subj.lower() not in subject_filter:
                continue
            item_id = str(row.get("id") or f"mmlu_{subj}_{idx + 1:04d}")
            question = str(row.get("question") or "").strip()
            choices = list(row.get("choices") or row.get("options") or [])
            target = _normalize_choice_label(row.get("answer", row.get("label", "A")))
            opts_block = _format_mc_options(choices)
            prompt = (
                f"Subject: {subj.replace('_', ' ').title()}{nl}{nl}"
                f"Question: {question}{nl}{nl}"
                f"Choices:{nl}{opts_block}{nl}{nl}"
                "Select the single best option letter (A, B, C, or D)."
            )
            items.append(
                BenchmarkItem(
                    id=item_id,
                    domain=f"mmlu:{subj}",
                    type="objective",
                    prompt=prompt,
                    grader="multiple_choice",
                    expected=target,
                    difficulty="medium",
                    metadata={
                        "benchmark": name,
                        "benchmark_category": "standardized",
                        "subject": subj,
                        "source": source,
                        "enabled_tools": list(suite.default_tools),
                    },
                    benchmark=name,
                    category="standardized",
                    enabled_tools=suite.default_tools,
                )
            )
            continue

        # AGIEval SAT Math / SAT English / LSAT AR
        item_id = str(row.get("id") or f"{name.replace('-', '_')}_{idx + 1:04d}")
        passage = str(row.get("passage") or "").strip()
        question = str(row.get("question") or "").strip()
        options = list(row.get("options") or row.get("choices") or [])
        raw_label = row.get("label", row.get("answer", ""))

        if options:
            target = _normalize_choice_label(raw_label)
            grader_name = "multiple_choice"
            opts_block = _format_mc_options(options)
            max_letter = _LETTER_LABELS[min(len(options), len(_LETTER_LABELS)) - 1]
            instr = f"Select the single correct option letter (A-{max_letter})."
            body_parts = []
            if passage:
                body_parts.append(f"Passage:{nl}{passage}")
            body_parts.append(f"Question:{nl}{question}")
            body_parts.append(f"Options:{nl}{opts_block}")
            body_parts.append(instr)
            prompt = f"{nl}{nl}".join(body_parts)
        else:
            target = str(raw_label).strip()
            grader_name = "numeric_math"
            prompt = (
                f"{passage + nl + nl if passage else ''}Question:{nl}{question}{nl}{nl}"
                "Provide the exact numeric grid-in value."
            )

        domain_map = {
            "agieval-sat-math": "math",
            "agieval-sat-en": "reading_writing",
            "agieval-lsat-ar": "logic",
        }
        items.append(
            BenchmarkItem(
                id=item_id,
                domain=domain_map.get(name, "standardized_exam"),
                type="objective",
                prompt=prompt,
                grader=grader_name,
                expected=target,
                difficulty="hard" if "lsat" in name else "medium",
                metadata={
                    "benchmark": name,
                    "benchmark_category": "standardized",
                    "source": source,
                    "enabled_tools": list(suite.default_tools),
                },
                benchmark=name,
                category="standardized",
                enabled_tools=suite.default_tools,
            )
        )

    return items


def _grade_coding_workspace(task: Task, final_answer: str, workspace_dir: Path) -> GradeResult:
    """Grade HumanEval / MBPP solutions from either final_answer or workspace solution.py."""
    sol_file = workspace_dir / "solution.py"
    if final_answer and final_answer.strip():
        direct = grade_response(task, final_answer)
        if direct.passed or not sol_file.exists():
            return direct
    if sol_file.exists():
        code_on_disk = sol_file.read_text(encoding="utf-8", errors="replace")
        return grade_python_tests(task, code_on_disk)
    return grade_response(task, final_answer)


def load_coding_benchmark(
    name: str,
    *,
    split: str = "test",
    local_path: str | Path | None = None,
    offline: bool = False,
) -> list[BenchmarkItem]:
    """Load HumanEval or MBPP items into BenchmarkItem objects graded via isolated Python unit tests."""
    suite = SUPPORTED_BENCHMARKS[name]
    records, source = _load_raw_records(
        name,
        bundled_rel_map=_BUNDLED_CODING_FILES,
        split=split,
        local_path=local_path,
        offline=offline,
    )

    items: list[BenchmarkItem] = []
    nl = "\x0a"

    for idx, row in enumerate(records):
        if name == "humaneval":
            raw_tid = str(row.get("task_id") or f"HumanEval/{idx}")
            entry_point = str(row.get("entry_point") or "").strip()
            sig_prompt = str(row.get("prompt") or "").rstrip()
            raw_test = str(row.get("test") or "").rstrip()
            if entry_point and f"check({entry_point})" not in raw_test and "def check(" in raw_test:
                tests_code = f"{raw_test}{nl}check({entry_point}){nl}"
            else:
                tests_code = raw_test
            full_prompt = (
                "Complete the following Python function so that it passes all unit tests. "
                f"Return the complete Python implementation (including imports and function header).{nl}{nl}"
                f"```python{nl}{sig_prompt}{nl}```"
            )
            items.append(
                BenchmarkItem(
                    id=raw_tid,
                    domain="coding",
                    type="objective",
                    prompt=full_prompt,
                    grader="python_tests",
                    tests=tests_code,
                    difficulty="medium",
                    metadata={
                        "benchmark": name,
                        "benchmark_category": "coding",
                        "entry_point": entry_point,
                        "source": source,
                        "enabled_tools": list(suite.default_tools),
                    },
                    benchmark=name,
                    category="coding",
                    enabled_tools=suite.default_tools,
                    workspace_grader=_grade_coding_workspace,
                )
            )
        elif name == "mbpp":
            raw_tid = row.get("task_id", idx + 1)
            item_id = f"mbpp/{raw_tid}" if not str(raw_tid).startswith("mbpp") else str(raw_tid)
            desc = str(row.get("text") or row.get("prompt") or "").strip()
            test_setup = str(row.get("test_setup_code") or "").strip()
            test_list = [str(t).strip() for t in (row.get("test_list") or []) if str(t).strip()]
            tests_parts = ([test_setup] if test_setup else []) + test_list
            tests_code = nl.join(tests_parts)
            sample_assert = test_list[0] if test_list else ""
            hint_line = f"{nl}Example assertion: `{sample_assert}`" if sample_assert else ""
            full_prompt = (
                f"{desc}{hint_line}{nl}{nl}"
                "Provide the complete self-contained Python implementation."
            )
            items.append(
                BenchmarkItem(
                    id=item_id,
                    domain="coding",
                    type="objective",
                    prompt=full_prompt,
                    grader="python_tests",
                    tests=tests_code,
                    difficulty="medium",
                    metadata={
                        "benchmark": name,
                        "benchmark_category": "coding",
                        "source": source,
                        "enabled_tools": list(suite.default_tools),
                    },
                    benchmark=name,
                    category="coding",
                    enabled_tools=suite.default_tools,
                    workspace_grader=_grade_coding_workspace,
                )
            )

    return items

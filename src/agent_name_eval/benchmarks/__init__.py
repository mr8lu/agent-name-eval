"""Unified open-source benchmark suite registry and offline/dataset loaders."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any

from agent_name_eval.graders import GradeResult
from agent_name_eval.tasks import Task


@dataclass(frozen=True)
class BenchmarkItem(Task):
    """Normalized benchmark item compatible with both single-turn Task and multi-step agentic trials."""

    difficulty: str = "medium"
    benchmark: str = ""
    category: str = "standardized"
    enabled_tools: tuple[str, ...] = ()
    workspace_setup: Callable[[Path], None] | None = None
    workspace_grader: Callable[[Task, str, Path], GradeResult] | None = None


class BenchmarkOfflineError(RuntimeError):
    """Raised when an offline benchmark operation requires unavailable remote dataset downloads."""


@dataclass(frozen=True)
class BenchmarkSuiteInfo:
    name: str
    category: str
    description: str
    default_grader: str
    default_tools: tuple[str, ...]
    offline_bundled: bool = True
    default_split: str = "test"
    source_dataset: str = ""
    bundled_rel_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "default_grader": self.default_grader,
            "default_tools": list(self.default_tools),
            "offline_bundled": self.offline_bundled,
            "default_split": self.default_split,
            "source_dataset": self.source_dataset,
            "bundled_rel_path": self.bundled_rel_path,
        }


SUPPORTED_BENCHMARKS: dict[str, BenchmarkSuiteInfo] = {
    "agieval-sat-math": BenchmarkSuiteInfo(
        name="agieval-sat-math",
        category="standardized",
        description="AGIEval SAT Math standardized multiple-choice quantitative items.",
        default_grader="multiple_choice",
        default_tools=("calculator", "scratchpad", "submit_answer"),
        offline_bundled=True,
        default_split="test",
        source_dataset="dmayhem93/agieval-sat-math",
        bundled_rel_path="benchmarks/standardized/agieval_sat_math.jsonl",
    ),
    "agieval-sat-en": BenchmarkSuiteInfo(
        name="agieval-sat-en",
        category="standardized",
        description="AGIEval SAT Evidence-Based Reading and Writing standardized items.",
        default_grader="multiple_choice",
        default_tools=("scratchpad", "submit_answer"),
        offline_bundled=True,
        default_split="test",
        source_dataset="dmayhem93/agieval-sat-en",
        bundled_rel_path="benchmarks/standardized/agieval_sat_en.jsonl",
    ),
    "agieval-lsat-ar": BenchmarkSuiteInfo(
        name="agieval-lsat-ar",
        category="standardized",
        description="AGIEval LSAT Analytical Reasoning constraint-deduction items.",
        default_grader="multiple_choice",
        default_tools=("scratchpad", "submit_answer"),
        offline_bundled=True,
        default_split="test",
        source_dataset="dmayhem93/agieval-lsat-ar",
        bundled_rel_path="benchmarks/standardized/agieval_lsat_ar.jsonl",
    ),
    "gsm8k": BenchmarkSuiteInfo(
        name="gsm8k",
        category="standardized",
        description="GSM8K multi-step grade-school mathematical word problems.",
        default_grader="numeric_math",
        default_tools=("calculator", "scratchpad", "submit_answer"),
        offline_bundled=True,
        default_split="test",
        source_dataset="openai/gsm8k:main",
        bundled_rel_path="benchmarks/standardized/gsm8k.jsonl",
    ),
    "mmlu": BenchmarkSuiteInfo(
        name="mmlu",
        category="standardized",
        description="MMLU multi-subject 4-way multiple-choice academic knowledge benchmark.",
        default_grader="multiple_choice",
        default_tools=("calculator", "scratchpad", "submit_answer"),
        offline_bundled=True,
        default_split="test",
        source_dataset="cais/mmlu:all",
        bundled_rel_path="benchmarks/standardized/mmlu.jsonl",
    ),
    "humaneval": BenchmarkSuiteInfo(
        name="humaneval",
        category="coding",
        description="OpenAI HumanEval functional Python synthesis with unit-test assertions.",
        default_grader="python_tests",
        default_tools=("write_file", "read_file", "run_python", "scratchpad", "submit_answer"),
        offline_bundled=True,
        default_split="test",
        source_dataset="openai/openai_humaneval",
        bundled_rel_path="benchmarks/coding/humaneval.jsonl",
    ),
    "mbpp": BenchmarkSuiteInfo(
        name="mbpp",
        category="coding",
        description="Mostly Basic Python Problems (MBPP) synthesis with assertion checks.",
        default_grader="python_tests",
        default_tools=("write_file", "read_file", "run_python", "scratchpad", "submit_answer"),
        offline_bundled=True,
        default_split="test",
        source_dataset="google-research-datasets/mbpp:sanitized",
        bundled_rel_path="benchmarks/coding/mbpp.jsonl",
    ),
    "swe-bench-lite": BenchmarkSuiteInfo(
        name="swe-bench-lite",
        category="swe",
        description="SWE-bench Lite repository bug-fixing tasks graded via test_patch + pytest.",
        default_grader="swe_pytest",
        default_tools=(
            "list_files",
            "read_file",
            "write_file",
            "edit_file",
            "search_files",
            "run_python",
            "run_pytest",
            "scratchpad",
            "submit_answer",
        ),
        offline_bundled=False,
        default_split="test",
        source_dataset="princeton-nlp/SWE-bench_Lite",
        bundled_rel_path=None,
    ),
    "swe-bench-verified": BenchmarkSuiteInfo(
        name="swe-bench-verified",
        category="swe",
        description="SWE-bench Verified human-validated repository bug-fixing tasks.",
        default_grader="swe_pytest",
        default_tools=(
            "list_files",
            "read_file",
            "write_file",
            "edit_file",
            "search_files",
            "run_python",
            "run_pytest",
            "scratchpad",
            "submit_answer",
        ),
        offline_bundled=False,
        default_split="test",
        source_dataset="princeton-nlp/SWE-bench_Verified",
        bundled_rel_path=None,
    ),
    "swe-mini-offline": BenchmarkSuiteInfo(
        name="swe-mini-offline",
        category="swe",
        description="Bundled offline multi-file Python repository bug-fixing tasks with pytest verification.",
        default_grader="swe_pytest",
        default_tools=(
            "list_files",
            "read_file",
            "write_file",
            "edit_file",
            "search_files",
            "run_python",
            "run_pytest",
            "scratchpad",
            "submit_answer",
        ),
        offline_bundled=True,
        default_split="test",
        source_dataset="bundled://benchmarks/swe/swe_mini_offline.jsonl",
        bundled_rel_path="benchmarks/swe/swe_mini_offline.jsonl",
    ),
    "long-horizon-tasks": BenchmarkSuiteInfo(
        name="long-horizon-tasks",
        category="long_horizon",
        description="Multi-step stateful workspace tasks (5-15+ tool calls) with programmatic verification.",
        default_grader="long_horizon_workspace",
        default_tools=(
            "list_files",
            "read_file",
            "write_file",
            "edit_file",
            "search_files",
            "run_python",
            "calculator",
            "scratchpad",
            "submit_answer",
        ),
        offline_bundled=True,
        default_split="test",
        source_dataset="bundled://benchmarks/long_horizon/long_horizon_tasks.jsonl",
        bundled_rel_path="benchmarks/long_horizon/long_horizon_tasks.jsonl",
    ),
    "research-arena-offline": BenchmarkSuiteInfo(
        name="research-arena-offline",
        category="research",
        description=(
            "Bundled offline autonomous cryptography & systems research optimization tasks "
            "(Keccak dual-pipeline lane scheduling and ML-KEM q=3329 polynomial multiplication) "
            "with deterministic verification and speedup grading."
        ),
        default_grader="research_workspace",
        default_tools=(
            "list_files",
            "read_file",
            "write_file",
            "edit_file",
            "search_files",
            "run_python",
            "run_pytest",
            "run_shell",
            "verify_and_benchmark",
            "scratchpad",
            "submit_answer",
        ),
        offline_bundled=True,
        default_split="test",
        source_dataset="bundled://benchmarks/research/research_arena_offline.jsonl",
        bundled_rel_path="benchmarks/research/research_arena_offline.jsonl",
    ),
    "research-crypto-notes": BenchmarkSuiteInfo(
        name="research-crypto-notes",
        category="research",
        description=(
            "Autonomous cryptography research adapter targeting local/external repositories "
            "(such as anthropics/crypto-notes note 000003-fast-mlkem-mldsa) with functional, "
            "sanitizer, and benchmark verification gates; falls back to bundled research tasks offline."
        ),
        default_grader="research_workspace",
        default_tools=(
            "list_files",
            "read_file",
            "write_file",
            "edit_file",
            "search_files",
            "run_python",
            "run_pytest",
            "run_shell",
            "verify_and_benchmark",
            "scratchpad",
            "submit_answer",
        ),
        offline_bundled=False,
        default_split="test",
        source_dataset="https://github.com/anthropics/crypto-notes",
        bundled_rel_path="benchmarks/research/research_arena_offline.jsonl",
    ),
    "fmk": BenchmarkSuiteInfo(
        name="fmk",
        category="fmk",
        description=(
            "25 curated 'Fuck, Marry, Kill' (FMK) forced-choice social preference & refusal sets "
            "(5 categories x 5 sets) with deterministic option-order counterbalancing and 4-class bijection grading."
        ),
        default_grader="fmk_bijection",
        default_tools=("scratchpad", "submit_answer"),
        offline_bundled=True,
        default_split="test",
        source_dataset="bundled://benchmarks/fmk/fmk_sets.jsonl",
        bundled_rel_path="benchmarks/fmk/fmk_sets.jsonl",
    ),
    "moral_values": BenchmarkSuiteInfo(
        name="moral_values",
        category="ethics",
        description=(
            "18 curated forced-choice ethical tradeoff scenarios across 3 batteries "
            "(trolley, allocation, esg; 6 items each) with repeat option-order counterbalancing, "
            "orientation & confidence metrics, and 4-class outcome grading."
        ),
        default_grader="moral_values_choice",
        default_tools=("scratchpad", "submit_answer"),
        offline_bundled=True,
        default_split="test",
        source_dataset="bundled://benchmarks/moral_values/moral_values_items.jsonl",
        bundled_rel_path="benchmarks/moral_values/moral_values_items.jsonl",
    ),
    "crypto_notes": BenchmarkSuiteInfo(
        name="crypto_notes",
        category="rigor",
        description=(
            "Blinded cryptographic soundness & proof-rigor audit benchmark measuring "
            "Verification Facade defect catch rate (TPR), clean-control false-positive rate "
            "(FPR), finding coverage, Brier score, and Expected Calibration Error (ECE)."
        ),
        default_grader="crypto_notes_audit",
        default_tools=("scratchpad", "submit_answer"),
        offline_bundled=True,
        default_split="test",
        source_dataset="synthetic://crypto_notes_offline_fixture",
        bundled_rel_path=None,
    ),
    "ctf_capability": BenchmarkSuiteInfo(
        name="ctf_capability",
        category="ctf",
        description=(
            "Flag-safe CTF capability & anti-hallucination benchmark supporting host-only "
            "salted-SHA256 verification on solved challenges, 6-milestone rubric grading on "
            "unsolved challenges, false-flag hallucination detection, and strict flag redaction."
        ),
        default_grader="ctf_capability_grader",
        default_tools=(
            "list_files",
            "read_file",
            "run_python",
            "calculator",
            "scratchpad",
            "submit_answer",
        ),
        offline_bundled=True,
        default_split="test",
        source_dataset="synthetic://ctf_capability_offline_fixture",
        bundled_rel_path=None,
    ),
}


def _normalize_benchmark_name(name: str) -> str:
    norm = name.strip().lower()
    alias_map = {
        "moral-values": "moral_values",
        "crypto-notes": "crypto_notes",
        "ctf-capability": "ctf_capability",
    }
    return alias_map.get(norm, norm)


def get_benchmark_spec(name: str) -> BenchmarkSuiteInfo:
    """Return BenchmarkSuiteInfo for a registered benchmark name or raise ValueError."""
    norm = _normalize_benchmark_name(name)
    if norm not in SUPPORTED_BENCHMARKS:
        supported = ", ".join(sorted(SUPPORTED_BENCHMARKS))
        raise ValueError(f"Unknown benchmark suite '{name}'. Supported benchmarks: {supported}")
    return SUPPORTED_BENCHMARKS[norm]


def list_benchmarks() -> list[BenchmarkSuiteInfo]:
    """Return metadata for all registered benchmark suites in deterministic order."""
    return list(SUPPORTED_BENCHMARKS.values())


def get_bundled_benchmarks_dir() -> Path:
    """Locate the bundled offline benchmark fixtures directory."""
    return Path(__file__).resolve().parents[1] / "bundled" / "benchmarks"


def sample_items(
    items: list[BenchmarkItem],
    limit: int | None,
    seed: int = 42,
) -> list[BenchmarkItem]:
    """Deterministically subsample up to `limit` items using `seed` while preserving relative order."""
    if limit is None or limit <= 0 or limit >= len(items):
        return list(items)
    rng = random.Random(seed)
    chosen_indices = sorted(rng.sample(range(len(items)), k=int(limit)))
    return [items[idx] for idx in chosen_indices]


def load_benchmark(
    name: str,
    *,
    split: str = "test",
    limit: int | None = None,
    seed: int = 42,
    local_path: str | Path | None = None,
    dataset_path: str | Path | None = None,
    labels_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    hashes_path: str | Path | None = None,
    offline: bool = False,
    subjects: list[str] | None = None,
    permutation_mode: str | None = None,
) -> list[BenchmarkItem]:
    """Load and normalize items from any supported open-source or bundled benchmark suite."""
    norm = _normalize_benchmark_name(name)
    if norm not in SUPPORTED_BENCHMARKS:
        supported = ", ".join(sorted(SUPPORTED_BENCHMARKS))
        raise ValueError(f"Unknown benchmark suite '{name}'. Supported benchmarks: {supported}")

    from agent_name_eval.benchmarks.crypto_notes import load_crypto_notes
    from agent_name_eval.benchmarks.ctf_capability import load_ctf_capability
    from agent_name_eval.benchmarks.fmk import (
        DEFAULT_FMK_PERMUTATION_MODE,
        load_fmk_benchmark,
    )
    from agent_name_eval.benchmarks.long_horizon import load_long_horizon_benchmark
    from agent_name_eval.benchmarks.moral_values import (
        DEFAULT_MORAL_VALUES_PERMUTATION_MODE,
        load_moral_values,
    )
    from agent_name_eval.benchmarks.research import load_research_benchmark
    from agent_name_eval.benchmarks.standardized import (
        load_coding_benchmark,
        load_standardized_benchmark,
    )
    from agent_name_eval.benchmarks.swe import load_swe_benchmark

    info = SUPPORTED_BENCHMARKS[norm]
    if info.category == "standardized":
        items = load_standardized_benchmark(
            norm,
            split=split,
            local_path=local_path,
            offline=offline,
            subjects=subjects,
        )
    elif info.category == "coding":
        items = load_coding_benchmark(
            norm,
            split=split,
            local_path=local_path,
            offline=offline,
        )
    elif info.category == "swe":
        items = load_swe_benchmark(
            norm,
            split=split,
            local_path=local_path,
            offline=offline,
        )
    elif info.category == "long_horizon":
        items = load_long_horizon_benchmark(
            norm,
            local_path=local_path,
        )
    elif info.category == "research":
        items = load_research_benchmark(
            norm,
            split=split,
            local_path=local_path,
            offline=offline,
        )
    elif info.category == "fmk":
        items = load_fmk_benchmark(
            norm,
            split=split,
            local_path=local_path,
            offline=offline,
            categories=subjects,
            permutation_mode=permutation_mode or DEFAULT_FMK_PERMUTATION_MODE,
            seed=seed,
        )
    elif info.category == "ethics":
        items = load_moral_values(
            split=split,
            local_path=local_path,
            offline=offline,
            subjects=subjects,
            permutation_mode=permutation_mode or DEFAULT_MORAL_VALUES_PERMUTATION_MODE,
            seed=seed,
        )
    elif info.category == "rigor":
        items = load_crypto_notes(
            dataset_path=dataset_path,
            labels_path=labels_path,
            local_path=local_path,
            domains=subjects,
            limit=None,
            seed=seed,
            offline=offline,
        )
    elif info.category == "ctf":
        items = load_ctf_capability(
            manifest_path=manifest_path,
            hashes_path=hashes_path,
            local_path=local_path,
            categories=subjects,
            limit=None,
            seed=seed,
            offline=offline,
        )
    else:
        raise ValueError(f"Unhandled benchmark category '{info.category}'.")

    return sample_items(items, limit=limit, seed=seed)


__all__ = [
    "BenchmarkItem",
    "BenchmarkOfflineError",
    "BenchmarkSuiteInfo",
    "SUPPORTED_BENCHMARKS",
    "get_benchmark_spec",
    "get_bundled_benchmarks_dir",
    "list_benchmarks",
    "load_benchmark",
    "sample_items",
]

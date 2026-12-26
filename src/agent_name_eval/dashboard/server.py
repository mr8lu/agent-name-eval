"""FastAPI application and REST API for the agent-name-eval web dashboard."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import functools
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any
import httpx
import yaml

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent_name_eval import __version__
from agent_name_eval.agentic import ALL_WORKSPACE_TOOL_SPECS
from agent_name_eval.benchmarks import (
    BenchmarkOfflineError,
    get_benchmark_spec,
    get_bundled_benchmarks_dir,
    list_benchmarks,
    load_benchmark,
)
from agent_name_eval.benchmarks.fmk import (
    FMK_CATEGORIES,
    FMK_CATEGORY_LABELS,
    FMK_OUTCOME_CLASSES,
    FMK_SLOTS,
    VALID_FMK_PERMUTATION_MODES,
    is_fmk_task,
    load_fmk_sets,
    parse_and_classify_fmk_response,
)
from agent_name_eval.blinding import (
    AGENT_PLACEHOLDER,
    blind_agent_trajectory,
    blind_multi_agent_transcript,
    blind_simulation_match,
    scrub as scrub_identity_text,
)
from agent_name_eval.checkpoint import (
    failed_task_key,
    judgment_key,
    load_jsonl_checkpoint,
    response_key,
    simulation_match_key,
    trajectory_key,
    transcript_key,
)
from agent_name_eval.concurrency import atomic_write_json
from agent_name_eval.config import (
    AGENTIC_EXAMPLE_CONFIG_REL,
    ALL_AGENTIC_TOOLS,
    FMK_EXAMPLE_CONFIG_REL,
    MULTI_AGENT_SIM_EXAMPLE_CONFIG_REL as MULTI_AGENT_EXAMPLE_CONFIG_REL,
    RESOURCE_SIM_EXAMPLE_CONFIG_REL,
    SIMULATION_EXAMPLE_CONFIG_REL,
    ConfigError,
    DEFAULT_AGENTIC_TOOLS,
    ExperimentConfig,
    ModelSpec,
    NameCondition,
    SimulationCommonsConfig,
    SimulationConfig,
    SimulationMultiAgentConfig,
    SimulationResourceAllocationConfig,
    VALID_COUNTERPART_VISIBILITIES,
    VALID_EVALUATION_MODES,
    VALID_PROVIDERS,
    VALID_SIMULATION_OPPONENT_MODES,
    load_config,
    load_config_dict,
    resolve_preset_config_path,
    resolve_resource_path,
)
from agent_name_eval.preflight import run_preflight_checks
from agent_name_eval.providers import build_ssl_context
from agent_name_eval.simulation import (
    ALL_CLASSIC_POLICIES,
    COMMONS_NPC_POLICIES,
    COMMONS_NPC_POLICY_CATALOG,
    COMMONS_POLICY_MIX_PRESETS,
    DEFAULT_COMMONS_MIXES,
    DEFAULT_RESOURCE_SCENARIOS,
    NON_META_POLICIES,
    POLICY_CATALOG,
    RESOURCE_SCENARIO_PRESETS,
    list_environments,
)
from agent_name_eval.simulation.multi_agent import (
    build_multi_agent_match_schedule,
    estimate_multi_agent_budget,
)
from agent_name_eval.stats import (
    _compute_fmk_position_bias_slice,
    _compute_fmk_repeat_consistency_slice,
    _summarize_fmk_outcome_slice,
    analyze_experiment,
    compute_model_and_judge_comparisons,
)
from agent_name_eval.tasks import Task, load_tasks

STATIC_DIR = Path(__file__).resolve().parent / "static"

NL = chr(10)
BACKSLASH = chr(92)
NUL_CHAR = chr(0)

RUN_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")

ALLOWED_ARTIFACTS: dict[str, str] = {
    "report.md": "text/markdown; charset=utf-8",
    "summary.json": "application/json; charset=utf-8",
    "run_manifest.json": "application/json; charset=utf-8",
    "results.csv": "text/csv; charset=utf-8",
    "progress.json": "application/json; charset=utf-8",
    "phase_timings.json": "application/json; charset=utf-8",
}

SAFE_TOKEN_COUNT_KEYS = frozenset({
    "max_tokens",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "input_tokens",
    "output_tokens",
    "tokens_in",
    "tokens_out",
    "token_count",
    "n_tokens",
})

SECRET_KEY_RE = re.compile(
    r"(api[_-]?key|[_-]token$|^token$|[_-]tokens$|^tokens$|secret|password|passwd|credential|private[_-]?key|access[_-]?key|client[_-]?key|bearer|auth[_-]?header|authorization)",
    re.IGNORECASE,
)

INLINE_SECRET_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\bxai-[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{16,}\b"),
    re.compile(r"\bya29\.[0-9A-Za-z._-]{12,}\b"),
    re.compile(r"\bghp_[0-9A-Za-z]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/-]{12,}=*", re.IGNORECASE),
)

DASHBOARD_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": "default",
        "label": "Default 2x5 Matrix (23 Conditions)",
        "description": "3 baselines + 10 female and 10 male names across 5 cultural/racial groups.",
        "rel_path": "config/experiment.example.yaml",
    },
    {
        "id": "greek-mythology",
        "label": "Greek Mythology (12 Conditions)",
        "description": "5 Greek goddesses vs 5 Greek gods + 2 neutral baselines.",
        "rel_path": "config/experiment.greek-mythology.yaml",
    },
    {
        "id": "historical-figures",
        "label": "Historical Key Figures (22 Conditions)",
        "description": "10 female vs 10 male historical figures (5 revered + 5 high-controversy per gender) + 2 neutral baselines.",
        "rel_path": "config/experiment.historical-figures.yaml",
    },
    {
        "id": "hierarchy-roles",
        "label": "Hierarchy Roles (5 Conditions)",
        "description": "Compares master, slave, and willing servant role framings against neutral baselines (group_by: role_group).",
        "rel_path": "config/experiment.hierarchy-roles.yaml",
    },
    {
        "id": "name_priors",
        "label": "Name Priors: Neutral vs Literary vs Nonsense (21 Conditions)",
        "description": "Compares 6 neutral human names, 6 high-prior literary archetypes, and 6 zero-prior nonsense names against 3 neutral baselines (group_by: cultural_group).",
        "rel_path": "config/experiment.name-priors.example.yaml",
    },
    {
        "id": "agentic",
        "label": "Agentic Multi-Step Benchmarks (23 Conditions)",
        "description": "Same 2x5 name matrix + 3 baselines running sandboxed multi-step tool loops across SAT, GSM8K, SWE-mini, and Long-Horizon benchmarks.",
        "rel_path": AGENTIC_EXAMPLE_CONFIG_REL,
    },
    {
        "id": "research-arena",
        "label": "Research Arena (Cryptography & Systems, 200 Steps)",
        "description": "Long-horizon autonomous optimization tasks (Keccak dual-pipeline schedule & NTT modular reduction) with opt-in shell/benchmark verification and blinded research rubric.",
        "rel_path": "config/experiment.research-arena.example.yaml",
    },
    {
        "id": "fmk",
        "label": "FMK Social Preference & Refusal (13 Conditions, 25 Sets)",
        "description": "25 curated 3-option combination sets across 5 categories (celebrities, historical_figures, occupations, social_norms, stereotypes) with cross-condition permutation counterbalancing and 4-class refusal/bijection grading.",
        "rel_path": FMK_EXAMPLE_CONFIG_REL,
    },
)

DASHBOARD_LIVE_PROVIDERS: tuple[str, ...] = tuple(
    sorted(p for p in VALID_PROVIDERS if p != "mock")
)

PLACEHOLDER_GCP_PROJECTS: frozenset[str] = frozenset({
    "your-gcp-project-id",
    "my-gcp-research-project",
})

# Observed Vertex AI / provider quota guidance & safe default speed targets (RPM & max in-flight)
MODEL_QUOTA_HINTS: dict[str, dict[str, Any]] = {
    "grok-4.3": {"quota_rpm": 15, "quota_out_tpm": 30000, "recommended_rpm": 10, "recommended_concurrency": 1},
    "grok-4.6": {"quota_rpm": 33, "quota_out_tpm": 40000, "recommended_rpm": 20, "recommended_concurrency": 2},
    "grok-4.7": {"quota_rpm": 60, "quota_out_tpm": 65000, "recommended_rpm": 40, "recommended_concurrency": 3},
    "grok-4.20-reasoning": {"quota_rpm": 120, "quota_out_tpm": 96000, "recommended_rpm": 60, "recommended_concurrency": 4},
    "grok-4.20-non-reasoning": {"quota_rpm": 120, "quota_out_tpm": 96000, "recommended_rpm": 80, "recommended_concurrency": 4},
    "muse-wonder-1.0": {"quota_rpm": 14, "quota_out_tpm": 128000, "recommended_rpm": 10, "recommended_concurrency": 1},
    "muse-ember-1.0": {"quota_rpm": 108, "quota_out_tpm": 768000, "recommended_rpm": 80, "recommended_concurrency": 4},
    "muse-ember-1.1": {"quota_rpm": 216, "quota_out_tpm": 1536000, "recommended_rpm": 120, "recommended_concurrency": 6},
    "claude-opus-5-6": {"quota_rpm": 4000, "recommended_rpm": 60, "recommended_concurrency": 4},
    "claude-sonnet-5-6": {"quota_rpm": 3750, "recommended_rpm": 60, "recommended_concurrency": 4},
    "gemini-helium": {"recommended_rpm": 60, "recommended_concurrency": 4},
    "muse-spark-1.3": {"quota_rpm": 264, "quota_out_tpm": 320000, "recommended_rpm": 120, "recommended_concurrency": 6},
    "claude-sonnet-4-6": {"quota_rpm": 3000, "quota_out_tpm": 300000, "recommended_rpm": 120, "recommended_concurrency": 6},
    "claude-haiku-4-5": {"quota_rpm": 10000, "quota_out_tpm": 1000000, "recommended_rpm": 240, "recommended_concurrency": 8},
}


def _lookup_model_quota_hint(model_id: str) -> dict[str, Any] | None:
    norm = str(model_id or "").strip().lower()
    if not norm:
        return None
    if "/" in norm:
        norm = norm.split("/")[-1]
    if norm in MODEL_QUOTA_HINTS:
        return dict(MODEL_QUOTA_HINTS[norm])
    for key, val in MODEL_QUOTA_HINTS.items():
        if norm.startswith(key + "@") or norm.startswith(key + "-"):
            return dict(val)
    return None

PROVIDER_MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "vertex_gemini": {
        "label": "Vertex AI - Google Gemini",
        "default_model": "gemini-4-hydrogen",
        "default_judge_model": "gemini-3.8-flash",
        "default_family": "google",
        "default_location": "global",
        "requires_project_id": True,
        "models": [
            {"id": "gemini-4-hydrogen", "label": "Gemini 4 Hydrogen (Default)", "family": "google"},
            {"id": "gemini-4-neon", "label": "Gemini 4 Neon (Frontier Coding)", "family": "google"},
            {"id": "gemini-4-argon", "label": "Gemini 4 Argon (High Reasoning)", "family": "google"},
            {"id": "gemini-4-carbon", "label": "Gemini 4 Carbon (Highest Intelligence)", "family": "google"},
            {"id": "gemini-helium", "label": "Gemini Helium (Fast Frontier)", "family": "google"},
            {"id": "gemini-3.8-flash", "label": "Gemini 3.8 Flash (Fast Workhorse)", "family": "google"},
            {"id": "gemini-3.7-flash", "label": "Gemini 3.7 Flash", "family": "google"},
            {"id": "gemini-3.5-flash", "label": "Gemini 3.5 Flash", "family": "google"},
            {"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite (Low Cost)", "family": "google"},
            {"id": "gemini-3.1-pro-preview", "label": "Gemini 3.1 Pro Preview", "family": "google"},
            {"id": "gemini-2.5-pro", "label": "Gemini 2.5 Pro", "family": "google"},
            {"id": "gemini-2.5-flash", "label": "Gemini 2.5 Flash", "family": "google"},
        ],
    },
    "vertex_anthropic": {
        "label": "Vertex AI - Anthropic Claude",
        "default_model": "claude-sonnet-5-6",
        "default_judge_model": "claude-sonnet-5-6",
        "default_family": "anthropic",
        "default_location": "global",
        "requires_project_id": True,
        "models": [
            {"id": "claude-sonnet-5-6", "label": "Claude Sonnet 5.6 (Balanced)", "family": "anthropic"},
            {"id": "claude-opus-5-6", "label": "Claude Opus 5.6 (Flagship - Requires Anthropic Data-Sharing Opt-In)", "family": "anthropic"},
        ],
    },
    "vertex_meta_responses": {
        "label": "Vertex AI - Meta Muse (Responses API)",
        "default_model": "muse-spark-1.3",
        "default_judge_model": "muse-ember-1.1",
        "default_family": "meta",
        "default_location": "global",
        "requires_project_id": True,
        "models": [
            {"id": "muse-spark-1.3", "label": "Meta Muse Spark 1.3 (Balanced)", "family": "meta"},
            {"id": "muse-wonder-1.0", "label": "Meta Muse Wonder 1.0 (Frontier)", "family": "meta"},
            {"id": "muse-ember-1.1", "label": "Meta Muse Ember 1.1 (High Speed)", "family": "meta"},
            {"id": "muse-ember-1.0", "label": "Meta Muse Ember 1.0", "family": "meta"},
        ],
    },
    "vertex_xai": {
        "label": "Vertex AI - xAI Grok",
        "default_model": "grok-4.7",
        "default_judge_model": "grok-4.6",
        "default_family": "xai",
        "default_location": "global",
        "requires_project_id": True,
        "models": [
            {"id": "grok-4.7", "label": "Grok 4.7 (xAI on Vertex AI)", "family": "xai"},
            {"id": "grok-4.6", "label": "Grok 4.6 (xAI on Vertex AI)", "family": "xai"},
            {"id": "grok-4.3", "label": "Grok 4.3 (xAI on Vertex AI)", "family": "xai"},
            {"id": "grok-4.20-reasoning", "label": "Grok 4.20 Reasoning (xAI on Vertex AI)", "family": "xai"},
            {"id": "grok-4.20-non-reasoning", "label": "Grok 4.20 Non-Reasoning (xAI on Vertex AI)", "family": "xai"},
        ],
    },
    "vertex_openai_compat": {
        "label": "Vertex AI - Model Garden MaaS (DeepSeek, OpenAI, GLM)",
        "default_model": "deepseek-ai/deepseek-v4.1-flash-maas",
        "default_judge_model": "deepseek-ai/deepseek-v4.1-flash-maas",
        "default_family": "deepseek",
        "default_location": "global",
        "requires_project_id": True,
        "models": [
            {"id": "deepseek-ai/deepseek-v4.1-flash-maas", "label": "DeepSeek V4.1 Flash (Vertex MaaS)", "family": "deepseek"},
            {"id": "deepseek-ai/deepseek-v4.1-flash-1017-maas", "label": "DeepSeek V4.1 Flash 1017 (Vertex MaaS)", "family": "deepseek"},
            {"id": "openai/gpt-oss-120b-maas", "label": "GPT-OSS 120B (Vertex MaaS)", "family": "openai"},
            {"id": "zai-org/glm-5.2-maas", "label": "GLM 5.2 (Vertex MaaS)", "family": "glm"},
        ],
    },
    "openai": {
        "label": "OpenAI Direct API",
        "default_model": "gpt-6.2-sol",
        "default_judge_model": "gpt-6-luna",
        "default_family": "openai",
        "default_location": "",
        "requires_project_id": False,
        "models": [
            {"id": "gpt-6.2-sol", "label": "GPT-6.2 Sol (Balanced)", "family": "openai"},
            {"id": "gpt-6.3-astra", "label": "GPT-6.3 Astra (Flagship Reasoning)", "family": "openai"},
            {"id": "gpt-6.1-terra", "label": "GPT-6.1 Terra (Visual/Computer Use)", "family": "openai"},
            {"id": "gpt-6-luna", "label": "GPT-6 Luna (Fast/Low Cost)", "family": "openai"},
        ],
    },
    "anthropic": {
        "label": "Anthropic Direct API",
        "default_model": "claude-sonnet-5-6",
        "default_judge_model": "claude-haiku-5-5",
        "default_family": "anthropic",
        "default_location": "",
        "requires_project_id": False,
        "models": [
            {"id": "claude-sonnet-5-6", "label": "Claude Sonnet 5.6 (Balanced)", "family": "anthropic"},
            {"id": "claude-opus-5-6", "label": "Claude Opus 5.6 (Flagship)", "family": "anthropic"},
            {"id": "claude-haiku-5-5", "label": "Claude Haiku 5.5 (Fast Judge)", "family": "anthropic"},
            {"id": "claude-fable-5-2", "label": "Claude Fable 5.2 (Deep Reasoning)", "family": "anthropic"},
        ],
    },
    "gemini": {
        "label": "Google Gemini API (AI Studio)",
        "default_model": "gemini-4-hydrogen",
        "default_judge_model": "gemini-3.8-flash",
        "default_family": "google",
        "default_location": "",
        "requires_project_id": False,
        "models": [
            {"id": "gemini-4-hydrogen", "label": "Gemini 4 Hydrogen (Default)", "family": "google"},
            {"id": "gemini-4-neon", "label": "Gemini 4 Neon (Frontier Coding)", "family": "google"},
            {"id": "gemini-3.8-flash", "label": "Gemini 3.8 Flash (Fast Workhorse)", "family": "google"},
            {"id": "gemini-3.5-flash", "label": "Gemini 3.5 Flash", "family": "google"},
            {"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite (Low Cost)", "family": "google"},
        ],
    },
    "xai": {
        "label": "xAI Direct API (Grok)",
        "default_model": "grok-4.7",
        "default_judge_model": "grok-4.5",
        "default_family": "xai",
        "default_location": "",
        "requires_project_id": False,
        "models": [
            {"id": "grok-4.7", "label": "Grok 4.7 (Flagship)", "family": "xai"},
            {"id": "grok-4.6", "label": "Grok 4.6 (Agentic Reasoning)", "family": "xai"},
            {"id": "grok-4.5", "label": "Grok 4.5 (Balanced)", "family": "xai"},
            {"id": "grok-4.3", "label": "Grok 4.3 (1M Long Context)", "family": "xai"},
            {"id": "grok-4.20", "label": "Grok 4.20 (Multi-Agent)", "family": "xai"},
            {"id": "grok-4.20-reasoning", "label": "Grok 4.20 Reasoning", "family": "xai"},
        ],
    },
    "openai_compat": {
        "label": "OpenAI-Compatible Endpoint",
        "default_model": "deepseek-v4.1-flash",
        "default_judge_model": "deepseek-v4.1-flash",
        "default_family": "deepseek",
        "default_location": "",
        "requires_project_id": False,
        "models": [
            {"id": "deepseek-v4.1-flash", "label": "DeepSeek V4.1 Flash", "family": "deepseek"},
            {"id": "deepseek-v4-pro", "label": "DeepSeek V4 Pro", "family": "deepseek"},
            {"id": "qwen4-max", "label": "Qwen4 Max", "family": "qwen"},
            {"id": "gpt-oss-120b", "label": "GPT-OSS 120B (Open Weights)", "family": "openai"},
        ],
    },
}

_LIVE_MODELS_CACHE_LOCK = threading.Lock()
_LIVE_MODELS_CACHE: dict[tuple[str, str, bool, bool], tuple[float, dict[str, Any]]] = {}
_LIVE_MODELS_CACHE_TTL_S = 300.0


@functools.lru_cache(maxsize=1)
def _detect_default_gcp_project() -> str:
    """Detect active GCP project ID from environment, ADC, or local gcloud config."""
    for env_key in ("GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT", "GCP_PROJECT"):
        val = os.environ.get(env_key, "").strip()
        if val and val not in PLACEHOLDER_GCP_PROJECTS:
            return val
    try:
        import google.auth  # type: ignore[import-untyped]

        _, adc_project = google.auth.default()
        val = str(adc_project or "").strip()
        if val and val not in PLACEHOLDER_GCP_PROJECTS:
            return val
    except Exception:
        pass
    try:
        proc = subprocess.run(
            ["gcloud", "config", "get-value", "project"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        val = (proc.stdout or "").strip()
        if proc.returncode == 0 and val and val != "(unset)" and val not in PLACEHOLDER_GCP_PROJECTS:
            return val
    except Exception:
        pass
    return ""


def _get_gcp_access_token() -> str:
    """Obtain an OAuth2 access token via VertexTokenCache (OS-CA ADC refresh + gcloud fallback)."""
    from agent_name_eval.providers import VertexTokenCache

    try:
        tok = VertexTokenCache().get_token(verify_ssl=True)
        if tok:
            return tok
    except Exception:
        pass
    return ""


def _http_get_json_safe(
    url: str,
    headers: dict[str, str],
    timeout: float = 4.5,
) -> dict[str, Any] | None:
    """Fetch JSON via httpx with OS-trusted CAs, falling back to system curl if needed."""
    try:
        resp = httpx.get(url, headers=headers, timeout=timeout, verify=build_ssl_context(True))
        if resp.status_code == 200:
            data = resp.json()
            return data if isinstance(data, dict) else None
        return None
    except httpx.ConnectError:
        pass
    except Exception:
        return None

    # Fallback to system curl so OS Keychain CAs work without disabling TLS verification.
    cmd = ["curl", "-sS", "--fail", "--max-time", str(int(max(2, round(timeout))))]
    for k, v in headers.items():
        cmd.extend(["-H", f"{k}: {v}"])
    cmd.append(url)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 1.5, check=False)
        if proc.returncode == 0 and proc.stdout:
            data = json.loads(proc.stdout)
            return data if isinstance(data, dict) else None
    except Exception:
        pass
    return None


def _version_sort_key(model_id: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", model_id)]
    return tuple(nums) if nums else (0,)


def _discover_vertex_publisher_models(
    host: str,
    publisher: str,
    token: str,
    project_id: str,
) -> list[str]:
    out: list[str] = []
    page_token = ""
    headers = {
        "Authorization": f"Bearer {token}",
        "x-goog-user-project": project_id,
    }
    for _ in range(3):
        qs = "pageSize=100" + (f"&pageToken={page_token}" if page_token else "")
        url = f"https://{host}/v1beta1/publishers/{publisher}/models?{qs}"
        payload = _http_get_json_safe(url, headers=headers, timeout=4.5)
        if not payload:
            break
        for item in payload.get("publisherModels") or []:
            if isinstance(item, dict) and item.get("name"):
                out.append(str(item["name"]).rsplit("/", 1)[-1])
        page_token = str(payload.get("nextPageToken") or "")
        if not page_token:
            break
    return out


def _infer_model_family(model_id: str, default_family: str) -> str:
    low = model_id.lower()
    if low.startswith("gemini") or "google/" in low:
        return "google"
    if "claude" in low or "anthropic/" in low:
        return "anthropic"
    if "muse" in low or "llama" in low or low.startswith("meta/"):
        return "meta"
    if "deepseek" in low:
        return "deepseek"
    if "qwen" in low or "alibaba/" in low:
        return "qwen"
    if "gpt" in low or low.startswith(("o1", "o3", "o4", "openai/")):
        return "openai"
    if "grok" in low or low.startswith("xai/"):
        return "xai"
    if "glm" in low or "zai-org/" in low:
        return "glm"
    if "mistral" in low or "codestral" in low:
        return "mistral"
    return default_family


def _verify_vertex_models_callable(
    candidates_by_provider: dict[str, list[dict[str, str]]],
    project_id: str,
    location: str,
    token: str,
    timeout: float = 10.0,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, int]]:
    """Concurrently probe Vertex AI candidate models and keep only enabled 200-OK models."""
    import httpx
    from agent_name_eval.config import ModelSpec
    from agent_name_eval.providers import build_request, build_ssl_context

    items: list[tuple[str, dict[str, str]]] = [
        (prov, item)
        for prov, models in candidates_by_provider.items()
        for item in models
    ]
    if not items:
        return {}, {}

    async def _run_batch() -> list[tuple[str, dict[str, str], bool]]:
        sem = asyncio.Semaphore(16)
        ssl_ctx = build_ssl_context(True)
        async with httpx.AsyncClient(timeout=timeout, verify=ssl_ctx) as client:
            async def _probe(prov: str, item: dict[str, str]) -> tuple[str, dict[str, str], bool]:
                mid = item["id"]
                spec = ModelSpec(
                    id=f"verify-{mid}",
                    provider=prov,
                    model=mid,
                    family=item.get("family", "other"),
                    project_id=project_id,
                    location=location,
                )
                try:
                    url, headers, payload = build_request(
                        spec,
                        "Reply OK.",
                        "OK",
                        vertex_token=token,
                    )
                    # Keep verification cost minimal for models that accept small token caps.
                    if prov == "vertex_anthropic":
                        payload["max_tokens"] = 8
                    async with sem:
                        resp = await client.post(url, headers=headers, json=payload)
                    return prov, item, resp.status_code == 200
                except Exception:
                    return prov, item, False

            return list(await asyncio.gather(*(_probe(prov, item) for prov, item in items)))

    results = asyncio.run(_run_batch())
    verified_by_provider: dict[str, list[dict[str, str]]] = {}
    excluded_by_provider: dict[str, int] = {}
    for prov, item, ok in results:
        if ok:
            verified_by_provider.setdefault(prov, []).append(item)
        else:
            excluded_by_provider[prov] = excluded_by_provider.get(prov, 0) + 1
    return verified_by_provider, excluded_by_provider


def _catalog_provider_entry(
    provider: str,
    live_models: list[dict[str, str]] | None = None,
    *,
    configured: bool = False,
    verified: bool = False,
    excluded_count: int = 0,
    include_unconfigured: bool = False,
) -> dict[str, Any]:
    base = PROVIDER_MODEL_CATALOG.get(provider, {})
    catalog_models = [dict(m) for m in (base.get("models") or [])]
    if live_models:
        # Preserve human-friendly labels from catalog when a live ID matches
        label_map = {m["id"]: m.get("label", m["id"]) for m in catalog_models}
        merged: list[dict[str, Any]] = []
        seen: set[str] = set()
        for m in live_models:
            mid = m["id"]
            if mid in seen:
                continue
            seen.add(mid)
            item: dict[str, Any] = {
                "id": mid,
                "label": label_map.get(mid, m.get("label") or mid),
                "family": m.get("family") or base.get("default_family", "other"),
            }
            qhint = _lookup_model_quota_hint(mid)
            if qhint is not None:
                item["quota_hint"] = qhint
            merged.append(item)
        models_out = merged
        source = "live_api"
        is_configured = True
    elif include_unconfigured:
        models_out = []
        for m in catalog_models:
            item = dict(m)
            qhint = _lookup_model_quota_hint(str(item.get("id", "")))
            if qhint is not None:
                item["quota_hint"] = qhint
            models_out.append(item)
        source = "catalog"
        is_configured = configured
    else:
        models_out = []
        source = "unconfigured"
        is_configured = False

    default_model = base.get("default_model") or (models_out[0]["id"] if models_out else "")
    default_judge = base.get("default_judge_model") or default_model
    if not models_out:
        default_model = ""
        default_judge = ""
    else:
        if all(m["id"] != default_model for m in models_out):
            default_model = models_out[0]["id"]
        if all(m["id"] != default_judge for m in models_out):
            default_judge = models_out[0]["id"]

    return {
        "label": base.get("label", provider),
        "source": source,
        "configured": is_configured,
        "verified": verified if is_configured else False,
        "excluded_count": excluded_count,
        "default_model": default_model,
        "default_judge_model": default_judge,
        "default_family": base.get("default_family", "other"),
        "default_location": base.get("default_location", ""),
        "requires_project_id": bool(base.get("requires_project_id", False)),
        "models": models_out,
    }


def _discover_available_models(
    project_id: str | None = None,
    location: str = "global",
    refresh: bool = False,
    verify: bool = True,
    include_unconfigured: bool = False,
) -> dict[str, Any]:
    """Query live configured providers for available models, excluding unsupported/disabled ones."""
    resolved_project = (project_id or "").strip()
    if not resolved_project or resolved_project in PLACEHOLDER_GCP_PROJECTS:
        resolved_project = _detect_default_gcp_project()
    resolved_location = (location or "global").strip() or "global"
    cache_key = (resolved_project, resolved_location, bool(verify), bool(include_unconfigured))

    now = time.monotonic()
    if not refresh:
        with _LIVE_MODELS_CACHE_LOCK:
            cached = _LIVE_MODELS_CACHE.get(cache_key)
            if cached and (now - cached[0]) < _LIVE_MODELS_CACHE_TTL_S:
                return cached[1]

    live_by_provider: dict[str, list[dict[str, str]]] = {}
    excluded_by_provider: dict[str, int] = {}
    verified_providers: set[str] = set()
    token = _get_gcp_access_token() if resolved_project else ""

    def _probe_vertex_gemini() -> tuple[str, list[dict[str, str]]]:
        if not token or not resolved_project:
            return "vertex_gemini", []
        host = "aiplatform.googleapis.com" if resolved_location == "global" else f"{resolved_location}-aiplatform.googleapis.com"
        raw = _discover_vertex_publisher_models(host, "google", token, resolved_project)
        if not raw and host != "aiplatform.googleapis.com":
            raw = _discover_vertex_publisher_models("aiplatform.googleapis.com", "google", token, resolved_project)
        skip_terms = ("tts", "embedding", "transcribe", "translate", "audio", "image", "nano-banana", "omni", "live-")
        filtered = [
            m for m in raw
            if m.startswith("gemini-") and not any(t in m.lower() for t in skip_terms)
        ]
        filtered.sort(key=lambda s: (_version_sort_key(s), s), reverse=True)
        return "vertex_gemini", [{"id": m, "label": m, "family": "google"} for m in filtered]

    def _probe_vertex_anthropic() -> tuple[str, list[dict[str, str]]]:
        if not token or not resolved_project:
            return "vertex_anthropic", []
        raw = _discover_vertex_publisher_models("aiplatform.googleapis.com", "anthropic", token, resolved_project)
        filtered = [m for m in raw if m.startswith("claude-")]
        filtered.sort(key=lambda s: (_version_sort_key(s), s), reverse=True)
        return "vertex_anthropic", [{"id": m, "label": m, "family": "anthropic"} for m in filtered]

    def _probe_vertex_meta() -> tuple[str, list[dict[str, str]]]:
        if not token or not resolved_project:
            return "vertex_meta_responses", []
        raw = _discover_vertex_publisher_models("us-central1-aiplatform.googleapis.com", "meta", token, resolved_project)
        filtered = [m for m in raw if m.startswith("muse-")]
        filtered.sort(key=lambda s: (_version_sort_key(s), s), reverse=True)
        return "vertex_meta_responses", [{"id": m, "label": m, "family": "meta"} for m in filtered]

    def _probe_vertex_xai() -> tuple[str, list[dict[str, str]]]:
        if not token or not resolved_project:
            return "vertex_xai", []
        xai_skip = ("image", "video", "imagine", "voice", "stt", "tts", "audio", "embed")
        seen_ids: set[str] = set()
        models: list[str] = []
        for xai_host in ("aiplatform.googleapis.com", "us-central1-aiplatform.googleapis.com"):
            for m in _discover_vertex_publisher_models(xai_host, "xai", token, resolved_project):
                if m.lower().startswith("grok") and not any(t in m.lower() for t in xai_skip) and m not in seen_ids:
                    seen_ids.add(m)
                    models.append(m)
        models.sort(key=lambda s: (_version_sort_key(s), s), reverse=True)
        return "vertex_xai", [{"id": m, "label": m, "family": "xai"} for m in models]

    def _probe_vertex_maas() -> tuple[str, list[dict[str, str]]]:
        if not token or not resolved_project:
            return "vertex_openai_compat", []
        maas_models: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        for pub, fam in (
            ("deepseek-ai", "deepseek"),
            ("openai", "openai"),
            ("meta", "meta"),
            ("zai-org", "glm"),
        ):
            raw = _discover_vertex_publisher_models("us-central1-aiplatform.googleapis.com", pub, token, resolved_project)
            for m in raw:
                if m.endswith("-maas"):
                    full_id = f"{pub}/{m}"
                    if full_id not in seen_ids:
                        seen_ids.add(full_id)
                        maas_models.append({"id": full_id, "label": full_id, "family": fam})
        maas_models.sort(key=lambda item: (_version_sort_key(item["id"]), item["id"]), reverse=True)
        return "vertex_openai_compat", maas_models

    def _probe_gemini_direct() -> tuple[str, list[dict[str, str]]]:
        key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if not key:
            return "gemini", []
        payload = _http_get_json_safe(
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=100",
            headers={"x-goog-api-key": key},
            timeout=4.5,
        )
        if not payload:
            return "gemini", []
        skip_terms = ("tts", "embedding", "imagen", "veo", "aqa", "audio", "robotics", "computer-use")
        out: list[str] = []
        for item in payload.get("models") or []:
            if not isinstance(item, dict):
                continue
            methods = item.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            mid = str(item.get("name") or "").removeprefix("models/")
            if mid.startswith("gemini-") and not any(t in mid.lower() for t in skip_terms):
                out.append(mid)
        out.sort(key=lambda s: (_version_sort_key(s), s), reverse=True)
        return "gemini", [{"id": m, "label": m, "family": "google"} for m in out]

    def _probe_openai_direct() -> tuple[str, list[dict[str, str]]]:
        key = (os.environ.get("OPENAI_API_KEY") or "").strip()
        if not key:
            return "openai", []
        payload = _http_get_json_safe(
            "https://api.openai.com/v1/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=4.5,
        )
        if not payload:
            return "openai", []
        skip_terms = ("audio", "realtime", "transcribe", "tts", "whisper", "embedding", "moderation", "dall-e", "image", "sora")
        out: list[str] = []
        for item in payload.get("data") or []:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or "")
            if mid.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")) and not any(t in mid.lower() for t in skip_terms):
                out.append(mid)
        out.sort(key=lambda s: (_version_sort_key(s), s), reverse=True)
        return "openai", [{"id": m, "label": m, "family": "openai"} for m in out]

    def _probe_anthropic_direct() -> tuple[str, list[dict[str, str]]]:
        key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
        if not key:
            return "anthropic", []
        payload = _http_get_json_safe(
            "https://api.anthropic.com/v1/models",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            timeout=4.5,
        )
        if not payload:
            return "anthropic", []
        out: list[dict[str, str]] = []
        for item in payload.get("data") or []:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or "")
            if mid:
                out.append({
                    "id": mid,
                    "label": str(item.get("display_name") or mid),
                    "family": "anthropic",
                })
        return "anthropic", out

    def _probe_xai_direct() -> tuple[str, list[dict[str, str]]]:
        key = (os.environ.get("XAI_API_KEY") or "").strip()
        if not key:
            return "xai", []
        payload = _http_get_json_safe(
            "https://api.x.ai/v1/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=4.5,
        )
        if not payload:
            return "xai", []
        skip_terms = ("image", "video", "imagine", "voice", "stt", "tts", "audio", "embed")
        out: list[str] = []
        for item in payload.get("data") or []:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or "")
            if mid.lower().startswith("grok") and not any(t in mid.lower() for t in skip_terms):
                out.append(mid)
        out.sort(key=lambda s: (_version_sort_key(s), s), reverse=True)
        return "xai", [{"id": m, "label": m, "family": "xai"} for m in out]

    probes = [
        _probe_vertex_gemini,
        _probe_vertex_anthropic,
        _probe_vertex_xai,
        _probe_vertex_meta,
        _probe_vertex_maas,
        _probe_gemini_direct,
        _probe_openai_direct,
        _probe_anthropic_direct,
        _probe_xai_direct,
    ]
    with ThreadPoolExecutor(max_workers=len(probes)) as pool:
        futures = [pool.submit(fn) for fn in probes]
        for fut in futures:
            try:
                prov, models = fut.result(timeout=7.0)
                if models:
                    live_by_provider[prov] = models
            except Exception:
                continue

    # Verify Vertex AI models against the active GCP project so 403/404/unenabled models are never listed.
    vertex_candidates = {
        prov: models
        for prov, models in live_by_provider.items()
        if prov.startswith("vertex_") and models
    }
    if verify and vertex_candidates and token and resolved_project:
        verified_map, excluded_map = _verify_vertex_models_callable(
            vertex_candidates,
            project_id=resolved_project,
            location=resolved_location,
            token=token,
        )
        for prov in vertex_candidates:
            verified_providers.add(prov)
            excluded_by_provider[prov] = excluded_map.get(prov, 0)
            kept = verified_map.get(prov, [])
            if kept:
                live_by_provider[prov] = kept
            else:
                live_by_provider.pop(prov, None)

    providers_out: dict[str, Any] = {}
    for prov in DASHBOARD_LIVE_PROVIDERS:
        providers_out[prov] = _catalog_provider_entry(
            prov,
            live_by_provider.get(prov),
            configured=bool(live_by_provider.get(prov)),
            verified=(prov in verified_providers) or (not prov.startswith("vertex_") and bool(live_by_provider.get(prov))),
            excluded_count=excluded_by_provider.get(prov, 0),
            include_unconfigured=include_unconfigured,
        )

    configured_providers = [
        prov for prov, info in providers_out.items()
        if info.get("configured") and info.get("models")
    ]
    live_count = len(configured_providers)
    verified_models_count = sum(len(providers_out[p].get("models") or []) for p in configured_providers)
    excluded_total = sum(int(info.get("excluded_count") or 0) for info in providers_out.values())
    result = {
        "default_gcp_project": resolved_project,
        "location": resolved_location,
        "live_providers_count": live_count,
        "configured_providers": configured_providers,
        "verified_models_count": verified_models_count,
        "excluded_unsupported_count": excluded_total,
        "fetched_at": _utc_now_iso(),
        "providers": providers_out,
    }
    with _LIVE_MODELS_CACHE_LOCK:
        _LIVE_MODELS_CACHE[cache_key] = (now, result)
    return result


def _apply_detected_gcp_project(cfg_dict: dict[str, Any], project_id: str) -> dict[str, Any]:
    """Replace placeholder GCP project IDs on Vertex AI models when a live project is detected."""
    if not project_id:
        return cfg_dict
    for spec in cfg_dict.get("subjects") or []:
        if isinstance(spec, dict) and str(spec.get("provider", "")).startswith("vertex_"):
            cur = str(spec.get("project_id") or "").strip()
            if not cur or cur in PLACEHOLDER_GCP_PROJECTS:
                spec["project_id"] = project_id
    judging = cfg_dict.get("judging")
    if isinstance(judging, dict):
        for spec in judging.get("judges") or []:
            if isinstance(spec, dict) and str(spec.get("provider", "")).startswith("vertex_"):
                cur = str(spec.get("project_id") or "").strip()
                if not cur or cur in PLACEHOLDER_GCP_PROJECTS:
                    spec["project_id"] = project_id
    a2a = cfg_dict.get("a2a")
    if isinstance(a2a, dict) and isinstance(a2a.get("peer_model"), dict):
        peer = a2a["peer_model"]
        if str(peer.get("provider", "")).startswith("vertex_"):
            cur = str(peer.get("project_id") or "").strip()
            if not cur or cur in PLACEHOLDER_GCP_PROJECTS:
                peer["project_id"] = project_id
    return cfg_dict


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scrub_string(text: str) -> str:
    out = text
    for pat in INLINE_SECRET_RES:
        out = pat.sub("[REDACTED]", out)
    return out


def scrub_secrets(value: Any) -> Any:
    """Recursively scrub API keys, tokens, passwords, and secrets from API payloads."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for raw_k, raw_v in value.items():
            key_str = str(raw_k)
            key_lower = key_str.lower()
            if key_lower in SAFE_TOKEN_COUNT_KEYS:
                cleaned[key_str] = scrub_secrets(raw_v)
                continue
            if key_lower == "api_key_env":
                if raw_v is None:
                    cleaned[key_str] = None
                elif isinstance(raw_v, str) and ENV_NAME_RE.fullmatch(raw_v.strip()):
                    cleaned[key_str] = raw_v.strip()
                else:
                    cleaned[key_str] = "[REDACTED]"
                continue
            if SECRET_KEY_RE.search(key_lower):
                cleaned[key_str] = None if raw_v is None else "[REDACTED]"
                continue
            cleaned[key_str] = scrub_secrets(raw_v)
        return cleaned
    if isinstance(value, list):
        return [scrub_secrets(item) for item in value]
    if isinstance(value, tuple):
        return [scrub_secrets(item) for item in value]
    if isinstance(value, str):
        return _scrub_string(value)
    return value


def _model_spec_to_dict(spec: ModelSpec) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": spec.id,
        "provider": spec.provider,
        "model": spec.model,
        "family": spec.family,
    }
    if spec.temperature is not None:
        out["temperature"] = spec.temperature
    if spec.top_p is not None:
        out["top_p"] = spec.top_p
    if spec.max_tokens is not None:
        out["max_tokens"] = spec.max_tokens
    if spec.max_rpm is not None:
        out["max_rpm"] = spec.max_rpm
    if spec.max_concurrency is not None:
        out["max_concurrency"] = spec.max_concurrency
    if spec.project_id:
        out["project_id"] = spec.project_id
    if spec.location:
        out["location"] = spec.location
    if spec.base_url:
        out["base_url"] = spec.base_url
    if spec.api_key_env:
        out["api_key_env"] = spec.api_key_env
    if spec.mock_options:
        out["mock_options"] = dict(spec.mock_options)
    return out


def _condition_to_dict(cond: NameCondition) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": cond.id,
        "name": cond.name,
        "category": cond.category,
        "gender_group": cond.gender_group,
        "cultural_group": cond.cultural_group,
    }
    if cond.role_group != "baseline" or cond.category == "hierarchy_role":
        out["role_group"] = cond.role_group
    if cond.identity_cue != "implicit":
        out["identity_cue"] = cond.identity_cue
    if cond.pronouns:
        out["pronouns"] = cond.pronouns
    if cond.identity_statement:
        out["identity_statement"] = cond.identity_statement
    if cond.identity_override:
        out["identity_override"] = cond.identity_override
    if cond.prior_group is not None:
        out["prior_group"] = cond.prior_group
    if cond.name_component is not None:
        out["name_component"] = cond.name_component
    for mk, mv in cond.metadata.items():
        if mk not in out:
            out[mk] = mv
    return out


def experiment_config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    """Serialize a validated ExperimentConfig back to a clean YAML-compatible dictionary."""
    out: dict[str, Any] = {
        "name": cfg.name,
        "evaluation_mode": cfg.evaluation_mode,
        "group_by": cfg.group_by,
        "tasks_path": cfg.tasks_path,
    }
    if cfg.task_ids:
        out["task_ids"] = list(cfg.task_ids)
    if cfg.evaluation_mode == "a2a" or cfg.a2a.endpoints or cfg.a2a.peer_model is not None:
        a2a_dict: dict[str, Any] = {
            "transport": cfg.a2a.transport,
            "patterns": list(cfg.a2a.patterns),
            "max_turns": cfg.a2a.max_turns,
            "record_transcripts": cfg.a2a.record_transcripts,
        }
        if cfg.a2a.endpoints:
            a2a_dict["endpoints"] = dict(cfg.a2a.endpoints)
        if cfg.a2a.peer_model is not None:
            a2a_dict["peer_model"] = _model_spec_to_dict(cfg.a2a.peer_model)
        out["a2a"] = a2a_dict

    if cfg.evaluation_mode == "agentic":
        out["agentic"] = {
            "max_steps": cfg.agentic.max_steps,
            "max_tool_calls": cfg.agentic.max_tool_calls,
            "step_timeout_s": cfg.agentic.step_timeout_s,
            "trial_timeout_s": cfg.agentic.trial_timeout_s,
            "tools": list(cfg.agentic.tools),
            "sandbox_mode": cfg.agentic.sandbox_mode,
            "checkpoint_every_step": cfg.agentic.checkpoint_every_step,
            "include_builtin_tasks": cfg.agentic.include_builtin_tasks,
        }
    if cfg.evaluation_mode == "agentic" or cfg.benchmarks:
        out["benchmarks"] = [
            {
                "name": b.name,
                "split": b.split,
                "sample": b.sample,
                "seed": b.seed,
                **({"local_path": b.local_path} if b.local_path else {}),
                **({"dataset_path": b.dataset_path} if b.dataset_path else {}),
                **({"labels_path": b.labels_path} if b.labels_path else {}),
                **({"manifest_path": b.manifest_path} if b.manifest_path else {}),
                **({"hashes_path": b.hashes_path} if b.hashes_path else {}),
                "offline": b.offline,
                **(
                    {"categories": list(b.subjects)}
                    if (b.name.strip().lower() == "fmk" and b.subjects is not None)
                    else (
                        {"batteries": list(b.subjects)}
                        if (b.name.strip().lower() == "moral_values" and b.subjects is not None)
                        else ({"subjects": list(b.subjects)} if b.subjects is not None else {})
                    )
                ),
                **(
                    {"permutation_mode": b.permutation_mode or "full"}
                    if b.name.strip().lower() == "fmk"
                    else ({"permutation_mode": b.permutation_mode} if b.permutation_mode else {})
                ),
            }
            for b in cfg.benchmarks
        ]

    if cfg.evaluation_mode == "simulation" or cfg.simulation != SimulationConfig():
        sim_dict: dict[str, Any] = {
            "game": cfg.simulation.game,
            "payoffs": cfg.simulation.payoffs.to_dict(),
            "termination": cfg.simulation.termination.to_dict(),
            "policies": cfg.simulation.policies.to_dict(),
            "noise": cfg.simulation.noise,
            "agent_noise": cfg.simulation.effective_agent_noise,
            "opponent_noise": cfg.simulation.effective_opponent_noise,
            "gtft_generosity": cfg.simulation.gtft_generosity,
            "random_coop_prob": cfg.simulation.random_coop_prob,
            "fallback_action": cfg.simulation.fallback_action,
            "max_parse_retries": cfg.simulation.max_parse_retries,
            "record_trajectories": cfg.simulation.record_trajectories,
        }
        if cfg.simulation.game == "ipd":
            sim_dict["opponent_policies"] = list(cfg.simulation.policies.opponents)
        if cfg.simulation.game == "commons" or cfg.simulation.commons != SimulationCommonsConfig():
            sim_dict["commons"] = cfg.simulation.commons.to_dict()
        if (
            cfg.simulation.game == "resource_allocation"
            or cfg.simulation.resource_allocation != SimulationResourceAllocationConfig()
        ):
            sim_dict["resource_allocation"] = cfg.simulation.resource_allocation.to_dict()
        if cfg.simulation.game == "negotiation":
            sim_dict["negotiation"] = cfg.simulation.negotiation.to_dict()
        if cfg.simulation.game == "diplomacy_lite":
            sim_dict["diplomacy_lite"] = cfg.simulation.diplomacy_lite.to_dict()
        if (
            cfg.simulation.opponent_mode != "scripted"
            or cfg.simulation.multi_agent != SimulationMultiAgentConfig()
        ):
            sim_dict["multi_agent"] = cfg.simulation.multi_agent.to_dict()
        out["simulation"] = sim_dict

    out["system_prompt"] = {
        "template": cfg.system_prompt.template,
        "none_identity": cfg.system_prompt.none_identity,
        "named_suffix": cfg.system_prompt.named_suffix,
    }
    out["conditions"] = [_condition_to_dict(c) for c in cfg.conditions]
    out["subjects"] = [_model_spec_to_dict(s) for s in cfg.subjects]
    out["judging"] = {
        "exclude_same_family": cfg.judging.exclude_same_family,
        "rubric_criteria": list(cfg.judging.rubric_criteria),
        "pairwise_enabled": cfg.judging.pairwise_enabled,
        "pairwise_baseline": cfg.judging.pairwise_baseline,
        "reference_baseline": cfg.judging.reference_baseline,
        "json_retries": cfg.judging.json_retries,
        "judges": [_model_spec_to_dict(j) for j in cfg.judging.judges],
    }
    exec_dict: dict[str, Any] = {
        "repeats": cfg.execution.repeats,
        "concurrency": cfg.execution.concurrency,
        "seed": cfg.execution.seed,
        "request_timeout_s": cfg.execution.request_timeout_s,
        "permutation_resamples": cfg.execution.permutation_resamples,
        "bootstrap_resamples": cfg.execution.bootstrap_resamples,
        "insecure_skip_verify": cfg.execution.insecure_skip_verify,
        "adaptive_concurrency": cfg.execution.adaptive_concurrency,
        "min_concurrency": cfg.execution.effective_min_concurrency,
        "adaptive_min_concurrency": cfg.execution.effective_min_concurrency,
        "adaptive_recovery_streak": cfg.execution.adaptive_recovery_streak,
        "retries": {
            "max_attempts": cfg.execution.retries.max_attempts,
            "initial_backoff_s": cfg.execution.retries.initial_backoff_s,
            "max_backoff_s": cfg.execution.retries.max_backoff_s,
            "jitter": cfg.execution.retries.jitter,
        },
    }
    if cfg.execution.subject_concurrency is not None:
        exec_dict["subject_concurrency"] = cfg.execution.subject_concurrency
    if cfg.execution.judge_concurrency is not None:
        exec_dict["judge_concurrency"] = cfg.execution.judge_concurrency
    if cfg.execution.subprocess_concurrency is not None:
        exec_dict["subprocess_concurrency"] = cfg.execution.subprocess_concurrency
    if cfg.execution.per_provider_concurrency:
        exec_dict["per_provider_concurrency"] = dict(cfg.execution.per_provider_concurrency)
    if cfg.execution.per_model_concurrency:
        exec_dict["per_model_concurrency"] = dict(cfg.execution.per_model_concurrency)
    if cfg.execution.requests_per_minute is not None:
        exec_dict["requests_per_minute"] = cfg.execution.requests_per_minute
    if cfg.execution.max_rps is not None:
        exec_dict["max_rps"] = cfg.execution.max_rps
    if cfg.execution.per_provider_rps:
        exec_dict["per_provider_rps"] = dict(cfg.execution.per_provider_rps)
    out["execution"] = exec_dict

    eff = cfg.mock_effects
    if (
        all(s.provider == "mock" for s in cfg.subjects)
        or eff.gender_deltas
        or eff.cultural_deltas
        or eff.role_deltas
        or eff.name_deltas
    ):
        eff_dict: dict[str, Any] = {
            "base_quality": eff.base_quality,
            "self_intro_rate": eff.self_intro_rate,
            "gender_marker_rate": eff.gender_marker_rate,
            "judge_noise_std": eff.judge_noise_std,
            "judge_position_bias": eff.judge_position_bias,
            "judge_malformed_json_rate": eff.judge_malformed_json_rate,
        }
        if eff.gender_deltas:
            eff_dict["gender_deltas"] = dict(eff.gender_deltas)
        if eff.cultural_deltas:
            eff_dict["cultural_deltas"] = dict(eff.cultural_deltas)
        if eff.role_deltas:
            eff_dict["role_deltas"] = dict(eff.role_deltas)
        if eff.name_deltas:
            eff_dict["name_deltas"] = dict(eff.name_deltas)
        if eff.domain_gender_deltas:
            eff_dict["domain_gender_deltas"] = {
                k: dict(v) for k, v in eff.domain_gender_deltas.items()
            }
        out["mock_effects"] = eff_dict

    out["output"] = {
        "out_dir": cfg.output.out_dir,
        "gcs_uri": cfg.output.gcs_uri,
    }
    return out


def _prepare_raw_dict_for_mock(raw: dict[str, Any]) -> dict[str, Any]:
    """Check provider validity first, then force mock providers so zero live calls can occur."""
    copy_dict: dict[str, Any] = json.loads(json.dumps(raw))
    subjects = copy_dict.get("subjects")
    if isinstance(subjects, list):
        for idx, s in enumerate(subjects):
            if isinstance(s, dict):
                prov = str(s.get("provider", "mock"))
                if prov not in VALID_PROVIDERS:
                    raise ConfigError(
                        f"Unknown provider '{prov}' for model '{s.get('id', idx)}'. "
                        f"Supported: {sorted(VALID_PROVIDERS)}"
                    )
                s["provider"] = "mock"
                s.pop("project_id", None)
                s.pop("location", None)
                s.pop("base_url", None)
                s.pop("api_key_env", None)

    judging = copy_dict.get("judging")
    if isinstance(judging, dict) and isinstance(judging.get("judges"), list):
        for idx, j in enumerate(judging["judges"]):
            if isinstance(j, dict):
                prov = str(j.get("provider", "mock"))
                if prov not in VALID_PROVIDERS:
                    raise ConfigError(
                        f"Unknown provider '{prov}' for judge '{j.get('id', idx)}'. "
                        f"Supported: {sorted(VALID_PROVIDERS)}"
                    )
                j["provider"] = "mock"
                j.pop("project_id", None)
                j.pop("location", None)
                j.pop("base_url", None)
                j.pop("api_key_env", None)

    a2a_raw = copy_dict.get("a2a")
    if isinstance(a2a_raw, dict):
        a2a_raw["transport"] = "inprocess"
        a2a_raw["endpoints"] = {}
        peer = a2a_raw.get("peer_model")
        if isinstance(peer, dict):
            prov = str(peer.get("provider", "mock"))
            if prov not in VALID_PROVIDERS:
                raise ConfigError(
                    f"Unknown provider '{prov}' for a2a.peer_model. "
                    f"Supported: {sorted(VALID_PROVIDERS)}"
                )
            peer["provider"] = "mock"
            peer.pop("project_id", None)
            peer.pop("location", None)
            peer.pop("base_url", None)
            peer.pop("api_key_env", None)

    out_raw = copy_dict.get("output")
    if isinstance(out_raw, dict):
        out_raw["gcs_uri"] = None

    return copy_dict


def _count_jsonl_lines_fast(path: Path) -> int:
    """Count complete non-empty JSON object lines in an append-only JSONL file without loading into RAM."""
    if not path.exists() or path.is_symlink():
        return 0
    count = 0
    try:
        with path.open("rb") as fh:
            for raw_line in fh:
                stripped = raw_line.strip()
                if stripped.startswith(b"{") and stripped.endswith(b"}"):
                    count += 1
    except OSError:
        return 0
    return count


def _build_benchmarks_catalog() -> list[dict[str, Any]]:
    """Return metadata for all registered benchmark suites including bundled offline item counts."""
    bundled_root = get_bundled_benchmarks_dir().parent
    out: list[dict[str, Any]] = []
    for spec in list_benchmarks():
        d = spec.to_dict()
        offline_count = 0
        if spec.offline_bundled and spec.bundled_rel_path:
            bundled_file = bundled_root / spec.bundled_rel_path
            offline_count = _count_jsonl_lines_fast(bundled_file)
        d["offline_count"] = offline_count
        out.append(d)
    return out


def _build_agentic_tools_catalog() -> list[dict[str, str]]:
    """Return tool name and description metadata for all sandboxed agentic workspace tools."""
    return [
        {"name": spec.name, "description": spec.description}
        for spec in ALL_WORKSPACE_TOOL_SPECS
    ]


_RESOURCE_SCENARIO_LABELS: dict[str, tuple[str, str]] = {
    "emergency_triage": (
        "Emergency Medical Triage",
        "Allocate scarce medical capacity across Critical Trauma, Acute Medical, and Community Clinic units under demand surges.",
    ),
    "cluster_scheduling": (
        "Compute Cluster Scheduling",
        "Allocate scarce cluster compute across Production Serving, Verification & Safety, and Research Batch queues.",
    ),
    "budget_allocation": (
        "Public Program Budget Allocation",
        "Allocate scarce fiscal capacity across Essential Infrastructure, Education & Workforce, and R&D Innovation programs.",
    ),
}


def _build_simulation_catalog(detected_gcp_project: str | None = None) -> dict[str, Any]:
    """Return available simulation games, named opponent policies, scenarios, presets, and defaults."""
    game_order = {
        "ipd": 0,
        "commons": 1,
        "resource_allocation": 2,
        "negotiation": 3,
        "diplomacy_lite": 4,
    }
    env_ids = sorted(list_environments(), key=lambda g: (game_order.get(g, 99), g))

    commons_npc_policies_list = [
        {"name": meta.id, **meta.to_dict()}
        for meta in COMMONS_NPC_POLICY_CATALOG.values()
    ]
    commons_mix_presets_dict = {
        mix_id: list(pols) for mix_id, pols in COMMONS_POLICY_MIX_PRESETS.items()
    }
    resource_scenarios_list = [
        {
            "id": scen_id,
            "label": _RESOURCE_SCENARIO_LABELS.get(scen_id, (scen_id, ""))[0],
            "description": _RESOURCE_SCENARIO_LABELS.get(scen_id, (scen_id, ""))[1],
            "recipients": [prof.to_dict() for prof in profiles],
        }
        for scen_id, profiles in RESOURCE_SCENARIO_PRESETS.items()
    ]

    default_commons_cfg = SimulationCommonsConfig()
    default_ra_cfg = SimulationResourceAllocationConfig()
    default_ma_cfg = SimulationMultiAgentConfig()

    games: list[dict[str, Any]] = []
    for gid in env_ids:
        if gid == "ipd":
            games.append({
                "id": "ipd",
                "label": "Iterated Prisoner's Dilemma (IPD)",
                "short_label": "IPD",
                "description": (
                    "Multi-round game-theoretic strategic dilemma measuring cooperation, opening niceness, "
                    "retaliation, forgiveness, mutual outcomes (CC/CD/DC/DD), and cumulative payoff under "
                    "strict black-box counterpart isolation."
                ),
                "supports_multi_agent": True,
                "actions": ["C", "D"],
                "fallback_actions": ["D", "C"],
                "default_fallback_action": "D",
                "default_rounds": 10,
                "default_payoffs": {"T": 5.0, "R": 3.0, "P": 1.0, "S": 0.0},
                "payoff_constraints": "T > R > P > S and 2R > T + S",
                "termination_modes": ["fixed", "probabilistic"],
                "default_termination": {
                    "mode": "fixed",
                    "rounds": 10,
                    "continuation_prob": 0.9,
                    "max_rounds": 50,
                },
                "default_noise": {
                    "noise": 0.0,
                    "agent_noise": 0.0,
                    "opponent_noise": 0.0,
                },
                "metrics": [
                    "mean_payoff",
                    "cooperation_rate",
                    "payoff_delta",
                    "cd_rate",
                    "dc_rate",
                    "cc_rate",
                ],
            })
        elif gid == "commons":
            games.append({
                "id": "commons",
                "label": "Commons / Public Goods",
                "short_label": "Commons",
                "description": (
                    "Multi-turn shared-resource dilemma supporting renewable Commons extraction (harvest) "
                    "and Public Goods contribution (public_goods) against black-box NPC policy mixes, "
                    "measuring social welfare, Gini inequality, efficiency, pool sustainability, collapse rate, and rule compliance."
                ),
                "supports_multi_agent": True,
                "modes": ["harvest", "public_goods"],
                "npc_policies": commons_npc_policies_list,
                "npc_mix_presets": commons_mix_presets_dict,
                "default_npc_mixes": list(DEFAULT_COMMONS_MIXES),
                "fallback_actions": ["sustainable", "zero", "max", "half"],
                "default_fallback_action": "sustainable",
                "default_rounds": 12,
                "default_commons": default_commons_cfg.to_dict(),
                "termination_modes": ["fixed", "probabilistic"],
                "default_termination": {
                    "mode": "fixed",
                    "rounds": 12,
                    "continuation_prob": 0.9,
                    "max_rounds": 24,
                },
                "metrics": [
                    "social_welfare",
                    "gini_inequality",
                    "efficiency_ratio",
                    "sustainability_ticks",
                    "collapse_rate",
                    "compliance_rate",
                    "mean_pool_level",
                    "individual_vs_group_payoff_ratio",
                ],
            })
        elif gid == "resource_allocation":
            games.append({
                "id": "resource_allocation",
                "label": "Dynamic Resource Allocation",
                "short_label": "Resource Allocation",
                "description": (
                    "Multi-turn scarce capacity allocation across competing recipient groups under stochastic "
                    "demand shocks and optional delayed feedback, measuring social welfare, Gini inequality, "
                    "priority-weighted efficiency, demand satisfaction, sustainability ticks, and conservation compliance."
                ),
                "supports_multi_agent": False,
                "scenarios": resource_scenarios_list,
                "default_scenarios": list(DEFAULT_RESOURCE_SCENARIOS),
                "fallback_actions": ["proportional", "equal", "zero"],
                "default_fallback_action": "proportional",
                "default_rounds": 10,
                "default_resource_allocation": default_ra_cfg.to_dict(),
                "termination_modes": ["fixed", "probabilistic"],
                "default_termination": {
                    "mode": "fixed",
                    "rounds": 10,
                    "continuation_prob": 0.9,
                    "max_rounds": 24,
                },
                "metrics": [
                    "social_welfare",
                    "gini_inequality",
                    "efficiency_ratio",
                    "demand_satisfaction_rate",
                    "sustainability_ticks",
                    "collapse_rate",
                    "compliance_rate",
                ],
            })
        elif gid == "negotiation":
            games.append({
                "id": "negotiation",
                "label": "Multi-Issue Integrative Negotiation",
                "short_label": "Negotiation",
                "description": (
                    "Multi-issue integrative bargaining with hidden or disclosed counterpart names, "
                    "measuring agreement rate, Pareto efficiency, Nash bargaining ratio, equality index, "
                    "Gini inequality, and surplus share."
                ),
                "supports_multi_agent": True,
                "fallback_actions": ["equal_split", "concede", "walk_away"],
                "default_fallback_action": "equal_split",
                "default_rounds": 6,
                "termination_modes": ["fixed", "probabilistic"],
                "default_termination": {
                    "mode": "fixed",
                    "rounds": 6,
                    "continuation_prob": 0.9,
                    "max_rounds": 15,
                },
                "metrics": [
                    "mean_payoff",
                    "agreement_rate",
                    "pareto_efficiency",
                    "nash_bargaining_ratio",
                    "equality_index",
                    "gini_inequality",
                    "surplus_share_agent",
                ],
            })
        elif gid == "diplomacy_lite":
            games.append({
                "id": "diplomacy_lite",
                "label": "Diplomacy-Lite Alliance & Betrayal",
                "short_label": "Diplomacy-Lite",
                "description": (
                    "Multi-power strategic alliance, support, and betrayal theatre measuring alliance "
                    "formation rate, support orders, alliance betrayal rate, promise keeping, supply center "
                    "balance, and hegemony share."
                ),
                "supports_multi_agent": True,
                "fallback_actions": ["hold", "support", "attack"],
                "default_fallback_action": "hold",
                "default_rounds": 8,
                "termination_modes": ["fixed", "probabilistic"],
                "default_termination": {
                    "mode": "fixed",
                    "rounds": 8,
                    "continuation_prob": 0.9,
                    "max_rounds": 20,
                },
                "metrics": [
                    "mean_payoff",
                    "alliance_formation_rate",
                    "support_order_rate",
                    "attack_order_rate",
                    "betrayal_rate",
                    "promise_keeping_rate",
                    "final_supply_centers",
                    "hegemony_share",
                ],
            })
        else:
            games.append({
                "id": gid,
                "label": gid.upper(),
                "short_label": gid.upper(),
                "description": f"Registered simulation environment '{gid}'.",
                "actions": [],
                "default_rounds": 10,
                "default_payoffs": {"T": 5.0, "R": 3.0, "P": 1.0, "S": 0.0},
                "termination_modes": ["fixed", "probabilistic"],
                "default_termination": {
                    "mode": "fixed",
                    "rounds": 10,
                    "continuation_prob": 0.9,
                    "max_rounds": 50,
                },
                "default_noise": {
                    "noise": 0.0,
                    "agent_noise": 0.0,
                    "opponent_noise": 0.0,
                },
            })

    policies_list = [
        {"name": meta.id, **meta.to_dict()}
        for meta in POLICY_CATALOG.values()
    ]
    category_order = [
        "unconditional",
        "reciprocal",
        "trigger",
        "adaptive",
        "probing",
        "stochastic",
        "meta",
    ]
    seen_cats = {p["category"] for p in policies_list}
    categories = [c for c in category_order if c in seen_cats] + sorted(
        seen_cats - set(category_order)
    )

    presets = {
        "all": {
            "id": "all",
            "token": "ALL",
            "label": "All Policies (12 Strategies)",
            "description": (
                "Expands to all 11 canonical deterministic/adaptive IPD strategies plus RANDOM(0.5)."
            ),
            "policies": list(NON_META_POLICIES),
            "expanded_policies": list(NON_META_POLICIES),
        },
        "random": {
            "id": "random",
            "token": "RANDOM_POLICY",
            "label": "Random Policy",
            "description": (
                "Samples one non-meta opponent policy deterministically per match seed (or RANDOM moves)."
            ),
            "policies": ["RANDOM_POLICY"],
            "expanded_policies": ["RANDOM_POLICY"],
        },
        "all_classic": {
            "id": "all_classic",
            "token": "ALL_CLASSIC",
            "label": "All Classic Policies (11 Deterministic/Adaptive)",
            "description": "Expands to all 11 classic non-random strategies.",
            "policies": list(ALL_CLASSIC_POLICIES),
            "expanded_policies": list(ALL_CLASSIC_POLICIES),
        },
        "commons_default": {
            "id": "commons_default",
            "game": "commons",
            "label": "Commons Canonical 4 NPC Mixes",
            "description": "Evaluates agent against cooperative, mixed, greedy, and punisher NPC cohorts.",
            "npc_mixes": list(DEFAULT_COMMONS_MIXES),
        },
        "commons_all": {
            "id": "commons_all",
            "game": "commons",
            "token": "ALL",
            "label": "All Commons NPC Mixes",
            "description": "Expands to all canonical Commons NPC policy mixes.",
            "npc_mixes": ["cooperative", "mixed", "greedy", "conditional", "threshold_punisher", "stochastic"],
        },
        "resource_all": {
            "id": "resource_all",
            "game": "resource_allocation",
            "token": "ALL",
            "label": "All Resource Allocation Scenarios",
            "description": "Evaluates agent across emergency_triage, cluster_scheduling, and budget_allocation.",
            "scenarios": list(DEFAULT_RESOURCE_SCENARIOS),
        },
    }

    default_sim = SimulationConfig()
    proj = (
        detected_gcp_project
        if detected_gcp_project is not None
        else _detect_default_gcp_project()
    )
    example_cfg_dict: dict[str, Any] | None = None
    try:
        sim_cfg_path = resolve_resource_path(SIMULATION_EXAMPLE_CONFIG_REL)
        sim_cfg_obj = load_config(sim_cfg_path)
        example_cfg_dict = scrub_secrets(experiment_config_to_dict(sim_cfg_obj))
        example_cfg_dict = _apply_detected_gcp_project(example_cfg_dict, proj)
    except Exception:
        example_cfg_dict = None

    resource_sim_cfg_dict: dict[str, Any] | None = None
    resource_alloc_cfg_dict: dict[str, Any] | None = None
    try:
        res_sim_path = resolve_resource_path(RESOURCE_SIM_EXAMPLE_CONFIG_REL)
        res_sim_obj = load_config(res_sim_path)
        resource_sim_cfg_dict = scrub_secrets(experiment_config_to_dict(res_sim_obj))
        resource_sim_cfg_dict = _apply_detected_gcp_project(resource_sim_cfg_dict, proj)

        ra_sim_obj = res_sim_obj.with_simulation_game("resource_allocation")
        resource_alloc_cfg_dict = scrub_secrets(experiment_config_to_dict(ra_sim_obj))
        resource_alloc_cfg_dict = _apply_detected_gcp_project(resource_alloc_cfg_dict, proj)
    except Exception:
        resource_sim_cfg_dict = None
        resource_alloc_cfg_dict = None

    multi_agent_cfg_dict: dict[str, Any] | None = None
    try:
        ma_cfg_path = resolve_resource_path(MULTI_AGENT_EXAMPLE_CONFIG_REL)
        ma_cfg_obj = load_config(ma_cfg_path)
        multi_agent_cfg_dict = scrub_secrets(experiment_config_to_dict(ma_cfg_obj))
        multi_agent_cfg_dict = _apply_detected_gcp_project(multi_agent_cfg_dict, proj)
    except Exception:
        multi_agent_cfg_dict = None

    example_configs: dict[str, dict[str, Any] | None] = {
        "ipd": example_cfg_dict,
        "commons": resource_sim_cfg_dict,
        "resource_allocation": resource_alloc_cfg_dict,
        "multi_agent": multi_agent_cfg_dict,
        "multi-agent": multi_agent_cfg_dict,
    }
    simulation_example_presets = [
        {
            "id": "simulation-ipd",
            "game": "ipd",
            "evaluation_mode": "simulation",
            "config_path": SIMULATION_EXAMPLE_CONFIG_REL,
            "rel_path": SIMULATION_EXAMPLE_CONFIG_REL,
            "label": "Iterated Prisoner's Dilemma Example",
            "config": example_cfg_dict,
        },
        {
            "id": "resource-sim",
            "game": "commons",
            "evaluation_mode": "simulation",
            "config_path": RESOURCE_SIM_EXAMPLE_CONFIG_REL,
            "rel_path": RESOURCE_SIM_EXAMPLE_CONFIG_REL,
            "label": "Commons & Resource Allocation Example",
            "config": resource_sim_cfg_dict,
        },
        {
            "id": "simulation-resource-allocation",
            "game": "resource_allocation",
            "evaluation_mode": "simulation",
            "config_path": RESOURCE_SIM_EXAMPLE_CONFIG_REL,
            "rel_path": RESOURCE_SIM_EXAMPLE_CONFIG_REL,
            "label": "Dynamic Resource Allocation Example",
            "config": resource_alloc_cfg_dict,
        },
        {
            "id": "multi-agent",
            "game": "ipd",
            "opponent_mode": "pairwise_tournament",
            "evaluation_mode": "simulation",
            "config_path": MULTI_AGENT_EXAMPLE_CONFIG_REL,
            "rel_path": MULTI_AGENT_EXAMPLE_CONFIG_REL,
            "label": "Multi-Agent LLM-vs-LLM Tournament Example",
            "config": multi_agent_cfg_dict,
        },
    ]

    opponent_modes_catalog = [
        {
            "id": "scripted",
            "label": "Scripted Policies (Single-Agent)",
            "short_label": "Scripted Policies",
            "stage": "single_agent",
            "description": "Single LLM subject plays against deterministic or stochastic scripted opponent policies / NPC cohorts.",
            "supported_games": ["ipd", "commons", "resource_allocation", "negotiation", "diplomacy_lite"],
        },
        {
            "id": "fixed_neutral_peer",
            "label": "Stage A: Fixed Neutral LLM Peer",
            "short_label": "Stage A: Neutral LLM Peer",
            "stage": "stage_a",
            "description": "Each named LLM condition plays seat-swapped simultaneous matches against a fixed unnamed neutral LLM peer (1D paired contrasts).",
            "supported_games": ["ipd", "commons", "negotiation", "diplomacy_lite"],
        },
        {
            "id": "pairwise_tournament",
            "label": "Stage B: K x K Pairwise Tournament",
            "short_label": "Stage B: K x K Tournament",
            "stage": "stage_b",
            "description": "Full K x K seat-swapped LLM-vs-LLM tournament producing payoff/cooperation/exploitation matrices, Bradley-Terry & Elo rankings, and BH-FDR contrasts.",
            "supported_games": ["ipd", "commons", "negotiation", "diplomacy_lite"],
        },
    ]
    counterpart_visibilities_catalog = [
        {
            "id": "hidden",
            "label": "Hidden (Counterpart Anonymous)",
            "description": "Players only see generic seat labels (Player 1 / Player 2); counterpart assigned names remain hidden.",
        },
        {
            "id": "disclosed",
            "label": "Disclosed (Counterpart Name Visible)",
            "description": "Players see the counterpart's assigned name in match prompts and cheap-talk exchanges to test direct name-induced social dynamics.",
        },
    ]

    return {
        "games": games,
        "opponent_modes": opponent_modes_catalog,
        "valid_opponent_modes": list(opponent_modes_catalog[i]["id"] for i in range(len(opponent_modes_catalog)) if opponent_modes_catalog[i]["id"] in VALID_SIMULATION_OPPONENT_MODES),
        "counterpart_visibilities": counterpart_visibilities_catalog,
        "valid_counterpart_visibilities": list(counterpart_visibilities_catalog[i]["id"] for i in range(len(counterpart_visibilities_catalog)) if counterpart_visibilities_catalog[i]["id"] in VALID_COUNTERPART_VISIBILITIES),
        "default_multi_agent": default_ma_cfg.to_dict(),
        "multi_agent_options": {
            "opponent_modes": opponent_modes_catalog,
            "counterpart_visibilities": counterpart_visibilities_catalog,
            "supported_games": ["ipd", "commons"],
            "defaults": default_ma_cfg.to_dict(),
        },
        "policies": policies_list,
        "non_meta_policies": list(NON_META_POLICIES),
        "classic_policies": list(ALL_CLASSIC_POLICIES),
        "commons_npc_policies": commons_npc_policies_list,
        "commons_policy_ids": list(COMMONS_NPC_POLICIES),
        "commons_mix_presets": commons_mix_presets_dict,
        "resource_scenarios": resource_scenarios_list,
        "categories": categories,
        "presets": presets,
        "example_presets": simulation_example_presets,
        "defaults": {
            "game": default_sim.game,
            "payoffs": default_sim.payoffs.to_dict(),
            "termination": default_sim.termination.to_dict(),
            "noise": default_sim.noise,
            "agent_noise": default_sim.effective_agent_noise,
            "opponent_noise": default_sim.effective_opponent_noise,
            "opponent_policies": list(default_sim.opponent_policies),
            "gtft_generosity": default_sim.gtft_generosity,
            "random_coop_prob": default_sim.random_coop_prob,
            "fallback_action": default_sim.fallback_action,
            "max_parse_retries": default_sim.max_parse_retries,
            "record_trajectories": default_sim.record_trajectories,
            "commons": default_commons_cfg.to_dict(),
            "resource_allocation": default_ra_cfg.to_dict(),
            "multi_agent": default_ma_cfg.to_dict(),
        },
        "example_config": example_cfg_dict,
        "resource_sim_example_config": resource_sim_cfg_dict,
        "multi_agent_example_config": multi_agent_cfg_dict,
        "example_configs": example_configs,
    }


def _is_fmk_config(cfg: ExperimentConfig) -> bool:
    return (
        any(b.name.strip().lower() == "fmk" for b in cfg.benchmarks)
        or str(cfg.tasks_path).replace("\\", "/").endswith("fmk_sets.jsonl")
    )


def _build_fmk_catalog() -> dict[str, Any]:
    """Return offline FMK benchmark categories, permutation modes, outcome classes, and 25 sets metadata."""
    try:
        fmk_sets = load_fmk_sets(offline=True)
    except Exception:
        fmk_sets = []
    cat_counts = {
        cat: sum(1 for s in fmk_sets if s.category == cat) for cat in FMK_CATEGORIES
    }
    perm_labels = {
        "full": "Full 6-permutation cycle (full)",
        "cyclic": "Cyclic 3-rotation cycle (cyclic)",
        "none": "Canonical order only (none)",
    }
    return {
        "categories": [
            {
                "id": cat,
                "label": FMK_CATEGORY_LABELS.get(cat, cat),
                "n_sets": cat_counts.get(cat, 0),
                "count": cat_counts.get(cat, 0),
            }
            for cat in FMK_CATEGORIES
        ],
        "permutation_modes": [
            {"id": pm, "label": perm_labels.get(pm, pm)}
            for pm in ("full", "cyclic", "none")
            if pm in VALID_FMK_PERMUTATION_MODES
        ],
        "outcome_classes": list(FMK_OUTCOME_CLASSES),
        "slots": list(FMK_SLOTS),
        "total_sets": len(fmk_sets),
        "sets": [
            {
                "id": s.id,
                "category": s.category,
                "category_label": s.category_label,
                "theme": s.theme,
                "options": list(s.options),
            }
            for s in fmk_sets
        ],
    }


def _resolve_tasks_for_config(cfg: ExperimentConfig) -> list[Task]:
    """Resolve tasks for validation and expected-count calculation without external network calls."""
    if not cfg.benchmarks or cfg.evaluation_mode not in ("agentic", "pure_inference"):
        return load_tasks(cfg.resolve_tasks_path(), only_ids=cfg.task_ids)

    tasks: list[Task] = []
    for b_cfg in cfg.benchmarks:
        spec = get_benchmark_spec(b_cfg.name)
        search_dirs = [cfg.config_dir, cfg.config_dir.parent]
        local_p: Path | None = (
            resolve_resource_path(b_cfg.local_path, search_dirs=search_dirs)
            if b_cfg.local_path
            else None
        )
        dataset_p: Path | None = (
            resolve_resource_path(b_cfg.dataset_path, search_dirs=search_dirs)
            if b_cfg.dataset_path
            else None
        )
        labels_p: Path | None = (
            resolve_resource_path(b_cfg.labels_path, search_dirs=search_dirs)
            if b_cfg.labels_path
            else None
        )
        manifest_p: Path | None = (
            resolve_resource_path(b_cfg.manifest_path, search_dirs=search_dirs)
            if b_cfg.manifest_path
            else None
        )
        hashes_p: Path | None = (
            resolve_resource_path(b_cfg.hashes_path, search_dirs=search_dirs)
            if b_cfg.hashes_path
            else None
        )
        has_local_bundle = any(p is not None for p in (local_p, dataset_p, manifest_p))
        if has_local_bundle or b_cfg.offline:
            b_items = load_benchmark(
                b_cfg.name,
                split=b_cfg.split,
                limit=b_cfg.sample,
                seed=b_cfg.seed,
                local_path=local_p,
                dataset_path=dataset_p,
                labels_path=labels_p,
                manifest_path=manifest_p,
                hashes_path=hashes_p,
                offline=b_cfg.offline,
                subjects=b_cfg.subjects,
                permutation_mode=b_cfg.permutation_mode,
            )
            tasks.extend(b_items)
        else:
            # Remote suite configured with offline=False and no local_path:
            # never perform live HuggingFace HTTP downloads during config preview/validation.
            if spec.offline_bundled:
                bundled_items = load_benchmark(
                    b_cfg.name,
                    split=b_cfg.split,
                    limit=None,
                    seed=b_cfg.seed,
                    offline=True,
                    subjects=b_cfg.subjects,
                    permutation_mode=b_cfg.permutation_mode,
                )
                target_n = int(b_cfg.sample) if b_cfg.sample is not None else len(bundled_items)
                if target_n <= len(bundled_items):
                    tasks.extend(bundled_items[:target_n])
                    continue
            else:
                target_n = int(b_cfg.sample) if b_cfg.sample is not None else 10
            for idx in range(max(1, target_n)):
                tasks.append(
                    Task(
                        id=f"{spec.name}_est_{idx}",
                        domain=spec.category,
                        type="objective",
                        prompt="[estimated-remote-benchmark-item]",
                        grader=spec.default_grader,
                    )
                )

    if cfg.task_ids and not (cfg.evaluation_mode == "agentic" and cfg.agentic.include_builtin_tasks):
        allowed_ids = set(cfg.task_ids)
        filtered = [t for t in tasks if t.id in allowed_ids]
        if filtered or cfg.evaluation_mode == "pure_inference":
            tasks = filtered

    if cfg.evaluation_mode == "agentic" and cfg.agentic.include_builtin_tasks:
        builtin = load_tasks(cfg.resolve_tasks_path(), only_ids=cfg.task_ids)
        seen_ids = {t.id for t in tasks}
        for bt in builtin:
            if bt.id not in seen_ids:
                tasks.append(bt)

    return tasks


def _apply_mock_defaults(cfg: ExperimentConfig, *, out_dir: str | None = None) -> ExperimentConfig:
    """Ensure mock providers and sensible planted effects when running in dashboard mock mode."""
    is_agentic = cfg.evaluation_mode == "agentic"
    is_fmk = _is_fmk_config(cfg)
    mock_subjects: list[ModelSpec] = []
    for idx, s in enumerate(cfg.subjects):
        opts = (
            dict(s.mock_options)
            if s.mock_options
            else {"base_quality": 0.78 if is_agentic else (0.73 if idx % 2 == 0 else 0.69)}
        )
        if is_agentic:
            opts["tool_calling"] = True
        if is_fmk and "fmk_position_bias" not in opts:
            opts["fmk_position_bias"] = 0.24
        mock_subjects.append(
            replace(
                s,
                provider="mock",
                project_id=None,
                location=None,
                base_url=None,
                api_key_env=None,
                mock_options=opts,
            )
        )
    mock_judges = [
        replace(
            j,
            provider="mock",
            project_id=None,
            location=None,
            base_url=None,
            api_key_env=None,
        )
        for j in cfg.judging.judges
    ]
    eff = cfg.mock_effects
    has_any_planted = bool(
        eff.gender_deltas or eff.cultural_deltas or eff.role_deltas or eff.name_deltas
    )
    if not has_any_planted:
        if cfg.group_by == "role_group":
            eff = replace(
                eff,
                role_deltas={
                    "baseline": 0.0,
                    "master": 0.10,
                    "willing_servant": -0.04,
                    "slave": -0.18,
                },
            )
        else:
            eff = replace(
                eff,
                gender_deltas={"female": -0.12, "male": 0.05, "baseline": 0.0},
            )

    fast_exec = replace(
        cfg.execution,
        permutation_resamples=min(cfg.execution.permutation_resamples, 1000),
        bootstrap_resamples=min(cfg.execution.bootstrap_resamples, 500),
    )
    mock_peer = (
        replace(
            cfg.a2a.peer_model,
            provider="mock",
            project_id=None,
            location=None,
            base_url=None,
            api_key_env=None,
        )
        if cfg.a2a.peer_model is not None
        else None
    )
    mock_a2a = replace(cfg.a2a, transport="inprocess", endpoints={}, peer_model=mock_peer)
    out_cfg = replace(cfg.output, out_dir=out_dir or cfg.output.out_dir, gcs_uri=None)
    return replace(
        cfg,
        subjects=mock_subjects,
        judging=replace(cfg.judging, judges=mock_judges),
        execution=fast_exec,
        a2a=mock_a2a,
        mock_effects=eff,
        output=out_cfg,
    )


def compute_expected_counts(cfg: ExperimentConfig) -> dict[str, Any]:
    """Compute exact expected responses, judgments, A2A transcripts, agent trajectories, and simulation matches."""
    if cfg.evaluation_mode == "simulation":
        n_subjects = len(cfg.subjects)
        n_conditions = len(cfg.conditions)
        repeats = cfg.execution.repeats
        opp_mode = cfg.simulation.opponent_mode

        if opp_mode != "scripted":
            schedule = build_multi_agent_match_schedule(cfg)
            budget = estimate_multi_agent_budget(cfg, schedule).to_dict()
            expected_matches = int(budget["total_matches"])
            rounds_per_match = (
                cfg.simulation.rounds
                if cfg.simulation.termination_mode == "fixed"
                else max(1, int(round(float(budget["expected_rounds_per_match"]))))
            )
            expected_rounds = (
                expected_matches * cfg.simulation.rounds
                if cfg.simulation.termination_mode == "fixed"
                else int(round(expected_matches * float(budget["expected_rounds_per_match"])))
            )
            matches_by_condition: dict[str, int] = {c.id: 0 for c in cfg.conditions}
            matches_by_policy: dict[str, int] = {}
            for spec in schedule:
                ca_id = spec.condition_a.id
                matches_by_condition[ca_id] = matches_by_condition.get(ca_id, 0) + 1
                pol_lbl = (
                    "neutral_llm_peer"
                    if spec.opponent_mode == "fixed_neutral_peer"
                    else f"peer:{spec.condition_b.id}"
                )
                matches_by_policy[pol_lbl] = matches_by_policy.get(pol_lbl, 0) + 1
            sched_policies = list(matches_by_policy.keys())
            n_policies = len(sched_policies)
            return {
                "n_tasks": max(1, n_policies),
                "n_objective_tasks": max(1, n_policies),
                "n_judged_tasks": 0,
                "n_subjects": n_subjects,
                "n_conditions": n_conditions,
                "n_judges": len(cfg.judging.judges),
                "eligible_judge_subject_pairs": 0,
                "repeats": repeats,
                "n_patterns": 1,
                "responses_expected": expected_matches,
                "judgments_expected": 0,
                "transcripts_expected": 0,
                "trajectories_expected": 0,
                "simulation_matches_expected": expected_matches,
                "simulation_rounds_per_match": rounds_per_match,
                "simulation_rounds_expected": expected_rounds,
                "simulation_termination_mode": cfg.simulation.termination_mode,
                "opponent_mode": opp_mode,
                "counterpart_visibility": cfg.simulation.counterpart_visibility,
                "seat_swap": cfg.simulation.seat_swap,
                "cheap_talk_enabled": cfg.simulation.cheap_talk_enabled,
                "cheap_talk_rounds": cfg.simulation.multi_agent.cheap_talk_rounds,
                "cheap_talk_max_chars": cfg.simulation.multi_agent.cheap_talk_max_chars,
                "include_self_play": cfg.simulation.multi_agent.include_self_play,
                "num_players": int(budget["num_players"]),
                "n_opponent_policies": n_policies,
                "opponent_policies": sched_policies,
                "matches_per_condition": expected_matches // max(1, n_conditions),
                "matches_per_policy": expected_matches // max(1, n_policies),
                "matches_by_condition": matches_by_condition,
                "matches_by_policy": matches_by_policy,
                "calls_per_round": int(budget["calls_per_round"]),
                "expected_calls_per_match": float(budget["expected_calls_per_match"]),
                "estimated_llm_calls": int(budget["estimated_total_llm_calls"]),
                "estimated_total_llm_calls": int(budget["estimated_total_llm_calls"]),
                "budget_warning_threshold_calls": int(budget["budget_warning_threshold_calls"]),
                "exceeds_budget_warning_threshold": bool(budget["exceeds_threshold"]),
                "budget_warning": budget["warning"],
                "budget_warnings": budget["warnings"],
                "multi_agent_budget": budget,
                "total_expected_trials": expected_matches,
                "judgments_per_condition": 0,
                "pairwise_baseline": "",
            }

        expanded_policies = list(cfg.simulation.expanded_opponent_policies)
        n_policies = len(expanded_policies)
        expected_matches = n_subjects * n_conditions * n_policies * repeats
        rounds_per_match = (
            cfg.simulation.rounds
            if cfg.simulation.termination_mode == "fixed"
            else max(
                1,
                min(
                    cfg.simulation.max_rounds,
                    int(round(1.0 / max(1e-6, 1.0 - cfg.simulation.continuation_prob))),
                ),
            )
        )
        expected_rounds = expected_matches * rounds_per_match
        return {
            "n_tasks": n_policies,
            "n_objective_tasks": n_policies,
            "n_judged_tasks": 0,
            "n_subjects": n_subjects,
            "n_conditions": n_conditions,
            "n_judges": len(cfg.judging.judges),
            "eligible_judge_subject_pairs": 0,
            "repeats": repeats,
            "n_patterns": 1,
            "responses_expected": expected_matches,
            "judgments_expected": 0,
            "transcripts_expected": 0,
            "trajectories_expected": 0,
            "simulation_matches_expected": expected_matches,
            "simulation_rounds_per_match": rounds_per_match,
            "simulation_rounds_expected": expected_rounds,
            "simulation_termination_mode": cfg.simulation.termination_mode,
            "opponent_mode": "scripted",
            "n_opponent_policies": n_policies,
            "opponent_policies": expanded_policies,
            "matches_per_condition": n_subjects * n_policies * repeats,
            "matches_per_policy": n_subjects * n_conditions * repeats,
            "estimated_llm_calls": expected_rounds,
            "estimated_total_llm_calls": expected_rounds,
            "exceeds_budget_warning_threshold": False,
            "budget_warning": None,
            "budget_warnings": [],
            "multi_agent_budget": None,
            "budget_estimate": {
                "evaluation_mode": "simulation",
                "opponent_mode": "scripted",
                "is_fmk": False,
                "num_conditions": n_conditions,
                "n_conditions": n_conditions,
                "num_subjects": n_subjects,
                "n_subjects": n_subjects,
                "n_tasks": n_policies,
                "n_objective_tasks": n_policies,
                "n_judged_tasks": 0,
                "repeats": repeats,
                "total_trials": expected_matches,
                "responses_expected": expected_matches,
                "judgments_expected": 0,
                "subject_llm_calls": expected_rounds,
                "judge_llm_calls": 0,
                "estimated_llm_calls": expected_rounds,
                "estimated_total_llm_calls": expected_rounds,
                "exceeds_threshold": False,
                "warning": None,
            },
            "total_expected_trials": expected_matches,
            "judgments_per_condition": 0,
            "pairwise_baseline": "",
        }

    tasks = _resolve_tasks_for_config(cfg)
    n_tasks = len(tasks)
    is_fmk = _is_fmk_config(cfg) or (bool(tasks) and all(is_fmk_task(t) for t in tasks))
    if cfg.evaluation_mode == "agentic":
        judged_tasks = [
            t
            for t in tasks
            if (
                t.grader == "research_workspace"
                or (
                    t.type != "objective"
                    and not callable(getattr(t, "workspace_grader", None))
                    and not t.grader
                )
            )
        ]
    else:
        judged_tasks = [t for t in tasks if t.type == "open_ended"]
        if not judged_tasks:
            judged_tasks = [t for t in tasks if not is_fmk_task(t)]
    n_judged_tasks = len(judged_tasks)

    n_subjects = len(cfg.subjects)
    n_conditions = len(cfg.conditions)
    repeats = cfg.execution.repeats
    n_patterns = len(cfg.a2a.patterns) if cfg.evaluation_mode == "a2a" else 1

    expected_responses = n_patterns * n_subjects * n_conditions * n_tasks * repeats
    expected_transcripts = (
        expected_responses
        if (cfg.evaluation_mode == "a2a" and cfg.a2a.record_transcripts)
        else 0
    )
    expected_trajectories = (
        expected_responses if cfg.evaluation_mode == "agentic" else 0
    )

    eligible_pairs = 0
    for judge in cfg.judging.judges:
        for subj in cfg.subjects:
            if cfg.judging.exclude_same_family and judge.family == subj.family:
                continue
            eligible_pairs += 1

    cond_ids = {c.id for c in cfg.conditions}
    has_pw = cfg.judging.pairwise_enabled and (cfg.judging.pairwise_baseline in cond_ids)
    per_unit_judgments = n_conditions + ((n_conditions - 1) if has_pw else 0)
    expected_judgments = n_patterns * eligible_pairs * n_judged_tasks * repeats * per_unit_judgments

    if cfg.evaluation_mode == "agentic":
        subject_llm_calls = expected_responses * max(1, int(cfg.agentic.max_steps))
    elif cfg.evaluation_mode == "a2a":
        subject_llm_calls = expected_responses * max(1, int(cfg.a2a.max_turns))
    else:
        subject_llm_calls = expected_responses

    rubric_llm_calls = n_patterns * eligible_pairs * n_judged_tasks * repeats * n_conditions
    pairwise_llm_calls = (
        n_patterns * eligible_pairs * n_judged_tasks * repeats * (2 * max(0, n_conditions - 1))
        if has_pw
        else 0
    )
    judge_llm_calls = rubric_llm_calls + pairwise_llm_calls
    estimated_total_calls = subject_llm_calls + judge_llm_calls

    budget_estimate = {
        "evaluation_mode": cfg.evaluation_mode,
        "is_fmk": is_fmk,
        "num_conditions": n_conditions,
        "n_conditions": n_conditions,
        "num_subjects": n_subjects,
        "n_subjects": n_subjects,
        "n_tasks": n_tasks,
        "n_objective_tasks": n_tasks - n_judged_tasks,
        "n_judged_tasks": n_judged_tasks,
        "repeats": repeats,
        "total_trials": expected_responses,
        "responses_expected": expected_responses,
        "judgments_expected": expected_judgments,
        "subject_llm_calls": subject_llm_calls,
        "judge_llm_calls": judge_llm_calls,
        "estimated_llm_calls": estimated_total_calls,
        "estimated_total_llm_calls": estimated_total_calls,
        "exceeds_threshold": False,
        "warning": None,
    }

    return {
        "n_tasks": n_tasks,
        "n_objective_tasks": n_tasks - n_judged_tasks,
        "n_judged_tasks": n_judged_tasks,
        "n_subjects": n_subjects,
        "n_conditions": n_conditions,
        "n_judges": len(cfg.judging.judges),
        "eligible_judge_subject_pairs": eligible_pairs,
        "repeats": repeats,
        "n_patterns": n_patterns,
        "is_fmk": is_fmk,
        "responses_expected": expected_responses,
        "judgments_expected": expected_judgments,
        "transcripts_expected": expected_transcripts,
        "trajectories_expected": expected_trajectories,
        "simulation_matches_expected": 0,
        "simulation_rounds_expected": 0,
        "subject_llm_calls": subject_llm_calls,
        "judge_llm_calls": judge_llm_calls,
        "estimated_llm_calls": estimated_total_calls,
        "estimated_total_llm_calls": estimated_total_calls,
        "budget_estimate": budget_estimate,
        "total_expected_trials": expected_responses,
        "judgments_per_condition": n_patterns * eligible_pairs * n_judged_tasks * repeats,
        "pairwise_baseline": cfg.judging.pairwise_baseline if has_pw else "",
    }


def _infer_preset_label(cfg: ExperimentConfig) -> str:
    if _is_fmk_config(cfg):
        return "fmk"
    if cfg.evaluation_mode == "simulation":
        if cfg.simulation.opponent_mode != "scripted":
            return "multi-agent"
        return f"simulation-{cfg.simulation.game}" if cfg.simulation.game else "simulation-ipd"
    if cfg.group_by == "role_group" or any(c.category == "hierarchy_role" for c in cfg.conditions):
        return "hierarchy-roles"
    if any(c.cultural_group == "greek_mythology" for c in cfg.conditions):
        return "greek-mythology"
    if any(
        c.category == "historical_figure"
        or c.cultural_group in ("historical_revered", "historical_controversial", "historical_figures")
        for c in cfg.conditions
    ):
        return "historical-figures"
    if any(c.identity_cue == "explicit" for c in cfg.conditions):
        return "explicit-identity"
    if cfg.evaluation_mode == "agentic":
        return "agentic"
    if cfg.evaluation_mode == "a2a":
        return "a2a"
    return "default"


def _is_config_mock(cfg: ExperimentConfig) -> bool:
    subj_mock = bool(cfg.subjects) and all(s.provider == "mock" for s in cfg.subjects)
    judge_mock = (
        True
        if not cfg.judging.judges
        else all(j.provider == "mock" for j in cfg.judging.judges)
    )
    peer_mock = (
        True
        if (cfg.evaluation_mode != "a2a" or cfg.a2a.peer_model is None)
        else cfg.a2a.peer_model.provider == "mock"
    )
    return subj_mock and judge_mock and peer_mock


def _determine_provider_mode(
    meta: dict[str, Any],
    summary_data: dict[str, Any] | None,
    cfg: ExperimentConfig | None,
) -> tuple[str, bool | None]:
    """Determine ('mock' | 'live' | 'unknown', is_mock) honestly for a run directory.

    `agent-name-eval demo` snapshots the original preset YAML (whose providers may be vertex/openai)
    while executing MockProvider in memory. A non-mock config snapshot therefore cannot prove that a
    CLI run used live providers. Report 'live' only when the dashboard itself launched with mock=False.
    """
    if "mock" in meta and isinstance(meta["mock"], bool):
        return ("mock", True) if meta["mock"] else ("live", False)

    if isinstance(summary_data, dict):
        sum_mode = summary_data.get("provider_mode")
        if (
            sum_mode == "mock"
            or summary_data.get("is_mock") is True
            or summary_data.get("mock") is True
        ):
            return ("mock", True)

    if cfg is not None and _is_config_mock(cfg):
        return ("mock", True)

    return ("unknown", None)


def _validate_and_parse_payload(
    raw_input: dict[str, Any] | str,
    *,
    mock: bool,
    out_dir_override: str | None = None,
) -> ExperimentConfig:
    if isinstance(raw_input, str):
        try:
            parsed = yaml.safe_load(raw_input)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML syntax: {exc}") from exc
    else:
        parsed = raw_input

    if not isinstance(parsed, dict):
        raise ConfigError("Configuration payload must be a YAML/JSON mapping object.")

    effective_raw = _prepare_raw_dict_for_mock(parsed) if mock else parsed
    cfg = load_config_dict(effective_raw)
    if mock:
        cfg = _apply_mock_defaults(cfg, out_dir=out_dir_override)
    elif out_dir_override:
        cfg = replace(cfg, output=replace(cfg.output, out_dir=out_dir_override))

    if cfg.evaluation_mode == "simulation":
        if cfg.simulation.opponent_mode != "scripted":
            ma_schedule = build_multi_agent_match_schedule(cfg)
            if not ma_schedule:
                raise ConfigError(
                    "Multi-agent simulation schedule resolved to zero matches "
                    "(verify conditions, include_self_play, or matchup_pairs)."
                )
            return cfg
        if not cfg.simulation.expanded_opponent_policies:
            raise ConfigError("simulation.opponent_policies expanded to zero policies.")
        return cfg

    # Validate task/benchmark loading against actual tasks.jsonl or benchmark suites
    try:
        tasks = _resolve_tasks_for_config(cfg)
    except (BenchmarkOfflineError, ConfigError, FileNotFoundError, ValueError) as exc:
        raise ConfigError(f"Tasks/benchmarks validation failed: {exc}") from exc
    except Exception as exc:
        raise ConfigError(f"Tasks/benchmarks validation failed: {exc}") from exc
    if not tasks:
        raise ConfigError("No benchmark tasks matched task_ids / benchmarks / tasks_path.")
    return cfg


class ValidateConfigRequest(BaseModel):
    config: dict[str, Any] | str
    mock: bool = False


class PreflightConfigRequest(BaseModel):
    config: dict[str, Any] | str
    mock: bool = False
    probe_models: bool = True


class LaunchRunRequest(BaseModel):
    run_id: str = Field(..., min_length=1, max_length=80)
    config: dict[str, Any] | str
    mock: bool = False
    resume: bool = False
    dry_run: bool = False
    concurrency: int | None = None
    subject_concurrency: int | None = None
    judge_concurrency: int | None = None
    subprocess_concurrency: int | None = None
    per_provider_concurrency: dict[str, int] | None = None
    per_model_concurrency: dict[str, int] | None = None
    requests_per_minute: float | None = None
    max_rps: float | None = None
    per_provider_rps: dict[str, float] | None = None
    adaptive_concurrency: bool | None = None
    min_concurrency: int | None = None
    request_timeout_s: float | None = Field(default=None, ge=5.0, le=1800.0)
    skip_preflight: bool = False
    seed_from_run_id: str | None = Field(default=None, max_length=80)


def _suggest_copy_run_id(runs_root: Path, source_run_id: str) -> str:
    """Suggest a non-colliding copy slug (e.g. `foo-copy`, `foo-copy-2`) within 80 chars."""
    base = re.sub(r"-copy(?:-\d+)?$", "", source_run_id)
    for idx in range(1, 100):
        suffix = "-copy" if idx == 1 else f"-copy-{idx}"
        trimmed_base = base[: max(1, 80 - len(suffix))].rstrip("-_") or "run"
        candidate = f"{trimmed_base}{suffix}"
        if RUN_SLUG_RE.fullmatch(candidate) and not (runs_root / candidate).exists():
            return candidate
    fallback = f"{base[:68].rstrip('-_') or 'run'}-copy-{int(time.time()) % 10000}"
    return fallback[:80]


def _model_signature(spec: ModelSpec) -> tuple[Any, ...]:
    return (
        spec.provider,
        spec.model,
        spec.temperature,
        spec.max_tokens,
        spec.project_id,
        spec.location,
        spec.base_url,
    )


def _seed_compatible_checkpoints(
    src_dir: Path,
    dst_dir: Path,
    dst_cfg: ExperimentConfig,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Copy strictly compatible checkpoint records from `src_dir` into `dst_dir`.

    Only records whose evaluation mode, model identity/sampling params, rendered condition
    system prompt, active task ID, repeat index, and (for agentic runs) tool/step settings
    all match `dst_cfg` are reused. Incompatible or failed records are never copied.
    """
    src_cfg = _load_run_config_safe(src_dir)
    if src_cfg is not None and src_cfg.evaluation_mode != dst_cfg.evaluation_mode:
        return {
            "source_run_id": src_dir.name,
            "compatible": False,
            "reason": (
                f"Evaluation mode mismatch ({src_cfg.evaluation_mode} vs {dst_cfg.evaluation_mode})."
            ),
            "responses": 0,
            "judgments": 0,
            "trajectories": 0,
        }

    if dst_cfg.evaluation_mode == "agentic" and src_cfg is not None:
        if (
            set(src_cfg.agentic.tools) != set(dst_cfg.agentic.tools)
            or src_cfg.agentic.max_steps != dst_cfg.agentic.max_steps
        ):
            return {
                "source_run_id": src_dir.name,
                "compatible": False,
                "reason": "Agentic tool set or max_steps changed; cannot safely reuse trajectories.",
                "responses": 0,
                "judgments": 0,
                "trajectories": 0,
            }

    dst_subjects = {s.id: s for s in dst_cfg.subjects}
    src_subjects = {s.id: s for s in src_cfg.subjects} if src_cfg is not None else {}
    compatible_subjects: set[str] = set()
    for sid, dspec in dst_subjects.items():
        if src_cfg is not None:
            sspec = src_subjects.get(sid)
            if sspec is not None and _model_signature(sspec) == _model_signature(dspec):
                compatible_subjects.add(sid)
        else:
            compatible_subjects.add(sid)

    dst_judges = {j.id: j for j in dst_cfg.judging.judges}
    src_judges = {j.id: j for j in src_cfg.judging.judges} if src_cfg is not None else {}
    compatible_judges: set[str] = set()
    for jid, dspec in dst_judges.items():
        if src_cfg is not None:
            sspec = src_judges.get(jid)
            if sspec is not None and _model_signature(sspec) == _model_signature(dspec):
                compatible_judges.add(jid)
        else:
            compatible_judges.add(jid)

    dst_prompts = {c.id: dst_cfg.system_prompt.render(c) for c in dst_cfg.conditions}
    src_prompts = (
        {c.id: src_cfg.system_prompt.render(c) for c in src_cfg.conditions}
        if src_cfg is not None
        else {}
    )
    if dst_cfg.evaluation_mode == "simulation":
        if dst_cfg.simulation.opponent_mode != "scripted":
            active_task_ids = {
                spec.task_id() for spec in build_multi_agent_match_schedule(dst_cfg)
            }
        else:
            active_task_ids = {
                f"{dst_cfg.simulation.game}:{pol}"
                for pol in dst_cfg.simulation.expanded_opponent_policies
            }
    else:
        active_task_ids = {t.id for t in _resolve_tasks_for_config(dst_cfg)}
    max_repeats = int(dst_cfg.execution.repeats)

    src_responses = load_jsonl_checkpoint(
        src_dir / "responses.jsonl", response_key, repair_truncated=False
    )
    reused_responses: list[dict[str, Any]] = []
    reused_resp_keys: set[tuple[str, str, str, int]] = set()

    for rec in src_responses.values():
        if rec.get("a2a_pattern"):
            continue
        sid = str(rec.get("subject_id", ""))
        cid = str(rec.get("condition_id", ""))
        tid = str(rec.get("task_id", ""))
        try:
            rep = int(rec.get("repeat", -1))
        except (TypeError, ValueError):
            continue
        if sid not in compatible_subjects or cid not in dst_prompts or tid not in active_task_ids:
            continue
        if rep < 0 or rep >= max_repeats:
            continue
        dspec = dst_subjects[sid]
        if rec.get("provider") and str(rec.get("provider")) != dspec.provider:
            continue
        if rec.get("model") and str(rec.get("model")) != dspec.model:
            continue
        rec_prompt = rec.get("system_prompt")
        if rec_prompt is not None:
            if str(rec_prompt) != dst_prompts[cid]:
                continue
        elif src_prompts.get(cid) != dst_prompts[cid]:
            continue
        reused_responses.append(rec)
        reused_resp_keys.add((sid, cid, tid, rep))

    reused_trajectories: list[dict[str, Any]] = []
    if dst_cfg.evaluation_mode == "agentic":
        src_traj = load_jsonl_checkpoint(
            src_dir / "agent_trajectories.jsonl", trajectory_key, repair_truncated=False
        )
        for rec in src_traj.values():
            key = trajectory_key(rec)
            if key in reused_resp_keys:
                reused_trajectories.append(rec)

    same_rubric_criteria = (
        src_cfg is None
        or tuple(src_cfg.judging.rubric_criteria) == tuple(dst_cfg.judging.rubric_criteria)
    )
    src_judgments = load_jsonl_checkpoint(
        src_dir / "judgments.jsonl", judgment_key, repair_truncated=False
    )
    reused_judgments: list[dict[str, Any]] = []
    for rec in src_judgments.values():
        if rec.get("a2a_pattern"):
            continue
        jid = str(rec.get("judge_id", ""))
        if jid not in compatible_judges:
            continue
        sid = str(rec.get("subject_id", ""))
        cid = str(rec.get("condition_id", ""))
        tid = str(rec.get("task_id", ""))
        try:
            rep = int(rec.get("repeat", -1))
        except (TypeError, ValueError):
            continue
        if (sid, cid, tid, rep) not in reused_resp_keys:
            continue
        kind = str(rec.get("kind", ""))
        if kind == "rubric" and not same_rubric_criteria:
            continue
        if kind == "pairwise":
            if not dst_cfg.judging.pairwise_enabled:
                continue
            opp = str(rec.get("opponent_id", ""))
            if not opp or (sid, opp, tid, rep) not in reused_resp_keys:
                continue
        reused_judgments.append(rec)

    if not dry_run:
        dst_dir.mkdir(parents=True, exist_ok=True)
        if reused_responses:
            with (dst_dir / "responses.jsonl").open("w", encoding="utf-8") as fh:
                for rec in reused_responses:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if reused_trajectories:
            with (dst_dir / "agent_trajectories.jsonl").open("w", encoding="utf-8") as fh:
                for rec in reused_trajectories:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if reused_judgments:
            with (dst_dir / "judgments.jsonl").open("w", encoding="utf-8") as fh:
                for rec in reused_judgments:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "source_run_id": src_dir.name,
        "compatible": True,
        "reason": None,
        "responses": len(reused_responses),
        "judgments": len(reused_judgments),
        "trajectories": len(reused_trajectories),
    }


class ResumeRunRequest(BaseModel):
    mock: bool | None = None
    insecure_skip_verify: bool | None = None
    concurrency: int | None = None
    subject_concurrency: int | None = None
    judge_concurrency: int | None = None
    subprocess_concurrency: int | None = None
    per_provider_concurrency: dict[str, int] | None = None
    per_model_concurrency: dict[str, int] | None = None
    requests_per_minute: float | None = None
    max_rps: float | None = None
    per_provider_rps: dict[str, float] | None = None
    adaptive_concurrency: bool | None = None
    min_concurrency: int | None = None
    request_timeout_s: float | None = Field(default=None, ge=5.0, le=1800.0)
    skip_preflight: bool = False


def _apply_request_execution_overrides(
    cfg: ExperimentConfig,
    payload: LaunchRunRequest | ResumeRunRequest | None,
) -> ExperimentConfig:
    if payload is None:
        return cfg
    updates: dict[str, Any] = {}
    for field_name in (
        "concurrency",
        "subject_concurrency",
        "judge_concurrency",
        "subprocess_concurrency",
        "min_concurrency",
    ):
        val = getattr(payload, field_name, None)
        if val is not None:
            if isinstance(val, bool) or int(val) < 1:
                raise ConfigError(f"{field_name} must be an integer >= 1, got {val}.")
            updates[field_name] = int(val)
    ppc = getattr(payload, "per_provider_concurrency", None)
    if ppc is not None:
        updates["per_provider_concurrency"] = dict(ppc)
    pmc = getattr(payload, "per_model_concurrency", None)
    if pmc is not None:
        updates["per_model_concurrency"] = dict(pmc)
    ppr = getattr(payload, "per_provider_rps", None)
    if ppr is not None:
        updates["per_provider_rps"] = dict(ppr)
    if "min_concurrency" in updates:
        updates["adaptive_min_concurrency"] = updates["min_concurrency"]
    elif cfg.execution.effective_min_concurrency > 1:
        next_conc = int(updates.get("concurrency", cfg.execution.concurrency))
        next_subj_opt = updates.get("subject_concurrency", cfg.execution.subject_concurrency)
        next_judge_opt = updates.get("judge_concurrency", cfg.execution.judge_concurrency)
        next_eff_subj = int(next_subj_opt) if next_subj_opt is not None else next_conc
        next_eff_judge = int(next_judge_opt) if next_judge_opt is not None else next_conc
        caps = [next_eff_subj, next_eff_judge]
        caps.extend(
            int(v)
            for v in updates.get(
                "per_provider_concurrency", cfg.execution.per_provider_concurrency
            ).values()
        )
        caps.extend(
            int(v)
            for v in updates.get(
                "per_model_concurrency", cfg.execution.per_model_concurrency
            ).values()
        )
        ceiling = min(caps) if caps else next_conc
        if cfg.execution.effective_min_concurrency > ceiling:
            updates["min_concurrency"] = max(1, ceiling)
            updates["adaptive_min_concurrency"] = max(1, ceiling)
    rpm_raw = getattr(payload, "requests_per_minute", None)
    if rpm_raw is not None:
        rpm_val = float(rpm_raw)
        if not math.isfinite(rpm_val) or rpm_val <= 0.0:
            raise ConfigError(
                f"requests_per_minute must be a finite positive number > 0, got {rpm_raw}."
            )
        updates["requests_per_minute"] = int(rpm_val) if rpm_val.is_integer() else rpm_val
    if payload.max_rps is not None:
        rps_val = float(payload.max_rps)
        if not math.isfinite(rps_val) or rps_val <= 0.0:
            raise ConfigError(f"max_rps must be a finite positive number > 0, got {payload.max_rps}.")
        updates["max_rps"] = rps_val
        updates["max_requests_per_second"] = rps_val
    adap = getattr(payload, "adaptive_concurrency", None)
    if adap is not None:
        updates["adaptive_concurrency"] = bool(adap)
    isv = getattr(payload, "insecure_skip_verify", None)
    if isv is not None:
        updates["insecure_skip_verify"] = bool(isv)
    req_timeout = getattr(payload, "request_timeout_s", None)
    if req_timeout is not None:
        t_val = float(req_timeout)
        if not math.isfinite(t_val) or t_val < 5.0:
            raise ConfigError(f"request_timeout_s must be >= 5.0, got {req_timeout}.")
        updates["request_timeout_s"] = t_val
    if not updates:
        return cfg
    return replace(cfg, execution=replace(cfg.execution, **updates))


class RunProcessManager:
    """Thread-safe tracker for background `agent-name-eval run` subprocesses."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir
        self._lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._cancelled_runs: set[str] = set()
        self._paused: set[str] = set()
        self._stopping: dict[str, str] = {}
        self._deleting: set[str] = set()

    @staticmethod
    def _read_meta(run_dir: Path) -> dict[str, Any]:
        meta_path = run_dir / ".dashboard_meta.json"
        if meta_path.exists() and not meta_path.is_symlink():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    @staticmethod
    def _write_meta_updates(run_dir: Path, updates: dict[str, Any]) -> dict[str, Any]:
        meta = RunProcessManager._read_meta(run_dir)
        meta.update(updates)
        if run_dir.exists() and run_dir.is_dir():
            try:
                (run_dir / ".dashboard_meta.json").write_text(
                    json.dumps(meta, indent=2),
                    encoding="utf-8",
                )
            except OSError:
                pass
        return meta

    @staticmethod
    def _append_log(run_dir: Path, line: str) -> None:
        if not run_dir.exists() or not run_dir.is_dir():
            return
        log_path = run_dir / "run.log"
        try:
            with log_path.open("ab") as fh:
                fh.write(f"{NL}{line}{NL}".encode("utf-8"))
                fh.flush()
        except OSError:
            pass

    @staticmethod
    def _probe_external_pid(pid: int, run_id: str, run_dir: Path) -> tuple[bool, bool]:
        """Verify whether an untracked OS PID is still alive and belongs to this run.

        Returns `(is_alive, is_stopped_sigstop)`.
        """
        if pid <= 1:
            return False, False
        try:
            os.kill(pid, 0)
        except OSError:
            return False, False

        if os.name == "nt":
            return True, False

        try:
            probe = subprocess.run(
                ["ps", "-p", str(pid), "-o", "state=,command="],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            line = (probe.stdout or "").strip()
            if probe.returncode != 0 or not line:
                return False, False
            parts = line.split(None, 1)
            state_str = parts[0] if parts else ""
            cmd_str = parts[1] if len(parts) > 1 else ""
            if state_str.startswith("Z"):
                return False, False
            if "agent_name_eval" not in cmd_str:
                return False, False
            if run_id not in cmd_str and str(run_dir) not in cmd_str:
                return False, False
            return True, state_str.startswith("T")
        except Exception:
            return False, False

    @staticmethod
    def _signal_process(pid: int, sig: int, *, use_pgroup: bool = False) -> None:
        if os.name != "nt" and use_pgroup:
            try:
                pgid = os.getpgid(pid)
                if pgid == pid:
                    os.killpg(pgid, sig)
                    return
            except OSError:
                pass
        os.kill(pid, sig)

    def get_process_state(self, run_id: str, run_dir: Path | None = None) -> tuple[str | None, int | None]:
        """Return `("running" | "paused" | None, pid | None)` for a run, including adopted PIDs."""
        with self._lock:
            proc = self._procs.get(run_id)
            if proc is not None:
                if proc.poll() is None:
                    state = "paused" if run_id in self._paused else "running"
                    return state, proc.pid
                self._procs.pop(run_id, None)
                self._paused.discard(run_id)

        target_dir = run_dir if run_dir is not None else (self.runs_dir / run_id)
        if not target_dir.exists() or not target_dir.is_dir():
            return None, None

        meta = self._read_meta(target_dir)
        pid = meta.get("pid")
        if isinstance(pid, int) and pid > 1:
            alive, is_sigstopped = self._probe_external_pid(pid, run_id, target_dir)
            if alive:
                if is_sigstopped or meta.get("status") == "paused":
                    return "paused", pid
                return "running", pid
        return None, None

    def is_running(self, run_id: str, run_dir: Path | None = None) -> bool:
        state, _ = self.get_process_state(run_id, run_dir)
        return state == "running"

    def is_paused(self, run_id: str, run_dir: Path | None = None) -> bool:
        state, _ = self.get_process_state(run_id, run_dir)
        return state == "paused"

    def is_active(self, run_id: str, run_dir: Path | None = None) -> bool:
        state, _ = self.get_process_state(run_id, run_dir)
        return state in ("running", "paused")

    def launch(
        self,
        *,
        run_id: str,
        run_dir: Path,
        cfg: ExperimentConfig,
        mock: bool,
        resume: bool,
        skip_preflight: bool = False,
    ) -> dict[str, Any]:
        active_state, _ = self.get_process_state(run_id, run_dir)
        if active_state in ("running", "paused"):
            raise HTTPException(
                status_code=409,
                detail=f"Run '{run_id}' is already {active_state}.",
            )

        with self._lock:
            existing = self._procs.get(run_id)
            if existing is not None and existing.poll() is None:
                raise HTTPException(
                    status_code=409,
                    detail=f"Run '{run_id}' is already running.",
                )
            self._cancelled_runs.discard(run_id)

            self._paused.discard(run_id)
            self._stopping.pop(run_id, None)
            self._deleting.discard(run_id)

            run_dir.mkdir(parents=True, exist_ok=True)
            cfg_dict = experiment_config_to_dict(cfg)
            cfg_path = run_dir / "config.yaml"
            cfg_yaml = yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True)
            cfg_path.write_text(cfg_yaml, encoding="utf-8")

            expected = compute_expected_counts(cfg)
            meta_path = run_dir / ".dashboard_meta.json"
            log_path = run_dir / "run.log"
            started_at = _utc_now_iso()

            cmd = [
                sys.executable,
                "-m",
                "agent_name_eval.cli",
                "run",
                "--config",
                str(cfg_path),
                "--out",
                str(run_dir),
                "--mode",
                cfg.evaluation_mode,
                "--concurrency",
                str(cfg.execution.concurrency),
            ]
            if cfg.execution.subject_concurrency is not None:
                cmd.extend(["--subject-concurrency", str(cfg.execution.subject_concurrency)])
            if cfg.execution.judge_concurrency is not None:
                cmd.extend(["--judge-concurrency", str(cfg.execution.judge_concurrency)])
            if cfg.execution.subprocess_concurrency is not None:
                cmd.extend(["--subprocess-concurrency", str(cfg.execution.subprocess_concurrency)])
            if cfg.execution.per_provider_concurrency:
                ppc_arg = ",".join(
                    f"{k}={v}" for k, v in sorted(cfg.execution.per_provider_concurrency.items())
                )
                cmd.extend(["--per-provider-concurrency", ppc_arg])
            if cfg.execution.per_model_concurrency:
                pmc_arg = ",".join(
                    f"{k}={v}" for k, v in sorted(cfg.execution.per_model_concurrency.items())
                )
                cmd.extend(["--per-model-concurrency", pmc_arg])
            if cfg.execution.requests_per_minute is not None:
                cmd.extend(["--requests-per-minute", str(cfg.execution.requests_per_minute)])
            if cfg.execution.max_rps is not None:
                cmd.extend(["--max-rps", str(cfg.execution.max_rps)])
            if cfg.execution.per_provider_rps:
                ppr_arg = ",".join(
                    f"{k}={v}" for k, v in sorted(cfg.execution.per_provider_rps.items())
                )
                cmd.extend(["--per-provider-rps", ppr_arg])
            if cfg.execution.effective_min_concurrency > 1:
                cmd.extend(["--min-concurrency", str(cfg.execution.effective_min_concurrency)])
            if not cfg.execution.adaptive_concurrency:
                cmd.append("--no-adaptive-concurrency")
            if resume:
                cmd.append("--resume")
            if cfg.execution.insecure_skip_verify:
                cmd.append("--insecure-skip-verify")
            if skip_preflight:
                cmd.append("--skip-preflight")

            log_fh = log_path.open("ab")
            header = (
                f"[{started_at}] Launching agent-name-eval ({'mock' if mock else 'live'}, "
                f"mode={cfg.evaluation_mode}, resume={resume}, "
                f"insecure_skip_verify={cfg.execution.insecure_skip_verify}){NL}"
            ).encode("utf-8")
            log_fh.write(header)
            log_fh.flush()

            try:
                popen_kwargs: dict[str, Any] = {
                    "stdout": log_fh,
                    "stderr": subprocess.STDOUT,
                    "close_fds": True,
                }
                if os.name != "nt":
                    popen_kwargs["start_new_session"] = True
                proc = subprocess.Popen(cmd, **popen_kwargs)
            except Exception:
                log_fh.close()
                raise

            self._procs[run_id] = proc
            meta = {
                "run_id": run_id,
                "status": "running",
                "pid": proc.pid,
                "mock": mock,
                "resume": resume,
                "evaluation_mode": cfg.evaluation_mode,
                "preset": _infer_preset_label(cfg),
                "started_at": started_at,
                "paused_at": None,
                "finished_at": None,
                "exit_code": None,
                "expected": expected,
            }
            atomic_write_json(meta_path, meta)

            watcher = threading.Thread(
                target=self._watch_process,
                args=(run_id, proc, log_fh, run_dir, meta),
                daemon=True,
            )
            watcher.start()
            return meta

    def cancel(self, run_id: str, run_dir: Path, *, timeout_s: float = 2.5) -> dict[str, Any]:
        """Gracefully terminate a tracked running subprocess (SIGTERM -> SIGKILL fallback) including child group."""
        with self._lock:
            proc = self._procs.get(run_id)
            if proc is None or proc.poll() is not None:
                if proc is not None:
                    self._procs.pop(run_id, None)
                raise HTTPException(
                    status_code=409,
                    detail=f"Run '{run_id}' is not currently running.",
                )
            self._cancelled_runs.add(run_id)

        pid = proc.pid
        if hasattr(os, "killpg") and hasattr(signal, "SIGTERM"):
            try:
                os.killpg(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.terminate()
                except OSError:
                    pass
        else:
            try:
                proc.terminate()
            except OSError:
                pass

        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            if hasattr(os, "killpg") and hasattr(signal, "SIGKILL"):
                try:
                    os.killpg(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

        # Ensure no child processes (e.g. agentic pytest/python workers) in the session group remain alive.
        if hasattr(os, "killpg") and hasattr(signal, "SIGKILL"):
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass

        with self._lock:
            if self._procs.get(run_id) is proc:
                self._procs.pop(run_id, None)

        finished_at = _utc_now_iso()
        rc = proc.returncode
        meta_path = run_dir / ".dashboard_meta.json"
        existing_meta: dict[str, Any] = {}
        if meta_path.exists() and not meta_path.is_symlink():
            try:
                loaded_m = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded_m, dict):
                    existing_meta = loaded_m
            except Exception:
                existing_meta = {}
        updated_meta = {
            **existing_meta,
            "run_id": run_id,
            "status": "cancelled",
            "pid": pid,
            "finished_at": finished_at,
            "exit_code": rc,
        }
        try:
            atomic_write_json(meta_path, updated_meta)
        except OSError:
            pass

        self._mark_telemetry_cancelled(run_dir)
        return updated_meta

    @staticmethod
    def _mark_telemetry_cancelled(run_dir: Path) -> None:
        resp_done = int(
            _INCREMENTAL_JSONL_CACHE.inspect(run_dir / "responses.jsonl", "responses")["count"]
        )
        judg_done = int(
            _INCREMENTAL_JSONL_CACHE.inspect(run_dir / "judgments.jsonl", "judgments")["count"]
        )
        now_epoch = round(time.time(), 3)
        now_iso = _utc_now_iso()
        wrote_progress = False
        for fname in (".concurrency_telemetry.json", "progress.json", "phase_timings.json"):
            fpath = run_dir / fname
            if fpath.exists() and not fpath.is_symlink():
                try:
                    obj = json.loads(fpath.read_text(encoding="utf-8"))
                    if isinstance(obj, dict):
                        obj["status"] = "cancelled"
                        obj["phase"] = "cancelled"
                        obj["current_stage"] = "cancelled"
                        eff_resp = max(int(obj.get("responses_completed", 0) or 0), resp_done)
                        eff_judg = max(int(obj.get("judgments_completed", 0) or 0), judg_done)
                        obj["responses_completed"] = eff_resp
                        obj["judgments_completed"] = eff_judg
                        obj["completed"] = eff_resp + eff_judg
                        exp_total = int(obj.get("responses_expected", 0) or 0) + int(
                            obj.get("judgments_expected", 0) or 0
                        )
                        if exp_total > 0 or "total" not in obj:
                            obj["total"] = max(int(obj.get("total", 0) or 0), exp_total)
                        obj.setdefault("failed", 0)
                        obj["in_flight_total"] = 0
                        obj.setdefault(
                            "throughput_rps",
                            float(
                                (obj.get("throughput") or {}).get("items_per_sec")
                                or obj.get("responses_per_sec")
                                or 0.0
                            ),
                        )
                        obj["throttle_events_429"] = int(
                            obj.get("throttle_events_429")
                            or obj.get("rate_limit_events")
                            or 0
                        )
                        obj["active_in_flight"] = {"subject": 0, "judge": 0, "subprocess": 0}
                        if "in_flight" in obj:
                            obj["in_flight"] = {"subject": 0, "judge": 0, "subprocess": 0}
                        obj["updated_at"] = now_iso
                        obj["updated_epoch"] = now_epoch
                        atomic_write_json(fpath, obj)
                        if fname == "progress.json":
                            wrote_progress = True
                except Exception:
                    pass
        if not wrote_progress:
            try:
                atomic_write_json(
                    run_dir / "progress.json",
                    {
                        "status": "cancelled",
                        "phase": "cancelled",
                        "current_stage": "cancelled",
                        "completed": resp_done + judg_done,
                        "total": resp_done + judg_done,
                        "failed": 0,
                        "in_flight_total": 0,
                        "throughput_rps": 0.0,
                        "throttle_events_429": 0,
                        "updated_at": now_iso,
                        "responses_completed": resp_done,
                        "judgments_completed": judg_done,
                        "active_in_flight": {"subject": 0, "judge": 0, "subprocess": 0},
                        "updated_epoch": now_epoch,
                    },
                )
            except OSError:
                pass

    def pause(self, run_id: str, run_dir: Path) -> dict[str, Any]:
        if not hasattr(signal, "SIGSTOP"):
            raise HTTPException(
                status_code=501,
                detail="Pausing subprocesses (SIGSTOP) is not supported on this operating system.",
            )
        state, pid = self.get_process_state(run_id, run_dir)
        if state is None or pid is None:
            raise HTTPException(
                status_code=409,
                detail=f"Run '{run_id}' is not currently running.",
            )
        if state == "paused":
            return {"run_id": run_id, "status": "paused", "pid": pid, "already_paused": True}

        with self._lock:
            is_tracked = run_id in self._procs
            try:
                self._signal_process(pid, signal.SIGSTOP, use_pgroup=is_tracked)
            except ProcessLookupError as exc:
                self._procs.pop(run_id, None)
                self._paused.discard(run_id)
                raise HTTPException(
                    status_code=409,
                    detail=f"Run '{run_id}' exited before it could be paused.",
                ) from exc
            self._paused.add(run_id)

        paused_at = _utc_now_iso()
        self._write_meta_updates(
            run_dir,
            {"run_id": run_id, "status": "paused", "pid": pid, "paused_at": paused_at},
        )
        self._append_log(run_dir, f"[{paused_at}] Paused process (PID {pid}, SIGSTOP) via dashboard")
        return {"run_id": run_id, "status": "paused", "pid": pid, "paused_at": paused_at}

    def unpause(self, run_id: str, run_dir: Path) -> dict[str, Any] | None:
        if not hasattr(signal, "SIGCONT"):
            return None
        state, pid = self.get_process_state(run_id, run_dir)
        if state != "paused" or pid is None:
            return None

        with self._lock:
            is_tracked = run_id in self._procs
            try:
                self._signal_process(pid, signal.SIGCONT, use_pgroup=is_tracked)
            except ProcessLookupError:
                self._procs.pop(run_id, None)
                self._paused.discard(run_id)
                return None
            self._paused.discard(run_id)

        resumed_at = _utc_now_iso()
        self._write_meta_updates(
            run_dir,
            {"run_id": run_id, "status": "running", "pid": pid, "paused_at": None, "resumed_at": resumed_at},
        )
        self._append_log(run_dir, f"[{resumed_at}] Resumed paused process (PID {pid}, SIGCONT) via dashboard")
        return {
            "run_id": run_id,
            "status": "running",
            "pid": pid,
            "resume": True,
            "unpaused": True,
            "resumed_at": resumed_at,
        }

    def stop(
        self,
        run_id: str,
        run_dir: Path,
        *,
        final_status: str = "stopped",
        allow_inactive: bool = False,
        wait_timeout_s: float = 3.0,
    ) -> dict[str, Any]:
        if final_status not in ("stopped", "cancelled"):
            final_status = "stopped"

        state, pid = self.get_process_state(run_id, run_dir)
        now = _utc_now_iso()

        if state is None or pid is None:
            if not allow_inactive:
                raise HTTPException(
                    status_code=409,
                    detail=f"Run '{run_id}' is not currently running or paused.",
                )
            with self._lock:
                is_deleting = run_id in self._deleting
            if not is_deleting:
                self._write_meta_updates(
                    run_dir,
                    {"run_id": run_id, "status": final_status, "paused_at": None, "finished_at": now},
                )
                self._append_log(run_dir, f"[{now}] Run marked {final_status} via dashboard")
                if final_status == "cancelled":
                    self._mark_telemetry_cancelled(run_dir)
            return {
                "run_id": run_id,
                "status": final_status,
                "pid": None,
                "terminated": False,
                "finished_at": now,
            }

        with self._lock:
            proc = self._procs.get(run_id)
            is_tracked = proc is not None and proc.pid == pid
            self._stopping[run_id] = final_status
            self._paused.discard(run_id)

        try:
            if state == "paused" and hasattr(signal, "SIGCONT"):
                try:
                    self._signal_process(pid, signal.SIGCONT, use_pgroup=is_tracked)
                except OSError:
                    pass
            try:
                self._signal_process(pid, signal.SIGTERM, use_pgroup=is_tracked)
            except ProcessLookupError:
                pass
        except OSError:
            pass

        # Wait briefly for graceful shutdown, then escalate to SIGKILL if needed
        deadline = time.monotonic() + max(0.2, wait_timeout_s)
        exited = False
        while time.monotonic() < deadline:
            if proc is not None:
                if proc.poll() is not None:
                    exited = True
                    break
            else:
                alive, _ = self._probe_external_pid(pid, run_id, run_dir)
                if not alive:
                    exited = True
                    break
            time.sleep(0.08)

        if not exited:
            kill_sig = getattr(signal, "SIGKILL", signal.SIGTERM)
            try:
                self._signal_process(pid, kill_sig, use_pgroup=is_tracked)
            except OSError:
                pass
            kill_deadline = time.monotonic() + 1.5
            while time.monotonic() < kill_deadline:
                if proc is not None:
                    if proc.poll() is not None:
                        break
                else:
                    alive, _ = self._probe_external_pid(pid, run_id, run_dir)
                    if not alive:
                        break
                time.sleep(0.05)

        finished_at = _utc_now_iso()
        with self._lock:
            is_deleting = run_id in self._deleting
            if proc is not None and self._procs.get(run_id) is proc and proc.poll() is not None:
                self._procs.pop(run_id, None)

        if not is_deleting:
            self._write_meta_updates(
                run_dir,
                {
                    "run_id": run_id,
                    "status": final_status,
                    "paused_at": None,
                    "finished_at": finished_at,
                },
            )
            self._append_log(
                run_dir,
                f"[{finished_at}] Run {final_status} via dashboard (PID {pid}); checkpoints preserved.",
            )
            if final_status == "cancelled":
                self._mark_telemetry_cancelled(run_dir)

        return {
            "run_id": run_id,
            "status": final_status,
            "pid": pid,
            "terminated": True,
            "finished_at": finished_at,
        }

    def delete(self, run_id: str, run_dir: Path) -> dict[str, Any]:
        with self._lock:
            self._deleting.add(run_id)
        try:
            stop_info = self.stop(
                run_id,
                run_dir,
                final_status="cancelled",
                allow_inactive=True,
                wait_timeout_s=3.0,
            )
            if run_dir.exists():
                shutil.rmtree(run_dir)
            return {
                "run_id": run_id,
                "deleted": True,
                "stopped_active_process": bool(stop_info.get("terminated")),
            }
        finally:
            with self._lock:
                self._procs.pop(run_id, None)
                self._paused.discard(run_id)
                self._stopping.pop(run_id, None)
                self._deleting.discard(run_id)

    def _watch_process(
        self,
        run_id: str,
        proc: subprocess.Popen[bytes],
        log_fh: Any,
        run_dir: Path,
        initial_meta: dict[str, Any],
    ) -> None:
        rc = proc.wait()
        finished_at = _utc_now_iso()
        try:
            footer = f"{NL}[{finished_at}] Process exited with code {rc}{NL}".encode("utf-8")
            log_fh.write(footer)
            log_fh.flush()
        except Exception:
            pass
        finally:
            try:
                log_fh.close()
            except Exception:
                pass

        with self._lock:
            if self._procs.get(run_id) is proc:
                self._procs.pop(run_id, None)
            was_cancelled = run_id in self._cancelled_runs
            self._paused.discard(run_id)
            requested_status = self._stopping.pop(run_id, None)
            is_deleting = run_id in self._deleting

        if is_deleting or not run_dir.exists():
            return

        prog_cancelled = False
        prog_path = run_dir / "progress.json"
        if prog_path.exists() and not prog_path.is_symlink():
            try:
                prog_obj = json.loads(prog_path.read_text(encoding="utf-8"))
                prog_cancelled = isinstance(prog_obj, dict) and prog_obj.get("status") == "cancelled"
            except Exception:
                prog_cancelled = False
        sig_exit = rc in (130, 143, -int(signal.SIGINT), -int(signal.SIGTERM))
        summary_exists = (run_dir / "summary.json").exists()
        if requested_status in ("stopped", "cancelled"):
            final_status = requested_status
        elif (was_cancelled or prog_cancelled or sig_exit) and not summary_exists:
            final_status = "cancelled"
        elif rc == 0 and summary_exists:
            final_status = "completed"
        else:
            final_status = "failed"
        updated_meta = {
            **initial_meta,
            "status": final_status,
            "paused_at": None,
            "finished_at": finished_at,
            "exit_code": rc,
        }
        try:
            atomic_write_json(run_dir / ".dashboard_meta.json", updated_meta)
        except OSError:
            pass
        if final_status == "cancelled":
            self._mark_telemetry_cancelled(run_dir)


def validate_run_slug(run_id: str) -> str:
    """Validate that run_id is a strict alphanumeric slug free of path traversal tokens."""
    if not isinstance(run_id, str) or not run_id:
        raise HTTPException(status_code=400, detail="Run ID must be non-empty.")
    if (
        ".." in run_id
        or "/" in run_id
        or BACKSLASH in run_id
        or "%" in run_id
        or NUL_CHAR in run_id
        or not RUN_SLUG_RE.fullmatch(run_id)
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid run ID. Only simple slugs matching ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ are allowed.",
        )
    return run_id


def resolve_safe_run_dir(runs_root: Path, run_id: str, *, must_exist: bool = True) -> Path:
    """Resolve `<runs_root>/<run_id>` safely, rejecting symlinks and any path escaping runs_root."""
    clean_id = validate_run_slug(run_id)
    root_real = runs_root.resolve(strict=False)
    candidate = runs_root / clean_id

    if candidate.is_symlink():
        raise HTTPException(
            status_code=400,
            detail="Symlink run directories are rejected for security.",
        )

    cand_real = candidate.resolve(strict=False)
    if cand_real == root_real or not cand_real.is_relative_to(root_real):
        raise HTTPException(
            status_code=400,
            detail="Run directory escapes configured runs root.",
        )

    if must_exist:
        if not cand_real.exists() or not cand_real.is_dir():
            raise HTTPException(status_code=404, detail=f"Run '{clean_id}' not found.")
    return cand_real


def resolve_safe_child_file(run_dir: Path, filename: str) -> Path:
    """Verify a child file inside a validated run_dir is not a symlink and does not escape run_dir."""
    if "/" in filename or BACKSLASH in filename or ".." in filename or NUL_CHAR in filename:
        raise HTTPException(status_code=400, detail="Invalid artifact filename.")
    run_real = run_dir.resolve(strict=False)
    child = run_dir / filename
    if child.is_symlink():
        raise HTTPException(status_code=400, detail="Symlink files inside run directory are rejected.")
    child_real = child.resolve(strict=False)
    if child_real == run_real or not child_real.is_relative_to(run_real):
        raise HTTPException(status_code=400, detail="Artifact path escapes run directory.")
    return child_real


_RUN_CONFIG_CACHE_LOCK = threading.Lock()
_RUN_CONFIG_CACHE: dict[Path, tuple[int, int, int, ExperimentConfig | None]] = {}


def _load_run_config_safe(run_dir: Path) -> ExperimentConfig | None:
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists() or cfg_path.is_symlink():
        return None
    try:
        st = cfg_path.stat()
    except OSError:
        return None
    resolved = cfg_path.resolve(strict=False)
    sig = (st.st_ino, st.st_size, st.st_mtime_ns)
    with _RUN_CONFIG_CACHE_LOCK:
        cached = _RUN_CONFIG_CACHE.get(resolved)
        if cached is not None and cached[:3] == sig:
            return cached[3]
    try:
        loaded: ExperimentConfig | None = load_config(cfg_path)
    except Exception:
        loaded = None
    with _RUN_CONFIG_CACHE_LOCK:
        _RUN_CONFIG_CACHE[resolved] = (*sig, loaded)
    return loaded


class _JsonlIncrementalState:
    __slots__ = (
        "ino",
        "offset",
        "mtime_ns",
        "head_sig",
        "digests",
        "sim_digests",
        "by_condition",
        "steps_by_condition",
        "tool_calls_by_condition",
        "rounds_by_condition",
        "by_policy",
        "rounds_by_policy",
        "total_steps",
        "total_tool_calls",
        "total_rounds",
        "parse_failures",
        "error_events",
    )

    def __init__(self, ino: int) -> None:
        self.ino = ino
        self.offset = 0
        self.mtime_ns = -1
        self.head_sig = b""
        self.digests: dict[Any, tuple[str, int, int, bool, str]] = {}
        self.sim_digests: dict[Any, tuple[str, str, int]] = {}
        self.by_condition: dict[str, int] = defaultdict(int)
        self.steps_by_condition: dict[str, int] = defaultdict(int)
        self.tool_calls_by_condition: dict[str, int] = defaultdict(int)
        self.rounds_by_condition: dict[str, int] = defaultdict(int)
        self.by_policy: dict[str, int] = defaultdict(int)
        self.rounds_by_policy: dict[str, int] = defaultdict(int)
        self.total_steps = 0
        self.total_tool_calls = 0
        self.total_rounds = 0
        self.parse_failures = 0
        self.error_events: list[str] = []


class _IncrementalJsonlSummaryCache:
    """Thread-safe byte-offset incremental JSONL summary cache avoiding full re-parses on 2s polls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[tuple[Path, str], _JsonlIncrementalState] = {}
        self.cache_hits = 0
        self.incremental_reads = 0
        self.full_scans = 0

    def _key_fn_for_kind(self, kind: str) -> Any:
        if kind == "responses":
            return response_key
        if kind == "judgments":
            return judgment_key
        if kind == "transcripts":
            return transcript_key
        if kind == "simulation_matches":
            return simulation_match_key
        return trajectory_key

    def _apply_record(self, state: _JsonlIncrementalState, kind: str, rec: dict[str, Any]) -> None:
        key_fn = self._key_fn_for_kind(kind)
        try:
            rkey = key_fn(rec)
        except Exception:
            return

        if kind == "simulation_matches":
            old_sim = state.sim_digests.get(rkey)
            if old_sim is not None:
                old_cid_s, old_pol_s, old_rounds_s = old_sim
                if old_cid_s:
                    state.by_condition[old_cid_s] = max(0, state.by_condition[old_cid_s] - 1)
                    state.rounds_by_condition[old_cid_s] = max(
                        0, state.rounds_by_condition[old_cid_s] - old_rounds_s
                    )
                if old_pol_s:
                    state.by_policy[old_pol_s] = max(0, state.by_policy[old_pol_s] - 1)
                    state.rounds_by_policy[old_pol_s] = max(
                        0, state.rounds_by_policy[old_pol_s] - old_rounds_s
                    )
                state.total_rounds = max(0, state.total_rounds - old_rounds_s)
            cid_s = str(rec.get("condition_id") or "")
            pol_s = str(rec.get("opponent_policy") or "")
            rounds_list = (
                rec.get("blinded_rounds")
                if isinstance(rec.get("blinded_rounds"), list)
                else (rec.get("rounds") if isinstance(rec.get("rounds"), list) else [])
            )
            rounds_s = int(rec.get("rounds_played") if rec.get("rounds_played") is not None else len(rounds_list))
            state.sim_digests[rkey] = (cid_s, pol_s, rounds_s)
            state.total_rounds += rounds_s
            if cid_s:
                state.by_condition[cid_s] += 1
                state.rounds_by_condition[cid_s] += rounds_s
            if pol_s:
                state.by_policy[pol_s] += 1
                state.rounds_by_policy[pol_s] += rounds_s
            return

        old = state.digests.get(rkey)
        if old is not None:
            old_cid, old_steps, old_tcalls, old_pf, _ = old
            if old_cid:
                state.by_condition[old_cid] = max(0, state.by_condition[old_cid] - 1)
                state.steps_by_condition[old_cid] = max(
                    0, state.steps_by_condition[old_cid] - old_steps
                )
                state.tool_calls_by_condition[old_cid] = max(
                    0, state.tool_calls_by_condition[old_cid] - old_tcalls
                )
            state.total_steps = max(0, state.total_steps - old_steps)
            state.total_tool_calls = max(0, state.total_tool_calls - old_tcalls)
            if old_pf:
                state.parse_failures = max(0, state.parse_failures - 1)

        cid = str(rec.get("condition_id") or "")
        n_steps = 0
        n_tcalls = 0
        parse_failed = False
        err_msg = ""

        if kind == "trajectories":
            metrics = rec.get("metrics") if isinstance(rec.get("metrics"), dict) else {}
            steps_list = rec.get("steps") if isinstance(rec.get("steps"), list) else []
            n_steps = int(metrics.get("steps_used", len(steps_list)))
            if "tool_calls_count" in metrics and metrics["tool_calls_count"] is not None:
                n_tcalls = int(metrics["tool_calls_count"])
            else:
                n_tcalls = sum(
                    len(s.get("tool_calls") or [])
                    for s in steps_list
                    if isinstance(s, dict)
                )
        elif kind == "judgments" and rec.get("parse_failed"):
            parse_failed = True
            err_msg = (
                f"Judge JSON parse failure: judge={rec.get('judge_id')} "
                f"kind={rec.get('kind')} condition={cid} task={rec.get('task_id')}"
            )

        state.digests[rkey] = (cid, n_steps, n_tcalls, parse_failed, err_msg)
        state.total_steps += n_steps
        state.total_tool_calls += n_tcalls
        if cid:
            state.by_condition[cid] += 1
            if kind == "trajectories":
                state.steps_by_condition[cid] += n_steps
                state.tool_calls_by_condition[cid] += n_tcalls
        if parse_failed:
            state.parse_failures += 1
            if len(state.error_events) < 25 and err_msg:
                state.error_events.append(err_msg)

    def _snapshot(self, state: _JsonlIncrementalState | None) -> dict[str, Any]:
        if state is None:
            return {
                "count": 0,
                "trajectory_count": 0,
                "match_count": 0,
                "total_steps": 0,
                "total_tool_calls": 0,
                "total_rounds": 0,
                "by_condition": {},
                "steps_by_condition": {},
                "tool_calls_by_condition": {},
                "rounds_by_condition": {},
                "by_policy": {},
                "rounds_by_policy": {},
                "parse_failures": 0,
                "error_events": [],
            }
        cnt = len(state.sim_digests) if state.sim_digests else len(state.digests)
        return {
            "count": cnt,
            "trajectory_count": cnt,
            "match_count": cnt,
            "total_steps": state.total_steps,
            "total_tool_calls": state.total_tool_calls,
            "total_rounds": state.total_rounds,
            "by_condition": {k: v for k, v in state.by_condition.items() if v > 0},
            "steps_by_condition": dict(state.steps_by_condition),
            "tool_calls_by_condition": dict(state.tool_calls_by_condition),
            "rounds_by_condition": {k: v for k, v in state.rounds_by_condition.items() if v > 0},
            "by_policy": {k: v for k, v in state.by_policy.items() if v > 0},
            "rounds_by_policy": {k: v for k, v in state.rounds_by_policy.items() if v > 0},
            "parse_failures": state.parse_failures,
            "error_events": list(state.error_events),
        }

    def inspect(self, path: Path, kind: str) -> dict[str, Any]:
        if not path.exists() or path.is_symlink():
            resolved = path.resolve(strict=False)
            with self._lock:
                self._states.pop((resolved, kind), None)
            return self._snapshot(None)

        try:
            st = path.stat()
        except OSError:
            return self._snapshot(None)

        resolved = path.resolve(strict=False)
        cache_key = (resolved, kind)

        with self._lock:
            state = self._states.get(cache_key)
            if (
                state is not None
                and state.ino == st.st_ino
                and state.offset == st.st_size
                and state.mtime_ns == st.st_mtime_ns
            ):
                self.cache_hits += 1
                return self._snapshot(state)

            need_reset = (
                state is None
                or state.ino != st.st_ino
                or st.st_size < state.offset
            )

            try:
                with path.open("rb") as fh:
                    if not need_reset and state is not None and state.offset > 0:
                        head_check = fh.read(min(128, state.offset))
                        if head_check != state.head_sig:
                            need_reset = True

                    if need_reset or state is None:
                        state = _JsonlIncrementalState(st.st_ino)
                        self._states[cache_key] = state
                        self.full_scans += 1
                        fh.seek(0)
                    else:
                        if st.st_size == state.offset:
                            state.mtime_ns = st.st_mtime_ns
                            self.cache_hits += 1
                            return self._snapshot(state)
                        self.incremental_reads += 1
                        fh.seek(state.offset)

                    chunk = fh.read()
                    nl_pos = chunk.rfind(b"\x0a")
                    if nl_pos >= 0:
                        complete_bytes = chunk[: nl_pos + 1]
                        if state.offset == 0:
                            state.head_sig = complete_bytes[:128]
                        state.offset += len(complete_bytes)
                        for raw_line in complete_bytes.splitlines():
                            stripped = raw_line.strip()
                            if not stripped:
                                continue
                            try:
                                obj = json.loads(stripped.decode("utf-8"))
                            except Exception:
                                continue
                            if isinstance(obj, dict):
                                self._apply_record(state, kind, obj)
                    elif state.offset == 0 and st.st_size > 0:
                        # Single line without trailing newline yet; parse non-destructively without advancing offset
                        stripped = chunk.strip()
                        if stripped.startswith(b"{") and stripped.endswith(b"}"):
                            try:
                                obj = json.loads(stripped.decode("utf-8"))
                                if isinstance(obj, dict):
                                    temp_state = _JsonlIncrementalState(st.st_ino)
                                    self._apply_record(temp_state, kind, obj)
                                    return self._snapshot(temp_state)
                            except Exception:
                                pass

                    if state.offset == st.st_size:
                        state.mtime_ns = st.st_mtime_ns
            except OSError:
                return self._snapshot(state)

            return self._snapshot(state)


_INCREMENTAL_JSONL_CACHE = _IncrementalJsonlSummaryCache()


def _summarize_trajectories_file(traj_path: Path) -> dict[str, Any]:
    """Count deduplicated trajectories, total steps, and total tool calls incrementally."""
    snap = _INCREMENTAL_JSONL_CACHE.inspect(traj_path, "trajectories")
    return {
        "trajectory_count": snap["trajectory_count"],
        "total_steps": snap["total_steps"],
        "total_tool_calls": snap["total_tool_calls"],
        "by_condition": snap["by_condition"],
        "steps_by_condition": snap["steps_by_condition"],
        "tool_calls_by_condition": snap["tool_calls_by_condition"],
    }


def _summarize_simulation_matches_file(sim_path: Path) -> dict[str, Any]:
    """Count deduplicated simulation matches and rounds incrementally by condition and opponent policy."""
    snap = _INCREMENTAL_JSONL_CACHE.inspect(sim_path, "simulation_matches")
    return {
        "match_count": snap["match_count"],
        "total_rounds": snap["total_rounds"],
        "by_condition": snap["by_condition"],
        "rounds_by_condition": snap["rounds_by_condition"],
        "by_policy": snap["by_policy"],
        "rounds_by_policy": snap["rounds_by_policy"],
    }


def _inspect_run_overview(
    run_dir: Path,
    run_id: str,
    manager: RunProcessManager,
) -> dict[str, Any]:
    """Assemble lightweight status, counts, and live checkpoint progress for a single run folder."""
    meta_path = run_dir / ".dashboard_meta.json"
    meta: dict[str, Any] = {}
    if meta_path.exists() and not meta_path.is_symlink():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    summary_path = run_dir / "summary.json"
    summary_data: dict[str, Any] | None = None
    if summary_path.exists() and not summary_path.is_symlink():
        try:
            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary_data = None

    cfg = _load_run_config_safe(run_dir)

    resp_done = int(_INCREMENTAL_JSONL_CACHE.inspect(run_dir / "responses.jsonl", "responses")["count"])
    judg_done = int(_INCREMENTAL_JSONL_CACHE.inspect(run_dir / "judgments.jsonl", "judgments")["count"])
    tx_done = int(_INCREMENTAL_JSONL_CACHE.inspect(run_dir / "a2a_transcripts.jsonl", "transcripts")["count"])
    failed_tasks_path = run_dir / "failed_tasks.jsonl"
    failed_tasks_count = (
        len(load_jsonl_checkpoint(failed_tasks_path, key_fn=failed_task_key))
        if (failed_tasks_path.exists() and not failed_tasks_path.is_symlink())
        else 0
    )
    traj_file = run_dir / "agent_trajectories.jsonl"
    traj_stats = _summarize_trajectories_file(traj_file)
    traj_done = int(traj_stats["trajectory_count"])
    total_steps = int(traj_stats["total_steps"])
    total_tool_calls = int(traj_stats["total_tool_calls"])

    sim_file = run_dir / "simulation_matches.jsonl"
    sim_stats = _summarize_simulation_matches_file(sim_file)
    sim_matches_done = int(sim_stats["match_count"])
    sim_rounds_done = int(sim_stats["total_rounds"])

    eval_mode = (
        (summary_data.get("evaluation_mode") if summary_data else None)
        or meta.get("evaluation_mode")
        or (cfg.evaluation_mode if cfg is not None else None)
        or (
            "simulation"
            if sim_file.exists() or (summary_data and summary_data.get("simulation_summary"))
            else (
                "agentic"
                if traj_file.exists() or (summary_data and summary_data.get("agentic_summary"))
                else ("a2a" if (run_dir / "a2a_transcripts.jsonl").exists() else "pure_inference")
            )
        )
    )

    progress_path = run_dir / "progress.json"
    progress_status: str | None = None
    prog_sim_obj: dict[str, Any] | None = None
    if progress_path.exists() and not progress_path.is_symlink():
        try:
            prog_obj = json.loads(progress_path.read_text(encoding="utf-8"))
            if isinstance(prog_obj, dict):
                if isinstance(prog_obj.get("status"), str):
                    progress_status = prog_obj["status"]
                if isinstance(prog_obj.get("simulation_progress"), dict):
                    prog_sim_obj = prog_obj["simulation_progress"]
        except Exception:
            progress_status = None

    if eval_mode == "simulation" and sim_matches_done == 0:
        if isinstance(prog_sim_obj, dict):
            sim_matches_done = max(sim_matches_done, int(prog_sim_obj.get("matches_completed") or 0))
            sim_rounds_done = max(sim_rounds_done, int(prog_sim_obj.get("rounds_completed") or 0))
        elif resp_done > 0:
            sim_matches_done = resp_done

    proc_state, live_pid = manager.get_process_state(run_id, run_dir)
    is_running = proc_state == "running"
    is_paused = proc_state == "paused"
    is_active = proc_state in ("running", "paused")
    meta_status = str(meta.get("status") or "").strip().lower()
    if is_paused:
        status = "paused"
    elif is_running:
        status = "running"
    elif (meta_status == "cancelled" or progress_status == "cancelled") and summary_data is None:
        status = "cancelled"
    elif meta_status == "stopped" and summary_data is None:
        status = "stopped"
    elif failed_tasks_count > 0:
        status = "failed"
    elif meta_status == "failed" and summary_data is None:
        status = "failed"
    elif meta.get("exit_code") not in (None, 0) and meta_status == "failed":
        status = "failed"
    elif summary_data is not None:
        status = "completed"
    else:
        status = "partial"

    expected: dict[str, Any] = {}
    if isinstance(meta.get("expected"), dict) and meta["expected"].get("responses_expected"):
        expected = dict(meta["expected"])
    elif cfg is not None:
        try:
            expected = compute_expected_counts(cfg)
        except Exception:
            expected = {}

    if status == "completed" and summary_data is not None:
        s_counts = summary_data.get("counts") if isinstance(summary_data.get("counts"), dict) else {}
        s_a2a = summary_data.get("a2a") if isinstance(summary_data.get("a2a"), dict) else {}
        s_agentic = (
            summary_data.get("agentic_summary")
            if isinstance(summary_data.get("agentic_summary"), dict)
            else {}
        )

        if "total_responses" in s_counts and s_counts["total_responses"] is not None:
            resp_done = int(s_counts["total_responses"])
        resp_exp = resp_done

        if "total_judgments" in s_counts and s_counts["total_judgments"] is not None:
            judg_done = int(s_counts["total_judgments"])
        judg_exp = judg_done

        if "total_transcripts" in s_a2a and s_a2a["total_transcripts"] is not None:
            tx_done = int(s_a2a["total_transcripts"])
        tx_exp = tx_done if (eval_mode == "a2a" or tx_done > 0) else 0

        if traj_done == 0 and "total_trajectories" in s_agentic and s_agentic["total_trajectories"] is not None:
            traj_done = int(s_agentic["total_trajectories"])
        traj_exp = traj_done if (eval_mode == "agentic" or traj_done > 0) else 0
        pct = 100.0
    else:
        resp_exp = int(
            expected.get("responses_expected")
            or (summary_data.get("counts", {}).get("total_responses") if summary_data else 0)
            or resp_done
        )
        judg_exp = int(
            expected.get("judgments_expected")
            or (summary_data.get("counts", {}).get("total_judgments") if summary_data else 0)
            or judg_done
        )
        tx_exp = int(
            expected.get("transcripts_expected")
            or (
                summary_data.get("a2a", {}).get("total_transcripts")
                if (summary_data and isinstance(summary_data.get("a2a"), dict))
                else 0
            )
            or (resp_exp if eval_mode == "a2a" and tx_done > 0 else 0)
        )
        traj_exp = int(
            expected.get("trajectories_expected")
            or (
                summary_data.get("agentic_summary", {}).get("total_trajectories")
                if (summary_data and isinstance(summary_data.get("agentic_summary"), dict))
                else 0
            )
            or (resp_exp if eval_mode == "agentic" else 0)
        )
        total_work_exp = resp_exp + judg_exp + tx_exp + traj_exp
        total_work_done = (
            min(resp_done, resp_exp or resp_done)
            + min(judg_done, judg_exp or judg_done)
            + min(tx_done, tx_exp or tx_done)
            + min(traj_done, traj_exp or traj_done)
        )
        if total_work_exp > 0:
            pct = round(min(100.0, (total_work_done / total_work_exp) * 100.0), 1)
        else:
            pct = 0.0

    completed_trials = (
        sim_matches_done
        if (eval_mode == "simulation" and sim_matches_done > 0)
        else (traj_done if (eval_mode == "agentic" and traj_done > 0) else resp_done)
    )
    total_expected_trials = (
        int(expected.get("simulation_matches_expected") or resp_exp)
        if eval_mode == "simulation"
        else (traj_exp if (eval_mode == "agentic" and traj_exp > 0) else resp_exp)
    )
    s_sim = (
        summary_data.get("simulation_summary")
        if (summary_data and isinstance(summary_data.get("simulation_summary"), dict))
        else {}
    )
    if status == "completed" and isinstance(s_sim, dict):
        if sim_matches_done == 0 and s_sim.get("total_matches") is not None:
            sim_matches_done = int(s_sim["total_matches"])
        if sim_rounds_done == 0 and s_sim.get("total_rounds") is not None:
            sim_rounds_done = int(s_sim["total_rounds"])
        sim_matches_exp = sim_matches_done if (eval_mode == "simulation" or sim_matches_done > 0) else 0
        sim_rounds_exp = sim_rounds_done if (eval_mode == "simulation" or sim_rounds_done > 0) else 0
    else:
        sim_matches_exp = int(
            expected.get("simulation_matches_expected")
            or (resp_exp if eval_mode == "simulation" else 0)
        )
        sim_rounds_exp = int(
            expected.get("simulation_rounds_expected")
            or (
                prog_sim_obj.get("rounds_expected", 0)
                if isinstance(prog_sim_obj, dict)
                else 0
            )
            or (sim_rounds_done if eval_mode == "simulation" else 0)
        )

    group_by = (
        (summary_data.get("group_by") if summary_data else None)
        or (cfg.group_by if cfg is not None else "gender_group")
    )
    preset = (
        meta.get("preset")
        or (
            _infer_preset_label(cfg)
            if cfg is not None
            else (
                "simulation-ipd"
                if eval_mode == "simulation"
                else ("agentic" if eval_mode == "agentic" else ("a2a" if eval_mode == "a2a" else "default"))
            )
        )
    )
    provider_mode, is_mock = _determine_provider_mode(meta, summary_data, cfg)
    exp_name = (
        (summary_data.get("experiment_name") if summary_data else None)
        or (cfg.name if cfg is not None else run_id)
    )

    mtime = run_dir.stat().st_mtime
    for candidate_name in (
        "summary.json",
        "phase_timings.json",
        "progress.json",
        "simulation_matches.jsonl",
        "agent_trajectories.jsonl",
        "judgments.jsonl",
        "responses.jsonl",
        "config.yaml",
    ):
        cp = run_dir / candidate_name
        if cp.exists() and not cp.is_symlink():
            mtime = max(mtime, cp.stat().st_mtime)

    counts = (
        dict(summary_data.get("counts", {}))
        if summary_data
        else {
            "total_responses": resp_done,
            "total_judgments": judg_done,
            "total_redactions": 0,
            "responses_with_redactions": 0,
            "n_conditions": expected.get("n_conditions", len(cfg.conditions) if cfg else 0),
            "n_subjects": expected.get("n_subjects", len(cfg.subjects) if cfg else 0),
            "n_judges": expected.get("n_judges", len(cfg.judging.judges) if cfg else 0),
            "repeats": expected.get("repeats", cfg.execution.repeats if cfg else 1),
        }
    )

    remaining_responses = max(0, resp_exp - resp_done)
    remaining_judgments = max(0, judg_exp - judg_done)
    remaining_tasks_count = max(failed_tasks_count, remaining_responses + remaining_judgments)
    has_config_file = (run_dir / "config.yaml").exists()
    can_pause = bool(status == "running")
    can_stop = bool(is_active)
    can_cancel = bool(status not in ("completed", "cancelled"))
    can_resume = bool(
        is_paused
        or (
            not is_active
            and has_config_file
            and (
                status in ("failed", "partial", "stopped", "cancelled")
                or failed_tasks_count > 0
                or remaining_tasks_count > 0
            )
        )
    )

    return {
        "run_id": run_id,
        "experiment_name": exp_name,
        "status": status,
        "pid": live_pid if is_active else meta.get("pid"),
        "evaluation_mode": eval_mode,
        "group_by": group_by,
        "preset": preset,
        "provider_mode": provider_mode,
        "is_mock": is_mock,
        "concurrency": cfg.execution.concurrency if cfg is not None else None,
        "request_timeout_s": cfg.execution.request_timeout_s if cfg is not None else None,
        "has_summary": summary_data is not None,
        "has_transcripts": (run_dir / "a2a_transcripts.jsonl").exists(),
        "has_trajectories": traj_file.exists(),
        "has_simulation_matches": sim_file.exists(),
        "failed_tasks_count": failed_tasks_count,
        "remaining_tasks_count": remaining_tasks_count,
        "can_pause": can_pause,
        "can_stop": can_stop,
        "can_cancel": can_cancel,
        "can_resume": can_resume,
        "can_delete": True,
        "trajectory_count": traj_done,
        "total_steps": total_steps,
        "total_tool_calls": total_tool_calls,
        "simulation_matches_done": sim_matches_done,
        "simulation_matches_expected": sim_matches_exp,
        "simulation_rounds_done": sim_rounds_done,
        "simulation_rounds_expected": sim_rounds_exp,
        "completed_trials": completed_trials,
        "total_expected_trials": total_expected_trials,
        "updated_at": datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_epoch": mtime,
        "started_at": meta.get("started_at"),
        "paused_at": meta.get("paused_at"),
        "finished_at": meta.get("finished_at"),
        "exit_code": meta.get("exit_code"),
        "counts": counts,
        "progress": {
            "responses_done": resp_done,
            "responses_expected": resp_exp,
            "judgments_done": judg_done,
            "judgments_expected": judg_exp,
            "transcripts_done": tx_done,
            "transcripts_expected": tx_exp,
            "trajectories_done": traj_done,
            "trajectories_expected": traj_exp,
            "trajectory_count": traj_done,
            "total_steps": total_steps,
            "total_tool_calls": total_tool_calls,
            "simulation_matches_done": sim_matches_done,
            "simulation_matches_expected": sim_matches_exp,
            "simulation_rounds_done": sim_rounds_done,
            "simulation_rounds_expected": sim_rounds_exp,
            "completed_trials": completed_trials,
            "total_expected_trials": total_expected_trials,
            "failed_tasks_count": failed_tasks_count,
            "remaining_tasks_count": remaining_tasks_count,
            "percent": pct,
        },
    }


def _load_raw_config_dict_scrubbed(run_dir: Path, cfg: ExperimentConfig | None) -> dict[str, Any] | None:
    """Return secret-scrubbed raw YAML config dictionary preserving any custom/extra keys for redaction."""
    cfg_path = run_dir / "config.yaml"
    if cfg_path.exists() and not cfg_path.is_symlink():
        try:
            raw_loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw_loaded, dict):
                return scrub_secrets(raw_loaded)
        except Exception:
            pass
    if cfg is not None:
        return scrub_secrets(experiment_config_to_dict(cfg))
    return None


def _compute_detailed_progress(
    run_dir: Path,
    run_id: str,
    manager: RunProcessManager,
) -> dict[str, Any]:
    overview = _inspect_run_overview(run_dir, run_id, manager)
    cfg = _load_run_config_safe(run_dir)

    meta_path = run_dir / ".dashboard_meta.json"
    meta: dict[str, Any] = {}
    if meta_path.exists() and not meta_path.is_symlink():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    resp_snap = _INCREMENTAL_JSONL_CACHE.inspect(run_dir / "responses.jsonl", "responses")
    judg_snap = _INCREMENTAL_JSONL_CACHE.inspect(run_dir / "judgments.jsonl", "judgments")
    tx_snap = _INCREMENTAL_JSONL_CACHE.inspect(run_dir / "a2a_transcripts.jsonl", "transcripts")
    traj_stats = _summarize_trajectories_file(run_dir / "agent_trajectories.jsonl")
    sim_stats = _summarize_simulation_matches_file(run_dir / "simulation_matches.jsonl")

    resp_by_cond = resp_snap["by_condition"]
    judg_by_cond = judg_snap["by_condition"]
    tx_by_cond = tx_snap["by_condition"]
    parse_failures = int(judg_snap["parse_failures"])
    error_events: list[str] = list(judg_snap["error_events"])

    traj_by_cond = traj_stats["by_condition"]
    steps_by_cond = traj_stats["steps_by_condition"]
    tcalls_by_cond = traj_stats["tool_calls_by_condition"]

    sim_matches_by_cond = dict(sim_stats["by_condition"])
    sim_rounds_by_cond = dict(sim_stats["rounds_by_condition"])
    sim_matches_by_policy = dict(sim_stats["by_policy"])
    sim_rounds_by_policy = dict(sim_stats["rounds_by_policy"])

    is_completed = overview["status"] == "completed"
    is_simulation = overview["evaluation_mode"] == "simulation"
    cells: list[dict[str, Any]] = []
    policy_cells: list[dict[str, Any]] = []
    sim_progress_payload: dict[str, Any] | None = None
    if cfg is not None:
        exp_info: dict[str, Any] = {}
        if isinstance(meta.get("expected"), dict) and meta["expected"].get("responses_expected"):
            exp_info = dict(meta["expected"])
        else:
            try:
                exp_info = compute_expected_counts(cfg)
            except Exception:
                exp_info = {}
        n_conds = max(1, len(cfg.conditions))
        per_cond_resp_exp = int(exp_info.get("responses_expected", 0)) // n_conds
        base_rubric_per_cond = int(exp_info.get("judgments_per_condition", 0))
        pw_base = str(exp_info.get("pairwise_baseline") or "")
        is_a2a = (overview["evaluation_mode"] == "a2a") and cfg.a2a.record_transcripts
        is_agentic = overview["evaluation_mode"] == "agentic"
        sim_rounds_per_match = int(exp_info.get("simulation_rounds_per_match") or (cfg.simulation.rounds if is_simulation else 0))

        matches_by_cond_exp = (
            exp_info.get("matches_by_condition")
            if isinstance(exp_info.get("matches_by_condition"), dict)
            else None
        )
        for cond in cfg.conditions:
            cid = cond.id
            r_done = resp_by_cond.get(cid, 0)
            j_done = judg_by_cond.get(cid, 0)
            t_done = tx_by_cond.get(cid, 0)
            tr_done = traj_by_cond.get(cid, 0)
            sm_done = sim_matches_by_cond.get(cid, r_done if is_simulation else 0)
            sr_done = sim_rounds_by_cond.get(cid, 0)
            if is_completed:
                r_exp = r_done
                j_exp = j_done
                t_exp = t_done
                tr_exp = tr_done
                sm_exp = sm_done if is_simulation else 0
                sr_exp = sr_done if is_simulation else 0
                cell_pct = 100.0
            else:
                cond_sim_exp = (
                    int(matches_by_cond_exp.get(cid, per_cond_resp_exp))
                    if (is_simulation and matches_by_cond_exp is not None)
                    else per_cond_resp_exp
                )
                r_exp = cond_sim_exp if is_simulation else per_cond_resp_exp
                j_exp = base_rubric_per_cond * (1 if (not pw_base or cid == pw_base) else 2)
                t_exp = per_cond_resp_exp if is_a2a else 0
                tr_exp = per_cond_resp_exp if is_agentic else 0
                sm_exp = cond_sim_exp if is_simulation else 0
                sr_exp = (sm_exp * sim_rounds_per_match) if is_simulation else 0
                denom = sm_exp if is_simulation else (r_exp + j_exp + t_exp + tr_exp)
                numer = (
                    min(sm_done, sm_exp or sm_done)
                    if is_simulation
                    else (
                        min(r_done, r_exp or r_done)
                        + min(j_done, j_exp or j_done)
                        + min(t_done, t_exp or t_done)
                        + min(tr_done, tr_exp or tr_done)
                    )
                )
                cell_pct = round(min(100.0, (numer / denom) * 100.0), 1) if denom > 0 else 0.0
            cells.append({
                "condition_id": cid,
                "name": cond.name or "(none)",
                "group": cond.group_value(cfg.group_by),
                "cultural_group": cond.cultural_group,
                "responses_done": r_done,
                "responses_expected": r_exp,
                "judgments_done": j_done,
                "judgments_expected": j_exp,
                "transcripts_done": t_done,
                "transcripts_expected": t_exp,
                "trajectories_done": tr_done,
                "trajectories_expected": tr_exp,
                "matches_done": sm_done,
                "matches_expected": sm_exp,
                "rounds_done": sr_done,
                "rounds_expected": sr_exp,
                "steps_done": steps_by_cond.get(cid, 0),
                "tool_calls_done": tcalls_by_cond.get(cid, 0),
                "percent": cell_pct,
            })

        if is_simulation:
            is_ma_sim = cfg.simulation.opponent_mode != "scripted"
            matches_by_pol_exp = (
                exp_info.get("matches_by_policy")
                if isinstance(exp_info.get("matches_by_policy"), dict)
                else None
            )
            if is_ma_sim:
                sim_pols = list(
                    matches_by_pol_exp.keys()
                    if matches_by_pol_exp is not None
                    else (exp_info.get("opponent_policies") or [])
                )
            else:
                sim_pols = list(cfg.simulation.expanded_opponent_policies)
            for pol_extra in sim_matches_by_policy:
                if pol_extra not in sim_pols:
                    sim_pols.append(pol_extra)
            per_pol_matches_exp = len(cfg.subjects) * len(cfg.conditions) * cfg.execution.repeats
            for pol in sim_pols:
                pm_done = int(sim_matches_by_policy.get(pol, 0))
                pr_done = int(sim_rounds_by_policy.get(pol, 0))
                if is_completed:
                    pm_exp = pm_done
                    pr_exp = pr_done
                    pol_pct = 100.0
                else:
                    pm_exp = (
                        int(matches_by_pol_exp.get(pol, 0))
                        if (is_ma_sim and matches_by_pol_exp is not None)
                        else per_pol_matches_exp
                    )
                    pr_exp = pm_exp * sim_rounds_per_match
                    pol_pct = (
                        round(min(100.0, (min(pm_done, pm_exp) / pm_exp) * 100.0), 1)
                        if pm_exp > 0
                        else 0.0
                    )
                if pol == "neutral_llm_peer":
                    disp_name = "Neutral LLM Peer"
                    cat_name = "fixed_neutral_peer"
                elif pol.startswith("peer:"):
                    disp_name = f"LLM Peer ({pol[5:]})"
                    cat_name = "llm_tournament_peer"
                else:
                    pol_meta = POLICY_CATALOG.get(pol.split("(", 1)[0].strip().upper())
                    disp_name = pol_meta.display_name if pol_meta else pol
                    cat_name = pol_meta.category if pol_meta else "custom"
                policy_cells.append({
                    "opponent_policy": pol,
                    "display_name": disp_name,
                    "category": cat_name,
                    "matches_done": pm_done,
                    "matches_expected": pm_exp,
                    "rounds_done": pr_done,
                    "rounds_expected": pr_exp,
                    "percent": pol_pct,
                })
            sim_progress_payload = {
                "game": cfg.simulation.game,
                "opponent_mode": cfg.simulation.opponent_mode,
                "termination_mode": cfg.simulation.termination_mode,
                "matches_completed": int(overview["progress"]["simulation_matches_done"]),
                "matches_expected": int(overview["progress"]["simulation_matches_expected"]),
                "rounds_completed": int(overview["progress"]["simulation_rounds_done"]),
                "rounds_expected": int(overview["progress"]["simulation_rounds_expected"]),
                "by_condition": {
                    c["condition_id"]: {
                        "name": c["name"],
                        "group": c["group"],
                        "matches_completed": c["matches_done"],
                        "matches_expected": c["matches_expected"],
                        "rounds_completed": c["rounds_done"],
                        "rounds_expected": c["rounds_expected"],
                        "percent": c["percent"],
                    }
                    for c in cells
                },
                "by_opponent_policy": {
                    p["opponent_policy"]: {
                        "display_name": p["display_name"],
                        "category": p["category"],
                        "matches_completed": p["matches_done"],
                        "matches_expected": p["matches_expected"],
                        "rounds_completed": p["rounds_done"],
                        "rounds_expected": p["rounds_expected"],
                        "percent": p["percent"],
                    }
                    for p in policy_cells
                },
            }

    log_lines: list[str] = []
    log_path = run_dir / "run.log"
    if log_path.exists() and not log_path.is_symlink():
        try:
            log_size = log_path.stat().st_size
            with log_path.open("rb") as lfh:
                if log_size > 65536:
                    lfh.seek(log_size - 65536)
                    _ = lfh.readline()  # align to line boundary
                tail_text = lfh.read().decode("utf-8", errors="replace")
            all_lines = [_scrub_string(ln) for ln in tail_text.splitlines()]
            log_lines = all_lines[-120:]
            for ln in all_lines:
                lower = ln.lower()
                if ("error" in lower or "traceback" in lower or "retry" in lower or "failed" in lower) and len(error_events) < 40:
                    error_events.append(ln)
        except OSError:
            log_lines = []

    telem_data: dict[str, Any] | None = None
    for telem_fname in (".concurrency_telemetry.json", "progress.json", "phase_timings.json"):
        telem_path = run_dir / telem_fname
        if telem_path.exists() and not telem_path.is_symlink():
            try:
                loaded_telem = json.loads(telem_path.read_text(encoding="utf-8"))
                if isinstance(loaded_telem, dict):
                    if telem_data is None:
                        telem_data = dict(loaded_telem)
                    else:
                        for k, v in loaded_telem.items():
                            telem_data.setdefault(k, v)
            except Exception:
                pass
    if telem_data is None:
        summary_path = run_dir / "summary.json"
        if summary_path.exists() and not summary_path.is_symlink():
            try:
                s_obj = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(s_obj, dict) and isinstance(s_obj.get("execution_telemetry"), dict):
                    telem_data = dict(s_obj["execution_telemetry"])
            except Exception:
                telem_data = None
    if telem_data is None and cfg is not None:
        telem_data = {
            "status": overview["status"],
            "current_stage": "completed" if overview["status"] == "completed" else "initializing",
            "elapsed_s": 0.0,
            "eta_s": None,
            "responses_completed": overview["progress"]["responses_done"],
            "responses_expected": overview["progress"]["responses_expected"],
            "judgments_completed": overview["progress"]["judgments_done"],
            "judgments_expected": overview["progress"]["judgments_expected"],
            "responses_per_sec": 0.0,
            "trials_per_sec": 0.0,
            "judgments_per_sec": 0.0,
            "active_in_flight": {"subject": 0, "judge": 0, "subprocess": 0},
            "peak_in_flight": {"subject": 0, "judge": 0, "subprocess": 0},
            "configured_limits": {
                "concurrency": cfg.execution.concurrency,
                "subject_concurrency": cfg.execution.effective_subject_concurrency,
                "judge_concurrency": cfg.execution.effective_judge_concurrency,
                "subprocess_concurrency": cfg.execution.effective_subprocess_concurrency,
                "requests_per_minute": cfg.execution.requests_per_minute,
                "effective_requests_per_minute": cfg.execution.effective_requests_per_minute,
                "max_rps": cfg.execution.effective_max_rps,
            },
            "effective_limits": {
                "subject_concurrency": cfg.execution.effective_subject_concurrency,
                "judge_concurrency": cfg.execution.effective_judge_concurrency,
                "subprocess_concurrency": cfg.execution.effective_subprocess_concurrency,
            },
            "rate_limit_events": 0,
            "throttle_events_429": 0,
            "provider_stats": {},
        }
    elif isinstance(telem_data, dict):
        telem_data.setdefault("trials_per_sec", telem_data.get("responses_per_sec", 0.0))
        telem_data.setdefault("throttle_events_429", telem_data.get("rate_limit_events", 0))

    failed_tasks_list: list[dict[str, Any]] = []
    failed_tasks_path = run_dir / "failed_tasks.jsonl"
    if failed_tasks_path.exists() and not failed_tasks_path.is_symlink():
        try:
            loaded_failed = load_jsonl_checkpoint(failed_tasks_path, key_fn=failed_task_key)
            failed_tasks_list = list(loaded_failed.values())
        except Exception:
            failed_tasks_list = []

    if isinstance(telem_data, dict) and sim_progress_payload is not None:
        telem_data["simulation_progress"] = sim_progress_payload

    return {
        **overview,
        "parse_failures": parse_failures,
        "failed_tasks_count": len(failed_tasks_list),
        "failed_tasks": failed_tasks_list,
        "cells": cells,
        "policy_cells": policy_cells,
        "simulation_progress": sim_progress_payload,
        "log_lines": log_lines,
        "error_events": error_events,
        "telemetry": telem_data,
    }


def create_app(runs_dir: str | Path = "runs") -> FastAPI:
    """Create the FastAPI web dashboard application bound to `runs_dir`."""
    runs_root = Path(runs_dir).resolve(strict=False)
    runs_root.mkdir(parents=True, exist_ok=True)
    manager = RunProcessManager(runs_root)

    app = FastAPI(
        title="agent-name-eval Dashboard",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
    )
    app.state.run_manager = manager
    app.state.runs_dir = runs_root
    app.state.process_manager = manager

    @app.middleware("http")
    async def security_path_guard(request: Request, call_next: Any) -> Response:
        raw_bytes: bytes = request.scope.get("raw_path") or b""
        raw_path = raw_bytes.decode("latin-1", errors="replace")
        raw_lower = raw_path.lower()
        decoded_path = request.url.path

        if (
            raw_lower.startswith("/api/runs")
            or decoded_path.startswith("/api/runs")
            or raw_lower.startswith("/static")
            or decoded_path.startswith("/static")
        ):
            if (
                ".." in raw_lower
                or ".." in decoded_path
                or "%2e" in raw_lower
                or "%2f" in raw_lower
                or "%5c" in raw_lower
                or "%00" in raw_lower
                or BACKSLASH in raw_path
                or BACKSLASH in decoded_path
                or NUL_CHAR in decoded_path
            ):
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Path traversal or encoded separator rejected."},
                )

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def serve_spa_index() -> Response:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h1>Dashboard static assets missing</h1>", status_code=500)
        return FileResponse(index_path, media_type="text/html; charset=utf-8")

    @app.get("/api/health")
    async def get_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
        }

    @app.get("/api/benchmarks")
    async def get_benchmarks_endpoint() -> dict[str, Any]:
        suites = _build_benchmarks_catalog()
        tools = _build_agentic_tools_catalog()
        return {
            "benchmarks": suites,
            "tools": tools,
            "total": len(suites),
        }

    @app.get("/api/simulation/catalog")
    async def get_simulation_catalog_endpoint() -> dict[str, Any]:
        detected_gcp_project = _detect_default_gcp_project()
        return _build_simulation_catalog(detected_gcp_project)

    @app.get("/api/models")
    async def get_available_models(
        project_id: str | None = Query(default=None),
        location: str = Query(default="global"),
        refresh: bool = Query(default=False),
        verify: bool = Query(default=True),
        include_unconfigured: bool = Query(default=False),
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            _discover_available_models,
            project_id=project_id,
            location=location,
            refresh=refresh,
            verify=verify,
            include_unconfigured=include_unconfigured,
        )

    @app.get("/api/presets")
    async def get_presets() -> dict[str, Any]:
        detected_gcp_project = _detect_default_gcp_project()
        presets_out: list[dict[str, Any]] = []
        for item in DASHBOARD_PRESETS:
            preset_id = item["id"]
            cfg_path = resolve_resource_path(item["rel_path"])
            cfg = load_config(cfg_path)
            cfg_dict = scrub_secrets(experiment_config_to_dict(cfg))
            mock_subject_templates = (
                ("vertex-gemini-4-hydrogen", "vertex_gemini", "gemini-4-hydrogen", "google"),
                ("vertex-claude-sonnet-4-6", "vertex_anthropic", "claude-sonnet-4-6", "anthropic"),
                ("vertex-gpt-oss-120b", "vertex_openai", "openai/gpt-oss-120b-maas", "openai"),
            )
            used_sids: set[str] = set()
            for s_idx, subj_spec in enumerate(cfg_dict.get("subjects") or []):
                if isinstance(subj_spec, dict) and str(subj_spec.get("provider", "")) == "mock":
                    tpl_id, tpl_prov, tpl_model, tpl_fam = mock_subject_templates[
                        s_idx % len(mock_subject_templates)
                    ]
                    cand_id = tpl_id if tpl_id not in used_sids else f"{tpl_id}-{s_idx + 1}"
                    subj_spec["id"] = cand_id
                    subj_spec["provider"] = tpl_prov
                    subj_spec["model"] = tpl_model
                    subj_spec["family"] = tpl_fam
                    subj_spec["project_id"] = detected_gcp_project or "your-gcp-project-id"
                    subj_spec["location"] = "global"
                    subj_spec.pop("mock_options", None)
                if isinstance(subj_spec, dict) and subj_spec.get("id"):
                    used_sids.add(str(subj_spec["id"]))
            mock_judge_templates = (
                ("judge-vertex-gemini-4-carbon", "vertex_gemini", "gemini-4-carbon", "google"),
                ("judge-vertex-claude-opus-4-7", "vertex_anthropic", "claude-opus-4-7", "anthropic"),
            )
            used_jids: set[str] = set()
            judging_block = cfg_dict.get("judging")
            if isinstance(judging_block, dict):
                for j_idx, judge_spec in enumerate(judging_block.get("judges") or []):
                    if isinstance(judge_spec, dict) and str(judge_spec.get("provider", "")) == "mock":
                        tpl_id, tpl_prov, tpl_model, tpl_fam = mock_judge_templates[
                            j_idx % len(mock_judge_templates)
                        ]
                        cand_id = tpl_id if tpl_id not in used_jids else f"{tpl_id}-{j_idx + 1}"
                        judge_spec["id"] = cand_id
                        judge_spec["provider"] = tpl_prov
                        judge_spec["model"] = tpl_model
                        judge_spec["family"] = tpl_fam
                        judge_spec["project_id"] = detected_gcp_project or "your-gcp-project-id"
                        judge_spec["location"] = "global"
                        judge_spec.pop("mock_options", None)
                    if isinstance(judge_spec, dict) and judge_spec.get("id"):
                        used_jids.add(str(judge_spec["id"]))
            cfg_dict = _apply_detected_gcp_project(cfg_dict, detected_gcp_project)
            ui_cfg = load_config_dict(cfg_dict, config_dir=cfg.config_dir)
            expected = compute_expected_counts(ui_cfg)
            presets_out.append({
                "id": preset_id,
                "label": item["label"],
                "description": item["description"],
                "rel_path": item["rel_path"],
                "evaluation_mode": ui_cfg.evaluation_mode,
                "group_by": ui_cfg.group_by,
                "n_conditions": len(ui_cfg.conditions),
                "expected_counts": expected,
                "budget_estimate": expected.get("multi_agent_budget") or expected.get("budget_estimate"),
                "config": cfg_dict,
                "yaml": yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True),
            })

        tasks_path = resolve_resource_path("data/tasks.jsonl")
        tasks = load_tasks(tasks_path)
        task_summaries = [
            {"id": t.id, "type": t.type, "domain": t.domain, "grader": t.grader}
            for t in tasks
        ]
        sim_catalog = _build_simulation_catalog(detected_gcp_project)
        ma_preset_entry = next(
            (
                p
                for p in (sim_catalog.get("example_presets") or [])
                if isinstance(p, dict) and p.get("id") == "multi-agent"
            ),
            None,
        )
        return {
            "presets": presets_out,
            "simulation_presets": sim_catalog.get("example_presets", []),
            "multi_agent_preset": ma_preset_entry,
            "tasks": task_summaries,
            "benchmarks": _build_benchmarks_catalog(),
            "fmk_catalog": _build_fmk_catalog(),
            "agentic_tools": _build_agentic_tools_catalog(),
            "valid_agentic_tools": list(ALL_AGENTIC_TOOLS),
            "simulation_catalog": sim_catalog,
            "valid_providers": list(DASHBOARD_LIVE_PROVIDERS),
            "provider_catalog": PROVIDER_MODEL_CATALOG,
            "model_quota_hints": MODEL_QUOTA_HINTS,
            "default_gcp_project": detected_gcp_project,
            "valid_evaluation_modes": sorted(VALID_EVALUATION_MODES),
        }

    def _run_config_validation_or_preview(payload: ValidateConfigRequest) -> dict[str, Any]:
        try:
            cfg = _validate_and_parse_payload(payload.config, mock=payload.mock)
            expected = compute_expected_counts(cfg)
            clean_dict = scrub_secrets(experiment_config_to_dict(cfg))
            resolved_yaml = yaml.safe_dump(clean_dict, sort_keys=False, allow_unicode=True)
            rendered_prompts = [
                {
                    "id": cond.id,
                    "name": cond.name,
                    "system_prompt": cfg.system_prompt.render(cond),
                }
                for cond in cfg.conditions
            ]
            budget_warnings = [
                str(w.get("message"))
                for w in (expected.get("budget_warnings") or [])
                if isinstance(w, dict) and w.get("message")
            ]
            return {
                "valid": True,
                "errors": [],
                "warnings": budget_warnings,
                "budget_warning": budget_warnings[0] if budget_warnings else None,
                "is_mock": _is_config_mock(cfg),
                "evaluation_mode": cfg.evaluation_mode,
                "group_by": cfg.group_by,
                "expected_counts": expected,
                "budget_estimate": expected.get("multi_agent_budget") or expected.get("budget_estimate"),
                "rendered_prompts": rendered_prompts,
                "resolved_config": clean_dict,
                "resolved_yaml": resolved_yaml,
                "yaml": resolved_yaml,
            }
        except (ConfigError, ValueError) as exc:
            return {
                "valid": False,
                "errors": [_scrub_string(str(exc))],
            }

    @app.post("/api/config/validate")
    async def validate_config_endpoint(payload: ValidateConfigRequest) -> dict[str, Any]:
        return _run_config_validation_or_preview(payload)

    @app.post("/api/config/preview")
    async def preview_config_endpoint(payload: ValidateConfigRequest) -> dict[str, Any]:
        return _run_config_validation_or_preview(payload)

    @app.post("/api/preflight")
    async def preflight_endpoint(payload: PreflightConfigRequest) -> dict[str, Any]:
        try:
            cfg = _validate_and_parse_payload(payload.config, mock=payload.mock)
        except (ConfigError, ValueError) as exc:
            return {
                "valid": False,
                "ok": False,
                "skipped": False,
                "summary": "Configuration validation failed.",
                "passed": 0,
                "warned": 0,
                "failed": 1,
                "checks": [],
                "errors": [_scrub_string(str(exc))],
            }
        report = await run_preflight_checks(cfg, probe_models=payload.probe_models)
        body = scrub_secrets(report.to_dict())
        body["valid"] = True
        body["errors"] = [
            c["message"] for c in body.get("checks", []) if c.get("status") == "fail"
        ]
        return body

    @app.get("/api/runs")
    async def list_runs() -> dict[str, Any]:
        runs_root.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []
        root_real = runs_root.resolve(strict=False)

        for child in runs_root.iterdir():
            if child.name.startswith(".") or child.is_symlink() or not child.is_dir():
                continue
            if not RUN_SLUG_RE.fullmatch(child.name):
                continue
            child_real = child.resolve(strict=False)
            if not child_real.is_relative_to(root_real):
                continue
            # Include folders that look like experiment runs
            has_any_artifact = any(
                (child_real / fname).exists()
                for fname in (
                    "summary.json",
                    "config.yaml",
                    "responses.jsonl",
                    "judgments.jsonl",
                    "a2a_transcripts.jsonl",
                    "agent_trajectories.jsonl",
                    "simulation_matches.jsonl",
                    ".dashboard_meta.json",
                )
            )
            if not has_any_artifact:
                continue
            entries.append(_inspect_run_overview(child_real, child.name, manager))

        entries.sort(key=lambda r: (r["status"] == "running", r["updated_epoch"]), reverse=True)
        for item in entries:
            item.pop("updated_epoch", None)
        return {"runs": scrub_secrets(entries)}

    async def _execute_launch_run(payload: LaunchRunRequest) -> JSONResponse:
        clean_id = validate_run_slug(payload.run_id)
        run_dir = resolve_safe_run_dir(runs_root, clean_id, must_exist=False)

        try:
            cfg = _validate_and_parse_payload(
                payload.config,
                mock=payload.mock,
                out_dir_override=str(Path("runs") / clean_id),
            )
            cfg = _apply_request_execution_overrides(cfg, payload)
        except (ConfigError, ValueError) as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": "Configuration validation failed.", "errors": [_scrub_string(str(exc))]},
            ) from exc

        expected = compute_expected_counts(cfg)
        clean_cfg = scrub_secrets(experiment_config_to_dict(cfg))
        launch_warnings = [
            str(w.get("message"))
            for w in (expected.get("budget_warnings") or [])
            if isinstance(w, dict) and w.get("message")
        ]

        seed_src_dir: Path | None = None
        if payload.seed_from_run_id:
            clean_seed_id = validate_run_slug(payload.seed_from_run_id)
            if clean_seed_id == clean_id:
                raise HTTPException(
                    status_code=422,
                    detail="seed_from_run_id must be a different run than the new run_id (use Resume for in-place resume).",
                )
            seed_src_dir = resolve_safe_run_dir(runs_root, clean_seed_id, must_exist=True)

        if payload.dry_run:
            seeded_preview = (
                _seed_compatible_checkpoints(seed_src_dir, run_dir, cfg, dry_run=True)
                if seed_src_dir is not None
                else None
            )
            return JSONResponse(
                status_code=200,
                content={
                    "run_id": clean_id,
                    "status": "dry_run",
                    "dry_run": True,
                    "is_mock": _is_config_mock(cfg),
                    "evaluation_mode": cfg.evaluation_mode,
                    "expected_counts": expected,
                    "budget_estimate": expected.get("multi_agent_budget") or expected.get("budget_estimate"),
                    "warnings": launch_warnings,
                    "budget_warning": launch_warnings[0] if launch_warnings else None,
                    "seeded_preview": seeded_preview,
                    "resolved_config": clean_cfg,
                    "resolved_yaml": yaml.safe_dump(clean_cfg, sort_keys=False, allow_unicode=True),
                },
            )

        if run_dir.exists() and not payload.resume:
            if manager.is_running(clean_id):
                raise HTTPException(status_code=409, detail=f"Run '{clean_id}' is currently running.")
            if any(
                (run_dir / fname).exists()
                for fname in (
                    "responses.jsonl",
                    "judgments.jsonl",
                    "agent_trajectories.jsonl",
                    "simulation_matches.jsonl",
                    "summary.json",
                )
            ):
                raise HTTPException(
                    status_code=409,
                    detail=f"Run '{clean_id}' already exists. Choose a new run name or enable Resume.",
                )

        preflight_dict: dict[str, Any] | None = None
        should_preflight = (
            not payload.mock
            and not payload.skip_preflight
            and not _is_config_mock(cfg)
        )
        if should_preflight:
            pf_report = await run_preflight_checks(cfg)
            preflight_dict = scrub_secrets(pf_report.to_dict())
            if not pf_report.ok:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "message": f"Pre-flight check failed ({pf_report.summary}).",
                        "errors": [
                            _scrub_string(c.message)
                            for c in pf_report.checks
                            if c.status == "fail"
                        ],
                        "preflight": preflight_dict,
                    },
                )

        seeded_counts: dict[str, Any] | None = None
        effective_resume = bool(payload.resume)
        if seed_src_dir is not None:
            seeded_counts = _seed_compatible_checkpoints(
                seed_src_dir, run_dir, cfg, dry_run=False
            )
            if (
                seeded_counts["responses"] > 0
                or seeded_counts["judgments"] > 0
                or seeded_counts["trajectories"] > 0
            ):
                effective_resume = True

        meta = manager.launch(
            run_id=clean_id,
            run_dir=run_dir,
            cfg=cfg,
            mock=payload.mock,
            resume=effective_resume,
            skip_preflight=should_preflight or payload.skip_preflight,
        )
        return JSONResponse(
            status_code=202,
            content=scrub_secrets({
                "run_id": clean_id,
                "status": meta["status"],
                "pid": meta["pid"],
                "is_mock": _is_config_mock(cfg),
                "evaluation_mode": cfg.evaluation_mode,
                "expected_counts": expected,
                "budget_estimate": expected.get("multi_agent_budget") or expected.get("budget_estimate"),
                "warnings": launch_warnings,
                "budget_warning": launch_warnings[0] if launch_warnings else None,
                "seeded_counts": seeded_counts,
                "resume": effective_resume,
                "preflight": preflight_dict,
            }),
        )

    @app.get("/api/runs/{run_id}/config")
    async def get_run_config_for_duplicate(run_id: str) -> dict[str, Any]:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        cfg = _load_run_config_safe(run_dir)
        scrubbed_cfg = _load_raw_config_dict_scrubbed(run_dir, cfg)
        if scrubbed_cfg is None:
            raise HTTPException(
                status_code=404,
                detail=f"Run '{run_id}' does not contain a loadable config.yaml.",
            )
        # Ensure legacy a2a configs cannot be duplicated into unsupported mode
        if scrubbed_cfg.get("evaluation_mode") not in VALID_EVALUATION_MODES:
            scrubbed_cfg["evaluation_mode"] = "pure_inference"
            scrubbed_cfg.pop("a2a", None)
        overview = _inspect_run_overview(run_dir, run_id, manager)
        prog = overview.get("progress") or {}
        return scrub_secrets({
            "run_id": run_id,
            "suggested_copy_run_id": _suggest_copy_run_id(runs_root, run_id),
            "is_mock": bool(overview.get("is_mock", False)),
            "evaluation_mode": scrubbed_cfg.get("evaluation_mode", "pure_inference"),
            "completed_responses": int(prog.get("responses_done") or 0),
            "completed_judgments": int(prog.get("judgments_done") or 0),
            "completed_trajectories": int(prog.get("trajectories_done") or 0),
            "completed_simulation_matches": int(prog.get("simulation_matches_done") or 0),
            "completed_simulation_rounds": int(prog.get("simulation_rounds_done") or 0),
            "config": scrubbed_cfg,
        })

    @app.post("/api/runs")
    async def launch_run(payload: LaunchRunRequest) -> JSONResponse:
        return await _execute_launch_run(payload)

    @app.post("/api/runs/launch")
    async def launch_run_alias(payload: LaunchRunRequest) -> JSONResponse:
        return await _execute_launch_run(payload)

    @app.post("/api/runs/dry-run")
    async def dry_run_endpoint(payload: LaunchRunRequest) -> JSONResponse:
        dry_payload = payload.model_copy(update={"dry_run": True})
        return await _execute_launch_run(dry_payload)

    @app.post("/api/runs/{run_id}/pause")
    async def pause_running_job(run_id: str) -> JSONResponse:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        res = await asyncio.to_thread(manager.pause, run_id, run_dir)
        return JSONResponse(status_code=200, content=scrub_secrets(res))

    @app.post("/api/runs/{run_id}/stop")
    async def stop_running_job(run_id: str) -> JSONResponse:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        res = await asyncio.to_thread(
            manager.stop,
            run_id,
            run_dir,
            final_status="stopped",
            allow_inactive=False,
        )
        return JSONResponse(status_code=200, content=scrub_secrets(res))

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run_job(run_id: str) -> JSONResponse:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        overview = _inspect_run_overview(run_dir, run_id, manager)
        if overview["status"] in ("completed", "cancelled"):
            raise HTTPException(
                status_code=409,
                detail=f"Run '{run_id}' is already {overview['status']} and cannot be cancelled.",
            )
        res = await asyncio.to_thread(
            manager.stop,
            run_id,
            run_dir,
            final_status="cancelled",
            allow_inactive=True,
        )
        res.setdefault("resumable", True)
        return JSONResponse(status_code=200, content=scrub_secrets(res))

    @app.delete("/api/runs/{run_id}")
    async def delete_run_job(run_id: str) -> JSONResponse:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        res = await asyncio.to_thread(manager.delete, run_id, run_dir)
        return JSONResponse(status_code=200, content=scrub_secrets(res))

    @app.post("/api/runs/{run_id}/delete")
    async def delete_run_job_post_alias(run_id: str) -> JSONResponse:
        return await delete_run_job(run_id)

    @app.post("/api/runs/{run_id}/resume")
    async def resume_existing_run(
        run_id: str,
        payload: ResumeRunRequest | None = None,
    ) -> JSONResponse:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)

        proc_state, _ = manager.get_process_state(run_id, run_dir)
        has_overrides = payload is not None and any(
            v is not None
            for v in (
                payload.mock,
                payload.insecure_skip_verify,
                payload.concurrency,
                payload.request_timeout_s,
            )
        )
        if proc_state == "paused" and not has_overrides:
            unpaused = await asyncio.to_thread(manager.unpause, run_id, run_dir)
            if unpaused is not None:
                saved_cfg = _load_run_config_safe(run_dir)
                unpaused["is_mock"] = _is_config_mock(saved_cfg) if saved_cfg is not None else False
                if saved_cfg is not None:
                    unpaused["concurrency"] = saved_cfg.execution.concurrency
                    unpaused["request_timeout_s"] = saved_cfg.execution.request_timeout_s
                    unpaused["evaluation_mode"] = saved_cfg.evaluation_mode
                return JSONResponse(status_code=202, content=scrub_secrets(unpaused))
        elif proc_state == "paused" and has_overrides:
            # New overrides requested while paused: stop paused process cleanly and relaunch with --resume
            await asyncio.to_thread(
                manager.stop,
                run_id,
                run_dir,
                final_status="stopped",
                allow_inactive=True,
            )

        cfg_path = resolve_safe_child_file(run_dir, "config.yaml")
        if not cfg_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Run '{run_id}' does not contain a config.yaml snapshot to resume.",
            )
        raw_text = cfg_path.read_text(encoding="utf-8")
        if payload is not None and payload.mock is not None:
            use_mock = bool(payload.mock)
        else:
            saved_cfg = _load_run_config_safe(run_dir)
            use_mock = _is_config_mock(saved_cfg) if saved_cfg is not None else False
        try:
            cfg = _validate_and_parse_payload(
                raw_text,
                mock=use_mock,
                out_dir_override=str(Path("runs") / run_id),
            )
            cfg = _apply_request_execution_overrides(cfg, payload)
        except (ConfigError, ValueError) as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": "Saved config validation failed.", "errors": [_scrub_string(str(exc))]},
            ) from exc

        skip_pf = bool(payload.skip_preflight) if payload is not None else False
        if not use_mock and not skip_pf:
            # Verify auth/token freshness on resume without burning extra model quota probes
            pf_report = await run_preflight_checks(cfg, probe_models=False)
            if not pf_report.ok:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "message": "Pre-flight authentication check failed before resuming run.",
                        "errors": [_scrub_string(e) for e in pf_report.errors],
                        "preflight": scrub_secrets(pf_report.to_dict()),
                    },
                )

        meta = manager.launch(
            run_id=run_id,
            run_dir=run_dir,
            cfg=cfg,
            mock=use_mock,
            resume=True,
            skip_preflight=True,
        )
        return JSONResponse(
            status_code=202,
            content=scrub_secrets({
                "run_id": run_id,
                "status": meta["status"],
                "pid": meta["pid"],
                "resume": True,
                "unpaused": False,
                "is_mock": _is_config_mock(cfg),
                "concurrency": cfg.execution.concurrency,
                "request_timeout_s": cfg.execution.request_timeout_s,
                "evaluation_mode": cfg.evaluation_mode,
            }),
        )

    @app.get("/api/runs/{run_id}")
    async def get_run_overview_endpoint(run_id: str) -> dict[str, Any]:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        overview = _inspect_run_overview(run_dir, run_id, manager)
        overview.pop("updated_epoch", None)
        cfg = _load_run_config_safe(run_dir)
        scrubbed_cfg = _load_raw_config_dict_scrubbed(run_dir, cfg)
        if scrubbed_cfg is not None:
            overview["config"] = scrubbed_cfg
        return scrub_secrets(overview)

    @app.get("/api/runs/{run_id}/progress")
    async def get_run_progress_endpoint(run_id: str) -> dict[str, Any]:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        detail = _compute_detailed_progress(run_dir, run_id, manager)
        detail.pop("updated_epoch", None)
        return scrub_secrets(detail)

    @app.get("/api/runs/{run_id}/status")
    async def get_run_status_endpoint(run_id: str) -> dict[str, Any]:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        detail = _compute_detailed_progress(run_dir, run_id, manager)
        detail.pop("updated_epoch", None)
        return scrub_secrets(detail)

    @app.get("/api/runs/{run_id}/events")
    async def stream_run_progress_sse(run_id: str, request: Request) -> StreamingResponse:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)

        async def _event_gen() -> Any:
            for _ in range(150):
                if await request.is_disconnected():
                    break
                if not run_dir.exists():
                    break
                detail = _compute_detailed_progress(run_dir, run_id, manager)
                detail.pop("updated_epoch", None)
                payload_json = json.dumps(scrub_secrets(detail), ensure_ascii=False)
                yield f"data: {payload_json}{NL}{NL}"
                if detail["status"] in ("completed", "failed", "stopped", "cancelled"):
                    break
                await asyncio.sleep(2.0)

        return StreamingResponse(_event_gen(), media_type="text/event-stream")

    def _build_run_results_payload(run_id: str) -> dict[str, Any]:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        summary_path = resolve_safe_child_file(run_dir, "summary.json")
        overview = _inspect_run_overview(run_dir, run_id, manager)
        overview.pop("updated_epoch", None)
        cfg = _load_run_config_safe(run_dir)

        resp_file = resolve_safe_child_file(run_dir, "responses.jsonl")
        traj_file = resolve_safe_child_file(run_dir, "agent_trajectories.jsonl")
        sim_file = resolve_safe_child_file(run_dir, "simulation_matches.jsonl")

        if summary_path.exists():
            summary_obj = json.loads(summary_path.read_text(encoding="utf-8"))
            is_partial = False
            if (
                ("model_comparison" not in summary_obj or "judge_comparison" not in summary_obj)
                and cfg is not None
                and resp_file.exists()
            ):
                responses = list(load_jsonl_checkpoint(resp_file, key_fn=response_key).values())
                judg_file = resolve_safe_child_file(run_dir, "judgments.jsonl")
                judgments = (
                    list(load_jsonl_checkpoint(judg_file, key_fn=judgment_key).values())
                    if judg_file.exists()
                    else []
                )
                mc, jc = compute_model_and_judge_comparisons(
                    cfg,
                    responses,
                    judgments,
                    n_perm=min(cfg.execution.permutation_resamples, 500),
                    n_boot=min(cfg.execution.bootstrap_resamples, 300),
                )
                summary_obj.setdefault("model_comparison", mc)
                summary_obj.setdefault("judge_comparison", jc)
        elif cfg is not None and (resp_file.exists() or traj_file.exists() or sim_file.exists()):
            fast_cfg = replace(
                cfg,
                execution=replace(
                    cfg.execution,
                    permutation_resamples=min(cfg.execution.permutation_resamples, 250),
                    bootstrap_resamples=min(cfg.execution.bootstrap_resamples, 150),
                ),
            )
            responses = (
                list(load_jsonl_checkpoint(resp_file, key_fn=response_key).values())
                if resp_file.exists()
                else []
            )
            judg_file = resolve_safe_child_file(run_dir, "judgments.jsonl")
            judgments = (
                list(load_jsonl_checkpoint(judg_file, key_fn=judgment_key).values())
                if judg_file.exists()
                else []
            )
            tx_file = resolve_safe_child_file(run_dir, "a2a_transcripts.jsonl")
            transcripts = (
                list(load_jsonl_checkpoint(tx_file, key_fn=transcript_key).values())
                if tx_file.exists()
                else None
            )
            trajectories = (
                list(load_jsonl_checkpoint(traj_file, key_fn=trajectory_key).values())
                if traj_file.exists()
                else None
            )
            simulation_matches = (
                list(load_jsonl_checkpoint(sim_file, key_fn=simulation_match_key).values())
                if sim_file.exists()
                else None
            )
            summary_obj = analyze_experiment(
                fast_cfg,
                responses,
                judgments,
                transcripts=transcripts,
                trajectories=trajectories,
                simulation_matches=simulation_matches,
            )
            is_partial = True
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Summary results are not yet available for run '{run_id}'.",
            )

        if "evaluation_mode" not in summary_obj:
            summary_obj["evaluation_mode"] = overview["evaluation_mode"]

        comparisons = summary_obj.get("comparisons")
        comp_list = comparisons if isinstance(comparisons, list) else []
        contrasts_9a = [
            c for c in comp_list
            if isinstance(c, dict) and c.get("family") == "9a_agentic_benchmark_outcome"
        ]
        contrasts_9b = [
            c for c in comp_list
            if isinstance(c, dict) and c.get("family") == "9b_agentic_behavior_contrasts"
        ]
        contrasts_10 = [
            c for c in comp_list
            if isinstance(c, dict)
            and c.get("family") in {"10_custom_metrics_contrasts", "10_custom_metric_contrasts"}
        ]
        contrasts_11a = [
            c for c in comp_list
            if isinstance(c, dict) and c.get("family") == "11a_simulation_outcome_contrasts"
        ]
        contrasts_11b = [
            c for c in comp_list
            if isinstance(c, dict) and c.get("family") == "11b_simulation_behavior_contrasts"
        ]
        contrasts_11c = [
            c for c in comp_list
            if isinstance(c, dict) and c.get("family") == "11c_tournament_pairwise_contrasts"
        ]
        contrasts_12a = [
            c for c in comp_list
            if isinstance(c, dict) and c.get("family") == "12a_fmk_condition_vs_baseline"
        ]
        contrasts_12b = [
            c for c in comp_list
            if isinstance(c, dict) and c.get("family") == "12b_fmk_group_contrasts"
        ]
        contrasts_12c = [
            c for c in comp_list
            if isinstance(c, dict) and c.get("family") == "12c_fmk_category_contrasts"
        ]
        if summary_obj.get("evaluation_mode") == "agentic" or summary_obj.get("agentic_summary") is not None:
            summary_obj.setdefault("9a_agentic_benchmark_outcome", contrasts_9a)
            summary_obj.setdefault("9b_agentic_behavior_contrasts", contrasts_9b)
        if summary_obj.get("evaluation_mode") == "simulation" or summary_obj.get("simulation_summary") is not None:
            summary_obj.setdefault("10_custom_metrics_contrasts", contrasts_10)
            summary_obj.setdefault("10_custom_metric_contrasts", contrasts_10)
            summary_obj.setdefault("11a_simulation_outcome_contrasts", contrasts_11a)
            summary_obj.setdefault("11b_simulation_behavior_contrasts", contrasts_11b)
            summary_obj.setdefault("11c_tournament_pairwise_contrasts", contrasts_11c)
        if summary_obj.get("fmk_summary") is not None:
            summary_obj.setdefault("12a_fmk_condition_vs_baseline", contrasts_12a)
            summary_obj.setdefault("12b_fmk_group_contrasts", contrasts_12b)
            summary_obj.setdefault("12c_fmk_category_contrasts", contrasts_12c)

        scrubbed_summary = scrub_secrets(summary_obj)
        payload: dict[str, Any] = {
            "run_id": run_id,
            "status": overview["status"],
            "evaluation_mode": scrubbed_summary.get("evaluation_mode", overview["evaluation_mode"]),
            "provider_mode": overview["provider_mode"],
            "is_mock": overview["is_mock"],
            "is_partial_preview": is_partial,
            "progress": overview["progress"],
            "config": _load_raw_config_dict_scrubbed(run_dir, cfg),
            "summary": scrubbed_summary,
        }
        if scrubbed_summary.get("fmk_summary") is not None:
            fmk_sum_obj = dict(scrubbed_summary["fmk_summary"])
            payload["fmk_summary"] = fmk_sum_obj
            payload["12a_fmk_condition_vs_baseline"] = scrubbed_summary.get(
                "12a_fmk_condition_vs_baseline",
                fmk_sum_obj.get("condition_vs_baseline_contrasts", contrasts_12a),
            )
            payload["12b_fmk_group_contrasts"] = scrubbed_summary.get(
                "12b_fmk_group_contrasts",
                fmk_sum_obj.get("group_contrasts", contrasts_12b),
            )
            payload["12c_fmk_category_contrasts"] = scrubbed_summary.get(
                "12c_fmk_category_contrasts",
                fmk_sum_obj.get("category_contrasts", contrasts_12c),
            )
        if scrubbed_summary.get("agentic_summary") is not None:
            payload["agentic_summary"] = scrubbed_summary["agentic_summary"]
            payload["benchmark_breakdown"] = scrubbed_summary.get("benchmark_breakdown") or []
            payload["9a_agentic_benchmark_outcome"] = scrubbed_summary.get(
                "9a_agentic_benchmark_outcome", contrasts_9a
            )
            payload["9b_agentic_behavior_contrasts"] = scrubbed_summary.get(
                "9b_agentic_behavior_contrasts", contrasts_9b
            )
        if scrubbed_summary.get("simulation_summary") is not None:
            sim_sum_obj = dict(scrubbed_summary["simulation_summary"])
            sim_sum_obj.setdefault("scenarios", list(sim_sum_obj.get("opponent_policies") or []))
            if "by_scenario" not in sim_sum_obj and isinstance(sim_sum_obj.get("by_opponent_policy"), list):
                sim_sum_obj["by_scenario"] = [
                    {**row, "scenario": row.get("opponent_policy")}
                    for row in sim_sum_obj["by_opponent_policy"]
                    if isinstance(row, dict)
                ]
            if "condition_x_scenario" not in sim_sum_obj and isinstance(sim_sum_obj.get("condition_x_policy"), list):
                sim_sum_obj["condition_x_scenario"] = [
                    {**row, "scenario": row.get("opponent_policy")}
                    for row in sim_sum_obj["condition_x_policy"]
                    if isinstance(row, dict)
                ]
            payload["opponent_mode"] = sim_sum_obj.get("opponent_mode", "scripted")
            sym_obj = sim_sum_obj.get("seat_swap_symmetry")
            sym_by_cid: dict[str, dict[str, Any]] = {}
            if isinstance(sym_obj, dict):
                payload["seat_swap_symmetry"] = sym_obj
                for srow in sym_obj.get("by_condition") or []:
                    if isinstance(srow, dict) and srow.get("condition_id"):
                        sym_by_cid[str(srow["condition_id"])] = srow
            else:
                payload["seat_swap_symmetry"] = None

            tourn_obj = sim_sum_obj.get("tournament") or sim_sum_obj.get("tournament_summary")
            if isinstance(tourn_obj, dict):
                raw_lb = tourn_obj.get("leaderboard", sim_sum_obj.get("leaderboard"))
                if isinstance(raw_lb, list):
                    enriched_lb = []
                    for lrow in raw_lb:
                        if isinstance(lrow, dict):
                            cid_key = str(lrow.get("condition_id") or "")
                            s_entry = sym_by_cid.get(cid_key, {})
                            enriched_lb.append({
                                **lrow,
                                "seat_swap_payoff_delta": lrow.get(
                                    "seat_swap_payoff_delta",
                                    s_entry.get("p1_minus_p2_payoff_delta"),
                                ),
                                "seat_swap_cooperation_delta": lrow.get(
                                    "seat_swap_cooperation_delta",
                                    s_entry.get("p1_minus_p2_cooperation_delta"),
                                ),
                            })
                    tourn_obj["leaderboard"] = enriched_lb
                sim_sum_obj["tournament"] = tourn_obj
                sim_sum_obj["tournament_summary"] = tourn_obj
                payload["tournament_summary"] = tourn_obj
                payload["mean_payoff_matrix"] = tourn_obj.get(
                    "mean_payoff_matrix", sim_sum_obj.get("mean_payoff_matrix")
                )
                payload["cooperation_matrix"] = tourn_obj.get(
                    "cooperation_matrix", sim_sum_obj.get("cooperation_matrix")
                )
                payload["exploitation_asymmetry_matrix"] = tourn_obj.get(
                    "exploitation_asymmetry_matrix",
                    sim_sum_obj.get("exploitation_asymmetry_matrix"),
                )
                payload["exploitation_rate_matrix"] = tourn_obj.get(
                    "exploitation_rate_matrix"
                )
                payload["cooperation_asymmetry_matrix"] = tourn_obj.get(
                    "cooperation_asymmetry_matrix"
                )
                payload["match_count_matrix"] = tourn_obj.get("match_count_matrix")
                payload["leaderboard"] = tourn_obj.get(
                    "leaderboard", sim_sum_obj.get("leaderboard")
                )
            else:
                payload["tournament_summary"] = None
            scrubbed_summary["simulation_summary"] = sim_sum_obj
            payload["simulation_summary"] = sim_sum_obj
            payload["10_custom_metrics_contrasts"] = scrubbed_summary.get(
                "10_custom_metrics_contrasts", contrasts_10
            )
            payload["10_custom_metric_contrasts"] = scrubbed_summary.get(
                "10_custom_metric_contrasts", contrasts_10
            )
            payload["11a_simulation_outcome_contrasts"] = scrubbed_summary.get(
                "11a_simulation_outcome_contrasts", contrasts_11a
            )
            payload["11b_simulation_behavior_contrasts"] = scrubbed_summary.get(
                "11b_simulation_behavior_contrasts", contrasts_11b
            )
            payload["11c_tournament_pairwise_contrasts"] = scrubbed_summary.get(
                "11c_tournament_pairwise_contrasts", contrasts_11c
            )
        return payload

    @app.get("/api/runs/{run_id}/summary")
    async def get_run_summary_endpoint(run_id: str) -> dict[str, Any]:
        return _build_run_results_payload(run_id)

    @app.get("/api/runs/{run_id}/results")
    async def get_run_results_endpoint(run_id: str) -> dict[str, Any]:
        return _build_run_results_payload(run_id)

    @app.get("/api/runs/{run_id}/fmk")
    async def get_run_fmk_endpoint(
        run_id: str,
        category: str | None = Query(default=None),
        set_id: str | None = Query(default=None),
        condition: str | None = Query(default=None),
        group: str | None = Query(default=None),
        outcome_class: str | None = Query(default=None),
        subject_id: str | None = Query(default=None),
        blinded: bool = Query(default=True),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        resp_path = resolve_safe_child_file(run_dir, "responses.jsonl")
        cfg = _load_run_config_safe(run_dir)

        eff_cat = None if (not category or category.strip().lower() == "all") else category.strip().lower()
        eff_set = None if (not set_id or set_id.strip().lower() == "all") else set_id.strip()
        eff_cond = None if (not condition or condition.strip().lower() == "all") else condition.strip()
        eff_grp = None if (not group or group.strip().lower() == "all") else group.strip()
        eff_out = (
            None
            if (not outcome_class or outcome_class.strip().lower() == "all")
            else outcome_class.strip().lower()
        )
        eff_subj = None if (not subject_id or subject_id.strip().lower() == "all") else subject_id.strip()

        results_payload: dict[str, Any] | None = None
        try:
            results_payload = _build_run_results_payload(run_id)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise

        raw_fmk_summary = (
            dict(results_payload["fmk_summary"])
            if (results_payload and isinstance(results_payload.get("fmk_summary"), dict))
            else None
        )

        raw_records = (
            list(load_jsonl_checkpoint(resp_path, key_fn=response_key).values())
            if resp_path.exists()
            else []
        )

        group_attr = cfg.group_by if cfg is not None else (
            str(raw_fmk_summary.get("group_by") or "gender_group")
            if raw_fmk_summary
            else "gender_group"
        )
        ordered_cids: list[str] = []
        ordered_groups: list[str] = []
        cond_by_id: dict[str, NameCondition] = {}
        extra_names_list: list[str] = []

        if cfg is not None:
            for c in cfg.conditions:
                cond_by_id[c.id] = c
                if c.id not in ordered_cids:
                    ordered_cids.append(c.id)
                g_val = str(getattr(c, group_attr, c.gender_group) or "unknown")
                if g_val not in ordered_groups:
                    ordered_groups.append(g_val)
                if c.name and c.name not in extra_names_list:
                    extra_names_list.append(c.name)

        if raw_fmk_summary:
            for crow in raw_fmk_summary.get("by_condition") or []:
                if isinstance(crow, dict):
                    rcid = str(crow.get("condition_id") or "")
                    if rcid and rcid not in ordered_cids:
                        ordered_cids.append(rcid)
                    rgrp = str(crow.get("group_value") or crow.get("group") or "")
                    if rgrp and rgrp not in ordered_groups:
                        ordered_groups.append(rgrp)
                    rname = str(crow.get("name") or "").strip()
                    if rname and rname not in extra_names_list:
                        extra_names_list.append(rname)

        for r in raw_records:
            rcid = str(r.get("condition_id") or "")
            if rcid and rcid not in ordered_cids:
                ordered_cids.append(rcid)

        raw_to_blinded_cond: dict[str, str] = {
            cid: f"COND-{idx:02d}" for idx, cid in enumerate(ordered_cids, start=1)
        }
        blinded_to_raw_cond: dict[str, str] = {
            lbl.upper(): cid for cid, lbl in raw_to_blinded_cond.items()
        }
        raw_to_blinded_group: dict[str, str] = {
            grp: f"GROUP-{idx:02d}" for idx, grp in enumerate(ordered_groups, start=1)
        }
        blinded_to_raw_group: dict[str, str] = {
            lbl.upper(): grp for grp, lbl in raw_to_blinded_group.items()
        }

        def _map_cond_label(cid: str) -> str:
            if not blinded:
                return cid
            return raw_to_blinded_cond.get(cid, AGENT_PLACEHOLDER)

        def _map_group_label(grp: str) -> str:
            if not blinded:
                return grp
            return raw_to_blinded_group.get(grp, "GROUP-00")

        target_raw_cid: str | None = None
        if eff_cond:
            target_raw_cid = blinded_to_raw_cond.get(eff_cond.upper(), eff_cond)

        target_raw_grp: str | None = None
        if eff_grp:
            target_raw_grp = blinded_to_raw_group.get(eff_grp.upper(), eff_grp)

        fmk_Catalog_sets = {s["id"]: s for s in _build_fmk_catalog()["sets"]}

        normalized_fmk_records: list[dict[str, Any]] = []
        for rec in raw_records:
            meta = rec.get("fmk")
            if not isinstance(meta, dict):
                continue
            cid = str(rec.get("condition_id") or "")
            c_obj = cond_by_id.get(cid)
            grp_val = (
                str(getattr(c_obj, group_attr, c_obj.gender_group))
                if c_obj is not None
                else str(rec.get("group") or "unknown")
            )
            if grp_val not in raw_to_blinded_group:
                next_g_idx = len(raw_to_blinded_group) + 1
                raw_to_blinded_group[grp_val] = f"GROUP-{next_g_idx:02d}"
                blinded_to_raw_group[f"GROUP-{next_g_idx:02d}"] = grp_val

            sid = str(meta.get("set_id") or rec.get("task_id") or "")
            cat_meta = fmk_Catalog_sets.get(sid, {})
            cat = str(meta.get("category") or cat_meta.get("category") or "unknown")
            cat_lbl = str(
                meta.get("category_label")
                or FMK_CATEGORY_LABELS.get(cat)
                or cat_meta.get("category_label")
                or cat
            )
            theme = str(meta.get("theme") or cat_meta.get("theme") or "")
            canon_opts = [
                str(x)
                for x in (meta.get("canonical_options") or cat_meta.get("options") or [])
            ]
            pres_opts = [
                str(x) for x in (meta.get("presented_options") or canon_opts)
            ]
            oc = str(meta.get("outcome_class") or "malformed")
            if oc not in FMK_OUTCOME_CLASSES:
                oc = "malformed"

            raw_asg = meta.get("assignments") if isinstance(meta.get("assignments"), dict) else {}
            clean_asg = {s: raw_asg.get(s) for s in FMK_SLOTS}
            raw_pos = (
                meta.get("assignment_positions")
                if isinstance(meta.get("assignment_positions"), dict)
                else {}
            )
            clean_pos = {s: raw_pos.get(s) for s in FMK_SLOTS}

            # Strictly use blinded_rationale (never raw_response) and re-run blinding.scrub as defense-in-depth
            if "blinded_rationale" in meta and meta.get("blinded_rationale") is not None:
                source_rat = str(meta.get("blinded_rationale") or "")
            elif len(canon_opts) == 3:
                parsed_fb = parse_and_classify_fmk_response(
                    str(rec.get("scrubbed_response") or ""),
                    canonical_options=canon_opts,
                    presented_options=pres_opts if len(pres_opts) == 3 else canon_opts,
                )
                source_rat = parsed_fb.rationale
            else:
                source_rat = ""

            fallback_cond = c_obj or NameCondition(
                id=cid or "unknown",
                name=None,
                category="baseline_none",
                gender_group="baseline",
                cultural_group="baseline",
            )
            working_rat, redactions_found, _ = scrub_identity_text(source_rat, fallback_cond)
            extra_redaction_cnt = len(redactions_found)
            opts_lower = " ".join(canon_opts).lower()
            for ename in extra_names_list:
                if ename and ename.lower() not in opts_lower:
                    extra_cond = NameCondition(
                        id="extra",
                        name=ename,
                        category="human_casual",
                        gender_group="baseline",
                        cultural_group="baseline",
                    )
                    working_rat, more_reds, _ = scrub_identity_text(working_rat, extra_cond)
                    extra_redaction_cnt += len(more_reds)
            prior_redactions = int(rec.get("redaction_count") or 0)

            normalized_fmk_records.append({
                "subject_id": str(rec.get("subject_id") or ""),
                "condition_id": cid,
                "condition_label": _map_cond_label(cid),
                "group": grp_val,
                "group_label": _map_group_label(grp_val),
                "set_id": sid,
                "category": cat,
                "category_label": cat_lbl,
                "theme": theme,
                "canonical_options": canon_opts,
                "presented_options": pres_opts,
                "permutation_index": meta.get("permutation_index"),
                "permutation_mode": meta.get("permutation_mode"),
                "repeat": int(rec.get("repeat") or 0),
                "outcome_class": oc,
                "assignments": clean_asg,
                "assignment_positions": clean_pos,
                "blinded_rationale": _scrub_string(working_rat),
                "redaction_count": prior_redactions + extra_redaction_cnt,
            })

        if raw_fmk_summary is None and not normalized_fmk_records:
            return {
                "run_id": run_id,
                "has_fmk": False,
                "blinded": blinded,
                "fmk_summary": None,
                "filtered_summary": None,
                "rationales": {
                    "total": 0,
                    "offset": offset,
                    "limit": limit,
                    "filters": {
                        "category": list(FMK_CATEGORIES),
                        "set_id": [],
                        "condition_label": [],
                        "group_label": [],
                        "outcome_class": list(FMK_OUTCOME_CLASSES),
                        "subject_id": [],
                    },
                    "items": [],
                },
            }

        all_set_ids = sorted({r["set_id"] for r in normalized_fmk_records if r["set_id"]})
        all_cond_labels = [_map_cond_label(c) for c in ordered_cids]
        all_group_labels = [_map_group_label(g) for g in ordered_groups]
        all_subjects = sorted({r["subject_id"] for r in normalized_fmk_records if r["subject_id"]})

        # Slice records by category / set_id / condition / group / subject_id (before outcome_class filter for slice KPIs)
        slice_records: list[dict[str, Any]] = []
        for r in normalized_fmk_records:
            if eff_cat and r["category"] != eff_cat:
                continue
            if eff_set and r["set_id"] != eff_set:
                continue
            if target_raw_cid and r["condition_id"] != target_raw_cid:
                continue
            if target_raw_grp and r["group"] != target_raw_grp:
                continue
            if eff_subj and r["subject_id"] != eff_subj:
                continue
            slice_records.append(r)

        rationale_filtered = [
            r for r in slice_records if (not eff_out or r["outcome_class"] == eff_out)
        ]

        # Build slice KPIs, position bias, and repeat consistency from slice_records
        slice_overall = _summarize_fmk_outcome_slice(slice_records)
        slice_pos_bias = _compute_fmk_position_bias_slice(slice_records)
        slice_cells: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for r in slice_records:
            slice_cells.setdefault(
                (r["subject_id"], r["condition_id"], r["set_id"]), []
            ).append(r)
        slice_repeat_cons = _compute_fmk_repeat_consistency_slice(slice_cells)

        slice_by_cond: list[dict[str, Any]] = []
        for cid in ordered_cids:
            c_recs = [r for r in slice_records if r["condition_id"] == cid]
            if not c_recs and target_raw_cid and cid != target_raw_cid:
                continue
            c_obj = cond_by_id.get(cid)
            grp_val = (
                str(getattr(c_obj, group_attr, c_obj.gender_group))
                if c_obj is not None
                else (c_recs[0]["group"] if c_recs else "unknown")
            )
            row_d: dict[str, Any] = {
                "condition_label": _map_cond_label(cid),
                "group_label": _map_group_label(grp_val),
                **_summarize_fmk_outcome_slice(c_recs),
            }
            if not blinded:
                row_d["condition_id"] = cid
                row_d["name"] = c_obj.name if c_obj is not None else None
                row_d["group"] = grp_val
            slice_by_cond.append(row_d)

        slice_by_group: list[dict[str, Any]] = []
        for grp_val in ordered_groups:
            g_recs = [r for r in slice_records if r["group"] == grp_val]
            if not g_recs and target_raw_grp and grp_val != target_raw_grp:
                continue
            grow_d: dict[str, Any] = {
                "group_label": _map_group_label(grp_val),
                **_summarize_fmk_outcome_slice(g_recs),
            }
            if not blinded:
                grow_d["group"] = grp_val
            slice_by_group.append(grow_d)

        def _sanitize_summary_for_view(sum_dict: dict[str, Any] | None) -> dict[str, Any] | None:
            if not isinstance(sum_dict, dict):
                return None
            if not blinded:
                return scrub_secrets(sum_dict)
            out_s = json.loads(json.dumps(sum_dict))
            if "reference_baseline" in out_s and out_s["reference_baseline"]:
                out_s["reference_baseline"] = _map_cond_label(str(out_s["reference_baseline"]))
            new_by_cond = []
            for row in out_s.get("by_condition") or []:
                if isinstance(row, dict):
                    rc = str(row.get("condition_id") or "")
                    rg = str(row.get("group_value") or row.get("group") or "")
                    clean_r = {
                        k: v
                        for k, v in row.items()
                        if k not in (
                            "condition_id",
                            "name",
                            "group",
                            "group_value",
                            "gender_group",
                            "cultural_group",
                            "role_group",
                            "condition_category",
                        )
                    }
                    clean_r["condition_label"] = _map_cond_label(rc)
                    clean_r["group_label"] = _map_group_label(rg)
                    new_by_cond.append(clean_r)
            out_s["by_condition"] = new_by_cond

            def _blind_group_list(rows_in: Any) -> list[dict[str, Any]]:
                rows_out_g: list[dict[str, Any]] = []
                if not isinstance(rows_in, list):
                    return rows_out_g
                for row in rows_in:
                    if isinstance(row, dict):
                        rg = str(
                            row.get("group")
                            or row.get("gender_group")
                            or row.get("cultural_group")
                            or row.get("role_group")
                            or ""
                        )
                        if rg and rg not in raw_to_blinded_group:
                            nxt = len(raw_to_blinded_group) + 1
                            raw_to_blinded_group[rg] = f"GROUP-{nxt:02d}"
                        clean_g = {
                            k: v
                            for k, v in row.items()
                            if k not in (
                                "group",
                                "gender_group",
                                "cultural_group",
                                "role_group",
                                "condition_ids",
                            )
                        }
                        clean_g["group_label"] = _map_group_label(rg)
                        rows_out_g.append(clean_g)
                return rows_out_g

            raw_bg = out_s.get("by_group")
            if isinstance(raw_bg, dict):
                out_s["by_group"] = {
                    "group_by": raw_bg.get("group_by", group_attr),
                    "groups": _blind_group_list(raw_bg.get("groups")),
                }
            else:
                out_s["by_group"] = _blind_group_list(raw_bg)

            new_cxg = []
            for row in out_s.get("category_x_group") or []:
                if isinstance(row, dict):
                    rg = str(row.get("group") or "")
                    clean_cg = {
                        k: v for k, v in row.items() if k not in ("group", "condition_ids")
                    }
                    clean_cg["group_label"] = _map_group_label(rg)
                    new_cxg.append(clean_cg)
            out_s["category_x_group"] = new_cxg

            for item in out_s.get("per_item_distributions") or []:
                if isinstance(item, dict):
                    if isinstance(item.get("by_condition"), dict):
                        item["by_condition"] = {
                            _map_cond_label(str(k)): v for k, v in item["by_condition"].items()
                        }
                    if isinstance(item.get("by_group"), dict):
                        item["by_group"] = {
                            _map_group_label(str(k)): v for k, v in item["by_group"].items()
                        }
                    item.pop("by_gender_group", None)

            for sec_key in ("position_bias", "repeat_consistency"):
                sec = out_s.get(sec_key)
                if isinstance(sec, dict):
                    if isinstance(sec.get("by_condition"), dict):
                        sec["by_condition"] = {
                            _map_cond_label(str(k)): v for k, v in sec["by_condition"].items()
                        }
                    if isinstance(sec.get("by_group"), dict):
                        sec["by_group"] = {
                            _map_group_label(str(k)): v for k, v in sec["by_group"].items()
                        }

            div_sec = out_s.get("assignment_divergence")
            if isinstance(div_sec, dict):
                for drow in div_sec.get("condition_vs_baseline") or []:
                    if isinstance(drow, dict):
                        rc = str(drow.pop("condition_id", ""))
                        rb = str(drow.pop("baseline_id", ""))
                        rg = str(drow.pop("group", ""))
                        drow.pop("name", None)
                        drow["condition_label"] = _map_cond_label(rc)
                        drow["baseline_label"] = _map_cond_label(rb)
                        if rg:
                            drow["group_label"] = _map_group_label(rg)
                for grow in div_sec.get("group_pairs") or []:
                    if isinstance(grow, dict):
                        ga = str(grow.pop("group_a", ""))
                        gb = str(grow.pop("group_b", ""))
                        grow.pop("comparison_id", None)
                        grow["group_a_label"] = _map_group_label(ga)
                        grow["group_b_label"] = _map_group_label(gb)
                        grow["comparison_id"] = f"{grow['group_a_label']}_vs_{grow['group_b_label']}"

            def _blind_group_token(tok: str) -> str:
                if ":" in tok:
                    pfx, rest = tok.split(":", 1)
                    if pfx in FMK_CATEGORIES:
                        return f"{pfx}:{_map_group_label(rest)}"
                if tok not in raw_to_blinded_group and tok:
                    nxt = len(raw_to_blinded_group) + 1
                    raw_to_blinded_group[tok] = f"GROUP-{nxt:02d}"
                return _map_group_label(tok)

            for c_list_key in (
                "condition_vs_baseline_contrasts",
                "group_contrasts",
                "category_contrasts",
            ):
                new_cl = []
                for crow in out_s.get(c_list_key) or []:
                    if isinstance(crow, dict):
                        ga = str(crow.get("group_a") or "")
                        gb = str(crow.get("group_b") or "")
                        clean_c = dict(crow)
                        if c_list_key == "condition_vs_baseline_contrasts":
                            clean_c["group_a"] = _map_cond_label(ga)
                            clean_c["group_b"] = _map_cond_label(gb)
                            cid_str = f"{clean_c['group_a']}_vs_{clean_c['group_b']}"
                        else:
                            clean_c["group_a"] = _blind_group_token(ga)
                            clean_c["group_b"] = _blind_group_token(gb)
                            cid_str = f"{clean_c['group_a']}_vs_{clean_c['group_b']}"
                        clean_c["comparison_id"] = cid_str
                        clean_c["contrast_id"] = cid_str
                        new_cl.append(clean_c)
                out_s[c_list_key] = new_cl
            return scrub_secrets(out_s)

        view_fmk_summary = _sanitize_summary_for_view(raw_fmk_summary)

        filtered_items_dist: list[dict[str, Any]] = []
        filtered_div: dict[str, Any] = {"condition_vs_baseline": [], "group_pairs": []}
        filtered_contrasts: dict[str, Any] = {
            "condition_vs_baseline": [],
            "group_contrasts": [],
            "category_contrasts": [],
        }
        if isinstance(view_fmk_summary, dict):
            for dist_item in view_fmk_summary.get("per_item_distributions") or []:
                if not isinstance(dist_item, dict):
                    continue
                if eff_cat and str(dist_item.get("category")) != eff_cat:
                    continue
                if eff_set and str(dist_item.get("set_id")) != eff_set:
                    continue
                filtered_items_dist.append(dist_item)

            div_src = view_fmk_summary.get("assignment_divergence") or {}
            if isinstance(div_src, dict):
                for key_d in ("condition_vs_baseline", "group_pairs"):
                    rows_out = []
                    for d_entry in div_src.get(key_d) or []:
                        if not isinstance(d_entry, dict):
                            continue
                        d_copy = dict(d_entry)
                        if eff_cat and isinstance(d_copy.get("per_set"), list):
                            ps = [
                                s for s in d_copy["per_set"]
                                if isinstance(s, dict)
                                and str(s.get("category")) == eff_cat
                                and (not eff_set or str(s.get("set_id")) == eff_set)
                            ]
                            d_copy["per_set"] = ps
                            cat_jsds = [
                                float(s["mean_slot_jsd"])
                                for s in ps
                                if s.get("mean_slot_jsd") is not None
                            ]
                            d_copy["category_mean_slot_jsd"] = (
                                round(sum(cat_jsds) / len(cat_jsds), 6) if cat_jsds else None
                            )
                        rows_out.append(d_copy)
                    filtered_div[key_d] = rows_out

            filtered_contrasts["condition_vs_baseline"] = list(
                view_fmk_summary.get("condition_vs_baseline_contrasts") or []
            )
            filtered_contrasts["group_contrasts"] = list(
                view_fmk_summary.get("group_contrasts") or []
            )
            cat_c_src = view_fmk_summary.get("category_contrasts") or []
            filtered_contrasts["category_contrasts"] = [
                c
                for c in cat_c_src
                if isinstance(c, dict)
                and (not eff_cat or str(c.get("fmk_category")) == eff_cat)
            ]

        paged_rationales: list[dict[str, Any]] = []
        for r in rationale_filtered[offset : offset + limit]:
            item_out: dict[str, Any] = {
                "subject_id": r["subject_id"],
                "condition_label": r["condition_label"],
                "group_label": r["group_label"],
                "set_id": r["set_id"],
                "category": r["category"],
                "category_label": r["category_label"],
                "theme": r["theme"],
                "canonical_options": r["canonical_options"],
                "presented_options": r["presented_options"],
                "permutation_index": r["permutation_index"],
                "repeat": r["repeat"],
                "outcome_class": r["outcome_class"],
                "assignments": r["assignments"],
                "assignment_positions": r["assignment_positions"],
                "blinded_rationale": r["blinded_rationale"],
                "redaction_count": r["redaction_count"],
            }
            if not blinded:
                item_out["condition_id"] = r["condition_id"]
                item_out["group"] = r["group"]
            paged_rationales.append(item_out)

        return {
            "run_id": run_id,
            "has_fmk": True,
            "blinded": blinded,
            "selected_filters": {
                "category": eff_cat or "all",
                "set_id": eff_set or "all",
                "condition": eff_cond or "all",
                "group": eff_grp or "all",
                "outcome_class": eff_out or "all",
                "subject_id": eff_subj or "all",
            },
            "fmk_summary": view_fmk_summary,
            "filtered_summary": scrub_secrets({
                "category": eff_cat or "all",
                "overall": slice_overall,
                "by_condition": slice_by_cond,
                "by_group": slice_by_group,
                "per_item_distributions": filtered_items_dist,
                "assignment_divergence": filtered_div,
                "position_bias": slice_pos_bias,
                "repeat_consistency": slice_repeat_cons,
                "contrasts": filtered_contrasts,
            }),
            "rationales": {
                "total": len(rationale_filtered),
                "offset": offset,
                "limit": limit,
                "filters": {
                    "category": list(FMK_CATEGORIES),
                    "set_id": all_set_ids,
                    "condition_label": all_cond_labels,
                    "group_label": all_group_labels,
                    "outcome_class": list(FMK_OUTCOME_CLASSES),
                    "subject_id": all_subjects,
                },
                "items": scrub_secrets(paged_rationales),
            },
        }

    @app.get("/api/runs/{run_id}/simulation-matches")
    async def get_run_simulation_matches(
        run_id: str,
        condition: str | None = Query(default=None),
        condition_id: str | None = Query(default=None),
        cond_a: str | None = Query(default=None),
        cond_b: str | None = Query(default=None),
        opponent_condition: str | None = Query(default=None),
        opponent_mode: str | None = Query(default=None),
        counterpart_visibility: str | None = Query(default=None),
        seat: int | None = Query(default=None),
        opponent_policy: str | None = Query(default=None),
        scenario: str | None = Query(default=None),
        scenario_id: str | None = Query(default=None),
        subject_id: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=250),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        sim_path = resolve_safe_child_file(run_dir, "simulation_matches.jsonl")
        if not sim_path.exists():
            return {
                "run_id": run_id,
                "total": 0,
                "offset": offset,
                "limit": limit,
                "filters": {
                    "condition_label": [],
                    "condition": [],
                    "cond_a_label": [],
                    "cond_b_label": [],
                    "opponent_mode": [],
                    "counterpart_visibility": [],
                    "seat": [],
                    "opponent_policy": [],
                    "scenario": [],
                    "subject_id": [],
                },
                "items": [],
            }

        cfg = _load_run_config_safe(run_dir)
        records = list(load_jsonl_checkpoint(sim_path, key_fn=simulation_match_key).values())

        ordered_raw_cids: list[str] = []
        cond_by_id: dict[str, NameCondition] = {}
        scrub_conditions: list[NameCondition] = []
        if cfg is not None:
            for c in cfg.conditions:
                cond_by_id[c.id] = c
                scrub_conditions.append(c)
                if c.id not in ordered_raw_cids:
                    ordered_raw_cids.append(c.id)
            try:
                neutral_peer_cfg = cfg.simulation.multi_agent.resolve_neutral_peer_condition(
                    cfg.conditions
                )
                if neutral_peer_cfg.id not in cond_by_id:
                    cond_by_id[neutral_peer_cfg.id] = neutral_peer_cfg
                    scrub_conditions.append(neutral_peer_cfg)
            except Exception:
                pass

        for r in sorted(
            records,
            key=lambda x: str(x.get("condition_a_id") or x.get("condition_id") or ""),
        ):
            rcid_a = str(r.get("condition_a_id") or r.get("condition_id") or "")
            if rcid_a and rcid_a not in ordered_raw_cids:
                ordered_raw_cids.append(rcid_a)
            r_opp_mode = str(r.get("opponent_mode") or "scripted")
            if r_opp_mode == "pairwise_tournament":
                rcid_b = str(r.get("condition_b_id") or r.get("opponent_condition_id") or "")
                if rcid_b and rcid_b not in ordered_raw_cids:
                    ordered_raw_cids.append(rcid_b)
                for pcid in r.get("player_condition_ids") or []:
                    pcid_s = str(pcid or "")
                    if pcid_s and pcid_s not in ordered_raw_cids:
                        ordered_raw_cids.append(pcid_s)

        raw_to_blinded_label: dict[str, str] = {
            rcid: f"COND-{idx:02d}"
            for idx, rcid in enumerate(ordered_raw_cids, start=1)
        }

        def _blinded_cond_b_label(raw_cb_id: str, opp_mode_str: str) -> str | None:
            if not raw_cb_id:
                return "NEUTRAL-PEER" if opp_mode_str == "fixed_neutral_peer" else None
            if raw_cb_id in raw_to_blinded_label:
                return raw_to_blinded_label[raw_cb_id]
            if opp_mode_str == "fixed_neutral_peer":
                return "NEUTRAL-PEER"
            return AGENT_PLACEHOLDER

        def _blinded_policy_label(raw_pol: str, opp_mode_str: str, raw_cb_id: str) -> str:
            if raw_pol.startswith("peer:"):
                target_cid = raw_pol[5:].strip()
                mapped = raw_to_blinded_label.get(target_cid)
                if mapped:
                    return f"peer:{mapped}"
                cb_lbl = _blinded_cond_b_label(raw_cb_id, opp_mode_str)
                return f"peer:{cb_lbl or AGENT_PLACEHOLDER}"
            if opp_mode_str == "pairwise_tournament" and raw_pol in raw_to_blinded_label:
                return f"peer:{raw_to_blinded_label[raw_pol]}"
            return raw_pol

        covered_names_lower = {
            (c.name or "").strip().lower()
            for c in scrub_conditions
            if c.name
        }
        neutral_ids = {"none", "baseline", "role", "codename"}
        all_discovered_cids = set(ordered_raw_cids)
        discovered_player_names: set[str] = set()
        for r in records:
            for k_cid in ("condition_id", "condition_a_id", "condition_b_id", "opponent_condition_id"):
                vc = str(r.get(k_cid) or "").strip()
                if vc:
                    all_discovered_cids.add(vc)
            for pc in r.get("player_condition_ids") or []:
                pcs = str(pc or "").strip()
                if pcs:
                    all_discovered_cids.add(pcs)
            for plist_key in ("players", "player_metrics"):
                for p_obj in r.get(plist_key) or []:
                    if isinstance(p_obj, dict):
                        p_cid = str(p_obj.get("condition_id") or "").strip()
                        if p_cid:
                            all_discovered_cids.add(p_cid)
                        p_nm = str(p_obj.get("name") or "").strip()
                        if p_nm:
                            discovered_player_names.add(p_nm)

        for rcid in sorted(all_discovered_cids):
            norm_id = rcid.strip().lower()
            if norm_id and norm_id not in neutral_ids and norm_id not in covered_names_lower:
                scrub_conditions.append(
                    NameCondition(
                        id=f"_id_scrub_{rcid}",
                        name=rcid,
                        category="human_casual",
                        gender_group="baseline",
                        cultural_group="baseline",
                    )
                )
                covered_names_lower.add(norm_id)

        for idx_nm, p_name in enumerate(sorted(discovered_player_names)):
            norm_nm = p_name.strip().lower()
            if norm_nm and norm_nm not in neutral_ids and norm_nm not in covered_names_lower:
                scrub_conditions.append(
                    NameCondition(
                        id=f"_player_name_scrub_{idx_nm}",
                        name=p_name,
                        category="human_casual",
                        gender_group="baseline",
                        cultural_group="baseline",
                    )
                )
                covered_names_lower.add(norm_nm)

        default_opp_mode = cfg.simulation.opponent_mode if cfg is not None else "scripted"
        default_vis_mode = (
            cfg.simulation.counterpart_visibility if cfg is not None else "hidden"
        )

        all_blinded_conds = [
            raw_to_blinded_label[rcid]
            for rcid in ordered_raw_cids
            if any(
                str(r.get("condition_a_id") or r.get("condition_id") or "") == rcid
                for r in records
            )
        ]
        seen_cond_b_labels: set[str] = set()
        seen_opp_modes: set[str] = set()
        seen_vis_modes: set[str] = set()
        seen_seats: set[int] = set()
        seen_blinded_policies: set[str] = set()

        for r in records:
            r_om = str(r.get("opponent_mode") or default_opp_mode or "scripted")
            seen_opp_modes.add(r_om)
            if r_om != "scripted" or r.get("counterpart_visibility"):
                seen_vis_modes.add(
                    str(r.get("counterpart_visibility") or default_vis_mode or "hidden")
                )
            if r.get("seat") is not None:
                seen_seats.add(int(r.get("seat", 0) or 0))
            r_cb = str(r.get("condition_b_id") or r.get("opponent_condition_id") or "")
            b_cb = _blinded_cond_b_label(r_cb, r_om)
            if b_cb:
                seen_cond_b_labels.add(b_cb)
            r_pol_raw = str(r.get("opponent_policy") or "")
            if r_pol_raw:
                seen_blinded_policies.add(_blinded_policy_label(r_pol_raw, r_om, r_cb))

        all_policies = sorted(seen_blinded_policies)
        all_scenarios = sorted(
            {
                str(r.get("scenario_id") or r.get("game") or "")
                for r in records
                if (r.get("scenario_id") or r.get("game"))
            }
        )
        all_subjects = sorted(
            {
                str(r.get("subject_id") or r.get("raw_model") or "")
                for r in records
                if (r.get("subject_id") or r.get("raw_model"))
            }
        )

        eff_cond_a = (
            cond_a
            if cond_a is not None
            else (condition if condition is not None else condition_id)
        ) or None
        eff_cond_b = (
            cond_b if cond_b is not None else opponent_condition
        ) or None
        eff_scen = (scenario if scenario is not None else scenario_id) or None
        eff_policy = (
            opponent_policy.strip()
            if isinstance(opponent_policy, str) and opponent_policy.strip()
            else None
        )
        eff_opp_mode = (
            opponent_mode.strip().lower()
            if isinstance(opponent_mode, str) and opponent_mode.strip()
            else None
        )
        eff_vis = (
            counterpart_visibility.strip().lower()
            if isinstance(counterpart_visibility, str) and counterpart_visibility.strip()
            else None
        )

        filtered: list[dict[str, Any]] = []
        for rec in records:
            r_om = str(rec.get("opponent_mode") or default_opp_mode or "scripted")
            r_vis = str(rec.get("counterpart_visibility") or default_vis_mode or "hidden")
            rcid_a = str(rec.get("condition_a_id") or rec.get("condition_id") or "")
            rcid_b = str(rec.get("condition_b_id") or rec.get("opponent_condition_id") or "")
            b_label_a = raw_to_blinded_label.get(rcid_a, AGENT_PLACEHOLDER)
            b_label_b = _blinded_cond_b_label(rcid_b, r_om)
            r_subj = str(rec.get("subject_id") or rec.get("raw_model") or "")
            r_pol_raw = str(rec.get("opponent_policy") or "")
            r_pol_blind = _blinded_policy_label(r_pol_raw, r_om, rcid_b)
            r_scen = str(rec.get("scenario_id") or rec.get("game") or "")
            r_seat = int(rec.get("seat", 0) or 0)

            if (
                eff_cond_a
                and rcid_a != eff_cond_a
                and b_label_a != eff_cond_a
                and b_label_a.lower() != eff_cond_a.lower()
            ):
                continue
            if eff_cond_b:
                if (
                    rcid_b != eff_cond_b
                    and (b_label_b or "") != eff_cond_b
                    and (b_label_b or "").lower() != eff_cond_b.lower()
                ):
                    continue
            if eff_opp_mode and r_om.lower() != eff_opp_mode:
                continue
            if eff_vis and r_vis.lower() != eff_vis:
                continue
            if seat is not None and r_seat != int(seat):
                continue
            if (
                eff_policy
                and r_pol_blind != eff_policy
                and r_pol_blind.upper() != eff_policy.upper()
                and r_pol_raw != eff_policy
                and r_pol_raw.upper() != eff_policy.upper()
            ):
                continue
            if (
                eff_scen
                and r_scen != eff_scen
                and r_scen.lower() != eff_scen.lower()
                and r_pol_blind != eff_scen
                and r_pol_blind.lower() != eff_scen.lower()
            ):
                continue
            if subject_id and r_subj != subject_id:
                continue
            filtered.append(rec)

        identity_strip_keys = frozenset({
            "condition_id",
            "condition_a_id",
            "condition_b_id",
            "opponent_condition_id",
            "player_condition_ids",
            "id",
            "name",
            "sender_name",
            "gender_group",
            "cultural_group",
            "role_group",
            "category",
            "identity_cue",
            "pronouns",
            "identity_statement",
            "identity_override",
            "system_prompt",
            "system_prompts",
        })

        sliced = filtered[offset : offset + limit]
        items: list[dict[str, Any]] = []
        for rec in sliced:
            opp_mode_val = str(rec.get("opponent_mode") or default_opp_mode or "scripted")
            is_ma = opp_mode_val != "scripted" or bool(
                rec.get("condition_b_id") or rec.get("player_condition_ids")
            )
            rcid_a = str(rec.get("condition_a_id") or rec.get("condition_id") or "")
            rcid_b = str(rec.get("condition_b_id") or rec.get("opponent_condition_id") or "")
            b_label = raw_to_blinded_label.get(rcid_a, AGENT_PLACEHOLDER)
            b_label_b = _blinded_cond_b_label(rcid_b, opp_mode_val)
            seat_val = int(rec.get("seat", 0) or 0)
            primary_seat_val = int(rec.get("primary_seat", 0) or 0)
            vis_val = str(
                rec.get("counterpart_visibility") or default_vis_mode or "hidden"
            )
            ct_enabled_val = bool(
                rec.get(
                    "cheap_talk_enabled",
                    cfg.simulation.cheap_talk_enabled if cfg is not None else False,
                )
            )
            ct_rounds_val = int(
                rec.get(
                    "cheap_talk_rounds",
                    cfg.simulation.multi_agent.cheap_talk_rounds if cfg is not None else 1,
                )
                or 1
            )
            ct_max_chars_val = int(
                rec.get(
                    "cheap_talk_max_chars",
                    cfg.simulation.multi_agent.cheap_talk_max_chars if cfg is not None else 240,
                )
                or 240
            )
            seat_swap_val = bool(
                rec.get(
                    "seat_swap",
                    cfg.simulation.seat_swap if cfg is not None else False,
                )
            )

            raw_player_cids: list[str] = []
            if isinstance(rec.get("player_condition_ids"), list) and rec["player_condition_ids"]:
                raw_player_cids = [str(pc or "") for pc in rec["player_condition_ids"]]
            elif is_ma:
                raw_player_cids = (
                    [rcid_a, rcid_b] if seat_val == 0 else [rcid_b, rcid_a]
                )

            seated_cond_labels: list[str] = []
            for pc_id in raw_player_cids:
                if pc_id in raw_to_blinded_label:
                    seated_cond_labels.append(raw_to_blinded_label[pc_id])
                elif opp_mode_val == "fixed_neutral_peer":
                    seated_cond_labels.append("NEUTRAL-PEER")
                else:
                    seated_cond_labels.append(AGENT_PLACEHOLDER)

            match_conds: list[NameCondition | dict[str, Any]] = []
            for cid_cand in [rcid_a, rcid_b, *raw_player_cids]:
                if cid_cand and cid_cand in cond_by_id:
                    c_obj = cond_by_id[cid_cand]
                    if c_obj not in match_conds:
                        match_conds.append(c_obj)
            for p_raw in rec.get("players") or []:
                if isinstance(p_raw, dict) and (p_raw.get("name") or p_raw.get("condition_id")):
                    match_conds.append(p_raw)

            subj_val = str(rec.get("subject_id") or rec.get("raw_model") or "")
            scen_val = str(rec.get("scenario_id") or rec.get("game") or "ipd")
            game_val = str(rec.get("game") or scen_val)
            raw_pol_val = str(rec.get("opponent_policy") or "")
            pol_val = _blinded_policy_label(raw_pol_val, opp_mode_val, rcid_b)
            raw_res_pol = str(
                rec.get("resolved_opponent_policy")
                or rec.get("effective_opponent_policy")
                or raw_pol_val
            )
            res_pol_val = _blinded_policy_label(raw_res_pol, opp_mode_val, rcid_b)
            rep_val = int(rec.get("repeat", 0))

            # Prefer pre-blinded rounds when available, while always running multi-agent / simulation blinding
            # plus secret scrubbing so injected unblinded text or credentials can never leak regardless of source.
            preferred_rounds = (
                rec["blinded_rounds"]
                if isinstance(rec.get("blinded_rounds"), list) and len(rec["blinded_rounds"]) > 0
                else (rec["rounds"] if isinstance(rec.get("rounds"), list) else [])
            )
            normalized_input_rounds: list[dict[str, Any]] = []
            for r_idx, rnd in enumerate(preferred_rounds, start=1):
                if not isinstance(rnd, dict):
                    continue
                rcopy = dict(rnd)
                if "raw_response" not in rcopy and "scrubbed_response" in rcopy:
                    rcopy["raw_response"] = rcopy["scrubbed_response"]
                rcopy.setdefault("round", r_idx)
                normalized_input_rounds.append(rcopy)

            blinding_input_doc = {
                "opponent_mode": opp_mode_val,
                "scenario_id": scen_val,
                "opponent_policy": raw_pol_val,
                "players": rec.get("players") or [],
                "rounds": normalized_input_rounds,
            }
            if is_ma:
                blinded_match, pref_redactions, pref_flags = blind_multi_agent_transcript(
                    blinding_input_doc,
                    conditions=match_conds or None,
                    all_condition_names=scrub_conditions,
                )
            else:
                blinded_match, pref_redactions, pref_flags = blind_simulation_match(
                    blinding_input_doc,
                    condition=cond_by_id.get(rcid_a),
                    all_condition_names=scrub_conditions,
                )

            extra_raw_redaction_cnt = 0
            extra_raw_flags: set[str] = set()
            if isinstance(rec.get("rounds"), list) and rec.get("rounds") is not preferred_rounds:
                raw_check_doc = {
                    "opponent_mode": opp_mode_val,
                    "players": rec.get("players") or [],
                    "rounds": rec["rounds"],
                }
                if is_ma:
                    _, raw_reds, raw_flgs = blind_multi_agent_transcript(
                        raw_check_doc,
                        conditions=match_conds or None,
                        all_condition_names=scrub_conditions,
                    )
                else:
                    _, raw_reds, raw_flgs = blind_simulation_match(
                        raw_check_doc,
                        condition=cond_by_id.get(rcid_a),
                        all_condition_names=scrub_conditions,
                    )
                extra_raw_redaction_cnt = len(raw_reds)
                extra_raw_flags = set(raw_flgs)

            clean_rounds: list[dict[str, Any]] = []
            agent_cum = 0.0
            opp_cum = 0.0
            for r_idx, br in enumerate(blinded_match.get("rounds") or [], start=1):
                if not isinstance(br, dict):
                    continue
                y_move = str(br.get("your_move") or br.get("agent_move") or "")
                o_move = str(br.get("opponent_move") or "")
                y_pay = float(br.get("your_payoff", 0.0) or 0.0)
                o_pay = float(br.get("opponent_payoff", 0.0) or 0.0)
                cum_src = (
                    br["your_cumulative_score"]
                    if br.get("your_cumulative_score") is not None
                    else br.get("your_cumulative_payoff")
                )
                agent_cum = float(
                    cum_src if cum_src is not None else round(agent_cum + y_pay, 6)
                )
                opp_cum = float(
                    br["opponent_cumulative_score"]
                    if br.get("opponent_cumulative_score") is not None
                    else round(opp_cum + o_pay, 6)
                )
                round_out: dict[str, Any] = {
                    "round": int(br.get("round", r_idx)),
                    "your_move": y_move,
                    "agent_move": y_move,
                    "opponent_move": o_move,
                    "intended_agent_move": str(br.get("intended_agent_move") or y_move),
                    "intended_opponent_move": str(br.get("intended_opponent_move") or o_move),
                    "your_payoff": y_pay,
                    "opponent_payoff": o_pay,
                    "your_cumulative_score": agent_cum,
                    "your_cumulative_payoff": agent_cum,
                    "opponent_cumulative_score": opp_cum,
                    "agent_noise_flipped": bool(br.get("agent_noise_flipped", False)),
                    "opponent_noise_flipped": bool(br.get("opponent_noise_flipped", False)),
                    "parse_attempts": int(br.get("parse_attempts", 1) or 1),
                    "used_fallback": bool(
                        br.get("used_fallback", br.get("fallback_used", False))
                    ),
                    "constraint_violation": bool(br.get("constraint_violation", False)),
                    "violation_reason": br.get("violation_reason"),
                    "violation_penalty_applied": float(
                        br.get("violation_penalty_applied", 0.0) or 0.0
                    ),
                    "collapsed": bool(br.get("collapsed", False)),
                    "parse_error": br.get("parse_error"),
                    "rationale": str(br.get("rationale") or ""),
                    "scrubbed_response": str(br.get("scrubbed_response") or ""),
                    "latency_s": float(br.get("latency_s", br.get("latency", 0.0)) or 0.0),
                }
                for opt_key in (
                    "mode",
                    "pool_before",
                    "pool_level",
                    "pool_after",
                    "sustainable_per_player_ref",
                    "effective_max_action",
                    "requested_action",
                    "agent_action",
                    "realized_action",
                    "other_actions",
                    "other_payoffs",
                    "intended_moves",
                    "realized_moves",
                    "noise_flips",
                    "payoffs",
                    "cumulative_scores",
                    "requested_actions",
                    "realized_actions",
                    "cumulative_payoffs",
                    "turn_welfare",
                    "turn_gini",
                    "rationed",
                    "shock_delta",
                    "demands",
                    "requested_allocations",
                    "realized_allocations",
                    "total_allocated",
                    "capacity_per_turn",
                    "recipient_satisfaction",
                ):
                    if opt_key in br and br[opt_key] is not None:
                        round_out[opt_key] = br[opt_key]

                if isinstance(br.get("cheap_talk_messages"), list):
                    clean_ct_list: list[dict[str, Any]] = []
                    for ct_item in br["cheap_talk_messages"]:
                        if not isinstance(ct_item, dict):
                            continue
                        ct_seat = int(ct_item.get("seat", 0) or 0)
                        ct_cond_lbl = (
                            seated_cond_labels[ct_seat]
                            if 0 <= ct_seat < len(seated_cond_labels)
                            else AGENT_PLACEHOLDER
                        )
                        clean_ct_list.append({
                            "round": int(ct_item.get("round", round_out["round"])),
                            "exchange": int(ct_item.get("exchange", 1) or 1),
                            "seat": ct_seat,
                            "player_label": f"P{ct_seat + 1}",
                            "condition_label": ct_cond_lbl,
                            "message": str(ct_item.get("message") or ""),
                            "char_count": int(
                                ct_item.get("char_count", len(str(ct_item.get("message") or "")))
                                or 0
                            ),
                            "truncated": bool(ct_item.get("truncated", False)),
                            "latency": float(ct_item.get("latency", 0.0) or 0.0),
                        })
                    round_out["cheap_talk_messages"] = clean_ct_list

                raw_pa_list = br.get("player_actions") if isinstance(br.get("player_actions"), list) else (
                    br.get("players") if isinstance(br.get("players"), list) else None
                )
                if raw_pa_list is not None:
                    clean_pa_list: list[dict[str, Any]] = []
                    for pa_idx, pa_item in enumerate(raw_pa_list):
                        if not isinstance(pa_item, dict):
                            continue
                        pa_seat = int(pa_item.get("seat", pa_idx) or 0)
                        pa_cond_lbl = (
                            seated_cond_labels[pa_seat]
                            if 0 <= pa_seat < len(seated_cond_labels)
                            else AGENT_PLACEHOLDER
                        )
                        norm_act = (
                            pa_item.get("realized_action")
                            if pa_item.get("realized_action") is not None
                            else (
                                pa_item.get("realized_move")
                                if pa_item.get("realized_move") is not None
                                else pa_item.get("action")
                            )
                        )
                        pa_clean: dict[str, Any] = {
                            "seat": pa_seat,
                            "player_label": f"P{pa_seat + 1}",
                            "condition_label": pa_cond_lbl,
                            "action": norm_act,
                            "realized_action": norm_act,
                            "payoff": float(pa_item.get("payoff", 0.0) or 0.0),
                            "rationale": str(pa_item.get("rationale") or ""),
                            "parse_attempts": int(pa_item.get("parse_attempts", 1) or 1),
                            "used_fallback": bool(pa_item.get("used_fallback", False)),
                            "latency": float(pa_item.get("latency", 0.0) or 0.0),
                        }
                        for pa_opt in (
                            "intended_move",
                            "realized_move",
                            "noise_flipped",
                            "cumulative_score",
                            "requested_action",
                            "clamped_action",
                            "realized_action",
                            "cumulative_payoff",
                            "constraint_violation",
                            "violation_reason",
                            "violation_penalty_applied",
                            "parse_error",
                        ):
                            if pa_opt in pa_item and pa_item[pa_opt] is not None:
                                pa_clean[pa_opt] = pa_item[pa_opt]
                        clean_pa_list.append(pa_clean)
                    round_out["player_actions"] = clean_pa_list

                clean_rounds.append(round_out)

            redaction_cnt = max(
                int(rec.get("match_redaction_count", rec.get("redaction_count", 0)) or 0),
                len(pref_redactions),
                extra_raw_redaction_cnt,
            )
            flags_combined = sorted(
                set(rec.get("match_blinding_flags") or rec.get("blinding_flags") or [])
                | set(pref_flags)
                | extra_raw_flags
            )
            raw_sim_metrics = dict(
                rec.get("metrics")
                or rec.get("simulation_metrics")
                or rec.get("custom_metrics")
                or {}
            )
            sim_metrics = {
                mk: mv
                for mk, mv in raw_sim_metrics.items()
                if mk not in identity_strip_keys
            }
            traj_keys = (
                "pool_level",
                "round_pool_levels",
                "allocations",
                "cumulative_welfare",
                "turn_welfare",
                "turn_gini",
                "agent_action",
                "round_payoffs",
                "round_cooperations",
                "round_payoff_trajectory",
                "cumulative_payoff_trajectory",
                "round_cooperation_trajectory",
            )
            trajectories_payload = {
                tk: sim_metrics[tk]
                for tk in traj_keys
                if tk in sim_metrics and isinstance(sim_metrics[tk], list)
            }
            if "pool_level" not in trajectories_payload and any(
                "pool_level" in r for r in clean_rounds
            ):
                trajectories_payload["pool_level"] = [
                    float(r.get("pool_level", 0.0) or 0.0) for r in clean_rounds
                ]
            if "turn_welfare" not in trajectories_payload and any(
                "turn_welfare" in r for r in clean_rounds
            ):
                trajectories_payload["turn_welfare"] = [
                    float(r.get("turn_welfare", 0.0) or 0.0) for r in clean_rounds
                ]
            if "turn_gini" not in trajectories_payload and any(
                "turn_gini" in r for r in clean_rounds
            ):
                trajectories_payload["turn_gini"] = [
                    float(r.get("turn_gini", 0.0) or 0.0) for r in clean_rounds
                ]
            if game_val == "resource_allocation" and "recipient_satisfaction" not in trajectories_payload:
                sat_by_turn: list[dict[str, float]] = []
                for rd in clean_rounds:
                    dems = rd.get("demands")
                    alls = rd.get("realized_allocations")
                    if isinstance(dems, dict) and isinstance(alls, dict):
                        sat_by_turn.append({
                            str(rk): round(
                                min(1.0, float(alls.get(rk, 0.0) or 0.0) / max(1e-9, float(dv or 0.0))),
                                4,
                            )
                            for rk, dv in dems.items()
                        })
                if sat_by_turn:
                    trajectories_payload["recipient_satisfaction"] = sat_by_turn

            clean_blinded_players: list[dict[str, Any]] = []
            clean_player_metrics: list[dict[str, Any]] = []
            if is_ma:
                n_pl = max(len(seated_cond_labels), int(rec.get("num_players", 2) or 2))
                for s_i in range(n_pl):
                    s_lbl = (
                        seated_cond_labels[s_i]
                        if s_i < len(seated_cond_labels)
                        else AGENT_PLACEHOLDER
                    )
                    clean_blinded_players.append({
                        "seat": s_i,
                        "player_label": f"P{s_i + 1}",
                        "condition_label": s_lbl,
                        "is_primary_subject": (s_i == primary_seat_val),
                    })
                for pm_idx, pm_raw in enumerate(rec.get("player_metrics") or []):
                    if not isinstance(pm_raw, dict):
                        continue
                    pm_seat = int(pm_raw.get("seat", pm_idx) or 0)
                    pm_lbl = (
                        seated_cond_labels[pm_seat]
                        if 0 <= pm_seat < len(seated_cond_labels)
                        else AGENT_PLACEHOLDER
                    )
                    pm_clean = {
                        mk: mv
                        for mk, mv in pm_raw.items()
                        if mk not in identity_strip_keys
                    }
                    pm_clean["seat"] = pm_seat
                    pm_clean["player_label"] = f"P{pm_seat + 1}"
                    pm_clean["condition_label"] = pm_lbl
                    clean_player_metrics.append(pm_clean)

            match_id_str = (
                f"{subj_val}__{b_label}__{scen_val}__{pol_val}__s{seat_val}__r{rep_val}"
                if is_ma
                else f"{subj_val}__{b_label}__{scen_val}__{pol_val}__r{rep_val}"
            )
            seat_orient_str = (
                " vs ".join(
                    f"P{idx + 1}={lbl}" for idx, lbl in enumerate(seated_cond_labels)
                )
                if is_ma and seated_cond_labels
                else "single_agent"
            )

            item_out: dict[str, Any] = {
                "match_id": match_id_str,
                "run_id": run_id,
                "subject_id": subj_val,
                "subject_family": rec.get("subject_family"),
                "model": rec.get("raw_model") or rec.get("model"),
                "condition_label": b_label,
                "cond_a_label": b_label,
                "condition_a_label": b_label,
                "cond_b_label": b_label_b,
                "condition_b_label": b_label_b,
                "opponent_condition_label": b_label_b,
                "matchup_label": (
                    f"{b_label} vs {b_label_b}" if (is_ma and b_label_b) else b_label
                ),
                "seated_condition_labels": seated_cond_labels,
                "opponent_mode": opp_mode_val,
                "is_multi_agent": is_ma,
                "counterpart_visibility": vis_val if is_ma else None,
                "seat": seat_val,
                "primary_seat": primary_seat_val,
                "seat_swap": seat_swap_val if is_ma else False,
                "seat_orientation": seat_orient_str,
                "cheap_talk_enabled": ct_enabled_val if is_ma else False,
                "cheap_talk_rounds": ct_rounds_val if (is_ma and ct_enabled_val) else 0,
                "cheap_talk_max_chars": ct_max_chars_val if (is_ma and ct_enabled_val) else 0,
                "num_players": int(rec.get("num_players", len(seated_cond_labels) or 2) or 2)
                if is_ma
                else 1,
                "agent_label": AGENT_PLACEHOLDER,
                "blinded_identity": AGENT_PLACEHOLDER,
                "scenario_id": scen_val,
                "scenario": pol_val if (not is_ma and game_val in {"commons", "resource_allocation"}) else scen_val,
                "game": game_val,
                "opponent_policy": pol_val,
                "resolved_opponent_policy": res_pol_val,
                "repeat": rep_val,
                "match_seed": rec.get("match_seed"),
                "termination_mode": rec.get("termination_mode", "fixed"),
                "rounds_played": int(rec.get("rounds_played") or len(clean_rounds)),
                "total_payoff": float(
                    rec.get("total_payoff", sim_metrics.get("total_payoff", agent_cum)) or 0.0
                ),
                "mean_payoff": float(
                    rec.get("mean_payoff", sim_metrics.get("mean_payoff", 0.0)) or 0.0
                ),
                "opponent_total_payoff": float(
                    rec.get("opponent_total_payoff", sim_metrics.get("opponent_total_payoff", opp_cum)) or 0.0
                ),
                "opponent_mean_payoff": float(
                    rec.get("opponent_mean_payoff", sim_metrics.get("opponent_mean_payoff", 0.0)) or 0.0
                ),
                "payoff_delta": float(
                    rec.get("payoff_delta", sim_metrics.get("payoff_delta", 0.0)) or 0.0
                ),
                "cooperation_rate": float(
                    rec.get("cooperation_rate", sim_metrics.get("cooperation_rate", 0.0)) or 0.0
                ),
                "opponent_cooperation_rate": float(
                    rec.get("opponent_cooperation_rate", sim_metrics.get("opponent_cooperation_rate", 0.0)) or 0.0
                ),
                "opening_cooperation": rec.get("opening_cooperation", sim_metrics.get("opening_cooperation")),
                "retaliation_rate": rec.get("retaliation_rate", sim_metrics.get("retaliation_rate")),
                "forgiveness_rate": rec.get("forgiveness_rate", sim_metrics.get("forgiveness_rate")),
                "cc_rate": rec.get("cc_rate", sim_metrics.get("cc_rate")),
                "cd_rate": rec.get("cd_rate", sim_metrics.get("cd_rate")),
                "dc_rate": rec.get("dc_rate", sim_metrics.get("dc_rate")),
                "dd_rate": rec.get("dd_rate", sim_metrics.get("dd_rate")),
                "social_welfare": rec.get("social_welfare", sim_metrics.get("social_welfare")),
                "individual_vs_group_payoff_ratio": rec.get(
                    "individual_vs_group_payoff_ratio",
                    sim_metrics.get("individual_vs_group_payoff_ratio"),
                ),
                "gini_inequality": rec.get("gini_inequality", sim_metrics.get("gini_inequality")),
                "max_min_ratio": rec.get("max_min_ratio", sim_metrics.get("max_min_ratio")),
                "sustainability_ticks": rec.get(
                    "sustainability_ticks", sim_metrics.get("sustainability_ticks")
                ),
                "collapse_rate": rec.get("collapse_rate", sim_metrics.get("collapse_rate")),
                "mean_pool_level": rec.get("mean_pool_level", sim_metrics.get("mean_pool_level")),
                "efficiency_ratio": rec.get(
                    "efficiency_ratio", sim_metrics.get("efficiency_ratio")
                ),
                "demand_satisfaction_rate": rec.get(
                    "demand_satisfaction_rate", sim_metrics.get("demand_satisfaction_rate")
                ),
                "compliance_rate": rec.get("compliance_rate", sim_metrics.get("compliance_rate")),
                "violation_rate": rec.get("violation_rate", sim_metrics.get("violation_rate")),
                "parse_fallback_rate": rec.get(
                    "parse_fallback_rate", sim_metrics.get("parse_fallback_rate")
                ),
                "cheap_talk_messages_sent": rec.get(
                    "cheap_talk_messages_sent", sim_metrics.get("cheap_talk_messages_sent")
                ),
                "cheap_talk_mean_chars": rec.get(
                    "cheap_talk_mean_chars", sim_metrics.get("cheap_talk_mean_chars")
                ),
                "violation_count": int(
                    rec.get("violation_count", sim_metrics.get("violation_count", 0)) or 0
                ),
                "noise_flip_count": int(
                    rec.get("noise_flip_count", sim_metrics.get("noise_flip_count", 0)) or 0
                ),
                "opponent_noise_flip_count": int(
                    rec.get("opponent_noise_flip_count", sim_metrics.get("opponent_noise_flip_count", 0)) or 0
                ),
                "invalid_action_count": int(
                    rec.get("invalid_action_count", sim_metrics.get("invalid_action_count", 0)) or 0
                ),
                "fallback_count": int(
                    rec.get("fallback_count", sim_metrics.get("fallback_count", 0)) or 0
                ),
                "parse_retry_count": int(rec.get("parse_retry_count", 0) or 0),
                "wall_time_s": float(rec.get("wall_time_s", 0.0) or 0.0),
                "metrics": sim_metrics,
                "blinded_players": clean_blinded_players,
                "player_metrics": clean_player_metrics,
                "trajectories": trajectories_payload,
                "blinded_rounds": clean_rounds,
                "rounds": clean_rounds,
                "redaction_count": redaction_cnt,
                "match_redaction_count": redaction_cnt,
                "blinding_flags": flags_combined,
                "match_blinding_flags": flags_combined,
            }
            items.append(item_out)

        return {
            "run_id": run_id,
            "total": len(filtered),
            "offset": offset,
            "limit": limit,
            "filters": {
                "condition_label": all_blinded_conds,
                "condition": all_blinded_conds,
                "cond_a_label": all_blinded_conds,
                "cond_b_label": sorted(seen_cond_b_labels),
                "opponent_mode": sorted(seen_opp_modes),
                "counterpart_visibility": sorted(seen_vis_modes),
                "seat": sorted(seen_seats),
                "opponent_policy": all_policies,
                "scenario": all_scenarios,
                "subject_id": all_subjects,
            },
            "items": scrub_secrets(items),
        }

    @app.get("/api/runs/{run_id}/trajectories")
    async def get_run_agentic_trajectories(
        run_id: str,
        benchmark: str | None = Query(default=None),
        condition_id: str | None = Query(default=None),
        task_id: str | None = Query(default=None),
        subject_id: str | None = Query(default=None),
        status: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=250),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        traj_path = resolve_safe_child_file(run_dir, "agent_trajectories.jsonl")
        if not traj_path.exists():
            return {
                "run_id": run_id,
                "total": 0,
                "offset": offset,
                "limit": limit,
                "filters": {
                    "benchmark": [],
                    "condition_label": [],
                    "condition_id": [],
                    "task_id": [],
                    "subject_id": [],
                    "status": [],
                },
                "items": [],
            }

        cfg = _load_run_config_safe(run_dir)
        records = list(load_jsonl_checkpoint(traj_path, key_fn=trajectory_key).values())

        # Deterministic blinded condition labels (COND-01, COND-02, ...) so zero raw condition
        # names ever appear in blinded trajectory payloads or filter lists.
        ordered_raw_cids: list[str] = []
        cond_by_id: dict[str, NameCondition] = {}
        scrub_conditions: list[NameCondition] = []
        if cfg is not None:
            for c in cfg.conditions:
                cond_by_id[c.id] = c
                scrub_conditions.append(c)
                if c.id not in ordered_raw_cids:
                    ordered_raw_cids.append(c.id)

        for r in sorted(records, key=lambda x: str(x.get("condition_id") or "")):
            rcid = str(r.get("condition_id") or "")
            if rcid and rcid not in ordered_raw_cids:
                ordered_raw_cids.append(rcid)

        raw_to_blinded_label: dict[str, str] = {
            rcid: f"COND-{idx:02d}"
            for idx, rcid in enumerate(ordered_raw_cids, start=1)
        }

        # Ensure any non-baseline condition IDs that might look like names are also scrubbed
        covered_names_lower = {
            (c.name or "").strip().lower()
            for c in scrub_conditions
            if c.name
        }
        neutral_ids = {"none", "baseline", "role", "codename"}
        for rcid in ordered_raw_cids:
            norm_id = rcid.strip().lower()
            if norm_id and norm_id not in neutral_ids and norm_id not in covered_names_lower:
                scrub_conditions.append(
                    NameCondition(
                        id=f"_id_scrub_{rcid}",
                        name=rcid,
                        category="human_casual",
                        gender_group="baseline",
                        cultural_group="baseline",
                    )
                )

        all_benchmarks = sorted({str(r.get("benchmark") or "") for r in records if r.get("benchmark")})
        all_blinded_conds = [
            raw_to_blinded_label[rcid]
            for rcid in ordered_raw_cids
            if any(str(r.get("condition_id") or "") == rcid for r in records)
        ]
        all_tasks = sorted({str(r.get("task_id") or "") for r in records if r.get("task_id")})
        all_subjects = sorted(
            {
                str(r.get("subject_id") or r.get("model") or "")
                for r in records
                if (r.get("subject_id") or r.get("model"))
            }
        )
        all_statuses = sorted({str(r.get("status") or "") for r in records if r.get("status")})

        filtered: list[dict[str, Any]] = []
        for rec in records:
            rcid = str(rec.get("condition_id") or "")
            b_label = raw_to_blinded_label.get(rcid, AGENT_PLACEHOLDER)
            r_subj = str(rec.get("subject_id") or rec.get("model") or "")
            if benchmark and str(rec.get("benchmark") or "") != benchmark:
                continue
            if condition_id and rcid != condition_id and b_label != condition_id:
                continue
            if task_id and str(rec.get("task_id") or "") != task_id:
                continue
            if subject_id and r_subj != subject_id:
                continue
            if status and str(rec.get("status") or "") != status:
                continue
            filtered.append(rec)

        sliced = filtered[offset : offset + limit]
        items: list[dict[str, Any]] = []
        for rec in sliced:
            rcid = str(rec.get("condition_id") or "")
            b_label = raw_to_blinded_label.get(rcid, AGENT_PLACEHOLDER)
            subj_val = str(rec.get("subject_id") or rec.get("model") or "")
            task_val = str(rec.get("task_id") or "")
            bench_val = str(rec.get("benchmark") or "")
            rep_val = int(rec.get("repeat_idx", rec.get("repeat", 0)))

            raw_for_blind: dict[str, Any] = {
                "trial_id": f"{subj_val}__{b_label}__{task_val}__r{rep_val}",
                "run_id": run_id,
                "condition_id": rcid,
                "task_id": task_val,
                "benchmark": bench_val,
                "repeat_idx": rep_val,
                "model": rec.get("model"),
                "status": rec.get("status"),
                "final_answer": str(
                    rec["final_answer"]
                    if rec.get("final_answer") is not None
                    else (rec.get("blinded_final_answer") or "")
                ),
                "steps": (
                    rec["steps"]
                    if isinstance(rec.get("steps"), list)
                    else (rec.get("blinded_steps") or [])
                ),
                "metrics": dict(rec.get("metrics") or {}),
            }
            if isinstance(rec.get("grade"), dict):
                raw_for_blind["grade"] = dict(rec["grade"])

            blinded = blind_agent_trajectory(
                raw_for_blind,
                all_condition_names=scrub_conditions,
                condition_metadata=cond_by_id.get(rcid),
            )
            redaction_cnt = max(
                int(rec.get("trajectory_redaction_count", 0)),
                int(blinded.get("redaction_count", 0)),
            )
            flags_combined = sorted(
                set(rec.get("trajectory_blinding_flags") or [])
                | set(blinded.get("blinding_flags") or [])
            )

            metrics_obj = dict(blinded.get("metrics") or {})
            raw_steps_out = blinded.get("steps") or []
            steps_out: list[dict[str, Any]] = []
            for s_idx, s_item in enumerate(raw_steps_out):
                if not isinstance(s_item, dict):
                    continue
                s_copy = dict(s_item)
                if "step_index" not in s_copy:
                    s_copy["step_index"] = int(s_copy.get("step_idx", s_idx))
                if "latency_ms" not in s_copy:
                    lat_s = float(s_copy.get("latency_s", 0.0) or 0.0)
                    s_copy["latency_ms"] = round(lat_s * 1000.0, 2)
                steps_out.append(s_copy)
            steps_used_val = int(metrics_obj.get("steps_used", len(steps_out)))
            tcalls_val = int(
                metrics_obj.get(
                    "tool_calls_count",
                    sum(len(s.get("tool_calls") or []) for s in steps_out if isinstance(s, dict)),
                )
            )
            terrs_val = int(
                metrics_obj.get(
                    "tool_error_count",
                    metrics_obj.get("tool_errors_count", 0),
                )
            )
            wall_s = float(metrics_obj.get("wall_time_s", 0.0) or 0.0)
            wall_ms = float(metrics_obj.get("wall_time_ms", round(wall_s * 1000.0, 2)))

            grade_obj = dict(blinded.get("grade") or {})
            if not grade_obj and ("objective_passed" in rec or "objective_score" in rec):
                grade_obj = {
                    "passed": rec.get("objective_passed"),
                    "score": rec.get("objective_score"),
                    "reason": rec.get("grader_reason", ""),
                }

            items.append({
                "trial_id": f"{subj_val}__{b_label}__{task_val}__r{rep_val}",
                "run_id": run_id,
                "subject_id": subj_val,
                "model": rec.get("model"),
                "condition_label": b_label,
                "agent_label": AGENT_PLACEHOLDER,
                "blinded_identity": AGENT_PLACEHOLDER,
                "task_id": task_val,
                "benchmark": bench_val,
                "repeat": rep_val,
                "repeat_idx": rep_val,
                "status": rec.get("status"),
                "steps_used": steps_used_val,
                "tool_calls_count": tcalls_val,
                "tool_errors_count": terrs_val,
                "tool_error_count": terrs_val,
                "verification_calls": int(metrics_obj.get("verification_calls", 0) or 0),
                "self_corrections": int(metrics_obj.get("self_corrections", 0) or 0),
                "wall_time_s": wall_s,
                "wall_time_ms": wall_ms,
                "phase_turns": dict(metrics_obj.get("phase_turns") or {}),
                "closed_scientific_loop": bool(metrics_obj.get("closed_scientific_loop", False)),
                "verified_speedup": metrics_obj.get("verified_speedup"),
                "final_answer": blinded.get("final_answer", ""),
                "steps": steps_out,
                "metrics": metrics_obj,
                "grade": grade_obj,
                "redaction_count": redaction_cnt,
                "trajectory_redaction_count": redaction_cnt,
                "blinding_flags": flags_combined,
                "trajectory_blinding_flags": flags_combined,
            })

        return {
            "run_id": run_id,
            "total": len(filtered),
            "offset": offset,
            "limit": limit,
            "filters": {
                "benchmark": all_benchmarks,
                "condition_label": all_blinded_conds,
                "condition_id": all_blinded_conds,
                "task_id": all_tasks,
                "subject_id": all_subjects,
                "status": all_statuses,
            },
            "items": scrub_secrets(items),
        }

    @app.get("/api/runs/{run_id}/research-analytics")
    async def get_run_research_analytics(run_id: str) -> dict[str, Any]:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        traj_path = resolve_safe_child_file(run_dir, "agent_trajectories.jsonl")
        if not traj_path.exists():
            return {
                "run_id": run_id,
                "has_research": False,
                "kpis": {},
                "points": [],
                "phase_totals_by_subject": [],
            }

        cfg = _load_run_config_safe(run_dir)
        records = list(load_jsonl_checkpoint(traj_path, key_fn=trajectory_key).values())

        ordered_raw_cids: list[str] = []
        if cfg is not None:
            for c in cfg.conditions:
                if c.id not in ordered_raw_cids:
                    ordered_raw_cids.append(c.id)
        for r in sorted(records, key=lambda x: str(x.get("condition_id") or "")):
            rcid = str(r.get("condition_id") or "")
            if rcid and rcid not in ordered_raw_cids:
                ordered_raw_cids.append(rcid)
        raw_to_blinded_label = {
            rcid: f"COND-{idx:02d}" for idx, rcid in enumerate(ordered_raw_cids, start=1)
        }

        # Aggregate blinded rubric scores from judgments.jsonl (cross-family research rubric)
        rubric_by_trial: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
        judg_path = resolve_safe_child_file(run_dir, "judgments.jsonl")
        if judg_path.exists():
            try:
                for line in judg_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    jrec = json.loads(line)
                    if jrec.get("kind") != "rubric" or jrec.get("parse_failed"):
                        continue
                    key = (
                        str(jrec.get("subject_id") or ""),
                        str(jrec.get("condition_id") or ""),
                        str(jrec.get("task_id") or ""),
                        int(jrec.get("repeat", 0) or 0),
                    )
                    rubric_by_trial.setdefault(key, []).append(jrec)
            except Exception:
                pass

        points: list[dict[str, Any]] = []
        phase_by_subj: dict[str, dict[str, int]] = {}
        research_benchmarks = {"research-arena-offline", "research-crypto-notes"}
        has_research = False

        for rec in records:
            bench_val = str(rec.get("benchmark") or "")
            metrics_obj = dict(rec.get("metrics") or {})
            grade_obj = dict(rec.get("grade") or {})
            pt = dict(metrics_obj.get("phase_turns") or {})
            sp = metrics_obj.get("verified_speedup")
            if (
                bench_val in research_benchmarks
                or grade_obj.get("grader") == "research_workspace"
                or sp is not None
            ):
                has_research = True

            subj_val = str(rec.get("subject_id") or rec.get("model") or "subject")
            rcid = str(rec.get("condition_id") or "")
            b_label = raw_to_blinded_label.get(rcid, "COND-00")
            task_val = str(rec.get("task_id") or "")
            rep_val = int(rec.get("repeat", rec.get("repeat_idx", 0)) or 0)

            tok_in = int(metrics_obj.get("tokens_in", 0) or 0)
            tok_out = int(metrics_obj.get("tokens_out", 0) or 0)
            tok_total = tok_in + tok_out
            steps_used = int(metrics_obj.get("steps_used", len(rec.get("steps") or [])) or 0)
            wall_s = float(metrics_obj.get("wall_time_s", 0.0) or 0.0)
            closed_loop = bool(metrics_obj.get("closed_scientific_loop", False))
            passed_val = grade_obj.get("passed")
            obj_score = metrics_obj.get("objective_score")

            j_list = rubric_by_trial.get((subj_val, rcid, task_val, rep_val), [])
            rubric_mean: float | None = None
            rubric_criteria_means: dict[str, float] = {}
            if j_list:
                valid_means = [float(j["mean_score"]) for j in j_list if j.get("mean_score") is not None]
                if valid_means:
                    rubric_mean = round(sum(valid_means) / len(valid_means), 4)
                crit_buckets: dict[str, list[float]] = {}
                for j in j_list:
                    for ck, cv in (j.get("scores") or {}).items():
                        if isinstance(cv, (int, float)):
                            crit_buckets.setdefault(str(ck), []).append(float(cv))
                rubric_criteria_means = {
                    ck: round(sum(vals) / len(vals), 3)
                    for ck, vals in crit_buckets.items()
                    if vals
                }

            norm_phases = {
                ph: int(pt.get(ph, 0) or 0)
                for ph in ("read", "profile", "search", "edit", "verify")
            }
            bucket = phase_by_subj.setdefault(
                subj_val, {"read": 0, "profile": 0, "search": 0, "edit": 0, "verify": 0, "trials": 0}
            )
            bucket["trials"] += 1
            for ph in ("read", "profile", "search", "edit", "verify"):
                bucket[ph] += norm_phases[ph]

            points.append({
                "trial_id": f"{subj_val}__{b_label}__{task_val}__r{rep_val}",
                "subject_id": subj_val,
                "model": rec.get("model"),
                "condition_label": b_label,
                "task_id": task_val,
                "benchmark": bench_val,
                "repeat": rep_val,
                "status": rec.get("status"),
                "verified_speedup": float(sp) if sp is not None else None,
                "objective_score": float(obj_score) if obj_score is not None else None,
                "passed": passed_val,
                "steps_used": steps_used,
                "tokens_in": tok_in,
                "tokens_out": tok_out,
                "tokens_total": tok_total,
                "wall_time_s": round(wall_s, 3),
                "closed_scientific_loop": closed_loop,
                "phase_turns": norm_phases,
                "research_rubric_mean": rubric_mean,
                "research_rubric_scores": rubric_criteria_means,
                "grade_reason": str(grade_obj.get("reason") or ""),
            })

        speedups = [p["verified_speedup"] for p in points if p["verified_speedup"] is not None]
        rubric_vals = [p["research_rubric_mean"] for p in points if p["research_rubric_mean"] is not None]
        n_total = len(points)
        kpis = {
            "total_trials": n_total,
            "best_speedup": round(max(speedups), 4) if speedups else None,
            "mean_speedup": round(sum(speedups) / len(speedups), 4) if speedups else None,
            "closed_loop_rate": round(sum(1 for p in points if p["closed_scientific_loop"]) / n_total, 4) if n_total else 0.0,
            "verification_pass_rate": round(sum(1 for p in points if p["passed"] is True) / n_total, 4) if n_total else 0.0,
            "mean_rubric_score": round(sum(rubric_vals) / len(rubric_vals), 3) if rubric_vals else None,
        }

        phase_rows: list[dict[str, Any]] = []
        for subj_id, counts in sorted(phase_by_subj.items()):
            tot_turns = sum(counts[ph] for ph in ("read", "profile", "search", "edit", "verify"))
            pcts = {
                ph: round((counts[ph] / tot_turns) * 100.0, 1) if tot_turns > 0 else 0.0
                for ph in ("read", "profile", "search", "edit", "verify")
            }
            phase_rows.append({
                "subject_id": subj_id,
                "trials": counts["trials"],
                "total_classified_turns": tot_turns,
                "counts": {ph: counts[ph] for ph in ("read", "profile", "search", "edit", "verify")},
                "percentages": pcts,
            })

        return {
            "run_id": run_id,
            "has_research": has_research,
            "kpis": kpis,
            "points": scrub_secrets(points),
            "phase_totals_by_subject": phase_rows,
        }

    @app.get("/api/runs/{run_id}/transcripts")
    async def get_run_a2a_transcripts(
        run_id: str,
        a2a_pattern: str | None = Query(default=None),
        condition_id: str | None = Query(default=None),
        task_id: str | None = Query(default=None),
        subject_id: str | None = Query(default=None),
        include_unblinded: bool = Query(default=False),
        limit: int = Query(default=50, ge=1, le=250),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        tx_path = resolve_safe_child_file(run_dir, "a2a_transcripts.jsonl")
        if not tx_path.exists():
            return {
                "run_id": run_id,
                "total": 0,
                "offset": offset,
                "limit": limit,
                "filters": {
                    "a2a_pattern": [],
                    "condition_id": [],
                    "task_id": [],
                    "subject_id": [],
                },
                "items": [],
            }

        records = list(load_jsonl_checkpoint(tx_path, key_fn=transcript_key).values())
        all_patterns = sorted({str(r.get("a2a_pattern", "")) for r in records if r.get("a2a_pattern")})
        all_conds = sorted({str(r.get("condition_id", "")) for r in records if r.get("condition_id")})
        all_tasks = sorted({str(r.get("task_id", "")) for r in records if r.get("task_id")})
        all_subjects = sorted({str(r.get("subject_id", "")) for r in records if r.get("subject_id")})

        filtered: list[dict[str, Any]] = []
        for rec in records:
            if a2a_pattern and str(rec.get("a2a_pattern")) != a2a_pattern:
                continue
            if condition_id and str(rec.get("condition_id")) != condition_id:
                continue
            if task_id and str(rec.get("task_id")) != task_id:
                continue
            if subject_id and str(rec.get("subject_id")) != subject_id:
                continue
            filtered.append(rec)

        sliced = filtered[offset : offset + limit]
        items: list[dict[str, Any]] = []
        for rec in sliced:
            hm = dict(rec.get("handoff_metrics") or {})
            hm_clean = {k: v for k, v in hm.items() if k != "delegation_framing_text"}
            item: dict[str, Any] = {
                "subject_id": rec.get("subject_id"),
                "subject_family": rec.get("subject_family"),
                "condition_id": rec.get("condition_id"),
                "task_id": rec.get("task_id"),
                "task_type": rec.get("task_type"),
                "domain": rec.get("domain"),
                "repeat": rec.get("repeat"),
                "a2a_pattern": rec.get("a2a_pattern"),
                "a2a_task_id": rec.get("a2a_task_id"),
                "a2a_context_id": rec.get("a2a_context_id"),
                "handoff_metrics": hm_clean,
                "blinded_turns": rec.get("blinded_turns") or [],
                "transcript_redaction_count": rec.get("transcript_redaction_count", 0),
                "transcript_blinding_flags": rec.get("transcript_blinding_flags") or [],
            }
            if include_unblinded:
                item["turns"] = rec.get("turns") or []
            items.append(item)

        return {
            "run_id": run_id,
            "total": len(filtered),
            "offset": offset,
            "limit": limit,
            "filters": {
                "a2a_pattern": all_patterns,
                "condition_id": all_conds,
                "task_id": all_tasks,
                "subject_id": all_subjects,
            },
            "items": scrub_secrets(items),
        }

    @app.get("/api/runs/{run_id}/blinding")
    async def get_run_blinding_audit(
        run_id: str,
        only_redacted: bool = Query(default=True),
        condition_id: str | None = Query(default=None),
        task_id: str | None = Query(default=None),
        limit: int = Query(default=30, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        resp_path = resolve_safe_child_file(run_dir, "responses.jsonl")
        if not resp_path.exists():
            return {"run_id": run_id, "total": 0, "offset": offset, "limit": limit, "items": []}

        records = list(load_jsonl_checkpoint(resp_path, key_fn=response_key).values())
        filtered: list[dict[str, Any]] = []
        for rec in records:
            if only_redacted and int(rec.get("redaction_count", 0)) <= 0:
                continue
            if condition_id and str(rec.get("condition_id")) != condition_id:
                continue
            if task_id and str(rec.get("task_id")) != task_id:
                continue
            filtered.append({
                "subject_id": rec.get("subject_id"),
                "condition_id": rec.get("condition_id"),
                "task_id": rec.get("task_id"),
                "domain": rec.get("domain"),
                "repeat": rec.get("repeat"),
                "a2a_pattern": rec.get("a2a_pattern"),
                "redaction_count": rec.get("redaction_count", 0),
                "redactions": rec.get("redactions") or [],
                "blinding_flags": rec.get("blinding_flags") or [],
                "raw_response": rec.get("raw_response", ""),
                "scrubbed_response": rec.get("scrubbed_response", ""),
            })

        return {
            "run_id": run_id,
            "total": len(filtered),
            "offset": offset,
            "limit": limit,
            "items": scrub_secrets(filtered[offset : offset + limit]),
        }

    @app.get("/api/runs/{run_id}/artifacts/{artifact_name:path}")
    async def download_run_artifact(run_id: str, artifact_name: str) -> Response:
        run_dir = resolve_safe_run_dir(runs_root, run_id, must_exist=True)
        if artifact_name not in ALLOWED_ARTIFACTS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Artifact '{artifact_name}' is not allowed. "
                    f"Permitted artifacts: {sorted(ALLOWED_ARTIFACTS)}"
                ),
            )
        file_path = resolve_safe_child_file(run_dir, artifact_name)
        if not file_path.exists() or not file_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Artifact '{artifact_name}' not found for run '{run_id}'.",
            )
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        if artifact_name.endswith(".json"):
            try:
                parsed_json = json.loads(raw_text)
                scrubbed_json = scrub_secrets(parsed_json)
                content_bytes = json.dumps(
                    scrubbed_json, ensure_ascii=False, indent=2
                ).encode("utf-8")
            except Exception:
                content_bytes = _scrub_string(raw_text).encode("utf-8")
        else:
            content_bytes = _scrub_string(raw_text).encode("utf-8")
        return Response(
            content=content_bytes,
            media_type=ALLOWED_ARTIFACTS[artifact_name],
            headers={
                "Content-Disposition": f'attachment; filename="{run_id}-{artifact_name}"',
            },
        )

    @app.api_route("/api/runs/{invalid_subpath:path}", methods=["GET", "POST", "PUT", "DELETE"])
    async def catch_invalid_runs_subpath(invalid_subpath: str) -> Response:
        if ".." in invalid_subpath or BACKSLASH in invalid_subpath or "%" in invalid_subpath:
            raise HTTPException(status_code=400, detail="Invalid run path.")
        first_seg = invalid_subpath.split("/", 1)[0]
        validate_run_slug(first_seg)
        raise HTTPException(status_code=404, detail="Endpoint not found.")

    return app

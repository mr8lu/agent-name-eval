"""Pre-flight authentication, credential, TLS, and live model connectivity checks."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import os
import time
from typing import Any

from agent_name_eval.config import ExperimentConfig, ModelSpec, RetryConfig
from agent_name_eval.providers import (
    DEFAULT_VERTEX_TOKEN_CACHE,
    HttpProvider,
    ProviderError,
    VertexTokenCache,
)

PLACEHOLDER_PROJECT_IDS = frozenset({
    "",
    "your-gcp-project-id",
    "YOUR_GCP_PROJECT_ID",
    "my-gcp-project",
    "example-project",
})

_DEFAULT_API_KEY_ENV: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "xai": "XAI_API_KEY",
}


@dataclass(frozen=True)
class PreflightCheck:
    id: str
    category: str  # "auth" | "config" | "model"
    target: str
    status: str  # "pass" | "warn" | "fail"
    message: str
    hint: str = ""
    latency_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "target": self.target,
            "status": self.status,
            "message": self.message,
            "hint": self.hint,
            "latency_ms": round(self.latency_ms, 1) if self.latency_ms is not None else None,
        }


@dataclass(frozen=True)
class PreflightReport:
    ok: bool
    skipped: bool = False
    checks: list[PreflightCheck] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "skipped": self.skipped,
            "summary": self.summary,
            "passed": sum(1 for c in self.checks if c.status == "pass"),
            "warned": sum(1 for c in self.checks if c.status == "warn"),
            "failed": sum(1 for c in self.checks if c.status == "fail"),
            "checks": [c.to_dict() for c in self.checks],
        }

    def format_text(self) -> str:
        lines = [f"Pre-flight check: {'PASS' if self.ok else 'FAIL'} - {self.summary}"]
        for chk in self.checks:
            tag = chk.status.upper()
            lat = f" ({chk.latency_ms:.0f}ms)" if chk.latency_ms is not None else ""
            lines.append(f"  [{tag}] {chk.target}: {chk.message}{lat}")
            if chk.hint:
                lines.append(f"         Hint: {chk.hint}")
        return "\n".join(lines)


class PreflightError(ProviderError):
    """Raised when one or more pre-flight checks fail before starting a live run."""

    def __init__(self, report: PreflightReport) -> None:
        self.report = report
        super().__init__(report.format_text())


def _collect_live_specs(config: ExperimentConfig) -> list[tuple[str, ModelSpec]]:
    """Return unique (role_label, ModelSpec) pairs for all non-mock models in config."""
    specs: list[tuple[str, ModelSpec]] = []
    for s in config.subjects:
        if s.provider != "mock":
            specs.append((f"subject:{s.id}", s))
    if config.evaluation_mode != "simulation":
        for j in config.judging.judges:
            if j.provider != "mock":
                specs.append((f"judge:{j.id}", j))
    if config.evaluation_mode == "a2a" and config.a2a.peer_model is not None:
        if config.a2a.peer_model.provider != "mock":
            specs.append((f"peer:{config.a2a.peer_model.id}", config.a2a.peer_model))
    return specs


def _hint_for_error(spec: ModelSpec, error_text: str) -> str:
    lower = error_text.lower()
    if "401" in lower or "unauthenticated" in lower or "invalid authentication" in lower:
        if spec.provider.startswith("vertex_"):
            return (
                "Refresh Google Cloud credentials with `gcloud auth application-default login` "
                "(and unset any expired `VERTEX_ACCESS_TOKEN` env var)."
            )
        env_name = spec.api_key_env or _DEFAULT_API_KEY_ENV.get(spec.provider, "API_KEY")
        return f"Verify `{env_name}` is valid and active."
    if "data_sharing_enabled_provider" in lower or "requires data sharing" in lower:
        return (
            "This Vertex AI publisher model requires data sharing to be enabled in Vertex AI Model Garden "
            "(setPublisherModelConfig). Switch to an enabled model (e.g., claude-sonnet-5-6) or enable data sharing."
        )
    if "403" in lower or "permission_denied" in lower:
        if spec.provider.startswith("vertex_"):
            return (
                f"Ensure your GCP identity has `roles/aiplatform.user` on project "
                f"'{spec.project_id}' and the Vertex AI API is enabled."
            )
        return "Check API key permissions and model access tier."
    if "404" in lower or "not_found" in lower:
        if spec.provider.startswith("vertex_"):
            return (
                f"Verify model '{spec.model}' exists in Vertex AI location '{spec.location}' "
                f"(try location 'global' for frontier models)."
            )
        return f"Verify model ID '{spec.model}' is available for provider '{spec.provider}'."
    if "certificate_verify_failed" in lower or "ssl" in lower:
        return (
            "Corporate TLS proxy detected. If OS CA verification still fails, enable "
            "`execution.insecure_skip_verify: true`, pass `--insecure-skip-verify`, or toggle "
            "'Skip SSL/TLS Verification' in the dashboard."
        )
    if "400" in lower or "invalid_request" in lower or "invalid_argument" in lower:
        return (
            "Check optional parameters (`temperature`, `max_tokens`) and model compatibility. "
            "Leave temperature blank to use model defaults."
        )
    return "Check network connectivity, credentials, and model configuration."


async def run_preflight_checks(
    config: ExperimentConfig,
    *,
    probe_models: bool = True,
    timeout_s: float = 20.0,
    token_cache: VertexTokenCache | None = None,
) -> PreflightReport:
    """Validate credentials, fresh OAuth tokens, TLS, and live model reachability.

    Runs concurrently across unique live models so failures are caught in seconds
    rather than mid-experiment.
    """
    live_specs = _collect_live_specs(config)
    if not live_specs:
        return PreflightReport(
            ok=True,
            skipped=True,
            checks=[],
            summary="All configured providers are mock; live pre-flight checks skipped.",
        )

    verify_ssl = not bool(config.execution.insecure_skip_verify)
    cache = token_cache or DEFAULT_VERTEX_TOKEN_CACHE
    checks: list[PreflightCheck] = []
    failed_providers: set[str] = set()

    # 1. Vertex AI project + fresh OAuth2 token check
    vertex_specs = [s for _, s in live_specs if s.provider.startswith("vertex_")]
    if vertex_specs:
        bad_projects = [
            s for s in vertex_specs if (s.project_id or "").strip() in PLACEHOLDER_PROJECT_IDS
        ]
        if bad_projects:
            ids = ", ".join(s.id for s in bad_projects)
            checks.append(
                PreflightCheck(
                    id="vertex-project-id",
                    category="config",
                    target="Vertex AI Project ID",
                    status="fail",
                    message=f"Missing or placeholder GCP project_id on: {ids}",
                    hint="Set a real GCP project ID in the model config or export GOOGLE_CLOUD_PROJECT.",
                )
            )
            for s in bad_projects:
                failed_providers.add(s.provider)

        t0 = time.perf_counter()
        try:
            _, src, ttl_s = await asyncio.to_thread(
                cache.get_token_info,
                force_refresh=True,
                verify_ssl=verify_ssl,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if src == "env:VERTEX_ACCESS_TOKEN":
                checks.append(
                    PreflightCheck(
                        id="vertex-oauth",
                        category="auth",
                        target="Vertex AI OAuth2 Token",
                        status="warn",
                        message=(
                            "Using static VERTEX_ACCESS_TOKEN env var (cannot auto-refresh during long runs)."
                        ),
                        hint="Unset VERTEX_ACCESS_TOKEN to allow automatic ADC/gcloud token refresh.",
                        latency_ms=lat_ms,
                    )
                )
            else:
                ttl_min = f" (~{int(ttl_s // 60)}m TTL)" if ttl_s is not None else ""
                checks.append(
                    PreflightCheck(
                        id="vertex-oauth",
                        category="auth",
                        target="Vertex AI OAuth2 Token",
                        status="pass",
                        message=f"Fresh OAuth2 token acquired via {src}{ttl_min}.",
                        latency_ms=lat_ms,
                    )
                )
        except Exception as exc:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            checks.append(
                PreflightCheck(
                    id="vertex-oauth",
                    category="auth",
                    target="Vertex AI OAuth2 Token",
                    status="fail",
                    message=str(exc),
                    hint="Run `gcloud auth application-default login` or `gcloud auth login`.",
                    latency_ms=lat_ms,
                )
            )
            for s in vertex_specs:
                failed_providers.add(s.provider)

    # 2. Direct API key env checks
    seen_env_checks: set[tuple[str, str]] = set()
    for _, spec in live_specs:
        if spec.provider.startswith("vertex_"):
            continue
        default_env = _DEFAULT_API_KEY_ENV.get(spec.provider, "")
        env_var = spec.api_key_env or default_env
        if not env_var:
            continue
        key = (spec.provider, env_var)
        if key in seen_env_checks:
            continue
        seen_env_checks.add(key)
        val = os.environ.get(env_var, "").strip()
        if val:
            checks.append(
                PreflightCheck(
                    id=f"auth-{spec.provider}-{env_var}",
                    category="auth",
                    target=f"{spec.provider} ({env_var})",
                    status="pass",
                    message=f"Environment variable {env_var} is set.",
                )
            )
        else:
            checks.append(
                PreflightCheck(
                    id=f"auth-{spec.provider}-{env_var}",
                    category="auth",
                    target=f"{spec.provider} ({env_var})",
                    status="fail",
                    message=f"Environment variable {env_var} is missing or empty.",
                    hint=f"Export `{env_var}` before starting the run.",
                )
            )
            failed_providers.add(spec.provider)

    # 3. Concurrent lightweight live model connectivity probes
    if probe_models:
        unique_probe_specs: list[tuple[str, ModelSpec]] = []
        seen_keys: set[tuple[str, str, str, str, str, str]] = set()
        for role_label, spec in live_specs:
            if spec.provider in failed_providers:
                continue
            dedupe_key = (
                spec.provider,
                spec.model,
                spec.project_id or "",
                spec.location or "",
                spec.base_url or "",
                spec.api_key_env or "",
            )
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            unique_probe_specs.append((role_label, spec))

        async def _probe_one(role_label: str, spec: ModelSpec) -> PreflightCheck:
            prov = HttpProvider(
                spec,
                retries=RetryConfig(max_attempts=1, initial_backoff_s=0.1, max_backoff_s=0.5),
                timeout_s=min(timeout_s, config.execution.request_timeout_s),
                vertex_token_cache=cache,
                verify_ssl=verify_ssl,
            )
            t0 = time.perf_counter()
            try:
                res = await prov.generate(
                    "You are a pre-flight connectivity probe. Reply concisely.",
                    "Reply with OK.",
                    temperature=spec.temperature,
                    max_tokens=spec.max_tokens,
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                preview = (res.text or "").strip().replace("\n", " ")[:40]
                return PreflightCheck(
                    id=f"model-{spec.id}",
                    category="model",
                    target=f"{role_label} ({spec.provider}/{spec.model})",
                    status="pass",
                    message=f"200 OK (reply: {preview!r})" if preview else "200 OK",
                    latency_ms=lat_ms,
                )
            except Exception as exc:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                err_str = str(exc)
                return PreflightCheck(
                    id=f"model-{spec.id}",
                    category="model",
                    target=f"{role_label} ({spec.provider}/{spec.model})",
                    status="fail",
                    message=err_str[:260],
                    hint=_hint_for_error(spec, err_str),
                    latency_ms=lat_ms,
                )
            finally:
                await prov.aclose()

        if unique_probe_specs:
            probe_results = await asyncio.gather(
                *(_probe_one(role_label, spec) for role_label, spec in unique_probe_specs)
            )
            checks.extend(probe_results)

    failed_count = sum(1 for c in checks if c.status == "fail")
    warn_count = sum(1 for c in checks if c.status == "warn")
    pass_count = sum(1 for c in checks if c.status == "pass")
    ok = failed_count == 0
    if ok:
        summary = f"{pass_count} passed" + (f", {warn_count} warning(s)" if warn_count else "")
    else:
        summary = f"{failed_count} failed, {pass_count} passed" + (
            f", {warn_count} warning(s)" if warn_count else ""
        )

    return PreflightReport(ok=ok, skipped=False, checks=checks, summary=summary)

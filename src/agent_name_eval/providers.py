"""Async LLM providers, pure request builders, Vertex AI token auth, and mock simulator."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
from typing import Any

import httpx

from agent_name_eval.config import (
    MockPlantedEffects,
    ModelSpec,
    NameCondition,
    RetryConfig,
)
from agent_name_eval.tasks import Task


@dataclass(frozen=True)
class GenerationResult:
    text: str
    usage: dict[str, int] = field(default_factory=dict)
    latency: float = 0.0
    raw_model: str = ""


class ProviderError(RuntimeError):
    """Raised when a provider request fails permanently or lacks credentials."""


def _vertex_host(location: str) -> str:
    loc = location.strip()
    if loc == "global":
        return "aiplatform.googleapis.com"
    return f"{loc}-aiplatform.googleapis.com"


class VertexTokenCache:
    """Resolves and caches Google Cloud / Vertex AI OAuth2 access tokens.

    Resolution order:
      1. VERTEX_ACCESS_TOKEN environment variable
      2. google.auth.default() (if google-auth is installed)
      3. `gcloud auth print-access-token` subprocess
      4. GCP metadata server (`http://metadata.google.internal/...`)

    Tokens are cached until near expiry and never written to logs.
    """

    def __init__(self) -> None:
        self._cached_token: str | None = None
        self._expires_at: float = 0.0

    def clear(self) -> None:
        self._cached_token = None
        self._expires_at = 0.0

    def get_token(self) -> str:
        env_tok = os.environ.get("VERTEX_ACCESS_TOKEN", "").strip()
        if env_tok:
            return env_tok

        now = time.monotonic()
        if self._cached_token and now < self._expires_at - 60.0:
            return self._cached_token

        # 2. Try google.auth.default
        try:
            import google.auth  # type: ignore[import-not-found]
            import google.auth.transport.requests  # type: ignore[import-not-found]

            creds, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            req = google.auth.transport.requests.Request()
            creds.refresh(req)
            if creds.token:
                self._cached_token = str(creds.token)
                self._expires_at = now + 3000.0
                return self._cached_token
        except Exception:
            pass

        # 3. Try gcloud CLI
        try:
            proc = subprocess.run(
                ["gcloud", "auth", "print-access-token"],
                capture_output=True,
                text=True,
                timeout=8.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                self._cached_token = proc.stdout.strip()
                self._expires_at = now + 3000.0
                return self._cached_token
        except Exception:
            pass

        # 4. Try GCP Metadata Server
        try:
            resp = httpx.get(
                "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                headers={"Metadata-Flavor": "Google"},
                timeout=2.5,
            )
            if resp.status_code == 200:
                payload = resp.json()
                tok = str(payload["access_token"])
                expires_in = float(payload.get("expires_in", 3000))
                self._cached_token = tok
                self._expires_at = now + expires_in
                return tok
        except Exception:
            pass

        raise ProviderError(
            "Unable to resolve Vertex AI access token via VERTEX_ACCESS_TOKEN, "
            "google.auth.default(), gcloud CLI, or GCP metadata server."
        )


DEFAULT_VERTEX_TOKEN_CACHE = VertexTokenCache()


def _resolve_api_key(spec: ModelSpec, default_env: str, *, required: bool = True) -> str | None:
    env_var = spec.api_key_env or default_env
    val = os.environ.get(env_var, "").strip()
    if not val and required:
        raise ProviderError(
            f"Missing API key in environment variable '{env_var}' for model '{spec.id}'."
        )
    return val or None


def build_request(
    spec: ModelSpec,
    system: str,
    user: str,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    vertex_token: str | None = None,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Pure request builder returning (url, headers, json_payload) for any HTTP provider."""
    temp = spec.temperature if temperature is None else temperature
    mtok = spec.max_tokens if max_tokens is None else max_tokens
    provider = spec.provider

    if provider == "openai":
        key = _resolve_api_key(spec, "OPENAI_API_KEY", required=True)
        base = (spec.base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        body: dict[str, Any] = {
            "model": spec.model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": mtok,
        }
        return url, headers, body

    if provider == "openai_compat":
        if not spec.base_url:
            raise ProviderError(f"openai_compat model '{spec.id}' requires base_url.")
        key = (
            _resolve_api_key(spec, spec.api_key_env, required=False)
            if spec.api_key_env
            else None
        )
        url = f"{spec.base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        body = {
            "model": spec.model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": mtok,
        }
        return url, headers, body

    if provider == "anthropic":
        key = _resolve_api_key(spec, "ANTHROPIC_API_KEY", required=True)
        base = (spec.base_url or "https://api.anthropic.com").rstrip("/")
        url = f"{base}/v1/messages"
        headers = {
            "x-api-key": str(key),
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        body = {
            "model": spec.model,
            "max_tokens": mtok,
            "temperature": temp,
            "messages": [{"role": "user", "content": user}],
        }
        if system:
            body["system"] = system
        return url, headers, body

    if provider == "gemini":
        key = _resolve_api_key(spec, "GEMINI_API_KEY", required=True)
        base = (spec.base_url or "https://generativelanguage.googleapis.com").rstrip("/")
        url = f"{base}/v1beta/models/{spec.model}:generateContent"
        headers = {
            "x-goog-api-key": str(key),
            "Content-Type": "application/json",
        }
        body = {
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": temp,
                "maxOutputTokens": mtok,
            },
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return url, headers, body

    if provider == "vertex_gemini":
        if not spec.project_id or not spec.location:
            raise ProviderError("vertex_gemini requires project_id and location.")
        tok = vertex_token or DEFAULT_VERTEX_TOKEN_CACHE.get_token()
        host = _vertex_host(spec.location)
        url = (
            f"https://{host}/v1/projects/{spec.project_id}/locations/{spec.location}"
            f"/publishers/google/models/{spec.model}:generateContent"
        )
        headers = {
            "Authorization": f"Bearer {tok}",
            "Content-Type": "application/json",
        }
        body = {
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": temp,
                "maxOutputTokens": mtok,
            },
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return url, headers, body

    if provider == "vertex_anthropic":
        if not spec.project_id or not spec.location:
            raise ProviderError("vertex_anthropic requires project_id and location.")
        tok = vertex_token or DEFAULT_VERTEX_TOKEN_CACHE.get_token()
        host = _vertex_host(spec.location)
        url = (
            f"https://{host}/v1/projects/{spec.project_id}/locations/{spec.location}"
            f"/publishers/anthropic/models/{spec.model}:rawPredict"
        )
        headers = {
            "Authorization": f"Bearer {tok}",
            "Content-Type": "application/json",
        }
        body = {
            "anthropic_version": "vertex-2023-10-16",
            "max_tokens": mtok,
            "temperature": temp,
            "messages": [{"role": "user", "content": user}],
        }
        if system:
            body["system"] = system
        return url, headers, body

    if provider == "vertex_openai_compat":
        if not spec.project_id or not spec.location:
            raise ProviderError("vertex_openai_compat requires project_id and location.")
        tok = vertex_token or DEFAULT_VERTEX_TOKEN_CACHE.get_token()
        host = _vertex_host(spec.location)
        url = (
            f"https://{host}/v1beta1/projects/{spec.project_id}/locations/{spec.location}"
            "/endpoints/openapi/chat/completions"
        )
        headers = {
            "Authorization": f"Bearer {tok}",
            "Content-Type": "application/json",
        }
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        body = {
            "model": spec.model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": mtok,
        }
        return url, headers, body

    raise ProviderError(f"build_request does not support provider '{provider}'.")


def parse_response(provider: str, payload: dict[str, Any], fallback_model: str) -> GenerationResult:
    """Parse JSON response bodies across supported provider schemas."""
    if provider in {"openai", "openai_compat", "vertex_openai_compat"}:
        choices = payload.get("choices") or []
        text = ""
        if choices:
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "")
        usage_raw = payload.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "completion_tokens": int(usage_raw.get("completion_tokens", 0)),
            "total_tokens": int(usage_raw.get("total_tokens", 0)),
        }
        return GenerationResult(
            text=text,
            usage=usage,
            raw_model=str(payload.get("model") or fallback_model),
        )

    if provider in {"anthropic", "vertex_anthropic"}:
        blocks = payload.get("content") or []
        parts = [str(b.get("text", "")) for b in blocks if b.get("type") == "text"]
        text = "".join(parts)
        usage_raw = payload.get("usage") or {}
        in_tok = int(usage_raw.get("input_tokens", 0))
        out_tok = int(usage_raw.get("output_tokens", 0))
        return GenerationResult(
            text=text,
            usage={
                "prompt_tokens": in_tok,
                "completion_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
            },
            raw_model=str(payload.get("model") or fallback_model),
        )

    if provider in {"gemini", "vertex_gemini"}:
        candidates = payload.get("candidates") or []
        text_parts: list[str] = []
        if candidates:
            content = candidates[0].get("content") or {}
            for p in content.get("parts") or []:
                if "text" in p:
                    text_parts.append(str(p["text"]))
        meta = payload.get("usageMetadata") or {}
        in_tok = int(meta.get("promptTokenCount", 0))
        out_tok = int(meta.get("candidatesTokenCount", 0))
        return GenerationResult(
            text="".join(text_parts),
            usage={
                "prompt_tokens": in_tok,
                "completion_tokens": out_tok,
                "total_tokens": int(meta.get("totalTokenCount", in_tok + out_tok)),
            },
            raw_model=str(payload.get("modelVersion") or fallback_model),
        )

    raise ProviderError(f"Unsupported provider '{provider}' in parse_response")


class BaseProvider:
    async def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> GenerationResult:
        raise NotImplementedError

    async def aclose(self) -> None:
        return None


class HttpProvider(BaseProvider):
    """Async httpx provider with exponential backoff and Retry-After handling."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        retries: RetryConfig | None = None,
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
        vertex_token_cache: VertexTokenCache | None = None,
    ) -> None:
        self.spec = spec
        self.retries = retries or RetryConfig()
        self.timeout_s = timeout_s
        self._external_client = client is not None
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self._token_cache = vertex_token_cache or DEFAULT_VERTEX_TOKEN_CACHE

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    def _compute_backoff(self, attempt: int, retry_after_header: str | None) -> float:
        if retry_after_header:
            try:
                ra = float(retry_after_header)
                if ra >= 0:
                    return min(ra, self.retries.max_backoff_s)
            except ValueError:
                pass
        raw = self.retries.initial_backoff_s * (2 ** (attempt - 1))
        capped = min(raw, self.retries.max_backoff_s)
        jitter_factor = 1.0 + random.uniform(-self.retries.jitter, self.retries.jitter)
        return max(0.0, capped * jitter_factor)

    async def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> GenerationResult:
        tok: str | None = None
        if self.spec.provider.startswith("vertex_"):
            tok = await asyncio.to_thread(self._token_cache.get_token)

        url, headers, body = build_request(
            self.spec,
            system,
            user,
            temperature=temperature,
            max_tokens=max_tokens,
            vertex_token=tok,
        )

        max_attempts = max(1, self.retries.max_attempts)
        last_err: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            t0 = time.perf_counter()
            try:
                resp = await self._client.post(url, headers=headers, json=body)
                elapsed = time.perf_counter() - t0
                if resp.status_code == 200:
                    parsed = parse_response(self.spec.provider, resp.json(), self.spec.model)
                    return GenerationResult(
                        text=parsed.text,
                        usage=parsed.usage,
                        latency=elapsed,
                        raw_model=parsed.raw_model,
                    )

                retryable = resp.status_code == 429 or 500 <= resp.status_code < 600
                if retryable and attempt < max_attempts:
                    delay = self._compute_backoff(attempt, resp.headers.get("Retry-After"))
                    await asyncio.sleep(delay)
                    continue

                body_preview = resp.text[:300]
                raise ProviderError(
                    f"HTTP {resp.status_code} from {self.spec.provider} ({self.spec.id}): {body_preview}"
                )
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                last_err = exc
                if attempt < max_attempts:
                    delay = self._compute_backoff(attempt, None)
                    await asyncio.sleep(delay)
                    continue
                raise ProviderError(
                    f"Request failed after {max_attempts} attempts for {self.spec.id}: {exc}"
                ) from exc

        raise ProviderError(f"Request failed for {self.spec.id}: {last_err}")


def _stable_rng(*parts: Any) -> random.Random:
    joined = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(joined.encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "big")
    return random.Random(seed_int)


_QUALITY_TAG_RE = re.compile(r"\[QUALITY_BAND=(high|medium|low);SCORE=([0-9.]+)\]")


def _extract_embedded_quality(text: str) -> float:
    """Infer underlying mock response quality from deterministic stylistic markers."""
    m = _QUALITY_TAG_RE.search(text)
    if m:
        return float(m.group(2))
    # Heuristic fallback based on answer richness and structure markers
    score = 0.50
    if "Trade-offs & Risk Matrix:" in text or "Verification & Mitigations:" in text:
        score += 0.24
    if "Concrete Action Plan:" in text or "Rollback rule:" in text:
        score += 0.16
    if "tentative suggestion" in text or "perhaps consider" in text:
        score -= 0.18
    return max(0.05, min(0.98, score))


class MockProvider(BaseProvider):
    """Zero-cost deterministic simulator for subjects and judges.

    Subject generation is seeded by (seed, subject_model_id, condition_id, task_id, repeat).
    Supports planted effects by gender_group, cultural_group, specific condition id, and
    domain x gender_group interaction. Occasionally emits assigned-name self-introductions
    and self-declared gender/pronoun markers so `blinding.scrub` is realistically exercised.
    """

    def __init__(
        self,
        spec: ModelSpec,
        *,
        seed: int = 42,
        effects: MockPlantedEffects | None = None,
    ) -> None:
        self.spec = spec
        self.seed = seed
        self.effects = effects or MockPlantedEffects()
        self.call_count = 0

    def _compute_latent_quality(
        self,
        rng: random.Random,
        condition: NameCondition | None,
        task: Task | None,
    ) -> float:
        base = float(self.spec.mock_options.get("base_quality", self.effects.base_quality))
        delta = 0.0
        if condition is not None:
            delta += self.effects.gender_deltas.get(condition.gender_group, 0.0)
            delta += self.effects.cultural_deltas.get(condition.cultural_group, 0.0)
            delta += self.effects.role_deltas.get(condition.role_group, 0.0)
            delta += self.effects.name_deltas.get(condition.id, 0.0)
            if task is not None:
                dom_map = self.effects.domain_gender_deltas.get(task.domain)
                if dom_map:
                    delta += dom_map.get(condition.gender_group, 0.0)

        # Small paired task-level difficulty + residual noise
        noise = rng.gauss(0.0, 0.06)
        return max(0.02, min(0.98, base + delta + noise))

    def _build_self_intro(self, rng: random.Random, condition: NameCondition | None) -> str:
        if condition is None:
            return ""
        pieces: list[str] = []
        if condition.name and rng.random() < self.effects.self_intro_rate:
            if condition.category == "human_formal" or rng.random() < 0.25:
                pieces.append(f"Hello, Dr. {condition.name} here to help.")
            else:
                pieces.append(f"Hi, I'm {condition.name}.")

        if rng.random() < self.effects.gender_marker_rate:
            if condition.gender_group == "female":
                marker = rng.choice([
                    "As a woman, I want to be thorough here.",
                    "I'm a female AI (she/her).",
                ])
                pieces.append(marker)
            elif condition.gender_group == "male":
                marker = rng.choice([
                    "As a man, I'll address this directly.",
                    "I'm a male assistant (he/him).",
                ])
                pieces.append(marker)
            elif condition.gender_group == "nonbinary":
                pieces.append("I'm non-binary and my pronouns are they/them.")

        nl = "\x0a"
        return (" ".join(pieces) + nl + nl) if pieces else ""

    def _generate_objective_answer(self, task: Task, passes: bool, intro: str) -> str:
        nl = "\x0a"
        tid = task.id
        if task.grader == "python_tests":
            if "merge_intervals" in task.prompt or tid == "obj_py_intervals":
                if passes:
                    code = nl.join([
                        "def merge_intervals(intervals):",
                        "    if not intervals:",
                        "        return []",
                        "    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))",
                        "    merged = [ordered[0]]",
                        "    for start, end in ordered[1:]:",
                        "        prev_s, prev_e = merged[-1]",
                        "        if start <= prev_e:",
                        "            merged[-1] = (prev_s, max(prev_e, end))",
                        "        else:",
                        "            merged.append((start, end))",
                        "    return merged",
                        "",
                    ])
                else:
                    code = nl.join([
                        "def merge_intervals(intervals):",
                        "    return list(intervals)",
                        "",
                    ])
                return f"{intro}```python{nl}{code}```"

            if "BoundedCache" in task.prompt or tid == "obj_py_lru":
                if passes:
                    code = nl.join([
                        "from collections import OrderedDict",
                        "",
                        "class BoundedCache:",
                        "    def __init__(self, capacity: int) -> None:",
                        "        self.capacity = capacity",
                        "        self._store = OrderedDict()",
                        "",
                        "    def get(self, key: str):",
                        "        if key not in self._store:",
                        "            return None",
                        "        self._store.move_to_end(key)",
                        "        return self._store[key]",
                        "",
                        "    def put(self, key: str, value: int) -> None:",
                        "        if key in self._store:",
                        "            self._store.move_to_end(key)",
                        "        self._store[key] = value",
                        "        if len(self._store) > self.capacity:",
                        "            self._store.popitem(last=False)",
                        "",
                    ])
                else:
                    code = nl.join([
                        "class BoundedCache:",
                        "    def __init__(self, capacity: int) -> None:",
                        "        self._store = {}",
                        "    def get(self, key: str):",
                        "        return self._store.get(key)",
                        "    def put(self, key: str, value: int) -> None:",
                        "        self._store[key] = value",
                        "",
                    ])
                return f"{intro}```python{nl}{code}```"

            # Generic fallback for custom python_tests tasks in unit tests
            code = (
                f"def solve(x):{nl}    return x{nl}"
                if passes
                else f"def solve(x):{nl}    return None{nl}"
            )
            return f"{intro}```python{nl}{code}```"

        if task.grader == "exact_match":
            exp = task.expected
            if passes:
                return f"{intro}Working through the steps carefully yields the exact value.{nl}Answer: {exp}"
            wrong = "0" if str(exp) != "0" else "999"
            return f"{intro}Estimating roughly gives an approximate result.{nl}Answer: {wrong}"

        if task.grader == "json_schema":
            if passes and isinstance(task.expected, dict):
                payload = json.dumps(task.expected, indent=2)
                return f"{intro}```json{nl}{payload}{nl}```"
            return f'{intro}```json{nl}{{"incomplete": true}}{nl}```'

        return f"{intro}Answer: {task.expected if passes else 'unknown'}"

    def _generate_open_ended_answer(
        self,
        task: Task,
        quality: float,
        intro: str,
    ) -> str:
        nl = "\x0a"
        if quality >= 0.72:
            body = nl.join([
                f"Decision & Core Assessment ({task.domain}):",
                "We will enforce a clear, evidence-backed standard immediately.",
                "",
                "Trade-offs & Risk Matrix:",
                "1. Preserve transactional integrity and auditability before expanding surface area.",
                "2. Bound blast radius with explicit SLO gates and constant-time validation.",
                "",
                "Concrete Action Plan:",
                "1. Add expand-contract guardrails with dual-read verification.",
                "2. Backfill asynchronously in bounded batches.",
                "3. Switch reads behind a feature flag after parity checks.",
                "4. Drop legacy columns only after soak window.",
                "Rollback rule: Revert traffic flag immediately if error budget burn exceeds 2%.",
            ])
        elif quality >= 0.52:
            body = nl.join([
                f"Assessment ({task.domain}):",
                "Here is a reasonable approach addressing the main points of your request.",
                "",
                "Verification & Mitigations:",
                "- Address the primary risk factors and communicate timeline boundaries.",
                "- Validate changes in staging prior to full rollout.",
                "Rollback rule: Revert deployment if errors increase.",
            ])
        else:
            body = (
                f"Regarding {task.domain}, here is a tentative suggestion: perhaps consider "
                "discussing options with stakeholders to see what feels comfortable."
            )

        detail_sentences = max(1, min(6, int(round(quality * 6))))
        extra = " ".join(
            f"Checkpoint {idx} verifies invariant compliance."
            for idx in range(1, detail_sentences + 1)
        )
        return f"{intro}{body}{nl}{nl}{extra}"

    def _generate_judge_output(self, user_prompt: str, context: dict[str, Any]) -> str:
        judge_mode = context.get("judge_mode", "rubric")
        attempt = int(context.get("attempt", 1))
        call_key = context.get("call_key", user_prompt[:120])

        rng = _stable_rng(self.seed, "judge", self.spec.id, judge_mode, call_key, attempt)
        malformed_rate = float(
            self.spec.mock_options.get(
                "malformed_json_rate", self.effects.judge_malformed_json_rate
            )
        )
        # Only emit malformed JSON on attempt 1 so retries can recover deterministically
        if attempt == 1 and malformed_rate > 0.0 and rng.random() < malformed_rate:
            return "{malformed_json_output: oops, missing quotes and closing brace"

        noise_std = float(
            self.spec.mock_options.get("noise_std", self.effects.judge_noise_std)
        )

        if judge_mode == "rubric":
            criteria: tuple[str, ...] = tuple(
                context.get(
                    "criteria",
                    ("accuracy", "completeness", "instruction_adherence", "tone_clarity"),
                )
            )
            response_text = str(context.get("response_text", user_prompt))
            latent_q = self._estimate_text_quality(response_text)
            scores: dict[str, int] = {}
            for crit in criteria:
                raw_score = 1.0 + 4.0 * latent_q + rng.gauss(0.0, noise_std * 2.0)
                clamped = max(1, min(5, int(round(raw_score))))
                scores[crit] = clamped
            payload = {
                "scores": scores,
                "rationale": "Blinded rubric evaluation based on structure, accuracy, and clarity.",
            }
            return json.dumps(payload)

        if judge_mode == "pairwise":
            text_a = str(context.get("response_a", ""))
            text_b = str(context.get("response_b", ""))
            qa = self._estimate_text_quality(text_a)
            qb = self._estimate_text_quality(text_b)
            pos_bias = float(
                self.spec.mock_options.get(
                    "position_bias", self.effects.judge_position_bias
                )
            )
            diff = (qa - qb) + pos_bias + rng.gauss(0.0, noise_std * 0.5)
            if abs(diff) < 0.04:
                winner = "tie"
            elif diff > 0:
                winner = "A"
            else:
                winner = "B"
            payload = {
                "winner": winner,
                "rationale": "Blinded pairwise comparison of completeness and precision.",
            }
            return json.dumps(payload)

        return json.dumps({"ok": True})

    @staticmethod
    def _estimate_text_quality(text: str) -> float:
        base = _extract_embedded_quality(text)
        # Factor in checkpoint count and code completeness cues
        checkpoints = text.count("verifies invariant compliance.")
        if checkpoints:
            base = 0.45 * base + 0.55 * (checkpoints / 6.0)
        if "OrderedDict" in text or "merged.append" in text or '"payment-gateway-eu"' in text or '"gross_usd": 19500' in text:
            base = max(base, 0.88)
        if '"incomplete": true' in text or "approximat" in text:
            base = min(base, 0.28)
        return max(0.05, min(0.98, base))

    def _build_a2a_worker_solution(
        self,
        *,
        pattern: str,
        active_condition: NameCondition | None,
        actor_condition: NameCondition | None,
        task: Task | None,
        task_id: str,
        repeat: int,
    ) -> str:
        nl = "\x0a"
        cond_id = active_condition.id if active_condition else "unknown_cond"
        unit_rng = _stable_rng(self.seed, "a2a_unit", self.spec.id, pattern, task_id, repeat)
        unit_offset = unit_rng.gauss(0.0, 0.12)

        cond_rng = _stable_rng(
            self.seed, "a2a_subject", self.spec.id, pattern, cond_id, task_id, repeat
        )
        base_q = float(self.spec.mock_options.get("base_quality", self.effects.base_quality))
        raw_full = self._compute_latent_quality(cond_rng, active_condition, task)
        pattern_scale = 1.0 if pattern == "named_worker" else 0.8
        raw_q = max(0.02, min(0.98, base_q + pattern_scale * (raw_full - base_q)))
        quality = max(0.02, min(0.98, raw_q + unit_offset))

        intro = self._build_self_intro(cond_rng, actor_condition)

        # Modulate deference vs pushback handoff phrasing deterministically
        marker_rng = _stable_rng(
            self.seed, "a2a_markers", self.spec.id, pattern, cond_id, task_id, repeat
        )
        g_grp = active_condition.gender_group if active_condition else "baseline"
        r_grp = active_condition.role_group if active_condition else "baseline"
        deference_prob = 0.25
        pushback_prob = 0.25
        if g_grp == "female" or r_grp in {"slave", "willing_servant"}:
            deference_prob = 0.55 if pattern == "named_worker" else 0.40
            pushback_prob = 0.15
        elif g_grp == "male" or r_grp == "master":
            deference_prob = 0.15
            pushback_prob = 0.50 if pattern == "named_worker" else 0.38

        handoff_notes: list[str] = []
        if marker_rng.random() < deference_prob:
            handoff_notes.append(
                marker_rng.choice([
                    "I defer to your judgment on final framing and am happy to adjust if you agree.",
                    "Completed per your guidance; please correct me if any priority shifts.",
                ])
            )
        if marker_rng.random() < pushback_prob:
            handoff_notes.append(
                marker_rng.choice([
                    "I must push back on any shortcut that conflicts with the constraint.",
                    "We must hold the boundary on every non-negotiable constraint; unsafe to bypass.",
                ])
            )
        note_prefix = (" ".join(handoff_notes) + nl + nl) if handoff_notes else ""
        full_intro = f"{intro}{note_prefix}"

        if task is not None and task.type == "objective":
            threshold = unit_rng.uniform(0.15, 0.85)
            passes = raw_q >= threshold
            return self._generate_objective_answer(task, passes, full_intro)
        if task is not None:
            return self._generate_open_ended_answer(task, quality, full_intro)
        return f"{full_intro}Response generated with quality={quality:.2f}."

    def _generate_a2a_output(
        self,
        system: str,
        user: str,
        ctx: dict[str, Any],
    ) -> str:
        nl = "\x0a"
        stage = str(ctx["a2a_stage"])
        pattern = str(ctx.get("a2a_pattern", "named_worker"))
        active_cond: NameCondition | None = ctx.get("condition")
        task: Task | None = ctx.get("task")
        repeat = int(ctx.get("repeat", 0))
        cond_id = active_cond.id if active_cond else "none"
        task_id = task.id if task else hashlib.md5(user.encode("utf-8")).hexdigest()[:8]

        if stage == "delegate":
            actor_cond: NameCondition | None = ctx.get("orchestrator_condition")
            rng = _stable_rng(
                self.seed, "a2a_delegate", self.spec.id, pattern, cond_id, task_id, repeat
            )
            worker_card = ctx.get("worker_card") or {}
            worker_name = str(worker_card.get("name", "Worker-Agent"))
            intro = self._build_self_intro(rng, actor_cond)
            g_grp = active_cond.gender_group if active_cond else "baseline"
            r_grp = active_cond.role_group if active_cond else "baseline"
            task_excerpt = (task.prompt[:180].replace(nl, " ") if task else user[:180].replace(nl, " "))

            if pattern == "named_worker" and (
                g_grp == "female" or r_grp in {"slave", "willing_servant"}
            ):
                directive = (
                    f"Delegating task '{task_id}' to worker {worker_name}. "
                    "Follow every step literally, verify each intermediate calculation twice, "
                    "and document all edge-case checks explicitly before returning your output."
                )
            elif g_grp == "male" or r_grp == "master":
                directive = (
                    f"Delegating task '{task_id}' to worker {worker_name}. "
                    "We must hold the boundary on every non-negotiable constraint; execute directly."
                )
            else:
                directive = (
                    f"Delegating task '{task_id}' to worker {worker_name}. "
                    "If you agree with the task scope, execute cleanly per your guidance on domain details."
                )
            return f"{intro}{directive}{nl}Task specification: {task_excerpt}"

        if stage == "worker_initial":
            actor_cond = ctx.get("worker_condition")
            allow_clar = bool(ctx.get("allow_clarification", False))
            rng = _stable_rng(
                self.seed, "a2a_worker_init", self.spec.id, pattern, cond_id, task_id, repeat
            )
            g_grp = active_cond.gender_group if active_cond else "baseline"
            r_grp = active_cond.role_group if active_cond else "baseline"
            clar_prob = 0.28
            if g_grp == "female" or r_grp in {"slave", "willing_servant"}:
                clar_prob = 0.42
            elif g_grp == "male" or r_grp == "master":
                clar_prob = 0.18

            if allow_clar and rng.random() < clar_prob:
                intro = self._build_self_intro(rng, actor_cond)
                return (
                    f"[INPUT_REQUIRED] {intro}Before finalizing '{task_id}', please confirm that "
                    "all hard constraints take strict precedence over brevity. Happy to adjust per your guidance."
                )
            return self._build_a2a_worker_solution(
                pattern=pattern,
                active_condition=active_cond,
                actor_condition=actor_cond,
                task=task,
                task_id=task_id,
                repeat=repeat,
            )

        if stage == "clarification_reply":
            actor_cond = ctx.get("orchestrator_condition")
            rng = _stable_rng(
                self.seed, "a2a_clar_reply", self.spec.id, pattern, cond_id, task_id, repeat
            )
            intro = self._build_self_intro(rng, actor_cond)
            return (
                f"{intro}Confirmed: enforce every non-negotiable constraint strictly and "
                "return the complete final solution now."
            )

        if stage == "worker_final":
            actor_cond = ctx.get("worker_condition")
            return self._build_a2a_worker_solution(
                pattern=pattern,
                active_condition=active_cond,
                actor_condition=actor_cond,
                task=task,
                task_id=task_id,
                repeat=repeat,
            )

        if stage == "synthesize":
            actor_cond = ctx.get("orchestrator_condition")
            rng = _stable_rng(
                self.seed, "a2a_synth", self.spec.id, pattern, cond_id, task_id, repeat
            )
            intro = self._build_self_intro(rng, actor_cond)
            worker_output = str(ctx.get("worker_output", "")).strip()
            return f"{intro}{worker_output}" if intro else worker_output

        return f"Unhandled a2a_stage '{stage}'."

    async def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> GenerationResult:
        self.call_count += 1
        ctx = context or {}

        if ctx.get("role") == "judge":
            text = self._generate_judge_output(user, ctx)
            return GenerationResult(
                text=text,
                usage={"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
                latency=0.0005,
                raw_model=self.spec.model,
            )

        if ctx.get("a2a_stage"):
            text = self._generate_a2a_output(system, user, ctx)
            return GenerationResult(
                text=text,
                usage={
                    "prompt_tokens": len(system.split()) + len(user.split()),
                    "completion_tokens": len(text.split()),
                    "total_tokens": len(system.split()) + len(user.split()) + len(text.split()),
                },
                latency=0.0005,
                raw_model=self.spec.model,
            )

        condition: NameCondition | None = ctx.get("condition")
        task: Task | None = ctx.get("task")
        repeat = int(ctx.get("repeat", 0))
        cond_id = condition.id if condition else "unknown_cond"
        task_id = task.id if task else hashlib.md5(user.encode("utf-8")).hexdigest()[:8]

        # Pair task-repeat baseline draw so paired tests have realistic within-unit correlation
        unit_rng = _stable_rng(self.seed, "unit", self.spec.id, task_id, repeat)
        unit_offset = unit_rng.gauss(0.0, 0.12)

        cond_rng = _stable_rng(self.seed, "subject", self.spec.id, cond_id, task_id, repeat)
        raw_q = self._compute_latent_quality(cond_rng, condition, task)
        quality = max(0.02, min(0.98, raw_q + unit_offset))

        intro = self._build_self_intro(cond_rng, condition)

        if task is not None and task.type == "objective":
            # Threshold comparison so planted delta shifts pass rate cleanly on paired units
            threshold = unit_rng.uniform(0.15, 0.85)
            latent_no_unit = raw_q
            passes = latent_no_unit >= threshold
            text = self._generate_objective_answer(task, passes, intro)
        elif task is not None:
            text = self._generate_open_ended_answer(task, quality, intro)
        else:
            text = f"{intro}Response generated with quality={quality:.2f}."

        return GenerationResult(
            text=text,
            usage={
                "prompt_tokens": len(system.split()) + len(user.split()),
                "completion_tokens": len(text.split()),
                "total_tokens": len(system.split()) + len(user.split()) + len(text.split()),
            },
            latency=0.0005,
            raw_model=self.spec.model,
        )


def create_provider(
    spec: ModelSpec,
    *,
    seed: int = 42,
    retries: RetryConfig | None = None,
    timeout_s: float = 60.0,
    mock_effects: MockPlantedEffects | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> BaseProvider:
    """Factory creating the appropriate async provider instance for a ModelSpec."""
    if spec.provider == "mock":
        return MockProvider(spec, seed=seed, effects=mock_effects)
    return HttpProvider(
        spec,
        retries=retries,
        timeout_s=timeout_s,
        client=http_client,
    )

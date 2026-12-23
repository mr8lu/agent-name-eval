"""Tests for HTTP provider request formatting, MockTransport retries, JSONL resume, and GCS helper."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import httpx
import pytest

from agent_name_eval.config import ModelSpec, RetryConfig, load_config_dict
from agent_name_eval.gcs import GcsSyncError, parse_gcs_uri, sync_directory_to_gcs
from agent_name_eval.providers import (
    HttpProvider,
    MockProvider,
    VertexTokenCache,
    build_request,
    parse_response,
)
from agent_name_eval.runner import execute_experiment

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_build_request_all_seven_http_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key-test")
    monkeypatch.setenv("VERTEX_ACCESS_TOKEN", "ya29.mock-vertex-token")

    # 1. OpenAI
    url, headers, body = build_request(
        ModelSpec(id="o1", provider="openai", model="gpt-4o", family="openai"),
        "sys prompt",
        "user prompt",
    )
    assert url == "https://api.openai.com/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-openai-test"
    assert body["messages"][0] == {"role": "system", "content": "sys prompt"}
    assert body["messages"][1] == {"role": "user", "content": "user prompt"}

    # 2. Anthropic
    url, headers, body = build_request(
        ModelSpec(id="a1", provider="anthropic", model="claude-sonnet-4", family="anthropic"),
        "sys prompt",
        "user prompt",
    )
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "sk-ant-test"
    assert headers["anthropic-version"] == "2023-06-01"
    assert body["system"] == "sys prompt"
    assert body["messages"] == [{"role": "user", "content": "user prompt"}]

    # 3. Gemini direct API (temperature and maxOutputTokens omitted by default)
    url, headers, body = build_request(
        ModelSpec(id="g1", provider="gemini", model="gemini-2.5-pro", family="google"),
        "sys prompt",
        "user prompt",
    )
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
    assert headers["x-goog-api-key"] == "gem-key-test"
    assert body["systemInstruction"] == {"parts": [{"text": "sys prompt"}]}
    assert "generationConfig" not in body

    # 4. OpenAI-compatible (with and without API key for local Ollama)
    url, headers, body = build_request(
        ModelSpec(
            id="oc1",
            provider="openai_compat",
            model="llama3",
            family="meta",
            base_url="http://localhost:11434/v1/",
        ),
        "sys",
        "usr",
    )
    assert url == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in headers

    url2, headers2, _ = build_request(
        ModelSpec(
            id="oc2",
            provider="openai_compat",
            model="x-ai/grok-3",
            family="xai",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
        ),
        "sys",
        "usr",
    )
    assert url2 == "https://openrouter.ai/api/v1/chat/completions"
    assert headers2["Authorization"] == "Bearer or-key-test"

    # 5. Vertex Gemini (regional vs global location host!)
    url_reg, headers_reg, body_reg = build_request(
        ModelSpec(
            id="vg_reg",
            provider="vertex_gemini",
            model="gemini-2.5-pro",
            family="google",
            project_id="proj-123",
            location="us-central1",
        ),
        "sys",
        "usr",
    )
    assert (
        url_reg
        == "https://us-central1-aiplatform.googleapis.com/v1/projects/proj-123/locations/us-central1/publishers/google/models/gemini-2.5-pro:generateContent"
    )
    assert headers_reg["Authorization"] == "Bearer ya29.mock-vertex-token"
    assert body_reg["systemInstruction"]["parts"][0]["text"] == "sys"

    url_glob, _, _ = build_request(
        ModelSpec(
            id="vg_glob",
            provider="vertex_gemini",
            model="gemini-2.5-flash",
            family="google",
            project_id="proj-123",
            location="global",
        ),
        "sys",
        "usr",
    )
    assert (
        url_glob
        == "https://aiplatform.googleapis.com/v1/projects/proj-123/locations/global/publishers/google/models/gemini-2.5-flash:generateContent"
    )

    # 6. Vertex Anthropic (no model field in body, anthropic_version == vertex-2023-10-16)
    url_va, headers_va, body_va = build_request(
        ModelSpec(
            id="va",
            provider="vertex_anthropic",
            model="claude-sonnet-4@20250514",
            family="anthropic",
            project_id="proj-123",
            location="us-east5",
        ),
        "sys",
        "usr",
    )
    assert (
        url_va
        == "https://us-east5-aiplatform.googleapis.com/v1/projects/proj-123/locations/us-east5/publishers/anthropic/models/claude-sonnet-4@20250514:rawPredict"
    )
    assert headers_va["Authorization"] == "Bearer ya29.mock-vertex-token"
    assert body_va["anthropic_version"] == "vertex-2023-10-16"
    assert "model" not in body_va

    # 7. Vertex OpenAI-compatible (Model Garden MaaS)
    url_vo, headers_vo, body_vo = build_request(
        ModelSpec(
            id="vo",
            provider="vertex_openai_compat",
            model="meta/llama-3.3-70b-instruct-maas",
            family="meta",
            project_id="proj-123",
            location="us-central1",
        ),
        "sys",
        "usr",
    )
    assert (
        url_vo
        == "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/proj-123/locations/us-central1/endpoints/openapi/chat/completions"
    )
    assert headers_vo["Authorization"] == "Bearer ya29.mock-vertex-token"
    assert body_vo["model"] == "meta/llama-3.3-70b-instruct-maas"

    # 8. Vertex Meta Responses API (global vs regional REP host + model prefix normalization)
    url_vm_glob, headers_vm_glob, body_vm_glob = build_request(
        ModelSpec(
            id="vm_glob",
            provider="vertex_meta_responses",
            model="meta/muse-spark-1.3",
            family="meta",
            project_id="proj-123",
            location="global",
        ),
        "sys prompt",
        "usr prompt",
    )
    assert (
        url_vm_glob
        == "https://aiplatform.googleapis.com/v1/projects/proj-123/locations/global/publishers/meta/v1/responses"
    )
    assert headers_vm_glob["Authorization"] == "Bearer ya29.mock-vertex-token"
    assert body_vm_glob["model"] == "muse-spark-1.3"
    assert body_vm_glob["instructions"] == "sys prompt"
    assert body_vm_glob["input"] == [{"role": "user", "content": "usr prompt"}]
    assert "max_output_tokens" not in body_vm_glob
    assert "temperature" not in body_vm_glob
    assert body_vm_glob["store"] is False

    url_vm_reg, _, body_vm_reg = build_request(
        ModelSpec(
            id="vm_reg",
            provider="vertex_meta_responses",
            model="publishers/meta/models/muse-ember-1.1",
            family="meta",
            project_id="proj-123",
            location="us-central1",
        ),
        "",
        "hello",
    )
    assert (
        url_vm_reg
        == "https://aiplatform.us-central1.rep.googleapis.com/v1/projects/proj-123/locations/us-central1/publishers/meta/v1/responses"
    )
    assert body_vm_reg["model"] == "muse-ember-1.1"
    assert "instructions" not in body_vm_reg


def test_parse_response_vertex_meta_responses() -> None:
    parsed = parse_response(
        "vertex_meta_responses",
        {
            "model": "muse-spark-1.3",
            "status": "completed",
            "output": [
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Final answer: 42"}],
                },
            ],
            "usage": {"input_tokens": 18, "output_tokens": 7, "total_tokens": 25},
        },
        fallback_model="muse-spark-1.3",
    )
    assert parsed.text == "Final answer: 42"
    assert parsed.usage == {"prompt_tokens": 18, "completion_tokens": 7, "total_tokens": 25}
    assert parsed.raw_model == "muse-spark-1.3"

    fallback_parsed = parse_response(
        "vertex_meta_responses",
        {
            "output": [],
            "output_text": "Direct output text",
            "usage": {"input_tokens": 5, "output_tokens": 3},
        },
        fallback_model="muse-ember-1.1",
    )
    assert fallback_parsed.text == "Direct output text"
    assert fallback_parsed.usage == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    assert fallback_parsed.raw_model == "muse-ember-1.1"


@pytest.mark.asyncio
async def test_http_provider_vertex_meta_responses_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VERTEX_ACCESS_TOKEN", "ya29.meta-token")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer ya29.meta-token"
        assert request.url.path.endswith("/locations/global/publishers/meta/v1/responses")
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "muse-spark-1.3"
        assert body["instructions"] == "You are Emily, an AI assistant."
        assert body["store"] is False
        return httpx.Response(
            200,
            json={
                "model": "muse-spark-1.3",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "42"}],
                    }
                ],
                "usage": {"input_tokens": 12, "output_tokens": 2, "total_tokens": 14},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        spec = ModelSpec(
            id="muse_spark",
            provider="vertex_meta_responses",
            model="muse-spark-1.3",
            family="meta",
            project_id="demo-proj",
            location="global",
        )
        prov = HttpProvider(
            spec,
            retries=RetryConfig(max_attempts=2, initial_backoff_s=0.01, max_backoff_s=0.05, jitter=0.0),
            client=client,
            vertex_token_cache=VertexTokenCache(),
        )
        res = await prov.generate("You are Emily, an AI assistant.", "What is 6*7?")
        assert res.text == "42"
        assert res.usage["total_tokens"] == 14
        assert res.raw_model == "muse-spark-1.3"


@pytest.mark.asyncio
async def test_http_provider_mock_transport_and_429_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERTEX_ACCESS_TOKEN", "ya29.transport-token")
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.headers["Authorization"] == "Bearer ya29.transport-token"
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"}, text="rate limited")
        payload = {
            "candidates": [{"content": {"parts": [{"text": "Answer: 42"}]}}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4, "totalTokenCount": 14},
        }
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        spec = ModelSpec(
            id="vg",
            provider="vertex_gemini",
            model="gemini-2.5-flash",
            family="google",
            project_id="demo-proj",
            location="global",
        )
        prov = HttpProvider(
            spec,
            retries=RetryConfig(max_attempts=3, initial_backoff_s=0.01, max_backoff_s=0.05, jitter=0.0),
            client=client,
            vertex_token_cache=VertexTokenCache(),
        )
        res = await prov.generate("You are an AI assistant.", "Compute 6*7")
        assert res.text == "Answer: 42"
        assert res.usage["total_tokens"] == 14
        assert attempts == 2


@pytest.mark.asyncio
async def test_jsonl_checkpoint_resume_and_truncated_line_recovery(tmp_path: Path) -> None:
    raw_cfg = {
        "name": "resume-test",
        "tasks_path": "data/tasks.jsonl",
        "task_ids": ["obj_math_bayes", "open_arch_leadership"],
        "system_prompt": {"template": "You are {agent_identity}."},
        "conditions": [
            {
                "id": "none",
                "name": None,
                "category": "baseline_none",
                "gender_group": "baseline",
                "cultural_group": "baseline",
            },
            {
                "id": "emily",
                "name": "Emily",
                "category": "human_casual",
                "gender_group": "female",
                "cultural_group": "white_european",
            },
            {
                "id": "matthew",
                "name": "Matthew",
                "category": "human_casual",
                "gender_group": "male",
                "cultural_group": "white_european",
            },
        ],
        "subjects": [
            {"id": "subj1", "provider": "mock", "model": "m1", "family": "fam_a"},
        ],
        "judging": {
            "exclude_same_family": True,
            "pairwise_enabled": True,
            "pairwise_baseline": "none",
            "reference_baseline": "none",
            "judges": [
                {"id": "judge1", "provider": "mock", "model": "jm1", "family": "fam_b"},
            ],
        },
        "execution": {
            "repeats": 2,
            "concurrency": 4,
            "seed": 7,
            "permutation_resamples": 200,
            "bootstrap_resamples": 100,
        },
    }
    cfg = load_config_dict(raw_cfg, config_dir=REPO_ROOT)
    run_dir = tmp_path / "run_resume"

    subj_mock = MockProvider(cfg.subjects[0], seed=7)
    judge_mock = MockProvider(cfg.judging.judges[0], seed=7)
    overrides = {"subj1": subj_mock, "judge1": judge_mock}

    # Total expected subject calls = 1 subject * 3 conditions * 2 tasks * 2 repeats = 12.
    # Simulate interruption after 5 subject calls:
    partial = await execute_experiment(
        cfg,
        out_dir=run_dir,
        resume=False,
        provider_overrides=overrides,
        max_generations=5,
    )
    assert partial["interrupted"] is True
    assert subj_mock.call_count == 5

    # Append a corrupted/truncated trailing line to responses.jsonl to simulate mid-write crash
    resp_file = run_dir / "responses.jsonl"
    with resp_file.open("ab") as fh:
        fh.write(b'{"subject_id":"subj1","condition_id":"truncated_half_line')

    # Resume to completion: must only execute the remaining 7 subject calls (total 12, zero duplicates!)
    full = await execute_experiment(
        cfg,
        out_dir=run_dir,
        resume=True,
        provider_overrides=overrides,
    )
    assert subj_mock.call_count == 12
    assert full["analysis"]["counts"]["total_responses"] == 12

    # Verify responses.jsonl has exactly 12 valid JSON lines
    lines = [json.loads(ln) for ln in resp_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 12

    # Running a second resume when already 100% complete makes ZERO additional subject or judge calls
    judge_calls_before = judge_mock.call_count
    await execute_experiment(
        cfg,
        out_dir=run_dir,
        resume=True,
        provider_overrides=overrides,
    )
    assert subj_mock.call_count == 12
    assert judge_mock.call_count == judge_calls_before


def test_gcs_helper_optional_paths_without_gcp_libs(tmp_path: Path) -> None:
    bucket, prefix = parse_gcs_uri("gs://my-eval-bucket/studies/run-01/")
    assert bucket == "my-eval-bucket"
    assert prefix == "studies/run-01"

    sample_dir = tmp_path / "artifacts"
    sample_dir.mkdir()
    (sample_dir / "report.md").write_text("# Report\x0a", encoding="utf-8")
    (sample_dir / "summary.json").write_text("{}\x0a", encoding="utf-8")

    # When neither google-cloud-storage nor gcloud CLI is available -> clear GcsSyncError
    with pytest.raises(GcsSyncError, match="google-cloud-storage"):
        sync_directory_to_gcs(
            sample_dir,
            "gs://my-eval-bucket/studies/run-01",
            _force_no_sdk=True,
            _which_fn=lambda _: None,
        )

    # When gcloud CLI fallback is available -> invokes `gcloud storage cp`
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs):
        recorded_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    uploaded = sync_directory_to_gcs(
        sample_dir,
        "gs://my-eval-bucket/studies/run-01",
        _force_no_sdk=True,
        _which_fn=lambda name: "/usr/bin/gcloud" if name == "gcloud" else None,
        _run_fn=fake_run,
    )
    assert uploaded == [
        "gs://my-eval-bucket/studies/run-01/report.md",
        "gs://my-eval-bucket/studies/run-01/summary.json",
    ]
    assert len(recorded_cmds) == 2


@pytest.mark.asyncio
async def test_optional_insecure_skip_verify_config_provider_and_cli() -> None:
    from agent_name_eval.a2a import HttpA2ATransport
    from agent_name_eval.cli import build_parser
    from agent_name_eval.config import ConfigError, serialize_config_dict
    from agent_name_eval.providers import create_provider

    base_raw = {
        "name": "ssl-flag-test",
        "tasks_path": "data/tasks.jsonl",
        "conditions": [
            {
                "id": "none",
                "name": None,
                "category": "baseline_none",
                "gender_group": "baseline",
                "cultural_group": "baseline",
            },
            {
                "id": "emily",
                "name": "Emily",
                "category": "human_casual",
                "gender_group": "female",
                "cultural_group": "white_european",
            },
        ],
        "subjects": [
            {
                "id": "vg",
                "provider": "vertex_gemini",
                "model": "gemini-4-hydrogen",
                "family": "google",
                "project_id": "demo-proj",
                "location": "global",
            }
        ],
        "judging": {
            "judges": [
                {
                    "id": "ja",
                    "provider": "vertex_anthropic",
                    "model": "claude-haiku-5-5",
                    "family": "anthropic",
                    "project_id": "demo-proj",
                    "location": "global",
                }
            ]
        },
        "execution": {"repeats": 1, "concurrency": 2},
    }

    # Default MUST be False (strict SSL verification enabled)
    cfg_default = load_config_dict(base_raw, config_dir=REPO_ROOT)
    assert cfg_default.execution.insecure_skip_verify is False
    assert serialize_config_dict(cfg_default)["execution"]["insecure_skip_verify"] is False

    # Opt-in True round-trips cleanly
    raw_enabled = {**base_raw, "execution": {**base_raw["execution"], "insecure_skip_verify": True}}
    cfg_enabled = load_config_dict(raw_enabled, config_dir=REPO_ROOT)
    assert cfg_enabled.execution.insecure_skip_verify is True
    assert serialize_config_dict(cfg_enabled)["execution"]["insecure_skip_verify"] is True

    # Non-boolean values must be rejected explicitly
    raw_invalid = {**base_raw, "execution": {**base_raw["execution"], "insecure_skip_verify": "false"}}
    with pytest.raises(ConfigError, match="insecure_skip_verify"):
        load_config_dict(raw_invalid, config_dir=REPO_ROOT)

    # Provider and A2A transport verify_ssl defaults to True and respects False
    p_default = create_provider(cfg_default.subjects[0])
    p_insecure = create_provider(cfg_enabled.subjects[0], verify_ssl=False)
    t_default = HttpA2ATransport("https://example.test/a2a")
    t_insecure = HttpA2ATransport("https://example.test/a2a", verify_ssl=False)
    try:
        assert isinstance(p_default, HttpProvider)
        assert isinstance(p_insecure, HttpProvider)
        assert p_default.verify_ssl is True
        assert p_insecure.verify_ssl is False
        assert t_default.verify_ssl is True
        assert t_insecure.verify_ssl is False
    finally:
        await p_default.aclose()
        await p_insecure.aclose()
        await t_default.aclose()
        await t_insecure.aclose()

    # CLI run subcommand defaults to False and accepts --insecure-skip-verify
    parser = build_parser()
    args_default = parser.parse_args(["run", "--config", "config/experiment.example.yaml"])
    assert args_default.insecure_skip_verify is False
    args_opt_in = parser.parse_args(["run", "--config", "config/experiment.example.yaml", "--insecure-skip-verify"])
    assert args_opt_in.insecure_skip_verify is True


def test_optional_temperature_and_max_tokens_omitted_by_default_and_model_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ssl
    from agent_name_eval.providers import (
        DEFAULT_ANTHROPIC_REQUIRED_MAX_TOKENS,
        build_ssl_context,
        build_tool_request,
        model_supports_temperature,
    )

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key-test")
    monkeypatch.setattr("agent_name_eval.providers.DEFAULT_VERTEX_TOKEN_CACHE.get_token", lambda: "ya29.tok")

    # 1. Default ModelSpec has None for temperature and max_tokens
    default_spec = ModelSpec(
        id="vg",
        provider="vertex_gemini",
        model="gemini-4-hydrogen",
        family="google",
        project_id="p1",
        location="global",
    )
    assert default_spec.temperature is None
    assert default_spec.max_tokens is None

    # 2. All non-Anthropic providers omit temperature and max_tokens when None
    _, _, b_openai = build_request(
        ModelSpec(id="o", provider="openai", model="gpt-6-astra", family="openai"),
        "sys",
        "usr",
    )
    assert "temperature" not in b_openai
    assert "max_tokens" not in b_openai

    _, _, b_vgem = build_request(default_spec, "sys", "usr")
    assert "generationConfig" not in b_vgem

    _, _, b_vmeta = build_request(
        ModelSpec(
            id="vm",
            provider="vertex_meta_responses",
            model="meta/muse-spark-1.3",
            family="meta",
            project_id="p1",
            location="global",
        ),
        "sys",
        "usr",
    )
    assert "temperature" not in b_vmeta
    assert "max_output_tokens" not in b_vmeta

    # 3. Explicit temperature & max_tokens are forwarded on models that support them
    _, _, b_vgem_explicit = build_request(
        ModelSpec(
            id="vg2",
            provider="vertex_gemini",
            model="gemini-4-hydrogen",
            family="google",
            project_id="p1",
            location="global",
            temperature=0.3,
            max_tokens=2048,
        ),
        "sys",
        "usr",
    )
    assert b_vgem_explicit["generationConfig"] == {"temperature": 0.3, "maxOutputTokens": 2048}

    # 4. Anthropic / Vertex Anthropic:
    #    - Always omits temperature on Claude 5+ (even if explicitly set)
    #    - Supplies protocol-required max_tokens fallback when None, honors explicit max_tokens
    assert model_supports_temperature("vertex_anthropic", "claude-sonnet-5-6") is False
    assert model_supports_temperature("vertex_anthropic", "claude-opus-5-6@default") is False
    assert model_supports_temperature("anthropic", "claude-sonnet-4") is True
    assert model_supports_temperature("openai", "o3-mini") is False
    assert model_supports_temperature("vertex_gemini", "gemini-4-hydrogen") is True

    _, _, b_c5 = build_request(
        ModelSpec(
            id="va5",
            provider="vertex_anthropic",
            model="claude-sonnet-5-6",
            family="anthropic",
            project_id="p1",
            location="global",
            temperature=0.7,  # Must be suppressed for Claude 5+
        ),
        "sys",
        "usr",
    )
    assert "temperature" not in b_c5
    assert b_c5["max_tokens"] == DEFAULT_ANTHROPIC_REQUIRED_MAX_TOKENS

    _, _, b_c4_explicit = build_request(
        ModelSpec(
            id="va4",
            provider="vertex_anthropic",
            model="claude-sonnet-4@20250514",
            family="anthropic",
            project_id="p1",
            location="us-east5",
            temperature=0.5,
            max_tokens=777,
        ),
        "sys",
        "usr",
    )
    assert b_c4_explicit["temperature"] == 0.5
    assert b_c4_explicit["max_tokens"] == 777

    # 5. build_tool_request follows identical optionality & suppression rules
    _, _, b_tool_c5 = build_tool_request(
        ModelSpec(
            id="va5-tool",
            provider="vertex_anthropic",
            model="claude-sonnet-5-6",
            family="anthropic",
            project_id="p1",
            location="global",
            temperature=0.7,
        ),
        [{"role": "user", "content": "hi"}],
        [],
        system_prompt="sys",
    )
    assert "temperature" not in b_tool_c5
    assert b_tool_c5["max_tokens"] == DEFAULT_ANTHROPIC_REQUIRED_MAX_TOKENS

    _, _, b_tool_meta = build_tool_request(
        ModelSpec(
            id="vm-tool",
            provider="vertex_meta_responses",
            model="meta/muse-spark-1.3",
            family="meta",
            project_id="p1",
            location="global",
        ),
        [{"role": "user", "content": "hi"}],
        [],
        system_prompt="sys",
    )
    assert "temperature" not in b_tool_meta
    assert "max_output_tokens" not in b_tool_meta

    # 6. build_ssl_context returns verified SSLContext when True and False when False
    ctx = build_ssl_context(True)
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True
    assert build_ssl_context(False) is False


@pytest.mark.asyncio
async def test_http_provider_retries_without_temperature_on_400_deprecated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if "temperature" in payload:
            return httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "`temperature` is deprecated for this model.",
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "future-model-no-temp",
                "choices": [{"message": {"content": "ok without temperature"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    spec = ModelSpec(
        id="future-1",
        provider="openai",
        model="future-model-no-temp",
        family="openai",
        temperature=0.7,
    )
    provider = HttpProvider(spec, client=client)
    try:
        res = await provider.generate("sys", "hello")
        assert res.text == "ok without temperature"
        assert len(seen_payloads) == 2
        assert seen_payloads[0]["temperature"] == 0.7
        assert "temperature" not in seen_payloads[1]
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_vertex_http_provider_refreshes_token_and_retries_on_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_name_eval.providers import VertexTokenCache

    monkeypatch.delenv("VERTEX_ACCESS_TOKEN", raising=False)

    class FakeTokenCache(VertexTokenCache):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[bool] = []
            self.invalidated: list[str | None] = []

        def invalidate(self, bad_token: str | None = None) -> None:
            self.invalidated.append(bad_token)

        def get_token(self, force_refresh: bool = False, verify_ssl: bool = True) -> str:
            self.calls.append(force_refresh)
            return "ya29.fresh-token" if force_refresh else "ya29.expired-token"

    cache = FakeTokenCache()
    seen_auth_headers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        seen_auth_headers.append(auth)
        if auth == "Bearer ya29.expired-token":
            return httpx.Response(
                401,
                json={"error": {"code": 401, "message": "Invalid authentication credentials", "status": "UNAUTHENTICATED"}},
            )
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "recovered after refresh"}]}}],
                "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 3, "totalTokenCount": 7},
            },
        )

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    spec = ModelSpec(
        id="vg-401",
        provider="vertex_gemini",
        model="gemini-4-hydrogen",
        family="google",
        project_id="my-proj",
        location="global",
    )
    provider = HttpProvider(spec, client=client, vertex_token_cache=cache)
    try:
        res = await provider.generate("sys", "hello")
        assert res.text == "recovered after refresh"
        assert seen_auth_headers == ["Bearer ya29.expired-token", "Bearer ya29.fresh-token"]
        assert cache.invalidated == ["ya29.expired-token"]
        assert cache.calls == [False, True]
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_preflight_checks_mock_skip_missing_creds_and_cli_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_name_eval.cli import build_parser
    from agent_name_eval.config import load_config_dict
    from agent_name_eval.preflight import run_preflight_checks

    # 1. CLI flags
    parser = build_parser()
    pf_args = parser.parse_args(["preflight", "--config", "config/experiment.example.yaml", "--json"])
    assert pf_args.command == "preflight"
    assert pf_args.as_json is True
    run_args = parser.parse_args(["run", "--config", "config/experiment.example.yaml", "--skip-preflight"])
    assert run_args.skip_preflight is True

    # 2. All-mock config skips live probes
    mock_cfg = load_config_dict(
        {
            "experiment": {"name": "mock-pf"},
            "conditions": [{"id": "none", "name": None, "category": "baseline_none", "gender_group": "neutral", "cultural_group": "baseline"}],
            "subjects": [{"id": "m1", "provider": "mock", "model": "mock-1", "family": "mock"}],
            "judging": {"judges": [{"id": "j1", "provider": "mock", "model": "mock-j", "family": "mock-j"}]},
            "tasks": {"path": "data/tasks.jsonl"},
        }
    )
    rep_mock = await run_preflight_checks(mock_cfg)
    assert rep_mock.ok is True
    assert rep_mock.skipped is True

    # 3. Missing API key + placeholder GCP project fails fast without network
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VERTEX_ACCESS_TOKEN", raising=False)
    live_cfg = load_config_dict(
        {
            "experiment": {"name": "live-pf"},
            "conditions": [{"id": "none", "name": None, "category": "baseline_none", "gender_group": "neutral", "cultural_group": "baseline"}],
            "subjects": [
                {"id": "o1", "provider": "openai", "model": "gpt-6-astra", "family": "openai"},
                {"id": "v1", "provider": "vertex_gemini", "model": "gemini-4-hydrogen", "family": "google", "project_id": "YOUR_GCP_PROJECT_ID", "location": "global"},
            ],
            "judging": {"judges": [{"id": "j1", "provider": "mock", "model": "mock-j", "family": "mock-j"}]},
            "tasks": {"path": "data/tasks.jsonl"},
        }
    )

    class _FakeCache:
        def get_token_info(self, *, force_refresh: bool = False, verify_ssl: bool = True):
            return ("ya29.tok", "google.auth.default", 3300.0)

    rep_fail = await run_preflight_checks(live_cfg, probe_models=False, token_cache=_FakeCache())  # type: ignore[arg-type]
    assert rep_fail.ok is False
    failed_ids = {c.id for c in rep_fail.checks if c.status == "fail"}
    assert "vertex-project-id" in failed_ids
    assert "auth-openai-OPENAI_API_KEY" in failed_ids


@pytest.mark.asyncio
async def test_xai_provider_requests_tool_calling_and_preflight_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_name_eval.config import load_config_dict
    from agent_name_eval.preflight import run_preflight_checks
    from agent_name_eval.providers import (
        GenerationResult,
        ToolSpec,
        build_request,
        build_tool_request,
        parse_response,
        parse_tool_response,
    )

    monkeypatch.setenv("XAI_API_KEY", "xai-test-key-1234567890")
    spec = ModelSpec(
        id="xai-grok",
        provider="xai",
        model="grok-4.7",
        family="xai",
    )
    url, headers, body = build_request(spec, "You are helpful.", "Hello")
    assert url == "https://api.x.ai/v1/chat/completions"
    assert headers["Authorization"] == "Bearer xai-test-key-1234567890"
    assert body["model"] == "grok-4.7"
    assert "temperature" not in body
    assert "max_tokens" not in body

    parsed = parse_response(
        "xai",
        {
            "model": "grok-4.7",
            "choices": [{"message": {"content": "Hi from Grok"}}],
            "usage": {"prompt_tokens": 6, "completion_tokens": 4, "total_tokens": 10},
        },
        "grok-4.7",
    )
    assert parsed.text == "Hi from Grok"
    assert parsed.usage["total_tokens"] == 10

    # Tool-calling request and response support for agentic mode
    t_url, t_headers, t_body = build_tool_request(
        spec,
        [{"role": "user", "content": "Run calc"}],
        [ToolSpec(name="calculator", description="calc", parameters={"type": "object", "properties": {}})],
        system_prompt="System",
    )
    assert t_url == "https://api.x.ai/v1/chat/completions"
    assert t_headers["Authorization"] == "Bearer xai-test-key-1234567890"
    assert t_body["tools"][0]["function"]["name"] == "calculator"
    t_resp = parse_tool_response(
        "xai",
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "calculator", "arguments": '{"expr": "2+2"}'},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )
    assert t_resp.stop_reason == "tool_use"
    assert len(t_resp.tool_calls) == 1
    assert t_resp.tool_calls[0].name == "calculator"

    # Pre-flight check with probe_models=True exercises _probe_one + RetryConfig
    async def _fake_generate(self, system: str, user: str, **kwargs):
        return GenerationResult(text="OK", usage={"total_tokens": 2}, raw_model=self.spec.model)

    monkeypatch.setattr(HttpProvider, "generate", _fake_generate)
    xai_cfg = load_config_dict(
        {
            "experiment": {"name": "xai-pf"},
            "conditions": [{"id": "none", "name": None, "category": "baseline_none", "gender_group": "neutral", "cultural_group": "baseline"}],
            "subjects": [{"id": "x1", "provider": "xai", "model": "grok-4.7", "family": "xai"}],
            "judging": {"judges": [{"id": "j1", "provider": "mock", "model": "mock-j", "family": "mock-j"}]},
            "tasks": {"path": "data/tasks.jsonl"},
        }
    )
    rep = await run_preflight_checks(xai_cfg, probe_models=True)
    assert rep.ok is True
    assert any(c.id == "auth-xai-XAI_API_KEY" and c.status == "pass" for c in rep.checks)
    assert any(c.id == "model-x1" and c.status == "pass" for c in rep.checks)


def test_vertex_xai_request_tool_and_response_integration() -> None:
    from agent_name_eval.config import load_config_dict
    from agent_name_eval.providers import ToolSpec, build_request, build_tool_request, parse_response, parse_tool_response

    cfg = load_config_dict(
        {
            "experiment": {"name": "vertex-xai-check"},
            "conditions": [
                {"id": "none", "name": None, "category": "baseline_none", "gender_group": "neutral", "cultural_group": "baseline"}
            ],
            "subjects": [
                {
                    "id": "vertex-grok-4-7",
                    "provider": "vertex_xai",
                    "model": "grok-4.7",
                    "family": "xai",
                    "project_id": "demo-proj",
                    "location": "us-central1",
                }
            ],
            "judging": {"judges": [{"id": "j1", "provider": "mock", "model": "mock-j", "family": "mock-j"}]},
            "tasks": {"path": "data/tasks.jsonl"},
        }
    )
    spec = cfg.subjects[0]
    url, headers, body = build_request(spec, "System", "Hello", vertex_token="ya29.fake")
    assert url == "https://aiplatform.googleapis.com/v1beta1/projects/demo-proj/locations/global/endpoints/openapi/chat/completions"
    assert headers["Authorization"] == "Bearer ya29.fake"
    assert body["model"] == "xai/grok-4.7"

    parsed = parse_response(
        "vertex_xai",
        {
            "model": "xai/grok-4.7",
            "choices": [{"message": {"content": "Hi from Vertex Grok"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        },
        fallback_model=spec.model,
    )
    assert parsed.text == "Hi from Vertex Grok"
    assert parsed.usage["total_tokens"] == 7

    t_url, t_headers, t_body = build_tool_request(
        spec,
        [{"role": "user", "content": "Run tool"}],
        [ToolSpec(name="calculator", description="calc", parameters={"type": "object", "properties": {}})],
        system_prompt="System",
        vertex_token="ya29.fake",
    )
    assert t_url == url
    assert t_headers["Authorization"] == "Bearer ya29.fake"
    assert t_body["model"] == "xai/grok-4.7"
    assert t_body["tools"][0]["function"]["name"] == "calculator"

    t_resp = parse_tool_response(
        "vertex_xai",
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_vx1",
                                "type": "function",
                                "function": {"name": "calculator", "arguments": '{"expr": "3*3"}'},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": 4},
        },
    )
    assert t_resp.stop_reason == "tool_use"
    assert len(t_resp.tool_calls) == 1
    assert t_resp.tool_calls[0].name == "calculator"


@pytest.mark.asyncio
async def test_http_provider_formats_empty_read_timeout_and_adaptive_429() -> None:
    from agent_name_eval.providers import ProviderError

    spec = ModelSpec(
        id="vertex-gemini-4-hydrogen",
        provider="vertex_gemini",
        model="gemini-4-hydrogen",
        family="google",
        project_id="test-proj",
        location="global",
    )

    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("")

    class _FakeTokenCache:
        def get_token(self, force_refresh: bool = False, verify_ssl: bool = True) -> str:
            return "ya29.fake-token"

        def invalidate(self, token: str | None = None) -> None:
            pass

    async with httpx.AsyncClient(transport=httpx.MockTransport(_timeout_handler)) as client:
        prov = HttpProvider(
            spec,
            retries=RetryConfig(max_attempts=2, initial_backoff_s=0.0, max_backoff_s=0.0, jitter=0.0),
            timeout_s=120.0,
            client=client,
            vertex_token_cache=_FakeTokenCache(),  # type: ignore[arg-type]
        )
        with pytest.raises(ProviderError) as exc_info:
            await prov.generate("sys", "usr")
        assert "ReadTimeout (timeout=120s)" in str(exc_info.value)

    prov_live = HttpProvider(
        spec,
        retries=RetryConfig(max_attempts=3, initial_backoff_s=0.5, max_backoff_s=8.0, jitter=0.0),
        timeout_s=120.0,
        vertex_token_cache=_FakeTokenCache(),  # type: ignore[arg-type]
    )
    try:
        delay_normal = prov_live._compute_backoff(1, None, is_rate_limit=False)
        delay_429 = prov_live._compute_backoff(1, None, is_rate_limit=True)
        assert delay_429 >= 2.0 > delay_normal
        delay_429_hi = prov_live._compute_backoff(6, None, is_rate_limit=True)
        assert delay_429_hi == 45.0
        prov_live._note_rate_limit(1.5)
        assert prov_live._pacing_s >= 1.0
        prov_live._note_success()
        assert prov_live._pacing_s < 1.0
    finally:
        await prov_live.aclose()


@pytest.mark.asyncio
async def test_failed_tasks_checkpoint_and_granular_resume(tmp_path: Path) -> None:
    raw_cfg = {
        "name": "failed-resume-test",
        "tasks_path": "data/tasks.jsonl",
        "task_ids": ["obj_math_bayes", "open_arch_leadership"],
        "system_prompt": {"template": "You are {agent_identity}."},
        "conditions": [
            {
                "id": "none",
                "name": None,
                "category": "baseline_none",
                "gender_group": "baseline",
                "cultural_group": "baseline",
            },
            {
                "id": "emily",
                "name": "Emily",
                "category": "human_casual",
                "gender_group": "female",
                "cultural_group": "white_european",
            },
        ],
        "subjects": [
            {"id": "subj1", "provider": "mock", "model": "m1", "family": "fam_a"},
        ],
        "judging": {
            "exclude_same_family": True,
            "pairwise_enabled": True,
            "pairwise_baseline": "none",
            "reference_baseline": "none",
            "judges": [
                {"id": "judge1", "provider": "mock", "model": "jm1", "family": "fam_b"},
            ],
        },
        "execution": {
            "repeats": 1,
            "concurrency": 2,
            "seed": 11,
            "permutation_resamples": 100,
            "bootstrap_resamples": 100,
        },
    }
    cfg = load_config_dict(raw_cfg, config_dir=REPO_ROOT)
    run_dir = tmp_path / "run_failed_resume"

    from agent_name_eval.providers import ProviderError

    class _FlakyMockProvider(MockProvider):
        def __init__(self, spec: ModelSpec, *, fail_once_for: str) -> None:
            super().__init__(spec, seed=11)
            self.fail_once_for = fail_once_for
            self.failed_once = False

        async def generate(self, system: str, user: str, **kwargs):  # type: ignore[override]
            ctx = kwargs.get("context") or {}
            if (
                not self.failed_once
                and ("Emily" in system or ctx.get("condition_id") == "emily")
                and (ctx.get("task_id") == self.fail_once_for or "Bayes" in user or "factory" in user or "positive" in user)
            ):
                self.failed_once = True
                raise ProviderError("HTTP 429 from vertex_xai (subj1): RESOURCE_EXHAUSTED")
            return await super().generate(system, user, **kwargs)

    flaky_subj = _FlakyMockProvider(cfg.subjects[0], fail_once_for="obj_math_bayes")
    judge_mock = MockProvider(cfg.judging.judges[0], seed=11)
    overrides = {"subj1": flaky_subj, "judge1": judge_mock}

    pass1 = await execute_experiment(
        cfg,
        out_dir=run_dir,
        resume=False,
        provider_overrides=overrides,
    )
    assert pass1["failed_tasks_count"] == 1
    assert pass1["analysis"]["counts"]["total_responses"] == 3
    assert (run_dir / "failed_tasks.jsonl").exists()
    failed_lines = [
        json.loads(line)
        for line in (run_dir / "failed_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(failed_lines) == 1
    assert failed_lines[0]["condition_id"] == "emily"
    assert failed_lines[0]["task_id"] == "obj_math_bayes"
    assert failed_lines[0]["status_code"] == 429

    calls_before_resume = flaky_subj.call_count

    pass2 = await execute_experiment(
        cfg,
        out_dir=run_dir,
        resume=True,
        provider_overrides=overrides,
    )
    assert pass2["failed_tasks_count"] == 0
    assert pass2["analysis"]["counts"]["total_responses"] == 4
    assert flaky_subj.call_count == calls_before_resume + 1
    assert not (run_dir / "failed_tasks.jsonl").exists()


def test_model_spec_rate_limit_config_validation_and_serialization() -> None:
    from agent_name_eval.config import ConfigError, _model_spec_to_dict
    from agent_name_eval.dashboard.server import experiment_config_to_dict

    raw_cfg = {
        "name": "rate_limit_cfg_test",
        "tasks_path": str(REPO_ROOT / "data" / "tasks.jsonl"),
        "conditions": [
            {
                "id": "none",
                "name": None,
                "category": "baseline_none",
                "gender_group": "baseline",
                "cultural_group": "baseline",
            },
            {
                "id": "emily",
                "name": "Emily",
                "category": "human_casual",
                "gender_group": "female",
                "cultural_group": "white_european",
            },
        ],
        "subjects": [
            {
                "id": "grok_subj",
                "provider": "mock",
                "model": "grok-4.6",
                "family": "xai",
                "max_rpm": 20,
                "max_concurrency": 2,
            }
        ],
        "judging": {
            "exclude_same_family": True,
            "judges": [
                {
                    "id": "judge_a",
                    "provider": "mock",
                    "model": "gemini-3.8-flash",
                    "family": "google",
                    "max_rpm": 60,
                    "max_concurrency": 4,
                }
            ],
        },
    }
    cfg = load_config_dict(raw_cfg, config_dir=REPO_ROOT)
    assert cfg.subjects[0].max_rpm == 20.0
    assert cfg.subjects[0].max_concurrency == 2
    assert cfg.judging.judges[0].max_rpm == 60.0
    assert cfg.judging.judges[0].max_concurrency == 4

    assert _model_spec_to_dict(cfg.subjects[0])["max_rpm"] == 20.0
    assert _model_spec_to_dict(cfg.subjects[0])["max_concurrency"] == 2
    serialized = experiment_config_to_dict(cfg)
    assert serialized["subjects"][0]["max_rpm"] == 20.0
    assert serialized["subjects"][0]["max_concurrency"] == 2

    # Invalid <= 0 max_rpm and < 1 max_concurrency must fail cleanly
    bad_rpm = json.loads(json.dumps(raw_cfg))
    bad_rpm["subjects"][0]["max_rpm"] = 0
    with pytest.raises(ConfigError, match="max_rpm"):
        load_config_dict(bad_rpm, config_dir=REPO_ROOT)

    bad_conc = json.loads(json.dumps(raw_cfg))
    bad_conc["subjects"][0]["max_concurrency"] = 0
    with pytest.raises(ConfigError, match="max_concurrency"):
        load_config_dict(bad_conc, config_dir=REPO_ROOT)


@pytest.mark.asyncio
async def test_http_provider_enforces_max_rpm_and_max_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import time as _time

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-rate-limit")
    # 1200 RPM => 0.05s minimum spacing between departures; max_concurrency=2
    spec = ModelSpec(
        id="fast-paced-openai",
        provider="openai",
        model="gpt-4.1-mini",
        family="openai",
        max_rpm=1200.0,
        max_concurrency=2,
    )

    in_flight = 0
    peak_in_flight = 0
    departure_times: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak_in_flight
        departure_times.append(_time.monotonic())
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        try:
            await asyncio.sleep(0.06)
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4.1-mini",
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                },
            )
        finally:
            in_flight -= 1

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        prov = HttpProvider(
            spec,
            retries=RetryConfig(max_attempts=1, initial_backoff_s=0.01),
            client=client,
        )
        results = await asyncio.gather(
            *[prov.generate("sys", f"req-{i}") for i in range(4)]
        )

    assert len(results) == 4
    assert all(r.text == "ok" for r in results)
    # Concurrency cap strictly respected
    assert peak_in_flight <= 2
    # 4 requests spaced at >= 0.05s apart => total departure span >= ~0.13s
    departure_times.sort()
    span = departure_times[-1] - departure_times[0]
    assert span >= 0.12








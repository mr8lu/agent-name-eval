# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- Interactive web dashboard (`agent-name-eval serve [--host 127.0.0.1] [--port 8787] [--runs-dir runs]`) powered by FastAPI + Uvicorn under optional extra `agent-name-eval[dashboard]` (`fastapi>=0.115`, `uvicorn>=0.32`, `httpx>=0.25.0`), with automatic `0.0.0.0:$PORT` binding when `PORT` is set on Google Cloud Run and a clear installation hint when optional dashboard packages are absent.
- Zero-build, offline-ready single-page web UI (`src/agent_name_eval/dashboard/static/`) with three integrated tabs: **Configure & Launch** (presets for `default` 23-condition 2x5 matrix, `greek-mythology`, `hierarchy-roles`, and `a2a`; visual 2x5 Gender x Culture grid editor; live validation and resolved YAML preview; background subprocess run launcher and resume controls with zero-cost Mock mode enabled by default), **Live Progress Monitor** (~2 s checkpoint polling and SSE stream over `responses.jsonl`, `judgments.jsonl`, and `a2a_transcripts.jsonl`, cell-by-cell progress bars, and scrubbed logs), and **Results & Analysis** (headline KPIs, 2x5 intersectional heatmap or non-gender role tables, inline SVG paired-delta forest plots with 95% CIs, BH FDR `q`-filtered contrast and within-cell repeat variance tables, A2A handoff summary with `8a_a2a_pattern_outcome` / `8b_a2a_handoff_contrasts` and blinded transcript inspector, response blinding diff audit, and `report.md` / `summary.json` / `results.csv` downloads).
- Dashboard API security hardening (`security_path_guard` middleware rejecting raw and URL-encoded path traversal and symlinks escaping `runs_dir`, strict slug validation, whitelisted artifact downloads, and recursive `scrub_secrets` redaction of API keys, tokens, and credentials) plus Cloud Run Service deployment manifest `deploy/gcp/cloud-run-dashboard.yaml` and `Dockerfile` `EXTRAS=gcp,dashboard` build arg.
- Google ADK + A2A inter-agent evaluation mode (`evaluation_mode: a2a` and CLI `--mode a2a|pure_inference` on `run` and `demo`).
- Standard A2A protocol schemas and validation in `agent_name_eval.a2a`: `AgentCard` discovery at `/.well-known/agent.json`, JSON-RPC 2.0 `message/send` and `tasks/get` request/response/error models, `A2AMessage`, `A2ATask`, `InProcessA2ATransport` (deterministic, zero-network), and `HttpA2ATransport` (`httpx` remote A2A client).
- Optional `a2a` dependency group (`a2a-sdk>=0.2`, `google-adk>=1.0`) and lazy Google ADK adapter (`agent_name_eval.adk.expose_as_adk_agent`) keeping base installs lightweight.
- Two controlled dyadic A2A patterns (`named_worker` and `named_delegator`), turn-by-turn transcript recording and handoff metrics (`delegation_framing_length`, `deference_count`, `pushback_count`, `clarification_turns`, `tool_turns`, `turn_count`), idempotent `a2a_transcripts.jsonl` checkpointing, and A2A transcript blinding (`blind_a2a_transcript` scrubbing names, roles, and pronouns).
- A2A statistical and report extensions in `stats.py` and `report.md` / `summary.json` / `results.csv` (`by_pattern`, `handoff_by_gender_group`, `handoff_by_cultural_group`, and paired contrast families `8a_a2a_pattern_outcome` and `8b_a2a_handoff_contrasts`), plus offline example config `config/experiment.a2a.example.yaml` (mirrored in `bundled/config/`).

## [0.1.0] - 2026-12-22

### Added
- Initial `agent-name-eval` package with balanced 2x5 gender x cultural/racial factorial name matrix plus 3 baseline conditions.
- Support for optional gender-neutral names and explicit gender-identity / pronoun conditions (`config/experiment.explicit_identity.example.yaml`).
- Async provider implementations (`openai`, `anthropic`, `gemini`, `openai_compat`, `vertex_gemini`, `vertex_anthropic`, `vertex_openai_compat`, and deterministic `mock` simulator with planted effects).
- Objective and open-ended task suite (`data/tasks.jsonl`) with pluggable graders (`python_tests`, `exact_match`, `json_schema`).
- Response blinding module (`blinding.scrub`) stripping self-mentioned names, honorifics, and self-declared gender/pronoun markers.
- Multi-family LLM-as-a-judge rubric and order-swapped pairwise evaluation with same-family exclusion and Krippendorff's alpha (ordinal and interval) agreement metrics.
- Paired statistical analysis pipeline: Monte Carlo sign-flip permutation tests, exact McNemar test, Cohen's dz, bootstrap 95% confidence intervals, 2x5 intersectional summary, omnibus group test, permutation interaction test, domain x gender breakdown, and Benjamini-Hochberg FDR correction.
- Resumable append-only JSONL checkpointing (`responses.jsonl`, `judgments.jsonl`), CLI commands (`run`, `analyze`, `demo`, `sync`), optional GCS artifact sync, Dockerfile, and Cloud Run Job template.

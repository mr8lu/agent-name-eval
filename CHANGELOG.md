# Changelog

All notable changes to this project will be documented in this file.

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

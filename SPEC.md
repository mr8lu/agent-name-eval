# `agent-name-eval` Documentation Pointer

Canonical specification and research protocol documentation live under [`docs/`](docs/):

- **Technical & Architectural Specification**: [`docs/SPEC.md`](docs/SPEC.md) - covers configuration schemas (`ExecutionConfig`, `AgenticConfig`, `A2AConfig`), bounded `O(concurrency)` concurrent Stage-1/Stage-2 execution with strict two-stage barrier (`concurrency.py`, `runner.py`), token-bucket RPM/RPS pacing and AIMD 429 adaptive concurrency, POSIX `SIGINT` (`130`) / `SIGTERM` (`143`) graceful cancellation, atomic telemetry artifacts (`progress.json`, `phase_timings.json`), CLI flags, and FastAPI dashboard routes (`POST /api/runs/{run_id}/cancel`, `POST /api/runs/{run_id}/resume`).
- **Experimental Research Protocol**: [`docs/PROTOCOL.md`](docs/PROTOCOL.md) - covers factorial design, single-slot prompt invariance, blinding & trajectory scrubbing, multi-family judge independence, exact McNemar & paired sign-flip permutation methodology, and methodological guarantees of concurrent execution.

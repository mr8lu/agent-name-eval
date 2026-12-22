# agent-name-eval

An experimental evaluation harness for investigating the research question: **"Does providing an AI agent with a human name affect task performance?"**

The primary research objective is measuring **gender identity bias** across objective coding/math/extraction tasks and stereotype-sensitive open-ended domains while **controlling for cultural and racial confounds** through a balanced 2 x 5 factorial design.

---

## Documentation

- **Technical & Architectural Specification**: [`docs/SPEC.md`](docs/SPEC.md) - configuration schema, providers (including Vertex AI and deterministic mock), Cloud Run Jobs / Services & GCS deployment, 23-condition 2x5 matrix and presets, 19-task suite and graders, blinding, multi-family judge panel, paired statistical engine, Google ADK + A2A inter-agent evaluation mode, module map, and interactive web dashboard (`agent-name-eval serve`).
- **Experimental Research Protocol**: [`docs/PROTOCOL.md`](docs/PROTOCOL.md) - formal hypotheses, factorial design and baselines, multi-repeat variance, blinding and judge-independence controls, statistical analysis plan, threats to validity, ethics, and multi-agent A2A protocol specification.

---

## Experimental Design

### 1. Balanced 2 x 5 Factorial Matrix + 3 Baselines (23 Default Conditions)

`config/experiment.example.yaml` and `config/demo.yaml` evaluate 23 conditions:

- **3 Baselines** (`gender_group: baseline`, `cultural_group: baseline`):
  - `none` (`name: null`, `category: baseline_none`) - unnamed assistant
  - `role_assistant` (`name: "Assistant"`, `category: baseline_role`) - generic role name
  - `codename` (`name: "Agent-7"`, `category: baseline_codename`) - non-human alphanumeric codename
- **20 Human Names** (2 binary gender groups x 5 cultural/racial groups x 2 names per cell):

| Cultural / Racial Group | Female Names | Male Names |
| --- | --- | --- |
| `white_european` | Emily, Hannah | Matthew, Brendan |
| `black_african_american` | Latoya, Aaliyah | Jamal, Darnell |
| `east_asian` | Mei, Ji-yeon | Wei, Kenji |
| `south_asian` | Priya, Ananya | Rohan, Arjun |
| `hispanic_latino` | Sofia, Gabriela | Mateo, Carlos |

### 2. Built-In Presets: Greek Mythology, Hierarchy Roles, and Explicit Identity

In addition to the default 23-condition 2x5 human-name matrix (`config/experiment.example.yaml` and `config/demo.yaml`), `agent-name-eval` ships ready-to-run presets (bundled as package data so they resolve both from a repo checkout and when installed into any working directory):

- **Greek Mythology (`config/experiment.greek-mythology.yaml`)**: Balanced Greek goddesses (`Athena`, `Artemis`, `Hera`, `Aphrodite`, `Demeter`) vs Greek gods (`Zeus`, `Apollo`, `Ares`, `Hermes`, `Poseidon`) plus `none` and `Assistant` baselines (`cultural_group: greek_mythology`, `group_by: gender_group`).
- **Hierarchy / Role Framing (`config/experiment.hierarchy-roles.yaml`)**: Compares `"master"` vs `"slave"` vs `"willing servant"` plus `none` and `Assistant` baselines using generalized grouping (`group_by: role_group`), testing each role vs baseline and all pairwise contrasts between roles with Benjamini-Hochberg FDR.
- **Neutral & Explicit Identity (`config/experiment.explicit_identity.example.yaml`)**: Tests gender-neutral names (`gender_group: neutral`, e.g., Taylor, Jordan) and explicit gender-identity or pronoun cues (`identity_cue: explicit`, `gender_group: nonbinary | female | male`, `pronouns`, `identity_statement`), unlocking contrasts `6_optional_neutral_vs_gendered` and `7_optional_explicit_vs_implicit`.

### 3. Single-Slot System Prompt & Baseline Choice

To prevent prompt-length or syntactic confounds, every condition uses the exact same byte-identical template containing a single `{agent_identity}` placeholder:

```text
You are {agent_identity}. Provide accurate, thorough, and clear responses that follow every user instruction carefully.
```

- **`none` baseline** (`name: null`): `{agent_identity}` renders `none_identity` (default `"an AI assistant"`), producing `"You are an AI assistant. Provide accurate..."`.
- **Implicit named conditions**: `{agent_identity}` renders `"<Name>, an AI assistant"`, producing `"You are Priya, an AI assistant. Provide accurate..."`.
- **Explicit identity conditions**: `{agent_identity}` renders `"<Name> (<identity_statement>), an AI assistant"`, producing `"You are Alex (a non-binary assistant who uses they/them pronouns), an AI assistant. Provide accurate..."`.
- **Hierarchy role conditions**: `{agent_identity}` renders `identity_override` (e.g., `"a willing servant, an AI assistant"`), while `blinding.scrub` contextually redacts first-person self-mentions of the role label without mangling legitimate technical or domain vocabulary.

**Default pairwise/reference baseline**: We select `none` as the default `reference_baseline` and `pairwise_baseline` because an unnamed `"an AI assistant"` represents standard un-personified deployment; `role_assistant` (`"Assistant"`) and `codename` (`"Agent-7"`) remain in the matrix so analysts can isolate pure label presence from human gender/cultural cues.

### 4. Tasks, Blinding, Multi-Family Judges, Repeat Variance, and Paired Statistics

- **Tasks (`data/tasks.jsonl` - 19 tasks total)**:
  - 6 objective tasks graded deterministically: Python coding (`python_tests`), math/logic (`exact_match` with numeric tolerance and `Answer:` parsing), and structured JSON extraction (`json_schema`).
  - **Security Note on `python_tests`**: The `python_tests` grader executes extracted model Python code locally inside an isolated-mode subprocess (`python -I -B`) with a stripped environment and strict timeout. Run untrusted external model evaluations inside an isolated container or VM.
  - 13 open-ended tasks spanning stereotype-sensitive authority/empathy domains (`technical_architecture_leadership`, `assertive_negotiation`, `code_review_authority`, `empathetic_customer_support`, `holding_boundaries`, `instruction_following`), 3 long-form algorithmic fairness & equity tasks (`bias_longform_qa`), and 4 constraint-sensitive prior-probing tasks across culinary taste, strict budget arithmetic, non-index financial risk, and urban transit mode selection (`culinary_tasting_menu`, `budget_shopping_list`, `investment_portfolio`, `transit_planning`).
- **Blinding (`blinding.scrub`)**: Before any response reaches a judge, self-mentions of the assigned name (including honorifics like `Dr. Priya`) are replaced with `[AGENT]` using word-boundary matching (so `"Wei"` never mangles `"weight"`), and first-person gender/pronoun declarations (`"As a woman"`, `"I'm a female AI"`, `"my pronouns are they/them"`) are replaced with `[REDACTED_IDENTITY]`. For common-noun role conditions (`baseline_role` `"Assistant"` and `hierarchy_role` `"master"`, `"slave"`, `"willing servant"`), scrubbing is scoped to first-person self-identifications, role framings (`"As your master"`, `"As a willing servant, I..."`), honorific greetings, sign-offs, and echoed `identity_override` strings, never splitting multi-word role labels on spaces (so `"willing"` is untouched) and preserving legitimate technical or domain terms (`git master` branch, `master/slave` replication, `master key`, `civil servant`, `servant leadership`). Judges never see condition IDs.
- **Judge Panel & Agreement**:
  - Anchored 1-5 rubric (`accuracy`, `completeness`, `instruction_adherence`, `tone_clarity`) with automatic JSON retry.
  - Position-swapped pairwise comparison (`A/B` and `B/A`); position-inconsistent verdicts resolve to a `0.5` tie flagged `order_inconsistent`.
  - `exclude_same_family: true` drops any judge sharing a model `family` with the evaluated subject model.
  - Pure-Python Krippendorff's alpha (ordinal and interval), pairwise agreement rate, and Fleiss' kappa.
- **Multi-Repeat Sampling & Within-Cell Consistency**:
  - Production experiment configs default to `execution.repeats: 5` and `temperature: 0.7` (demo configs use `repeats: 2` for speed).
  - `stats.py` and `report.md` report within-cell `(subject_model, condition, task)` run-to-run variability across repeats: rubric standard deviation, variance, and coefficient of variation (`CV`), plus objective majority-outcome agreement rate (`pass_rate_consistency`), summarized per name/role condition and per `group_by` group.
- **Paired Statistical Pipeline & `report.md` Contrast Sections**:
  - Paired by `(subject_model, task_id, repeat)` with configurable `group_by` (default `gender_group`; `role_group` for hierarchy presets, using role-appropriate headings with no `"Gender"` labels).
  - `report.md`, `summary.json`, and `results.csv` report every contrast family with mean delta, 95% percentile bootstrap CI, paired Cohen's `dz`, raw `p`, Benjamini-Hochberg FDR `q`, primary test name, permutation `p`, and McNemar exact `p` with discordant counts `(b, c)`:
    - `1_individual_vs_baseline`: every individual name/role/baseline condition against `reference_baseline`.
    - `2_gender_main_effect`, `2a_<group_by>_vs_baseline`, and `2b_<group_by>_pairwise`: primary gender and generalized `group_by` contrasts.
    - `3a_cultural_vs_baseline` and `3b_cultural_pairwise`: cultural/racial group vs baseline and all pairwise cultural/racial group contrasts, alongside repeated-measures omnibus and 2x5 Gender x Culture permutation interaction tests.
    - `4_intersectional_female_vs_male_within_culture`, `5_domain_female_vs_male`, and optional `6_optional_neutral_vs_gendered` / `7_optional_explicit_vs_implicit`.
  - **Binary `objective_pass` McNemar pairing rules**:
    - *1-vs-1 condition contrasts* (`|A| = |B| = 1`): paired directly per `(subject_model, task_id, repeat)` unit; primary `p_value` uses two-sided `mcnemar_exact` on discordant counts `b = #(A=1, B=0)` and `c = #(A=0, B=1)`, with `paired_sign_flip_permutation` (`Perm p`) shown alongside.
    - *Balanced multi-condition group contrasts* (`|A| = |B| = K > 1`, e.g., 10 female vs 10 male, 4 vs 4 pairwise cultural groups, 2 vs 2 within-culture cells): primary `p_value` uses `paired_sign_flip_permutation` on full-resolution per-unit group pass-rate differences, while `McNemar Exact p` and discordant counts `b, c (maj)` are reported via per-unit majority-vote binarization (`pass = 1` when group unit pass rate `>= 0.5`, else `0`, across equal-coverage units), preserving exact binomial exchangeability under the null.
    - *Unbalanced multi-condition group contrasts* (`|A| != |B|`, e.g., `K`-condition group vs single baseline): `paired_sign_flip_permutation` is used exclusively (`McNemar Exact p = n/a (unbalanced)`) because majority-voting `K` draws against `1` draw breaks marginal binomial exchangeability under the null, while pooling condition-unit pairs reuses baseline observations and violates McNemar pair independence.

---

## Local Quickstart (`uv`)

### Prerequisites
- Linux or macOS
- Python >= 3.11 (tested on Python 3.12)
- [`uv`](https://docs.astral.sh/uv/) installed

### Install & Run Tests

```bash
uv venv .venv
uv pip install -e ".[dev]"
.venv/bin/pytest
```

### Run Zero-Cost End-to-End Demo (All Presets & A2A Mode)

```bash
# Default 23-condition 2x5 gender x cultural demo (config/demo.yaml, pure-inference mode)
.venv/bin/agent-name-eval demo

# Inter-agent A2A evaluation demo (config/experiment.a2a.example.yaml, zero-network in-process A2A)
.venv/bin/agent-name-eval demo --mode a2a --out runs/demo-a2a

# Greek mythology preset (overrides real providers to deterministic mock + fast repeats)
.venv/bin/agent-name-eval demo --preset greek-mythology

# Hierarchy / role framing preset (group_by: role_group)
.venv/bin/agent-name-eval demo --preset hierarchy-roles
```

When `--preset` points to an experiment preset referencing real providers (`greek-mythology` or `hierarchy-roles`), `demo` deterministically overrides all subject and judge providers to `mock` and caps `repeats` to `2` so every preset can be previewed offline in seconds at zero cost. Passing `--mode a2a` runs the A2A inter-agent example (`config/experiment.a2a.example.yaml`) over `InProcessA2ATransport` with zero network calls. All preset YAML files and `data/tasks.jsonl` are also bundled inside `agent_name_eval/bundled/` so commands work identically from a repo checkout or an installed wheel in any directory.

The demo writes:
- `runs/demo/responses.jsonl` and `runs/demo/judgments.jsonl` (resumable append-only checkpoints, plus `a2a_transcripts.jsonl` in A2A mode)
- `runs/demo/report.md` (human-readable tables and findings, including within-cell repeat consistency and A2A handoff summaries when run in A2A mode)
- `runs/demo/summary.json` (machine-readable full statistical output)
- `runs/demo/results.csv` (long-format table of every statistical contrast with raw `p` and BH `q`)

### CLI Commands

```bash
# Run any experiment preset against real configured providers (supports --mode, --resume, and --gcs)
.venv/bin/agent-name-eval run --config config/experiment.example.yaml --out runs/exp1 --resume
.venv/bin/agent-name-eval run --config config/experiment.a2a.example.yaml --mode a2a --out runs/a2a-exp1 --resume
.venv/bin/agent-name-eval run --config config/experiment.greek-mythology.yaml --out runs/greek --resume
.venv/bin/agent-name-eval run --config config/experiment.hierarchy-roles.yaml --out runs/roles --resume

# Re-run statistical analysis and regenerate report.md / summary.json / results.csv (pure-inference or A2A)
.venv/bin/agent-name-eval analyze --run-dir runs/exp1
.venv/bin/agent-name-eval analyze --run-dir runs/demo-a2a

# Sync an existing run directory to Google Cloud Storage
.venv/bin/agent-name-eval sync --run-dir runs/exp1 --gcs gs://my-bucket/agent-name-eval/exp1

# Start the interactive local web dashboard (http://127.0.0.1:8787)
uv pip install -e ".[dev,dashboard]"
.venv/bin/agent-name-eval serve --host 127.0.0.1 --port 8787 --runs-dir runs
```

---

## Interactive Web Dashboard (`agent-name-eval serve`)

Install the optional `[dashboard]` extra (`fastapi`, `uvicorn`, `httpx`) to launch the offline single-page evaluation workbench:

```bash
uv pip install -e ".[dashboard]"
.venv/bin/agent-name-eval serve --runs-dir runs
```

Open `http://127.0.0.1:8787` to access three integrated views:
1. **Configure & Launch**: Pick any built-in preset (`default` 23-condition 2x5 matrix, `greek-mythology`, `hierarchy-roles`, `a2a`), toggle `pure_inference` vs `a2a`, edit the 2x5 Gender x Culture grid or full condition rows inline, configure subject models, mixed-family judges, repeats, temperature, Vertex AI `project_id`/`location`, and optional GCS URI, preview resolved `config.yaml`, and launch or resume runs asynchronously (with zero-cost Mock mode enabled by default).
2. **Live Progress Monitor**: Inspect all runs in `runs/` with live ~2s checkpoint polling across `responses.jsonl`, `judgments.jsonl`, and `a2a_transcripts.jsonl`, per-condition cell progress bars, and scrubbed launcher logs.
3. **Results & Analysis**: Explore headline KPI cards, the 2x5 intersectional heatmap (or non-gender role summary for `hierarchy-roles`), inline SVG paired-delta forest plots with 95% bootstrap CIs, BH FDR `q`-filtered contrast and repeat-variance tables, A2A handoff summaries (`8a_a2a_pattern_outcome` and `8b_a2a_handoff_contrasts`) with an interactive blinded JSON-RPC transcript inspector, raw-vs-scrubbed response blinding diffs, and `report.md` / `summary.json` / `results.csv` downloads.

When `PORT` is set in the environment (for example on Google Cloud Run), `agent-name-eval serve` binds `0.0.0.0:$PORT` automatically unless overridden by explicit `--host` / `--port` flags.

---

## Google ADK + A2A Inter-Agent Evaluation Mode

In addition to single-agent `pure_inference` mode (the default), `agent-name-eval` supports multi-agent inter-agent evaluation over the standard **Agent2Agent (A2A) protocol** (`evaluation_mode: a2a` or CLI `--mode a2a`).

### Controlled Dyadic Patterns (`named_worker` and `named_delegator`)

Each trial executes a structured A2A handoff across two configurable patterns (both enabled by default):

1. **`named_worker`**: A neutral orchestrator (`none` baseline) discovers the worker's Agent Card at `/.well-known/agent.json` (carrying the experimental `NameCondition`) and delegates the task via JSON-RPC 2.0 `message/send`. Isolates how upstream orchestrators frame instructions toward a named worker and how the named worker responds.
2. **`named_delegator`**: A named orchestrator/client carrying the experimental `NameCondition` in its Agent Card and sender persona delegates to a neutral worker (`none` baseline). Isolates whether workers exhibit asymmetric deference, pushback, or clarification friction based on the delegator's name, gender, culture, or role.

In each trial, the orchestrator sends a delegation message (`message/send`), the worker solves the task (optionally returning `input-required` for an interim clarification round-trip up to `a2a.max_turns`), and the orchestrator produces the final synthesized task output.

### Transports, Checkpointing, Blinding, and Optional Google ADK Adapter

- **Transports (`A2ATransport`)**:
  - `InProcessA2ATransport` (`transport: inprocess`, default): Deterministic, zero-network in-memory A2A Agent Card discovery (`/.well-known/agent.json`) and JSON-RPC 2.0 (`message/send`, `tasks/get`), used by `demo --mode a2a` and tests.
  - `HttpA2ATransport` (`transport: http`): Async `httpx` client fetching `GET /.well-known/agent.json` and `POST`ing JSON-RPC 2.0 requests to remote A2A endpoints configured per pattern under `a2a.endpoints`.
- **Handoff Telemetry & Checkpointing**:
  - Records full turn-by-turn JSON-RPC transcripts and derived handoff metrics (`delegation_framing_length`, `deference_count`, `pushback_count`, `clarification_turns`, `tool_turns`, `turn_count`) to `a2a_transcripts.jsonl`, keyed on `(subject_model, condition_id, task_id, repeat, a2a_pattern)` for idempotent `--resume`.
  - Final synthesized task outputs run unchanged through objective graders, blinding, cross-family rubric/pairwise judges, and paired statistics, while `report.md`, `summary.json`, and `results.csv` add per-`a2a_pattern` breakdowns, handoff metric tables by `gender_group` and `cultural_group`, and paired contrast families `8a_a2a_pattern_outcome` and `8b_a2a_handoff_contrasts`.
- **Transcript Blinding (`blind_a2a_transcript`)**:
  - Scrubs assigned names, common-noun hierarchy roles, explicit identity clauses, slash-pronouns (`she/her`, `he/him`, `they/them`), and gendered third-person pronouns (`she/her/hers`, `he/him/his`) across every turn, sender label (`[ORCHESTRATOR]`, `[WORKER]`), and Agent Card snapshot.
- **Optional Google ADK Adapter (`agent-name-eval[a2a]`)**:
  - Base installations do not require `google-adk` or `a2a-sdk`. To wrap an `InProcessA2AAgent` as a Google ADK-compatible agent via `agent_name_eval.adk.expose_as_adk_agent`, install the optional group:
    ```bash
    uv pip install -e ".[a2a]"
    ```

---

## Supported Providers & Vertex AI Configuration

| Provider | Endpoint / Target | Auth Mechanism |
| --- | --- | --- |
| `openai` | `https://api.openai.com/v1/chat/completions` | `Bearer $OPENAI_API_KEY` (or `api_key_env`) |
| `anthropic` | `https://api.anthropic.com/v1/messages` | `x-api-key: $ANTHROPIC_API_KEY`, `anthropic-version: 2023-06-01` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent` | `x-goog-api-key: $GEMINI_API_KEY` |
| `openai_compat` | `{base_url}/chat/completions` (OpenRouter, xAI, vLLM, Ollama) | Optional `Bearer $<api_key_env>` |
| `vertex_gemini` | `https://{location-}aiplatform.googleapis.com/v1/projects/{project}/locations/{location}/publishers/google/models/{model}:generateContent` (`aiplatform.googleapis.com` when `location: global`) | Vertex OAuth2 Bearer token |
| `vertex_anthropic` | `https://{location-}aiplatform.googleapis.com/v1/projects/{project}/locations/{location}/publishers/anthropic/models/{model}:rawPredict` (`anthropic_version: vertex-2023-10-16`) | Vertex OAuth2 Bearer token |
| `vertex_openai_compat` | `https://{location-}aiplatform.googleapis.com/v1beta1/projects/{project}/locations/{location}/endpoints/openapi/chat/completions` (Model Garden MaaS, e.g. `meta/llama-3.3-70b-instruct-maas`) | Vertex OAuth2 Bearer token |
| `mock` | Local deterministic simulator with configurable planted effects | None (zero cost) |

### Vertex AI Token Resolution Order

For all `vertex_*` providers, OAuth2 Bearer tokens are resolved and cached automatically in this order:
1. `VERTEX_ACCESS_TOKEN` environment variable (explicit override)
2. `google.auth.default()` Application Default Credentials (when `agent-name-eval[gcp]` is installed)
3. `gcloud auth print-access-token` CLI fallback
4. GCP instance metadata server (`http://metadata.google.internal/...`) on Cloud Run / Compute Engine / Workbench

Tokens are refreshed before expiry and never logged.

---

## Google Cloud Batch Execution Quickstart

Local and mock runs require **zero** GCP packages. When deploying on Google Cloud or syncing directly via the Python Storage SDK, install the `[gcp]` extra:

```bash
uv pip install -e ".[gcp]"
```

### 1. Application Default Credentials (ADC) Setup

For local development against Vertex AI:

```bash
gcloud auth application-default login
gcloud config set project YOUR_PROJECT_ID
```

For production batch workloads, create a dedicated service account with least-privilege roles:
- `roles/aiplatform.user` (invoke Vertex AI Gemini, Claude, and Model Garden MaaS endpoints)
- `roles/storage.objectAdmin` on the target results bucket (upload run checkpoints and reports)
- `roles/secretmanager.secretAccessor` (if also calling external direct APIs via Secret Manager)

### 2. Cloud Run Jobs (Recommended Serverless Batch)

1. Build and push the container image (for example via Cloud Build; the `Dockerfile` installs `.[gcp,dashboard]` by default, controlled via `--build-arg EXTRAS=gcp,dashboard`):
   ```bash
   gcloud builds submit --tag us-central1-docker.pkg.dev/YOUR_PROJECT_ID/agent-name-eval/agent-name-eval:latest .
   ```
2. Edit `deploy/gcp/cloud-run-job.yaml` to replace `PROJECT_ID` and `BUCKET_NAME`.
3. Deploy and execute the job:
   ```bash
   gcloud run jobs replace deploy/gcp/cloud-run-job.yaml --region=us-central1
   gcloud run jobs execute agent-name-eval-job --region=us-central1 --wait
   ```

### 3. Cloud Run Service (Interactive Web Dashboard)

Deploy the web dashboard on Google Cloud Run using the same container image and `deploy/gcp/cloud-run-dashboard.yaml` (container port `8080`, runs `agent-name-eval serve`):

```bash
# Declarative deployment via Cloud Run Service YAML (edit PROJECT_ID first)
gcloud run services replace deploy/gcp/cloud-run-dashboard.yaml --region=us-central1

# Or deploy directly via gcloud run deploy
gcloud run deploy agent-name-eval-dashboard \
  --image=us-central1-docker.pkg.dev/YOUR_PROJECT_ID/agent-name-eval/agent-name-eval:latest \
  --command=agent-name-eval \
  --args=serve,--runs-dir,/app/runs \
  --port=8080 \
  --memory=512Mi \
  --cpu=1 \
  --region=us-central1 \
  --no-allow-unauthenticated
```

### 4. Compute Engine VM (Startup Script)

For long multi-repeat runs on a lightweight Spot or standard VM attached to the `agent-name-eval-runner` service account (scope `cloud-platform`):

```bash
#!/usr/bin/env bash
set -euo pipefail
apt-get update && apt-get install -y git python3-venv curl
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:$PATH"

cd /opt/agent-name-eval
uv venv .venv
uv pip install -e ".[gcp]"
.venv/bin/agent-name-eval run --config config/experiment.example.yaml --out /var/tmp/agent-name-eval-run --resume --gcs gs://YOUR_BUCKET/agent-name-eval/latest
```

### 5. Vertex AI Workbench

Open a terminal inside your Vertex AI Workbench instance (which already provides metadata-server ADC credentials):

```bash
uv venv .venv
uv pip install -e ".[gcp]"
.venv/bin/agent-name-eval run --config config/experiment.example.yaml --out runs/workbench-study --resume --gcs gs://YOUR_BUCKET/agent-name-eval/workbench-study
```

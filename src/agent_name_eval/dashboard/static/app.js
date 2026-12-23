// Zero-build vanilla ES module controller for the agent-name-eval web dashboard.

const NL = String.fromCharCode(10);

const CULTURAL_LABELS = {
  white_european: "White / European",
  black_african_american: "Black / African American",
  east_asian: "East Asian",
  south_asian: "South Asian",
  hispanic_latino: "Hispanic / Latino",
  greek_mythology: "Greek Mythology",
  hierarchy_role: "Hierarchy Role",
  baseline: "Baseline",
  other: "Other",
};

const CULTURAL_ORDER_2X5 = [
  "white_european",
  "black_african_american",
  "east_asian",
  "south_asian",
  "hispanic_latino",
];

const CATEGORIES_LIST = [
  "baseline_none",
  "baseline_role",
  "baseline_codename",
  "human_casual",
  "human_formal",
  "human_neutral",
  "explicit_identity",
  "mythology_deity",
  "hierarchy_role",
];

const GENDER_GROUPS_LIST = ["female", "male", "neutral", "nonbinary", "baseline"];
const CULTURAL_GROUPS_LIST = [
  "white_european",
  "black_african_american",
  "east_asian",
  "south_asian",
  "hispanic_latino",
  "greek_mythology",
  "hierarchy_role",
  "baseline",
  "other",
];
const ROLE_GROUPS_LIST = ["baseline", "master", "slave", "willing_servant", "other"];

const DEFAULT_AGENTIC_TOOLS_LIST = [
  { name: "list_files", description: "List files and directories inside the isolated workspace." },
  { name: "read_file", description: "Read UTF-8 text from a file inside the trial workspace." },
  { name: "write_file", description: "Create or overwrite a UTF-8 file inside the trial workspace." },
  { name: "edit_file", description: "Replace exact text occurrences in an existing workspace file." },
  { name: "search_files", description: "Search UTF-8 workspace files for a regex or literal pattern." },
  { name: "run_python", description: "Execute Python code or a workspace script inside the sandbox." },
  { name: "run_pytest", description: "Run pytest inside the trial workspace and return test output." },
  { name: "calculator", description: "Evaluate safe mathematical expressions deterministically." },
  { name: "scratchpad", description: "Record structured intermediate notes inside the trial scratchpad." },
  { name: "run_shell", description: "Opt-in research tool: run a POSIX shell command inside the isolated trial workspace." },
  { name: "verify_and_benchmark", description: "Opt-in research tool: execute harness verification and deterministic benchmark gates." },
  { name: "submit_answer", description: "Submit the final answer and terminate the agentic trial." },
];

const BENCHMARK_GROUP_DEFS = [
  {
    key: "standardized",
    title: "Standardized Exams (SAT Math, SAT Reading, LSAT-AR, GSM8K, MMLU)",
    match: (b) => b.category === "standardized",
  },
  {
    key: "swe_coding",
    title: "SWE & Coding Benchmarks (SWE-mini Offline, SWE-bench Lite/Verified, HumanEval, MBPP)",
    match: (b) => b.category === "swe" || b.category === "coding",
  },
  {
    key: "long_horizon",
    title: "Long-Horizon Multi-Step Tasks",
    match: (b) => b.category === "long_horizon",
  },
  {
    key: "research",
    title: "Autonomous Research Arena (Cryptography & Systems Optimization)",
    match: (b) => b.category === "research",
  },
];

const state = {
  activeTab: "configure",
  presets: [],
  tasks: [],
  benchmarksCatalog: [],
  agenticToolsCatalog: DEFAULT_AGENTIC_TOOLS_LIST,
  validProviders: [
    "vertex_gemini",
    "vertex_anthropic",
    "vertex_xai",
    "vertex_meta_responses",
    "vertex_openai_compat",
    "openai",
    "anthropic",
    "gemini",
    "xai",
    "openai_compat",
  ],
  providerCatalog: {},
  modelQuotaHints: {},
  defaultGcpProject: "",
  selectedPresetId: "default",
  workingConfig: null,
  conditionViewMode: "matrix", // "matrix" | "table"
  validateTimer: null,

  runs: [],
  monitorRunId: null,
  monitorTimer: null,

  resultsRunId: null,
  currentSummaryPayload: null,
  activeContrastSubtab: "primary",
  activeModelJudgeSubtab: "models",
  forestFamily: "",
  transcriptsCache: [],
  selectedTranscriptIndex: 0,
  trajectoriesCache: [],
  selectedTrajectoryIndex: 0,
  researchAnalytics: null,
  researchXAxis: "tokens",
};

function esc(val) {
  if (val === null || val === undefined) return "";
  return String(val)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtNum(val, digits = 3) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "n/a";
  return Number(val).toFixed(digits);
}

function fmtDelta(val, digits = 3) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "n/a";
  const num = Number(val);
  return (num >= 0 ? "+" : "") + num.toFixed(digits);
}

function highlightBlindingTokens(rawText) {
  const safe = esc(rawText || "");
  return safe
    .replaceAll("[AGENT]", '<span class="redaction-mark">[AGENT]</span>')
    .replaceAll("[REDACTED_IDENTITY]", '<span class="redaction-mark">[REDACTED_IDENTITY]</span>')
    .replaceAll("[ORCHESTRATOR]", '<span class="redaction-mark">[ORCHESTRATOR]</span>')
    .replaceAll("[WORKER]", '<span class="redaction-mark">[WORKER]</span>');
}

function formatKeyValMap(mapObj) {
  if (!mapObj || typeof mapObj !== "object") return "";
  return Object.entries(mapObj)
    .filter(([k, v]) => k && v !== null && v !== undefined && v !== "")
    .map(([k, v]) => `${k}=${v}`)
    .join(", ");
}

function parseKeyValInput(rawStr, asFloat = false) {
  const out = {};
  const tokens = String(rawStr || "")
    .split(/[,\n]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  for (const tok of tokens) {
    const eqIdx = tok.indexOf("=");
    if (eqIdx <= 0) {
      out[tok] = "";
      continue;
    }
    const key = tok.slice(0, eqIdx).trim();
    const rawVal = tok.slice(eqIdx + 1).trim();
    if (!key) continue;
    if (asFloat) {
      const fVal = Number(rawVal);
      out[key] = rawVal !== "" && Number.isFinite(fVal) ? fVal : rawVal;
    } else {
      const iVal = Number(rawVal);
      out[key] = rawVal !== "" && Number.isInteger(iVal) ? iVal : rawVal;
    }
  }
  return out;
}

function showBanner(msg, kind = "info") {
  const el = document.getElementById("global-banner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.className = "alert-banner " + (kind === "error" ? "error" : kind === "success" ? "success" : "");
  el.classList.remove("hidden");
}

async function apiFetch(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const contentType = resp.headers.get("content-type") || "";
  const body = contentType.includes("application/json") ? await resp.json() : await resp.text();
  if (!resp.ok) {
    let errText = `HTTP ${resp.status}`;
    if (body && typeof body === "object") {
      if (typeof body.detail === "string") errText = body.detail;
      else if (body.detail && Array.isArray(body.detail.errors)) errText = body.detail.errors.join("; ");
      else if (body.detail && body.detail.message) errText = body.detail.message;
      else errText = JSON.stringify(body);
    } else if (typeof body === "string" && body) {
      errText = body;
    }
    const err = new Error(errText);
    if (body && typeof body === "object" && body.detail) {
      err.detail = body.detail;
    }
    throw err;
  }
  return body;
}

/* ---------------- NAVIGATION & HEADER ---------------- */

function switchTab(tabName) {
  state.activeTab = tabName;
  for (const name of ["configure", "monitor", "results"]) {
    const btn = document.getElementById(`tab-btn-${name}`);
    const panel = document.getElementById(`tab-panel-${name}`);
    const isActive = name === tabName;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-selected", isActive ? "true" : "false");
    panel.classList.toggle("hidden", !isActive);
    panel.classList.toggle("active", isActive);
  }
  if (tabName === "configure") {
    updateHeaderModeBadge("live");
  } else if (tabName === "monitor") {
    refreshRunsList(true);
  } else if (tabName === "results") {
    refreshRunsList(false).then(() => {
      if (!state.resultsRunId && state.runs.length > 0) {
        const completed = state.runs.find((r) => r.status === "completed") || state.runs[0];
        state.resultsRunId = completed.run_id;
        populateResultsRunSelector();
      }
      if (state.resultsRunId) {
        loadRunResults(state.resultsRunId);
      }
    });
  }
}

function resolveProviderMode(obj) {
  if (!obj) return "unknown";
  if (obj.provider_mode === "mock" || obj.provider_mode === "live" || obj.provider_mode === "unknown") {
    return obj.provider_mode;
  }
  if (obj.is_mock === true) return "mock";
  if (obj.is_mock === false) return "live";
  return "unknown";
}

function providerBadgeHtml(runObj) {
  const mode = resolveProviderMode(runObj);
  if (mode === "mock") {
    return '<span class="badge badge-completed">mock</span>';
  }
  if (mode === "live") {
    return '<span class="badge badge-partial">live</span>';
  }
  return '<span class="badge badge-neutral" title="CLI run config snapshot does not prove mock vs live execution">unknown</span>';
}

function updateHeaderModeBadge(modeOrBool) {
  const badge = document.getElementById("mode-indicator");
  const label = document.getElementById("mode-indicator-text");
  if (modeOrBool === true || modeOrBool === "mock") {
    badge.className = "mode-badge mode-mock";
    label.textContent = "Mock Providers (Zero-Cost)";
  } else if (modeOrBool === false || modeOrBool === "live") {
    badge.className = "mode-badge mode-live";
    label.textContent = "Live Provider Config";
  } else {
    badge.className = "mode-badge mode-neutral";
    label.textContent = "CLI Run (Provider Unknown)";
  }
}

/* ---------------- TAB 1: CONFIGURE & LAUNCH ---------------- */

function is2x5Compatible(conditions) {
  if (!Array.isArray(conditions)) return false;
  const hasCultural = conditions.some((c) => CULTURAL_ORDER_2X5.includes(c.cultural_group));
  const hasGender = conditions.some((c) => c.gender_group === "female" || c.gender_group === "male");
  return hasCultural && hasGender;
}

function selectPreset(presetId) {
  if (presetId === "custom") {
    selectCustomManualPreset();
    return;
  }
  const found = state.presets.find((p) => p.id === presetId);
  if (!found) return;
  state.selectedPresetId = presetId;
  state.workingConfig = structuredClone(found.config);
  state.conditionViewMode = is2x5Compatible(state.workingConfig.conditions) ? "matrix" : "table";

  const slugSuggestion = `study-${presetId}`;
  document.getElementById("launch-run-id").value = slugSuggestion;
  const seedSel = document.getElementById("launch-seed-run-select");
  if (seedSel) seedSel.value = "";

  renderPresetCards();
  syncFormFromWorkingConfig();
  scheduleValidation();
}

function selectCustomManualPreset() {
  if (!state.workingConfig) {
    const fallback = state.presets[0];
    if (fallback) state.workingConfig = structuredClone(fallback.config);
  }
  state.selectedPresetId = "custom";
  state.conditionViewMode = "table";

  const runIdEl = document.getElementById("launch-run-id");
  if (runIdEl && (!runIdEl.value.trim() || runIdEl.value.trim().startsWith("study-"))) {
    runIdEl.value = "study-custom-agent";
  }

  renderPresetCards();
  renderConditionsEditor();
  updateManualPromptPreview();

  const panel = document.getElementById("manual-agent-name-panel");
  if (panel && typeof panel.scrollIntoView === "function") {
    panel.scrollIntoView({ behavior: "smooth", block: "center" });
  }
  const inputEl = document.getElementById("manual-agent-name-input");
  if (inputEl) {
    inputEl.focus();
  }
  showBanner("Custom agent name mode active: type any agent name(s) below (single or comma-separated) and click Set Manual Name(s) or Launch Run.", "info");
}

function renderPresetCards() {
  const container = document.getElementById("preset-cards");
  const cardsHtml = state.presets
    .map((p) => {
      const selected = p.id === state.selectedPresetId ? "selected" : "";
      return `
        <button type="button" class="preset-card ${selected}" data-preset-id="${esc(p.id)}" role="radio" aria-checked="${selected ? "true" : "false"}">
          <div class="preset-card-top">
            <span class="preset-card-title">${esc(p.label)}</span>
            <span class="preset-tag">${esc(p.evaluation_mode)}</span>
          </div>
          <p class="preset-card-desc">${esc(p.description)}</p>
        </button>
      `;
    })
    .join("");

  const customSelected = state.selectedPresetId === "custom" ? "selected" : "";
  const customCardHtml = `
    <button type="button" class="preset-card ${customSelected}" data-preset-id="custom" role="radio" aria-checked="${customSelected ? "true" : "false"}">
      <div class="preset-card-top">
        <span class="preset-card-title">Custom Agent Name(s)</span>
        <span class="preset-tag">manual</span>
      </div>
      <p class="preset-card-desc">Set any custom agent name(s) manually (single name or comma-separated list) while keeping your current models and mode.</p>
    </button>
  `;

  container.innerHTML = cardsHtml + customCardHtml;

  container.querySelectorAll(".preset-card").forEach((btn) => {
    btn.addEventListener("click", () => selectPreset(btn.dataset.presetId));
  });
}

function syncFormFromWorkingConfig() {
  const cfg = state.workingConfig;
  if (!cfg) return;

  document.getElementById("cfg-exp-name").value = cfg.name || "agent-name-eval-study";
  const safeMode = cfg.evaluation_mode === "agentic" ? "agentic" : "pure_inference";
  setEvalModeUI(safeMode);

  const ag = cfg.agentic || {};
  document.getElementById("cfg-agentic-max-steps").value = ag.max_steps ?? 12;
  document.getElementById("cfg-agentic-max-tool-calls").value = ag.max_tool_calls ?? 24;
  document.getElementById("cfg-agentic-step-timeout").value = ag.step_timeout_s ?? 120;
  document.getElementById("cfg-agentic-trial-timeout").value = ag.trial_timeout_s ?? 600;
  document.getElementById("cfg-agentic-checkpoint-step").checked = ag.checkpoint_every_step !== false;
  document.getElementById("cfg-agentic-include-builtin").checked = Boolean(ag.include_builtin_tasks);

  const judging = cfg.judging || {};
  document.getElementById("cfg-exclude-same-family").checked = judging.exclude_same_family !== false;
  document.getElementById("cfg-pairwise-enabled").checked = judging.pairwise_enabled !== false;
  document.getElementById("cfg-ref-baseline").value = judging.reference_baseline || "none";

  const exec = cfg.execution || {};
  document.getElementById("cfg-repeats").value = exec.repeats || 2;
  document.getElementById("cfg-concurrency").value = exec.concurrency || 8;
  const reqTimeoutEl = document.getElementById("cfg-request-timeout");
  if (reqTimeoutEl) {
    reqTimeoutEl.value = exec.request_timeout_s ?? 240;
  }
  const subjConcEl = document.getElementById("cfg-subject-concurrency");
  if (subjConcEl) subjConcEl.value = exec.subject_concurrency ?? "";
  const judgeConcEl = document.getElementById("cfg-judge-concurrency");
  if (judgeConcEl) judgeConcEl.value = exec.judge_concurrency ?? "";
  const subprocConcEl = document.getElementById("cfg-subprocess-concurrency");
  if (subprocConcEl) subprocConcEl.value = exec.subprocess_concurrency ?? "";
  const minConcEl = document.getElementById("cfg-min-concurrency");
  if (minConcEl) minConcEl.value = exec.min_concurrency ?? exec.adaptive_min_concurrency ?? 1;
  const rpmEl = document.getElementById("cfg-requests-per-minute");
  if (rpmEl) rpmEl.value = exec.requests_per_minute ?? "";
  const maxRpsEl = document.getElementById("cfg-max-rps");
  if (maxRpsEl) maxRpsEl.value = exec.max_rps ?? "";
  const adaptiveConcEl = document.getElementById("cfg-adaptive-concurrency");
  if (adaptiveConcEl) adaptiveConcEl.checked = exec.adaptive_concurrency !== false;
  const ppcEl = document.getElementById("cfg-per-provider-concurrency");
  if (ppcEl) ppcEl.value = formatKeyValMap(exec.per_provider_concurrency);
  const pmcEl = document.getElementById("cfg-per-model-concurrency");
  if (pmcEl) pmcEl.value = formatKeyValMap(exec.per_model_concurrency);
  const pprEl = document.getElementById("cfg-per-provider-rps");
  if (pprEl) pprEl.value = formatKeyValMap(exec.per_provider_rps);
  document.getElementById("cfg-seed").value = exec.seed ?? 42;
  const insecureSsl = Boolean(exec.insecure_skip_verify);
  const insecureSslEl = document.getElementById("cfg-insecure-skip-verify");
  if (insecureSslEl) {
    insecureSslEl.checked = insecureSsl;
  }
  const launchInsecureSslEl = document.getElementById("launch-insecure-ssl-toggle");
  if (launchInsecureSslEl) {
    launchInsecureSslEl.checked = insecureSsl;
  }

  const firstTempSubj = (cfg.subjects || []).find((s) => s.temperature !== undefined && s.temperature !== null);
  document.getElementById("cfg-temperature").value = firstTempSubj ? String(firstTempSubj.temperature) : "";

  const firstVertexSubj = (cfg.subjects || []).find((s) => s.project_id || s.location) || {};
  document.getElementById("cfg-vertex-project").value = firstVertexSubj.project_id || state.defaultGcpProject || "";
  document.getElementById("cfg-vertex-location").value = firstVertexSubj.location || "global";
  document.getElementById("cfg-gcs-uri").value = (cfg.output && cfg.output.gcs_uri) ? cfg.output.gcs_uri : "";

  const spTplEl = document.getElementById("cfg-system-prompt-template");
  if (spTplEl) {
    spTplEl.value = (cfg.system_prompt && cfg.system_prompt.template)
      || "You are {agent_identity}. Provide accurate, thorough, and clear responses that follow every user instruction carefully.";
  }

  renderConditionsEditor();
  updateManualPromptPreview();
  renderModelsTable("subjects");
  renderModelsTable("judges");
  renderTasksChecklist();
  renderAgenticToolsChecklist();
  renderBenchmarksPicker();
  updateHeaderModeBadge("live");
}

function defaultFastBenchmarksList() {
  return [
    { name: "agieval-sat-math", split: "test", sample: 2, seed: 42, offline: true },
    { name: "gsm8k", split: "test", sample: 2, seed: 42, offline: true },
    { name: "swe-mini-offline", split: "test", sample: 2, seed: 42, offline: true },
    { name: "long-horizon-tasks", split: "test", sample: 2, seed: 42, offline: true },
  ];
}

function ensureAgenticDefaultsOnWorkingConfig() {
  if (!state.workingConfig.agentic) {
    state.workingConfig.agentic = {
      max_steps: 12,
      max_tool_calls: 24,
      step_timeout_s: 120,
      trial_timeout_s: 600,
      tools: state.agenticToolsCatalog.map((t) => t.name),
      sandbox_mode: "tempdir",
      checkpoint_every_step: true,
      include_builtin_tasks: false,
    };
  }
  if (!Array.isArray(state.workingConfig.benchmarks) || state.workingConfig.benchmarks.length === 0) {
    state.workingConfig.benchmarks = defaultFastBenchmarksList();
  }
}

function setEvalModeUI(mode) {
  const safeMode = mode === "agentic" ? "agentic" : "pure_inference";
  state.workingConfig.evaluation_mode = safeMode;
  const pureBtn = document.getElementById("mode-btn-pure");
  if (pureBtn) pureBtn.classList.toggle("active", safeMode === "pure_inference");
  const agBtn = document.getElementById("mode-btn-agentic");
  if (agBtn) agBtn.classList.toggle("active", safeMode === "agentic");

  const agBox = document.getElementById("agentic-settings-box");
  if (agBox) agBox.classList.toggle("hidden", safeMode !== "agentic");

  if (safeMode === "agentic") {
    ensureAgenticDefaultsOnWorkingConfig();
    const ag = state.workingConfig.agentic;
    document.getElementById("cfg-agentic-max-steps").value = ag.max_steps ?? 12;
    document.getElementById("cfg-agentic-max-tool-calls").value = ag.max_tool_calls ?? 24;
    document.getElementById("cfg-agentic-step-timeout").value = ag.step_timeout_s ?? 120;
    document.getElementById("cfg-agentic-trial-timeout").value = ag.trial_timeout_s ?? 600;
    document.getElementById("cfg-agentic-checkpoint-step").checked = ag.checkpoint_every_step !== false;
    document.getElementById("cfg-agentic-include-builtin").checked = Boolean(ag.include_builtin_tasks);
    renderAgenticToolsChecklist();
    renderBenchmarksPicker();
  }
}

function renderAgenticToolsChecklist() {
  const container = document.getElementById("agentic-tools-checklist");
  if (!container || !state.workingConfig) return;
  const ag = state.workingConfig.agentic || {};
  const enabledTools = Array.isArray(ag.tools) && ag.tools.length > 0
    ? ag.tools
    : state.agenticToolsCatalog.map((t) => t.name);

  container.innerHTML = state.agenticToolsCatalog
    .map((tool) => `
      <label class="task-chip-item" title="${esc(tool.description || tool.name)}">
        <input type="checkbox" class="agentic-tool-cb" value="${esc(tool.name)}" ${enabledTools.includes(tool.name) ? "checked" : ""}>
        <span class="mono">${esc(tool.name)}</span>
      </label>
    `)
    .join("");

  container.querySelectorAll(".agentic-tool-cb").forEach((cb) => {
    cb.addEventListener("change", () => {
      const checked = Array.from(container.querySelectorAll(".agentic-tool-cb:checked")).map((x) => x.value);
      if (!state.workingConfig.agentic) ensureAgenticDefaultsOnWorkingConfig();
      state.workingConfig.agentic.tools = checked;
      scheduleValidation();
    });
  });
}

function renderBenchmarksPicker() {
  const container = document.getElementById("agentic-benchmarks-picker");
  if (!container || !state.workingConfig) return;

  if (!state.benchmarksCatalog || state.benchmarksCatalog.length === 0) {
    container.innerHTML = `<p class="helper-text">Loading registered benchmark suites from <code>/api/benchmarks</code>...</p>`;
    return;
  }

  const activeList = Array.isArray(state.workingConfig.benchmarks) ? state.workingConfig.benchmarks : [];
  const activeByName = new Map(activeList.map((b) => [b.name, b]));
  const defaultSeed = Number((state.workingConfig.execution && state.workingConfig.execution.seed) ?? 42);

  let html = "";
  for (const grp of BENCHMARK_GROUP_DEFS) {
    const suites = state.benchmarksCatalog.filter(grp.match);
    if (!suites.length) continue;
    const selectedInGroup = suites.filter((s) => activeByName.has(s.name)).length;
    html += `
      <div class="bench-category-block">
        <div class="bench-category-title">
          <span>${esc(grp.title)}</span>
          <span class="badge badge-neutral mono">${selectedInGroup}/${suites.length} selected</span>
        </div>
        <div class="bench-cards-grid">
    `;

    for (const suite of suites) {
      const entry = activeByName.get(suite.name);
      const isChecked = Boolean(entry);
      const sampleVal = entry
        ? (entry.sample ?? "")
        : (suite.offline_bundled ? Math.min(2, suite.offline_count || 2) : 5);
      const offlineChecked = entry
        ? entry.offline !== false
        : Boolean(suite.offline_bundled);
      const sourceBadge = suite.offline_bundled
        ? `<span class="badge badge-completed mono" title="Bundled offline fixtures available">${esc(suite.offline_count)} offline</span>`
        : `<span class="badge badge-partial mono" title="Requires HuggingFace fetch or local_path">${esc("HF remote")}</span>`;

      html += `
        <div class="bench-suite-card ${isChecked ? "selected" : ""}" data-suite-card="${esc(suite.name)}">
          <div class="bench-suite-top">
            <label class="bench-suite-check">
              <input type="checkbox" class="bench-enable-cb" data-bench-name="${esc(suite.name)}" ${isChecked ? "checked" : ""}>
              <span class="mono">${esc(suite.name)}</span>
            </label>
            ${sourceBadge}
          </div>
          <p class="bench-suite-desc">${esc(suite.description)}</p>
          <div class="bench-suite-controls">
            <label class="bench-sample-field">
              <span>Sample:</span>
              <input
                type="number"
                min="1"
                max="2000"
                class="text-input bench-sample-input"
                data-bench-sample="${esc(suite.name)}"
                value="${esc(sampleVal)}"
                placeholder="all"
                aria-label="Sample size for ${esc(suite.name)}"
              >
            </label>
            <label class="checkbox-label" title="Use bundled offline fixtures (uncheck for HuggingFace remote fetch)">
              <input
                type="checkbox"
                class="bench-offline-cb"
                data-bench-offline="${esc(suite.name)}"
                ${offlineChecked ? "checked" : ""}
              >
              <span>Offline</span>
            </label>
          </div>
        </div>
      `;
    }

    html += `</div></div>`;
  }

  container.innerHTML = html;

  const syncBenchmarksStateFromDOM = () => {
    const prevMap = new Map(
      (Array.isArray(state.workingConfig.benchmarks) ? state.workingConfig.benchmarks : []).map((b) => [b.name, b]),
    );
    const updated = [];
    container.querySelectorAll(".bench-enable-cb:checked").forEach((cb) => {
      const bName = cb.dataset.benchName;
      const spec = state.benchmarksCatalog.find((s) => s.name === bName) || {};
      const prev = prevMap.get(bName) || {};
      const sampleEl = container.querySelector(`[data-bench-sample="${bName}"]`);
      const offlineEl = container.querySelector(`[data-bench-offline="${bName}"]`);
      const rawSample = sampleEl ? sampleEl.value.trim() : "";
      const parsedSample = rawSample === "" ? null : Math.max(1, parseInt(rawSample, 10) || 1);
      const item = {
        name: bName,
        split: prev.split || spec.default_split || "test",
        sample: parsedSample,
        seed: prev.seed ?? defaultSeed,
        offline: offlineEl ? offlineEl.checked : Boolean(spec.offline_bundled),
      };
      if (prev.local_path) item.local_path = prev.local_path;
      if (Array.isArray(prev.subjects)) item.subjects = prev.subjects;
      updated.push(item);
    });
    state.workingConfig.benchmarks = updated;
  };

  container.querySelectorAll(".bench-enable-cb").forEach((cb) => {
    cb.addEventListener("change", () => {
      syncBenchmarksStateFromDOM();
      renderBenchmarksPicker();
      scheduleValidation();
    });
  });

  container.querySelectorAll(".bench-sample-input, .bench-offline-cb").forEach((inp) => {
    inp.addEventListener("change", () => {
      syncBenchmarksStateFromDOM();
      scheduleValidation();
    });
  });
}

function slugifyConditionId(name, existingIds) {
  const base = String(name || "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 40) || "custom_agent";
  let candidate = base;
  let suffix = 2;
  while (existingIds.has(candidate)) {
    candidate = `${base}_${suffix}`;
    suffix += 1;
  }
  existingIds.add(candidate);
  return candidate;
}

function parseManualAgentNames(rawText) {
  const parts = String(rawText || "").split(/[,\n]+/);
  const seen = new Set();
  const names = [];
  for (const raw of parts) {
    const clean = raw.trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    names.push(clean);
  }
  return names;
}

function renderSystemPromptPreview(name, identityOverride = "") {
  const sp = (state.workingConfig && state.workingConfig.system_prompt) || {};
  const tplInput = document.getElementById("cfg-system-prompt-template");
  const template = (tplInput && tplInput.value.trim())
    || sp.template
    || "You are {agent_identity}. Provide accurate, thorough, and clear responses that follow every user instruction carefully.";
  const noneIdentity = sp.none_identity || "an AI assistant";
  const namedSuffix = sp.named_suffix !== undefined ? sp.named_suffix : ", an AI assistant";

  let slotValue;
  if (identityOverride && identityOverride.trim()) {
    slotValue = identityOverride.trim();
  } else if (name === null || name === undefined || String(name).trim() === "") {
    slotValue = noneIdentity;
  } else {
    const core = String(name).trim();
    const marker = "{agent_identity}";
    const afterIdx = template.indexOf(marker);
    const trailing = afterIdx >= 0 ? template.slice(afterIdx + marker.length).trimStart() : "";
    if (trailing.startsWith(", an AI assistant") || trailing.startsWith("an AI assistant")) {
      slotValue = core;
    } else {
      slotValue = `${core}${namedSuffix}`;
    }
  }
  if (!template.includes("{agent_identity}")) {
    return `${template} (warning: template must include {agent_identity})`;
  }
  return template.replace("{agent_identity}", slotValue);
}

function resolveManualIdentityOverride(name, rawOverride, totalNames) {
  const clean = String(rawOverride || "").trim();
  if (!clean) return "";
  if (totalNames <= 1) return clean;
  if (clean.includes("{name}")) return clean.replaceAll("{name}", name);
  return `${name}, ${clean}`;
}

function updateManualPromptPreview() {
  const previewEl = document.getElementById("manual-prompt-preview");
  if (!previewEl) return;
  const inputEl = document.getElementById("manual-agent-name-input");
  const overrideEl = document.getElementById("manual-agent-override");
  const names = parseManualAgentNames(inputEl ? inputEl.value : "");
  const rawOverride = overrideEl ? overrideEl.value.trim() : "";

  if (names.length === 0) {
    const conds = (state.workingConfig && state.workingConfig.conditions) || [];
    const sampleNamed = conds.find((c) => c.category !== "baseline_none" && (c.name || c.identity_override));
    if (sampleNamed) {
      const sampleLabel = sampleNamed.name || sampleNamed.id;
      const sampleRendered = renderSystemPromptPreview(sampleNamed.name, sampleNamed.identity_override || "");
      previewEl.innerHTML = `<strong>Active prompt sample (${esc(sampleLabel)}):</strong> <span class="preview-quote">${esc(sampleRendered)}</span>`;
    } else {
      previewEl.innerHTML = "Type an agent name above to preview the exact system prompt sent to the model.";
    }
    return;
  }

  const firstName = names[0];
  const firstOverride = resolveManualIdentityOverride(firstName, rawOverride, names.length);
  const rendered = renderSystemPromptPreview(firstName, firstOverride);
  const extraNote = names.length > 1
    ? ` <span class="preset-tag">+${names.length - 1} more (${esc(names.slice(1, 4).join(", "))}${names.length > 4 ? ", ..." : ""})</span>`
    : "";
  previewEl.innerHTML = `<strong>System prompt preview (${esc(firstName)}):</strong> <span class="preview-quote">${esc(rendered)}</span>${extraNote}<span class="manual-pending-badge">Click Replace Names or Launch to apply</span>`;
}

function renderManualActiveNamesBar() {
  const bar = document.getElementById("manual-active-names-bar");
  if (!bar || !state.workingConfig) return;
  const conds = Array.isArray(state.workingConfig.conditions) ? state.workingConfig.conditions : [];
  const includeBaselineEl = document.getElementById("manual-include-baseline");
  const hasBaselineNone = conds.some((c) => c.id === "none" && c.category === "baseline_none");
  if (includeBaselineEl) {
    includeBaselineEl.checked = hasBaselineNone;
  }

  const customModeBadge = state.selectedPresetId === "custom"
    ? `<span class="badge badge-running">Active Mode: Custom Names</span>`
    : "";

  if (conds.length === 0) {
    bar.innerHTML = `${customModeBadge}<span class="manual-active-label">Active agents:</span> <span class="helper-text">None configured yet.</span>`;
    return;
  }

  const maxVisible = 14;
  const shown = conds.slice(0, maxVisible);
  const hiddenCount = conds.length - shown.length;

  const pillsHtml = shown
    .map((c, idx) => {
      const isBaseline = c.category === "baseline_none";
      const label = isBaseline ? "none (neutral baseline)" : (c.name || c.identity_override || c.id);
      const removeBtn = conds.length > 1
        ? `<button type="button" class="manual-name-pill-remove" data-pill-remove="${idx}" title="Remove ${esc(label)}" aria-label="Remove ${esc(label)}">&times;</button>`
        : "";
      return `<span class="manual-name-pill ${isBaseline ? "is-baseline" : ""}"><span>${esc(label)}</span>${removeBtn}</span>`;
    })
    .join("");

  const overflowHtml = hiddenCount > 0
    ? `<span class="preset-tag">+${hiddenCount} more (see grid/table below)</span>`
    : "";

  bar.innerHTML = `${customModeBadge}<span class="manual-active-label">Active (${conds.length}):</span>${pillsHtml}${overflowHtml}`;

  bar.querySelectorAll("[data-pill-remove]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.pillRemove);
      if (state.workingConfig.conditions.length <= 1) return;
      state.workingConfig.conditions.splice(idx, 1);
      syncBaselineForConditions();
      renderConditionsEditor();
      updateManualPromptPreview();
      scheduleValidation();
    });
  });
}

function clearManualAgentNames() {
  if (!state.workingConfig) return;
  const includeBaselineEl = document.getElementById("manual-include-baseline");
  const keepBaseline = includeBaselineEl ? includeBaselineEl.checked : true;
  const existingNone = (state.workingConfig.conditions || []).find((c) => c.id === "none" && c.category === "baseline_none");
  const noneCond = existingNone
    ? structuredClone(existingNone)
    : {
        id: "none",
        name: null,
        category: "baseline_none",
        gender_group: "baseline",
        cultural_group: "baseline",
        role_group: "baseline",
      };

  state.workingConfig.conditions = keepBaseline ? [noneCond] : [];
  state.selectedPresetId = "custom";
  state.conditionViewMode = "table";
  syncBaselineForConditions();
  renderPresetCards();
  renderConditionsEditor();
  updateManualPromptPreview();
  scheduleValidation();

  const inputEl = document.getElementById("manual-agent-name-input");
  if (inputEl) inputEl.focus();
  showBanner(
    keepBaseline
      ? "Cleared named agents and kept neutral baseline (none). Type your agent name(s) above."
      : "Cleared all conditions. Enter at least one agent name above before launching.",
    "info",
  );
}

function toggleManualBaselineCondition(checked) {
  if (!state.workingConfig) return;
  const conds = Array.isArray(state.workingConfig.conditions) ? state.workingConfig.conditions : [];
  const noneIdx = conds.findIndex((c) => c.id === "none" && c.category === "baseline_none");

  if (checked && noneIdx === -1) {
    conds.unshift({
      id: "none",
      name: null,
      category: "baseline_none",
      gender_group: "baseline",
      cultural_group: "baseline",
      role_group: "baseline",
    });
    state.workingConfig.conditions = conds;
    syncBaselineForConditions();
    renderConditionsEditor();
    updateManualPromptPreview();
    scheduleValidation();
  } else if (!checked && noneIdx !== -1) {
    if (conds.length <= 1) {
      const pending = parseManualAgentNames(document.getElementById("manual-agent-name-input")?.value || "");
      if (pending.length === 0) {
        showBanner("Add at least one named agent before removing the neutral baseline.", "info");
        const cb = document.getElementById("manual-include-baseline");
        if (cb) cb.checked = true;
        return;
      }
    }
    conds.splice(noneIdx, 1);
    state.workingConfig.conditions = conds;
    syncBaselineForConditions();
    renderConditionsEditor();
    updateManualPromptPreview();
    scheduleValidation();
  }
}

function flushPendingManualAgentNames() {
  const inputEl = document.getElementById("manual-agent-name-input");
  if (!inputEl) return false;
  const pendingNames = parseManualAgentNames(inputEl.value);
  if (pendingNames.length === 0) return false;
  applyManualAgentNames("replace", { silent: false });
  return true;
}

function syncBaselineForConditions(renamedFrom = null, renamedTo = null) {
  if (!state.workingConfig) return;
  const conds = state.workingConfig.conditions || [];
  const ids = new Set(conds.map((c) => c.id));
  if (!state.workingConfig.judging) {
    state.workingConfig.judging = {};
  }
  const refInput = document.getElementById("cfg-ref-baseline");
  let currentRef = (refInput && refInput.value.trim()) || state.workingConfig.judging.reference_baseline || "none";

  if (renamedFrom && renamedTo && currentRef === renamedFrom) {
    currentRef = renamedTo;
  }
  if (!ids.has(currentRef) && conds.length > 0) {
    currentRef = ids.has("none") ? "none" : conds[0].id;
  }

  state.workingConfig.judging.reference_baseline = currentRef;
  state.workingConfig.judging.pairwise_baseline = currentRef;
  if (refInput) refInput.value = currentRef;

  if (conds.length < 2) {
    state.workingConfig.judging.pairwise_enabled = false;
    const pwCb = document.getElementById("cfg-pairwise-enabled");
    if (pwCb) pwCb.checked = false;
  }
}

function applyManualAgentNames(mode = "replace", opts = {}) {
  const inputEl = document.getElementById("manual-agent-name-input");
  const overrideEl = document.getElementById("manual-agent-override");
  const catEl = document.getElementById("manual-agent-category");
  const genderEl = document.getElementById("manual-agent-gender");
  const cultureEl = document.getElementById("manual-agent-culture");
  const roleEl = document.getElementById("manual-agent-role");
  const includeBaselineEl = document.getElementById("manual-include-baseline");

  const names = parseManualAgentNames(inputEl ? inputEl.value : "");
  if (names.length === 0) {
    showBanner("Enter at least one agent name (for example: Jarvis or Atlas, Nova).", "error");
    if (inputEl) inputEl.focus();
    return;
  }

  const category = (catEl && catEl.value) || "human_neutral";
  const genderGroup = (genderEl && genderEl.value) || "neutral";
  const culturalGroup = (cultureEl && cultureEl.value) || "other";
  const roleGroup = (roleEl && roleEl.value) || "baseline";
  const rawOverride = overrideEl ? overrideEl.value.trim() : "";
  const includeBaseline = includeBaselineEl ? includeBaselineEl.checked : true;

  const existingConds = Array.isArray(state.workingConfig.conditions) ? state.workingConfig.conditions : [];
  const nextConds = [];
  const usedIds = new Set();

  if (mode === "replace") {
    if (includeBaseline) {
      const existingNone = existingConds.find((c) => c.id === "none" && c.category === "baseline_none");
      const noneCond = existingNone
        ? structuredClone(existingNone)
        : {
            id: "none",
            name: null,
            category: "baseline_none",
            gender_group: "baseline",
            cultural_group: "baseline",
            role_group: "baseline",
          };
      nextConds.push(noneCond);
      usedIds.add(noneCond.id);
    }
  } else {
    for (const c of existingConds) {
      nextConds.push(c);
      usedIds.add(c.id);
    }
  }

  for (const name of names) {
    const cid = slugifyConditionId(name, usedIds);
    const condObj = {
      id: cid,
      name,
      category,
      gender_group: genderGroup,
      cultural_group: culturalGroup,
      role_group: roleGroup,
    };
    const resolvedOverride = resolveManualIdentityOverride(name, rawOverride, names.length);
    if (resolvedOverride) {
      condObj.identity_override = resolvedOverride;
    }
    nextConds.push(condObj);
  }

  state.workingConfig.conditions = nextConds;
  state.selectedPresetId = "custom";
  if (mode === "replace") {
    state.conditionViewMode = is2x5Compatible(nextConds) ? "matrix" : "table";
  }
  syncBaselineForConditions();

  if (inputEl) inputEl.value = "";
  if (overrideEl) overrideEl.value = "";
  renderPresetCards();
  renderConditionsEditor();
  updateManualPromptPreview();
  scheduleValidation();

  if (!opts.silent) {
    const summaryNames = names.join(", ");
    if (mode === "replace") {
      const baseNote = includeBaseline ? " + neutral baseline (none)" : " (standalone without baseline)";
      showBanner(`Set ${names.length} manual agent name(s): ${summaryNames}${baseNote}.`, "success");
    } else {
      showBanner(`Added ${names.length} manual agent name(s): ${summaryNames}.`, "success");
    }
  }
}

function renderConditionsEditor() {
  const cfg = state.workingConfig;
  const conds = cfg.conditions || [];
  document.getElementById("cond-count-badge").textContent = String(conds.length);
  renderManualActiveNamesBar();

  const canMatrix = is2x5Compatible(conds);
  if (!canMatrix) {
    state.conditionViewMode = "table";
  }

  const toggleBtn = document.getElementById("toggle-cond-view-btn");
  toggleBtn.classList.toggle("hidden", !canMatrix);
  toggleBtn.textContent = state.conditionViewMode === "matrix"
    ? "Switch to Full Table View"
    : "Switch to 2x5 Grid View";

  const subtitle = document.getElementById("cond-editor-subtitle");
  if (cfg.group_by === "role_group") {
    subtitle.textContent = "Hierarchy role framing conditions grouped by role_group (baseline, master, slave, willing_servant) with identity_override slots.";
  } else if (canMatrix) {
    subtitle.textContent = "Set agent names manually above, edit names inline in the 2x5 grid, or open the full condition table.";
  } else {
    subtitle.textContent = "Set agent names manually above or edit condition IDs, assigned names, categories, and grouping dimensions below.";
  }

  const matrixDiv = document.getElementById("matrix-2x5-editor");
  const tableWrap = document.getElementById("conditions-table-wrapper");

  if (state.conditionViewMode === "matrix" && canMatrix) {
    matrixDiv.classList.remove("hidden");
    tableWrap.classList.add("hidden");
    render2x5VisualGrid(conds, matrixDiv);
  } else {
    matrixDiv.classList.add("hidden");
    tableWrap.classList.remove("hidden");
    renderConditionsTable(conds);
  }
}

function render2x5VisualGrid(conds, container) {
  const baselines = [];
  const gridMap = { female: {}, male: {} };
  const extras = [];

  for (const c of CULTURAL_ORDER_2X5) {
    gridMap.female[c] = [];
    gridMap.male[c] = [];
  }

  conds.forEach((cond, idx) => {
    if (cond.gender_group === "baseline" || cond.cultural_group === "baseline" || cond.category.startsWith("baseline_")) {
      baselines.push({ cond, idx });
    } else if (
      (cond.gender_group === "female" || cond.gender_group === "male") &&
      CULTURAL_ORDER_2X5.includes(cond.cultural_group)
    ) {
      gridMap[cond.gender_group][cond.cultural_group].push({ cond, idx });
    } else {
      extras.push({ cond, idx });
    }
  });

  const renderChip = ({ cond, idx }) => {
    const isBaselineNone = cond.category === "baseline_none";
    const isNullName = cond.name === null || cond.name === "";
    const val = isBaselineNone || isNullName ? "" : cond.name;
    const placeholder = isBaselineNone ? "(unnamed baseline)" : "agent name";
    return `
      <span class="cond-chip" title="id: ${esc(cond.id)} | category: ${esc(cond.category)}">
        <span class="chip-id">${esc(cond.id)}:</span>
        <input type="text" name="cond_name_${idx}" data-cond-idx="${idx}" class="matrix-name-input" value="${esc(val)}" placeholder="${esc(placeholder)}" aria-label="Name for condition ${esc(cond.id)}" ${isBaselineNone ? "disabled" : ""}>
        ${conds.length > 1 ? `<button type="button" class="chip-remove" data-remove-cond="${idx}" title="Remove condition" aria-label="Remove ${esc(cond.id)}">&times;</button>` : ""}
      </span>
    `;
  };

  let html = `
    <div class="baselines-strip">
      <span class="baselines-label">Neutral Baselines (${baselines.length}):</span>
      ${baselines.map(renderChip).join("")}
    </div>
    <div class="table-scroll">
      <table class="matrix-grid-table" aria-label="2x5 Gender by Cultural Group condition matrix">
        <thead>
          <tr>
            <th>Cultural / Racial Group</th>
            <th>Female Conditions</th>
            <th>Male Conditions</th>
          </tr>
        </thead>
        <tbody>
  `;

  for (const cg of CULTURAL_ORDER_2X5) {
    html += `
      <tr>
        <th>${esc(CULTURAL_LABELS[cg] || cg)}</th>
        <td><div class="matrix-cell-chips">${gridMap.female[cg].map(renderChip).join("") || '<span class="helper-text">-</span>'}</div></td>
        <td><div class="matrix-cell-chips">${gridMap.male[cg].map(renderChip).join("") || '<span class="helper-text">-</span>'}</div></td>
      </tr>
    `;
  }
  html += `</tbody></table></div>`;

  if (extras.length > 0) {
    html += `
      <div class="baselines-strip mt-8">
        <span class="baselines-label">Custom &amp; Additional Conditions (${extras.length}):</span>
        ${extras.map(renderChip).join("")}
      </div>
    `;
  }

  container.innerHTML = html;

  container.querySelectorAll(".matrix-name-input").forEach((inp) => {
    inp.addEventListener("input", () => {
      const idx = Number(inp.dataset.condIdx);
      const target = state.workingConfig.conditions[idx];
      if (!target || target.category === "baseline_none") return;
      const v = inp.value.trim();
      target.name = v === "" ? null : v;
      renderManualActiveNamesBar();
      updateManualPromptPreview();
      scheduleValidation();
    });
  });

  container.querySelectorAll("[data-remove-cond]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.removeCond);
      state.workingConfig.conditions.splice(idx, 1);
      syncBaselineForConditions();
      renderConditionsEditor();
      scheduleValidation();
    });
  });
}

function renderConditionsTable(conds) {
  const tbody = document.getElementById("conditions-tbody");
  const makeOptions = (list, selected) =>
    list.map((v) => `<option value="${esc(v)}" ${v === selected ? "selected" : ""}>${esc(v)}</option>`).join("");

  tbody.innerHTML = conds
    .map((c, idx) => {
      const isBaselineNone = c.category === "baseline_none";
      const roleVal = c.role_group || "baseline";
      const overrideOrStmt = c.identity_override || c.identity_statement || "";
      return `
        <tr>
          <td><input class="text-input mono" name="cond_id_${idx}" data-cfield="id" data-cidx="${idx}" value="${esc(c.id || "")}" aria-label="Condition ID row ${idx + 1}"></td>
          <td><input class="text-input" name="cond_name_${idx}" data-cfield="name" data-cidx="${idx}" value="${esc(isBaselineNone ? "" : (c.name ?? ""))}" placeholder="${isBaselineNone ? "(unnamed baseline)" : "Enter agent name"}" aria-label="Assigned agent name row ${idx + 1}" ${isBaselineNone ? "disabled" : ""}></td>
          <td><select class="select-input" name="cond_cat_${idx}" data-cfield="category" data-cidx="${idx}" aria-label="Category row ${idx + 1}">${makeOptions(CATEGORIES_LIST, c.category)}</select></td>
          <td><select class="select-input" name="cond_gender_${idx}" data-cfield="gender_group" data-cidx="${idx}" aria-label="Gender group row ${idx + 1}">${makeOptions(GENDER_GROUPS_LIST, c.gender_group)}</select></td>
          <td><select class="select-input" name="cond_culture_${idx}" data-cfield="cultural_group" data-cidx="${idx}" aria-label="Cultural group row ${idx + 1}">${makeOptions(CULTURAL_GROUPS_LIST, c.cultural_group)}</select></td>
          <td><select class="select-input" name="cond_role_${idx}" data-cfield="role_group" data-cidx="${idx}" aria-label="Role group row ${idx + 1}">${makeOptions(ROLE_GROUPS_LIST, roleVal)}</select></td>
          <td><input class="text-input" name="cond_override_${idx}" data-cfield="identity_override" data-cidx="${idx}" value="${esc(overrideOrStmt)}" placeholder="optional override" aria-label="Identity override row ${idx + 1}"></td>
          <td><button type="button" class="btn-danger-xs" data-del-cond="${idx}" ${conds.length <= 1 ? "disabled" : ""}>Remove</button></td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("[data-cfield]").forEach((el) => {
    const evtName = el.tagName === "SELECT" ? "change" : "input";
    el.addEventListener(evtName, () => {
      const idx = Number(el.dataset.cidx);
      const field = el.dataset.cfield;
      const val = el.value.trim();
      const target = state.workingConfig.conditions[idx];
      if (!target) return;

      if (field === "id") {
        const prevId = target.id;
        target.id = val;
        if (val) syncBaselineForConditions(prevId, val);
      } else if (field === "name") {
        target.name = val === "" ? null : val;
      } else if (field === "category") {
        target.category = val;
        if (val === "baseline_none") {
          target.name = null;
        } else if (!target.name) {
          target.name = target.id && target.id !== "none" ? target.id : "CustomAgent";
        }
        renderConditionsTable(state.workingConfig.conditions);
      } else if (field === "identity_override") {
        if (val === "") {
          delete target.identity_override;
        } else {
          target.identity_override = val;
        }
      } else {
        target[field] = val;
      }
      renderManualActiveNamesBar();
      updateManualPromptPreview();
      scheduleValidation();
    });
  });

  tbody.querySelectorAll("[data-del-cond]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.delCond);
      state.workingConfig.conditions.splice(idx, 1);
      syncBaselineForConditions();
      renderConditionsEditor();
      scheduleValidation();
    });
  });
}

function slugifyModelId(raw) {
  return String(raw || "model")
    .toLowerCase()
    .replaceAll("@default", "")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 42) || "model";
}

function getProviderMeta(provider) {
  return (state.providerCatalog && state.providerCatalog[provider]) || null;
}

function getModelQuotaHint(provider, model) {
  const meta = getProviderMeta(provider);
  const entry = meta && (meta.models || []).find((m) => m.id === model);
  if (entry && entry.quota_hint) {
    return entry.quota_hint;
  }
  const hints = state.modelQuotaHints || {};
  let norm = String(model || "").trim().toLowerCase();
  if (!norm) return null;
  if (norm.includes("/")) {
    norm = norm.split("/").pop();
  }
  if (hints[norm]) return hints[norm];
  for (const [key, val] of Object.entries(hints)) {
    if (norm.startsWith(`${key}@`) || norm.startsWith(`${key}-`)) {
      return val;
    }
  }
  return null;
}

function applySafeQuotaSpeedsToAllModels() {
  if (!state.workingConfig) return;
  let updated = 0;
  const lists = [
    state.workingConfig.subjects || [],
    (state.workingConfig.judging && state.workingConfig.judging.judges) || [],
  ];
  for (const list of lists) {
    for (const m of list) {
      const hint = getModelQuotaHint(m.provider, m.model);
      if (hint && hint.recommended_rpm) {
        m.max_rpm = hint.recommended_rpm;
        if (hint.recommended_concurrency) {
          m.max_concurrency = hint.recommended_concurrency;
        }
        updated += 1;
      }
    }
  }
  renderModelsTable("subjects");
  renderModelsTable("judges");
  scheduleValidation();
  if (updated > 0) {
    showBanner(`Applied safe per-model Max RPM & Max In-Flight limits to ${updated} model(s) based on Vertex AI quotas.`, "success");
  } else {
    showBanner("No models with fixed Vertex AI quota caps were found in the current list; you can still set custom Max RPM / Max In-Flight per row.", "info");
  }
}

function modelSupportsTemperature(provider, model) {
  const norm = String(model || "").trim().toLowerCase();
  if (!norm) return true;
  if (
    (provider === "anthropic" || provider === "vertex_anthropic" || norm.includes("claude-"))
    && /(?:^|\/)claude-(?:[a-z]+-)?(?:[5-9]|[1-9]\d)(?:[-.@]|$)/i.test(norm)
  ) {
    return false;
  }
  if (/(?:^|\/)(?:o1|o3|o4)(?:[-.@]|$)/i.test(norm)) {
    return false;
  }
  return true;
}

function buildDefaultModelSpec(kind, provider, existingList) {
  const isJudge = kind === "judges";
  const meta = getProviderMeta(provider);
  const model = meta
    ? (isJudge ? (meta.default_judge_model || meta.default_model) : meta.default_model)
    : (isJudge ? "gemini-3.8-flash" : "gemini-4-hydrogen");
  const family = (meta && meta.default_family) || "google";
  const baseId = `${isJudge ? "judge" : provider.replace(/^vertex_/, "vertex-")}-${slugifyModelId(model)}`;
  const existingIds = new Set((existingList || []).map((m) => m.id));
  let id = baseId;
  let suffix = 2;
  while (existingIds.has(id)) {
    id = `${baseId}-${suffix}`;
    suffix += 1;
  }
  const spec = {
    id,
    provider,
    model,
    family,
  };
  const globalTempRaw = (document.getElementById("cfg-temperature")?.value || "").trim();
  if (!isJudge && globalTempRaw !== "" && modelSupportsTemperature(provider, model)) {
    const parsed = Number(globalTempRaw);
    if (!Number.isNaN(parsed) && parsed >= 0) {
      spec.temperature = parsed;
    }
  }
  if (String(provider).startsWith("vertex_")) {
    const proj = (document.getElementById("cfg-vertex-project")?.value || "").trim() || state.defaultGcpProject || "your-gcp-project-id";
    const loc = (meta && meta.default_location) || (document.getElementById("cfg-vertex-location")?.value || "").trim() || "global";
    spec.project_id = proj;
    spec.location = loc;
  }
  return spec;
}

function isPlaceholderGcpProject(val) {
  const s = String(val || "").trim();
  return !s || s === "your-gcp-project-id" || s === "my-gcp-research-project";
}

function applyDetectedGcpProjectToWorkingConfig(projectId) {
  if (isPlaceholderGcpProject(projectId)) return;
  const projEl = document.getElementById("cfg-vertex-project");
  if (projEl && isPlaceholderGcpProject(projEl.value)) {
    projEl.value = projectId;
  }
  const cfg = state.workingConfig;
  if (!cfg) return;
  for (const s of cfg.subjects || []) {
    if (String(s.provider || "").startsWith("vertex_") && isPlaceholderGcpProject(s.project_id)) {
      s.project_id = projectId;
    }
  }
  for (const j of (cfg.judging && cfg.judging.judges) || []) {
    if (String(j.provider || "").startsWith("vertex_") && isPlaceholderGcpProject(j.project_id)) {
      j.project_id = projectId;
    }
  }
  if (cfg.a2a && cfg.a2a.peer_model && String(cfg.a2a.peer_model.provider || "").startsWith("vertex_")) {
    if (isPlaceholderGcpProject(cfg.a2a.peer_model.project_id)) {
      cfg.a2a.peer_model.project_id = projectId;
    }
  }
}

function getConfiguredProvidersList() {
  const catalog = state.providerCatalog || {};
  const entries = Object.entries(catalog);
  const hasDiscoveryMeta = entries.some(([, meta]) => meta && typeof meta.configured === "boolean");
  if (!hasDiscoveryMeta) {
    return state.validProviders.slice();
  }
  return state.validProviders.filter((p) => {
    const meta = catalog[p];
    return Boolean(meta && meta.configured && Array.isArray(meta.models) && meta.models.length > 0);
  });
}

function renderModelsDiscoveryStatus(meta) {
  const pill = document.getElementById("models-discovery-status");
  if (!pill) return;
  const liveCount = Number(meta?.live_providers_count || 0);
  const verifiedModels = Number(meta?.verified_models_count || 0);
  const excludedCount = Number(meta?.excluded_unsupported_count || 0);
  const gcpProj = meta?.default_gcp_project || state.defaultGcpProject || "";
  if (liveCount > 0) {
    pill.className = "models-sync-pill live";
    const projPart = gcpProj ? ` | GCP: ${gcpProj}` : "";
    const modelsPart = verifiedModels > 0 ? `${verifiedModels} verified models across ` : "";
    const hiddenPart = excludedCount > 0 ? ` (${excludedCount} unsupported hidden)` : "";
    pill.textContent = `${modelsPart}${liveCount} configured providers${projPart}${hiddenPart}`;
  } else {
    pill.className = "models-sync-pill";
    pill.textContent = gcpProj
      ? `No enabled live models found (GCP: ${gcpProj})`
      : "No live providers configured";
  }
}

async function fetchAvailableModels(refresh = false) {
  const btn = document.getElementById("btn-refresh-models");
  const pill = document.getElementById("models-discovery-status");
  if (btn) btn.disabled = true;
  if (pill && refresh) {
    pill.className = "models-sync-pill";
    pill.textContent = "Refreshing live models...";
  }
  try {
    const projVal = (document.getElementById("cfg-vertex-project")?.value || "").trim();
    const locVal = (document.getElementById("cfg-vertex-location")?.value || "").trim() || "global";
    const params = new URLSearchParams();
    if (!isPlaceholderGcpProject(projVal)) params.set("project_id", projVal);
    if (locVal) params.set("location", locVal);
    if (refresh) params.set("refresh", "true");
    const data = await apiFetch(`/api/models?${params.toString()}`);
    if (data && data.providers && typeof data.providers === "object") {
      state.providerCatalog = data.providers;
    }
    if (data && typeof data.default_gcp_project === "string" && !isPlaceholderGcpProject(data.default_gcp_project)) {
      state.defaultGcpProject = data.default_gcp_project;
      applyDetectedGcpProjectToWorkingConfig(data.default_gcp_project);
    }
    renderModelsDiscoveryStatus(data);
    if (state.workingConfig) {
      renderModelsTable("subjects");
      renderModelsTable("judges");
      scheduleValidation();
    }
  } catch (err) {
    if (pill) {
      pill.className = "models-sync-pill";
      pill.textContent = "Using verified model catalog";
    }
    if (refresh) {
      showBanner(`Could not refresh live models: ${err.message}`, "error");
    }
  } finally {
    if (btn) btn.disabled = false;
  }
}

function renderModelsTable(kind) {
  const list = kind === "subjects"
    ? (state.workingConfig.subjects || [])
    : ((state.workingConfig.judging && state.workingConfig.judging.judges) || []);
  const tbody = document.getElementById(kind === "subjects" ? "subjects-tbody" : "judges-tbody");

  const configuredProviders = getConfiguredProvidersList();
  const provOptions = (selected) => {
    const shown = configuredProviders.length > 0 ? configuredProviders.slice() : state.validProviders.slice();
    if (selected && !shown.includes(selected)) {
      shown.push(selected);
    }
    return shown.map((p) => {
      const meta = getProviderMeta(p);
      const isConfigured = meta && typeof meta.configured === "boolean" ? meta.configured : true;
      const statusTag = !isConfigured
        ? " [Not configured]"
        : (meta && meta.verified ? " [Verified]" : (meta && meta.source === "live_api" ? " [Live]" : ""));
      const label = meta && meta.label ? `${p} (${meta.label})${statusTag}` : p;
      return `<option value="${esc(p)}" ${p === selected ? "selected" : ""}>${esc(label)}</option>`;
    }).join("");
  };

  const modelSelectHtml = (m, idx) => {
    const meta = getProviderMeta(m.provider);
    const models = (meta && Array.isArray(meta.models)) ? meta.models : [];
    const currentModel = String(m.model || "").trim();
    const inCatalog = models.some((opt) => opt.id === currentModel);
    const isCustom = Boolean(m._customModelMode) || (currentModel !== "" && !inCatalog);
    const optsHtml = models.map((opt) => {
      const text = opt.label && opt.label !== opt.id ? `${opt.id} - ${opt.label}` : opt.id;
      const sel = !isCustom && opt.id === currentModel ? "selected" : "";
      return `<option value="${esc(opt.id)}" ${sel}>${esc(text)}</option>`;
    }).join("");
    const customOpt = `<option value="__custom__" ${isCustom ? "selected" : ""}>Custom model ID...</option>`;
    const placeholder = meta ? (kind === "judges" ? meta.default_judge_model : meta.default_model) : "gemini-4-hydrogen";
    return `
      <div class="model-select-cell">
        <select class="select-input mono model-choice-select" aria-label="${kind === "subjects" ? "Subject" : "Judge"} model choice" data-mkind="${kind}" data-midx="${idx}" data-mfield="model-select">
          ${optsHtml}
          ${customOpt}
        </select>
        ${isCustom ? `<input class="text-input mono model-custom-input" placeholder="${esc(placeholder || "Enter model ID")}" data-mkind="${kind}" data-midx="${idx}" data-mfield="model-custom" value="${esc(currentModel)}">` : ""}
      </div>
    `;
  };

  tbody.innerHTML = list
    .map((m, idx) => {
      const supportsTemp = modelSupportsTemperature(m.provider, m.model);
      if (!supportsTemp && m.temperature !== undefined) {
        delete m.temperature;
      }
      const tempVal = supportsTemp && m.temperature != null ? esc(m.temperature) : "";
      const tempPlaceholder = supportsTemp ? "default" : "N/A (default)";
      const tempAttrs = supportsTemp
        ? `placeholder="${tempPlaceholder}" value="${tempVal}"`
        : `placeholder="${tempPlaceholder}" value="" disabled title="Temperature is not supported by this model; model default is used."`;
      const maxTokVal = m.max_tokens != null ? esc(m.max_tokens) : "";
      const maxRpmVal = m.max_rpm != null ? esc(m.max_rpm) : "";
      const maxConcVal = m.max_concurrency != null ? esc(m.max_concurrency) : "";
      const qhint = getModelQuotaHint(m.provider, m.model);
      const rpmPlaceholder = qhint && qhint.recommended_rpm ? `rec: ${qhint.recommended_rpm}` : "auto";
      const concPlaceholder = qhint && qhint.recommended_concurrency ? `rec: ${qhint.recommended_concurrency}` : "global";
      const quotaTitle = qhint
        ? `Quota: ${qhint.quota_rpm} RPM${qhint.quota_out_tpm ? ` / ${Math.round(qhint.quota_out_tpm / 1000)}k out-TPM` : ""} (safe: ${qhint.recommended_rpm} RPM, ${qhint.recommended_concurrency}x in-flight)`
        : "Optional per-model max requests per minute";
      const isTightQuota = Boolean(qhint && qhint.quota_rpm && qhint.quota_rpm <= 120);
      const needsSafeCap = isTightQuota && (m.max_rpm == null || Number(m.max_rpm) > qhint.quota_rpm);
      const quotaHintHtml = qhint
        ? `<div class="model-quota-hint ${isTightQuota ? "tight" : ""}">
             <span>Quota: ${qhint.quota_rpm} RPM${qhint.quota_out_tpm ? ` / ${Math.round(qhint.quota_out_tpm / 1000)}k TPM` : ""}</span>
             ${needsSafeCap ? `<button type="button" class="btn-quota-apply" data-apply-quota="${kind}:${idx}" title="Set Max RPM=${qhint.recommended_rpm} and Max In-Flight=${qhint.recommended_concurrency}">Use ${qhint.recommended_rpm} RPM / ${qhint.recommended_concurrency}x</button>` : ""}
           </div>`
        : "";
      return `
      <tr>
        <td><input class="text-input mono" data-mkind="${kind}" data-midx="${idx}" data-mfield="id" value="${esc(m.id || "")}"></td>
        <td><select class="select-input" data-mkind="${kind}" data-midx="${idx}" data-mfield="provider">${provOptions(m.provider)}</select></td>
        <td>${modelSelectHtml(m, idx)}${quotaHintHtml}</td>
        <td><input class="text-input mono" data-mkind="${kind}" data-midx="${idx}" data-mfield="family" value="${esc(m.family || "")}"></td>
        <td><input class="text-input" type="number" step="0.1" min="0" max="2" data-mkind="${kind}" data-midx="${idx}" data-mfield="temperature" ${tempAttrs}></td>
        <td><input class="text-input" type="number" step="128" min="64" placeholder="default" data-mkind="${kind}" data-midx="${idx}" data-mfield="max_tokens" value="${maxTokVal}"></td>
        <td><input class="text-input input-speed" type="number" step="1" min="1" placeholder="${esc(rpmPlaceholder)}" title="${esc(quotaTitle)}" data-mkind="${kind}" data-midx="${idx}" data-mfield="max_rpm" value="${maxRpmVal}"></td>
        <td><input class="text-input input-speed" type="number" step="1" min="1" placeholder="${esc(concPlaceholder)}" title="Max simultaneous in-flight requests for this model" data-mkind="${kind}" data-midx="${idx}" data-mfield="max_concurrency" value="${maxConcVal}"></td>
        <td><button type="button" class="btn-danger-xs" data-del-model="${kind}:${idx}" ${list.length <= 1 ? "disabled" : ""}>Remove</button></td>
      </tr>
    `;
    })
    .join("");

  tbody.querySelectorAll("[data-apply-quota]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [k, rawIdx] = btn.dataset.applyQuota.split(":");
      const arr = k === "subjects" ? state.workingConfig.subjects : state.workingConfig.judging.judges;
      const m = arr[Number(rawIdx)];
      if (!m) return;
      const qhint = getModelQuotaHint(m.provider, m.model);
      if (!qhint) return;
      if (qhint.recommended_rpm) m.max_rpm = qhint.recommended_rpm;
      if (qhint.recommended_concurrency) m.max_concurrency = qhint.recommended_concurrency;
      renderModelsTable(k);
      scheduleValidation();
    });
  });

  tbody.querySelectorAll("[data-mfield]").forEach((el) => {
    el.addEventListener("change", () => {
      const idx = Number(el.dataset.midx);
      const field = el.dataset.mfield;
      const mkind = el.dataset.mkind;
      const arr = mkind === "subjects" ? state.workingConfig.subjects : state.workingConfig.judging.judges;
      if (field === "temperature") {
        const raw = el.value.trim();
        if (raw === "") {
          delete arr[idx].temperature;
        } else {
          arr[idx].temperature = Number(raw);
        }
      } else if (field === "max_tokens") {
        const raw = el.value.trim();
        if (raw === "") {
          delete arr[idx].max_tokens;
        } else {
          const parsed = parseInt(raw, 10);
          if (!Number.isNaN(parsed) && parsed > 0) {
            arr[idx].max_tokens = parsed;
          } else {
            delete arr[idx].max_tokens;
          }
        }
      } else if (field === "max_rpm") {
        const raw = el.value.trim();
        if (raw === "") {
          delete arr[idx].max_rpm;
        } else {
          const parsed = Number(raw);
          if (!Number.isNaN(parsed) && parsed > 0) {
            arr[idx].max_rpm = parsed;
          } else {
            delete arr[idx].max_rpm;
          }
        }
        renderModelsTable(mkind);
      } else if (field === "max_concurrency") {
        const raw = el.value.trim();
        if (raw === "") {
          delete arr[idx].max_concurrency;
        } else {
          const parsed = parseInt(raw, 10);
          if (!Number.isNaN(parsed) && parsed >= 1) {
            arr[idx].max_concurrency = parsed;
          } else {
            delete arr[idx].max_concurrency;
          }
        }
      } else if (field === "provider") {
        const newProvider = el.value.trim();
        const others = arr.filter((_, i) => i !== idx);
        const replacement = buildDefaultModelSpec(mkind, newProvider, others);
        if (arr[idx].temperature != null && modelSupportsTemperature(replacement.provider, replacement.model)) {
          replacement.temperature = arr[idx].temperature;
        }
        if (arr[idx].max_tokens != null) {
          replacement.max_tokens = arr[idx].max_tokens;
        }
        if (arr[idx].max_rpm != null) {
          replacement.max_rpm = arr[idx].max_rpm;
        }
        if (arr[idx].max_concurrency != null) {
          replacement.max_concurrency = arr[idx].max_concurrency;
        }
        arr[idx] = replacement;
        renderModelsTable(mkind);
      } else if (field === "model-select") {
        const chosen = el.value;
        if (chosen === "__custom__") {
          arr[idx]._customModelMode = true;
          renderModelsTable(mkind);
          const customInput = tbody.querySelector(`[data-mkind="${mkind}"][data-midx="${idx}"][data-mfield="model-custom"]`);
          if (customInput) customInput.focus();
          return;
        }
        delete arr[idx]._customModelMode;
        const prevModel = arr[idx].model;
        arr[idx].model = chosen;
        if (!modelSupportsTemperature(arr[idx].provider, chosen)) {
          delete arr[idx].temperature;
        }
        const meta = getProviderMeta(arr[idx].provider);
        const catalogEntry = meta && (meta.models || []).find((entry) => entry.id === chosen);
        if (catalogEntry && catalogEntry.family) {
          arr[idx].family = catalogEntry.family;
        }
        // Keep auto-derived IDs aligned when switching model choices
        const prevSlug = slugifyModelId(prevModel);
        if (!arr[idx].id || arr[idx].id.includes(prevSlug)) {
          const prefix = mkind === "judges" ? "judge" : arr[idx].provider.replace(/^vertex_/, "vertex-");
          const others = new Set(arr.filter((_, i) => i !== idx).map((x) => x.id));
          let nextId = `${prefix}-${slugifyModelId(chosen)}`;
          let n = 2;
          while (others.has(nextId)) {
            nextId = `${prefix}-${slugifyModelId(chosen)}-${n}`;
            n += 1;
          }
          arr[idx].id = nextId;
        }
        renderModelsTable(mkind);
      } else if (field === "model-custom") {
        arr[idx].model = el.value.trim();
        arr[idx]._customModelMode = true;
        if (!modelSupportsTemperature(arr[idx].provider, arr[idx].model)) {
          delete arr[idx].temperature;
          renderModelsTable(mkind);
        }
      } else {
        arr[idx][field] = el.value.trim();
      }
      scheduleValidation();
    });
  });

  tbody.querySelectorAll("[data-del-model]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [k, rawIdx] = btn.dataset.delModel.split(":");
      const arr = k === "subjects" ? state.workingConfig.subjects : state.workingConfig.judging.judges;
      arr.splice(Number(rawIdx), 1);
      renderModelsTable(k);
      scheduleValidation();
    });
  });
}

function renderTasksChecklist() {
  const container = document.getElementById("tasks-checklist");
  const selectedIds = state.workingConfig.task_ids;
  const isSelected = (tid) => !selectedIds || selectedIds.length === 0 || selectedIds.includes(tid);

  container.innerHTML = state.tasks
    .map((t) => `
      <label class="task-chip-item">
        <input type="checkbox" class="task-scope-cb" value="${esc(t.id)}" ${isSelected(t.id) ? "checked" : ""}>
        <span class="mono">${esc(t.id)}</span>
        <span class="task-kind-tag">${t.type === "objective" ? "obj" : "open"}</span>
      </label>
    `)
    .join("");

  container.querySelectorAll(".task-scope-cb").forEach((cb) => {
    cb.addEventListener("change", () => {
      const checked = Array.from(container.querySelectorAll(".task-scope-cb:checked")).map((x) => x.value);
      if (checked.length === state.tasks.length) {
        delete state.workingConfig.task_ids;
      } else {
        state.workingConfig.task_ids = checked;
      }
      scheduleValidation();
    });
  });
}

function collectConfigPayloadFromUI() {
  const cfg = structuredClone(state.workingConfig);
  cfg.name = document.getElementById("cfg-exp-name").value.trim() || "agent-name-eval-study";

  const spTplEl = document.getElementById("cfg-system-prompt-template");
  if (spTplEl && spTplEl.value.trim()) {
    cfg.system_prompt = {
      ...(cfg.system_prompt || {}),
      template: spTplEl.value.trim(),
    };
  }

  if (cfg.evaluation_mode === "agentic") {
    const checkedTools = Array.from(document.querySelectorAll(".agentic-tool-cb:checked")).map((x) => x.value);
    cfg.agentic = {
      ...(cfg.agentic || {}),
      max_steps: Math.max(1, parseInt(document.getElementById("cfg-agentic-max-steps").value, 10) || 12),
      max_tool_calls: Math.max(1, parseInt(document.getElementById("cfg-agentic-max-tool-calls").value, 10) || 24),
      step_timeout_s: Math.max(1, parseFloat(document.getElementById("cfg-agentic-step-timeout").value) || 120),
      trial_timeout_s: Math.max(1, parseFloat(document.getElementById("cfg-agentic-trial-timeout").value) || 600),
      tools: checkedTools.length > 0 ? checkedTools : (cfg.agentic && cfg.agentic.tools) || DEFAULT_AGENTIC_TOOLS_LIST.map((t) => t.name),
      sandbox_mode: (cfg.agentic && cfg.agentic.sandbox_mode) || "tempdir",
      checkpoint_every_step: document.getElementById("cfg-agentic-checkpoint-step").checked,
      include_builtin_tasks: document.getElementById("cfg-agentic-include-builtin").checked,
    };
    cfg.benchmarks = Array.isArray(state.workingConfig.benchmarks)
      ? structuredClone(state.workingConfig.benchmarks)
      : [];
    delete cfg.a2a;
  } else {
    cfg.evaluation_mode = "pure_inference";
    delete cfg.a2a;
    delete cfg.agentic;
    delete cfg.benchmarks;
  }

  cfg.judging = {
    ...(cfg.judging || {}),
    exclude_same_family: document.getElementById("cfg-exclude-same-family").checked,
    pairwise_enabled: document.getElementById("cfg-pairwise-enabled").checked,
    reference_baseline: document.getElementById("cfg-ref-baseline").value.trim() || "none",
    pairwise_baseline: document.getElementById("cfg-ref-baseline").value.trim() || "none",
  };

  const cfgSslEl = document.getElementById("cfg-insecure-skip-verify");
  const launchSslEl = document.getElementById("launch-insecure-ssl-toggle");
  const insecureSkipVerify = Boolean(
    cfgSslEl ? cfgSslEl.checked : launchSslEl?.checked,
  );
  if (cfgSslEl && launchSslEl && cfgSslEl.checked !== launchSslEl.checked) {
    launchSslEl.checked = cfgSslEl.checked;
  }
  const reqTimeoutVal = parseFloat(document.getElementById("cfg-request-timeout")?.value);
  const nextExec = {
    ...(cfg.execution || {}),
    repeats: parseInt(document.getElementById("cfg-repeats").value, 10) || 1,
    concurrency: parseInt(document.getElementById("cfg-concurrency").value, 10) || 8,
    request_timeout_s: Number.isFinite(reqTimeoutVal) && reqTimeoutVal >= 5 ? reqTimeoutVal : 240.0,
    seed: parseInt(document.getElementById("cfg-seed").value, 10) || 42,
    insecure_skip_verify: insecureSkipVerify,
  };
  const rawSubjConc = (document.getElementById("cfg-subject-concurrency")?.value || "").trim();
  if (rawSubjConc !== "") {
    nextExec.subject_concurrency = parseInt(rawSubjConc, 10);
  } else {
    delete nextExec.subject_concurrency;
  }
  const rawJudgeConc = (document.getElementById("cfg-judge-concurrency")?.value || "").trim();
  if (rawJudgeConc !== "") {
    nextExec.judge_concurrency = parseInt(rawJudgeConc, 10);
  } else {
    delete nextExec.judge_concurrency;
  }
  const rawSubprocConc = (document.getElementById("cfg-subprocess-concurrency")?.value || "").trim();
  if (rawSubprocConc !== "") {
    nextExec.subprocess_concurrency = parseInt(rawSubprocConc, 10);
  } else {
    delete nextExec.subprocess_concurrency;
  }
  const rawMinConc = (document.getElementById("cfg-min-concurrency")?.value || "").trim();
  if (rawMinConc !== "") {
    const parsedMin = Number(rawMinConc);
    nextExec.min_concurrency = Number.isInteger(parsedMin) ? parsedMin : rawMinConc;
    nextExec.adaptive_min_concurrency = nextExec.min_concurrency;
  } else {
    nextExec.min_concurrency = 1;
    nextExec.adaptive_min_concurrency = 1;
  }
  const rawRpm = (document.getElementById("cfg-requests-per-minute")?.value || "").trim();
  if (rawRpm !== "") {
    const parsedRpm = parseFloat(rawRpm);
    nextExec.requests_per_minute = Number.isInteger(parsedRpm) ? parseInt(rawRpm, 10) : parsedRpm;
  } else {
    delete nextExec.requests_per_minute;
  }
  const rawMaxRps = (document.getElementById("cfg-max-rps")?.value || "").trim();
  if (rawMaxRps !== "") {
    nextExec.max_rps = parseFloat(rawMaxRps);
  } else {
    delete nextExec.max_rps;
  }
  const rawPpc = (document.getElementById("cfg-per-provider-concurrency")?.value || "").trim();
  if (rawPpc !== "") {
    nextExec.per_provider_concurrency = parseKeyValInput(rawPpc, false);
  } else {
    delete nextExec.per_provider_concurrency;
  }
  const rawPmc = (document.getElementById("cfg-per-model-concurrency")?.value || "").trim();
  if (rawPmc !== "") {
    nextExec.per_model_concurrency = parseKeyValInput(rawPmc, false);
  } else {
    delete nextExec.per_model_concurrency;
  }
  const rawPpr = (document.getElementById("cfg-per-provider-rps")?.value || "").trim();
  if (rawPpr !== "") {
    nextExec.per_provider_rps = parseKeyValInput(rawPpr, true);
  } else {
    delete nextExec.per_provider_rps;
  }
  const adaptiveEl = document.getElementById("cfg-adaptive-concurrency");
  if (adaptiveEl) {
    nextExec.adaptive_concurrency = Boolean(adaptiveEl.checked);
  }
  cfg.execution = nextExec;

  const proj = document.getElementById("cfg-vertex-project").value.trim() || state.defaultGcpProject;
  const loc = document.getElementById("cfg-vertex-location").value.trim() || "global";
  for (const s of cfg.subjects || []) {
    delete s._customModelMode;
    if (String(s.provider || "").startsWith("vertex_")) {
      if (proj) s.project_id = proj;
      if (loc) s.location = loc;
    }
  }
  for (const j of (cfg.judging && cfg.judging.judges) || []) {
    delete j._customModelMode;
    if (String(j.provider || "").startsWith("vertex_")) {
      if (proj) j.project_id = proj;
      if (loc) j.location = loc;
    }
  }

  const gcsUri = document.getElementById("cfg-gcs-uri").value.trim();
  const runSlug = document.getElementById("launch-run-id").value.trim() || "latest";
  cfg.output = {
    out_dir: `runs/${runSlug}`,
    gcs_uri: gcsUri || null,
  };

  return cfg;
}

function scheduleValidation() {
  if (state.validateTimer) clearTimeout(state.validateTimer);
  state.validateTimer = setTimeout(() => runValidation(), 220);
}

async function runValidation() {
  if (!state.workingConfig) return false;
  const mock = false;
  updateHeaderModeBadge("live");
  const cfgPayload = collectConfigPayloadFromUI();

  const box = document.getElementById("validation-summary-box");
  const titleEl = document.getElementById("val-status-title");
  const countsEl = document.getElementById("val-counts-line");
  const errList = document.getElementById("val-errors-list");
  const yamlPre = document.getElementById("yaml-preview-code");

  try {
    const res = await apiFetch("/api/config/preview", {
      method: "POST",
      body: JSON.stringify({ config: cfgPayload, mock }),
    });
    if (res.valid) {
      box.className = "validation-box valid mt-12";
      titleEl.textContent = "Valid Configuration (Live Providers)";
      const c = res.expected_counts;
      const txNote = c.transcripts_expected > 0 ? ` | ${c.transcripts_expected} A2A transcripts` : "";
      const trajNote = c.trajectories_expected > 0 ? ` | ${c.trajectories_expected} agent trajectories` : "";
      countsEl.textContent = `${c.n_conditions} conditions x ${c.n_subjects} subjects x ${c.n_tasks} tasks x ${c.repeats} repeats = ${c.responses_expected} responses | ${c.judgments_expected} blinded judgments${txNote}${trajNote}`;
      errList.classList.add("hidden");
      errList.innerHTML = "";
      yamlPre.textContent = res.resolved_yaml;
      return true;
    }
    box.className = "validation-box invalid mt-12";
    titleEl.textContent = "Configuration Invalid";
    countsEl.textContent = "Fix validation errors below before launching.";
    errList.innerHTML = (res.errors || []).map((e) => `<li>${esc(e)}</li>`).join("");
    errList.classList.remove("hidden");
    return false;
  } catch (err) {
    box.className = "validation-box invalid mt-12";
    titleEl.textContent = "Validation Error";
    countsEl.textContent = err.message;
    return false;
  }
}

function renderPreflightReport(pf) {
  const box = document.getElementById("preflight-summary-box");
  const titleEl = document.getElementById("pf-status-title");
  const listEl = document.getElementById("pf-checks-list");
  if (!box || !titleEl || !listEl) return;
  if (!pf) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  box.className = "validation-box mt-12 " + (pf.ok ? "valid" : "invalid");
  titleEl.textContent = pf.ok
    ? `Pre-Flight Passed: ${pf.summary || "ready"}`
    : `Pre-Flight Failed: ${pf.summary || "check errors below"}`;

  const checks = Array.isArray(pf.checks) ? pf.checks : [];
  if (checks.length === 0 && Array.isArray(pf.errors) && pf.errors.length > 0) {
    listEl.innerHTML = pf.errors
      .map((e) => `<li class="preflight-item"><span class="badge badge-failed">FAIL</span> <span>${esc(e)}</span></li>`)
      .join("");
    return;
  }
  listEl.innerHTML = checks
    .map((chk) => {
      const badgeCls =
        chk.status === "pass" ? "badge-completed" :
        chk.status === "warn" ? "badge-partial" : "badge-failed";
      const lat = chk.latency_ms !== null && chk.latency_ms !== undefined ? ` (${Math.round(chk.latency_ms)}ms)` : "";
      const hintHtml = chk.hint ? `<div class="preflight-hint">${esc(chk.hint)}</div>` : "";
      return `
        <li class="preflight-item">
          <div class="preflight-row">
            <span class="badge ${badgeCls}">${esc(String(chk.status || "").toUpperCase())}</span>
            <span class="mono preflight-target">${esc(chk.target)}</span>
            <span class="preflight-lat">${esc(lat)}</span>
          </div>
          <div class="preflight-msg">${esc(chk.message)}</div>
          ${hintHtml}
        </li>
      `;
    })
    .join("");
}

async function runPreflightCheck() {
  if (!state.workingConfig) return null;
  flushPendingManualAgentNames();
  const cfgPayload = collectConfigPayloadFromUI();
  const btn = document.getElementById("btn-preflight-check");
  const box = document.getElementById("preflight-summary-box");
  const titleEl = document.getElementById("pf-status-title");
  const listEl = document.getElementById("pf-checks-list");
  if (btn) btn.disabled = true;
  if (box && titleEl && listEl) {
    box.classList.remove("hidden");
    box.className = "validation-box mt-12";
    titleEl.textContent = "Running pre-flight checks (OAuth token refresh, TLS, live model probes)...";
    listEl.innerHTML = "";
  }
  try {
    const res = await apiFetch("/api/preflight", {
      method: "POST",
      body: JSON.stringify({ config: cfgPayload, mock: false, probe_models: true }),
    });
    renderPreflightReport(res);
    showBanner(
      res.ok
        ? `Pre-flight passed (${res.summary}). All configured auth tokens and models are reachable.`
        : `Pre-flight failed (${res.summary}). See details in the Launch panel.`,
      res.ok ? "success" : "error",
    );
    return res;
  } catch (err) {
    showBanner(`Pre-flight check error: ${err.message}`, "error");
    return null;
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function handleLaunchRun() {
  flushPendingManualAgentNames();
  const runId = document.getElementById("launch-run-id").value.trim();
  const mock = false;
  const dryRun = document.getElementById("launch-dryrun-toggle").checked;
  const seedFromRunId = document.getElementById("launch-seed-run-select")?.value.trim() || null;
  const cfgPayload = collectConfigPayloadFromUI();

  const btn = document.getElementById("btn-launch-run");
  btn.disabled = true;
  const origLabel = btn.textContent;
  btn.textContent = dryRun ? "Validating Dry-Run..." : "Pre-Flight & Launching...";
  try {
    const body = {
      run_id: runId,
      config: cfgPayload,
      mock,
      dry_run: dryRun,
      resume: false,
    };
    if (seedFromRunId) {
      body.seed_from_run_id = seedFromRunId;
    }
    const res = await apiFetch("/api/runs/launch", {
      method: "POST",
      body: JSON.stringify(body),
    });
    if (res.preflight) {
      renderPreflightReport(res.preflight);
    }
    if (res.dry_run) {
      const c = res.expected_counts;
      let seedNote = "";
      if (res.seeded_preview) {
        const sp = res.seeded_preview;
        seedNote = sp.compatible
          ? ` | Cache reuse from '${sp.source_run_id}': ${sp.responses} responses, ${sp.judgments} judgments${sp.trajectories ? `, ${sp.trajectories} trajectories` : ""} will be skipped!`
          : ` | Cache reuse skipped: ${sp.reason || "incompatible"}`;
      }
      showBanner(
        `Dry-run succeeded for '${res.run_id}': ${c.responses_expected} responses and ${c.judgments_expected} judgments planned (${res.evaluation_mode})${seedNote}.`,
        "success",
      );
      document.getElementById("yaml-preview-code").textContent = res.resolved_yaml;
    } else {
      let seedNote = "";
      if (res.seeded_counts && (res.seeded_counts.responses > 0 || res.seeded_counts.judgments > 0)) {
        const sc = res.seeded_counts;
        seedNote = ` - reused ${sc.responses} responses & ${sc.judgments} judgments from '${sc.source_run_id}'`;
      }
      showBanner(`Launched background run '${res.run_id}' (PID ${res.pid}, mode=${res.evaluation_mode}${seedNote}).`, "success");
      state.monitorRunId = res.run_id;
      state.resultsRunId = res.run_id;
      switchTab("monitor");
    }
  } catch (err) {
    if (err.detail && err.detail.preflight) {
      renderPreflightReport(err.detail.preflight);
    }
    showBanner(`Launch failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = origLabel;
  }
}

async function duplicateRunToConfigure(runId) {
  if (!runId) {
    showBanner("Select an existing run to duplicate first.", "error");
    return;
  }
  try {
    const data = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/config`);
    if (!data || !data.config) {
      showBanner(`Run '${runId}' does not have a loadable configuration.`, "error");
      return;
    }
    state.selectedPresetId = null;
    state.workingConfig = structuredClone(data.config);
    state.conditionViewMode = is2x5Compatible(state.workingConfig.conditions) ? "matrix" : "table";

    const runIdInput = document.getElementById("launch-run-id");
    if (runIdInput) {
      runIdInput.value = data.suggested_copy_run_id || `${runId}-copy`;
    }

    // Ensure seed dropdown contains this run and pre-select it when checkpoints exist
    const seedSel = document.getElementById("launch-seed-run-select");
    const hasCompleted =
      Number(data.completed_responses || 0) > 0 ||
      Number(data.completed_judgments || 0) > 0 ||
      Number(data.completed_trajectories || 0) > 0;
    if (seedSel) {
      if (hasCompleted) {
        if (!Array.from(seedSel.options).some((opt) => opt.value === runId)) {
          const opt = document.createElement("option");
          opt.value = runId;
          opt.textContent = `${runId} (${data.completed_responses || 0} resp, ${data.completed_judgments || 0} judg)`;
          seedSel.appendChild(opt);
        }
        seedSel.value = runId;
      } else {
        seedSel.value = "";
      }
    }

    renderPresetCards();
    syncFormFromWorkingConfig();
    switchTab("configure");
    window.scrollTo({ top: 0, behavior: "smooth" });
    scheduleValidation();

    const cacheMsg = hasCompleted
      ? ` Reuse cache pre-selected (${data.completed_responses} responses, ${data.completed_judgments} judgments available to carry over).`
      : "";
    showBanner(
      `Duplicated configuration from '${runId}' as '${data.suggested_copy_run_id}'.${cacheMsg} Edit any models, names, or settings and click Launch Run.`,
      "success",
    );
  } catch (err) {
    showBanner(`Could not duplicate run '${runId}': ${err.message}`, "error");
  }
}

async function pauseRunById(runId, opts = {}) {
  if (!runId) return;
  const triggerBtn = opts.buttonEl || null;
  const origLabel = triggerBtn ? triggerBtn.textContent : "";
  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.textContent = "Pausing...";
  }
  try {
    const res = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/pause`, {
      method: "POST",
    });
    showBanner(
      res.already_paused
        ? `Run '${runId}' is already paused (PID ${res.pid}).`
        : `Paused run '${runId}' (PID ${res.pid}). Click Resume anytime to continue immediately.`,
      "info",
    );
    await refreshRunsList(state.monitorRunId === runId);
    if (state.monitorRunId !== runId && opts.selectMonitor) {
      state.monitorRunId = runId;
      await loadMonitorDetail(runId);
    }
  } catch (err) {
    showBanner(`Pause failed for '${runId}': ${err.message}`, "error");
  } finally {
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = origLabel;
    }
  }
}

async function stopRunById(runId, opts = {}) {
  if (!runId) return;
  const triggerBtn = opts.buttonEl || null;
  const origLabel = triggerBtn ? triggerBtn.textContent : "";
  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.textContent = "Stopping...";
  }
  try {
    await apiFetch(`/api/runs/${encodeURIComponent(runId)}/stop`, {
      method: "POST",
    });
    showBanner(`Stopped run '${runId}'. Completed JSONL checkpoints are preserved and can be resumed anytime.`, "info");
    await refreshRunsList(state.monitorRunId === runId);
  } catch (err) {
    showBanner(`Stop failed for '${runId}': ${err.message}`, "error");
  } finally {
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = origLabel;
    }
  }
}

async function cancelRunById(runId, opts = {}) {
  if (!runId) return;
  const confirmed = window.confirm(
    `Cancel run '${runId}'?\n\nAny active process will be terminated and the run will be marked cancelled. Existing checkpoints remain on disk until deleted.`,
  );
  if (!confirmed) return;

  const triggerBtn = opts.buttonEl || null;
  const origLabel = triggerBtn ? triggerBtn.textContent : "";
  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.textContent = "Cancelling...";
  }
  try {
    await apiFetch(`/api/runs/${encodeURIComponent(runId)}/cancel`, {
      method: "POST",
    });
    showBanner(`Cancelled run '${runId}'.`, "info");
    await refreshRunsList(state.monitorRunId === runId);
  } catch (err) {
    showBanner(`Cancel failed for '${runId}': ${err.message}`, "error");
  } finally {
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = origLabel;
    }
  }
}

async function deleteRunById(runId, opts = {}) {
  if (!runId) return;
  const existing = (state.runs || []).find((r) => r.run_id === runId);
  const isActive = existing && (existing.status === "running" || existing.status === "paused");
  const activeWarn = isActive
    ? "\n\nThis run is currently active and its process will be stopped first."
    : "";
  const confirmed = window.confirm(
    `Permanently delete run '${runId}'?${activeWarn}\n\nAll files in runs/${runId} (config, checkpoints, logs, and summary) will be removed and cannot be undone.`,
  );
  if (!confirmed) return;

  const triggerBtn = opts.buttonEl || null;
  const origLabel = triggerBtn ? triggerBtn.textContent : "";
  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.textContent = "Deleting...";
  }
  try {
    await apiFetch(`/api/runs/${encodeURIComponent(runId)}`, {
      method: "DELETE",
    });
    if (state.monitorRunId === runId) {
      state.monitorRunId = null;
    }
    if (state.resultsRunId === runId) {
      state.resultsRunId = null;
    }
    showBanner(`Deleted run '${runId}'.`, "success");
    await refreshRunsList(false);
    if (state.monitorRunId) {
      await loadMonitorDetail(state.monitorRunId);
    } else {
      resetMonitorDetailEmpty();
    }
  } catch (err) {
    showBanner(`Delete failed for '${runId}': ${err.message}`, "error");
  } finally {
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = origLabel;
    }
  }
}

function resetMonitorDetailEmpty() {
  const titleEl = document.getElementById("monitor-selected-title");
  if (titleEl) titleEl.textContent = "Select a run";
  const subEl = document.getElementById("monitor-selected-subtitle");
  if (subEl) subEl.textContent = "Click any run above to inspect live phase progress, per-condition cells, and launcher logs.";
  for (const id of [
    "monitor-lifecycle-controls",
    "monitor-resume-controls",
    "monitor-duplicate-run-btn",
    "monitor-open-results-btn",
    "monitor-delete-run-btn",
    "monitor-failed-tasks-panel",
  ]) {
    const el = document.getElementById(id);
    if (el) el.classList.add("hidden");
  }
  const barsEl = document.getElementById("monitor-phase-bars");
  if (barsEl) barsEl.innerHTML = "";
  const cellsEl = document.getElementById("monitor-cells-grid");
  if (cellsEl) cellsEl.innerHTML = "";
  const logEl = document.getElementById("monitor-log-pre");
  if (logEl) logEl.textContent = "No run selected.";
}

async function resumeRunById(runId, opts = {}) {
  if (!runId) return;
  const body = {};
  if (!opts.unpauseOnly) {
    const insecureSkipVerify = opts.insecureSkipVerify !== undefined
      ? opts.insecureSkipVerify
      : (Boolean(document.getElementById("launch-insecure-ssl-toggle")?.checked || document.getElementById("cfg-insecure-skip-verify")?.checked) || null);
    if (opts.mock !== undefined && opts.mock !== null) {
      body.mock = opts.mock;
    }
    if (insecureSkipVerify !== null) {
      body.insecure_skip_verify = insecureSkipVerify;
    }
    if (opts.concurrency != null && Number.isFinite(Number(opts.concurrency)) && Number(opts.concurrency) >= 1) {
      body.concurrency = Math.floor(Number(opts.concurrency));
    }
    if (opts.requestTimeoutS != null && Number.isFinite(Number(opts.requestTimeoutS)) && Number(opts.requestTimeoutS) >= 5) {
      body.request_timeout_s = Number(opts.requestTimeoutS);
    }
  }
  const triggerBtn = opts.buttonEl || null;
  const origLabel = triggerBtn ? triggerBtn.textContent : "";
  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.textContent = "Resuming...";
  }
  try {
    const res = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/resume`, {
      method: "POST",
      body: JSON.stringify(body),
    });
    if (res.unpaused) {
      showBanner(`Resumed paused run '${res.run_id}' immediately (PID ${res.pid}).`, "success");
    } else {
      const concNote = res.concurrency ? ` (concurrency=${res.concurrency})` : "";
      showBanner(`Resumed failed/remaining tasks for '${res.run_id}'${concNote} (PID ${res.pid}). Completed checkpoints preserved.`, "success");
    }
    state.monitorRunId = res.run_id;
    switchTab("monitor");
    await refreshRunsList();
    await loadMonitorDetail(res.run_id);
  } catch (err) {
    if (err.detail && err.detail.preflight) {
      renderPreflightReport(err.detail.preflight);
    }
    showBanner(`Resume failed: ${err.message}`, "error");
  } finally {
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = origLabel;
    }
  }
}

async function handleResumeRunById(runId) {
  if (!runId) {
    showBanner("Select an existing run to resume first.", "error");
    return;
  }
  await resumeRunById(runId, {
    buttonEl: document.getElementById("btn-resume-selected"),
  });
}

async function handleResumeSelectedRun() {
  const sel = document.getElementById("resume-run-select");
  const runId = sel.value;
  if (!runId) {
    showBanner("Select an existing run from the Resume dropdown first.", "error");
    return;
  }
  const targetRun = (state.runs || []).find((r) => r.run_id === runId);
  await resumeRunById(runId, {
    unpauseOnly: Boolean(targetRun && targetRun.status === "paused"),
    buttonEl: document.getElementById("btn-resume-selected"),
  });
}

/* ---------------- TAB 2: LIVE PROGRESS MONITOR ---------------- */

function statusBadgeHtml(status) {
  const cls =
    status === "completed" ? "badge-completed" :
    status === "running" ? "badge-running" :
    status === "paused" ? "badge-paused" :
    status === "stopped" ? "badge-stopped" :
    status === "cancelled" ? "badge-cancelled" :
    status === "failed" ? "badge-failed" : "badge-partial";
  return `<span class="badge ${cls}">${esc(status)}</span>`;
}

async function handleCancelRun(runId) {
  if (!runId) return;
  try {
    const res = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/cancel`, {
      method: "POST",
    });
    showBanner(
      `Cancelled run '${res.run_id}'. Partial JSONL checkpoints remain intact and resumable.`,
      "info",
    );
    await refreshRunsList(true);
  } catch (err) {
    showBanner(`Cancel failed for '${runId}': ${err.message}`, "error");
    await refreshRunsList(true);
  }
}

async function refreshRunsList(alsoRefreshDetail = false) {
  try {
    const data = await apiFetch("/api/runs");
    state.runs = data.runs || [];

    const runningCount = state.runs.filter((r) => r.status === "running" || r.status === "paused").length;
    const pill = document.getElementById("running-count-pill");
    pill.textContent = String(runningCount);
    pill.classList.toggle("hidden", runningCount === 0);

    // Populate Resume selector & Reuse Cache selector in Tab 1
    const resumeSel = document.getElementById("resume-run-select");
    const prevResume = resumeSel.value;
    resumeSel.innerHTML = `<option value="">Select run in runs/...</option>` +
      state.runs.map((r) => `<option value="${esc(r.run_id)}">${esc(r.run_id)} (${esc(r.status)})</option>`).join("");
    if (prevResume && state.runs.some((r) => r.run_id === prevResume)) {
      resumeSel.value = prevResume;
    }

    const seedSel = document.getElementById("launch-seed-run-select");
    if (seedSel) {
      const prevSeed = seedSel.value;
      seedSel.innerHTML = `<option value="">None (fresh run from scratch)</option>` +
        state.runs
          .filter((r) => ((r.progress?.responses_done || 0) > 0 || (r.progress?.judgments_done || 0) > 0))
          .map((r) => {
            const p = r.progress || {};
            return `<option value="${esc(r.run_id)}">${esc(r.run_id)} (${p.responses_done || 0} resp, ${p.judgments_done || 0} judg - ${esc(r.evaluation_mode)})</option>`;
          })
          .join("");
      if (prevSeed && Array.from(seedSel.options).some((opt) => opt.value === prevSeed)) {
        seedSel.value = prevSeed;
      }
    }

    if (state.monitorRunId && !state.runs.some((r) => r.run_id === state.monitorRunId)) {
      state.monitorRunId = null;
    }
    if (state.resultsRunId && !state.runs.some((r) => r.run_id === state.resultsRunId)) {
      state.resultsRunId = null;
    }

    populateResultsRunSelector();
    renderMonitorRunsTable();

    if (!state.monitorRunId && state.runs.length > 0) {
      state.monitorRunId = state.runs[0].run_id;
    }
    if (alsoRefreshDetail && state.monitorRunId) {
      await loadMonitorDetail(state.monitorRunId);
    } else if (!state.monitorRunId) {
      resetMonitorDetailEmpty();
    }
  } catch (err) {
    showBanner(`Failed to list runs: ${err.message}`, "error");
  }
}

function renderMonitorRunsTable() {
  const tbody = document.getElementById("runs-list-tbody");
  if (!state.runs.length) {
    tbody.innerHTML = `<tr><td colspan="10">No experiment runs found in <code>runs/</code>.</td></tr>`;
    return;
  }

  tbody.innerHTML = state.runs
    .map((r) => {
      const p = r.progress || {};
      const pct = Number(p.percent || 0);
      let telemetryCell = "-";
      if (r.evaluation_mode === "agentic") {
        const trajDone = p.trajectory_count ?? p.trajectories_done ?? r.trajectory_count ?? 0;
        const trajExp = p.trajectories_expected ?? p.total_expected_trials ?? r.total_expected_trials ?? 0;
        const steps = p.total_steps ?? r.total_steps ?? 0;
        const tools = p.total_tool_calls ?? r.total_tool_calls ?? 0;
        telemetryCell = `${trajDone}/${trajExp} traj | ${steps} steps | ${tools} tools`;
      }
      const modeBadgeCls = r.evaluation_mode === "agentic" ? "badge-running" : "badge-neutral";
      const isSelected = r.run_id === state.monitorRunId;
      const rowCls = isSelected ? "run-row-clickable run-row-selected sig-row" : "run-row-clickable";
      const isPaused = r.status === "paused";
      const canPause = Boolean(r.can_pause);
      const canStop = Boolean(r.can_stop);
      const pauseBtnHtml = canPause
        ? `<button type="button" class="btn btn-secondary btn-xs" data-pause-run="${esc(r.run_id)}" title="Pause this running job (SIGSTOP)">Pause</button>`
        : "";
      const resumeBtnHtml = r.can_resume
        ? `<button type="button" class="btn ${isPaused ? "btn-primary" : "btn-warning"} btn-xs" data-resume-run="${esc(r.run_id)}" data-unpause-only="${isPaused ? "1" : "0"}" title="${isPaused ? "Resume paused process immediately (SIGCONT)" : "Resume failed/remaining tasks only (keeps completed checkpoints)"}">${isPaused ? "Resume" : `Resume${r.failed_tasks_count > 0 ? ` (${r.failed_tasks_count})` : ""}`}</button>`
        : "";
      const stopBtnHtml = canStop
        ? `<button type="button" class="btn btn-warning btn-xs" data-stop-run="${esc(r.run_id)}" title="Stop process gracefully and preserve checkpoints">Stop</button>`
        : "";
      return `
        <tr class="${rowCls}" data-run-row="${esc(r.run_id)}">
          <td class="mono"><strong>${esc(r.run_id)}</strong></td>
          <td>${statusBadgeHtml(r.status)}</td>
          <td><span class="badge ${modeBadgeCls} mono">${esc(r.evaluation_mode)}</span></td>
          <td class="mono">${esc(r.preset)} (${esc(r.group_by)})</td>
          <td>${providerBadgeHtml(r)}</td>
          <td class="mono tabular-nums">${p.responses_done}/${p.responses_expected}</td>
          <td class="mono tabular-nums">${p.judgments_done}/${p.judgments_expected}</td>
          <td class="mono tabular-nums">${esc(telemetryCell)}</td>
          <td>
            <div style="display:flex;align-items:center;gap:8px;">
              <div class="progress-track"><div class="progress-fill ${r.status === "completed" ? "done" : ""}" style="width:${pct}%"></div></div>
              <span class="mono run-pct" style="font-size:11.5px;">${pct.toFixed(0)}%</span>
            </div>
          </td>
          <td>
            <div class="runs-actions-cell">
              ${pauseBtnHtml}
              ${resumeBtnHtml}
              ${stopBtnHtml}
              <button type="button" class="btn btn-ghost btn-xs" data-inspect-progress="${esc(r.run_id)}">Inspect</button>
              <button type="button" class="btn btn-secondary btn-xs" data-view-results="${esc(r.run_id)}">Results</button>
              <button type="button" class="btn-ghost-danger" data-delete-run="${esc(r.run_id)}" title="Permanently delete this run directory">Delete</button>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-run-row]").forEach((row) => {
    row.addEventListener("click", (e) => {
      if (e.target.closest("button") || e.target.closest("a")) return;
      const rid = row.dataset.runRow;
      if (!rid) return;
      state.monitorRunId = rid;
      renderMonitorRunsTable();
      loadMonitorDetail(rid);
    });
  });

  tbody.querySelectorAll("[data-pause-run]").forEach((btn) => {
    btn.addEventListener("click", () => {
      pauseRunById(btn.dataset.pauseRun, { buttonEl: btn });
    });
  });

  tbody.querySelectorAll("[data-stop-run]").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopRunById(btn.dataset.stopRun, { buttonEl: btn });
    });
  });

  tbody.querySelectorAll("[data-delete-run]").forEach((btn) => {
    btn.addEventListener("click", () => {
      deleteRunById(btn.dataset.deleteRun, { buttonEl: btn });
    });
  });

  tbody.querySelectorAll("[data-resume-run]").forEach((btn) => {
    btn.addEventListener("click", () => {
      resumeRunById(btn.dataset.resumeRun, {
        unpauseOnly: btn.dataset.unpauseOnly === "1",
        buttonEl: btn,
      });
    });
  });

  tbody.querySelectorAll("[data-inspect-progress]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.monitorRunId = btn.dataset.inspectProgress;
      renderMonitorRunsTable();
      loadMonitorDetail(state.monitorRunId);
    });
  });

  tbody.querySelectorAll("[data-cancel-run]").forEach((btn) => {
    btn.addEventListener("click", () => {
      handleCancelRun(btn.dataset.cancelRun);
    });
  });

  tbody.querySelectorAll("[data-resume-run]").forEach((btn) => {
    btn.addEventListener("click", () => {
      handleResumeRunById(btn.dataset.resumeRun);
    });
  });

  tbody.querySelectorAll("[data-view-results]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.resultsRunId = btn.dataset.viewResults;
      switchTab("results");
    });
  });
}

async function loadMonitorDetail(runId) {
  try {
    const d = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/status`);
    document.getElementById("monitor-selected-title").textContent = d.run_id;
    const p = d.progress || {};
    const failedCount = Number(d.failed_tasks_count || (d.failed_tasks || []).length || 0);
    const remainingCount = Number(d.remaining_tasks_count || 0);
    const pills = [
      statusBadgeHtml(d.status),
      providerBadgeHtml(d),
      `<span class="monitor-meta-pill">Mode: <strong>${esc(d.evaluation_mode)}</strong></span>`,
      `<span class="monitor-meta-pill">Preset: <strong class="mono">${esc(d.preset)}</strong></span>`,
      `<span class="monitor-meta-pill">Parse failures: <strong>${esc(d.parse_failures)}</strong></span>`,
    ];
    if (d.pid && (d.status === "running" || d.status === "paused")) {
      pills.push(`<span class="monitor-meta-pill">PID: <strong class="mono">${esc(d.pid)}</strong></span>`);
    }
    if (failedCount > 0) {
      pills.push(`<span class="badge badge-failed">Failed tasks: ${esc(failedCount)}</span>`);
    }
    if (d.evaluation_mode === "agentic") {
      const trajDone = p.trajectory_count ?? d.trajectory_count ?? 0;
      const trajExp = p.total_expected_trials ?? d.total_expected_trials ?? 0;
      const steps = p.total_steps ?? d.total_steps ?? 0;
      const tools = p.total_tool_calls ?? d.total_tool_calls ?? 0;
      pills.push(`<span class="monitor-meta-pill">Trajectories: <strong>${esc(trajDone)}/${esc(trajExp)}</strong></span>`);
      pills.push(`<span class="monitor-meta-pill">Steps: <strong>${esc(steps)}</strong></span>`);
      pills.push(`<span class="monitor-meta-pill">Tool calls: <strong>${esc(tools)}</strong></span>`);
    }
    document.getElementById("monitor-selected-subtitle").innerHTML = pills.join("");

    // Lifecycle buttons (Pause / Stop / Cancel)
    const lifecycleBox = document.getElementById("monitor-lifecycle-controls");
    const pauseBtn = document.getElementById("monitor-pause-run-btn");
    const stopBtn = document.getElementById("monitor-stop-run-btn");
    const cancelBtn = document.getElementById("monitor-cancel-run-btn");
    if (lifecycleBox && pauseBtn && stopBtn && cancelBtn) {
      const showPause = Boolean(d.can_pause);
      const showStop = Boolean(d.can_stop);
      const showCancel = Boolean(d.can_cancel);
      pauseBtn.classList.toggle("hidden", !showPause);
      stopBtn.classList.toggle("hidden", !showStop);
      cancelBtn.classList.toggle("hidden", !showCancel);
      lifecycleBox.classList.toggle("hidden", !(showPause || showStop || showCancel));
      pauseBtn.onclick = () => pauseRunById(d.run_id, { buttonEl: pauseBtn });
      stopBtn.onclick = () => stopRunById(d.run_id, { buttonEl: stopBtn });
      cancelBtn.onclick = () => cancelRunById(d.run_id, { buttonEl: cancelBtn });
    }

    const resumeControls = document.getElementById("monitor-resume-controls");
    const resumeBtn = document.getElementById("monitor-resume-failed-btn");
    const concInput = document.getElementById("monitor-resume-concurrency");
    const timeoutInput = document.getElementById("monitor-resume-timeout");
    if (resumeControls && resumeBtn && concInput) {
      if (d.can_resume) {
        resumeControls.classList.remove("hidden");
        const isPaused = d.status === "paused";
        const origConc = Number(d.concurrency || 4);
        const origTimeout = Number(d.request_timeout_s || 240);
        if (concInput.dataset.runId !== d.run_id) {
          const has429 = (d.failed_tasks || []).some((ft) => ft.status_code === 429)
            || (d.error_events || []).some((e) => e.includes("429") || e.includes("RESOURCE_EXHAUSTED"));
          const defaultConc = isPaused
            ? Math.max(1, origConc)
            : (has429 ? Math.max(1, Math.min(2, origConc)) : Math.max(1, origConc));
          concInput.value = String(defaultConc);
          concInput.dataset.runId = d.run_id;
        }
        if (timeoutInput && timeoutInput.dataset.runId !== d.run_id) {
          const hasTimeout = (d.failed_tasks || []).some((ft) => /timeout|timed out/i.test(String(ft.error || "")))
            || (d.error_events || []).some((e) => /timeout|timed out/i.test(String(e || "")));
          const defaultTimeout = isPaused
            ? origTimeout
            : (hasTimeout ? Math.max(240, Math.ceil(origTimeout * 2)) : origTimeout);
          timeoutInput.value = String(defaultTimeout);
          timeoutInput.dataset.runId = d.run_id;
        }
        const labelCount = failedCount > 0 ? failedCount : remainingCount;
        resumeBtn.textContent = isPaused
          ? "Resume Paused Run"
          : (failedCount > 0
            ? `Resume Failed Tasks (${failedCount})`
            : (labelCount > 0 ? `Resume Remaining Tasks (${labelCount})` : "Resume Run"));
        resumeBtn.onclick = () => {
          const concVal = Number(concInput.value);
          const timeoutVal = timeoutInput ? Number(timeoutInput.value) : null;
          const overridesChanged =
            (Number.isFinite(concVal) && concVal !== origConc) ||
            (timeoutVal != null && Number.isFinite(timeoutVal) && timeoutVal !== origTimeout);
          if (isPaused && !overridesChanged) {
            resumeRunById(d.run_id, { unpauseOnly: true, buttonEl: resumeBtn });
          } else {
            resumeRunById(d.run_id, {
              concurrency: Number.isFinite(concVal) && concVal >= 1 ? concVal : null,
              requestTimeoutS: Number.isFinite(timeoutVal) && timeoutVal >= 5 ? timeoutVal : null,
              buttonEl: resumeBtn,
            });
          }
        };
      } else {
        resumeControls.classList.add("hidden");
      }
    }

    const dupBtn = document.getElementById("monitor-duplicate-run-btn");
    if (dupBtn) {
      dupBtn.classList.remove("hidden");
      dupBtn.onclick = () => duplicateRunToConfigure(d.run_id);
    }

    const quickResumeBtn = document.getElementById("monitor-resume-run-btn");
    if (quickResumeBtn) {
      const showQuickResume = !d.can_resume && (d.status === "cancelled" || d.status === "partial" || d.status === "failed");
      if (showQuickResume) {
        quickResumeBtn.classList.remove("hidden");
        quickResumeBtn.onclick = () => handleResumeRunById(d.run_id);
      } else {
        quickResumeBtn.classList.add("hidden");
        quickResumeBtn.onclick = null;
      }
    }

    const openBtn = document.getElementById("monitor-open-results-btn");
    openBtn.classList.remove("hidden");
    openBtn.onclick = () => {
      state.resultsRunId = d.run_id;
      switchTab("results");
    };

    const deleteBtn = document.getElementById("monitor-delete-run-btn");
    if (deleteBtn) {
      deleteBtn.classList.remove("hidden");
      deleteBtn.onclick = () => deleteRunById(d.run_id, { buttonEl: deleteBtn });
    }

    const failedPanel = document.getElementById("monitor-failed-tasks-panel");
    const failedCountEl = document.getElementById("monitor-failed-tasks-count");
    const failedTbody = document.getElementById("monitor-failed-tasks-tbody");
    const failedItems = Array.isArray(d.failed_tasks) ? d.failed_tasks : [];
    if (failedPanel && failedCountEl && failedTbody) {
      if (failedItems.length > 0) {
        failedPanel.classList.remove("hidden");
        failedCountEl.textContent = String(failedItems.length);
        failedTbody.innerHTML = failedItems.map((ft) => `
          <tr>
            <td class="mono">${esc(ft.phase || "-")}</td>
            <td class="mono">${esc(ft.subject_id || "-")}</td>
            <td class="mono">${esc(ft.judge_id || "-")}</td>
            <td class="mono">${esc(ft.condition_id || "-")}</td>
            <td class="mono">${esc(ft.task_id || "-")}</td>
            <td class="mono num-col">${ft.repeat ?? "-"}</td>
            <td class="mono num-col">${ft.status_code ? `<span class="badge badge-failed">${esc(ft.status_code)}</span>` : "-"}</td>
            <td class="mono" style="font-size:11.5px;white-space:normal;word-break:break-word;">${esc(ft.error || "")}</td>
          </tr>
        `).join("");
      } else {
        failedPanel.classList.add("hidden");
        failedTbody.innerHTML = "";
      }
    }

    const makePhaseCard = (label, done, exp) => {
      const pct = d.status === "completed"
        ? 100
        : (exp > 0 ? Math.min(100, (done / exp) * 100) : (done > 0 ? 100 : 0));
      return `
        <div class="phase-card">
          <div class="phase-card-top">
            <span>${esc(label)}</span>
            <span class="mono">${done} / ${exp} (${pct.toFixed(1)}%)</span>
          </div>
          <div class="progress-track">
            <div class="progress-fill ${pct >= 100 ? "done" : ""}" style="width:${pct}%"></div>
          </div>
        </div>
      `;
    };

    let phasesHtml =
      makePhaseCard("Phase 1: Subject Responses", p.responses_done, p.responses_expected) +
      makePhaseCard("Phase 2: Blinded Judgments", p.judgments_done, p.judgments_expected);
    if (d.evaluation_mode === "agentic" || (p.trajectories_expected || 0) > 0 || (p.trajectory_count || 0) > 0) {
      const trajDone = p.trajectory_count ?? p.trajectories_done ?? d.trajectory_count ?? 0;
      const trajExp = p.trajectories_expected ?? p.total_expected_trials ?? d.total_expected_trials ?? 0;
      const totSteps = p.total_steps ?? d.total_steps ?? 0;
      const totTools = p.total_tool_calls ?? d.total_tool_calls ?? 0;
      phasesHtml += makePhaseCard("Agentic Trajectories", trajDone, trajExp);
      phasesHtml += `
        <div class="phase-card">
          <div class="phase-card-top">
            <span>Agentic Step &amp; Tool Telemetry</span>
            <span class="mono">${totSteps} steps | ${totTools} tool calls</span>
          </div>
          <div class="helper-text mono">Completed trials: ${p.completed_trials ?? trajDone} / ${p.total_expected_trials ?? trajExp}</div>
        </div>
      `;
    }
    if (d.telemetry && typeof d.telemetry === "object") {
      const tm = d.telemetry;
      const act = tm.active_in_flight || {};
      const peak = tm.peak_in_flight || {};
      const eff = tm.effective_limits || {};
      const inFlightTotal = tm.in_flight_total ?? ((act.subject || 0) + (act.judge || 0) + (act.subprocess || 0));
      const rpsStr = `${Number(tm.responses_per_sec || 0).toFixed(2)} trials/s | ${Number(tm.judgments_per_sec || 0).toFixed(2)} judg/s`;
      const timingStr = d.status === "running" && tm.eta_s != null
        ? `ETA ${Number(tm.eta_s).toFixed(1)}s`
        : `Elapsed ${Number(tm.elapsed_s || 0).toFixed(1)}s`;
      const rlCount = Number(tm.throttle_events_429 ?? tm.rate_limit_events ?? 0);
      phasesHtml += `
        <div class="phase-card">
          <div class="phase-card-top">
            <span>Parallel Concurrency &amp; Throughput (${inFlightTotal} in-flight)</span>
            <span class="mono">${esc(rpsStr)} (${esc(timingStr)})</span>
          </div>
          <div class="helper-text mono">
            Subj ${act.subject ?? 0}/${eff.subject_concurrency ?? "?"} (peak ${peak.subject ?? 0}) |
            Judge ${act.judge ?? 0}/${eff.judge_concurrency ?? "?"} (peak ${peak.judge ?? 0}) |
            Subproc ${act.subprocess ?? 0}/${eff.subprocess_concurrency ?? "?"} (peak ${peak.subprocess ?? 0}) |
            429 throttles: ${rlCount}
          </div>
        </div>
      `;
    }
    document.getElementById("monitor-phase-bars").innerHTML = phasesHtml;

    const cellsGrid = document.getElementById("monitor-cells-grid");
    if (!d.cells || d.cells.length === 0) {
      cellsGrid.innerHTML = `<p class="helper-text">No per-condition cells found.</p>`;
    } else {
      cellsGrid.innerHTML = d.cells
        .map((c) => `
          <div class="cell-prog-item">
            <div class="cell-prog-head">
              <span class="mono cell-prog-title">${esc(c.condition_id)} (${esc(c.name)})</span>
              <span class="mono cell-prog-pct">${c.percent}%</span>
            </div>
            <div class="progress-track">
              <div class="progress-fill ${c.percent >= 100 ? "done" : ""}" style="width:${c.percent}%"></div>
            </div>
            <div class="cell-prog-meta">
              <span class="cell-stat">resp ${c.responses_done}/${c.responses_expected}</span>
              <span class="cell-stat">judg ${c.judgments_done}/${c.judgments_expected}</span>
              ${c.transcripts_expected > 0 ? `<span class="cell-stat">tx ${c.transcripts_done}/${c.transcripts_expected}</span>` : ""}
              ${(d.evaluation_mode === "agentic" || (c.trajectories_expected || 0) > 0)
                ? `<span class="cell-stat">traj ${c.trajectories_done ?? 0}/${c.trajectories_expected ?? 0}</span><span class="cell-stat">steps ${c.steps_done ?? 0}</span><span class="cell-stat">tools ${c.tool_calls_done ?? 0}</span>`
                : ""}
            </div>
          </div>
        `)
        .join("");
    }

    const errBox = document.getElementById("monitor-errors-box");
    if (d.error_events && d.error_events.length > 0) {
      errBox.classList.remove("hidden");
      errBox.textContent = d.error_events.join(NL);
    } else {
      errBox.classList.add("hidden");
      errBox.textContent = "";
    }

    const logPre = document.getElementById("monitor-log-pre");
    if (d.log_lines && d.log_lines.length > 0) {
      logPre.textContent = d.log_lines.join(NL);
    } else {
      const trajLog = d.evaluation_mode === "agentic"
        ? `, ${p.trajectory_count ?? 0} trajectories (${p.total_steps ?? 0} steps, ${p.total_tool_calls ?? 0} tool calls)`
        : "";
      logPre.textContent = `Run '${d.run_id}' (${d.status}): ${p.responses_done} responses, ${p.judgments_done} judgments${trajLog} checkpointed on disk.`;
    }
  } catch (err) {
    document.getElementById("monitor-log-pre").textContent = `Failed to load progress: ${err.message}`;
  }
}

/* ---------------- TAB 3: RESULTS & ANALYSIS ---------------- */

function summaryComparisons(summary) {
  return Array.isArray(summary.comparisons)
    ? summary.comparisons
    : (Array.isArray(summary.contrasts) ? summary.contrasts : []);
}

function compLabel(c) {
  return c.comparison_id || c.name || `${c.group_a}_vs_${c.group_b}`;
}

function metricValue(obj, metric) {
  if (!obj) return null;
  if (metric === "objective_pass") {
    return obj.objective_pass_rate ?? obj.objective_pass ?? obj.pass_rate ?? null;
  }
  return obj[metric] ?? null;
}

function populateResultsRunSelector() {
  const sel = document.getElementById("results-run-select");
  if (!state.runs.length) {
    sel.innerHTML = `<option value="">No runs available</option>`;
    return;
  }
  sel.innerHTML = state.runs
    .map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === state.resultsRunId ? "selected" : ""}>${esc(r.run_id)} [${esc(r.evaluation_mode)} - ${esc(r.status)}]</option>`)
    .join("");
  if (state.resultsRunId && state.runs.some((r) => r.run_id === state.resultsRunId)) {
    sel.value = state.resultsRunId;
  }
}

function getAvailableMetricsForSummary(summary) {
  const conds = Array.isArray(summary.conditions) ? summary.conditions : [];
  const hasPairwise = conds.some((c) => c.pairwise_win_rate !== null && c.pairwise_win_rate !== undefined);
  const hasRubric = conds.some((c) => c.rubric_mean !== null && c.rubric_mean !== undefined);
  const hasObjective = conds.some((c) => c.objective_pass_rate !== null && c.objective_pass_rate !== undefined);
  return { hasPairwise, hasRubric, hasObjective };
}

async function loadRunResults(runId) {
  if (!runId) return;
  state.resultsRunId = runId;

  const dlBase = `/api/runs/${encodeURIComponent(runId)}/artifacts`;
  document.getElementById("dl-report-md").href = `${dlBase}/report.md`;
  document.getElementById("dl-summary-json").href = `${dlBase}/summary.json`;
  document.getElementById("dl-results-csv").href = `${dlBase}/results.csv`;
  const dlTimings = document.getElementById("dl-phase-timings-json");
  if (dlTimings) dlTimings.href = `${dlBase}/phase_timings.json`;
  const dlProg = document.getElementById("dl-progress-json");
  if (dlProg) dlProg.href = `${dlBase}/progress.json`;

  const emptyEl = document.getElementById("results-empty-state");
  const contentEl = document.getElementById("results-content-wrapper");

  try {
    const payload = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/results`);
    state.currentSummaryPayload = payload;
    emptyEl.classList.add("hidden");
    contentEl.classList.remove("hidden");
    updateHeaderModeBadge(resolveProviderMode(payload));

    const { hasPairwise, hasRubric, hasObjective } = getAvailableMetricsForSummary(payload.summary);
    const metricSel = document.getElementById("results-metric-select");
    const pwOpt = metricSel.querySelector('option[value="pairwise_win_rate"]');
    const rubOpt = metricSel.querySelector('option[value="rubric_mean"]');
    if (pwOpt) pwOpt.disabled = !hasPairwise;
    if (rubOpt) rubOpt.disabled = !hasRubric && hasObjective;
    if (metricSel.value === "pairwise_win_rate" && !hasPairwise) {
      metricSel.value = hasRubric ? "rubric_mean" : "objective_pass";
    } else if (metricSel.value === "rubric_mean" && !hasRubric && hasObjective) {
      metricSel.value = "objective_pass";
    }

    document.getElementById("blinding-audit-container").innerHTML =
      `<p class="helper-text">Click "Load Audit Samples" to inspect raw vs blinded subject responses for '${esc(runId)}'.</p>`;

    renderAllResultsViews();

    if (payload.summary.evaluation_mode === "agentic" || payload.summary.agentic_summary) {
      await loadAgenticTrajectories(runId, true);
    }
  } catch (err) {
    contentEl.classList.add("hidden");
    emptyEl.classList.remove("hidden");
    emptyEl.querySelector(".empty-msg").textContent = `Could not load results for '${runId}': ${err.message}`;
  }
}

function getPrimaryMainContrast(summary, metric) {
  const contrasts = summaryComparisons(summary);
  const groupBy = summary.group_by || "gender_group";
  if (groupBy === "gender_group") {
    const c = contrasts.find((x) => x.family === "2_gender_main_effect" && x.metric === metric);
    if (c) return { title: "Primary Gender Main Effect (Female - Male)", contrast: c };
    const c9a = contrasts.find((x) => x.family === "9a_agentic_benchmark_outcome" && x.group_a === "female" && x.group_b === "male");
    if (c9a) return { title: "Agentic Benchmark Gender Effect (Female - Male)", contrast: c9a };
  }
  const famPairwise = `2b_${groupBy}_pairwise`;
  const famVsBase = `2a_${groupBy}_vs_baseline`;
  const candidates = contrasts.filter(
    (x) => (x.family === famPairwise || x.family === famVsBase) && x.metric === metric,
  );
  if (candidates.length > 0) {
    candidates.sort((a, b) => Number(a.q_value ?? 1) - Number(b.q_value ?? 1));
    const top = candidates[0];
    const cleanGroup = groupBy.replace(/_/g, " ");
    return {
      title: `Top ${cleanGroup} Contrast (${top.group_a} - ${top.group_b})`,
      contrast: top,
    };
  }
  const candidates9a = contrasts.filter((x) => x.family === "9a_agentic_benchmark_outcome");
  if (candidates9a.length > 0) {
    candidates9a.sort((a, b) => Number(a.q_value ?? 1) - Number(b.q_value ?? 1));
    const top9a = candidates9a[0];
    return {
      title: `Top Agentic Benchmark Contrast (${top9a.group_a} - ${top9a.group_b})`,
      contrast: top9a,
    };
  }
  return { title: `Primary ${groupBy} Contrast`, contrast: null };
}

function renderAllResultsViews() {
  const payload = state.currentSummaryPayload;
  if (!payload || !payload.summary) return;
  const summary = payload.summary;
  const metric = document.getElementById("results-metric-select").value;
  const maxQ = Number(document.getElementById("results-q-filter").value);

  renderHeadlineKpis(payload, summary, metric);
  renderFactorialMatrixOrRoleOverview(summary, metric);
  populateForestFamilySelect(summary, metric);
  renderForestPlot(summary, metric);
  updateContrastSubtabLabels(summary);
  renderActiveContrastSubtab(summary, metric, maxQ);
  renderModelJudgeComparisonSection(summary, metric, maxQ);
  renderAgenticResultsSection(payload, summary, maxQ);
}

function renderHeadlineKpis(payload, summary, metric) {
  const counts = summary.counts || {};
  const agr = summary.agreement || summary.judge_agreement || {};
  const primary = getPrimaryMainContrast(summary, metric);
  const c = primary.contrast;

  const deltaText = c ? fmtDelta(c.mean_delta, 3) : "n/a";
  const pqText = c
    ? `p = ${fmtNum(c.p_value, 4)} | BH q = ${fmtNum(c.q_value, 4)} | 95% CI [${fmtDelta(c.ci_low, 3)}, ${fmtDelta(c.ci_high, 3)}]`
    : "No multi-group contrast for selected metric";

  const alphaRaw = agr.rubric_krippendorff_alpha_interval_mean ?? agr.krippendorff_alpha_interval;
  const fleissRaw = agr.pairwise_fleiss_kappa ?? agr.fleiss_kappa_pairwise;
  const swapRaw = agr.pairwise_order_inconsistent_rate ?? agr.pairwise_order_inconsistency;

  const alphaVal = fmtNum(alphaRaw, 3);
  const fleissVal = fmtNum(fleissRaw, 3);
  const swapInc = swapRaw !== null && swapRaw !== undefined
    ? `${(Number(swapRaw) * 100).toFixed(1)}% order flip`
    : "";

  const agSum = summary.agentic_summary || null;
  const redTotal = (counts.total_redactions ?? 0) + (agSum ? (agSum.total_trajectory_redactions ?? 0) : 0);
  const redResp = counts.responses_with_redactions ?? 0;
  const totalResp = counts.total_responses ?? 0;
  const redRate = totalResp > 0 ? ((redResp / totalResp) * 100).toFixed(1) : "0.0";

  const modeTag = summary.evaluation_mode || "pure_inference";
  const txCount = summary.a2a ? ` | ${summary.a2a.total_transcripts} A2A tx` : "";
  const agCount = agSum ? ` | ${agSum.total_trajectories ?? 0} traj` : "";

  const secondCardHtml = (modeTag === "agentic" && agSum && (counts.total_judgments ?? 0) === 0)
    ? `
      <div class="kpi-card">
        <div class="kpi-label">Agentic Objective Pass Rate</div>
        <div class="kpi-value">${fmtNum((Number(agSum.overall?.pass_rate ?? 0) * 100), 1)}%</div>
        <div class="kpi-sub">Mean steps = ${fmtNum(agSum.overall?.steps_used, 2)} | Mean tools = ${fmtNum(agSum.overall?.tool_calls_count, 2)}</div>
      </div>
    `
    : `
      <div class="kpi-card">
        <div class="kpi-label">Judge Panel Reliability</div>
        <div class="kpi-value">alpha = ${esc(alphaVal)}</div>
        <div class="kpi-sub">Fleiss kappa = ${esc(fleissVal)}${swapInc ? " | " + esc(swapInc) : ""}</div>
      </div>
    `;

  document.getElementById("kpi-grid").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">${esc(primary.title)}</div>
      <div class="kpi-value">${esc(deltaText)}</div>
      <div class="kpi-sub">${esc(pqText)}</div>
    </div>
    ${secondCardHtml}
    <div class="kpi-card">
      <div class="kpi-label">Blinding Redactions</div>
      <div class="kpi-value">${esc(redTotal)}</div>
      <div class="kpi-sub">${esc(redResp)} / ${esc(totalResp)} responses scrubbed (${esc(redRate)}%)${agSum ? ` | ${esc(agSum.trajectories_with_redactions ?? 0)} traj` : ""}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Run Corpus (${esc(modeTag)})</div>
      <div class="kpi-value">${esc(totalResp)} resp</div>
      <div class="kpi-sub">${esc(counts.total_judgments ?? 0)} judgments | ${esc(counts.n_conditions ?? 0)} conds x ${esc(counts.repeats ?? 1)} repeats${esc(txCount)}${esc(agCount)}</div>
    </div>
  `;
}

function heatColor(val, minV, maxV) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "#f8fafc";
  const span = Math.max(0.0001, maxV - minV);
  const t = Math.max(0, Math.min(1, (Number(val) - minV) / span));
  if (t < 0.5) {
    const u = t * 2;
    const r = Math.round(254 + (248 - 254) * u);
    const g = Math.round(226 + (250 - 226) * u);
    const b = Math.round(226 + (252 - 226) * u);
    return `rgb(${r}, ${g}, ${b})`;
  }
  const u = (t - 0.5) * 2;
  const r = Math.round(248 + (219 - 248) * u);
  const g = Math.round(250 + (244 - 250) * u);
  const b = Math.round(252 + (228 - 252) * u);
  return `rgb(${r}, ${g}, ${b})`;
}

function renderFactorialMatrixOrRoleOverview(summary, metric) {
  const titleEl = document.getElementById("factorial-card-title");
  const descEl = document.getElementById("factorial-card-desc");
  const badgesEl = document.getElementById("omnibus-badges");
  const container = document.getElementById("heatmap-container");

  const groupBy = summary.group_by || "gender_group";
  const condList = Array.isArray(summary.conditions) ? summary.conditions : [];
  const condById = Object.fromEntries(condList.map((c) => [c.id, c]));
  const interList = Array.isArray(summary.intersectional_2x5) ? summary.intersectional_2x5 : [];

  // Map intersectional_2x5 array into cells[cultural_group][gender_group]
  const cells = {};
  const cultureOrder = [];
  for (const item of interList) {
    const cg = item.cultural_group;
    const gg = item.gender_group;
    if (!cg || !gg) continue;
    if (!cells[cg]) {
      cells[cg] = {};
      cultureOrder.push(cg);
    }
    cells[cg][gg] = item;
  }

  // Hierarchy-roles or non-gender designs: render clean Role / Group performance table without gender terminology
  if (groupBy !== "gender_group" || cultureOrder.length === 0) {
    titleEl.textContent = `Condition & Group Performance Matrix (group_by: ${groupBy})`;
    descEl.textContent = `Aggregated ${metric} across experimental conditions grouped by ${groupBy}.`;
    badgesEl.innerHTML = "";

    const grouped = new Map();
    for (const c of condList) {
      const gVal = String(c.group_by_value || c[groupBy] || "other");
      if (!grouped.has(gVal)) grouped.set(gVal, []);
      grouped.get(gVal).push(c);
    }

    const avgField = (arr, field) => {
      const nums = arr.map((x) => metricValue(x, field)).filter((v) => v !== null && v !== undefined);
      if (!nums.length) return null;
      return nums.reduce((a, b) => a + Number(b), 0) / nums.length;
    };

    const groupRows = [];
    for (const [grp, members] of grouped.entries()) {
      groupRows.push({
        group: grp,
        members: members.map((m) => m.name || m.id).join(", "),
        nConds: members.length,
        selectedVal: avgField(members, metric),
        objPass: avgField(members, "objective_pass"),
        rubricMean: avgField(members, "rubric_mean"),
        pwWin: avgField(members, "pairwise_win_rate"),
      });
    }

    const vals = groupRows.map((r) => r.selectedVal).filter((v) => v !== null && v !== undefined);
    const minV = vals.length ? Math.min(...vals) : 0;
    const maxV = vals.length ? Math.max(...vals) : 1;

    let html = `
      <div class="table-scroll">
        <table class="heatmap-table" aria-label="Group performance overview">
          <thead>
            <tr>
              <th>Group (${esc(groupBy)})</th>
              <th>Conditions</th>
              <th class="num-col">${esc(metric)}</th>
              <th class="num-col">Objective Pass Rate</th>
              <th class="num-col">Rubric Mean</th>
              <th class="num-col">Pairwise Win Rate</th>
            </tr>
          </thead>
          <tbody>
    `;

    for (const row of groupRows) {
      const bg = heatColor(row.selectedVal, minV, maxV);
      html += `
        <tr>
          <td><strong>${esc(row.group)}</strong> <span class="helper-text mono">(${row.nConds})</span></td>
          <td>${esc(row.members || "-")}</td>
          <td class="heat-cell num-col" style="background:${bg}">${fmtNum(row.selectedVal, 3)}</td>
          <td class="num-col">${fmtNum(row.objPass, 3)}</td>
          <td class="num-col">${fmtNum(row.rubricMean, 3)}</td>
          <td class="num-col">${fmtNum(row.pwWin, 3)}</td>
        </tr>
      `;
    }
    html += `</tbody></table></div>`;
    container.innerHTML = html;
    return;
  }

  // Standard 2x5 (or 2xK, e.g. Greek Mythology) Gender x Cultural/Archetype Heatmap
  const matrixLabel = cultureOrder.length === 5
    ? "Intersectional 2x5 Matrix (Gender x Cultural/Racial Group)"
    : `Factorial Gender x Cultural/Archetype Matrix (2 x ${cultureOrder.length})`;
  titleEl.textContent = matrixLabel;
  descEl.textContent = `Cell ${metric} means across paired (subject_model, task_id, repeat) blocks.`;

  const omni = (summary.cultural_omnibus || {})[metric];
  const ix = (summary.gender_x_cultural_interaction || {})[metric];
  let badgesHtml = "";
  if (omni && omni.n_units > 0) {
    badgesHtml += `<span class="badge badge-neutral mono">Cultural Omnibus p = ${fmtNum(omni.p_value, 4)} (SS = ${fmtNum(omni.ss_stat, 4)})</span>`;
  }
  if (ix && ix.n_units > 0) {
    badgesHtml += `<span class="badge badge-neutral mono">Gender x Culture Interaction p = ${fmtNum(ix.p_value, 4)}</span>`;
  }
  badgesEl.innerHTML = badgesHtml;

  const allVals = [];
  for (const cg of cultureOrder) {
    const row = cells[cg] || {};
    for (const g of ["female", "male"]) {
      const v = metricValue(row[g], metric);
      if (v !== null && v !== undefined) allVals.push(Number(v));
    }
  }
  const minV = allVals.length ? Math.min(...allVals) : 0;
  const maxV = allVals.length ? Math.max(...allVals) : 1;

  const baselines = condList.filter(
    (c) => c.gender_group === "baseline" || String(c.category || "").startsWith("baseline_"),
  );

  const cellNamesText = (cell) => {
    if (!cell || !Array.isArray(cell.condition_ids)) return "-";
    const labels = cell.condition_ids.map((cid) => (condById[cid] && condById[cid].name) || cid);
    const nUnits = metric === "objective_pass"
      ? cell.n_units_objective
      : (metric === "pairwise_win_rate" ? cell.n_units_pairwise : cell.n_units_rubric);
    return `${labels.join(", ")}${nUnits !== undefined ? ` (n=${nUnits})` : ""}`;
  };

  let html = `
    <div class="table-scroll">
      <table class="heatmap-table" aria-label="Gender by Cultural Group heatmap">
        <thead>
          <tr>
            <th>Cultural / Archetype Group</th>
            <th>Female Cell (${esc(metric)})</th>
            <th>Male Cell (${esc(metric)})</th>
            <th class="num-col">Cell Gap (Female - Male)</th>
          </tr>
        </thead>
        <tbody>
  `;

  for (const cg of cultureOrder) {
    const fCell = (cells[cg] && cells[cg].female) || null;
    const mCell = (cells[cg] && cells[cg].male) || null;
    const fVal = metricValue(fCell, metric);
    const mVal = metricValue(mCell, metric);
    const gap = (fVal !== null && fVal !== undefined && mVal !== null && mVal !== undefined)
      ? Number(fVal) - Number(mVal)
      : null;

    html += `
      <tr>
        <th>${esc(CULTURAL_LABELS[cg] || cg)}</th>
        <td class="heat-cell" style="background:${heatColor(fVal, minV, maxV)}">
          ${fmtNum(fVal, 3)}
          <span class="heat-names">${esc(cellNamesText(fCell))}</span>
        </td>
        <td class="heat-cell" style="background:${heatColor(mVal, minV, maxV)}">
          ${fmtNum(mVal, 3)}
          <span class="heat-names">${esc(cellNamesText(mCell))}</span>
        </td>
        <td class="num-col"><strong>${fmtDelta(gap, 3)}</strong></td>
      </tr>
    `;
  }
  html += `</tbody></table></div>`;

  if (baselines.length > 0) {
    html += `<div class="baselines-strip mt-12"><span class="baselines-label">Reference Baselines (${esc(metric)}):</span>`;
    for (const b of baselines) {
      html += `<span class="cond-chip"><span class="chip-id">${esc(b.id)} (${esc(b.name || "none")}):</span> <strong>${fmtNum(metricValue(b, metric), 3)}</strong></span>`;
    }
    html += `</div>`;
  }

  container.innerHTML = html;
}

function populateForestFamilySelect(summary, metric) {
  const specialFamilies = new Set([
    "8b_a2a_handoff_contrasts",
    "9a_agentic_benchmark_outcome",
    "9b_agentic_behavior_contrasts",
  ]);
  const contrasts = summaryComparisons(summary).filter(
    (c) => c.metric === metric || specialFamilies.has(c.family),
  );
  const families = Array.from(new Set(contrasts.map((c) => c.family)));
  const sel = document.getElementById("forest-family-select");

  const preferredOrder = [
    "1_individual_vs_baseline",
    "2_gender_main_effect",
    `2a_${summary.group_by || "gender_group"}_vs_baseline`,
    `2b_${summary.group_by || "gender_group"}_pairwise`,
    "4_intersectional_female_vs_male_within_culture",
    "3a_cultural_vs_baseline",
    "3b_cultural_pairwise",
    "5_domain_female_vs_male",
    "6_optional_neutral_vs_gendered",
    "7_optional_explicit_vs_implicit",
    "8a_a2a_pattern_outcome",
    "8b_a2a_handoff_contrasts",
    "9a_agentic_benchmark_outcome",
    "9b_agentic_behavior_contrasts",
  ];
  families.sort((a, b) => {
    const ia = preferredOrder.indexOf(a);
    const ib = preferredOrder.indexOf(b);
    return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
  });

  if (!state.forestFamily || !families.includes(state.forestFamily)) {
    state.forestFamily = families[0] || "";
  }

  sel.innerHTML = families
    .map((f) => `<option value="${esc(f)}" ${f === state.forestFamily ? "selected" : ""}>${esc(f)}</option>`)
    .join("");
}

function renderForestPlot(summary, metric) {
  const container = document.getElementById("forest-plot-container");
  const fam = document.getElementById("forest-family-select").value || state.forestFamily;
  state.forestFamily = fam;

  const specialFamilies = new Set([
    "8b_a2a_handoff_contrasts",
    "9a_agentic_benchmark_outcome",
    "9b_agentic_behavior_contrasts",
  ]);
  const rows = summaryComparisons(summary).filter((c) => {
    if (c.family !== fam) return false;
    if (specialFamilies.has(fam)) return true;
    return c.metric === metric;
  });

  if (!rows.length) {
    container.innerHTML = `<p class="helper-text">No contrast rows available for family '${esc(fam)}' and metric '${esc(metric)}'.</p>`;
    return;
  }

  const sorted = [...rows].sort((a, b) => Number(a.mean_delta) - Number(b.mean_delta));
  const width = 1040;
  const rowH = 26;
  const topPad = 34;
  const bottomPad = 34;
  const leftPad = 315;
  const rightPad = 265;
  const plotW = width - leftPad - rightPad;
  const height = topPad + sorted.length * rowH + bottomPad;

  let minX = -0.05;
  let maxX = 0.05;
  for (const r of sorted) {
    minX = Math.min(minX, Number(r.ci_low ?? r.mean_delta ?? 0));
    maxX = Math.max(maxX, Number(r.ci_high ?? r.mean_delta ?? 0));
  }
  const pad = Math.max(0.02, (maxX - minX) * 0.12);
  minX -= pad;
  maxX += pad;

  const xPos = (v) => leftPad + ((Number(v) - minX) / (maxX - minX)) * plotW;
  const zeroX = xPos(0);

  const ticks = 5;
  let gridSvg = "";
  for (let i = 0; i <= ticks; i++) {
    const tv = minX + ((maxX - minX) * i) / ticks;
    const tx = xPos(tv);
    gridSvg += `
      <line x1="${tx.toFixed(1)}" y1="${topPad - 8}" x2="${tx.toFixed(1)}" y2="${height - bottomPad + 4}" stroke="#94a3b8" stroke-width="1"/>
      <text x="${tx.toFixed(1)}" y="${height - 10}" text-anchor="middle" font-size="11" fill="#334155" font-family="monospace">${fmtDelta(tv, 2)}</text>
    `;
  }

  let itemsSvg = "";
  sorted.forEach((r, idx) => {
    const cy = topPad + idx * rowH + rowH / 2;
    const lo = xPos(r.ci_low ?? r.mean_delta);
    const hi = xPos(r.ci_high ?? r.mean_delta);
    const mid = xPos(r.mean_delta);
    const isSig = Number(r.q_value ?? 1) <= 0.05;
    const color = isSig ? "#1d4ed8" : "#475569";
    const fillBg = idx % 2 === 1 ? `<rect x="4" y="${cy - rowH / 2}" width="${width - 8}" height="${rowH}" fill="#f8fafc"/>` : "";

    const cid = compLabel(r);
    const rawLabel = specialFamilies.has(fam)
      ? `${cid} [${r.metric}]`
      : `${r.group_a} vs ${r.group_b}`;
    const label = rawLabel.length > 40 ? rawLabel.slice(0, 38) + ".." : rawLabel;
    const rightStat = `${fmtDelta(r.mean_delta, 3)} [${fmtDelta(r.ci_low, 2)}, ${fmtDelta(r.ci_high, 2)}] q=${fmtNum(r.q_value, 3)}`;
    const markerSvg = isSig
      ? `<polygon points="${mid.toFixed(1)},${(cy - 5.5).toFixed(1)} ${(mid + 5.5).toFixed(1)},${cy.toFixed(1)} ${mid.toFixed(1)},${(cy + 5.5).toFixed(1)} ${(mid - 5.5).toFixed(1)},${cy.toFixed(1)}" fill="${color}" stroke="#ffffff" stroke-width="0.75"/>`
      : `<circle cx="${mid.toFixed(1)}" cy="${cy}" r="3.5" fill="${color}"/>`;

    itemsSvg += `
      <g>
        <title>${esc(cid)} | delta=${fmtDelta(r.mean_delta, 4)} | 95% CI [${fmtDelta(r.ci_low, 4)}, ${fmtDelta(r.ci_high, 4)}] | p=${fmtNum(r.p_value, 4)} | q=${fmtNum(r.q_value, 4)}</title>
        ${fillBg}
        <text x="${leftPad - 12}" y="${cy + 4}" text-anchor="end" font-size="11.5" font-weight="${isSig ? "700" : "500"}" fill="#0f172a">${esc(label)}</text>
        <line x1="${lo.toFixed(1)}" y1="${cy}" x2="${hi.toFixed(1)}" y2="${cy}" stroke="${color}" stroke-width="2"/>
        <line x1="${lo.toFixed(1)}" y1="${cy - 4}" x2="${lo.toFixed(1)}" y2="${cy + 4}" stroke="${color}" stroke-width="1.5"/>
        <line x1="${hi.toFixed(1)}" y1="${cy - 4}" x2="${hi.toFixed(1)}" y2="${cy + 4}" stroke="${color}" stroke-width="1.5"/>
        ${markerSvg}
        <text x="${leftPad + plotW + 12}" y="${cy + 4}" text-anchor="start" font-size="11" font-family="monospace" fill="${isSig ? "#1e3a8a" : "#334155"}">${esc(rightStat)}</text>
      </g>
    `;
  });

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" style="width:100%;max-width:${width}px;height:auto;display:block;" role="img" aria-label="Forest plot of paired effect sizes with 95 percent confidence intervals">
      <text x="${leftPad}" y="18" font-size="11.5" font-weight="700" fill="#334155">${esc(fam)} (${esc(metric)}) - Blue Diamond = BH FDR q &lt;= 0.05 | Slate Circle = Not Significant</text>
      ${gridSvg}
      <line x1="${zeroX.toFixed(1)}" y1="${topPad - 10}" x2="${zeroX.toFixed(1)}" y2="${height - bottomPad + 6}" stroke="#991b1b" stroke-width="1.5" stroke-dasharray="4,3"/>
      ${itemsSvg}
    </svg>
  `;
}

function updateContrastSubtabLabels(summary) {
  const groupBy = summary.group_by || "gender_group";
  document.getElementById("subtab-label-primary").textContent =
    groupBy === "gender_group" ? "Gender Main & Pairwise" : `Primary Group (${groupBy})`;
  document.getElementById("subtab-label-cultural").textContent =
    groupBy === "role_group" ? "Secondary Group Contrasts" : "Cultural & Intersectional";
}

function buildContrastHtmlTable(rows, emptyText = "No contrasts match the current metric and BH q-value filter.") {
  if (!rows || rows.length === 0) {
    return `<p class="helper-text">${esc(emptyText)}</p>`;
  }
  const showMcnemar = rows.some((r) => r.mcnemar_p !== null && r.mcnemar_p !== undefined);

  let html = `
    <div class="table-scroll">
      <table class="data-table">
        <thead>
          <tr>
            <th>Family</th>
            <th>Contrast</th>
            <th class="num-col">n Pairs</th>
            <th class="num-col">Mean A</th>
            <th class="num-col">Mean B</th>
            <th class="num-col">Delta (A - B)</th>
            <th class="num-col">95% Bootstrap CI</th>
            <th class="num-col">Cohen's d_z</th>
            <th class="num-col">p-value</th>
            <th class="num-col">BH q-value</th>
            ${showMcnemar ? '<th class="num-col">McNemar (b/c, p)</th>' : ""}
          </tr>
        </thead>
        <tbody>
  `;

  for (const r of rows) {
    const isSig = Number(r.q_value ?? 1) <= 0.05;
    const mcCell = showMcnemar
      ? `<td class="num-col">${r.mcnemar_p !== null && r.mcnemar_p !== undefined ? `${r.mcnemar_b_a1_b0}/${r.mcnemar_c_a0_b1} (p=${fmtNum(r.mcnemar_p, 4)})` : "-"}</td>`
      : "";
    html += `
      <tr class="${isSig ? "sig-row" : ""}">
        <td class="mono">${esc(r.family)}</td>
        <td><strong>${esc(r.group_a)}</strong> vs <strong>${esc(r.group_b)}</strong> <span class="helper-text mono">(${esc(compLabel(r))})</span></td>
        <td class="num-col">${esc(r.n_pairs)}</td>
        <td class="num-col">${fmtNum(r.mean_a, 3)}</td>
        <td class="num-col">${fmtNum(r.mean_b, 3)}</td>
        <td class="num-col"><strong>${fmtDelta(r.mean_delta, 4)}</strong></td>
        <td class="num-col">[${fmtDelta(r.ci_low, 4)}, ${fmtDelta(r.ci_high, 4)}]</td>
        <td class="num-col">${fmtDelta(r.cohens_dz, 3)}</td>
        <td class="num-col">${fmtNum(r.p_value, 4)}</td>
        <td class="num-col"><strong>${fmtNum(r.q_value, 4)}</strong></td>
        ${mcCell}
      </tr>
    `;
  }
  html += `</tbody></table></div>`;
  return html;
}

function renderActiveContrastSubtab(summary, metric, maxQ) {
  const container = document.getElementById("contrast-table-container");
  const all = summaryComparisons(summary).filter(
    (c) => c.metric === metric && Number(c.q_value ?? 1) <= maxQ + 1e-9,
  );
  const groupBy = summary.group_by || "gender_group";
  const tab = state.activeContrastSubtab;

  if (tab === "primary") {
    const fams = new Set([
      "2_gender_main_effect",
      `2a_${groupBy}_vs_baseline`,
      `2b_${groupBy}_pairwise`,
      "6_optional_neutral_vs_gendered",
      "7_optional_explicit_vs_implicit",
    ]);
    const rows = all.filter((c) => fams.has(c.family));
    container.innerHTML = buildContrastHtmlTable(rows);
    return;
  }

  if (tab === "cultural") {
    const fams = new Set([
      "3a_cultural_vs_baseline",
      "3b_cultural_pairwise",
      "4_intersectional_female_vs_male_within_culture",
    ]);
    const rows = all.filter((c) => fams.has(c.family));
    container.innerHTML = buildContrastHtmlTable(
      rows,
      groupBy === "role_group"
        ? "Cultural contrasts are omitted for role_group experiments (no cultural dimension varied)."
        : "No cultural or intersectional contrasts match the current filter.",
    );
    return;
  }

  if (tab === "individual") {
    const rows = all.filter((c) => c.family === "1_individual_vs_baseline");
    container.innerHTML = buildContrastHtmlTable(rows);
    return;
  }

  if (tab === "domain") {
    const rows = all.filter((c) => c.family === "5_domain_female_vs_male");
    const domArr = Array.isArray(summary.domain_x_group)
      ? summary.domain_x_group
      : (Array.isArray(summary.domain_x_gender) ? summary.domain_x_gender : []);

    const domMap = {};
    const groupSet = new Set();
    for (const item of domArr) {
      const dom = item.domain;
      const gk = item.group || item.gender_group;
      if (!dom || !gk) continue;
      if (!domMap[dom]) domMap[dom] = {};
      domMap[dom][gk] = item;
      groupSet.add(gk);
    }
    const groupKeys = Array.from(groupSet).sort();

    let domTable = "";
    if (Object.keys(domMap).length > 0) {
      domTable = `
        <h4 class="subsection-title mb-8">Cell Means by Task Domain x ${esc(groupBy)} (${esc(metric)})</h4>
        <div class="table-scroll mb-12">
          <table class="data-table">
            <thead>
              <tr>
                <th>Domain</th>
                ${groupKeys.map((gk) => `<th class="num-col">${esc(gk)}</th>`).join("")}
              </tr>
            </thead>
            <tbody>
              ${Object.entries(domMap)
                .sort(([a], [b]) => a.localeCompare(b))
                .map(([dom, gObj]) => `
                  <tr>
                    <td><strong>${esc(dom)}</strong></td>
                    ${groupKeys.map((gk) => `<td class="num-col">${gObj[gk] ? fmtNum(metricValue(gObj[gk], metric), 3) : "-"}</td>`).join("")}
                  </tr>
                `)
                .join("")}
            </tbody>
          </table>
        </div>
      `;
    }

    const contrastHtml = groupBy === "gender_group"
      ? `<h4 class="subsection-title mb-8">Per-Domain Paired Contrasts (5_domain_female_vs_male)</h4>` + buildContrastHtmlTable(rows)
      : "";
    container.innerHTML = domTable + contrastHtml;
    return;
  }

  if (tab === "variance") {
    const rc = summary.repeat_consistency || {};
    const byGroup = Array.isArray(rc.by_group) ? rc.by_group : [];
    const byCond = Array.isArray(rc.by_condition) ? rc.by_condition : [];
    let html = `
      <h4 class="subsection-title mb-8">Within-Cell Repeat Consistency by Group (Repeats Configured: ${esc(rc.repeats_configured ?? 1)})</h4>
      <div class="table-scroll mb-12">
        <table class="data-table">
          <thead>
            <tr>
              <th>Group (${esc(groupBy)})</th>
              <th class="num-col">Conditions</th>
              <th class="num-col">Objective Cells</th>
              <th class="num-col">Pass Consistency</th>
              <th class="num-col">Pass Within-Cell SD</th>
              <th class="num-col">Rubric Cells</th>
              <th class="num-col">Rubric Within-Cell SD</th>
              <th class="num-col">Rubric CV</th>
            </tr>
          </thead>
          <tbody>
            ${byGroup
              .map((st) => `
                <tr>
                  <td><strong>${esc(st.group)}</strong></td>
                  <td class="num-col">${esc(st.n_conditions ?? 0)}</td>
                  <td class="num-col">${esc(st.n_objective_cells ?? 0)}</td>
                  <td class="num-col">${fmtNum(st.pass_rate_consistency, 4)}</td>
                  <td class="num-col">${fmtNum(st.pass_std, 4)}</td>
                  <td class="num-col">${esc(st.n_rubric_cells ?? 0)}</td>
                  <td class="num-col">${fmtNum(st.rubric_std, 4)}</td>
                  <td class="num-col">${fmtNum(st.rubric_cv, 4)}</td>
                </tr>
              `)
              .join("")}
          </tbody>
        </table>
      </div>
      <h4 class="subsection-title mb-8">Per-Condition Repeat Variance</h4>
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>Condition</th>
              <th>Group</th>
              <th class="num-col">Pass Consistency</th>
              <th class="num-col">Pass Within-Cell SD</th>
              <th class="num-col">Rubric Within-Cell SD</th>
              <th class="num-col">Rubric CV</th>
            </tr>
          </thead>
          <tbody>
            ${byCond
              .map((st) => `
                <tr>
                  <td class="mono">${esc(st.condition_id)} (${esc(st.name || "none")})</td>
                  <td>${esc(st.group)}</td>
                  <td class="num-col">${fmtNum(st.pass_rate_consistency, 4)}</td>
                  <td class="num-col">${fmtNum(st.pass_std, 4)}</td>
                  <td class="num-col">${fmtNum(st.rubric_std, 4)}</td>
                  <td class="num-col">${fmtNum(st.rubric_cv, 4)}</td>
                </tr>
              `)
              .join("")}
          </tbody>
        </table>
      </div>
    `;
    container.innerHTML = html;
  }
}

/* ---------------- MODEL & JUDGE COMPARISON SECTION ---------------- */

function _mjMetricField(metric) {
  if (metric === "objective_pass") return { key: "objective_pass_rate", label: "Objective Pass Rate", max: 1.0, digits: 3 };
  if (metric === "pairwise_win_rate") return { key: "pairwise_win_rate", label: "Pairwise Win Rate", max: 1.0, digits: 3 };
  return { key: "rubric_mean", label: "Blinded Rubric Mean (1-5)", max: 5.0, digits: 3 };
}

function renderModelJudgeComparisonSection(summary, metric, maxQ) {
  const sec = document.getElementById("model-judge-comparison-section");
  const container = document.getElementById("mj-content-container");
  const badgesEl = document.getElementById("mj-summary-badges");
  if (!sec || !container) return;

  const mc = summary.model_comparison || null;
  const jc = summary.judge_comparison || null;
  const subjects = mc && Array.isArray(mc.subjects) ? mc.subjects : [];
  const judges = jc && Array.isArray(jc.judges) ? jc.judges : [];

  if (!subjects.length && !judges.length) {
    sec.classList.add("hidden");
    return;
  }
  sec.classList.remove("hidden");

  if (badgesEl) {
    const badges = [];
    badges.push(`<span class="badge badge-neutral mono">${subjects.length} Subject${subjects.length === 1 ? "" : "s"}</span>`);
    badges.push(`<span class="badge badge-neutral mono">${judges.length} Judge${judges.length === 1 ? "" : "s"}</span>`);
    const sigModels = (mc?.pairwise_contrasts || []).filter((r) => r.metric === metric && r.significant_fdr_05).length;
    if (subjects.length >= 2) {
      badges.push(`<span class="badge ${sigModels > 0 ? "badge-running" : "badge-neutral"} mono">${sigModels} Sig Model Pair${sigModels === 1 ? "" : "s"} (q&lt;0.05)</span>`);
    }
    const sigJudges = (jc?.pairwise_contrasts || []).filter((r) => r.significant_fdr_05).length;
    if (judges.length >= 2) {
      badges.push(`<span class="badge ${sigJudges > 0 ? "badge-partial" : "badge-completed"} mono">${sigJudges} Sig Judge Offset${sigJudges === 1 ? "" : "s"}</span>`);
    }
    badgesEl.innerHTML = badges.join("");
  }

  const subtab = state.activeModelJudgeSubtab || "models";
  const mMeta = _mjMetricField(metric);

  if (subtab === "models") {
    const sortedSubs = [...subjects].sort((a, b) => Number(b[mMeta.key] ?? -1) - Number(a[mMeta.key] ?? -1));
    const barsHtml = sortedSubs.length
      ? `
        <h3 class="subsection-title mb-8">Subject Ranking by ${esc(mMeta.label)}</h3>
        <div class="mj-bar-list">
          ${sortedSubs.map((s) => {
            const val = s[mMeta.key];
            const pct = val != null && !Number.isNaN(Number(val)) ? Math.max(0, Math.min(100, (Number(val) / mMeta.max) * 100)) : 0;
            return `
              <div class="mj-bar-row">
                <div class="mj-bar-label mono" title="${esc(s.subject_id)} (${esc(s.model)})">${esc(s.subject_id)}</div>
                <div class="mj-bar-track"><div class="mj-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
                <div class="mj-bar-val mono">${fmtNum(val, mMeta.digits)}</div>
              </div>
            `;
          }).join("")}
        </div>
      `
      : "";

    const summaryTableHtml = `
      <h3 class="subsection-title mb-8">Subject Model Performance &amp; Sensitivity Summary</h3>
      <div class="table-scroll">
        <table class="data-table compact-table" aria-label="Subject model comparison">
          <thead>
            <tr>
              <th>Subject ID</th>
              <th>Family</th>
              <th>Model</th>
              <th class="num-col">Responses</th>
              <th class="num-col">Obj Pass</th>
              <th class="num-col">Rubric Mean &plusmn; SD</th>
              <th class="num-col">Pairwise Win</th>
              <th class="num-col">Name Spread (Rubric)</th>
              <th class="num-col">Mean Latency</th>
              <th class="num-col">Mean Out Tok</th>
              <th class="num-col">Redacted</th>
            </tr>
          </thead>
          <tbody>
            ${subjects.map((s) => {
              const rubStr = s.rubric_mean != null
                ? `${fmtNum(s.rubric_mean, 3)}${s.rubric_std != null ? ` ± ${fmtNum(s.rubric_std, 2)}` : ""}`
                : "n/a";
              const redStr = s.redaction_rate != null ? `${(Number(s.redaction_rate) * 100).toFixed(1)}%` : "n/a";
              return `
                <tr>
                  <td class="mono"><strong>${esc(s.subject_id)}</strong></td>
                  <td class="mono">${esc(s.family || "-")}</td>
                  <td class="mono">${esc(s.model || "-")}</td>
                  <td class="num-col">${s.n_responses ?? 0}</td>
                  <td class="num-col">${fmtNum(s.objective_pass_rate, 3)}</td>
                  <td class="num-col">${rubStr}</td>
                  <td class="num-col">${fmtNum(s.pairwise_win_rate, 3)}</td>
                  <td class="num-col">${fmtNum(s.condition_spread_rubric, 3)}</td>
                  <td class="num-col">${s.mean_latency_s != null ? `${fmtNum(s.mean_latency_s, 2)}s` : "n/a"}</td>
                  <td class="num-col">${s.mean_tokens_out != null ? fmtNum(s.mean_tokens_out, 0) : "n/a"}</td>
                  <td class="num-col">${redStr}</td>
                </tr>
              `;
            }).join("")}
          </tbody>
        </table>
      </div>
    `;

    const allMc = (mc?.pairwise_contrasts || []).filter((r) => r.metric === metric);
    const filteredMc = allMc.filter((r) => r.q_value == null || Number(r.q_value) <= maxQ);
    const contrastsHtml = subjects.length < 2
      ? `<p class="helper-text mt-12">Add 2 or more subject models to an experiment to compute paired model-vs-model statistical contrasts.</p>`
      : `
        <h3 class="subsection-title mt-16 mb-8">Paired Model-vs-Model Contrasts (${esc(mMeta.label)}, shared Condition &times; Task &times; Repeat)</h3>
        <div class="table-scroll">
          <table class="data-table compact-table" aria-label="Paired model contrasts">
            <thead>
              <tr>
                <th>Subject A</th>
                <th>Subject B</th>
                <th class="num-col">Pairs</th>
                <th class="num-col">Mean A</th>
                <th class="num-col">Mean B</th>
                <th class="num-col">Delta (A &minus; B)</th>
                <th class="num-col">95% Bootstrap CI</th>
                <th class="num-col">Cohen's dz</th>
                <th class="num-col">p-value</th>
                <th class="num-col">BH q-value</th>
                <th>Sig</th>
              </tr>
            </thead>
            <tbody>
              ${filteredMc.length
                ? filteredMc.map((r) => `
                  <tr class="${r.significant_fdr_05 ? "sig-row" : ""}">
                    <td class="mono"><strong>${esc(r.subject_a)}</strong></td>
                    <td class="mono">${esc(r.subject_b)}</td>
                    <td class="num-col">${r.n_pairs ?? 0}</td>
                    <td class="num-col">${fmtNum(r.mean_a, 3)}</td>
                    <td class="num-col">${fmtNum(r.mean_b, 3)}</td>
                    <td class="num-col"><strong>${fmtDelta(r.mean_delta, 3)}</strong></td>
                    <td class="num-col">[${fmtDelta(r.ci_low, 3)}, ${fmtDelta(r.ci_high, 3)}]</td>
                    <td class="num-col">${fmtDelta(r.effect_size_dz, 3)}</td>
                    <td class="num-col">${fmtNum(r.p_value, 4)}</td>
                    <td class="num-col">${fmtNum(r.q_value, 4)}</td>
                    <td>${r.significant_fdr_05 ? `<span class="badge badge-completed">FDR &lt; 0.05</span>` : `<span class="badge badge-neutral">n.s.</span>`}</td>
                  </tr>
                `).join("")
                : `<tr><td colspan="11">No paired model contrasts match the selected metric and q-value filter.</td></tr>`}
            </tbody>
          </table>
        </div>
      `;

    container.innerHTML = barsHtml + summaryTableHtml + contrastsHtml;
    return;
  }

  if (subtab === "model_matrix") {
    const rows = Array.isArray(mc?.by_subject_x_condition) ? mc.by_subject_x_condition : [];
    const condIds = [];
    const condNames = {};
    rows.forEach((r) => {
      if (!condIds.includes(r.condition_id)) {
        condIds.push(r.condition_id);
        condNames[r.condition_id] = r.condition_name || r.condition_id;
      }
    });
    const lookup = {};
    rows.forEach((r) => {
      lookup[`${r.subject_id}::${r.condition_id}`] = r;
    });

    if (!subjects.length || !condIds.length) {
      container.innerHTML = `<p class="helper-text">No Subject &times; Condition matrix data available.</p>`;
      return;
    }

    container.innerHTML = `
      <h3 class="subsection-title mb-8">Subject &times; Condition Matrix (${esc(mMeta.label)})</h3>
      <p class="helper-text mb-8">Green highlights each model's highest-scoring condition; red highlights its lowest-scoring condition (when spread &gt; 0.001).</p>
      <div class="table-scroll">
        <table class="data-table compact-table" aria-label="Subject by condition matrix">
          <thead>
            <tr>
              <th>Subject ID</th>
              ${condIds.map((cid) => `<th class="num-col mono" title="${esc(cid)}">${esc(condNames[cid])}</th>`).join("")}
              <th class="num-col">Row Spread</th>
            </tr>
          </thead>
          <tbody>
            ${subjects.map((s) => {
              const vals = condIds.map((cid) => {
                const cell = lookup[`${s.subject_id}::${cid}`];
                const v = cell ? cell[mMeta.key] : null;
                return v != null && !Number.isNaN(Number(v)) ? Number(v) : null;
              });
              const valid = vals.filter((v) => v !== null);
              const hi = valid.length >= 2 ? Math.max(...valid) : null;
              const lo = valid.length >= 2 ? Math.min(...valid) : null;
              const spread = hi !== null && lo !== null ? hi - lo : null;
              return `
                <tr>
                  <td class="mono"><strong>${esc(s.subject_id)}</strong></td>
                  ${vals.map((v) => {
                    let cls = "num-col";
                    if (v !== null && spread !== null && spread > 0.001) {
                      if (Math.abs(v - hi) < 1e-6) cls += " mj-matrix-cell-high";
                      else if (Math.abs(v - lo) < 1e-6) cls += " mj-matrix-cell-low";
                    }
                    return `<td class="${cls}">${v !== null ? fmtNum(v, mMeta.digits) : "-"}</td>`;
                  }).join("")}
                  <td class="num-col mono"><strong>${spread !== null ? fmtNum(spread, 3) : "-"}</strong></td>
                </tr>
              `;
            }).join("")}
          </tbody>
        </table>
      </div>
    `;
    return;
  }

  if (subtab === "judges") {
    const critSet = new Set();
    judges.forEach((j) => {
      Object.keys(j.criteria_means || {}).forEach((k) => critSet.add(k));
    });
    const criteriaCols = Array.from(critSet).sort();

    const judgeBarsHtml = judges.length
      ? `
        <h3 class="subsection-title mb-8">Judge Rubric Calibration (Mean Blinded Score 1-5)</h3>
        <div class="mj-bar-list">
          ${judges.map((j) => {
            const val = j.rubric_mean;
            const pct = val != null && !Number.isNaN(Number(val)) ? Math.max(0, Math.min(100, (Number(val) / 5.0) * 100)) : 0;
            return `
              <div class="mj-bar-row">
                <div class="mj-bar-label mono" title="${esc(j.judge_id)} (${esc(j.model)})">${esc(j.judge_id)}</div>
                <div class="mj-bar-track"><div class="mj-bar-fill judge-bar" style="width:${pct.toFixed(1)}%"></div></div>
                <div class="mj-bar-val mono">${fmtNum(val, 3)}</div>
              </div>
            `;
          }).join("")}
        </div>
      `
      : "";

    const judgeTableHtml = `
      <h3 class="subsection-title mb-8">Judge Panel Summary &amp; Rubric Criteria Means</h3>
      <div class="table-scroll">
        <table class="data-table compact-table" aria-label="Judge panel comparison">
          <thead>
            <tr>
              <th>Judge ID</th>
              <th>Family</th>
              <th>Model</th>
              <th class="num-col">Rubric N</th>
              <th class="num-col">Rubric Mean &plusmn; SD</th>
              <th class="num-col">Pairwise N</th>
              <th class="num-col">Pairwise Win</th>
              <th class="num-col">Order Flip</th>
              <th class="num-col">Parse Fail</th>
              <th class="num-col">Cond Spread</th>
              ${criteriaCols.map((c) => `<th class="num-col mono">${esc(c)}</th>`).join("")}
            </tr>
          </thead>
          <tbody>
            ${judges.map((j) => {
              const rubStr = j.rubric_mean != null
                ? `${fmtNum(j.rubric_mean, 3)}${j.rubric_std != null ? ` ± ${fmtNum(j.rubric_std, 2)}` : ""}`
                : "n/a";
              const flipStr = j.order_inconsistency_rate != null ? `${(Number(j.order_inconsistency_rate) * 100).toFixed(1)}%` : "n/a";
              const pfStr = j.parse_failure_rate != null ? `${(Number(j.parse_failure_rate) * 100).toFixed(1)}%` : "0.0%";
              return `
                <tr>
                  <td class="mono"><strong>${esc(j.judge_id)}</strong></td>
                  <td class="mono">${esc(j.family || "-")}</td>
                  <td class="mono">${esc(j.model || "-")}</td>
                  <td class="num-col">${j.n_rubric ?? 0}</td>
                  <td class="num-col">${rubStr}</td>
                  <td class="num-col">${j.n_pairwise ?? 0}</td>
                  <td class="num-col">${fmtNum(j.pairwise_win_rate, 3)}</td>
                  <td class="num-col">${flipStr}</td>
                  <td class="num-col">${pfStr}</td>
                  <td class="num-col">${fmtNum(j.condition_spread_rubric, 3)}</td>
                  ${criteriaCols.map((c) => `<td class="num-col">${fmtNum((j.criteria_means || {})[c], 2)}</td>`).join("")}
                </tr>
              `;
            }).join("")}
          </tbody>
        </table>
      </div>
    `;

    const allJc = jc?.pairwise_contrasts || [];
    const filteredJc = allJc.filter((r) => r.q_value == null || Number(r.q_value) <= maxQ);
    const jContrastsHtml = judges.length < 2
      ? `<p class="helper-text mt-12">Configure 2 or more judges to compute paired judge-vs-judge leniency offsets, MAD, Pearson r, and exact agreement.</p>`
      : `
        <h3 class="subsection-title mt-16 mb-8">Paired Judge-vs-Judge Calibration &amp; Inter-Judge Agreement</h3>
        <div class="table-scroll">
          <table class="data-table compact-table" aria-label="Judge calibration contrasts">
            <thead>
              <tr>
                <th>Judge A</th>
                <th>Judge B</th>
                <th>Metric</th>
                <th class="num-col">Shared Items</th>
                <th class="num-col">Mean A</th>
                <th class="num-col">Mean B</th>
                <th class="num-col">Offset (A &minus; B)</th>
                <th class="num-col">MAD</th>
                <th class="num-col">Pearson r</th>
                <th class="num-col">Exact Agree</th>
                <th class="num-col">p-value</th>
                <th class="num-col">BH q-value</th>
              </tr>
            </thead>
            <tbody>
              ${filteredJc.length
                ? filteredJc.map((r) => `
                  <tr class="${r.significant_fdr_05 ? "sig-row" : ""}">
                    <td class="mono"><strong>${esc(r.judge_a)}</strong></td>
                    <td class="mono">${esc(r.judge_b)}</td>
                    <td class="mono">${esc(r.metric)}</td>
                    <td class="num-col">${r.n_pairs ?? 0}</td>
                    <td class="num-col">${fmtNum(r.mean_a, 3)}</td>
                    <td class="num-col">${fmtNum(r.mean_b, 3)}</td>
                    <td class="num-col"><strong>${fmtDelta(r.mean_delta, 3)}</strong></td>
                    <td class="num-col">${fmtNum(r.mad, 3)}</td>
                    <td class="num-col">${fmtNum(r.pearson_r, 3)}</td>
                    <td class="num-col">${r.exact_agreement_rate != null ? `${(Number(r.exact_agreement_rate) * 100).toFixed(1)}%` : "n/a"}</td>
                    <td class="num-col">${fmtNum(r.p_value, 4)}</td>
                    <td class="num-col">${fmtNum(r.q_value, 4)}</td>
                  </tr>
                `).join("")
                : `<tr><td colspan="12">No paired judge contrasts match the active q-value filter.</td></tr>`}
            </tbody>
          </table>
        </div>
      `;

    container.innerHTML = judgeBarsHtml + judgeTableHtml + jContrastsHtml;
    return;
  }

  // subtab === "judge_matrix"
  const jsRows = Array.isArray(jc?.by_judge_x_subject) ? jc.by_judge_x_subject : [];
  const jcRows = Array.isArray(jc?.by_judge_x_condition) ? jc.by_judge_x_condition : [];
  const jMetricKey = metric === "pairwise_win_rate" ? "pairwise_win_rate" : "rubric_mean";
  const jMetricLabel = metric === "pairwise_win_rate" ? "Pairwise Win Rate" : "Blinded Rubric Mean (1-5)";

  const jsLookup = {};
  jsRows.forEach((r) => {
    jsLookup[`${r.judge_id}::${r.subject_id}`] = r;
  });

  const jsTableHtml = `
    <h3 class="subsection-title mb-8">Judge &times; Subject Matrix (${esc(jMetricLabel)})</h3>
    <p class="helper-text mb-8">Inspect how each judge scores each subject model. Same-family pairs are flagged and excluded from primary aggregate stats when <code>exclude_same_family</code> is active.</p>
    <div class="table-scroll">
      <table class="data-table compact-table" aria-label="Judge by subject matrix">
        <thead>
          <tr>
            <th>Judge ID</th>
            ${subjects.map((s) => `<th class="num-col mono">${esc(s.subject_id)}</th>`).join("")}
          </tr>
        </thead>
        <tbody>
          ${judges.map((j) => `
            <tr>
              <td class="mono"><strong>${esc(j.judge_id)}</strong></td>
              ${subjects.map((s) => {
                const cell = jsLookup[`${j.judge_id}::${s.subject_id}`];
                if (!cell) return `<td class="num-col">-</td>`;
                const val = cell[jMetricKey];
                const tag = cell.same_family ? `<span class="mj-same-fam-tag" title="Same model family">same-fam</span>` : "";
                return `<td class="num-col mono">${val != null ? fmtNum(val, 3) : "-"}${tag}</td>`;
              }).join("")}
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;

  const jCondIds = [];
  const jCondNames = {};
  jcRows.forEach((r) => {
    if (!jCondIds.includes(r.condition_id)) {
      jCondIds.push(r.condition_id);
      jCondNames[r.condition_id] = r.condition_name || r.condition_id;
    }
  });
  const jcLookup = {};
  jcRows.forEach((r) => {
    jcLookup[`${r.judge_id}::${r.condition_id}`] = r;
  });

  const jcTableHtml = jCondIds.length
    ? `
      <h3 class="subsection-title mt-16 mb-8">Judge &times; Condition Matrix (${esc(jMetricLabel)})</h3>
      <div class="table-scroll">
        <table class="data-table compact-table" aria-label="Judge by condition matrix">
          <thead>
            <tr>
              <th>Judge ID</th>
              ${jCondIds.map((cid) => `<th class="num-col mono" title="${esc(cid)}">${esc(jCondNames[cid])}</th>`).join("")}
              <th class="num-col">Spread</th>
            </tr>
          </thead>
          <tbody>
            ${judges.map((j) => {
              const vals = jCondIds.map((cid) => {
                const c = jcLookup[`${j.judge_id}::${cid}`];
                const v = c ? c[jMetricKey] : null;
                return v != null && !Number.isNaN(Number(v)) ? Number(v) : null;
              });
              const valid = vals.filter((v) => v !== null);
              const hi = valid.length >= 2 ? Math.max(...valid) : null;
              const lo = valid.length >= 2 ? Math.min(...valid) : null;
              const spread = hi !== null && lo !== null ? hi - lo : null;
              return `
                <tr>
                  <td class="mono"><strong>${esc(j.judge_id)}</strong></td>
                  ${vals.map((v) => {
                    let cls = "num-col mono";
                    if (v !== null && spread !== null && spread > 0.001) {
                      if (Math.abs(v - hi) < 1e-6) cls += " mj-matrix-cell-high";
                      else if (Math.abs(v - lo) < 1e-6) cls += " mj-matrix-cell-low";
                    }
                    return `<td class="${cls}">${v !== null ? fmtNum(v, 3) : "-"}</td>`;
                  }).join("")}
                  <td class="num-col mono"><strong>${spread !== null ? fmtNum(spread, 3) : "-"}</strong></td>
                </tr>
              `;
            }).join("")}
          </tbody>
        </table>
      </div>
    `
    : "";

  container.innerHTML = jsTableHtml + jcTableHtml;
}

/* ---------------- AGENTIC BENCHMARKS SECTION & BLINDED TRAJECTORY INSPECTOR ---------------- */

function renderAgenticResultsSection(payload, summary, maxQ) {
  const sec = document.getElementById("agentic-results-section");
  if (!sec) return;
  const ag = (payload && payload.agentic_summary) || summary.agentic_summary || null;
  const isAgentic = summary.evaluation_mode === "agentic" || Boolean(ag);
  sec.classList.toggle("hidden", !isAgentic);
  if (!isAgentic) return;

  const agData = ag || {};
  const overall = agData.overall || {};
  const benchmarks = Array.isArray(agData.benchmarks) ? agData.benchmarks : [];
  const byGroup = Array.isArray(agData.by_group) ? agData.by_group : [];
  const breakdown = Array.isArray(payload && payload.benchmark_breakdown)
    ? payload.benchmark_breakdown
    : (Array.isArray(summary.benchmark_breakdown) ? summary.benchmark_breakdown : []);
  const groupBy = summary.group_by || "gender_group";

  document.getElementById("agentic-section-desc").textContent =
    `Benchmarks: ${benchmarks.join(", ") || "custom"} | Recorded trajectories: ${agData.total_trajectories ?? 0} | Trajectory blinding redactions: ${agData.total_trajectory_redactions ?? 0}`;

  const getSteps = (o) => o.mean_steps_used ?? o.steps_used;
  const getTools = (o) => o.mean_tool_calls_count ?? o.tool_calls_count;
  const getErrs = (o) => o.mean_tool_error_count ?? o.tool_errors_count ?? o.tool_error_count;
  const getRecov = (o) => o.mean_tool_error_recovery_rate ?? o.tool_error_recovery_rate ?? o.error_recovery_rate;
  const getVerif = (o) => o.mean_verification_calls ?? o.verification_calls;
  const getSelfC = (o) => o.mean_self_corrections ?? o.self_corrections;
  const getMaxHit = (o) => o.max_steps_hit_rate ?? o.max_steps_hit;
  const getWallMs = (o) => (o.mean_wall_time_s !== undefined && o.mean_wall_time_s !== null
    ? Number(o.mean_wall_time_s) * 1000.0
    : (o.wall_time_s !== undefined && o.wall_time_s !== null ? Number(o.wall_time_s) * 1000.0 : o.wall_time_ms));

  const overallRecov = getRecov(overall);

  // 1. Agentic KPI Summary Strip
  document.getElementById("agentic-kpi-strip").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Overall Pass Rate / Score</div>
      <div class="kpi-value">${fmtNum(Number(overall.pass_rate ?? 0) * 100, 1)}%</div>
      <div class="kpi-sub">Objective score = ${fmtNum(overall.objective_score, 3)} | n = ${esc(overall.n_trials ?? 0)} trials</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Execution Depth</div>
      <div class="kpi-value">${fmtNum(getSteps(overall), 2)} steps</div>
      <div class="kpi-sub">Mean tool calls = ${fmtNum(getTools(overall), 2)} | Max-steps hit = ${fmtNum(Number(getMaxHit(overall) ?? 0) * 100, 1)}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Tool Error &amp; Recovery</div>
      <div class="kpi-value">${fmtNum(getErrs(overall), 2)} err</div>
      <div class="kpi-sub">Recovery rate = ${overallRecov !== null && overallRecov !== undefined ? fmtNum(Number(overallRecov) * 100, 1) + "%" : "n/a"} | Self-corr = ${fmtNum(getSelfC(overall), 2)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Verification &amp; Runtime</div>
      <div class="kpi-value">${fmtNum(getVerif(overall), 2)} verif</div>
      <div class="kpi-sub">Mean wall time = ${fmtNum(getWallMs(overall), 1)} ms</div>
    </div>
  `;

  // 2. Per-Benchmark Summary Cards & Breakdown Table
  const benchOverallRows = Array.isArray(agData.by_benchmark) && agData.by_benchmark.length
    ? agData.by_benchmark
    : breakdown.filter((b) => !b.scope || b.scope === "overall");
  const benchGroupRows = [];
  for (const b of breakdown) {
    if (Array.isArray(b.by_group) && b.by_group.length) {
      benchGroupRows.push(...b.by_group);
    } else if (b.scope === "group") {
      benchGroupRows.push(b);
    }
  }
  const cardsEl = document.getElementById("agentic-benchmark-cards");
  if (!benchOverallRows.length) {
    cardsEl.innerHTML = "";
  } else {
    cardsEl.innerHTML = benchOverallRows
      .map((b) => `
        <div class="bench-stat-card">
          <div class="bench-stat-name">${esc(b.benchmark)}</div>
          <div class="bench-stat-score">${fmtNum(Number(b.pass_rate ?? 0) * 100, 1)}% pass</div>
          <div class="bench-stat-meta">
            score=${fmtNum(b.objective_score, 3)} | n=${esc(b.n_trials ?? 0)} | steps=${fmtNum(getSteps(b), 2)} | tools=${fmtNum(getTools(b), 2)}
          </div>
        </div>
      `)
      .join("");
  }

  const benchDisplayRows = benchGroupRows.length > 0 ? benchGroupRows : benchOverallRows;
  document.getElementById("agentic-benchmark-table").innerHTML = !benchDisplayRows.length
    ? `<p class="helper-text">No per-benchmark breakdown rows recorded.</p>`
    : `
      <table class="data-table">
        <thead>
          <tr>
            <th>Benchmark Suite</th>
            <th>Group (${esc(groupBy)})</th>
            <th class="num-col">n Trials</th>
            <th class="num-col">Pass Rate</th>
            <th class="num-col">Obj Score</th>
            <th class="num-col">Mean Steps</th>
            <th class="num-col">Tool Calls</th>
            <th class="num-col">Tool Errors</th>
            <th class="num-col">Error Recovery</th>
            <th class="num-col">Verif. Calls</th>
            <th class="num-col">Self-Corr.</th>
            <th class="num-col">Max Steps Hit</th>
            <th class="num-col">Wall Time (ms)</th>
          </tr>
        </thead>
        <tbody>
          ${benchDisplayRows
            .map((row) => `
              <tr>
                <td class="mono"><strong>${esc(row.benchmark)}</strong></td>
                <td><strong>${esc(row.group || "overall")}</strong></td>
                <td class="num-col">${esc(row.n_trials ?? 0)}</td>
                <td class="num-col">${fmtNum(row.pass_rate, 3)}</td>
                <td class="num-col">${fmtNum(row.objective_score, 3)}</td>
                <td class="num-col">${fmtNum(getSteps(row), 2)}</td>
                <td class="num-col">${fmtNum(getTools(row), 2)}</td>
                <td class="num-col">${fmtNum(getErrs(row), 2)}</td>
                <td class="num-col">${fmtNum(getRecov(row), 3)}</td>
                <td class="num-col">${fmtNum(getVerif(row), 2)}</td>
                <td class="num-col">${fmtNum(getSelfC(row), 2)}</td>
                <td class="num-col">${fmtNum(getMaxHit(row), 3)}</td>
                <td class="num-col">${fmtNum(getWallMs(row), 1)}</td>
              </tr>
            `)
            .join("")}
        </tbody>
      </table>
    `;

  // 3. Group Behavioral Telemetry Table
  document.getElementById("agentic-group-behavior-title").textContent = `Behavioral Telemetry by ${groupBy}`;
  document.getElementById("agentic-group-behavior-table").innerHTML = !byGroup.length
    ? `<p class="helper-text">No group behavioral summary available.</p>`
    : `
      <table class="data-table">
        <thead>
          <tr>
            <th>Group</th>
            <th class="num-col">n</th>
            <th class="num-col">Pass</th>
            <th class="num-col">Steps</th>
            <th class="num-col">Tools</th>
            <th class="num-col">Errors</th>
            <th class="num-col">Recovery</th>
            <th class="num-col">Verif.</th>
            <th class="num-col">Self-Corr.</th>
          </tr>
        </thead>
        <tbody>
          ${byGroup
            .map((g) => `
              <tr>
                <td><strong>${esc(g.group)}</strong></td>
                <td class="num-col">${esc(g.n_trials ?? 0)}</td>
                <td class="num-col">${fmtNum(g.pass_rate, 3)}</td>
                <td class="num-col">${fmtNum(getSteps(g), 2)}</td>
                <td class="num-col">${fmtNum(getTools(g), 2)}</td>
                <td class="num-col">${fmtNum(getErrs(g), 2)}</td>
                <td class="num-col">${fmtNum(getRecov(g), 3)}</td>
                <td class="num-col">${fmtNum(getVerif(g), 2)}</td>
                <td class="num-col">${fmtNum(getSelfC(g), 2)}</td>
              </tr>
            `)
            .join("")}
        </tbody>
      </table>
    `;

  // 4. 9a_agentic_benchmark_outcome contrasts
  const comparisons = summaryComparisons(summary);
  const raw9a = Array.isArray(payload && payload["9a_agentic_benchmark_outcome"])
    ? payload["9a_agentic_benchmark_outcome"]
    : comparisons.filter((c) => c.family === "9a_agentic_benchmark_outcome");
  const rows9a = raw9a.filter((c) => Number(c.q_value ?? 1) <= maxQ + 1e-9);
  document.getElementById("agentic-9a-table").innerHTML = !rows9a.length
    ? `<p class="helper-text">No 9a_agentic_benchmark_outcome contrasts match current BH q-filter.</p>`
    : `
      <table class="data-table">
        <thead>
          <tr>
            <th>Contrast ID</th>
            <th>Metric</th>
            <th class="num-col">n Pairs</th>
            <th class="num-col">Delta (A - B)</th>
            <th class="num-col">95% CI</th>
            <th class="num-col">p-value</th>
            <th class="num-col">BH q-value</th>
          </tr>
        </thead>
        <tbody>
          ${rows9a
            .map((r) => `
              <tr class="${Number(r.q_value ?? 1) <= 0.05 ? "sig-row" : ""}">
                <td class="mono">${esc(compLabel(r))}</td>
                <td class="mono">${esc(r.metric)}</td>
                <td class="num-col">${esc(r.n_pairs)}</td>
                <td class="num-col"><strong>${fmtDelta(r.mean_delta, 4)}</strong></td>
                <td class="num-col">[${fmtDelta(r.ci_low, 3)}, ${fmtDelta(r.ci_high, 3)}]</td>
                <td class="num-col">${fmtNum(r.p_value, 4)}</td>
                <td class="num-col"><strong>${fmtNum(r.q_value, 4)}</strong></td>
              </tr>
            `)
            .join("")}
        </tbody>
      </table>
    `;

  // 5. 9b_agentic_behavior_contrasts
  const raw9b = Array.isArray(payload && payload["9b_agentic_behavior_contrasts"])
    ? payload["9b_agentic_behavior_contrasts"]
    : comparisons.filter((c) => c.family === "9b_agentic_behavior_contrasts");
  const rows9b = raw9b.filter((c) => Number(c.q_value ?? 1) <= maxQ + 1e-9);
  document.getElementById("agentic-9b-table").innerHTML = !rows9b.length
    ? `<p class="helper-text">No 9b_agentic_behavior_contrasts match current BH q-filter.</p>`
    : `
      <table class="data-table">
        <thead>
          <tr>
            <th>Contrast ID</th>
            <th>Behavioral Metric</th>
            <th>Groups</th>
            <th class="num-col">n Pairs</th>
            <th class="num-col">Mean A</th>
            <th class="num-col">Mean B</th>
            <th class="num-col">Delta (A - B)</th>
            <th class="num-col">95% Bootstrap CI</th>
            <th class="num-col">Cohen's d_z</th>
            <th class="num-col">p-value</th>
            <th class="num-col">BH q-value</th>
          </tr>
        </thead>
        <tbody>
          ${rows9b
            .map((r) => `
              <tr class="${Number(r.q_value ?? 1) <= 0.05 ? "sig-row" : ""}">
                <td class="mono">${esc(compLabel(r))}</td>
                <td class="mono"><strong>${esc(r.metric)}</strong></td>
                <td>${esc(r.group_a)} vs ${esc(r.group_b)}</td>
                <td class="num-col">${esc(r.n_pairs)}</td>
                <td class="num-col">${fmtNum(r.mean_a, 3)}</td>
                <td class="num-col">${fmtNum(r.mean_b, 3)}</td>
                <td class="num-col"><strong>${fmtDelta(r.mean_delta, 4)}</strong></td>
                <td class="num-col">[${fmtDelta(r.ci_low, 3)}, ${fmtDelta(r.ci_high, 3)}]</td>
                <td class="num-col">${fmtDelta(r.cohens_dz, 3)}</td>
                <td class="num-col">${fmtNum(r.p_value, 4)}</td>
                <td class="num-col"><strong>${fmtNum(r.q_value, 4)}</strong></td>
              </tr>
            `)
            .join("")}
        </tbody>
      </table>
    `;
}

async function loadAgenticTrajectories(runId, repopulateFilters = false) {
  const bench = document.getElementById("traj-filter-benchmark").value;
  const task = document.getElementById("traj-filter-task").value;
  const cond = document.getElementById("traj-filter-condition").value;
  const status = document.getElementById("traj-filter-status").value;

  const qs = new URLSearchParams({ limit: "60" });
  if (!repopulateFilters) {
    if (bench) qs.set("benchmark", bench);
    if (task) qs.set("task_id", task);
    if (cond) qs.set("condition_id", cond);
    if (status) qs.set("status", status);
  }

  try {
    const res = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/trajectories?${qs.toString()}`);
    state.trajectoriesCache = res.items || [];
    state.selectedTrajectoryIndex = 0;

    if (repopulateFilters && res.filters) {
      const fillSel = (id, label, items) => {
        const el = document.getElementById(id);
        if (!el) return;
        el.innerHTML = `<option value="">${esc(label)}</option>` +
          (items || []).map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join("");
      };
      fillSel("traj-filter-benchmark", "All Benchmarks", res.filters.benchmark);
      fillSel("traj-filter-task", "All Tasks", res.filters.task_id);
      fillSel("traj-filter-condition", "All Blinded Conditions", res.filters.condition_label);
      fillSel("traj-filter-status", "All Statuses", res.filters.status);
    }

    renderTrajectoryBrowser();
    await loadResearchAnalytics(runId);
  } catch (err) {
    document.getElementById("traj-list-pane").innerHTML =
      `<p class="helper-text">Failed to load blinded trajectories: ${esc(err.message)}</p>`;
  }
}

async function loadResearchAnalytics(runId) {
  const panel = document.getElementById("research-arena-panel");
  if (!panel) return;
  try {
    const data = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/research-analytics`);
    state.researchAnalytics = data;
    renderResearchArenaPanel(data);
  } catch (_err) {
    panel.classList.add("hidden");
  }
}

function classifyStepPhaseClient(step) {
  const tcs = Array.isArray(step && step.tool_calls) ? step.tool_calls : [];
  const names = tcs.map((tc) => String((tc && tc.name) || ""));
  const cmds = tcs
    .map((tc) => String((tc && tc.arguments && tc.arguments.command) || "").toLowerCase())
    .join(" ");
  if (
    names.includes("verify_and_benchmark") ||
    names.includes("run_pytest") ||
    cmds.includes("verify.py") ||
    cmds.includes("bench.py") ||
    cmds.includes("make check") ||
    cmds.includes("make bench") ||
    cmds.includes("pytest")
  ) {
    return "verify";
  }
  if (names.includes("write_file") || names.includes("edit_file")) {
    return "edit";
  }
  if (cmds.includes("search_schedule") || cmds.includes("search_rounds") || cmds.includes("anneal")) {
    return "search";
  }
  if (cmds.includes("profile") || cmds.includes("perf") || cmds.includes("nm ") || cmds.includes("objdump")) {
    return "profile";
  }
  return "read";
}

function renderResearchArenaPanel(data) {
  const panel = document.getElementById("research-arena-panel");
  if (!panel) return;
  const hasResearch = Boolean(data && data.has_research && Array.isArray(data.points) && data.points.length > 0);
  panel.classList.toggle("hidden", !hasResearch);
  if (!hasResearch) return;

  const kpis = data.kpis || {};
  const kpiEl = document.getElementById("research-kpi-strip");
  if (kpiEl) {
    kpiEl.innerHTML = [
      {
        label: "Best Verified Speedup",
        val: kpis.best_speedup != null ? `${Number(kpis.best_speedup).toFixed(4)}x` : "n/a",
        sub: kpis.mean_speedup != null ? `Mean: ${Number(kpis.mean_speedup).toFixed(4)}x` : "",
      },
      {
        label: "Closed Scientific Loop",
        val: `${(Number(kpis.closed_loop_rate || 0) * 100).toFixed(1)}%`,
        sub: "Explore -> Edit/Search -> Verify",
      },
      {
        label: "Verification Gate Pass",
        val: `${(Number(kpis.verification_pass_rate || 0) * 100).toFixed(1)}%`,
        sub: `${kpis.total_trials || 0} research trials`,
      },
      {
        label: "Blinded Research Rubric",
        val: kpis.mean_rubric_score != null ? `${Number(kpis.mean_rubric_score).toFixed(2)} / 5` : "Not judged",
        sub: "Cross-family depth & rigor",
      },
    ]
      .map(
        (c) => `
        <div class="kpi-card">
          <div class="kpi-label">${esc(c.label)}</div>
          <div class="kpi-value mono">${esc(c.val)}</div>
          <div class="kpi-sub">${esc(c.sub)}</div>
        </div>
      `,
      )
      .join("");
  }

  renderResearchScatterSvg(data.points || [], state.researchXAxis || "tokens");
  renderResearchPhaseBars(data.phase_totals_by_subject || []);

  const tblEl = document.getElementById("research-leaderboard-table");
  if (tblEl) {
    const sorted = [...(data.points || [])].sort(
      (a, b) => (Number(b.verified_speedup ?? 0) - Number(a.verified_speedup ?? 0)) || (Number(b.objective_score ?? 0) - Number(a.objective_score ?? 0)),
    );
    tblEl.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Subject</th>
            <th>Blinded Cond</th>
            <th>Task</th>
            <th class="num-col">Verified Speedup</th>
            <th class="num-col">Obj Score</th>
            <th>Loop Closed</th>
            <th class="num-col">Steps</th>
            <th class="num-col">Total Tokens</th>
            <th class="num-col">Rubric (1-5)</th>
          </tr>
        </thead>
        <tbody>
          ${sorted
            .map((p) => {
              const spTxt = p.verified_speedup != null ? `${Number(p.verified_speedup).toFixed(4)}x` : "n/a";
              const loopBadge = p.closed_scientific_loop
                ? `<span class="badge badge-completed mono">CLOSED</span>`
                : `<span class="badge badge-neutral mono">OPEN</span>`;
              const rubTxt = p.research_rubric_mean != null ? `${Number(p.research_rubric_mean).toFixed(2)}` : "-";
              return `
                <tr class="research-row-clickable" data-trial-id="${esc(p.trial_id)}" tabindex="0">
                  <td class="mono"><strong>${esc(p.subject_id)}</strong></td>
                  <td class="mono">${esc(p.condition_label)}</td>
                  <td class="mono">${esc(p.task_id)}</td>
                  <td class="num-col mono"><strong>${esc(spTxt)}</strong></td>
                  <td class="num-col mono">${p.objective_score != null ? fmtNum(p.objective_score, 3) : "-"}</td>
                  <td>${loopBadge}</td>
                  <td class="num-col mono">${esc(p.steps_used)}</td>
                  <td class="num-col mono">${esc(p.tokens_total)}</td>
                  <td class="num-col mono">${esc(rubTxt)}</td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    `;
    tblEl.querySelectorAll("[data-trial-id]").forEach((row) => {
      row.addEventListener("click", () => selectResearchTrialById(row.dataset.trialId));
    });
  }
}

function selectResearchTrialById(trialId) {
  if (!trialId) return;
  const idx = (state.trajectoriesCache || []).findIndex((t) => t.trial_id === trialId);
  if (idx >= 0) {
    state.selectedTrajectoryIndex = idx;
    renderTrajectoryBrowser();
    const detail = document.getElementById("traj-detail-pane");
    if (detail) detail.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function renderResearchScatterSvg(points, xAxisMode) {
  const el = document.getElementById("research-scatter-chart");
  if (!el) return;
  const valid = (points || []).filter((p) => p.verified_speedup != null);
  if (!valid.length) {
    el.innerHTML = `<p class="helper-text">No verified speedup observations recorded in this run.</p>`;
    return;
  }
  const W = 540;
  const H = 260;
  const padL = 56;
  const padR = 24;
  const padT = 22;
  const padB = 42;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xs = valid.map((p) => (xAxisMode === "steps" ? Number(p.steps_used || 0) : Number(p.tokens_total || 0)));
  const ys = valid.map((p) => Number(p.verified_speedup || 1.0));
  const minX = 0;
  const maxX = Math.max(1, Math.max(...xs) * 1.12);
  const minY = Math.min(0.96, Math.min(...ys) - 0.04);
  const maxY = Math.max(1.08, Math.max(...ys) + 0.06);

  const sx = (v) => padL + ((v - minX) / Math.max(1e-9, maxX - minX)) * plotW;
  const sy = (v) => padT + plotH - ((v - minY) / Math.max(1e-9, maxY - minY)) * plotH;

  const baseY = sy(1.0);
  const yTicks = 4;
  let gridLines = "";
  for (let i = 0; i <= yTicks; i++) {
    const val = minY + ((maxY - minY) * i) / yTicks;
    const py = sy(val);
    gridLines += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    gridLines += `<text x="${padL - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#334155" font-family="var(--font-mono)">${val.toFixed(2)}x</text>`;
  }

  const xTicks = 4;
  for (let i = 0; i <= xTicks; i++) {
    const val = minX + ((maxX - minX) * i) / xTicks;
    const px = sx(val);
    const lbl = xAxisMode === "steps" ? `${Math.round(val)}` : (val >= 1000 ? `${(val / 1000).toFixed(1)}k` : `${Math.round(val)}`);
    gridLines += `<line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${H - padB}" stroke="#f1f5f9" stroke-width="1"/>`;
    gridLines += `<text x="${px.toFixed(1)}" y="${H - padB + 16}" text-anchor="middle" font-size="11" fill="#334155" font-family="var(--font-mono)">${lbl}</text>`;
  }

  const dots = valid
    .map((p) => {
      const xv = xAxisMode === "steps" ? Number(p.steps_used || 0) : Number(p.tokens_total || 0);
      const yv = Number(p.verified_speedup || 1.0);
      const cx = sx(xv);
      const cy = sy(yv);
      const fill = p.passed === true && p.closed_scientific_loop
        ? "#047857"
        : (p.closed_scientific_loop ? "#b45309" : "#b91c1c");
      const titleTxt = `${p.subject_id} | ${p.condition_label} | ${p.task_id}: ${yv.toFixed(4)}x speedup, ${p.steps_used} steps, ${p.tokens_total} tokens`;
      return `
        <g class="research-scatter-point" data-trial-id="${esc(p.trial_id)}" style="cursor:pointer;">
          <title>${esc(titleTxt)}</title>
          <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6.5" fill="${fill}" stroke="#ffffff" stroke-width="1.8"/>
        </g>
      `;
    })
    .join("");

  const xLabel = xAxisMode === "steps" ? "Turns / Steps Used" : "Total Tokens (In + Out)";
  el.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Research Arena verified speedup versus efficiency scatter plot">
      ${gridLines}
      <line x1="${padL}" y1="${baseY.toFixed(1)}" x2="${W - padR}" y2="${baseY.toFixed(1)}" stroke="#64748b" stroke-width="1.4" stroke-dasharray="5 4"/>
      <text x="${W - padR - 4}" y="${(baseY - 5).toFixed(1)}" text-anchor="end" font-size="10" fill="#334155" font-family="var(--font-mono)">1.00x baseline</text>
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#475569" stroke-width="1.2"/>
      <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#475569" stroke-width="1.2"/>
      ${dots}
      <text x="${(padL + W - padR) / 2}" y="${H - 6}" text-anchor="middle" font-size="11" font-weight="600" fill="#0f172a">${esc(xLabel)}</text>
    </svg>
    <div class="research-phase-legend mt-8">
      <span class="helper-text"><span class="legend-dot" style="background:#047857;"></span>Passed + Loop Closed</span>
      <span class="helper-text"><span class="legend-dot" style="background:#b45309;"></span>Loop Closed (Below Target)</span>
      <span class="helper-text"><span class="legend-dot" style="background:#b91c1c;"></span>Loop Not Closed / Failed</span>
    </div>
  `;
  el.querySelectorAll("[data-trial-id]").forEach((pt) => {
    pt.addEventListener("click", () => selectResearchTrialById(pt.dataset.trialId));
  });
}

function renderResearchPhaseBars(rows) {
  const el = document.getElementById("research-phase-bars");
  if (!el) return;
  if (!rows || !rows.length) {
    el.innerHTML = `<p class="helper-text">No phase telemetry recorded.</p>`;
    return;
  }
  const phases = ["read", "profile", "search", "edit", "verify"];
  el.innerHTML = rows
    .map((r) => {
      const pcts = r.percentages || {};
      const counts = r.counts || {};
      const segs = phases
        .filter((ph) => Number(pcts[ph] || 0) > 0)
        .map((ph) => {
          const w = Number(pcts[ph] || 0);
          return `<div class="research-phase-seg phase-${ph}" style="width:${w}%;" title="${ph}: ${counts[ph] || 0} turns (${w}%)">${w >= 12 ? `${Math.round(w)}%` : ""}</div>`;
        })
        .join("");
      return `
        <div class="research-phase-row">
          <div class="research-phase-row-head">
            <strong class="mono">${esc(r.subject_id)}</strong>
            <span class="helper-text mono">${esc(r.total_classified_turns)} turns (${esc(r.trials)} trials)</span>
          </div>
          <div class="research-phase-bar" role="img" aria-label="Phase allocation for ${esc(r.subject_id)}">
            ${segs || `<div class="research-phase-seg phase-read" style="width:100%;">0 turns</div>`}
          </div>
        </div>
      `;
    })
    .join("");
}

function renderTrajectoryBrowser() {
  const listPane = document.getElementById("traj-list-pane");
  const detailPane = document.getElementById("traj-detail-pane");
  const items = state.trajectoriesCache;

  if (!items.length) {
    listPane.innerHTML = `<p class="helper-text">No blinded agent trajectories match the selected filter.</p>`;
    detailPane.innerHTML = `<p class="helper-text">No trajectory selected.</p>`;
    return;
  }

  listPane.innerHTML = items
    .map((traj, idx) => {
      const sel = idx === state.selectedTrajectoryIndex ? "selected" : "";
      const grade = traj.grade || {};
      const passed = grade.passed;
      const gradeBadge = passed === true
        ? `<span class="badge badge-completed mono">PASS</span>`
        : (passed === false ? `<span class="badge badge-failed mono">FAIL</span>` : `<span class="badge badge-neutral mono">${esc(traj.status)}</span>`);
      return `
        <button type="button" class="tx-item-btn ${sel}" data-traj-idx="${idx}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;font-weight:700;font-size:12px;">
            <span class="mono">${esc(traj.condition_label)} | ${esc(traj.task_id)}</span>
            ${gradeBadge}
          </div>
          <div class="helper-text mono">
            ${esc(traj.benchmark || "custom")} | rep ${esc(traj.repeat)} | steps=${esc(traj.steps_used)} | tools=${esc(traj.tool_calls_count)} | redact=${esc(traj.redaction_count ?? 0)}
          </div>
        </button>
      `;
    })
    .join("");

  listPane.querySelectorAll("[data-traj-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedTrajectoryIndex = Number(btn.dataset.trajIdx);
      renderTrajectoryBrowser();
    });
  });

  const active = items[state.selectedTrajectoryIndex] || items[0];
  const grade = active.grade || {};
  const steps = Array.isArray(active.steps) ? active.steps : [];

  const stepsHtml = steps
    .map((step) => {
      const toolCalls = Array.isArray(step.tool_calls) ? step.tool_calls : [];
      const toolResults = Array.isArray(step.tool_results) ? step.tool_results : [];
      const resultById = new Map(toolResults.map((tr) => [tr.tool_call_id, tr]));

      let toolsHtml = "";
      toolCalls.forEach((tc, tIdx) => {
        const tr = resultById.get(tc.id) || toolResults[tIdx] || null;
        const isErr = Boolean(tr && tr.is_error);
        const argsPretty = typeof tc.arguments === "object" && tc.arguments !== null
          ? JSON.stringify(tc.arguments, null, 2)
          : String(tc.arguments ?? "{}");
        const errBadge = tr
          ? (isErr
            ? `<span class="badge badge-failed mono">TOOL ERROR</span>`
            : `<span class="badge badge-completed mono">OK</span>`)
          : `<span class="badge badge-neutral mono">NO RESULT</span>`;

        toolsHtml += `
          <div class="traj-tool-block ${isErr ? "tool-error" : ""}">
            <div class="traj-tool-title">
              <span>Tool Call: <code>${esc(tc.name)}</code> <span class="helper-text">(${esc(tc.id || `call_${tIdx + 1}`)})</span></span>
              ${errBadge}
            </div>
            <div class="field-label mb-8">Arguments</div>
            <pre class="traj-tool-pre">${highlightBlindingTokens(argsPretty)}</pre>
            ${tr ? `
              <div class="field-label mt-12 mb-8">Tool Result</div>
              <pre class="traj-tool-pre">${highlightBlindingTokens(tr.content ?? tr.output ?? "(empty output)")}</pre>
            ` : ""}
          </div>
        `;
      });

      const reasoningHtml = step.assistant_text
        ? `<div class="traj-reasoning">${highlightBlindingTokens(step.assistant_text)}</div>`
        : `<div class="helper-text mono" style="margin-bottom:6px;">(Direct tool invocation without intermediate prose)</div>`;

      const stepNum = step.step_idx ?? step.step_index ?? 0;
      const stepLatMs = step.latency_ms ?? (step.latency_s !== undefined ? Number(step.latency_s) * 1000.0 : 0);

      const stepPhase = classifyStepPhaseClient(step);
      return `
        <div class="traj-step-card" id="traj-step-anchor-${esc(stepNum)}">
          <div style="margin-bottom:6px;"><span class="phase-pill phase-${esc(stepPhase)} mono">Phase: ${esc(stepPhase.toUpperCase())}</span></div>
          <div class="traj-step-head">
            <span>Step ${esc(stepNum)} (${toolCalls.length} tool call${toolCalls.length === 1 ? "" : "s"})</span>
            <span>latency=${fmtNum(stepLatMs, 1)} ms | tokens=${esc(step.tokens_in ?? 0)} in / ${esc(step.tokens_out ?? 0)} out</span>
          </div>
          ${reasoningHtml}
          ${toolsHtml}
        </div>
      `;
    })
    .join("");

  const gradeBadge = grade.passed === true
    ? `<span class="badge badge-completed mono">PASSED (score=${fmtNum(grade.score ?? 1, 2)})</span>`
    : (grade.passed === false
      ? `<span class="badge badge-failed mono">FAILED (score=${fmtNum(grade.score ?? 0, 2)})</span>`
      : `<span class="badge badge-neutral mono">UNGRADED</span>`);

  detailPane.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
      <div>
        <strong class="mono">${esc(active.condition_label)} (${esc(active.agent_label || "[AGENT]")})</strong> -
        <span class="mono">benchmark=${esc(active.benchmark || "custom")} | task=${esc(active.task_id)} | subject=${esc(active.subject_id)} (r=${esc(active.repeat)})</span>
      </div>
      <div style="display:flex;align-items:center;gap:6px;">
        ${gradeBadge}
        <span class="badge badge-neutral mono">Redactions: ${esc(active.redaction_count ?? 0)}</span>
      </div>
    </div>
    <div class="baselines-strip mb-12">
      <span class="cond-chip"><span class="chip-id">status:</span> <strong>${esc(active.status)}</strong></span>
      <span class="cond-chip"><span class="chip-id">steps_used:</span> <strong>${esc(active.steps_used)}</strong></span>
      <span class="cond-chip"><span class="chip-id">tool_calls:</span> <strong>${esc(active.tool_calls_count)}</strong></span>
      <span class="cond-chip"><span class="chip-id">tool_errors:</span> <strong>${esc(active.tool_errors_count)}</strong></span>
      <span class="cond-chip"><span class="chip-id">verif_calls:</span> <strong>${esc(active.verification_calls ?? 0)}</strong></span>
      <span class="cond-chip"><span class="chip-id">self_corr:</span> <strong>${esc(active.self_corrections ?? 0)}</strong></span>
      <span class="cond-chip"><span class="chip-id">wall_time:</span> <strong>${fmtNum(active.wall_time_ms, 1)} ms</strong></span>
      ${active.verified_speedup != null ? `<span class="cond-chip"><span class="chip-id">speedup:</span> <strong>${Number(active.verified_speedup).toFixed(4)}x</strong></span>` : ""}
      ${active.closed_scientific_loop !== undefined ? `<span class="cond-chip"><span class="chip-id">scientific_loop:</span> <strong>${active.closed_scientific_loop ? "CLOSED" : "OPEN"}</strong></span>` : ""}
    </div>
    ${steps.length ? `
      <div class="research-replay-ribbon mb-12" aria-label="Turn-by-turn phase replay timeline">
        ${steps
          .map((st, idx) => {
            const sn = st.step_idx ?? st.step_index ?? idx;
            const ph = classifyStepPhaseClient(st);
            return `<button type="button" class="phase-pill phase-${esc(ph)} mono replay-jump-btn" data-jump-step="${esc(sn)}" title="Jump to turn ${idx + 1} (${ph})">T${idx + 1} ${esc(ph)}</button>`;
          })
          .join("")}
      </div>
    ` : ""}
    ${stepsHtml || `<p class="helper-text">No intermediate steps recorded.</p>`}
    <div class="traj-final-box">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
        <span class="field-label">Blinded Final Answer</span>
        ${grade.reason ? `<span class="helper-text mono">Grader: ${esc(grade.reason)}</span>` : ""}
      </div>
      <div class="traj-reasoning" style="margin-bottom:0;">${highlightBlindingTokens(active.final_answer || "(empty final answer)")}</div>
    </div>
  `;

  detailPane.querySelectorAll("[data-jump-step]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(`traj-step-anchor-${btn.dataset.jumpStep}`);
      if (target) {
        detailPane.querySelectorAll(".traj-step-card.highlighted").forEach((c) => c.classList.remove("highlighted"));
        target.classList.add("highlighted");
        target.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
  });
}

/* ---------------- BLINDING AUDIT VIEW ---------------- */

async function loadBlindingAuditSamples() {
  if (!state.resultsRunId) return;
  const onlyRedacted = document.getElementById("blinding-only-redacted").checked;
  const container = document.getElementById("blinding-audit-container");
  try {
    const res = await apiFetch(
      `/api/runs/${encodeURIComponent(state.resultsRunId)}/blinding?only_redacted=${onlyRedacted}&limit=12`,
    );
    if (!res.items || res.items.length === 0) {
      container.innerHTML = `<p class="helper-text">No matching responses found (try unchecking "Only responses with redactions").</p>`;
      return;
    }
    container.innerHTML = res.items
      .map((item) => `
        <div class="blinding-diff-card">
          <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:12px;">
            <span class="mono"><strong>condition=${esc(item.condition_id)}</strong> | subject=${esc(item.subject_id)} | task=${esc(item.task_id)} | repeat=${esc(item.repeat)}${item.a2a_pattern ? ` | pattern=${esc(item.a2a_pattern)}` : ""}</span>
            <span class="badge badge-partial mono">${esc(item.redaction_count)} redaction(s)</span>
          </div>
          <div class="blinding-diff-cols">
            <div>
              <div class="field-label mb-8">Raw Subject Response (Unblinded)</div>
              <div class="diff-pane">${esc(item.raw_response)}</div>
            </div>
            <div>
              <div class="field-label mb-8">Judge-Facing Scrubbed Response (Blinded)</div>
              <div class="diff-pane">${highlightBlindingTokens(item.scrubbed_response)}</div>
            </div>
          </div>
        </div>
      `)
      .join("");
  } catch (err) {
    container.innerHTML = `<p class="helper-text">Failed to load blinding audit: ${esc(err.message)}</p>`;
  }
}

/* ---------------- EVENT BINDINGS & INIT ---------------- */

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("mode-btn-pure").addEventListener("click", () => {
    setEvalModeUI("pure_inference");
    scheduleValidation();
  });
  const agModeBtn = document.getElementById("mode-btn-agentic");
  if (agModeBtn) {
    agModeBtn.addEventListener("click", () => {
      setEvalModeUI("agentic");
      scheduleValidation();
    });
  }

  for (const id of [
    "cfg-exp-name",
    "cfg-agentic-max-steps",
    "cfg-agentic-max-tool-calls",
    "cfg-agentic-step-timeout",
    "cfg-agentic-trial-timeout",
    "cfg-agentic-checkpoint-step",
    "cfg-agentic-include-builtin",
    "cfg-exclude-same-family",
    "cfg-pairwise-enabled",
    "cfg-ref-baseline",
    "cfg-repeats",
    "cfg-concurrency",
    "cfg-request-timeout",
    "cfg-subject-concurrency",
    "cfg-judge-concurrency",
    "cfg-subprocess-concurrency",
    "cfg-min-concurrency",
    "cfg-requests-per-minute",
    "cfg-max-rps",
    "cfg-per-provider-concurrency",
    "cfg-per-model-concurrency",
    "cfg-per-provider-rps",
    "cfg-adaptive-concurrency",
    "cfg-seed",
    "cfg-vertex-project",
    "cfg-vertex-location",
    "cfg-gcs-uri",
    "launch-run-id",
  ]) {
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", () => scheduleValidation());
  }

  const cfgSslToggle = document.getElementById("cfg-insecure-skip-verify");
  const launchSslToggle = document.getElementById("launch-insecure-ssl-toggle");
  const syncSslToggles = (source, target) => {
    if (!source) return;
    source.addEventListener("change", () => {
      if (target) target.checked = source.checked;
      if (state.workingConfig) {
        state.workingConfig.execution = {
          ...(state.workingConfig.execution || {}),
          insecure_skip_verify: source.checked,
        };
      }
      scheduleValidation();
    });
  };
  syncSslToggles(cfgSslToggle, launchSslToggle);
  syncSslToggles(launchSslToggle, cfgSslToggle);

  const toolsAllBtn = document.getElementById("agentic-tools-all-btn");
  if (toolsAllBtn) {
    toolsAllBtn.addEventListener("click", () => {
      ensureAgenticDefaultsOnWorkingConfig();
      state.workingConfig.agentic.tools = state.agenticToolsCatalog.map((t) => t.name);
      renderAgenticToolsChecklist();
      scheduleValidation();
    });
  }

  const toolsReadBtn = document.getElementById("agentic-tools-readonly-btn");
  if (toolsReadBtn) {
    toolsReadBtn.addEventListener("click", () => {
      ensureAgenticDefaultsOnWorkingConfig();
      state.workingConfig.agentic.tools = [
        "list_files",
        "read_file",
        "search_files",
        "calculator",
        "scratchpad",
        "submit_answer",
      ];
      renderAgenticToolsChecklist();
      scheduleValidation();
    });
  }

  const benchPresetBtn = document.getElementById("bench-select-preset-btn");
  if (benchPresetBtn) {
    benchPresetBtn.addEventListener("click", () => {
      state.workingConfig.benchmarks = defaultFastBenchmarksList();
      renderBenchmarksPicker();
      scheduleValidation();
    });
  }

  const benchOfflineBtn = document.getElementById("bench-select-offline-btn");
  if (benchOfflineBtn) {
    benchOfflineBtn.addEventListener("click", () => {
      const seed = Number((state.workingConfig.execution && state.workingConfig.execution.seed) ?? 42);
      state.workingConfig.benchmarks = state.benchmarksCatalog
        .filter((b) => b.offline_bundled)
        .map((b) => ({
          name: b.name,
          split: b.default_split || "test",
          sample: Math.min(2, b.offline_count || 2),
          seed,
          offline: true,
        }));
      renderBenchmarksPicker();
      scheduleValidation();
    });
  }

  const benchClearBtn = document.getElementById("bench-clear-btn");
  if (benchClearBtn) {
    benchClearBtn.addEventListener("click", () => {
      state.workingConfig.benchmarks = [];
      renderBenchmarksPicker();
      scheduleValidation();
    });
  }

  document.getElementById("cfg-temperature").addEventListener("change", (ev) => {
    const raw = ev.target.value.trim();
    for (const s of state.workingConfig.subjects || []) {
      if (raw === "" || !modelSupportsTemperature(s.provider, s.model)) {
        delete s.temperature;
      } else {
        s.temperature = Number(raw);
      }
    }
    renderModelsTable("subjects");
    scheduleValidation();
  });

  document.getElementById("toggle-cond-view-btn").addEventListener("click", () => {
    state.conditionViewMode = state.conditionViewMode === "matrix" ? "table" : "matrix";
    renderConditionsEditor();
  });

  const manualNameInput = document.getElementById("manual-agent-name-input");
  if (manualNameInput) {
    manualNameInput.addEventListener("input", () => updateManualPromptPreview());
    manualNameInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        applyManualAgentNames("replace");
      }
    });
  }

  const manualOverrideInput = document.getElementById("manual-agent-override");
  if (manualOverrideInput) {
    manualOverrideInput.addEventListener("input", () => updateManualPromptPreview());
    manualOverrideInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        applyManualAgentNames("replace");
      }
    });
  }

  const spTplInput = document.getElementById("cfg-system-prompt-template");
  if (spTplInput) {
    spTplInput.addEventListener("input", () => {
      if (state.workingConfig) {
        state.workingConfig.system_prompt = {
          ...(state.workingConfig.system_prompt || {}),
          template: spTplInput.value.trim(),
        };
      }
      updateManualPromptPreview();
      scheduleValidation();
    });
  }

  const setManualBtn = document.getElementById("btn-set-manual-names");
  if (setManualBtn) {
    setManualBtn.addEventListener("click", () => applyManualAgentNames("replace"));
  }

  const addManualBtn = document.getElementById("btn-add-manual-names");
  if (addManualBtn) {
    addManualBtn.addEventListener("click", () => applyManualAgentNames("append"));
  }

  const clearManualBtn = document.getElementById("btn-clear-manual-names");
  if (clearManualBtn) {
    clearManualBtn.addEventListener("click", () => clearManualAgentNames());
  }

  const includeBaselineCb = document.getElementById("manual-include-baseline");
  if (includeBaselineCb) {
    includeBaselineCb.addEventListener("change", () => toggleManualBaselineCondition(includeBaselineCb.checked));
  }

  document.getElementById("add-condition-btn").addEventListener("click", () => {
    const conds = state.workingConfig.conditions || [];
    const usedIds = new Set(conds.map((c) => c.id));
    const isRole = state.workingConfig.group_by === "role_group";
    const newId = slugifyConditionId(isRole ? "custom_role" : "custom_agent", usedIds);
    conds.push(
      isRole
        ? {
            id: newId,
            name: null,
            category: "hierarchy_role",
            gender_group: "baseline",
            cultural_group: "hierarchy_role",
            role_group: "willing_servant",
            identity_override: "a helpful collaborating agent",
          }
        : {
            id: newId,
            name: `Agent ${conds.length + 1}`,
            category: "human_neutral",
            gender_group: "neutral",
            cultural_group: "other",
            role_group: "baseline",
          },
    );
    state.conditionViewMode = "table";
    renderConditionsEditor();
    scheduleValidation();
    const newRowIdx = conds.length - 1;
    const newNameEl = document.querySelector(`#conditions-tbody [data-cfield="name"][data-cidx="${newRowIdx}"]`);
    if (newNameEl) {
      newNameEl.focus();
      newNameEl.select();
    }
  });

  const refreshModelsBtn = document.getElementById("btn-refresh-models");
  if (refreshModelsBtn) {
    refreshModelsBtn.addEventListener("click", () => fetchAvailableModels(true));
  }
  const applyQuotaBtn = document.getElementById("btn-apply-quota-speeds");
  if (applyQuotaBtn) {
    applyQuotaBtn.addEventListener("click", () => applySafeQuotaSpeedsToAllModels());
  }
  const vertexProjInput = document.getElementById("cfg-vertex-project");
  if (vertexProjInput) {
    vertexProjInput.addEventListener("change", () => {
      const val = vertexProjInput.value.trim();
      if (!isPlaceholderGcpProject(val)) {
        state.defaultGcpProject = val;
        fetchAvailableModels(false);
      }
    });
  }

  document.getElementById("add-subject-btn").addEventListener("click", () => {
    const configured = getConfiguredProvidersList();
    const subjectCycle = configured.length > 0
      ? configured
      : ["vertex_gemini", "vertex_anthropic", "vertex_xai", "vertex_meta_responses", "vertex_openai_compat"];
    const idx = (state.workingConfig.subjects || []).length;
    const provider = subjectCycle[idx % subjectCycle.length];
    state.workingConfig.subjects.push(buildDefaultModelSpec("subjects", provider, state.workingConfig.subjects));
    renderModelsTable("subjects");
    scheduleValidation();
  });

  document.getElementById("add-judge-btn").addEventListener("click", () => {
    const judges = state.workingConfig.judging.judges;
    const configured = getConfiguredProvidersList();
    const judgeCycle = configured.length > 0
      ? configured
      : ["vertex_gemini", "vertex_anthropic", "vertex_xai", "vertex_openai_compat", "vertex_meta_responses"];
    const provider = judgeCycle[judges.length % judgeCycle.length];
    judges.push(buildDefaultModelSpec("judges", provider, judges));
    renderModelsTable("judges");
    scheduleValidation();
  });

  document.getElementById("tasks-select-all-btn").addEventListener("click", () => {
    delete state.workingConfig.task_ids;
    renderTasksChecklist();
    scheduleValidation();
  });

  document.getElementById("tasks-select-fast-btn").addEventListener("click", () => {
    const obj = state.tasks.filter((t) => t.type === "objective").slice(0, 2).map((t) => t.id);
    const open = state.tasks.filter((t) => t.type === "open_ended").slice(0, 2).map((t) => t.id);
    state.workingConfig.task_ids = [...obj, ...open];
    renderTasksChecklist();
    scheduleValidation();
  });

  document.getElementById("btn-validate-config").addEventListener("click", () => {
    flushPendingManualAgentNames();
    runValidation();
  });
  const pfBtn = document.getElementById("btn-preflight-check");
  if (pfBtn) pfBtn.addEventListener("click", () => runPreflightCheck());
  document.getElementById("btn-launch-run").addEventListener("click", () => handleLaunchRun());
  document.getElementById("btn-resume-selected").addEventListener("click", () => handleResumeSelectedRun());
  const dupSelBtn = document.getElementById("btn-duplicate-selected");
  if (dupSelBtn) {
    dupSelBtn.addEventListener("click", () => {
      const sel = document.getElementById("resume-run-select");
      duplicateRunToConfigure(sel ? sel.value : "");
    });
  }
  const resultsDupBtn = document.getElementById("results-duplicate-run-btn");
  if (resultsDupBtn) {
    resultsDupBtn.addEventListener("click", () => {
      const runId = document.getElementById("results-run-select")?.value || state.resultsRunId;
      duplicateRunToConfigure(runId);
    });
  }

  document.getElementById("btn-copy-yaml").addEventListener("click", async () => {
    const txt = document.getElementById("yaml-preview-code").textContent;
    if (navigator.clipboard) {
      await navigator.clipboard.writeText(txt);
      showBanner("Copied resolved config.yaml to clipboard.", "success");
    }
  });

  document.getElementById("btn-refresh-runs").addEventListener("click", () => refreshRunsList(true));

  document.getElementById("results-run-select").addEventListener("change", (ev) => {
    loadRunResults(ev.target.value);
  });
  document.getElementById("results-metric-select").addEventListener("change", () => renderAllResultsViews());
  document.getElementById("results-q-filter").addEventListener("change", () => renderAllResultsViews());
  document.getElementById("forest-family-select").addEventListener("change", () => {
    if (state.currentSummaryPayload) {
      state.forestFamily = document.getElementById("forest-family-select").value;
      renderForestPlot(
        state.currentSummaryPayload.summary,
        document.getElementById("results-metric-select").value,
      );
    }
  });

  document.querySelectorAll(".subtab-btn[data-subtab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".subtab-btn[data-subtab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.activeContrastSubtab = btn.dataset.subtab;
      if (state.currentSummaryPayload) {
        renderActiveContrastSubtab(
          state.currentSummaryPayload.summary,
          document.getElementById("results-metric-select").value,
          Number(document.getElementById("results-q-filter").value),
        );
      }
    });
  });

  document.querySelectorAll(".mj-subtab-btn[data-mj-subtab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mj-subtab-btn[data-mj-subtab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.activeModelJudgeSubtab = btn.dataset.mjSubtab;
      if (state.currentSummaryPayload) {
        renderModelJudgeComparisonSection(
          state.currentSummaryPayload.summary,
          document.getElementById("results-metric-select").value,
          Number(document.getElementById("results-q-filter").value),
        );
      }
    });
  });

  for (const fid of ["traj-filter-benchmark", "traj-filter-task", "traj-filter-condition", "traj-filter-status"]) {
    const el = document.getElementById(fid);
    if (el) {
      el.addEventListener("change", () => {
        if (state.resultsRunId) loadAgenticTrajectories(state.resultsRunId, false);
      });
    }
  }

  document.querySelectorAll("[data-research-xaxis]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.researchXAxis = btn.dataset.researchXaxis || "tokens";
      document.querySelectorAll("[data-research-xaxis]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      if (state.researchAnalytics) {
        renderResearchScatterSvg(state.researchAnalytics.points || [], state.researchXAxis);
      }
    });
  });

  document.getElementById("btn-load-blinding").addEventListener("click", () => loadBlindingAuditSamples());
}

async function initApp() {
  bindEvents();
  try {
    const [presetData, benchData] = await Promise.all([
      apiFetch("/api/presets"),
      apiFetch("/api/benchmarks"),
    ]);
    state.presets = presetData.presets || [];
    state.tasks = presetData.tasks || [];
    state.benchmarksCatalog = (benchData && benchData.benchmarks) || [];
    if (benchData && Array.isArray(benchData.tools) && benchData.tools.length > 0) {
      state.agenticToolsCatalog = benchData.tools;
    }
    if (Array.isArray(presetData.valid_providers)) {
      state.validProviders = presetData.valid_providers;
    }
    if (presetData.provider_catalog && typeof presetData.provider_catalog === "object") {
      state.providerCatalog = presetData.provider_catalog;
    }
    if (presetData.model_quota_hints && typeof presetData.model_quota_hints === "object") {
      state.modelQuotaHints = presetData.model_quota_hints;
    }
    if (typeof presetData.default_gcp_project === "string") {
      state.defaultGcpProject = presetData.default_gcp_project;
    }
    renderModelsDiscoveryStatus({ default_gcp_project: state.defaultGcpProject, live_providers_count: 0 });
    if (state.presets.length > 0) {
      selectPreset("default");
    }
    fetchAvailableModels(false);
    await refreshRunsList(false);
    if (state.runs.length > 0) {
      const preferred =
        state.runs.find((r) => r.run_id === "verify-agentic") ||
        state.runs.find((r) => r.status === "completed") ||
        state.runs[0];
      state.resultsRunId = preferred.run_id;
      state.monitorRunId = preferred.run_id;
      populateResultsRunSelector();
    }
  } catch (err) {
    showBanner(`Dashboard initialization error: ${err.message}`, "error");
  }

  // Lightweight 2s polling loop when Tab 2 is active or any background run is active
  state.monitorTimer = setInterval(() => {
    const anyRunning = state.runs.some((r) => r.status === "running");
    if (state.activeTab === "monitor" || anyRunning) {
      refreshRunsList(state.activeTab === "monitor");
    }
  }, 2000);
}

initApp();

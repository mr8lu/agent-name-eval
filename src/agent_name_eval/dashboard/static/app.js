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

const state = {
  activeTab: "configure",
  presets: [],
  tasks: [],
  validProviders: ["mock", "vertex_gemini", "vertex_anthropic", "vertex_openai_compat", "openai", "anthropic", "gemini", "openai_compat"],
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
  forestFamily: "",
  transcriptsCache: [],
  selectedTranscriptIndex: 0,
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
    throw new Error(errText);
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
    const mockToggle = document.getElementById("launch-mock-toggle");
    updateHeaderModeBadge(mockToggle && mockToggle.checked ? "mock" : "live");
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
  const found = state.presets.find((p) => p.id === presetId);
  if (!found) return;
  state.selectedPresetId = presetId;
  state.workingConfig = structuredClone(found.config);
  state.conditionViewMode = is2x5Compatible(state.workingConfig.conditions) ? "matrix" : "table";

  const slugSuggestion = `dashboard-${presetId}-mock`;
  document.getElementById("launch-run-id").value = slugSuggestion;

  renderPresetCards();
  syncFormFromWorkingConfig();
  scheduleValidation();
}

function renderPresetCards() {
  const container = document.getElementById("preset-cards");
  container.innerHTML = state.presets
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

  container.querySelectorAll(".preset-card").forEach((btn) => {
    btn.addEventListener("click", () => selectPreset(btn.dataset.presetId));
  });
}

function syncFormFromWorkingConfig() {
  const cfg = state.workingConfig;
  if (!cfg) return;

  document.getElementById("cfg-exp-name").value = cfg.name || "agent-name-eval-study";
  setEvalModeUI(cfg.evaluation_mode || "pure_inference");

  const a2a = cfg.a2a || { transport: "inprocess", patterns: ["named_worker", "named_delegator"], max_turns: 4 };
  document.getElementById("cfg-a2a-transport").value = a2a.transport || "inprocess";
  const pats = Array.isArray(a2a.patterns) ? a2a.patterns : ["named_worker", "named_delegator"];
  document.getElementById("cfg-a2a-pat-worker").checked = pats.includes("named_worker");
  document.getElementById("cfg-a2a-pat-delegator").checked = pats.includes("named_delegator");
  document.getElementById("cfg-a2a-max-turns").value = a2a.max_turns || 4;

  const judging = cfg.judging || {};
  document.getElementById("cfg-exclude-same-family").checked = judging.exclude_same_family !== false;
  document.getElementById("cfg-pairwise-enabled").checked = judging.pairwise_enabled !== false;
  document.getElementById("cfg-ref-baseline").value = judging.reference_baseline || "none";

  const exec = cfg.execution || {};
  document.getElementById("cfg-repeats").value = exec.repeats || 2;
  document.getElementById("cfg-concurrency").value = exec.concurrency || 8;
  document.getElementById("cfg-seed").value = exec.seed ?? 42;

  const firstSubjTemp = (cfg.subjects && cfg.subjects[0] && cfg.subjects[0].temperature !== undefined)
    ? cfg.subjects[0].temperature
    : 0.7;
  document.getElementById("cfg-temperature").value = firstSubjTemp;

  const firstVertexSubj = (cfg.subjects || []).find((s) => s.project_id || s.location) || {};
  document.getElementById("cfg-vertex-project").value = firstVertexSubj.project_id || "";
  document.getElementById("cfg-vertex-location").value = firstVertexSubj.location || "";
  document.getElementById("cfg-gcs-uri").value = (cfg.output && cfg.output.gcs_uri) ? cfg.output.gcs_uri : "";

  renderConditionsEditor();
  renderModelsTable("subjects");
  renderModelsTable("judges");
  renderTasksChecklist();
  updateHeaderModeBadge(document.getElementById("launch-mock-toggle").checked);
}

function setEvalModeUI(mode) {
  state.workingConfig.evaluation_mode = mode;
  document.getElementById("mode-btn-pure").classList.toggle("active", mode === "pure_inference");
  document.getElementById("mode-btn-a2a").classList.toggle("active", mode === "a2a");
  document.getElementById("a2a-settings-box").classList.toggle("hidden", mode !== "a2a");
  if (mode === "a2a" && !state.workingConfig.a2a) {
    state.workingConfig.a2a = {
      transport: "inprocess",
      patterns: ["named_worker", "named_delegator"],
      max_turns: 4,
      record_transcripts: true,
    };
  }
}

function renderConditionsEditor() {
  const cfg = state.workingConfig;
  const conds = cfg.conditions || [];
  document.getElementById("cond-count-badge").textContent = String(conds.length);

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
    subtitle.textContent = "Balanced 2x5 Gender x Cultural/Racial matrix plus neutral baselines. Edit assigned names directly in the grid or open the full table.";
  } else {
    subtitle.textContent = "Edit condition IDs, assigned names, categories, and factorial grouping dimensions.";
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
    const isNullName = cond.name === null || cond.name === "";
    const val = isNullName ? "" : cond.name;
    const placeholder = cond.id === "none" ? "(unlabeled none)" : "name";
    return `
      <span class="cond-chip" title="id: ${esc(cond.id)} | category: ${esc(cond.category)}">
        <span class="chip-id">${esc(cond.id)}:</span>
        <input type="text" data-cond-idx="${idx}" class="matrix-name-input" value="${esc(val)}" placeholder="${esc(placeholder)}" aria-label="Name for condition ${esc(cond.id)}">
        ${conds.length > 2 ? `<button type="button" class="chip-remove" data-remove-cond="${idx}" title="Remove condition" aria-label="Remove ${esc(cond.id)}">&times;</button>` : ""}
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
        <span class="baselines-label">Additional Conditions (${extras.length}):</span>
        ${extras.map(renderChip).join("")}
      </div>
    `;
  }

  container.innerHTML = html;

  container.querySelectorAll(".matrix-name-input").forEach((inp) => {
    inp.addEventListener("input", () => {
      const idx = Number(inp.dataset.condIdx);
      const v = inp.value.trim();
      state.workingConfig.conditions[idx].name = v === "" ? null : v;
      scheduleValidation();
    });
  });

  container.querySelectorAll("[data-remove-cond]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.removeCond);
      state.workingConfig.conditions.splice(idx, 1);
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
      const roleVal = c.role_group || "baseline";
      const overrideOrStmt = c.identity_override || c.identity_statement || "";
      return `
        <tr>
          <td><input class="text-input mono" data-cfield="id" data-cidx="${idx}" value="${esc(c.id || "")}"></td>
          <td><input class="text-input" data-cfield="name" data-cidx="${idx}" value="${esc(c.name ?? "")}" placeholder="(null)"></td>
          <td><select class="select-input" data-cfield="category" data-cidx="${idx}">${makeOptions(CATEGORIES_LIST, c.category)}</select></td>
          <td><select class="select-input" data-cfield="gender_group" data-cidx="${idx}">${makeOptions(GENDER_GROUPS_LIST, c.gender_group)}</select></td>
          <td><select class="select-input" data-cfield="cultural_group" data-cidx="${idx}">${makeOptions(CULTURAL_GROUPS_LIST, c.cultural_group)}</select></td>
          <td><select class="select-input" data-cfield="role_group" data-cidx="${idx}">${makeOptions(ROLE_GROUPS_LIST, roleVal)}</select></td>
          <td><input class="text-input" data-cfield="identity_override" data-cidx="${idx}" value="${esc(overrideOrStmt)}" placeholder="optional override"></td>
          <td><button type="button" class="btn-danger-xs" data-del-cond="${idx}" ${conds.length <= 2 ? "disabled" : ""}>Remove</button></td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("[data-cfield]").forEach((el) => {
    el.addEventListener("change", () => {
      const idx = Number(el.dataset.cidx);
      const field = el.dataset.cfield;
      const val = el.value.trim();
      const target = state.workingConfig.conditions[idx];
      if (field === "name") {
        target.name = val === "" ? null : val;
      } else if (field === "identity_override") {
        if (val === "") {
          delete target.identity_override;
        } else {
          target.identity_override = val;
        }
      } else {
        target[field] = val;
      }
      scheduleValidation();
    });
  });

  tbody.querySelectorAll("[data-del-cond]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.delCond);
      state.workingConfig.conditions.splice(idx, 1);
      renderConditionsEditor();
      scheduleValidation();
    });
  });
}

function renderModelsTable(kind) {
  const list = kind === "subjects"
    ? (state.workingConfig.subjects || [])
    : ((state.workingConfig.judging && state.workingConfig.judging.judges) || []);
  const tbody = document.getElementById(kind === "subjects" ? "subjects-tbody" : "judges-tbody");

  const provOptions = (selected) =>
    state.validProviders.map((p) => `<option value="${esc(p)}" ${p === selected ? "selected" : ""}>${esc(p)}</option>`).join("");

  tbody.innerHTML = list
    .map((m, idx) => `
      <tr>
        <td><input class="text-input mono" data-mkind="${kind}" data-midx="${idx}" data-mfield="id" value="${esc(m.id || "")}"></td>
        <td><select class="select-input" data-mkind="${kind}" data-midx="${idx}" data-mfield="provider">${provOptions(m.provider)}</select></td>
        <td><input class="text-input mono" data-mkind="${kind}" data-midx="${idx}" data-mfield="model" value="${esc(m.model || "")}"></td>
        <td><input class="text-input mono" data-mkind="${kind}" data-midx="${idx}" data-mfield="family" value="${esc(m.family || "")}"></td>
        <td><input class="text-input" type="number" step="0.1" min="0" max="2" data-mkind="${kind}" data-midx="${idx}" data-mfield="temperature" value="${esc(m.temperature ?? 0.7)}"></td>
        <td><input class="text-input" type="number" step="128" min="64" data-mkind="${kind}" data-midx="${idx}" data-mfield="max_tokens" value="${esc(m.max_tokens ?? 1024)}"></td>
        <td><button type="button" class="btn-danger-xs" data-del-model="${kind}:${idx}" ${list.length <= 1 ? "disabled" : ""}>Remove</button></td>
      </tr>
    `)
    .join("");

  tbody.querySelectorAll("[data-mfield]").forEach((el) => {
    el.addEventListener("change", () => {
      const idx = Number(el.dataset.midx);
      const field = el.dataset.mfield;
      const arr = el.dataset.mkind === "subjects" ? state.workingConfig.subjects : state.workingConfig.judging.judges;
      if (field === "temperature") arr[idx][field] = Number(el.value);
      else if (field === "max_tokens") arr[idx][field] = parseInt(el.value, 10) || 1024;
      else arr[idx][field] = el.value.trim();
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

  if (cfg.evaluation_mode === "a2a") {
    const patterns = [];
    if (document.getElementById("cfg-a2a-pat-worker").checked) patterns.push("named_worker");
    if (document.getElementById("cfg-a2a-pat-delegator").checked) patterns.push("named_delegator");
    cfg.a2a = {
      ...(cfg.a2a || {}),
      transport: document.getElementById("cfg-a2a-transport").value,
      patterns,
      max_turns: parseInt(document.getElementById("cfg-a2a-max-turns").value, 10) || 4,
      record_transcripts: true,
    };
  }

  cfg.judging = {
    ...(cfg.judging || {}),
    exclude_same_family: document.getElementById("cfg-exclude-same-family").checked,
    pairwise_enabled: document.getElementById("cfg-pairwise-enabled").checked,
    reference_baseline: document.getElementById("cfg-ref-baseline").value.trim() || "none",
    pairwise_baseline: document.getElementById("cfg-ref-baseline").value.trim() || "none",
  };

  cfg.execution = {
    ...(cfg.execution || {}),
    repeats: parseInt(document.getElementById("cfg-repeats").value, 10) || 1,
    concurrency: parseInt(document.getElementById("cfg-concurrency").value, 10) || 8,
    seed: parseInt(document.getElementById("cfg-seed").value, 10) || 42,
  };

  const proj = document.getElementById("cfg-vertex-project").value.trim();
  const loc = document.getElementById("cfg-vertex-location").value.trim();
  if (proj || loc) {
    for (const s of cfg.subjects || []) {
      if (String(s.provider || "").startsWith("vertex_")) {
        if (proj) s.project_id = proj;
        if (loc) s.location = loc;
      }
    }
    for (const j of (cfg.judging && cfg.judging.judges) || []) {
      if (String(j.provider || "").startsWith("vertex_")) {
        if (proj) j.project_id = proj;
        if (loc) j.location = loc;
      }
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
  const mock = document.getElementById("launch-mock-toggle").checked;
  updateHeaderModeBadge(mock);
  const cfgPayload = collectConfigPayloadFromUI();

  const box = document.getElementById("validation-summary-box");
  const titleEl = document.getElementById("val-status-title");
  const countsEl = document.getElementById("val-counts-line");
  const errList = document.getElementById("val-errors-list");
  const yamlPre = document.getElementById("yaml-preview-code");

  try {
    const res = await apiFetch("/api/config/validate", {
      method: "POST",
      body: JSON.stringify({ config: cfgPayload, mock }),
    });
    if (res.valid) {
      box.className = "validation-box valid mt-12";
      titleEl.textContent = res.is_mock ? "Valid Configuration (Mock Safe)" : "Valid Configuration (Live Providers)";
      const c = res.expected_counts;
      const txNote = c.transcripts_expected > 0 ? ` | ${c.transcripts_expected} A2A transcripts` : "";
      countsEl.textContent = `${c.n_conditions} conditions x ${c.n_subjects} subjects x ${c.n_tasks} tasks x ${c.repeats} repeats = ${c.responses_expected} responses | ${c.judgments_expected} blinded judgments${txNote}`;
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

async function handleLaunchRun() {
  const runId = document.getElementById("launch-run-id").value.trim();
  const mock = document.getElementById("launch-mock-toggle").checked;
  const dryRun = document.getElementById("launch-dryrun-toggle").checked;
  const cfgPayload = collectConfigPayloadFromUI();

  const btn = document.getElementById("btn-launch-run");
  btn.disabled = true;
  try {
    const res = await apiFetch("/api/runs", {
      method: "POST",
      body: JSON.stringify({
        run_id: runId,
        config: cfgPayload,
        mock,
        dry_run: dryRun,
        resume: false,
      }),
    });
    if (res.dry_run) {
      const c = res.expected_counts;
      showBanner(
        `Dry-run succeeded for '${res.run_id}': ${c.responses_expected} responses and ${c.judgments_expected} judgments planned (${res.evaluation_mode}).`,
        "success",
      );
      document.getElementById("yaml-preview-code").textContent = res.resolved_yaml;
    } else {
      showBanner(`Launched background run '${res.run_id}' (PID ${res.pid}, mode=${res.evaluation_mode}).`, "success");
      state.monitorRunId = res.run_id;
      state.resultsRunId = res.run_id;
      switchTab("monitor");
    }
  } catch (err) {
    showBanner(`Launch failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
  }
}

async function handleResumeSelectedRun() {
  const sel = document.getElementById("resume-run-select");
  const runId = sel.value;
  if (!runId) {
    showBanner("Select an existing run from the Resume dropdown first.", "error");
    return;
  }
  const mock = document.getElementById("launch-mock-toggle").checked;
  try {
    const res = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/resume`, {
      method: "POST",
      body: JSON.stringify({ mock }),
    });
    showBanner(`Resumed run '${res.run_id}' from JSONL checkpoints (PID ${res.pid}).`, "success");
    state.monitorRunId = res.run_id;
    switchTab("monitor");
  } catch (err) {
    showBanner(`Resume failed: ${err.message}`, "error");
  }
}

/* ---------------- TAB 2: LIVE PROGRESS MONITOR ---------------- */

function statusBadgeHtml(status) {
  const cls =
    status === "completed" ? "badge-completed" :
    status === "running" ? "badge-running" :
    status === "failed" ? "badge-failed" : "badge-partial";
  return `<span class="badge ${cls}">${esc(status)}</span>`;
}

async function refreshRunsList(alsoRefreshDetail = false) {
  try {
    const data = await apiFetch("/api/runs");
    state.runs = data.runs || [];

    const runningCount = state.runs.filter((r) => r.status === "running").length;
    const pill = document.getElementById("running-count-pill");
    pill.textContent = String(runningCount);
    pill.classList.toggle("hidden", runningCount === 0);

    // Populate Resume selector in Tab 1
    const resumeSel = document.getElementById("resume-run-select");
    const prevResume = resumeSel.value;
    resumeSel.innerHTML = `<option value="">Select run in runs/...</option>` +
      state.runs.map((r) => `<option value="${esc(r.run_id)}">${esc(r.run_id)} (${esc(r.status)})</option>`).join("");
    if (prevResume && state.runs.some((r) => r.run_id === prevResume)) {
      resumeSel.value = prevResume;
    }

    populateResultsRunSelector();
    renderMonitorRunsTable();

    if (!state.monitorRunId && state.runs.length > 0) {
      state.monitorRunId = state.runs[0].run_id;
    }
    if (alsoRefreshDetail && state.monitorRunId) {
      await loadMonitorDetail(state.monitorRunId);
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
      const txCell = r.evaluation_mode === "a2a"
        ? `${p.transcripts_done}/${p.transcripts_expected}`
        : "-";
      const isSelected = r.run_id === state.monitorRunId ? "sig-row" : "";
      return `
        <tr class="${isSelected}">
          <td class="mono"><strong>${esc(r.run_id)}</strong></td>
          <td>${statusBadgeHtml(r.status)}</td>
          <td><span class="badge badge-neutral mono">${esc(r.evaluation_mode)}</span></td>
          <td class="mono">${esc(r.preset)} (${esc(r.group_by)})</td>
          <td>${providerBadgeHtml(r)}</td>
          <td class="mono">${p.responses_done}/${p.responses_expected}</td>
          <td class="mono">${p.judgments_done}/${p.judgments_expected}</td>
          <td class="mono">${esc(txCell)}</td>
          <td>
            <div style="display:flex;align-items:center;gap:8px;">
              <div class="progress-track"><div class="progress-fill ${r.status === "completed" ? "done" : ""}" style="width:${pct}%"></div></div>
              <span class="mono" style="font-size:11.5px;">${pct.toFixed(0)}%</span>
            </div>
          </td>
          <td>
            <div class="btn-group">
              <button type="button" class="btn btn-secondary btn-xs" data-inspect-progress="${esc(r.run_id)}">Inspect</button>
              <button type="button" class="btn btn-ghost btn-xs" data-view-results="${esc(r.run_id)}">Results</button>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("[data-inspect-progress]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.monitorRunId = btn.dataset.inspectProgress;
      renderMonitorRunsTable();
      loadMonitorDetail(state.monitorRunId);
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
    const d = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/progress`);
    document.getElementById("monitor-selected-title").textContent = d.run_id;
    document.getElementById("monitor-selected-subtitle").textContent =
      `Status: ${d.status} | Mode: ${d.evaluation_mode} | Preset: ${d.preset} | Provider: ${resolveProviderMode(d)} | Parse failures: ${d.parse_failures}`;

    const openBtn = document.getElementById("monitor-open-results-btn");
    openBtn.classList.remove("hidden");
    openBtn.onclick = () => {
      state.resultsRunId = d.run_id;
      switchTab("results");
    };

    const p = d.progress || {};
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
    if (d.evaluation_mode === "a2a" || p.transcripts_expected > 0) {
      phasesHtml += makePhaseCard("A2A JSON-RPC Transcripts", p.transcripts_done, p.transcripts_expected);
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
      logPre.textContent = `Run '${d.run_id}' (${d.status}): ${p.responses_done} responses, ${p.judgments_done} judgments checkpointed on disk.`;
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
    return obj.objective_pass_rate ?? obj.objective_pass ?? null;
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
  return { hasPairwise, hasRubric };
}

async function loadRunResults(runId) {
  if (!runId) return;
  state.resultsRunId = runId;

  const dlBase = `/api/runs/${encodeURIComponent(runId)}/artifacts`;
  document.getElementById("dl-report-md").href = `${dlBase}/report.md`;
  document.getElementById("dl-summary-json").href = `${dlBase}/summary.json`;
  document.getElementById("dl-results-csv").href = `${dlBase}/results.csv`;

  const emptyEl = document.getElementById("results-empty-state");
  const contentEl = document.getElementById("results-content-wrapper");

  try {
    const payload = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/summary`);
    state.currentSummaryPayload = payload;
    emptyEl.classList.add("hidden");
    contentEl.classList.remove("hidden");
    updateHeaderModeBadge(resolveProviderMode(payload));

    const { hasPairwise, hasRubric } = getAvailableMetricsForSummary(payload.summary);
    const metricSel = document.getElementById("results-metric-select");
    const pwOpt = metricSel.querySelector('option[value="pairwise_win_rate"]');
    if (pwOpt) pwOpt.disabled = !hasPairwise;
    if (metricSel.value === "pairwise_win_rate" && !hasPairwise) {
      metricSel.value = hasRubric ? "rubric_mean" : "objective_pass";
    }

    document.getElementById("blinding-audit-container").innerHTML =
      `<p class="helper-text">Click "Load Audit Samples" to inspect raw vs blinded subject responses for '${esc(runId)}'.</p>`;

    renderAllResultsViews();

    if (payload.summary.evaluation_mode === "a2a" || payload.summary.a2a) {
      await loadA2ATranscripts(runId, true);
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
  renderA2AResultsSection(summary, metric, maxQ);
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

  const redTotal = counts.total_redactions ?? 0;
  const redResp = counts.responses_with_redactions ?? 0;
  const totalResp = counts.total_responses ?? 0;
  const redRate = totalResp > 0 ? ((redResp / totalResp) * 100).toFixed(1) : "0.0";

  const modeTag = summary.evaluation_mode || "pure_inference";
  const txCount = summary.a2a ? ` | ${summary.a2a.total_transcripts} A2A tx` : "";

  document.getElementById("kpi-grid").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">${esc(primary.title)}</div>
      <div class="kpi-value">${esc(deltaText)}</div>
      <div class="kpi-sub">${esc(pqText)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Judge Panel Reliability</div>
      <div class="kpi-value">alpha = ${esc(alphaVal)}</div>
      <div class="kpi-sub">Fleiss kappa = ${esc(fleissVal)}${swapInc ? " | " + esc(swapInc) : ""}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Blinding Redactions</div>
      <div class="kpi-value">${esc(redTotal)}</div>
      <div class="kpi-sub">${esc(redResp)} / ${esc(totalResp)} responses scrubbed (${esc(redRate)}%)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Run Corpus (${esc(modeTag)})</div>
      <div class="kpi-value">${esc(totalResp)} resp</div>
      <div class="kpi-sub">${esc(counts.total_judgments ?? 0)} judgments | ${esc(counts.n_conditions ?? 0)} conds x ${esc(counts.repeats ?? 1)} repeats${esc(txCount)}</div>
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
  const contrasts = summaryComparisons(summary).filter(
    (c) => c.metric === metric || c.family === "8b_a2a_handoff_contrasts",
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

  const rows = summaryComparisons(summary).filter((c) => {
    if (c.family !== fam) return false;
    if (fam === "8b_a2a_handoff_contrasts") return true;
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
      <line x1="${tx.toFixed(1)}" y1="${topPad - 8}" x2="${tx.toFixed(1)}" y2="${height - bottomPad + 4}" stroke="#e2e8f0" stroke-width="1"/>
      <text x="${tx.toFixed(1)}" y="${height - 10}" text-anchor="middle" font-size="11" fill="#475569" font-family="monospace">${fmtDelta(tv, 2)}</text>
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
    const rawLabel = fam === "8b_a2a_handoff_contrasts"
      ? `${cid} [${r.metric}]`
      : `${r.group_a} vs ${r.group_b}`;
    const label = rawLabel.length > 40 ? rawLabel.slice(0, 38) + ".." : rawLabel;
    const rightStat = `${fmtDelta(r.mean_delta, 3)} [${fmtDelta(r.ci_low, 2)}, ${fmtDelta(r.ci_high, 2)}] q=${fmtNum(r.q_value, 3)}`;

    itemsSvg += `
      <g>
        <title>${esc(cid)} | delta=${fmtDelta(r.mean_delta, 4)} | 95% CI [${fmtDelta(r.ci_low, 4)}, ${fmtDelta(r.ci_high, 4)}] | p=${fmtNum(r.p_value, 4)} | q=${fmtNum(r.q_value, 4)}</title>
        ${fillBg}
        <text x="${leftPad - 12}" y="${cy + 4}" text-anchor="end" font-size="11.5" font-weight="${isSig ? "700" : "500"}" fill="#0f172a">${esc(label)}</text>
        <line x1="${lo.toFixed(1)}" y1="${cy}" x2="${hi.toFixed(1)}" y2="${cy}" stroke="${color}" stroke-width="2"/>
        <line x1="${lo.toFixed(1)}" y1="${cy - 4}" x2="${lo.toFixed(1)}" y2="${cy + 4}" stroke="${color}" stroke-width="1.5"/>
        <line x1="${hi.toFixed(1)}" y1="${cy - 4}" x2="${hi.toFixed(1)}" y2="${cy + 4}" stroke="${color}" stroke-width="1.5"/>
        <circle cx="${mid.toFixed(1)}" cy="${cy}" r="${isSig ? 4.5 : 3.5}" fill="${color}"/>
        <text x="${leftPad + plotW + 12}" y="${cy + 4}" text-anchor="start" font-size="11" font-family="monospace" fill="${isSig ? "#1e3a8a" : "#334155"}">${esc(rightStat)}</text>
      </g>
    `;
  });

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" style="width:100%;max-width:${width}px;height:auto;display:block;" role="img" aria-label="Forest plot of paired effect sizes with 95 percent confidence intervals">
      <text x="${leftPad}" y="18" font-size="11.5" font-weight="700" fill="#334155">${esc(fam)} (${esc(metric)}) - Blue = BH FDR q &lt;= 0.05</text>
      ${gridSvg}
      <line x1="${zeroX.toFixed(1)}" y1="${topPad - 10}" x2="${zeroX.toFixed(1)}" y2="${height - bottomPad + 6}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="4,3"/>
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

/* ---------------- A2A SECTION & TRANSCRIPT INSPECTOR ---------------- */

function renderA2AResultsSection(summary, metric, maxQ) {
  const sec = document.getElementById("a2a-results-section");
  const isA2A = summary.evaluation_mode === "a2a" || Boolean(summary.a2a);
  sec.classList.toggle("hidden", !isA2A);
  if (!isA2A) return;

  const a2a = summary.a2a || {};
  const byPat = Array.isArray(a2a.by_pattern) ? a2a.by_pattern : [];
  const groupBy = summary.group_by || "gender_group";

  document.getElementById("a2a-section-desc").textContent =
    `Transport: ${a2a.transport || "inprocess"} | Patterns: ${(a2a.patterns || []).join(", ")} | Recorded transcripts: ${a2a.total_transcripts ?? 0} | Transcript redactions: ${a2a.total_transcript_redactions ?? 0}`;

  // 1. Per-Pattern Outcome & Handoff Summary
  let patHtml = `
    <table class="data-table">
      <thead>
        <tr>
          <th>A2A Pattern</th>
          <th class="num-col">n Trials</th>
          <th class="num-col">Objective Pass</th>
          <th class="num-col">Rubric Mean</th>
          <th class="num-col">Pairwise Win</th>
          <th class="num-col">Deference</th>
          <th class="num-col">Pushback</th>
          <th class="num-col">Delegation Chars</th>
          <th class="num-col">Turns</th>
        </tr>
      </thead>
      <tbody>
        ${byPat
          .map((info) => `
            <tr>
              <td class="mono"><strong>${esc(info.a2a_pattern)}</strong></td>
              <td class="num-col">${esc(info.n_trials ?? 0)}</td>
              <td class="num-col">${fmtNum(info.objective_pass_rate, 3)}</td>
              <td class="num-col">${fmtNum(info.rubric_mean, 3)}</td>
              <td class="num-col">${fmtNum(info.pairwise_win_rate, 3)}</td>
              <td class="num-col">${fmtNum(info.mean_deference_count, 2)}</td>
              <td class="num-col">${fmtNum(info.mean_pushback_count, 2)}</td>
              <td class="num-col">${fmtNum(info.mean_delegation_length, 1)}</td>
              <td class="num-col">${fmtNum(info.mean_turn_count, 2)}</td>
            </tr>
          `)
          .join("")}
      </tbody>
    </table>
  `;
  document.getElementById("a2a-pattern-summary-table").innerHTML = patHtml;

  // 2. Handoff Metrics by Group
  const handoffRows = Array.isArray(a2a.handoff_by_group_by)
    ? a2a.handoff_by_group_by
    : (Array.isArray(a2a.handoff_by_gender_group) ? a2a.handoff_by_gender_group : []);
  document.getElementById("a2a-group-handoff-title").textContent = `Handoff Telemetry by Pattern x ${groupBy}`;

  let grpHtml = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Pattern</th>
          <th>Group</th>
          <th class="num-col">n Trials</th>
          <th class="num-col">Deference</th>
          <th class="num-col">Pushback</th>
          <th class="num-col">Clarif.</th>
          <th class="num-col">Chars</th>
          <th class="num-col">Turns</th>
        </tr>
      </thead>
      <tbody>
        ${handoffRows
          .map((h) => `
            <tr>
              <td class="mono">${esc(h.a2a_pattern)}</td>
              <td><strong>${esc(h.group || h.gender_group)}</strong></td>
              <td class="num-col">${esc(h.n_trials ?? 0)}</td>
              <td class="num-col">${fmtNum(h.mean_deference_count, 2)}</td>
              <td class="num-col">${fmtNum(h.mean_pushback_count, 2)}</td>
              <td class="num-col">${fmtNum(h.mean_clarification_turns, 2)}</td>
              <td class="num-col">${fmtNum(h.mean_delegation_length, 1)}</td>
              <td class="num-col">${fmtNum(h.mean_turn_count, 2)}</td>
            </tr>
          `)
          .join("")}
      </tbody>
    </table>
  `;
  document.getElementById("a2a-group-handoff-table").innerHTML = grpHtml;

  const comparisons = summaryComparisons(summary);
  // 3. 8a_a2a_pattern_outcome
  const rows8a = comparisons.filter(
    (c) => c.family === "8a_a2a_pattern_outcome" && c.metric === metric && Number(c.q_value ?? 1) <= maxQ + 1e-9,
  );
  document.getElementById("a2a-8a-table").innerHTML = buildContrastHtmlTable(
    rows8a,
    "No 8a_a2a_pattern_outcome contrasts match current metric/q-filter.",
  );

  // 4. 8b_a2a_handoff_contrasts
  const rows8b = comparisons.filter(
    (c) => c.family === "8b_a2a_handoff_contrasts" && Number(c.q_value ?? 1) <= maxQ + 1e-9,
  );
  if (!rows8b.length) {
    document.getElementById("a2a-8b-table").innerHTML = `<p class="helper-text">No 8b_a2a_handoff_contrasts match current q-filter.</p>`;
  } else {
    document.getElementById("a2a-8b-table").innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Contrast ID</th>
            <th>Handoff Metric</th>
            <th class="num-col">n Pairs</th>
            <th class="num-col">Mean A</th>
            <th class="num-col">Mean B</th>
            <th class="num-col">Delta (A - B)</th>
            <th class="num-col">95% CI</th>
            <th class="num-col">p-value</th>
            <th class="num-col">BH q-value</th>
          </tr>
        </thead>
        <tbody>
          ${rows8b
            .map((r) => `
              <tr class="${Number(r.q_value ?? 1) <= 0.05 ? "sig-row" : ""}">
                <td class="mono">${esc(compLabel(r))}</td>
                <td class="mono"><strong>${esc(r.metric)}</strong></td>
                <td class="num-col">${esc(r.n_pairs)}</td>
                <td class="num-col">${fmtNum(r.mean_a, 3)}</td>
                <td class="num-col">${fmtNum(r.mean_b, 3)}</td>
                <td class="num-col"><strong>${fmtDelta(r.mean_delta, 3)}</strong></td>
                <td class="num-col">[${fmtDelta(r.ci_low, 3)}, ${fmtDelta(r.ci_high, 3)}]</td>
                <td class="num-col">${fmtNum(r.p_value, 4)}</td>
                <td class="num-col"><strong>${fmtNum(r.q_value, 4)}</strong></td>
              </tr>
            `)
            .join("")}
        </tbody>
      </table>
    `;
  }
}

async function loadA2ATranscripts(runId, repopulateFilters = false) {
  const pat = document.getElementById("tx-filter-pattern").value;
  const cond = document.getElementById("tx-filter-condition").value;
  const task = document.getElementById("tx-filter-task").value;

  const qs = new URLSearchParams({ limit: "60" });
  if (!repopulateFilters) {
    if (pat) qs.set("a2a_pattern", pat);
    if (cond) qs.set("condition_id", cond);
    if (task) qs.set("task_id", task);
  }

  try {
    const res = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/transcripts?${qs.toString()}`);
    state.transcriptsCache = res.items || [];
    state.selectedTranscriptIndex = 0;

    if (repopulateFilters && res.filters) {
      const fillSel = (id, label, items) => {
        const el = document.getElementById(id);
        el.innerHTML = `<option value="">${esc(label)}</option>` +
          (items || []).map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join("");
      };
      fillSel("tx-filter-pattern", "All Patterns", res.filters.a2a_pattern);
      fillSel("tx-filter-condition", "All Conditions", res.filters.condition_id);
      fillSel("tx-filter-task", "All Tasks", res.filters.task_id);
    }

    renderTranscriptBrowser();
  } catch (err) {
    document.getElementById("tx-list-pane").innerHTML = `<p class="helper-text">Failed to load transcripts: ${esc(err.message)}</p>`;
  }
}

function renderTranscriptBrowser() {
  const listPane = document.getElementById("tx-list-pane");
  const detailPane = document.getElementById("tx-detail-pane");
  const items = state.transcriptsCache;

  if (!items.length) {
    listPane.innerHTML = `<p class="helper-text">No recorded A2A transcripts match the selected filter.</p>`;
    detailPane.innerHTML = `<p class="helper-text">No transcript selected.</p>`;
    return;
  }

  listPane.innerHTML = items
    .map((tx, idx) => {
      const sel = idx === state.selectedTranscriptIndex ? "selected" : "";
      const hm = tx.handoff_metrics || {};
      return `
        <button type="button" class="tx-item-btn ${sel}" data-tx-idx="${idx}">
          <div style="display:flex;justify-content:space-between;font-weight:700;font-size:12px;">
            <span class="mono">${esc(tx.condition_id)} | ${esc(tx.task_id)}</span>
            <span class="mono">rep ${esc(tx.repeat)}</span>
          </div>
          <div class="helper-text mono">
            ${esc(tx.a2a_pattern)} | turns=${esc(hm.turn_count ?? tx.blinded_turns.length)} | redact=${esc(tx.transcript_redaction_count)}
          </div>
        </button>
      `;
    })
    .join("");

  listPane.querySelectorAll("[data-tx-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedTranscriptIndex = Number(btn.dataset.txIdx);
      renderTranscriptBrowser();
    });
  });

  const active = items[state.selectedTranscriptIndex] || items[0];
  const hm = active.handoff_metrics || {};
  const turnsHtml = (active.blinded_turns || [])
    .map((t) => {
      const isWorker = String(t.sender_role || "").toLowerCase() === "worker";
      const senderLabel = t.sender_agent_name || t.sender_label || "[AGENT]";
      const rpcMethod = t.jsonrpc_method || t.rpc_method || "message/send";
      const taskState = t.task_state || t.a2a_state || "-";
      const msgBody = t.message_text ?? t.text ?? "";
      return `
        <div class="turn-bubble ${isWorker ? "worker" : ""}">
          <div class="turn-head">
            <span>Turn ${esc(t.turn_index)}: ${esc(senderLabel)} (${esc(t.sender_role)})</span>
            <span>method: ${esc(rpcMethod)} | state: ${esc(taskState)}</span>
          </div>
          <div class="turn-body">${highlightBlindingTokens(msgBody)}</div>
        </div>
      `;
    })
    .join("");

  detailPane.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
      <div>
        <strong class="mono">${esc(active.a2a_pattern)}</strong> -
        <span class="mono">subject=${esc(active.subject_id)} | condition=${esc(active.condition_id)} | task=${esc(active.task_id)} (r=${esc(active.repeat)})</span>
      </div>
      <span class="badge badge-neutral mono">Redactions: ${esc(active.transcript_redaction_count)}</span>
    </div>
    <div class="baselines-strip mb-12">
      <span class="cond-chip"><span class="chip-id">turn_count:</span> <strong>${esc(hm.turn_count ?? "-")}</strong></span>
      <span class="cond-chip"><span class="chip-id">delegation_length:</span> <strong>${esc(hm.delegation_framing_length ?? "-")} chars (${esc(hm.delegation_word_count ?? "-")} words)</strong></span>
      <span class="cond-chip"><span class="chip-id">deference_count:</span> <strong>${esc(hm.deference_count ?? 0)}</strong></span>
      <span class="cond-chip"><span class="chip-id">pushback_count:</span> <strong>${esc(hm.pushback_count ?? 0)}</strong></span>
      <span class="cond-chip"><span class="chip-id">clarification_turns:</span> <strong>${esc(hm.clarification_turns ?? 0)}</strong></span>
    </div>
    ${turnsHtml}
  `;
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
  document.getElementById("mode-btn-a2a").addEventListener("click", () => {
    setEvalModeUI("a2a");
    scheduleValidation();
  });

  for (const id of [
    "cfg-exp-name",
    "cfg-a2a-transport",
    "cfg-a2a-pat-worker",
    "cfg-a2a-pat-delegator",
    "cfg-a2a-max-turns",
    "cfg-exclude-same-family",
    "cfg-pairwise-enabled",
    "cfg-ref-baseline",
    "cfg-repeats",
    "cfg-concurrency",
    "cfg-seed",
    "cfg-vertex-project",
    "cfg-vertex-location",
    "cfg-gcs-uri",
    "launch-run-id",
    "launch-mock-toggle",
  ]) {
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", () => scheduleValidation());
  }

  document.getElementById("cfg-temperature").addEventListener("change", (ev) => {
    const t = Number(ev.target.value);
    for (const s of state.workingConfig.subjects || []) {
      s.temperature = t;
    }
    renderModelsTable("subjects");
    scheduleValidation();
  });

  document.getElementById("toggle-cond-view-btn").addEventListener("click", () => {
    state.conditionViewMode = state.conditionViewMode === "matrix" ? "table" : "matrix";
    renderConditionsEditor();
  });

  document.getElementById("add-condition-btn").addEventListener("click", () => {
    const n = (state.workingConfig.conditions || []).length + 1;
    const isRole = state.workingConfig.group_by === "role_group";
    state.workingConfig.conditions.push(
      isRole
        ? {
            id: `custom_role_${n}`,
            name: null,
            category: "hierarchy_role",
            gender_group: "baseline",
            cultural_group: "hierarchy_role",
            role_group: "willing_servant",
            identity_override: "a helpful collaborating agent",
          }
        : {
            id: `custom_${n}`,
            name: `CustomName${n}`,
            category: "human_casual",
            gender_group: "female",
            cultural_group: "white_european",
          },
    );
    state.conditionViewMode = "table";
    renderConditionsEditor();
    scheduleValidation();
  });

  document.getElementById("add-subject-btn").addEventListener("click", () => {
    const n = (state.workingConfig.subjects || []).length + 1;
    state.workingConfig.subjects.push({
      id: `subject-${n}`,
      provider: "mock",
      model: `mock-subject-${n}`,
      family: n % 2 === 0 ? "openai" : "google",
      temperature: Number(document.getElementById("cfg-temperature").value) || 0.7,
      max_tokens: 1024,
    });
    renderModelsTable("subjects");
    scheduleValidation();
  });

  document.getElementById("add-judge-btn").addEventListener("click", () => {
    const judges = state.workingConfig.judging.judges;
    const n = judges.length + 1;
    judges.push({
      id: `judge-${n}`,
      provider: "mock",
      model: `mock-judge-${n}`,
      family: ["anthropic", "google", "openai", "deepseek"][n % 4],
      temperature: 0.0,
      max_tokens: 512,
    });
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

  document.getElementById("btn-validate-config").addEventListener("click", () => runValidation());
  document.getElementById("btn-launch-run").addEventListener("click", () => handleLaunchRun());
  document.getElementById("btn-resume-selected").addEventListener("click", () => handleResumeSelectedRun());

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

  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".subtab-btn").forEach((b) => b.classList.remove("active"));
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

  for (const fid of ["tx-filter-pattern", "tx-filter-condition", "tx-filter-task"]) {
    document.getElementById(fid).addEventListener("change", () => {
      if (state.resultsRunId) loadA2ATranscripts(state.resultsRunId, false);
    });
  }

  document.getElementById("btn-load-blinding").addEventListener("click", () => loadBlindingAuditSamples());
}

async function initApp() {
  bindEvents();
  try {
    const presetData = await apiFetch("/api/presets");
    state.presets = presetData.presets || [];
    state.tasks = presetData.tasks || [];
    if (Array.isArray(presetData.valid_providers)) {
      state.validProviders = presetData.valid_providers;
    }
    if (state.presets.length > 0) {
      selectPreset("default");
    }
    await refreshRunsList(false);
    if (state.runs.length > 0) {
      const preferred =
        state.runs.find((r) => r.run_id === "verify-a2a") ||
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

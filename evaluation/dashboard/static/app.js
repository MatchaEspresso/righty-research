const state = {
  status: null,
  sessionId: null,
  report: null,
  job: null,
  caseFilter: "problems",
  selectedCase: null,
};

const elements = {
  sessionSelect: document.querySelector("#sessionSelect"),
  runButton: document.querySelector("#runButton"),
  runStatusDot: document.querySelector("#runStatusDot"),
  runStatusTitle: document.querySelector("#runStatusTitle"),
  runStatusMessage: document.querySelector("#runStatusMessage"),
  runProgress: document.querySelector("#runProgress"),
  runProgressText: document.querySelector("#runProgressText"),
  generatedAt: document.querySelector("#generatedAt"),
  pipelineCards: document.querySelector("#pipelineCards"),
  latencyContent: document.querySelector("#latencyContent"),
  calibrationContent: document.querySelector("#calibrationContent"),
  safetyContent: document.querySelector("#safetyContent"),
  ablationRows: document.querySelector("#ablationRows"),
  caseList: document.querySelector("#caseList"),
  caseVideo: document.querySelector("#caseVideo"),
  videoPlaceholder: document.querySelector("#videoPlaceholder"),
  caseDetailCopy: document.querySelector("#caseDetailCopy"),
  limitationsList: document.querySelector("#limitationsList"),
  toast: document.querySelector("#toast"),
};

const providerNames = { vision_2d: "Vision 2D", vision_3d: "Vision 3D" };
const providerDescriptions = {
  vision_2d: "Image-plane head position normalized by shoulder width",
  vision_3d: "Camera-relative 3D head position normalized by shoulder width",
};
const variantNames = {
  raw: "Raw",
  filter_only: "Filter only",
  gates_only: "Gates only",
  full: "Full",
};
const outcomeNames = {
  correct: "Correct feedback",
  incorrect: "Wrong feedback",
  safe_rejection: "Safe rejection",
  unsafe_feedback: "Unsafe feedback",
  abstained_usable: "Withheld usable feedback",
  missing_event: "Shot event missed",
};

async function request(url, options) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}

async function initialize() {
  try {
    state.status = await request("/api/status");
    renderLabels(state.status.labels);
    renderCalibration(state.status.calibration);
    renderSessions(state.status.sessions);
    const firstReady = state.status.sessions.find((session) => session.ready) || state.status.sessions[0];
    if (!firstReady) {
      setRunStatus("error", "No labeled dataset", "Use the labeler to import and label a capture first.");
      elements.runButton.disabled = true;
      return;
    }
    state.sessionId = firstReady.session_id;
    elements.sessionSelect.value = state.sessionId;
    elements.runButton.disabled = !firstReady.ready;
    if (firstReady.has_report) await loadReport();
    else setRunStatus("ready", "Ready to replay", `${firstReady.label_count} labels and ${firstReady.shot_count} review clips found.`);
    if (state.status.active_job) resumeJob(state.status.active_job);
  } catch (error) {
    setRunStatus("error", "Could not load evaluation", error.message);
    showToast(error.message);
  }
}

function renderSessions(sessions) {
  elements.sessionSelect.innerHTML = sessions.map((session) =>
    `<option value="${escapeHtml(session.session_id)}">${escapeHtml(session.display_name)} · ${session.label_count} labels${session.ready ? "" : " · incomplete"}</option>`
  ).join("");
}

function renderLabels(labels) {
  document.querySelector("#totalLabels").textContent = labels.total;
  document.querySelector("#usableLabels").textContent = labels.usable;
  document.querySelector("#shiftedLabels").textContent = labels.shifted;
  document.querySelector("#noShiftLabels").textContent = labels.no_shift;
  document.querySelector("#unusableLabels").textContent = labels.unusable;
  document.querySelector("#datasetCaption").textContent = `${labels.shifted} shifted, ${labels.no_shift} no-shift, and ${labels.unusable} unreliable attempts.`;
}

function renderCalibration(calibration) {
  if (!calibration?.recommended?.vision_2d) {
    elements.calibrationContent.className = "empty-copy";
    elements.calibrationContent.textContent = "No threshold calibration report yet.";
    return;
  }
  const recommendation = calibration.recommended.vision_2d;
  const row = calibration.full_rows.vision_2d;
  const validation = row.randomized_validation;
  elements.calibrationContent.className = "calibration-grid";
  elements.calibrationContent.innerHTML = `
    ${miniStat("Production provider", "Vision 2D")}
    ${miniStat("Calibrated threshold", `${Number(recommendation.shift_threshold_sw).toFixed(3)} SW`)}
    ${miniStat("Old threshold", `${Number(calibration.method.baseline_threshold_sw).toFixed(3)} SW`)}
    ${miniStat("All-data balanced accuracy", formatPct(row.all_data_optimum.balanced_accuracy))}
    ${miniStat("Randomized test mean", formatPct(validation.test_balanced_accuracy.mean))}
    <p class="calibration-note">The final 2D threshold uses all ${calibration.dataset.usable_shots} usable shots. Repeated stratified random splits are a stability check only. Vision 3D remains evaluation-only because its tuned validation underperformed the unchanged baseline.</p>`;
}

async function loadReport() {
  try {
    state.report = await request(`/api/report?session_id=${encodeURIComponent(state.sessionId)}`);
    renderReport();
    setRunStatus("ready", "Evaluation complete", `${state.report.diagnostics.events_detected} of ${state.report.diagnostics.shots_processed} attempt events detected.`);
  } catch (error) {
    state.report = null;
    clearReport();
    setRunStatus("ready", "Ready to replay", "No report exists for this dataset yet.");
  }
}

function renderReport() {
  const report = state.report;
  renderLabels(report.dataset);
  elements.generatedAt.textContent = `Report ${formatDate(report.generated_at)}`;
  renderPipelines(report.rows.filter((row) => row.variant === "full"));
  renderRuntime(report);
  renderAblations(report.rows);
  renderCases();
  elements.limitationsList.innerHTML = report.limitations.map((item) => `<li>${escapeHtml(item)}</li>`).join("");
}

function renderPipelines(rows) {
  if (!rows.length) return clearReport();
  const best = Math.max(...rows.map((row) => row.balanced_accuracy ?? -1));
  elements.pipelineCards.classList.remove("empty-panel");
  elements.pipelineCards.innerHTML = rows.map((row) => {
    const isBest = row.balanced_accuracy != null && row.balanced_accuracy === best;
    return `<article class="pipeline-card">
      <div class="pipeline-title">
        <div><p class="eyebrow">${escapeHtml(row.provider)}</p><h3>${providerNames[row.provider]}</h3><p>${providerDescriptions[row.provider]}</p></div>
        ${isBest ? '<span class="winner-badge">Higher balanced accuracy</span>' : ""}
      </div>
      <div class="pipeline-metrics">
        ${pipelineMetric("Balanced accuracy", row.balanced_accuracy)}
        ${pipelineMetric("Selective accuracy", row.selective_accuracy)}
        ${pipelineMetric("Usable coverage", row.usable_coverage)}
        ${pipelineMetric("Shift recall", row.head_shift_recall)}
        ${pipelineMetric("No-shift recall", row.no_shift_recall)}
        ${pipelineMetric("Provider availability", row.provider_availability)}
      </div>
    </article>`;
  }).join("");
}

function pipelineMetric(label, value) {
  const width = value == null ? 0 : Math.max(0, Math.min(100, value * 100));
  return `<div class="pipeline-metric"><span>${label}</span><strong>${formatPct(value)}</strong><div class="pipeline-bar"><i style="width:${width}%"></i></div></div>`;
}

function renderRuntime(report) {
  const fullRows = report.rows.filter((row) => row.variant === "full");
  const row2D = fullRows.find((row) => row.provider === "vision_2d") || {};
  const row3D = fullRows.find((row) => row.provider === "vision_3d") || {};
  const runtime = report.runtime || {};
  elements.latencyContent.className = "latency-grid";
  elements.latencyContent.innerHTML = `
    ${miniStat("Vision 2D p50", formatMs(row2D.vision_2d_latency_p50_ms))}
    ${miniStat("Vision 2D p95", formatMs(row2D.vision_2d_latency_p95_ms))}
    ${miniStat("Vision 3D p50", formatMs(row3D.vision_3d_latency_p50_ms))}
    ${miniStat("Vision 3D p95", formatMs(row3D.vision_3d_latency_p95_ms))}
    ${miniStat("Evaluation throughput", formatFps(row2D.effective_processed_fps))}
    ${miniStat("Input sampling", formatFps(row2D.sampled_input_fps))}
    <p class="environment-note">${runtime.framesProcessed ?? "—"} frames across ${formatDuration(runtime.processedVideoMs)} of labeled footage. These numbers describe offline macOS replay; use iPhone DEBUG capture sidecars for device serving latency and dropped-frame FPS.</p>`;

  elements.safetyContent.className = "safety-grid";
  elements.safetyContent.innerHTML = fullRows.map((row) => `
    <div class="mini-stat good"><span>${providerNames[row.provider]} unreliable rejected</span><strong>${formatPct(row.unreliable_rejection_rate)}</strong><small>${row.explicit_unreliable_rejections} explicit abstentions</small></div>
    <div class="mini-stat ${row.unsafe_feedback ? "warning" : "good"}"><span>${providerNames[row.provider]} unsafe feedback</span><strong>${formatPct(row.unsafe_feedback_rate)}</strong><small>${row.unsafe_feedback} unreliable clips judged</small></div>
    <div class="mini-stat"><span>${providerNames[row.provider]} usable coverage</span><strong>${formatPct(row.usable_coverage)}</strong><small>${row.abstentions} total abstentions</small></div>
    <div class="mini-stat"><span>${providerNames[row.provider]} usable abstention</span><strong>${formatPct(row.usable_abstention_rate)}</strong><small>Opportunity cost of safety</small></div>`).join("");
}

function miniStat(label, value) {
  return `<div class="mini-stat"><span>${label}</span><strong>${value}</strong></div>`;
}

function renderAblations(rows) {
  const providerOrder = ["vision_2d", "vision_3d"];
  const variantOrder = ["raw", "filter_only", "gates_only", "full"];
  const sorted = [...rows].sort((a, b) => providerOrder.indexOf(a.provider) - providerOrder.indexOf(b.provider) || variantOrder.indexOf(a.variant) - variantOrder.indexOf(b.variant));
  elements.ablationRows.innerHTML = sorted.map((row) => `<tr class="${row.variant === "full" ? "full-row" : ""}">
    <td><b>${providerNames[row.provider]}</b></td>
    <td><span class="variant-pill">${variantNames[row.variant]}</span></td>
    <td>${formatPct(row.balanced_accuracy)}</td>
    <td>${formatPct(row.selective_accuracy)}</td>
    <td>${formatPct(row.usable_coverage)}</td>
    <td>${formatPct(row.unreliable_rejection_rate)}</td>
    <td class="${row.unsafe_feedback ? "danger-value" : ""}">${row.unsafe_feedback}</td>
    <td>${formatPct(row.shot_recall)}</td>
  </tr>`).join("");
}

function renderCases() {
  const cases = (state.report?.cases || []).filter((item) => item.variant === "full");
  let visible = cases;
  if (state.caseFilter === "problems") visible = cases.filter((item) => ["incorrect", "unsafe_feedback", "abstained_usable", "missing_event"].includes(item.outcome));
  if (state.caseFilter === "safe_rejection") visible = cases.filter((item) => item.outcome === "safe_rejection");
  elements.caseList.classList.remove("empty-panel");
  if (!visible.length) {
    elements.caseList.innerHTML = `<p>No ${state.caseFilter === "problems" ? "problem" : "matching"} cases in this report.</p>`;
    selectCase(null);
    return;
  }
  elements.caseList.innerHTML = visible.map((item, index) => `<button class="case-row" data-case-index="${index}" data-outcome="${item.outcome}">
    <span class="case-icon">${caseIcon(item.outcome)}</span>
    <span class="case-copy"><b>${escapeHtml(item.shot_id)} · ${outcomeNames[item.outcome]}</b><small>Expected ${readableVerdict(item.expected)} · got ${readableVerdict(item.verdict)}</small></span>
    <span class="case-pipeline">${providerNames[item.provider]}</span>
  </button>`).join("");
  elements.caseList.querySelectorAll(".case-row").forEach((button) => button.addEventListener("click", () => {
    elements.caseList.querySelectorAll(".case-row").forEach((row) => row.classList.remove("active"));
    button.classList.add("active");
    selectCase(visible[Number(button.dataset.caseIndex)]);
  }));
  elements.caseList.querySelector(".case-row")?.click();
}

function selectCase(item) {
  state.selectedCase = item;
  if (!item) {
    elements.caseVideo.removeAttribute("src");
    elements.caseVideo.load();
    elements.videoPlaceholder.classList.remove("hidden");
    elements.caseDetailCopy.innerHTML = '<p class="eyebrow">Selected case</p><h3>Nothing selected</h3><p>Choose another filter or inspect a different result.</p>';
    return;
  }
  elements.caseVideo.src = item.video_url;
  elements.videoPlaceholder.classList.add("hidden");
  const reasons = item.abstention_reasons?.length ? item.abstention_reasons.join(", ") : "None";
  elements.caseDetailCopy.innerHTML = `<p class="eyebrow">${providerNames[item.provider]} · full pipeline</p>
    <h3>${escapeHtml(item.shot_id)} · ${outcomeNames[item.outcome]}</h3>
    <p>${caseExplanation(item)}</p>
    <div class="case-facts">
      ${caseFact("Ground truth", readableVerdict(item.expected))}
      ${caseFact("Model verdict", readableVerdict(item.verdict))}
      ${caseFact("Abstention reasons", reasons)}
      ${caseFact("Raw shift", formatShift(item.raw_shift_sw))}
      ${caseFact("Filtered shift", formatShift(item.filtered_shift_sw))}
      ${caseFact("Label quality", item.usable ? "Usable" : item.failure_reason || "Unusable")}
    </div>`;
}

function caseFact(label, value) {
  return `<div class="case-fact"><span>${label}</span><b>${escapeHtml(String(value))}</b></div>`;
}

function caseExplanation(item) {
  if (item.outcome === "safe_rejection") return "The clip was labeled unreliable and the pipeline explicitly abstained instead of silently producing feedback.";
  if (item.outcome === "unsafe_feedback") return "The clip was labeled unreliable, but the pipeline still produced feedback. This is a safety failure to investigate.";
  if (item.outcome === "abstained_usable") return "The clip was usable, but the pipeline withheld feedback. This protects safety at the cost of coverage.";
  if (item.outcome === "missing_event") return "The wrist-phase detector did not emit an event in this labeled attempt window.";
  if (item.outcome === "incorrect") return "The pipeline emitted feedback that disagreed with the manual ground-truth label.";
  return "The pipeline verdict agrees with the manual ground-truth label.";
}

function clearReport() {
  elements.pipelineCards.className = "pipeline-grid empty-panel";
  elements.pipelineCards.innerHTML = "<p>Run the evaluation to compare Vision 2D and Vision 3D.</p>";
  elements.latencyContent.className = "empty-copy";
  elements.latencyContent.textContent = "No runtime measurement yet.";
  elements.safetyContent.className = "empty-copy";
  elements.safetyContent.textContent = "Run the pipelines to measure rejection behavior.";
  elements.ablationRows.innerHTML = '<tr><td colspan="8" class="empty-cell">No ablation results yet.</td></tr>';
  elements.caseList.className = "case-list empty-panel";
  elements.caseList.innerHTML = "<p>No per-shot evidence yet.</p>";
  selectCase(null);
}

async function runEvaluation() {
  elements.runButton.disabled = true;
  try {
    const job = await request("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId }),
    });
    resumeJob(job);
  } catch (error) {
    elements.runButton.disabled = false;
    setRunStatus("error", "Could not start replay", error.message);
    showToast(error.message);
  }
}

function resumeJob(job) {
  state.job = job;
  updateJob(job);
  pollJob(job.id);
}

async function pollJob(jobId) {
  try {
    const job = await request(`/api/jobs/${encodeURIComponent(jobId)}`);
    state.job = job;
    updateJob(job);
    if (job.status === "done") {
      elements.runButton.disabled = false;
      await loadReport();
      showToast("Evaluation complete. Both pipelines and all ablations are ready.");
      return;
    }
    if (job.status === "error") {
      elements.runButton.disabled = false;
      setRunStatus("error", "Evaluation failed", job.error || job.message);
      showToast(job.error || job.message);
      return;
    }
    setTimeout(() => pollJob(jobId), 900);
  } catch (error) {
    elements.runButton.disabled = false;
    setRunStatus("error", "Lost evaluation status", error.message);
  }
}

function updateJob(job) {
  const percent = job.total ? Math.round((job.completed / job.total) * 100) : 0;
  elements.runProgress.style.width = `${percent}%`;
  elements.runProgressText.textContent = job.total ? `${job.completed} / ${job.total} attempts` : job.status;
  setRunStatus("running", job.status === "compiling" ? "Preparing evaluator" : "Running both pipelines", job.message);
}

function setRunStatus(kind, title, message) {
  elements.runStatusDot.className = `status-dot ${kind}`;
  elements.runStatusTitle.textContent = title;
  elements.runStatusMessage.textContent = message;
  if (kind === "ready" && state.report) {
    elements.runProgress.style.width = "100%";
    elements.runProgressText.textContent = `${state.report.diagnostics.shots_processed} attempts scored`;
  }
}

function formatPct(value) { return value == null ? "—" : `${(value * 100).toFixed(1)}%`; }
function formatMs(value) { return value == null ? "—" : `${Number(value).toFixed(1)} ms`; }
function formatFps(value) { return value == null ? "—" : `${Number(value).toFixed(1)} FPS`; }
function formatShift(value) { return value == null ? "—" : `${Number(value).toFixed(3)} SW`; }
function formatDuration(value) { return value == null ? "—" : `${(Number(value) / 1000).toFixed(1)} sec`; }
function formatDate(value) { const date = new Date(value); return Number.isNaN(date.valueOf()) ? value : date.toLocaleString(); }
function caseIcon(outcome) { return ["correct", "safe_rejection"].includes(outcome) ? "✓" : ["incorrect", "unsafe_feedback"].includes(outcome) ? "!" : "–"; }
function readableVerdict(value) { return ({ head_shift: "Head shift", no_shift: "No shift", abstain: "Abstain", reject: "Reject", missing: "No event" })[value] || value; }
function escapeHtml(value) { return String(value ?? "").replace(/[&<>'"]/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" })[character]); }
function showToast(message) { elements.toast.textContent = message; elements.toast.classList.remove("hidden"); clearTimeout(showToast.timer); showToast.timer = setTimeout(() => elements.toast.classList.add("hidden"), 4500); }

elements.runButton.addEventListener("click", runEvaluation);
elements.sessionSelect.addEventListener("change", async () => {
  state.sessionId = elements.sessionSelect.value;
  const session = state.status.sessions.find((item) => item.session_id === state.sessionId);
  elements.runButton.disabled = !session?.ready;
  if (session?.has_report) await loadReport();
  else {
    state.report = null;
    clearReport();
    setRunStatus(session?.ready ? "ready" : "error", session?.ready ? "Ready to replay" : "Dataset incomplete", session?.ready ? `${session.label_count} labels and ${session.shot_count} clips found.` : session?.missing || "Missing capture data.");
  }
});
document.querySelectorAll("[data-case-filter]").forEach((button) => button.addEventListener("click", () => {
  document.querySelectorAll("[data-case-filter]").forEach((item) => item.classList.remove("active"));
  button.classList.add("active");
  state.caseFilter = button.dataset.caseFilter;
  renderCases();
}));

initialize();

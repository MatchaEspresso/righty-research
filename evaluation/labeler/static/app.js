const state = {
  sessions: [],
  session: null,
  index: 0,
  dirty: false,
};

const LOCAL_APP_URL = "http://127.0.0.1:8765";
const isFilePreview = window.location.protocol === "file:";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

const elements = {
  sessionSelect: $("#sessionSelect"),
  sessionName: $("#sessionName"),
  shotList: $("#shotList"),
  progressText: $("#progressText"),
  progressPercent: $("#progressPercent"),
  progressBar: $("#progressBar"),
  emptyState: $("#emptyState"),
  reviewState: $("#reviewState"),
  shotPosition: $("#shotPosition"),
  shotTitle: $("#shotTitle"),
  video: $("#video"),
  videoPlayButton: $("#videoPlayButton"),
  playButton: $("#playButton"),
  scrubber: $("#scrubber"),
  currentTime: $("#currentTime"),
  totalTime: $("#totalTime"),
  durationChip: $("#durationChip"),
  loopToggle: $("#loopToggle"),
  previousButton: $("#previousButton"),
  nextButton: $("#nextButton"),
  labelForm: $("#labelForm"),
  headShiftField: $("#headShiftField"),
  failureField: $("#failureField"),
  failureReason: $("#failureReason"),
  notes: $("#notes"),
  saveStatus: $("#saveStatus"),
  startTimeInput: $("#startTimeInput"),
  endTimeInput: $("#endTimeInput"),
  saveBoundaryButton: $("#saveBoundaryButton"),
  deleteShotButton: $("#deleteShotButton"),
  addShotButton: $("#addShotButton"),
  jobOverlay: $("#jobOverlay"),
  jobTitle: $("#jobTitle"),
  jobMessage: $("#jobMessage"),
  closeJobButton: $("#closeJobButton"),
  toast: $("#toast"),
  fileModeNotice: $("#fileModeNotice"),
  exportClipsButton: $("#exportClipsButton"),
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  if (response.status === 204) return null;
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}

function formatClock(seconds) {
  const safe = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
  const minutes = Math.floor(safe / 60);
  return `${minutes}:${(safe % 60).toFixed(2).padStart(5, "0")}`;
}

function formatSourceTime(milliseconds) {
  const seconds = milliseconds / 1000;
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${Math.floor(seconds % 60).toString().padStart(2, "0")}`;
}

function escapeHtml(value) {
  const element = document.createElement("div");
  element.textContent = value;
  return element.innerHTML;
}

function currentShot() {
  return state.session?.shots[state.index] || null;
}

function currentLabel() {
  const shot = currentShot();
  return shot ? state.session.labels[shot.shot_id] : null;
}

async function loadSessions(preferredId = null) {
  const payload = await api("/api/sessions");
  state.sessions = payload.sessions;
  elements.sessionSelect.innerHTML = "";
  if (!state.sessions.length) {
    elements.sessionSelect.add(new Option("No sessions", ""));
    state.session = null;
    render();
    return;
  }
  for (const session of state.sessions) {
    elements.sessionSelect.add(new Option(`${session.display_name} · ${session.shot_count} attempts`, session.session_id));
  }
  const selected = preferredId || state.session?.session_id || state.sessions[0].session_id;
  elements.sessionSelect.value = selected;
  await loadSession(selected);
}

async function loadSession(sessionId, preferredShotId = null) {
  state.session = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
  const preferredIndex = state.session.shots.findIndex((shot) => shot.shot_id === preferredShotId);
  state.index = preferredIndex >= 0 ? preferredIndex : 0;
  elements.sessionSelect.value = sessionId;
  render();
}

function render() {
  const hasShots = Boolean(state.session?.shots.length);
  elements.emptyState.classList.toggle("hidden", hasShots);
  elements.reviewState.classList.toggle("hidden", !hasShots);
  elements.sessionName.textContent = state.session?.display_name || "No session yet";
  elements.addShotButton.disabled = !state.session;
  if (state.session) {
    elements.exportClipsButton.href = `/api/sessions/${encodeURIComponent(state.session.session_id)}/export.zip`;
    elements.exportClipsButton.removeAttribute("aria-disabled");
  } else {
    elements.exportClipsButton.href = "#";
    elements.exportClipsButton.setAttribute("aria-disabled", "true");
  }
  renderProgress();
  renderShotList();
  if (hasShots) renderShot();
}

function renderProgress() {
  const shots = state.session?.shots || [];
  const labeled = shots.filter((shot) => state.session.labels[shot.shot_id]).length;
  const percentage = shots.length ? Math.round((labeled / shots.length) * 100) : 0;
  elements.progressText.textContent = `${labeled} of ${shots.length} labeled`;
  elements.progressPercent.textContent = `${percentage}%`;
  elements.progressBar.style.width = `${percentage}%`;
}

function renderShotList() {
  const shots = state.session?.shots || [];
  elements.shotList.innerHTML = shots.map((shot, index) => {
    const labeled = Boolean(state.session.labels[shot.shot_id]);
    return `<button class="shot-row ${index === state.index ? "active" : ""}" data-index="${index}">
      <span class="shot-index">${String(index + 1).padStart(2, "0")}</span>
      <span class="shot-copy"><b>Attempt ${index + 1}</b><small>${formatSourceTime(shot.start_ms)} in source</small></span>
      <span class="shot-status ${labeled ? "labeled" : ""}" aria-label="${labeled ? "Labeled" : "Not labeled"}"></span>
    </button>`;
  }).join("");
  $$(".shot-row").forEach((button) => button.addEventListener("click", () => goTo(Number(button.dataset.index))));
}

function renderShot() {
  const shot = currentShot();
  const label = currentLabel();
  if (!shot) return;
  elements.shotPosition.textContent = `Attempt ${state.index + 1} of ${state.session.shots.length}`;
  elements.shotTitle.textContent = shot.shot_id.replace("-", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
  elements.previousButton.disabled = state.index === 0;
  elements.nextButton.disabled = state.index === state.session.shots.length - 1;
  elements.startTimeInput.value = (shot.start_ms / 1000).toFixed(1);
  elements.endTimeInput.value = (shot.end_ms / 1000).toFixed(1);
  const duration = (shot.end_ms - shot.start_ms) / 1000;
  elements.durationChip.textContent = `${duration.toFixed(1)} sec clip`;
  elements.totalTime.textContent = formatClock(duration);
  elements.scrubber.max = String(duration);
  elements.scrubber.value = "0";
  elements.currentTime.textContent = formatClock(0);
  elements.video.pause();
  elements.video.src = `/media/${encodeURIComponent(state.session.session_id)}/shots/${encodeURIComponent(shot.filename)}?v=${shot.start_ms}-${shot.end_ms}`;
  elements.video.load();
  updatePlayState();
  fillForm(label);
}

function fillForm(label) {
  elements.labelForm.reset();
  if (label) {
    const usable = $(`input[name="usable"][value="${label.usable}"]`);
    if (usable) usable.checked = true;
    if (label.head_shift !== null) {
      const headShift = $(`input[name="head_shift"][value="${label.head_shift}"]`);
      if (headShift) headShift.checked = true;
    }
    elements.failureReason.value = label.failure_reason || "";
    elements.notes.value = label.notes || "";
    elements.saveStatus.textContent = "✓ Saved";
    elements.saveStatus.classList.add("saved");
  } else {
    elements.saveStatus.textContent = "Not labeled";
    elements.saveStatus.classList.remove("saved");
  }
  syncConditionalFields();
  state.dirty = false;
}

function syncConditionalFields() {
  const usable = $("input[name='usable']:checked")?.value;
  elements.headShiftField.disabled = usable !== "true";
  elements.failureField.disabled = usable !== "false";
  if (usable === "true") elements.failureReason.value = "";
  if (usable === "false") $$('input[name="head_shift"]').forEach((input) => { input.checked = false; });
}

function markDirty() {
  state.dirty = true;
  elements.saveStatus.textContent = "Unsaved changes";
  elements.saveStatus.classList.remove("saved");
}

async function saveLabel(event) {
  event?.preventDefault();
  const shot = currentShot();
  const usableValue = $("input[name='usable']:checked")?.value;
  const shiftValue = $("input[name='head_shift']:checked")?.value;
  if (usableValue === undefined) return showToast("Choose usable or unusable first.");
  const usable = usableValue === "true";
  if (usable && shiftValue === undefined) return showToast("Choose no shift or shifted right.");
  if (!usable && !elements.failureReason.value) return showToast("Choose why the attempt is unusable.");

  const saved = await api("/api/labels", {
    method: "POST",
    body: JSON.stringify({
      clip_id: state.session.session_id,
      shot_id: shot.shot_id,
      usable,
      head_shift: usable ? shiftValue === "true" : null,
      failure_reason: usable ? "" : elements.failureReason.value,
      notes: elements.notes.value,
    }),
  });
  state.session.labels[shot.shot_id] = saved;
  state.dirty = false;
  renderProgress();
  renderShotList();
  elements.saveStatus.textContent = "✓ Saved";
  elements.saveStatus.classList.add("saved");
  if (state.index < state.session.shots.length - 1) goTo(state.index + 1);
  else showToast("All caught up — this session is labeled.");
}

function goTo(index) {
  if (!state.session?.shots.length) return;
  state.index = Math.max(0, Math.min(index, state.session.shots.length - 1));
  renderShotList();
  renderShot();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function togglePlayback() {
  if (elements.video.paused) elements.video.play();
  else elements.video.pause();
}

function updatePlayState() {
  const paused = elements.video.paused;
  elements.playButton.textContent = paused ? "▶" : "❚❚";
  elements.videoPlayButton.classList.toggle("hidden", !paused || elements.video.currentTime > 0.05);
}

async function startImport() {
  if (isFilePreview) {
    window.location.assign(`${LOCAL_APP_URL}/?import=1`);
    return;
  }
  elements.jobOverlay.classList.remove("hidden");
  elements.closeJobButton.classList.add("hidden");
  elements.jobTitle.textContent = "Choose today’s video";
  elements.jobMessage.textContent = "A Finder window is opening on this Mac.";
  try {
    const job = await api("/api/import", { method: "POST", body: "{}" });
    pollJob(job.id);
  } catch (error) {
    finishJobWithError(error.message);
  }
}

async function pollJob(jobId) {
  try {
    const job = await api(`/api/jobs/${jobId}`);
    const titles = {
      choosing: "Choose today’s video",
      detecting: "Finding basketball attempts",
      clipping: "Making individual clips",
      done: "Ready to label",
      cancelled: "Import cancelled",
      error: "Import failed",
    };
    elements.jobTitle.textContent = titles[job.status] || "Working…";
    elements.jobMessage.textContent = job.error || job.message;
    if (job.status === "done") {
      await loadSessions(job.session_id);
      setTimeout(() => elements.jobOverlay.classList.add("hidden"), 500);
      return;
    }
    if (["error", "cancelled"].includes(job.status)) {
      elements.closeJobButton.classList.remove("hidden");
      $(".spinner").classList.add("hidden");
      return;
    }
    setTimeout(() => pollJob(jobId), 800);
  } catch (error) {
    finishJobWithError(error.message);
  }
}

function finishJobWithError(message) {
  elements.jobTitle.textContent = "Import failed";
  elements.jobMessage.textContent = message;
  elements.closeJobButton.classList.remove("hidden");
  $(".spinner").classList.add("hidden");
}

async function saveBoundaries() {
  const shot = currentShot();
  const startMs = Math.round(Number(elements.startTimeInput.value) * 1000);
  const endMs = Math.round(Number(elements.endTimeInput.value) * 1000);
  elements.saveBoundaryButton.disabled = true;
  elements.saveBoundaryButton.textContent = "Re-cutting…";
  try {
    await api(`/api/sessions/${encodeURIComponent(state.session.session_id)}/shots/${encodeURIComponent(shot.shot_id)}`, {
      method: "POST",
      body: JSON.stringify({ start_ms: startMs, end_ms: endMs }),
    });
    await loadSession(state.session.session_id, shot.shot_id);
    showToast("Clip boundaries updated.");
  } catch (error) {
    showToast(error.message);
  } finally {
    elements.saveBoundaryButton.disabled = false;
    elements.saveBoundaryButton.textContent = "Re-cut clip";
  }
}

async function deleteCurrentShot() {
  const shot = currentShot();
  if (!confirm("Remove this candidate because it is not a basketball attempt?")) return;
  await api(`/api/sessions/${encodeURIComponent(state.session.session_id)}/shots/${encodeURIComponent(shot.shot_id)}`, { method: "DELETE" });
  await loadSession(state.session.session_id);
  state.index = Math.min(state.index, Math.max(0, state.session.shots.length - 1));
  render();
  showToast("False detection removed.");
}

async function addMissedShot() {
  if (!state.session) return;
  const start = prompt("Start time in the original video, in seconds (example: 42.5)");
  if (start === null) return;
  const end = prompt("End time in the original video, in seconds (example: 45.5)");
  if (end === null) return;
  const startMs = Math.round(Number(start) * 1000);
  const endMs = Math.round(Number(end) * 1000);
  if (!Number.isFinite(startMs) || !Number.isFinite(endMs)) return showToast("Enter valid times in seconds.");
  try {
    const shot = await api(`/api/sessions/${encodeURIComponent(state.session.session_id)}/shots`, {
      method: "POST",
      body: JSON.stringify({ start_ms: startMs, end_ms: endMs }),
    });
    await loadSession(state.session.session_id, shot.shot_id);
    showToast("Missed attempt added and clipped.");
  } catch (error) {
    showToast(error.message);
  }
}

let toastTimer;
function showToast(message) {
  clearTimeout(toastTimer);
  elements.toast.textContent = message;
  elements.toast.classList.remove("hidden");
  toastTimer = setTimeout(() => elements.toast.classList.add("hidden"), 3200);
}

function bindEvents() {
  elements.sessionSelect.addEventListener("change", () => elements.sessionSelect.value && loadSession(elements.sessionSelect.value));
  $("#importButton").addEventListener("click", startImport);
  $$(".import-trigger").forEach((button) => button.addEventListener("click", startImport));
  elements.closeJobButton.addEventListener("click", () => elements.jobOverlay.classList.add("hidden"));
  elements.previousButton.addEventListener("click", () => goTo(state.index - 1));
  elements.nextButton.addEventListener("click", () => goTo(state.index + 1));
  elements.playButton.addEventListener("click", togglePlayback);
  elements.videoPlayButton.addEventListener("click", togglePlayback);
  elements.video.addEventListener("click", togglePlayback);
  elements.video.addEventListener("play", updatePlayState);
  elements.video.addEventListener("pause", updatePlayState);
  elements.video.addEventListener("ended", () => {
    if (elements.loopToggle.checked) { elements.video.currentTime = 0; elements.video.play(); }
    else updatePlayState();
  });
  elements.video.addEventListener("timeupdate", () => {
    elements.scrubber.value = String(elements.video.currentTime);
    elements.currentTime.textContent = formatClock(elements.video.currentTime);
    updatePlayState();
  });
  elements.video.addEventListener("loadedmetadata", () => {
    elements.scrubber.max = String(elements.video.duration || 1);
    elements.totalTime.textContent = formatClock(elements.video.duration);
  });
  elements.scrubber.addEventListener("input", () => { elements.video.currentTime = Number(elements.scrubber.value); });
  elements.labelForm.addEventListener("submit", saveLabel);
  $$('input[name="usable"]').forEach((input) => input.addEventListener("change", () => { syncConditionalFields(); markDirty(); }));
  $$('input[name="head_shift"]').forEach((input) => input.addEventListener("change", markDirty));
  elements.failureReason.addEventListener("change", markDirty);
  elements.notes.addEventListener("input", markDirty);
  elements.saveBoundaryButton.addEventListener("click", saveBoundaries);
  elements.deleteShotButton.addEventListener("click", deleteCurrentShot);
  elements.addShotButton.addEventListener("click", addMissedShot);
  elements.exportClipsButton.addEventListener("click", (event) => {
    if (!state.session || isFilePreview) {
      event.preventDefault();
      showToast("Open the local app and choose a labeled session first.");
    }
  });
  window.addEventListener("keydown", (event) => {
    const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
    if (typing) return;
    if (event.code === "Space") { event.preventDefault(); togglePlayback(); }
    if (event.key === "ArrowLeft") goTo(state.index - 1);
    if (event.key === "ArrowRight") goTo(state.index + 1);
    if (event.key === "1") {
      $("input[name='usable'][value='true']").click();
      $("input[name='head_shift'][value='false']").click();
    }
    if (event.key === "2") {
      $("input[name='usable'][value='true']").click();
      $("input[name='head_shift'][value='true']").click();
    }
    if (event.key === "3") $("input[name='usable'][value='false']").click();
  });
}

bindEvents();
if (isFilePreview) {
  elements.fileModeNotice.classList.remove("hidden");
  elements.sessionSelect.innerHTML = '<option value="">Local app not connected</option>';
  elements.sessionSelect.disabled = true;
  $("#importButton").innerHTML = '<span aria-hidden="true">↗</span> Open app & import';
  $$(".import-trigger").forEach((button) => { button.textContent = "Open app & choose video"; });
  document.querySelector('a[href="/api/labels.csv"]').href = `${LOCAL_APP_URL}/api/labels.csv`;
  render();
} else {
  loadSessions().then(() => {
    const parameters = new URLSearchParams(window.location.search);
    if (parameters.get("import") === "1") {
      window.history.replaceState({}, "", "/");
      startImport();
    }
  }).catch((error) => showToast(error.message));
}

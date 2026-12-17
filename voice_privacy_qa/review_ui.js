"use strict";

const PLAN = EMBEDDED_REPORT.review_plan || null;
const PLAN_ID = EMBEDDED_REPORT.review_plan_sha256 || null;
const RATE = PLAN ? PLAN.sample_rate : 8000;
const FRAMES = PLAN ? PLAN.frames : 0;
const NOTE_CODES = [
  "reviewed_ok", "verified_no_leak", "extended_boundary", "false_positive_unmasked",
  "manual_missed_pii", "low_confidence_confirmed",
];
const MASK_MODES = ["silence", "beep", "comfort_noise"];
const CHOICES = ["pending", "mask", "unmask"];

function startSec(item) { return item.first_frame / RATE; }
function endSec(item) { return item.end_frame / RATE; }
function clamp(n, min, max) { return Math.min(max, Math.max(min, n)); }
function toFrame(seconds) { return Math.round(Number(seconds) * RATE); }
function isValidRange(row) {
  return Number.isSafeInteger(row.first_frame) && Number.isSafeInteger(row.end_frame)
    && row.first_frame >= 0 && row.first_frame < row.end_frame && row.end_frame <= FRAMES;
}
function canonicalJson(v) {
  if (Array.isArray(v)) return "[" + v.map(canonicalJson).join(",") + "]";
  if (v !== null && typeof v === "object") {
    return "{" + Object.keys(v).sort().map(k => JSON.stringify(k) + ":" + canonicalJson(v[k])).join(",") + "}";
  }
  return JSON.stringify(v);
}
async function digest(bytes) {
  if (!globalThis.crypto || !globalThis.crypto.subtle) {
    throw new Error("SHA-256 unavailable; open this reviewer locally in a supported browser.");
  }
  const result = await globalThis.crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(result), n => n.toString(16).padStart(2, "0")).join("");
}
let audioCtx = null;
let buffers = { preview: null, original: null, simulated: null };
let simulatedDirty = true;
let revision = 0;
let exporting = false;
let nextManualId = 1;
let importSequence = 0;
const loadSequence = { preview: 0, original: 0 };
let sourceNode = null;
let playing = false;
let playOffset = 0;
let playStartedAt = 0;
let playStopTimer = null;
let rafId = null;
let selectedIdx = 0;
let dragStartSec = null;
let dragEndSec = null;
let activeFilter = "all";
const undoStack = [];
const undoBtn = document.getElementById("undoBtn");

function invalidateApproval() {
  revision += 1;
  approveCheck.checked = false;
  updateApproval();
}

function pushUndo() {
  invalidateApproval();
  undoStack.push(JSON.stringify(state.items));
  if (undoStack.length > 40) undoStack.shift();
  undoBtn.disabled = false;
  simulatedDirty = true;
}

function doUndo() {
  if (!undoStack.length) return;
  state.items = JSON.parse(undoStack.pop());
  invalidateApproval();
  undoBtn.disabled = undoStack.length === 0;
  simulatedDirty = true;
  selectedIdx = Math.max(0, Math.min(selectedIdx, state.items.length - 1));
  renderTable();
  drawWaveform();
}

const findingMetadata = new Map((EMBEDDED_REPORT.findings || []).map(row => [row.id, row]));
const initialRows = new Map((PLAN ? PLAN.proposals : []).map(p => {
  const metadata = findingMetadata.get(p.finding_id) || {};
  return [p.finding_id, {
    finding_id: p.finding_id, first_frame: p.first_frame, end_frame: p.end_frame,
    kind: p.kind, initialAction: p.action, decision: "pending", mask_mode: null,
    min_conf: metadata.min_word_confidence,
    reasons: Array.isArray(metadata.reasons) ? metadata.reasons : [],
    note_code: null,
  }];
}));
const state = {
  items: Array.from(initialRows.values(), row => ({...row})),
  boundaryWarnings: (EMBEDDED_REPORT.acoustic_verification && EMBEDDED_REPORT.acoustic_verification.boundary_warnings) || [],
};

const canvas = document.getElementById("waveCanvas");
const ctx2d = canvas.getContext("2d");
const waveWrap = document.getElementById("waveWrap");
const findingsBody = document.getElementById("findingsBody");
const timeReadout = document.getElementById("timeReadout");
const zoomRange = document.getElementById("zoomRange");
const zoomLabel = document.getElementById("zoomLabel");
const trackSelect = document.getElementById("trackSelect");
const approveCheck = document.getElementById("approveCheck");
const exportDecisionsBtn = document.getElementById("exportDecisionsBtn");
const countsLabel = document.getElementById("countsLabel");
const acousticSummary = document.getElementById("acousticSummary");
const approvalStatus = document.getElementById("approvalStatus");
const saveDraftBtn = document.getElementById("saveDraftBtn");
saveDraftBtn.disabled = !PLAN;

function updateApproval() {
  const missing = state.items.filter(i => i.decision === "pending" || !isValidRange(i)).length;
  const ready = Boolean(PLAN && PLAN_ID && buffers.preview && buffers.original && missing === 0);
  approveCheck.disabled = !ready;
  if (!ready) approveCheck.checked = false;
  exportDecisionsBtn.disabled = !ready || !approveCheck.checked || exporting;
  approvalStatus.textContent = !PLAN ? "This report has no current review plan; regenerate Stage 1."
    : !buffers.original || !buffers.preview ? "Load the matching original and masked preview to approve."
    : missing ? "Resolve " + missing + " pending or invalid interval(s) to approve."
    : approveCheck.checked ? "Approved for these exact frame choices." : "Ready for human sign-off.";
}


document.getElementById("stateBadge").textContent = EMBEDDED_REPORT.state || "review_required";
if (EMBEDDED_REPORT.acoustic_verification) {
  const av = EMBEDDED_REPORT.acoustic_verification;
  acousticSummary.textContent =
    `Masked: ${Number(av.masked_sec || 0).toFixed(2)}s (${(Number(av.masked_ratio || 0) * 100).toFixed(1)}%) · ` +
    `Boundary warnings: ${av.boundary_warning_count || 0}`;
}

function buildSimulatedBuffer() {
  if (!buffers.original || !audioCtx) return null;
  if (!simulatedDirty && buffers.simulated) return buffers.simulated;
  const orig = buffers.original;
  const clone = audioCtx.createBuffer(orig.numberOfChannels, orig.length, orig.sampleRate);
  const sr = orig.sampleRate;
  const maskItems = state.items.filter(i => i.decision === "mask" ||
    (i.decision === "pending" && i.initialAction.startsWith("mask")));
  for (let ch = 0; ch < orig.numberOfChannels; ch++) {
    const dst = clone.getChannelData(ch);
    dst.set(orig.getChannelData(ch));
    for (const item of maskItems) {
      // The browser may resample. The authored interval stays in native WAV frames.
      const lo = Math.max(0, Math.floor(item.first_frame * sr / RATE));
      const hi = Math.min(orig.length, Math.ceil(item.end_frame * sr / RATE));
      const settings = PLAN.render;
      const mode = item.mask_mode || settings.mask_mode;
      if (mode === "beep") {
        const amp = Math.min(1, 10 ** (settings.beep_dbfs / 20));
        for (let k = lo; k < hi; k++) {
          dst[k] = amp * Math.sin(2 * Math.PI * settings.beep_freq_hz * (k - lo) / sr);
        }
      } else {
        // Silence stands in for comfort noise; final output uses the PCM renderer.
        dst.fill(0, lo, hi);
      }
    }
  }
  buffers.simulated = clone;
  simulatedDirty = false;
  return clone;
}

function activeBuffer() {
  if (trackSelect.value === "simulated") return buildSimulatedBuffer();
  return buffers[trackSelect.value] || null;
}

function durationSec() {
  if (PLAN) return FRAMES / RATE;
  const av = EMBEDDED_REPORT.acoustic_verification;
  return av && av.duration_sec ? Number(av.duration_sec) : 0;
}

function currentTimeSec() {
  if (!playing || !audioCtx) return playOffset;
  return Math.min(durationSec(), playOffset + (audioCtx.currentTime - playStartedAt));
}

async function loadAudioFile(file, slot, infoEl) {
  const token = ++loadSequence[slot];
  stopPlayback();
  buffers[slot] = null;
  buffers.simulated = null;
  simulatedDirty = true;
  invalidateApproval();
  drawWaveform();
  if (!file || !PLAN) {
    infoEl.textContent = "No matching audio loaded";
    return;
  }
  infoEl.textContent = "Verifying file SHA-256…";
  try {
    const bytes = await file.arrayBuffer();
    const expected = slot === "original" ? PLAN.input_sha256 : PLAN.preview_sha256;
    if (await digest(bytes) !== expected) throw new Error("Wrong WAV for this review report.");
    if (token !== loadSequence[slot]) return;
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const decoded = await audioCtx.decodeAudioData(bytes);
    if (token !== loadSequence[slot]) return;
    buffers[slot] = decoded;
    infoEl.textContent = "Verified WAV · " + (FRAMES / RATE).toFixed(2) + "s · " + RATE + "Hz · " + PLAN.channels + "ch";
  } catch (err) {
    if (token !== loadSequence[slot]) return;
    infoEl.textContent = err.message || "Could not decode the WAV.";
  }
  updateApproval();
  drawWaveform();
  updateReadout();
}

document.getElementById("previewFile").addEventListener("change", (e) => {
  // Cancelling the file dialog must not wipe an already verified buffer.
  if (!e.target.files || !e.target.files.length) return;
  loadAudioFile(e.target.files[0], "preview", document.getElementById("previewInfo"));
});
document.getElementById("origFile").addEventListener("change", (e) => {
  if (!e.target.files || !e.target.files.length) return;
  loadAudioFile(e.target.files[0], "original", document.getElementById("origInfo"));
});

function stopPlayback() {
  if (playStopTimer) { clearTimeout(playStopTimer); playStopTimer = null; }
  if (sourceNode) {
    try { sourceNode.onended = null; sourceNode.stop(); } catch (_) {}
    sourceNode.disconnect();
    sourceNode = null;
  }
  if (playing && audioCtx) {
    playOffset = Math.min(durationSec(), playOffset + (audioCtx.currentTime - playStartedAt));
  }
  playing = false;
  if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
  drawWaveform();
  updateReadout();
}

function startPlayback(fromSec, maxDurSec = null) {
  const buf = activeBuffer();
  if (!buf) return;
  stopPlayback();
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === "suspended") audioCtx.resume();
  const clampedStart = Math.max(0, Math.min(buf.duration - 0.01, fromSec));
  const node = audioCtx.createBufferSource();
  node.buffer = buf;
  node.connect(audioCtx.destination);
  playOffset = clampedStart;
  playStartedAt = audioCtx.currentTime;
  playing = true;
  sourceNode = node;
  if (maxDurSec !== null && maxDurSec > 0) {
    node.start(0, clampedStart, maxDurSec);
    playStopTimer = setTimeout(() => stopPlayback(), maxDurSec * 1000 + 40);
  } else {
    node.start(0, clampedStart);
  }
  node.onended = () => { if (sourceNode === node) stopPlayback(); };
  const tick = () => {
    if (!playing) return;
    drawWaveform();
    updateReadout();
    rafId = requestAnimationFrame(tick);
  };
  rafId = requestAnimationFrame(tick);
}

function updateReadout() {
  timeReadout.textContent = `${currentTimeSec().toFixed(3)}s / ${durationSec().toFixed(3)}s`;
}

function drawWaveform() {
  const zoom = Number(zoomRange.value);
  zoomLabel.textContent = zoom + "x";
  const baseW = Math.max(700, waveWrap.clientWidth - 2);
  const w = Math.floor(baseW * zoom);
  const h = canvas.height;
  if (canvas.width !== w) canvas.width = w;

  ctx2d.fillStyle = "#0a0e14";
  ctx2d.fillRect(0, 0, w, h);

  const dur = durationSec() || 1;
  // Time grid
  ctx2d.strokeStyle = "#17202c";
  ctx2d.lineWidth = 1;
  ctx2d.fillStyle = "#64748b";
  ctx2d.font = "11px ui-monospace, monospace";
  const stepSec = dur / (12 * zoom) < 0.5 ? 0.5 : (dur / (12 * zoom) < 1 ? 1 : Math.ceil(dur / (10 * zoom)));
  for (let t = 0; t <= dur; t += stepSec) {
    const x = (t / dur) * w;
    ctx2d.beginPath();
    ctx2d.moveTo(x, 0);
    ctx2d.lineTo(x, h);
    ctx2d.stroke();
    ctx2d.fillText(t.toFixed(1) + "s", x + 3, 13);
  }

  // Span overlays
  state.items.forEach((item, idx) => {
    const x1 = (startSec(item) / dur) * w;
    const x2 = Math.max(x1 + 2, (endSec(item) / dur) * w);
    let fill = "rgba(148,163,184,0.16)";
    let stroke = "#64748b";
    if (item.decision === "mask") {
      if (item.kind === "manual") { fill = "rgba(168,85,247,0.28)"; stroke = "#a855f7"; }
      else if (item.initialAction === "mask_and_review") { fill = "rgba(245,158,11,0.28)"; stroke = "#f59e0b"; }
      else { fill = "rgba(239,68,68,0.26)"; stroke = "#ef4444"; }
    } else if (item.initialAction === "review") {
      fill = "rgba(56,189,248,0.20)"; stroke = "#38bdf8";
    }
    ctx2d.fillStyle = fill;
    ctx2d.fillRect(x1, 18, x2 - x1, h - 18);
    ctx2d.strokeStyle = idx === selectedIdx ? "#ffffff" : stroke;
    ctx2d.lineWidth = idx === selectedIdx ? 2 : 1;
    ctx2d.strokeRect(x1, 18, x2 - x1, h - 18);
    ctx2d.fillStyle = "#e2e8f0";
    ctx2d.fillText(`${item.finding_id} ${item.kind}`, x1 + 4, 32);
  });

  // Boundary energy warning markers
  state.boundaryWarnings.forEach((bw) => {
    const x = (bw.time_sec / dur) * w;
    ctx2d.strokeStyle = "#fbbf24";
    ctx2d.setLineDash([4, 3]);
    ctx2d.beginPath();
    ctx2d.moveTo(x, 18);
    ctx2d.lineTo(x, h);
    ctx2d.stroke();
    ctx2d.setLineDash([]);
  });

  // Waveform peaks
  const buf = activeBuffer();
  if (buf) {
    const data = buf.getChannelData(0);
    const spp = Math.max(1, Math.floor(data.length / w));
    const mid = 18 + (h - 18) / 2;
    const amp = (h - 28) / 2;
    ctx2d.strokeStyle = trackSelect.value === "original" ? "#38bdf8" : "#60a5fa";
    ctx2d.lineWidth = 1;
    ctx2d.beginPath();
    for (let x = 0; x < w; x++) {
      const start = x * spp;
      let mn = 1, mx = -1;
      for (let j = 0; j < spp && start + j < data.length; j += Math.max(1, Math.floor(spp / 32))) {
        const v = data[start + j];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      ctx2d.moveTo(x, mid + mn * amp);
      ctx2d.lineTo(x, mid + mx * amp);
    }
    ctx2d.stroke();
  } else {
    ctx2d.fillStyle = "#64748b";
    ctx2d.font = "13px system-ui, sans-serif";
    ctx2d.fillText("Load the matching WAV for the selected track. Tracks are never substituted.", 20, h / 2 + 8);
  }

  // Drag preview
  if (dragStartSec !== null && dragEndSec !== null) {
    const a = Math.min(dragStartSec, dragEndSec);
    const b = Math.max(dragStartSec, dragEndSec);
    ctx2d.fillStyle = "rgba(168,85,247,0.35)";
    ctx2d.fillRect((a / dur) * w, 18, ((b - a) / dur) * w, h - 18);
  }

  // Playhead
  const px = (currentTimeSec() / dur) * w;
  ctx2d.strokeStyle = "#22c55e";
  ctx2d.lineWidth = 2;
  ctx2d.beginPath();
  ctx2d.moveTo(px, 0);
  ctx2d.lineTo(px, h);
  ctx2d.stroke();
}

function changeDecision(item, decision) {
  pushUndo();
  item.decision = decision;
  item.note_code = decision === "mask" ? "reviewed_ok" : "false_positive_unmasked";
  renderTable();
  drawWaveform();
}

function changeEdge(item, edge, seconds) {
  const frame = toFrame(seconds);
  if (!Number.isSafeInteger(frame)) { renderTable(); return; }
  pushUndo();
  if (edge === "start") item.first_frame = clamp(frame, 0, item.end_frame - 1);
  else item.end_frame = clamp(frame, item.first_frame + 1, FRAMES);
  item.note_code = "extended_boundary";
  renderTable();
  drawWaveform();
}

function renderTable() {
  findingsBody.replaceChildren();
  const pending = state.items.filter(i => i.decision === "pending").length;
  const masked = state.items.filter(i => i.decision === "mask").length;
  countsLabel.textContent = state.items.length + " total · " + pending + " pending · "
    + masked + " masked · " + (state.items.length - pending - masked) + " unmasked";
  state.items.forEach((item, idx) => {
    const filter = activeFilter === "review" ? "pending" : activeFilter;
    if (filter !== "all" && item.decision !== filter) return;

    const tr = document.createElement("tr");
    if (idx === selectedIdx) tr.className = "selected";
    tr.addEventListener("click", () => { selectedIdx = idx; renderTable(); drawWaveform(); });
    tr.innerHTML = '<td class="mono id"></td><td class="mono entity"></td>'
      + '<td><button class="s-dec">−50</button><input aria-label="Start seconds" class="start-in" type="number" step="any"><button class="s-inc">+50</button></td>'
      + '<td><button class="e-dec">−50</button><input aria-label="End seconds" class="end-in" type="number" step="any"><button class="e-inc">+50</button></td>'
      + '<td class="muted evidence"></td><td class="current"></td>'
      + '<td><select class="mode-sel" aria-label="Mask mode"></select></td>'
      + '<td><select class="note-sel" aria-label="Review note"></select></td>'
      + '<td><button class="play-span-btn">Play</button> <button class="choose-mask">Mask</button> '
      + '<button class="choose-unmask">Unmask</button></td>';
    const get = (q) => tr.querySelector(q);
    get(".id").textContent = item.finding_id;
    get(".entity").textContent = item.kind;
    get(".evidence").textContent = "Suggested: " + item.initialAction + " · " + item.reasons.join(", ");
    get(".current").textContent = item.decision.toUpperCase();
    get(".current").className = "pill " + item.decision;
    get(".start-in").value = startSec(item).toFixed(6);
    get(".end-in").value = endSec(item).toFixed(6);
    const modeSelect = get(".mode-sel");
    for (const value of ["", ...MASK_MODES]) modeSelect.add(new Option(value || "default", value));
    modeSelect.value = item.mask_mode || "";
    const noteSelect = get(".note-sel");
    for (const value of ["", ...NOTE_CODES]) noteSelect.add(new Option(value || "—", value));
    noteSelect.value = item.note_code || "";
    const bind = (target, fn) => get(target).addEventListener("click", e => { e.stopPropagation(); fn(); });
    bind(".s-dec", () => changeEdge(item, "start", startSec(item) - .05));
    bind(".s-inc", () => changeEdge(item, "start", startSec(item) + .05));
    bind(".e-dec", () => changeEdge(item, "end", endSec(item) - .05));
    bind(".e-inc", () => changeEdge(item, "end", endSec(item) + .05));
    get(".start-in").addEventListener("change", e => changeEdge(item, "start", e.target.valueAsNumber));
    get(".end-in").addEventListener("change", e => changeEdge(item, "end", e.target.valueAsNumber));
    modeSelect.addEventListener("change", e => { pushUndo(); item.mask_mode = e.target.value || null; drawWaveform(); });
    noteSelect.addEventListener("change", e => { pushUndo(); item.note_code = e.target.value || null; });
    tr.querySelectorAll("input,select").forEach(e => e.addEventListener("click", event => event.stopPropagation()));
    bind(".play-span-btn", () => { selectedIdx = idx; playAround(item); renderTable(); });
    bind(".choose-mask", () => changeDecision(item, "mask"));
    bind(".choose-unmask", () => changeDecision(item, "unmask"));
    if (item.kind === "manual") {
      const del = document.createElement("button");
      del.type = "button";
      del.textContent = "Delete";
      del.addEventListener("click", e => {
        e.stopPropagation();
        pushUndo();
        state.items.splice(idx, 1);
        selectedIdx = clamp(selectedIdx, 0, Math.max(0, state.items.length - 1));
        renderTable();
        drawWaveform();
      });
      tr.lastChild.append(" ", del);
    }
    findingsBody.appendChild(tr);
  });
  updateApproval();
}

function playAround(item) {
  if (!item) return;
  const lo = Math.max(0, startSec(item) - 1.5);
  const end = Math.min(durationSec(), endSec(item) + 1.5);
  startPlayback(lo, end - lo);
}

function addManualSpan(start, end) {
  if (!PLAN || !FRAMES) return;
  const first = clamp(toFrame(Math.min(start, end)), 0, FRAMES - 1);
  const last = clamp(toFrame(Math.max(start, end)), first + 1, FRAMES);
  pushUndo();
  const ids = new Set(state.items.map(i => i.finding_id));
  let id;
  do { id = "M" + String(nextManualId++).padStart(3, "0"); } while (ids.has(id));
  state.items.push({
    finding_id: id, first_frame: first, end_frame: last, kind: "manual",
    initialAction: "mask", decision: "mask", mask_mode: null, min_conf: null,
    reasons: ["manual_reviewer_span"], note_code: "manual_missed_pii",
  });
  state.items.sort((a, b) => a.first_frame - b.first_frame);
  selectedIdx = state.items.findIndex(x => x.finding_id === id);
  renderTable();
  drawWaveform();
}

canvas.addEventListener("mousedown", (e) => {
  const rect = canvas.getBoundingClientRect();
  const sec = ((e.clientX - rect.left) / rect.width) * durationSec();
  if (e.shiftKey) {
    dragStartSec = sec;
    dragEndSec = sec;
  } else {
    playOffset = Math.max(0, Math.min(durationSec(), sec));
    if (playing) startPlayback(playOffset);
    else { drawWaveform(); updateReadout(); }
  }
});
canvas.addEventListener("mousemove", (e) => {
  if (dragStartSec === null) return;
  const rect = canvas.getBoundingClientRect();
  dragEndSec = Math.max(0, Math.min(durationSec(), ((e.clientX - rect.left) / rect.width) * durationSec()));
  drawWaveform();
});
window.addEventListener("mouseup", () => {
  if (dragStartSec !== null && dragEndSec !== null && Math.abs(dragEndSec - dragStartSec) >= 0.05) {
    addManualSpan(dragStartSec, dragEndSec);
  }
  dragStartSec = null;
  dragEndSec = null;
  drawWaveform();
});

document.getElementById("playBtn").addEventListener("click", () => {
  if (playing) stopPlayback(); else startPlayback(playOffset);
});
document.getElementById("playContextBtn").addEventListener("click", () => playAround(state.items[selectedIdx]));
document.getElementById("addSpanBtn").addEventListener("click", () => {
  const t = currentTimeSec();
  addManualSpan(Math.max(0, t - 0.5), Math.min(durationSec(), t + 0.5));
});
undoBtn.addEventListener("click", doUndo);
document.querySelectorAll(".filter-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    activeFilter = btn.dataset.filter;
    document.querySelectorAll(".filter-btn").forEach(b => b.classList.toggle("active", b === btn));
    renderTable();
  });
});
document.getElementById("importDecisionsFile").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const token = ++importSequence;
  invalidateApproval();
  const startedAt = revision;
  const info = document.getElementById("importInfo");
  try {
    const parsed = JSON.parse(await file.text());
    if (token !== importSequence) return;
    if (revision !== startedAt) throw new Error("The session changed during import; select the draft again.");
    if (!PLAN || parsed.schema_version !== "2.0" || parsed.input_sha256 !== PLAN.input_sha256 ||
        parsed.review_plan_sha256 !== PLAN_ID || !Array.isArray(parsed.decisions)) {
      throw new Error("The draft does not match this WAV and review plan.");
    }
    const seen = new Set();
    const rows = parsed.decisions.map(d => {
      const ref = initialRows.get(d.finding_id);
      if ((!ref && (typeof d.finding_id !== "string" || !/^M[0-9]{3,6}$/.test(d.finding_id))) ||
          seen.has(d.finding_id) || !isValidRange(d) || !CHOICES.includes(d.decision) ||
          (d.mask_mode !== null && !MASK_MODES.includes(d.mask_mode)) ||
          (d.note_code !== null && !NOTE_CODES.includes(d.note_code))) {
        throw new Error("Invalid or duplicate draft interval.");
      }
      seen.add(d.finding_id);
      return {...(ref || {kind: "manual", initialAction: "mask", min_conf: null, reasons: ["manual_reviewer_span"]}),
        finding_id: d.finding_id, first_frame: d.first_frame, end_frame: d.end_frame,
        decision: d.decision, mask_mode: d.mask_mode, note_code: d.note_code};
    });
    if ([...initialRows.keys()].some(id => !seen.has(id))) throw new Error("One or more original findings are missing.");
    pushUndo();
    state.items = rows;
    selectedIdx = 0;
    info.textContent = "Draft imported; fresh approval is required.";
    renderTable();
    drawWaveform();
  } catch (err) {
    if (token === importSequence) info.textContent = "Import error: " + err.message;
  } finally {
    e.target.value = "";
  }
});
zoomRange.addEventListener("input", drawWaveform);
trackSelect.addEventListener("change", () => {
  const wasPlaying = playing;
  const t = currentTimeSec();
  stopPlayback();
  playOffset = t;
  if (wasPlaying) startPlayback(t); else drawWaveform();
});
approveCheck.addEventListener("change", () => { revision += 1; updateApproval(); });

function downloadBlob(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function decisionFile(approved) {
  return {
    schema_version: "2.0", input_sha256: PLAN.input_sha256, review_plan_sha256: PLAN_ID,
    approved_by_human: approved,
    decisions: state.items.map(i => ({
      finding_id: i.finding_id, first_frame: i.first_frame, end_frame: i.end_frame,
      decision: i.decision, mask_mode: i.mask_mode, note_code: i.note_code,
    })),
  };
}
function downloadJson(name, payload) {
  downloadBlob(name, JSON.stringify(payload, null, 2) + "\n", "application/json");
}

saveDraftBtn.addEventListener("click", () => {
  if (PLAN && PLAN_ID) downloadJson("decisions-draft.json", {...decisionFile(false), approval_sha256: null});
});
exportDecisionsBtn.addEventListener("click", async () => {
  if (exportDecisionsBtn.disabled) return;
  const exportRevision = revision;
  exporting = true;
  updateApproval();
  const payload = decisionFile(true);
  let error = null;
  try {
    const checksum = await digest(new TextEncoder().encode(canonicalJson(payload)));
    if (revision === exportRevision && approveCheck.checked) {
      downloadJson("decisions.json", {...payload, approval_sha256: checksum});
    }
  } catch (err) {
    error = err.message;
  } finally {
    exporting = false;
    updateApproval();
    if (error) approvalStatus.textContent = error;
  }
});

document.getElementById("exportAudacityBtn").addEventListener("click", () => {
  const lines = state.items.map(i => [
    startSec(i).toFixed(6), endSec(i).toFixed(6),
    "[" + (i.decision === "pending" ? "REVIEW" : i.decision.toUpperCase()) + "] " + i.kind + " (" + i.finding_id + ")",
  ].join("\t"));
  downloadBlob("review_labels.txt", lines.join("\n") + "\n", "text/plain");
});

window.addEventListener("keydown", (e) => {
  if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  if ((e.ctrlKey || e.metaKey) && (e.key === "z" || e.key === "Z")) { e.preventDefault(); doUndo(); return; }
  if (e.code === "Space") { e.preventDefault(); if (playing) stopPlayback(); else startPlayback(playOffset); }
  else if (e.key === "j" || e.key === "J") { selectedIdx = Math.min(state.items.length - 1, selectedIdx + 1); renderTable(); drawWaveform(); }
  else if (e.key === "k" || e.key === "K") { selectedIdx = Math.max(0, selectedIdx - 1); renderTable(); drawWaveform(); }
  else if (e.key === "p" || e.key === "P") { playAround(state.items[selectedIdx]); }
  else if (e.key === "a" || e.key === "A" || e.key === "x" || e.key === "X") {
    const item = state.items[selectedIdx];
    if (item) changeDecision(item, e.key.toLowerCase() === "a" ? "mask" : "unmask");
  } else if (e.key === "]" || e.key === "[") {
    const item = state.items[selectedIdx];
    if (!item) return;
    const delta = Math.max(1, toFrame(.05)) * (e.key === "]" ? 1 : -1);
    if (delta < 0 && item.end_frame - item.first_frame <= -2 * delta) return;
    pushUndo();
    item.first_frame = clamp(item.first_frame - delta, 0, FRAMES - 1);
    item.end_frame = clamp(item.end_frame + delta, item.first_frame + 1, FRAMES);
    item.note_code = "extended_boundary";
    renderTable();
    drawWaveform();
  }
});

renderTable();
drawWaveform();
updateReadout();
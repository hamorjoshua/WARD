import config from "./config.js";
import { maskControls } from "./regions.js";
import { drawPreview, showPrint } from "./preview.js";

const $ = (sel) => document.querySelector(sel);
const STORE_KEY = `${config.id}-params`;
const LASER_KEY = `${config.id}-laser`;
const TONE_KEY = `${config.id}-laser-tone`;
const LASER_TONES = ["lighter", "normal", "darker"];
const LASER_SIZES = [4, 6, 8];   // long edge in inches at 600 dpi; 8 in is the 4800 px limit
const LASER_DPI = 600;
const MAX_FALLBACK_EDGE = 3200;   // cap for photos the browser has to decode for us

const els = {
  empty: $("#empty"),
  viewer: $("#viewer"),
  wrap: $("#canvas-wrap"),
  out: $("#out"),
  orig: $("#orig"),
  print: $("#print"),
  styles: $("#styles"),
  dimensions: $("#dimensions"),
  busy: $("#busy"),
  busyText: $("#busy-text"),
  status: $("#status"),
  controls: $("#controls"),
  advanced: $("#advanced-controls"),
  file: $("#file"),
  camera: $("#camera"),
  download: $("#download"),
  share: $("#share"),
  svg: $("#svg"),
  masks: $("#masks"),
  undo: $("#undo"),
  redo: $("#redo"),
  compare: $("#compare"),
  split: $("#split"),
  divider: $("#divider"),
  zoom: $("#zoom"),
  reset: $("#reset"),
  install: $("#install"),
  toast: $("#toast"),
};

const state = {
  ready: false,
  defaults: null,
  params: {},
  source: null,        // { blob, name, url }
  loadId: 0,
  loaded: false,       // the worker holds the current source
  rendering: false,
  pending: null,       // keep only the most recent slider position
  serial: 0,
  regions: {},
  maskFiles: {},
  drafting: false,
  full: null,          // current canvas and print dimensions
  actualSize: false,
  split: false,
  reveal: 50,
  laser: 0,            // long edge in inches for a laser print, or 0 for screen
  tone: "normal",      // laser line weight for printers that print light or heavy
};

// ------------------------------------------------------------------ worker

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

worker.onmessage = ({ data }) => {
  switch (data.type) {
    case "status":
      setStatus(data.text);
      break;
    case "ready":
      state.ready = true;
      state.defaults = data.defaults;
      state.params = { ...data.defaults, ...loadSaved() };
      state.regionDefaults = data.regions;
      buildMasks();
      buildStyles();
      buildControls();
      setStatus("Ready. Photos stay on this device.");
      if (state.source) sendSource();
      break;
    case "loaded":
      if (data.id !== state.loadId) return;
      state.loaded = true;
      buildMasks();
      requestRender();
      break;
    case "decode-failed":
      if (data.id === state.loadId) sendDecodedPixels(data.id);
      break;
    case "result":
      onResult(data);
      break;
    case "export":
      if (data.id === state.loadId && data.serial === state.serial) finishExport(data);
      break;
    case "error":
      if (data.stage !== "init" && data.id !== state.loadId) return;
      if (data.stage === "export") {
        if (data.serial !== state.serial) return;
        setOutputEnabled(true);
      } else if (data.stage === "render") {
        state.rendering = false;
        if (state.pending) { runPending(); return; }
      }
      showBusy(false);
      setStatus(`Error: ${data.message}`, true);
      console.error(data.message);
      break;
  }
};
worker.onerror = () => {
  showBusy(false);
  setOutputEnabled(false);
  setStatus("The engine stopped. Reload and try a smaller working size.", true);
};

setStatus("Loading the engine. The first visit downloads about 28 MB, then it works offline.");
worker.postMessage({ type: "init", ...config });

// ---------------------------------------------------------------- controls

function loadSaved() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY)) || {};
    const valid = {};
    for (const { key, type, min, max } of config.params) {
      const value = saved[key];
      if (type === "mode") {
        const options = config.styles.map(style => style.params[key] ?? state.defaults[key]);
        if (options.includes(value)) valid[key] = value;
        continue;
      }
      if (type === "toggle" ? typeof value === "boolean"
          : Number.isFinite(value) && value >= min && value <= max) valid[key] = value;
    }
    if (saved.print_scale === 2) valid.print_scale = 2;
    return valid;
  } catch { return {}; }
}
function save() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(state.params)); } catch { /* private mode */ }
}

function formatValue(spec, v) {
  const digits = (String(spec.step).split(".")[1] || "").length;
  return `${Number(v).toFixed(digits)}${spec.unit || ""}`;
}

const sizeButtons = [...document.querySelectorAll("[data-scale]")];
const printerButtons = [...document.querySelectorAll("[data-printer]")];
const laserButtons = [...document.querySelectorAll("[data-laser]")];
const toneButtons = [...document.querySelectorAll("[data-tone]")];

// The printer only changes the download, never the preview or the history.
function loadLaser() {
  try {
    const inches = Number(localStorage.getItem(LASER_KEY));
    return LASER_SIZES.includes(inches) ? inches : 0;
  } catch { return 0; }
}
function loadTone() {
  try {
    const tone = localStorage.getItem(TONE_KEY);
    return LASER_TONES.includes(tone) ? tone : "normal";
  } catch { return "normal"; }
}
function setTone(tone) {
  state.tone = tone;
  try { localStorage.setItem(TONE_KEY, tone); } catch { /* private mode */ }
  updatePrinter();
}
function setLaser(inches) {
  state.laser = inches;
  try { localStorage.setItem(LASER_KEY, String(inches)); } catch { /* private mode */ }
  updatePrinter();
}
let lastLaser = 6;
function updatePrinter() {
  const laser = state.laser;
  if (laser) lastLaser = laser;
  for (const b of printerButtons) {
    b.setAttribute("aria-pressed", String((b.dataset.printer === "laser") === Boolean(laser)));
  }
  for (const b of laserButtons) b.setAttribute("aria-pressed", String(Number(b.dataset.laser) === laser));
  for (const b of toneButtons) b.setAttribute("aria-pressed", String(b.dataset.tone === state.tone));
  $("#laser-sizes").hidden = !laser;
  $("#laser-tones").hidden = !laser;
  $(".print-size").hidden = Boolean(laser);
  $("#laser-dimensions").textContent = laser
    ? `${laser} in · ${laser * LASER_DPI} px` : "";
  $("#printer-help").textContent = laser
    ? `Pure black and white at ${LASER_DPI} dpi, with lines and gaps toner can hold. Print at 100% (actual size), not fit to page. If prints come out light, choose Darker.`
    : "Grey edges suit screens and inkjets.";
  els.download.textContent = laser ? "Download laser PNG" : "Download PNG";
}
for (const b of printerButtons) {
  b.addEventListener("click", () => setLaser(b.dataset.printer === "laser" ? lastLaser : 0));
}
for (const b of laserButtons) b.addEventListener("click", () => setLaser(Number(b.dataset.laser)));
for (const b of toneButtons) b.addEventListener("click", () => setTone(b.dataset.tone));
state.laser = loadLaser();
state.tone = loadTone();
updatePrinter();
const keepOnStyleChange = ["work_dim", "print_scale", "isolate", "auto_exposure", "seed",
                           "guided", "paper", "denoise", "midtones"];

function buildStyles() {
  for (const style of config.styles) {
    const button = document.createElement("button");
    button.textContent = style.name;
    button.addEventListener("click", () => {
      const keep = Object.fromEntries(keepOnStyleChange.map(k => [k, state.params[k]]));
      state.params = { ...state.defaults, ...style.params, ...keep };
      save();
      buildControls();
      if (state.source) requestRender();
      else loadSample();
    });
    els.styles.append(button);
  }
  for (const button of sizeButtons) {
    button.disabled = false;
    button.addEventListener("click", () => {
      const scale = Number(button.dataset.scale);
      if (scale === state.params.print_scale) return;
      state.params.print_scale = scale;
      save();
      requestRender();
    });
  }
}

function updateChoices() {
  for (const [i, button] of [...els.styles.children].entries()) {
    const target = { ...state.defaults, ...config.styles[i].params };
    const matches = config.params.every(({ key }) =>
      keepOnStyleChange.includes(key) || target[key] === state.params[key]);
    button.setAttribute("aria-pressed", String(matches));
  }
  for (const button of sizeButtons) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.scale) === state.params.print_scale));
  }
  const spiral = state.params.technique === "spiral";
  $("#regions").hidden = spiral;
  $("#spiral-hint").hidden = !spiral;
  els.dimensions.textContent = `${state.params.work_dim * state.params.print_scale} px long edge`;
}

function buildControls() {
  updateChoices();
  els.controls.replaceChildren();
  els.advanced.replaceChildren();
  for (const spec of config.params) {
    if (!(spec.key in state.defaults) || spec.type === "mode") continue;
    const { carved, technique } = state.params;
    if ((carved === false || technique === "classic") && spec.key === "guided") continue;
    if (technique === "spiral" && ["warp_strength", "crosshatch_threshold",
        "deep_shadow_threshold", "burin_noise", "bg_angle"].includes(spec.key)) continue;
    const id = `p-${spec.key}`;
    const row = document.createElement("div");
    row.className = spec.type === "toggle" ? "control toggle" : "control";

    if (spec.type === "toggle") {
      row.innerHTML = `<label for="${id}">${spec.label}
        ${spec.help ? `<span class="help">${spec.help}</span>` : ""}</label>
        <input type="checkbox" id="${id}" role="switch">`;
      const input = row.querySelector("input");
      input.checked = Boolean(state.params[spec.key]);
      input.addEventListener("change", () => {
        state.params[spec.key] = input.checked;
        save();
        requestRender();
      });
    } else {
      row.innerHTML = `
        <div class="control-head"><label for="${id}">${spec.label}</label><output for="${id}"></output></div>
        <input type="range" id="${id}" min="${spec.min}" max="${spec.max}" step="${spec.step}">
        ${spec.help ? `<p class="help">${spec.help}</p>` : ""}`;
      const input = row.querySelector("input");
      const output = row.querySelector("output");
      input.value = state.params[spec.key];
      output.textContent = formatValue(spec, input.value);
      input.addEventListener("input", () => {
        output.textContent = formatValue(spec, input.value);
        state.params[spec.key] = Number(input.value);
        requestRender(true);
      });
      input.addEventListener("change", () => {
        state.params[spec.key] = Number(input.value);
        save();
        requestRender();
      });
      input.addEventListener("dblclick", () => {
        input.value = state.defaults[spec.key];
        input.dispatchEvent(new Event("input"));
        input.dispatchEvent(new Event("change"));
      });
    }
    (spec.advanced ? els.advanced : els.controls).append(row);
  }
}

function buildMasks() {
  $("#mask-hint").hidden = state.loaded;
  if (state.ready) maskControls(els.masks, state.regionDefaults, state, requestRender, setStatus);
}

els.reset.addEventListener("click", () => {
  if (!state.ready) return;
  state.regions = {};
  state.maskFiles = {};
  buildMasks();
  state.params = { ...state.defaults };
  save();
  buildControls();
  requestRender();
});

// History belongs to one photo. Store only committed settings, sharing each
// immutable mask between edits. Neither photos nor masks go to localStorage.
const edits = [];
let editIndex = -1;

function updateHistory() {
  els.undo.disabled = editIndex <= 0;
  els.redo.disabled = editIndex + 1 >= edits.length;
}

function syncMasks(previous) {
  for (const name of Object.keys(state.regionDefaults)) {
    const mask = state.maskFiles[name];
    if (previous?.[name] === mask) continue;
    // Keep the original buffer for undo. The worker gets one copy per change.
    worker.postMessage({ type: "mask", id: state.loadId, name,
                         bytes: mask?.bytes, width: mask?.width, height: mask?.height });
  }
}

function rememberEdit() {
  const settings = JSON.stringify({ params: state.params, regions: state.regions });
  const current = edits[editIndex];
  if (current?.settings === settings && Object.keys(state.regionDefaults).every(
    name => current.masks[name] === state.maskFiles[name])) return;
  syncMasks(current?.masks);
  edits.length = editIndex + 1;
  edits.push({ settings, masks: { ...state.maskFiles } });
  // A single decoded mask can cost 5.76 MB. Limit their total as well as steps.
  while (edits.length > 31 || new Set(edits.flatMap(e => Object.values(e.masks))).size > 6) {
    edits.shift();
  }
  editIndex = edits.length - 1;
  updateHistory();
}

function stepHistory(delta) {
  const next = edits[editIndex + delta];
  if (!next) return;
  const focus = document.activeElement.id;
  const previous = state.maskFiles;
  editIndex += delta;
  const { params, regions } = JSON.parse(next.settings);
  state.params = params;
  state.regions = regions;
  state.maskFiles = { ...next.masks };
  syncMasks(previous);
  save();
  buildControls();
  buildMasks();
  updateHistory();
  document.getElementById(focus)?.focus({ preventScroll: true });
  requestRender();
}

els.undo.onclick = () => stepHistory(-1);
els.redo.onclick = () => stepHistory(1);
document.addEventListener("keydown", event => {
  if (!(event.ctrlKey || event.metaKey) || event.altKey || !state.loaded) return;
  const key = event.key.toLowerCase();
  if (key !== "z" && key !== "y") return;
  event.preventDefault();
  stepHistory(key === "y" || event.shiftKey ? 1 : -1);
});

// ------------------------------------------------------------------ input

function loadImage(blob, name) {
  if (!blob) return;
  if (state.source?.url) URL.revokeObjectURL(state.source.url);
  state.source = { blob, name: baseName(name), url: URL.createObjectURL(blob) };
  state.loadId++;
  state.drafting = state.rendering = state.loaded = false;
  state.pending = null;
  edits.length = 0;
  editIndex = -1;
  updateHistory();
  state.maskFiles = {};
  state.regions = {};
  buildMasks();
  state.full = null;
  state.reveal = 50;
  setSplit(false);
  if (state.actualSize) toggleZoom();
  els.print.replaceChildren();
  els.viewer.classList.remove("comparing");
  setOutputEnabled(false);
  els.orig.src = state.source.url;
  els.orig.onload = layoutPreview;
  els.viewer.classList.add("no-output");
  els.empty.hidden = true;
  els.viewer.hidden = false;
  if (window.matchMedia("(max-width: 760px)").matches) window.scrollTo(0, 0);
  const message = state.ready ? "Reading photo…" : "Waiting for the engine…";
  showBusy(true, message);
  setStatus(message);
  if (state.ready) sendSource();
}

// Preferred path: hand the original bytes to OpenCV, exactly like the CLI.
async function sendSource() {
  const id = state.loadId;
  try {
    const bytes = await state.source.blob.arrayBuffer();
    if (id === state.loadId) worker.postMessage({ type: "load", id, bytes }, [bytes]);
  } catch {
    if (id === state.loadId) sendDecodedPixels(id);
  }
}

// Fallback for formats OpenCV can't read (HEIC, AVIF…): let the browser decode.
async function sendDecodedPixels(id) {
  try {
    // Reuse the preview's decoder and its EXIF orientation. Some browsers can
    // display formats in an <img> that their createImageBitmap cannot read.
    await els.orig.decode();
    if (id !== state.loadId) return;
    const scale = Math.min(1, MAX_FALLBACK_EDGE / Math.max(els.orig.naturalWidth, els.orig.naturalHeight));
    const width = Math.max(1, Math.round(els.orig.naturalWidth * scale));
    const height = Math.max(1, Math.round(els.orig.naturalHeight * scale));
    const canvas = Object.assign(document.createElement("canvas"), { width, height });
    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(els.orig, 0, 0, width, height);
    const pixels = ctx.getImageData(0, 0, width, height).data.buffer;
    worker.postMessage({ type: "load", id, pixels, width, height }, [pixels]);
  } catch {
    if (id !== state.loadId) return;
    showBusy(false);
    URL.revokeObjectURL(state.source.url);
    state.source = null;
    els.orig.removeAttribute("src");
    els.viewer.hidden = true;
    els.empty.hidden = false;
    setStatus("Could not read this photo. Try a smaller image or a JPEG or PNG.", true);
  }
}

function baseName(name) {
  return (name || "portrait").replace(/\.[^.]+$/, "").replace(/[^\w-]+/g, "-").slice(0, 60) || "portrait";
}

for (const input of [els.file, els.camera]) {
  input.addEventListener("change", () => {
    const f = input.files?.[0];
    if (f) loadImage(f, f.name);
    input.value = "";
  });
}
document.querySelectorAll("[data-pick]").forEach((b) =>
  b.addEventListener("click", () => (b.dataset.pick === "camera" ? els.camera : els.file).click()));

async function loadSample() {
  const id = state.loadId;
  try {
    const res = await fetch("sample.jpg");
    if (!res.ok) throw new Error();
    const blob = await res.blob();
    if (id === state.loadId) loadImage(blob, "sample");
  } catch {
    if (id === state.loadId) setStatus("Could not load the sample. Try choosing a photo.", true);
  }
}
document.querySelectorAll("[data-sample]").forEach(b => b.addEventListener("click", loadSample));

// Drag and drop anywhere on the page, and paste from the clipboard.
window.addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("dragging"); });
window.addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("dragging"); });
window.addEventListener("drop", (e) => {
  e.preventDefault();
  document.body.classList.remove("dragging");
  const f = [...(e.dataTransfer?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f) loadImage(f, f.name);
});
window.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((x) => x.type.startsWith("image/"));
  if (item) loadImage(item.getAsFile(), "pasted");
});

// Photos shared to the installed app from the OS share sheet (see sw.js).
async function receiveSharedImage() {
  const url = new URL(location.href);
  const shared = url.searchParams.get("shared");
  if (!shared || !("caches" in window)) return;
  const id = state.loadId;
  // An already installed service worker can still send the old single-slot URL.
  const key = shared === "1" ? "shared-image" : `shared-image-${encodeURIComponent(shared)}`;
  try {
    const cache = await caches.open(`${config.id}-share`);
    const res = await cache.match(key);
    if (!res) throw new Error();
    const blob = await res.blob();
    const name = decodeURIComponent(res.headers.get("x-file-name") || "shared");
    if (id === state.loadId) loadImage(blob, name);
    await cache.delete(key);
  } catch {
    if (id === state.loadId) setStatus("Could not open the shared photo. Try choosing it again.", true);
  } finally {
    url.searchParams.delete("shared");
    history.replaceState(null, "", url);
  }
}
receiveSharedImage();

// ----------------------------------------------------------------- render

function requestRender(draft = false) {
  updateChoices();
  setOutputEnabled(false);
  setCompare(false);
  if (!state.ready || !state.loaded) return;
  if (!draft) rememberEdit();
  state.drafting = draft;
  state.pending = { type: "render", id: state.loadId, serial: ++state.serial, draft,
                    params: { ...state.params },
                    regions: state.params.technique === "spiral" ? {} : state.regions };
  if (draft) {
    // A keyboard change can fire both events in one frame. Skip redundant drafts.
    requestAnimationFrame(runPending);
  } else {
    runPending();
  }
}

// A drag back to its original value can finish without a change event.
for (const event of ["pointerup", "pointercancel", "focusout"]) {
  document.addEventListener(event, e => {
    if (!e.target.matches('input[type="range"]')) return;
    requestAnimationFrame(() => {
      if (state.drafting) { save(); requestRender(); }
    });
  });
}

function runPending() {
  if (state.rendering || !state.pending) return;
  state.rendering = true;
  const message = config.busyText || "Rendering…";
  showBusy(!state.pending.draft, message);
  if (!state.pending.draft || els.status.classList.contains("error")) setStatus(message);
  worker.postMessage(state.pending);
  state.pending = null;
}

function onResult({ id, bytes, width, height, draft, ms }) {
  if (id !== state.loadId) return;
  state.rendering = false;
  // Keep showing progress on long drags. Never enable exports for an old frame.
  if (state.pending && !(draft && state.pending.draft)) return runPending();
  showBusy(false);
  try {
    // Keep the same patch in view through a half-sized draft or a scale change.
    const center = state.actualSize && state.full ? viewCenter() : null;
    const image = showPrint(els.print, bytes, width, height);
    state.full = { image, width, height, draft, color: bytes.byteLength === 3 * width * height };
    els.viewer.classList.remove("no-output");
    layoutPreview();
    if (center) centerView(center);
    if (draft) {
      setStatus("Quick preview · release to render the print.");
    } else {
      const size = `${width} × ${height} px`;
      els.dimensions.textContent = size;
      setStatus(`Rendered ${size} in ${(ms / 1000).toFixed(1)} s.`);
      setOutputEnabled(true);
    }
  } catch (err) {
    setStatus("Could not display the print. Try a smaller size.", true);
    console.error(err);
  }
  runPending();
}

// The preview is drawn at screen resolution with stepwise halving: letting
// the browser scale a 1600 px render in one go produces heavy moiré.
function layoutPreview() {
  const srcW = state.full?.width || els.orig.naturalWidth;
  const srcH = state.full?.height || els.orig.naturalHeight;
  if (!srcW || !srcH) return;
  const pad = 32;
  const zoom = state.full?.draft ? state.params.work_dim * state.params.print_scale / Math.max(srcW, srcH) : 1;
  const scale = state.actualSize ? zoom : Math.min(1, (els.wrap.clientWidth - pad) / srcW,
                                                   (els.wrap.clientHeight - pad) / srcH);
  const cssW = Math.max(1, Math.floor(srcW * scale));
  const cssH = Math.max(1, Math.floor(srcH * scale));
  for (const el of [els.out, els.orig, els.print]) {
    el.style.width = `${cssW}px`;
    el.style.height = `${cssH}px`;
  }
  els.print.hidden = !state.actualSize;
  els.out.hidden = state.actualSize;
  positionDivider();
  if (!state.full || state.actualSize) return;
  els.wrap.scrollTo(0, 0);

  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.min(srcW, Math.round(cssW * dpr)));
  const h = Math.max(1, Math.min(srcH, Math.round(cssH * dpr)));
  const pitch = Math.max(w, h) * state.params.line_period / state.params.work_dim;
  drawPreview(state.full.image, els.out, w, h, pitch, state.full.color);
}
new ResizeObserver(() => layoutPreview()).observe(els.wrap);

function showBusy(on, text) {
  els.busy.hidden = !on;
  if (text) els.busyText.textContent = text;
}

function setStatus(text, isError = false) {
  els.status.textContent = text;
  els.status.classList.toggle("error", isError);
  if (state.rendering) els.busyText.textContent = text;
}

function setOutputEnabled(on) {
  for (const b of [els.download, els.svg, els.share, els.compare, els.split, els.zoom]) b.disabled = !on;
}

// ----------------------------------------------------------------- output

// PNG downloads and shares follow the printer choice. Each kind is cached
// for the current print until any setting changes.
function pngKey() { return state.laser ? `laser-${state.laser}-${state.tone}` : "png"; }

function requestExport(format) {
  if (!state.full || els.download.disabled) return;
  const cached = format !== "svg" && state.full.files?.[pngKey()];
  if (cached) return deliver(cached, format);
  setOutputEnabled(false);
  const laser = format === "svg" ? 0 : state.laser;
  setStatus(format === "svg" ? "Tracing ink outlines…"
            : laser ? `Preparing a ${laser} in laser print…` : "Encoding PNG…");
  worker.postMessage({ type: "export", id: state.loadId, serial: state.serial, format, laser,
                       tone: state.tone });
}

function finishExport({ bytes, format, laser, tone }) {
  const type = format === "svg" ? "image/svg+xml" : "image/png";
  const blob = new Blob([bytes], { type });
  blob.laser = laser;
  if (format !== "svg") {
    state.full.files ??= {};
    state.full.files[laser ? `laser-${laser}-${tone}` : "png"] = blob;
  }
  setOutputEnabled(true);
  const size = `${(blob.size / 1e6).toFixed(2)} MB`;
  setStatus(format === "svg" ? `SVG ready · ${size}`
            : laser ? `Laser PNG ready · ${laser} in at ${LASER_DPI} dpi · ${size}. Print at actual size.`
            : `PNG ready · ${size}`);
  deliver(blob, format);
}

async function deliver(blob, format) {
  const ext = format === "svg" ? "svg" : "png";
  const kind = blob.laser ? `-laser-${blob.laser}in` : "";
  const name = `${state.source.name}-${config.outputSuffix}${kind}.${ext}`;
  if (format === "share") {
    const file = new File([blob], name, { type: blob.type });
    if (!navigator.canShare?.({ files: [file] })) {
      setStatus("This browser can't share files. Use Download PNG.");
      return;
    }
    try { await navigator.share({ files: [file], title: `${config.name} ${config.outputSuffix}` }); }
    catch (e) {
      if (e.name === "NotAllowedError") setStatus("PNG ready. Tap Share again.");
      else if (e.name !== "AbortError") setStatus(`Share failed: ${e.message}`, true);
    }
    return;
  }
  const url = URL.createObjectURL(blob);
  Object.assign(document.createElement("a"), { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

els.download.addEventListener("click", () => requestExport("png"));
els.svg.addEventListener("click", () => requestExport("svg"));
els.share.addEventListener("click", () => requestExport("share"));
if (!("share" in navigator)) els.share.hidden = true;

// Hold to compare with the original photo.
const setCompare = (on) => els.viewer.classList.toggle("comparing", on && Boolean(state.full));
els.compare.addEventListener("pointerdown", () => setCompare(true));
for (const ev of ["pointerup", "pointerleave", "pointercancel"]) {
  els.compare.addEventListener(ev, () => setCompare(false));
}
els.compare.addEventListener("keydown", (e) => { if (e.key === " " || e.key === "Enter") setCompare(true); });
els.compare.addEventListener("keyup", () => setCompare(false));
els.compare.addEventListener("blur", () => setCompare(false));
els.compare.addEventListener("contextmenu", (e) => e.preventDefault());

// Map the split position to the visible portion of the image, including when
// a full-resolution tile is scrolled past the left edge of the viewport.
function visibleArea() {
  const box = els.wrap.getBoundingClientRect();
  const photo = els.orig.getBoundingClientRect();
  const left = Math.max(0, photo.left - box.left);
  const right = Math.min(els.wrap.clientWidth, photo.right - box.left);
  const top = Math.max(0, photo.top - box.top);
  const bottom = Math.min(els.wrap.clientHeight, photo.bottom - box.top);
  return { box, photo, left, right, top, bottom };
}

function positionDivider() {
  if (!state.split) return;
  const { box, photo, left, right, top, bottom } = visibleArea();
  const x = left + (right - left) * state.reveal / 100;
  const inset = Math.max(0, photo.right - box.left - x);
  els.orig.style.setProperty("--clip", `${inset}px`);
  Object.assign(els.divider.style, { left: `${x}px`, top: `${top}px`, height: `${bottom - top}px` });
  els.divider.setAttribute("aria-valuenow", state.reveal);
  els.divider.setAttribute("aria-valuetext", `${state.reveal}% original, ${100 - state.reveal}% print`);
}

function setSplit(on) {
  state.split = on;
  els.split.setAttribute("aria-pressed", String(on));
  els.viewer.classList.toggle("split", on);
  els.divider.hidden = !on;
  positionDivider();
}
els.split.onclick = () => {
  setSplit(!state.split);
  if (state.split) els.divider.focus({ preventScroll: true });
};
els.wrap.addEventListener("scroll", positionDivider);
els.divider.onpointerdown = event => {
  els.divider.setPointerCapture(event.pointerId);
};
els.divider.onpointermove = event => {
  if (!els.divider.hasPointerCapture(event.pointerId)) return;
  const { box, left, right } = visibleArea();
  const value = (event.clientX - box.left - left) / Math.max(1, right - left);
  state.reveal = Math.round(100 * Math.max(0, Math.min(1, value)));
  positionDivider();
};
els.divider.onkeydown = event => {
  if (event.key === "Escape") {
    setSplit(false);
    els.split.focus();
    return;
  }
  const step = event.shiftKey ? 10 : 1;
  const value = { Home: 0, End: 100, ArrowLeft: state.reveal - step,
    ArrowRight: state.reveal + step, ArrowUp: state.reveal + step, ArrowDown: state.reveal - step }[event.key];
  if (value === undefined) return;
  event.preventDefault();
  state.reveal = Math.max(0, Math.min(100, value));
  positionDivider();
};

function viewCenter() {
  const { box, photo } = visibleArea();
  return [(box.left + els.wrap.clientWidth / 2 - photo.left) / photo.width,
          (box.top + els.wrap.clientHeight / 2 - photo.top) / photo.height];
}

function centerView([x, y]) {
  const { box, photo } = visibleArea();
  els.wrap.scrollBy(photo.left - box.left + x * photo.width - els.wrap.clientWidth / 2,
                    photo.top - box.top + y * photo.height - els.wrap.clientHeight / 2);
  positionDivider();
}

function toggleZoom() {
  state.actualSize = !state.actualSize;
  els.viewer.classList.toggle("actual-size", state.actualSize);
  els.zoom.setAttribute("aria-pressed", String(state.actualSize));
  els.zoom.textContent = state.actualSize ? "Fit" : "100%";
  layoutPreview();
  if (state.actualSize) centerView([0.5, 0.4]);
}
els.zoom.addEventListener("click", toggleZoom);

// Native scrolling covers touch and trackpads. Drag the print with a mouse.
els.wrap.onpointerdown = event => {
  if (!state.actualSize || event.pointerType !== "mouse" || event.button !== 0) return;
  const { clientX, clientY, pointerId } = event;
  const { scrollLeft, scrollTop } = els.wrap;
  els.wrap.setPointerCapture(pointerId);
  els.wrap.onpointermove = e => {
    if (e.pointerId === pointerId) {
      els.wrap.scrollTo(scrollLeft + clientX - e.clientX, scrollTop + clientY - e.clientY);
    }
  };
};
els.wrap.onlostpointercapture = () => { els.wrap.onpointermove = null; };

// ---------------------------------------------------- install & updates

let installPrompt = null;
window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  installPrompt = e;
  els.install.hidden = false;
});
els.install.addEventListener("click", async () => {
  if (!installPrompt) return;
  installPrompt.prompt();
  await installPrompt.userChoice;
  installPrompt = null;
  els.install.hidden = true;
});
window.addEventListener("appinstalled", () => { els.install.hidden = true; });

let updateRequested = false;
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("sw.js").then((reg) => {
    const offerUpdate = (sw) => {
      els.toast.hidden = false;
      els.toast.querySelector("button").onclick = () => {
        updateRequested = true;
        sw.postMessage("skipWaiting");
      };
    };
    if (reg.waiting && navigator.serviceWorker.controller) offerUpdate(reg.waiting);
    reg.addEventListener("updatefound", () => {
      const sw = reg.installing;
      sw?.addEventListener("statechange", () => {
        if (sw.state === "installed" && navigator.serviceWorker.controller) offerUpdate(sw);
      });
    });
  }).catch((e) => console.warn("Service worker registration failed", e));

  // Reload only when the user asked for the update, not when a first-time
  // service worker claims this page.
  navigator.serviceWorker.addEventListener("controllerchange", () => {
    if (!updateRequested) return;
    updateRequested = false;
    location.reload();
  });
}

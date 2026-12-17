import config from "./config.js";
import { maskControls } from "./regions.js";
import { drawPreview, showPrint } from "./preview.js";

const $ = (sel) => document.querySelector(sel);
const STORE_KEY = `${config.id}-params`;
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
  compare: $("#compare"),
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
  drafting: false,
  full: null,          // current canvas and print dimensions
  actualSize: false,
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
      resetMasks();
      buildStyles();
      buildControls();
      setStatus("Ready. Photos stay on this device.");
      if (state.source) sendSource();
      break;
    case "loaded":
      if (data.id !== state.loadId) return;
      state.loaded = true;
      resetMasks();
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
const keepOnStyleChange = ["work_dim", "print_scale", "isolate", "auto_exposure", "seed", "guided", "paper"];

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

function resetMasks() {
  $("#mask-hint").hidden = state.loaded;
  if (state.ready) maskControls(els.masks, state.regionDefaults, state, worker, requestRender, setStatus);
}

els.reset.addEventListener("click", () => {
  if (!state.ready) return;
  for (const name of Object.keys(state.regions)) worker.postMessage({ type: "mask", id: state.loadId, name });
  resetMasks();
  state.params = { ...state.defaults };
  save();
  buildControls();
  requestRender();
});

// ------------------------------------------------------------------ input

function loadImage(blob, name) {
  if (!blob) return;
  if (state.source?.url) URL.revokeObjectURL(state.source.url);
  state.source = { blob, name: baseName(name), url: URL.createObjectURL(blob) };
  state.loadId++;
  state.drafting = state.rendering = state.loaded = false;
  state.pending = null;
  resetMasks();
  state.full = null;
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
    const image = showPrint(els.print, bytes, width, height);
    state.full = { image, width, height, color: bytes.byteLength === 3 * width * height };
    els.viewer.classList.remove("no-output");
    layoutPreview();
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
  const scale = state.actualSize ? 1 : Math.min(1, (els.wrap.clientWidth - pad) / srcW,
                                                   (els.wrap.clientHeight - pad) / srcH);
  const cssW = Math.max(1, Math.floor(srcW * scale));
  const cssH = Math.max(1, Math.floor(srcH * scale));
  for (const el of [els.out, els.orig, els.print]) {
    el.style.width = `${cssW}px`;
    el.style.height = `${cssH}px`;
  }
  els.print.hidden = !state.actualSize;
  els.out.hidden = state.actualSize;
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
  for (const b of [els.download, els.svg, els.share, els.compare, els.zoom]) b.disabled = !on;
}

// ----------------------------------------------------------------- output

function requestExport(format) {
  if (!state.full || els.download.disabled) return;
  if (format !== "svg" && state.full.png) return deliver(state.full.png, format);
  setOutputEnabled(false);
  setStatus(format === "svg" ? "Tracing ink outlines…" : "Encoding PNG…");
  worker.postMessage({ type: "export", id: state.loadId, serial: state.serial, format });
}

function finishExport({ bytes, format }) {
  const type = format === "svg" ? "image/svg+xml" : "image/png";
  const blob = new Blob([bytes], { type });
  if (format !== "svg") state.full.png = blob;
  setOutputEnabled(true);
  setStatus(`${format === "svg" ? "SVG" : "PNG"} ready · ${(blob.size / 1e6).toFixed(2)} MB`);
  deliver(blob, format);
}

async function deliver(blob, format) {
  const ext = format === "svg" ? "svg" : "png";
  const name = `${state.source.name}-${config.outputSuffix}.${ext}`;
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

function toggleZoom() {
  state.actualSize = !state.actualSize;
  els.viewer.classList.toggle("actual-size", state.actualSize);
  els.zoom.setAttribute("aria-pressed", String(state.actualSize));
  els.zoom.textContent = state.actualSize ? "Fit" : "100%";
  layoutPreview();
  if (state.actualSize) {
    els.wrap.scrollLeft = (els.wrap.scrollWidth - els.wrap.clientWidth) / 2;
    els.wrap.scrollTop = Math.max(0, els.wrap.scrollHeight * 0.4 - els.wrap.clientHeight / 2);
  }
}
els.zoom.addEventListener("click", toggleZoom);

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

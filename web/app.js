import config from "./config.js";

const $ = (sel) => document.querySelector(sel);
const STORE_KEY = `${config.id}-params`;
const MAX_FALLBACK_EDGE = 3200;   // cap for photos the browser has to decode for us

const els = {
  empty: $("#empty"),
  viewer: $("#viewer"),
  wrap: $("#canvas-wrap"),
  out: $("#out"),
  orig: $("#orig"),
  busy: $("#busy"),
  busyText: $("#busy-text"),
  status: $("#status"),
  controls: $("#controls"),
  advanced: $("#advanced-controls"),
  file: $("#file"),
  camera: $("#camera"),
  download: $("#download"),
  share: $("#share"),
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
  pending: false,
  full: null,          // full-resolution output canvas (export source)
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
      buildControls();
      setStatus("Ready. Everything runs on this device; photos are never uploaded.");
      if (state.source) sendSource();
      break;
    case "loaded":
      if (data.id !== state.loadId) return;
      state.loaded = true;
      requestRender();
      break;
    case "decode-failed":
      if (data.id === state.loadId) sendDecodedPixels(data.id);
      break;
    case "result":
      onResult(data);
      break;
    case "error":
      state.rendering = false;
      showBusy(false);
      setStatus(`Error: ${data.message}`, true);
      console.error(data.message);
      break;
  }
};
worker.onerror = (e) => setStatus(`The engine failed to start: ${e.message || e}`, true);

setStatus("Loading the engine. The first visit downloads about 28 MB, then it works offline.");
worker.postMessage({ type: "init", ...config });

// ---------------------------------------------------------------- controls

function loadSaved() {
  try { return JSON.parse(localStorage.getItem(STORE_KEY)) || {}; } catch { return {}; }
}
function save() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(state.params)); } catch { /* private mode */ }
}

function formatValue(spec, v) {
  const digits = (String(spec.step).split(".")[1] || "").length;
  return `${Number(v).toFixed(digits)}${spec.unit || ""}`;
}

function buildControls() {
  els.controls.replaceChildren();
  els.advanced.replaceChildren();
  for (const spec of config.params) {
    if (!(spec.key in state.defaults)) continue;
    const id = `p-${spec.key}`;
    const row = document.createElement("div");
    row.className = spec.type === "toggle" ? "control toggle" : "control";

    if (spec.type === "toggle") {
      row.innerHTML = `<label for="${id}">${spec.label}</label><input type="checkbox" id="${id}" role="switch">`;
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
      input.addEventListener("input", () => { output.textContent = formatValue(spec, input.value); });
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

els.reset.addEventListener("click", () => {
  if (!state.ready) return;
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
  state.loaded = false;
  state.full = null;
  setOutputEnabled(false);
  els.orig.src = state.source.url;
  els.orig.onload = layoutPreview;
  els.viewer.classList.add("no-output");
  els.empty.hidden = true;
  els.viewer.hidden = false;
  showBusy(true, state.ready ? "Reading photo…" : "Waiting for the engine…");
  if (state.ready) sendSource();
}

// Preferred path: hand the original bytes to OpenCV, exactly like the CLI.
async function sendSource() {
  const id = ++state.loadId;
  const bytes = await state.source.blob.arrayBuffer();
  worker.postMessage({ type: "load", id, bytes }, [bytes]);
}

// Fallback for formats OpenCV can't read (HEIC, AVIF…): let the browser decode.
async function sendDecodedPixels(id) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(state.source.blob, { imageOrientation: "from-image" });
  } catch {
    showBusy(false);
    els.viewer.hidden = true;
    els.empty.hidden = false;
    setStatus("This image format can't be read here. Try a JPEG or PNG.", true);
    return;
  }
  const scale = Math.min(1, MAX_FALLBACK_EDGE / Math.max(bitmap.width, bitmap.height));
  const width = Math.round(bitmap.width * scale);
  const height = Math.round(bitmap.height * scale);
  const canvas = document.createElement("canvas");
  Object.assign(canvas, { width, height });
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, width, height);
  bitmap.close?.();
  const pixels = ctx.getImageData(0, 0, width, height).data.buffer;
  worker.postMessage({ type: "load", id, pixels, width, height }, [pixels]);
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

document.querySelectorAll("[data-sample]").forEach((b) =>
  b.addEventListener("click", async () => {
    const res = await fetch("sample.jpg");
    loadImage(await res.blob(), "sample");
  }));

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
  if (!new URLSearchParams(location.search).has("shared") || !("caches" in window)) return;
  history.replaceState(null, "", location.pathname);
  const cache = await caches.open(`${config.id}-share`);
  const res = await cache.match("shared-image");
  if (!res) return;
  await cache.delete("shared-image");
  loadImage(await res.blob(), decodeURIComponent(res.headers.get("x-file-name") || "shared"));
}
receiveSharedImage();

// ----------------------------------------------------------------- render

function requestRender() {
  if (!state.ready || !state.loaded) return;
  if (state.rendering) { state.pending = true; return; }
  state.rendering = true;
  state.pending = false;
  showBusy(true, config.busyText || "Rendering…");
  worker.postMessage({ type: "render", params: { ...state.params } });
}

function onResult({ width, height, gray, ms }) {
  state.rendering = false;
  const g = new Uint8Array(gray);
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) {
    rgba[j] = rgba[j + 1] = rgba[j + 2] = g[i];
    rgba[j + 3] = 255;
  }
  const full = document.createElement("canvas");
  Object.assign(full, { width, height });
  full.getContext("2d").putImageData(new ImageData(rgba, width, height), 0, 0);
  state.full = full;
  els.viewer.classList.remove("no-output");
  layoutPreview();
  setOutputEnabled(true);
  setStatus(`Rendered ${width}×${height} in ${(ms / 1000).toFixed(1)} s.`);
  if (state.pending) requestRender();
  else showBusy(false);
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
  for (const el of [els.out, els.orig]) {
    el.style.width = `${cssW}px`;
    el.style.height = `${cssH}px`;
  }
  if (!state.full) return;

  const dpr = window.devicePixelRatio || 1;
  const w = Math.min(srcW, Math.round(cssW * dpr));
  const h = Math.min(srcH, Math.round(cssH * dpr));
  let src = state.full;
  while (src.width >= 2 * w && src.height >= 2 * h) {
    const half = document.createElement("canvas");
    Object.assign(half, { width: Math.ceil(src.width / 2), height: Math.ceil(src.height / 2) });
    const hctx = half.getContext("2d");
    hctx.imageSmoothingQuality = "high";
    hctx.drawImage(src, 0, 0, half.width, half.height);
    src = half;
  }
  Object.assign(els.out, { width: w, height: h });
  const ctx = els.out.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, 0, 0, w, h);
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
  for (const b of [els.download, els.share, els.compare, els.zoom]) b.disabled = !on;
}

// ----------------------------------------------------------------- output

function outputBlob() {
  return new Promise((resolve) => state.full.toBlob(resolve, "image/png"));
}
function outputName() {
  return `${state.source?.name || "portrait"}-${config.outputSuffix}.png`;
}

els.download.addEventListener("click", async () => {
  if (!state.full) return;
  const url = URL.createObjectURL(await outputBlob());
  const a = Object.assign(document.createElement("a"), { href: url, download: outputName() });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
});

els.share.addEventListener("click", async () => {
  if (!state.full) return;
  const file = new File([await outputBlob()], outputName(), { type: "image/png" });
  if (navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file], title: `${config.name} ${config.outputSuffix}` }); }
    catch (e) { if (e.name !== "AbortError") setStatus(`Share failed: ${e.message}`, true); }
  } else {
    setStatus("This browser can't share files. Use Download instead.");
  }
});
if (!("share" in navigator)) els.share.hidden = true;

// Hold to compare with the original photo.
const setCompare = (on) => els.viewer.classList.toggle("comparing", on && Boolean(state.full));
els.compare.addEventListener("pointerdown", () => setCompare(true));
for (const ev of ["pointerup", "pointerleave", "pointercancel"]) {
  els.compare.addEventListener(ev, () => setCompare(false));
}
els.compare.addEventListener("keydown", (e) => { if (e.key === " " || e.key === "Enter") setCompare(true); });
els.compare.addEventListener("keyup", () => setCompare(false));
els.compare.addEventListener("contextmenu", (e) => e.preventDefault());

els.zoom.addEventListener("click", () => {
  state.actualSize = !state.actualSize;
  els.viewer.classList.toggle("actual-size", state.actualSize);
  els.zoom.setAttribute("aria-pressed", String(state.actualSize));
  els.zoom.textContent = state.actualSize ? "Fit" : "100%";
  layoutPreview();
});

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

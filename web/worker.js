// Engine worker: runs the repository's own Python pipeline in Pyodide
// (CPython + NumPy + OpenCV compiled to WebAssembly), off the UI thread.
import { loadPyodide } from "./pyodide/pyodide.mjs";

let py = null;
let bridge = null;

const post = (msg, transfer) => self.postMessage(msg, transfer || []);
const status = (text) => post({ type: "status", text });

const BRIDGE = `
import dataclasses, importlib
import cv2
import numpy as np

_mod = importlib.import_module(MODULE)
_Params = getattr(_mod, PARAMS)
_render = getattr(_mod, RENDER)
_fields = {f.name: f for f in dataclasses.fields(_Params)}
_source = None

def defaults():
    return dataclasses.asdict(_Params())

def load_bytes(buf):
    """Decode file bytes exactly like the CLI's load_bgr. Returns False if OpenCV can't."""
    global _source
    data = np.frombuffer(buf.to_py(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return False
    if img.ndim == 2 or img.shape[2] == 3:
        upright = cv2.imdecode(data, cv2.IMREAD_COLOR)   # applies EXIF orientation
        if upright is not None:
            img = upright
    _source = _mod.to_bgr(img)
    return True

def load_rgba(buf, width, height):
    """Fallback for formats only the browser can decode (e.g. HEIC)."""
    global _source
    rgba = np.frombuffer(buf.to_py(), dtype=np.uint8).reshape(height, width, 4)
    _source = _mod.to_bgr(np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]]))

def render(params):
    kwargs = {}
    for k, v in params.to_py().items():
        if k in _fields:
            kind = type(_fields[k].default)
            kwargs[k] = kind(v) if kind in (int, float, bool) else v
    return _render(_source, _Params(**kwargs), verbose=True)
`;

async function init({ pyFile, pyModule, pyParams, pyRender }) {
  status("Starting Python…");
  py = await loadPyodide({
    indexURL: new URL("./pyodide/", self.location).href,
    stdout: (line) => status(line.replace(/^\[\w+\]\s*/, "")),
    stderr: (line) => console.warn(line),
  });
  status("Loading NumPy and OpenCV…");
  await py.loadPackage(["numpy", "opencv-python"], { messageCallback: () => {} });

  status("Loading the engine…");
  const src = await (await fetch(new URL(`./${pyFile}`, self.location))).text();
  py.FS.writeFile(`/home/pyodide/${pyFile}`, src);
  py.globals.set("MODULE", pyModule);
  py.globals.set("PARAMS", pyParams);
  py.globals.set("RENDER", pyRender);
  py.runPython(BRIDGE);

  bridge = Object.fromEntries(["load_bytes", "load_rgba", "render"].map((k) => [k, py.globals.get(k)]));
  const defaults = py.globals.get("defaults")().toJs({ dict_converter: Object.fromEntries });
  post({ type: "ready", defaults });
}

function load({ id, bytes, pixels, width, height }) {
  if (bytes) {
    const ok = bridge.load_bytes(new Uint8Array(bytes));
    post({ type: ok ? "loaded" : "decode-failed", id });
  } else {
    bridge.load_rgba(new Uint8Array(pixels), width, height);
    post({ type: "loaded", id });
  }
}

function render({ id, params }) {
  const t0 = performance.now();
  const out = bridge.render(params);
  try {
    const buf = out.getBuffer("u8");
    try {
      const [h, w] = buf.shape;
      const gray = new Uint8Array(buf.data.subarray(buf.offset, buf.offset + w * h));
      post({ type: "result", id, width: w, height: h, gray: gray.buffer,
             ms: Math.round(performance.now() - t0) }, [gray.buffer]);
    } finally {
      buf.release();
    }
  } finally {
    out.destroy();
  }
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "init") await init(data);
    else if (data.type === "load") load(data);
    else if (data.type === "render") render(data);
  } catch (err) {
    post({ type: "error", id: data.id, stage: data.type, message: String(err && err.message || err) });
  }
};

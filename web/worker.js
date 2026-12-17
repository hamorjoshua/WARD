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
_prepared = _key = None

def set_source(img):
    global _source, _prepared, _key
    _source = img
    _prepared = _key = None


def defaults():
    return dataclasses.asdict(_Params())

def load_bytes(buf):
    """Decode as in load_photo, falling back to the browser for unsupported formats."""
    data = np.frombuffer(buf.to_py(), dtype=np.uint8)
    try:
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            return False
        if img.ndim == 2 or img.shape[2] == 3:
            del img
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)   # applies EXIF orientation
            if img is None:
                return False
    except cv2.error:
        return False
    set_source(img)
    return True

def load_rgba(buf, width, height):
    """Fallback for formats only the browser can decode (e.g. HEIC)."""
    rgba = np.frombuffer(buf.to_py(), dtype=np.uint8).reshape(height, width, 4)
    set_source(np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]]))

def render(params):
    kwargs = {}
    for k, v in params.to_py().items():
        if k in _fields:
            kind = type(_fields[k].default)
            kwargs[k] = kind(v) if kind in (int, float, bool) else v
    global _prepared, _key
    p = _Params(**kwargs)
    key = (p.work_dim, p.isolate, p.auto_exposure)
    if _key != key:
        _prepared = _key = None
        _prepared = _mod.prepare_photo(_source, *key)
        _key = key
    result = _render(_source, p, prepared=_prepared)
    ok, png = cv2.imencode(".png", result, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError("Could not encode the print as a PNG.")
    return png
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
  for (const file of ["engraving_core.py", pyFile]) {
    const response = await fetch(new URL(file, self.location));
    if (!response.ok) throw new Error(`Could not load ${file}.`);
    py.FS.writeFile(`/home/pyodide/${file}`, await response.text());
  }
  py.globals.set("MODULE", pyModule);
  py.globals.set("PARAMS", pyParams);
  py.globals.set("RENDER", pyRender);
  py.runPython(BRIDGE);

  bridge = Object.fromEntries(["load_bytes", "load_rgba", "render"].map((k) => [k, py.globals.get(k)]));
  const defaults = py.runPython("defaults()");
  try {
    post({ type: "ready", defaults: defaults.toJs({ dict_converter: Object.fromEntries }) });
  } finally {
    defaults.destroy();
  }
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
      // Transfer the native grayscale PNG. No round trip through an RGBA
      // canvas, whose maximum size can be smaller than the requested print.
      const png = buf.data.slice(buf.offset, buf.offset + buf.nbytes);
      post({ type: "result", id, png: png.buffer,
             ms: Math.round(performance.now() - t0) }, [png.buffer]);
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

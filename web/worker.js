// Engine worker: runs the repository's own Python pipeline in Pyodide
// (CPython + NumPy + OpenCV compiled to WebAssembly), off the UI thread.
import { loadPyodide } from "./pyodide/pyodide.mjs";

let py = null;
let bridge = null;

const post = (msg, transfer) => self.postMessage(msg, transfer || []);
const status = (text) => post({ type: "status", text });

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
  py.FS.mkdir("/home/pyodide/models");
  for (const file of ["engraving_core.py", "engraving_form.py", "engraving_svg.py",
                      "models/yunet.onnx", pyFile, "engine.py"]) {
    const response = await fetch(new URL(file, self.location));
    if (!response.ok) throw new Error(`Could not load ${file}.`);
    py.FS.writeFile(`/home/pyodide/${file}`, new Uint8Array(await response.arrayBuffer()));
  }
  py.globals.set("MODULE", pyModule);
  py.globals.set("PARAMS", pyParams);
  py.globals.set("RENDER", pyRender);
  py.runPython("exec(open('engine.py').read())");

  bridge = Object.fromEntries(["load_bytes", "load_rgba", "set_mask", "render", "encode"].map((k) => [k, py.globals.get(k)]));
  const defaults = py.runPython("dict(defaults=dataclasses.asdict(_Params()), regions=REGIONS)");
  try {
    post({ type: "ready", ...defaults.toJs({ dict_converter: Object.fromEntries }) });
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

// Copy once out of WebAssembly memory, then transfer ownership to the UI.
function sendArray(out, meta) {
  try {
    const buf = out.getBuffer("u8");
    try {
      const bytes = buf.data.slice(buf.offset, buf.offset + buf.nbytes).buffer;
      post({ ...meta, bytes, height: buf.shape[0], width: buf.shape[1] }, [bytes]);
    } finally {
      buf.release();
    }
  } finally {
    out.destroy();
  }
}

self.onmessage = async ({ data }) => {
  const { id, serial, draft, format } = data;
  try {
    if (data.type === "init") await init(data);
    if (data.type === "load") load(data);
    if (data.type === "mask") {
      bridge.set_mask(data.name, new Uint8Array(data.bytes), data.width, data.height);
    }
    if (data.type === "render") {
      const start = performance.now();
      const out = bridge.render(data.params, data.regions, draft);
      sendArray(out, { type: "result", id, serial, draft, ms: Math.round(performance.now() - start) });
    }
    if (data.type === "export") {
      const laser = format === "svg" ? 0 : data.laser || 0;
      const tone = data.tone || "normal";
      sendArray(bridge.encode(format, laser, tone), { type: "export", id, serial, format, laser, tone });
    }
  } catch (err) {
    post({ type: "error", id, serial, stage: data.type, message: String(err && err.message || err) });
  }
};

#!/usr/bin/env python3
"""Assemble the installable web app into _site/ (used locally and by CI).

    python web/build.py            # build into _site/
    python -m http.server -d _site 8000

Steps: copy web/ (minus build tooling), the repository's pipeline script and
the reference portrait, download a pinned Pyodide runtime with only the
packages the pipeline needs (verified against Pyodide's lock file), and stamp
the service worker with the precache lists and a content hash.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

PYODIDE_VERSION = "314.0.8"
PYODIDE_CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"
PYODIDE_CORE = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm",
                "python_stdlib.zip", "pyodide-lock.json"]
PACKAGES = ["numpy", "opencv-python"]

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
SITE = ROOT / "_site"
CACHE = ROOT / ".cache" / f"pyodide-{PYODIDE_VERSION}"
NOT_SHIPPED = {"build.py", "make_icons.py", "README.md", "sw.js", "__pycache__"}


def fetch(name: str, sha256: str | None = None) -> Path:
    """Download a Pyodide file once into .cache/, verifying its hash if known."""
    dest = CACHE / name
    if dest.exists() and (sha256 is None or _sha256(dest) == sha256):
        return dest
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {name}")
    req = urllib.request.Request(PYODIDE_CDN + name, headers={"User-Agent": "engraving-web-build"})
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        partial = Path(tmp) / name
        with urllib.request.urlopen(req, timeout=120) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
            length = response.headers.get("Content-Length")
            if length is not None and output.tell() != int(length):
                raise OSError(f"Incomplete download of {name}")
        if sha256 is not None and _sha256(partial) != sha256:
            sys.exit(f"sha256 mismatch for {name}")
        partial.replace(dest)
    return dest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_value(key: str) -> str:
    m = re.search(rf'^\s*{key}:\s*"([^"]+)"', (WEB / "config.js").read_text(), re.M)
    if not m:
        sys.exit(f"config.js has no {key}")
    return m.group(1)


def assemble(site: Path) -> None:
    app_id, py_file = config_value("id"), config_value("pyFile")
    if app_id == "mellan":
        subprocess.run([sys.executable, str(ROOT / "sync_shared.py"), "--check"], check=True)
    print("copying app shell")
    for item in WEB.iterdir():
        if item.name in NOT_SHIPPED:
            continue
        if item.is_dir():
            shutil.copytree(item, site / item.name)
        else:
            shutil.copy2(item, site / item.name)
    manifest = json.loads((WEB / "manifest.webmanifest").read_text())
    labels = {key: config_value(key) for key in
              ("id", "name", "tagline", "headline", "outputSuffix", "busyText")}
    labels.update(title=manifest["name"], theme=manifest["theme_color"],
                  description=manifest["description"])
    template = (WEB / "index.html").read_text()
    (site / "index.html").write_text(template.format(**{k: html.escape(v) for k, v in labels.items()}))

    for module in ("engraving_core.py", "engraving_form.py", "engraving_svg.py", py_file):
        shutil.copy2(ROOT / module, site / module)
    shutil.copytree(ROOT / "models", site / "models")
    example = next((ROOT / "examples").glob("obama_*.png"))
    shutil.copy2(example, site / "proof.png")
    shutil.copy2(ROOT / "examples" / "obama.jpg", site / "sample.jpg")

    print(f"bundling Pyodide {PYODIDE_VERSION}")
    engine_dir = site / "pyodide"
    engine_dir.mkdir()
    for name in PYODIDE_CORE:
        shutil.copy2(fetch(name), engine_dir / name)
    lock = json.loads((engine_dir / "pyodide-lock.json").read_text())["packages"]
    wanted, queue = set(), list(PACKAGES)
    while queue:                       # include dependencies
        pkg = queue.pop()
        if pkg not in wanted:
            wanted.add(pkg)
            queue.extend(lock[pkg].get("depends", []))
    for pkg in sorted(wanted):
        info = lock[pkg]
        shutil.copy2(fetch(info["file_name"], info["sha256"]), engine_dir / info["file_name"])

    shell = sorted(p.relative_to(site).as_posix() for p in site.rglob("*")
                   if p.is_file() and not p.is_relative_to(engine_dir))
    engine = sorted(p.relative_to(site).as_posix() for p in engine_dir.iterdir())
    digest = hashlib.sha256()
    for rel in shell:
        digest.update(rel.encode())
        digest.update((site / rel).read_bytes())
    sw = (WEB / "sw.js").read_text()
    sw = (sw.replace("__APP_ID__", app_id)
            .replace("__BUILD__", digest.hexdigest()[:12])
            .replace("__ENGINE_VERSION__", PYODIDE_VERSION)
            .replace("__SHELL__", json.dumps(["./"] + shell))
            .replace("__ENGINE__", json.dumps(engine)))
    (site / "sw.js").write_text(sw)
    (site / ".nojekyll").write_text("")

    size = sum(p.stat().st_size for p in site.rglob("*") if p.is_file())
    print(f"assembled {size / 1e6:.1f} MB ({len(shell)} shell + {len(engine)} engine files)")


def main() -> None:
    # Keep the last working site available if a dependency download or build
    # step fails. Stage on the same filesystem for directory renames.
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        staged, previous = Path(tmp) / "site", Path(tmp) / "previous"
        staged.mkdir()
        assemble(staged)
        if SITE.exists():
            SITE.rename(previous)
        try:
            staged.rename(SITE)
        except OSError:
            if previous.exists():
                previous.rename(SITE)
            raise
    print(f"built {SITE.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()

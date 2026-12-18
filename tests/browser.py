"""Optional end-to-end test. Build _site and install Playwright with Chromium first."""
import base64
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import which
from threading import Thread
from xml.etree import ElementTree

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def exercise(page):
    def wait():
        page.wait_for_function("""() => !!document.querySelector('#status.error')
                                    || !document.querySelector('#download').disabled""")
        assert not page.locator("#status.error").count(), page.locator("#status").text_content()
        print(page.locator("#status").text_content())

    def download():
        with page.expect_download() as result:
            page.click("#download")
        item = result.value
        return item.suggested_filename, cv2.imread(str(item.path()), cv2.IMREAD_UNCHANGED)

    page.set_default_timeout(90000)
    page.wait_for_selector("#p-detail")
    page.locator(".empty-actions [data-sample]").click()
    wait()
    name, normal = download()
    assert name.startswith("sample-") and normal.shape == (1600, 1084)
    reference = cv2.imread(str(ROOT / "_site/proof.png"), cv2.IMREAD_GRAYSCALE)
    # OpenCV builds can differ in decoder rounding and GrabCut boundaries.
    assert cv2.absdiff(normal, reference).mean() < 3

    # A laser print is pure black and white at 600 dpi on the chosen long edge.
    page.click('[data-printer="laser"]')
    page.click('[data-laser="6"]')
    assert page.locator(".print-size").is_hidden()
    with page.expect_download() as result:
        page.click("#download")
    data = Path(result.value.path()).read_bytes()
    assert result.value.suggested_filename.endswith("-laser-6in.png")
    laser = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    assert laser.shape == (3600, 2439) and set(np.unique(laser)) <= {0, 255}
    assert data[24] == 1 and b"pHYs" in data[:64], "expected a 1-bit PNG declaring its dpi"
    ppm = int.from_bytes(data[data.index(b"pHYs") + 4:][:4], "big")
    assert round(ppm * 0.0254) == 600
    ink = cv2.resize((laser < 128).astype(np.float32), normal.shape[::-1], interpolation=cv2.INTER_AREA)
    assert abs(ink.mean() - (1 - normal.mean() / 255)) < 0.04
    # Darker thickens every line for printers that print light.
    page.click('[data-tone="darker"]')
    with page.expect_download() as result:
        page.click("#download")
    assert result.value.suggested_filename.endswith("-laser-6in.png")
    darker = cv2.imread(str(result.value.path()), cv2.IMREAD_GRAYSCALE)
    assert (darker < 128).mean() > (laser < 128).mean() + 0.01
    page.click('[data-tone="normal"]')
    page.click('[data-printer="screen"]')
    np.testing.assert_array_equal(download()[1], normal)
    assert page.locator("#undo").is_disabled()
    page.click("#split")
    divider = page.locator("#divider")
    original = page.locator("#orig")
    assert original.is_visible()
    divider.press("Shift+ArrowRight")
    assert divider.get_attribute("aria-valuenow") == "60"
    box = original.bounding_box()
    page.mouse.move(box["x"] + 0.6 * box["width"], box["y"] + 50)
    page.mouse.down()
    page.mouse.move(box["x"] + 0.3 * box["width"], box["y"] + 50, steps=4)
    page.mouse.up()
    assert abs(int(divider.get_attribute("aria-valuenow")) - 30) <= 1
    assert original.evaluate("el => getComputedStyle(el).clipPath.startsWith('inset(')")
    # Comparing never changes exports. Hold temporarily reveals the full photo.
    page.locator("#compare").focus()
    page.keyboard.down("Space")
    assert divider.is_hidden() and original.is_visible()
    page.keyboard.up("Space")
    assert divider.is_visible()
    np.testing.assert_array_equal(download()[1], normal)
    # SVG should be standalone, with holes and no embedded raster. Have
    # Chromium paint it, including the transform and compound fill rule.
    with page.expect_download() as result:
        page.click("#svg")
    svg = result.value
    assert svg.suggested_filename.endswith(".svg")
    markup = Path(svg.path()).read_text()
    root = ElementTree.fromstring(markup)
    assert root.attrib["viewBox"] == "0 0 1084 1600"
    assert root.find("{*}path").get("d").count("Z") > 100
    assert root.find(".//{*}image") is None
    rendered = page.evaluate("""async markup => {
        const url = URL.createObjectURL(new Blob([markup], {type: "image/svg+xml"}));
        const image = new Image();
        image.src = url;
        await image.decode();
        const canvas = document.createElement("canvas");
        canvas.width = image.width;
        canvas.height = image.height;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(image, 0, 0);
        URL.revokeObjectURL(url);
        return canvas.toDataURL().split(",")[1];
    }""", markup)
    pixels = cv2.imdecode(np.frombuffer(base64.b64decode(rendered), np.uint8), cv2.IMREAD_GRAYSCALE)
    error = cv2.absdiff(normal, pixels).mean()
    print(f"SVG mean absolute error {error:.2f} levels")
    assert error < 8
    # The same print must still be available after vector export.
    np.testing.assert_array_equal(download()[1], normal)
    page.click('[data-scale="2"]')
    wait()
    _, large = download()
    assert large.shape == (3200, 2168)
    proof = cv2.resize(large, normal.shape[::-1], interpolation=cv2.INTER_AREA)
    assert cv2.absdiff(normal, proof).mean() < 5
    page.click("#zoom")
    assert page.locator("#print").is_visible()
    canvas = page.locator("#canvas-wrap")
    start_x = canvas.evaluate("el => el.scrollLeft")
    page.mouse.move(120, 150)
    page.mouse.down()
    page.mouse.move(170, 150, steps=4)
    page.mouse.up()
    assert canvas.evaluate("el => el.scrollLeft") == start_x - 50
    assert divider.is_visible()
    divider.press("Escape")
    assert original.is_hidden() and divider.is_hidden()
    page.click("#zoom")

    # Verify a drag does not export half-sized or stale results.
    slider = page.locator("#p-detail")
    start = page.evaluate("performance.now()")
    slider.evaluate("""el => { el.value = 1.5; el.dispatchEvent(new Event("input")); }""")
    page.wait_for_function("""() => /Quick preview|Error/.test(document.querySelector('#status').textContent)""")
    print(f"Half-size preview in {page.evaluate('performance.now()') - start:.0f} ms")
    assert page.locator("#print canvas").evaluate("el => el.height") == 800
    assert page.locator("#download").is_disabled() and page.locator("#svg").is_disabled()
    slider.evaluate("""el => el.dispatchEvent(new Event("change"))""")
    wait()
    changed = download()[1]
    assert changed.shape == large.shape and not np.array_equal(large, changed)

    page.click("#reset")
    wait()
    page.click("#regions summary")
    mask = np.zeros((1600, 1084), np.uint8)
    mask[:800] = 255
    page.set_input_files("#mask-hair", {"name": "mask.png", "mimeType": "image/png",
                                         "buffer": cv2.imencode(".png", mask)[1].tobytes()})
    page.wait_for_selector("#hair-angle")
    wait()
    regional = download()[1]
    assert cv2.absdiff(regional[:800], normal[:800]).mean() > 10
    np.testing.assert_array_equal(regional[800:], normal[800:])
    # A failed replacement must preserve both the current mask and its print.
    page.set_input_files("#mask-hair", {"name": "broken.png", "mimeType": "image/png",
                                        "buffer": b"unreadable"})
    page.wait_for_selector("#status.error")
    assert page.locator("#mask-hair").evaluate("input => input.files[0].name") == "mask.png"
    np.testing.assert_array_equal(download()[1], regional)
    page.get_by_text("Clear hair mask").click()
    wait()
    np.testing.assert_array_equal(download()[1], normal)
    page.click("#undo")
    wait()
    assert page.locator("#mask-hair").evaluate("input => input.files[0].name") == "mask.png"
    np.testing.assert_array_equal(download()[1], regional)
    page.keyboard.press("Control+Shift+z")
    wait()
    np.testing.assert_array_equal(download()[1], normal)
    page.locator("#p-midtones").evaluate("""slider => {
        for (const value of [0.2, 0.4, 0.6]) {
            slider.value = value;
            slider.dispatchEvent(new Event("input"));
        }
        slider.dispatchEvent(new Event("change"));
    }""")
    wait()
    assert download()[1].mean() > normal.mean() + 5
    page.keyboard.press("Control+z")
    wait()
    assert page.locator("#p-midtones").input_value() == "0"
    np.testing.assert_array_equal(download()[1], normal)
    assert page.locator("#redo").is_enabled()
    page.click('[data-scale="2"]')
    wait()
    assert page.locator("#redo").is_disabled()

    # Replace a photo mid-render, then queue another style on the new photo.
    page.locator("#styles button").nth(1).click()
    assert page.locator("#download").is_disabled()
    page.set_input_files("#file", ROOT / "web/icons/icon-512.png")
    page.locator("#styles button").nth(2).click()
    wait()
    name, square = download()
    assert name.startswith("icon-512-") and square.shape == (3200, 3200)
    assert page.locator("#mask-hair").evaluate("input => input.files.length") == 0
    page.click(".advanced summary")
    page.locator("#p-work_dim").evaluate("""slider => {
        slider.value = 2400;
        slider.dispatchEvent(new Event("change"));
    }""")
    wait()
    _, maximum = download()
    assert maximum.shape == (4800, 4800)
    assert page.locator("#print canvas").count() == 2
    assert maximum.min() < 50 and maximum.max() > 200

    page.evaluate("navigator.serviceWorker.ready")
    page.context.set_offline(True)
    page.set_viewport_size({"width": 390, "height": 844})
    page.reload()
    page.wait_for_selector("#p-detail")
    assert page.locator('[data-scale="2"]').get_attribute("aria-pressed") == "true"
    page.click("#reset")
    page.locator(".empty-actions [data-sample]").click()
    wait()
    _, offline = download()
    np.testing.assert_array_equal(offline, normal)
    assert page.locator("#undo").is_disabled()
    page.click("#split")
    assert divider.is_visible()
    page.click("#split")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print("Offline output matches the online proof.")
    # The paper proof is a colour PNG even when rendered offline.
    page.locator("#p-paper").evaluate("el => el.click()")
    wait()
    paper = download()[1]
    assert paper.shape == (*normal.shape, 3)
    assert np.mean(np.abs(paper[:, :, 2].astype(float) - paper[:, :, 0])) > 3
    page.locator("#p-paper").evaluate("el => el.click()")
    wait()
    page.locator("#styles button", has_text="Classic").click()
    wait()
    classic = download()[1]
    assert cv2.absdiff(normal, classic).mean() > 10
    if page.locator("#styles button", has_text="Spiral").count():
        page.locator("#styles button", has_text="Spiral").click()
        wait()
        assert page.locator("#regions").is_hidden()
        assert page.locator("#spiral-hint").is_visible()
        assert download()[1].mean() > 100
        with page.expect_download() as result:
            page.click("#svg")
        root = ElementTree.fromstring(Path(result.value.path()).read_bytes())
        d = root.find("{*}path").get("d")
        assert (d.count("M"), d.count("Z")) == (1, 1)
    print("Classic, paper and available vector modes passed offline.")
    # A subpixel stripe pattern should become an even grey on a narrow display.
    error = page.evaluate("""async () => {
        const { drawPreview } = await import("./preview.js");
        const src = document.createElement("canvas");
        src.width = src.height = 640;
        const ctx = src.getContext("2d");
        ctx.fillStyle = "white";
        for (let y = 0; y < 640; y += 4) ctx.fillRect(0, y, 640, 2);
        const image = new Image();
        image.src = src.toDataURL();
        await image.decode();
        const dest = document.createElement("canvas");
        drawPreview(image, dest, 181, 181, 4 * 181 / 640);
        const rgba = dest.getContext("2d").getImageData(0, 6, 1, 169).data;
        return Math.max(...rgba.filter((_, i) => i % 4 === 0).map(v => Math.abs(v - 128)));
    }""")
    assert error < 5, error

    # A format decoded by the browser must use the photo's actual dimensions.
    source = {"name": "landscape.svg", "mimeType": "image/svg+xml",
              "buffer": b'<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100">'
                        b'<rect width="200" height="100" fill="#888"/></svg>'}
    page.set_input_files("#file", source)
    wait()
    name, landscape = download()
    assert name.startswith("landscape-") and landscape.shape[:2] == (800, 1600)
    # A canvas readback failure after a successful decode must leave the picker usable.
    page.evaluate("""() => {
        const original = CanvasRenderingContext2D.prototype.getImageData;
        CanvasRenderingContext2D.prototype.getImageData = function (...args) {
            if (this.canvas.width === 200 && this.canvas.height === 100) {
                CanvasRenderingContext2D.prototype.getImageData = original;
                throw new Error("Canvas readback failed");
            }
            return original.apply(this, args);
        };
    }""")
    page.set_input_files("#file", source)
    page.wait_for_selector("#status.error")
    assert page.locator("#empty").is_visible() and page.locator("#busy").is_hidden()

    # Separate incoming shares must keep their names and pixels until consumed.
    shares = []
    for path in ("sample.jpg", "icons/icon-512.png"):
        with page.expect_response(lambda r: r.url.endswith("/share-target") and r.status == 303) as redirect:
            page.evaluate("""async path => {
                const form = new FormData();
                form.append("image", await (await fetch(path)).blob(), path.split("/").pop());
                await fetch("share-target", {method: "POST", body: form});
            }""", path)
        shares.append(redirect.value.headers["location"])
    assert shares[0] != shares[1]
    for url, expected, width in zip(shares, ("sample-", "icon-512-"), (1084, 1600)):
        page.goto(url)
        wait()
        name, print_image = download()
        assert name.startswith(expected) and print_image.shape[:2] == (1600, width)


if __name__ == "__main__":
    handler = partial(SimpleHTTPRequestHandler, directory=str(ROOT / "_site"))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as pw:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(executable_path=which("chromium") or which("google-chrome"))
        try:
            tab = browser.new_page()
            tab.goto(f"http://127.0.0.1:{server.server_port}/")
            exercise(tab)
        finally:
            browser.close()
            server.shutdown()

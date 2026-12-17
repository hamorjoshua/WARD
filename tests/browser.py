"""Optional end-to-end test. Build _site and install Playwright with Chromium first."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import which
from threading import Thread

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
    page.click('[data-scale="2"]')
    wait()
    _, large = download()
    assert large.shape == (3200, 2168)
    proof = cv2.resize(large, normal.shape[::-1], interpolation=cv2.INTER_AREA)
    assert cv2.absdiff(normal, proof).mean() < 5
    page.click("#zoom")
    assert page.locator("#print").is_visible()
    page.click("#zoom")

    # Replace a photo mid-render, then queue another style on the new photo.
    page.locator("#styles button").nth(1).click()
    assert page.locator("#download").is_disabled()
    page.set_input_files("#file", ROOT / "web/icons/icon-512.png")
    page.locator("#styles button").nth(2).click()
    wait()
    name, square = download()
    assert name.startswith("icon-512-") and square.shape == (3200, 3200)
    page.click(".advanced summary")
    page.locator("#p-work_dim").evaluate("""slider => {
        slider.value = 2400;
        slider.dispatchEvent(new Event("change"));
    }""")
    wait()
    _, maximum = download()
    assert maximum.shape == (4800, 4800)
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
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print("Offline output matches the online proof.")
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


if __name__ == "__main__":
    handler = partial(SimpleHTTPRequestHandler, directory=str(ROOT / "_site"))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as pw:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(executable_path=which("chromium"))
        try:
            tab = browser.new_page()
            tab.goto(f"http://127.0.0.1:{server.server_port}/")
            exercise(tab)
        finally:
            browser.close()
            server.shutdown()

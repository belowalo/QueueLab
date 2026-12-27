"""Run isolated UI regressions against the invented static interview fixture."""

from pathlib import Path
from http.server import SimpleHTTPRequestHandler, HTTPServer
import json
import os
from threading import Thread
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "research/15D"
RUN = ROOT / "private/runs/15D"
EXPECTED = ["+0.01792", "+0.12000", "+0.10917", "+0.06153", "+0.04208"]


class OfflineSite(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SITE), **kwargs)

    def log_message(self, *args):
        pass


def check(page, url, width, height):
    page.set_viewport_size({"width": width, "height": height})
    page.goto(url)
    assert page.locator("#gain").inner_text() == EXPECTED[0]
    page.keyboard.press("Tab")
    assert page.locator("#quantity:focus").count() == 1
    page.keyboard.press("ArrowRight")
    assert page.locator("#quantityValue").inner_text() == "41"
    page.keyboard.press("Tab")
    page.keyboard.press("Space")
    assert "unknown" in page.locator("#label").inner_text()
    page.keyboard.press("Space")
    page.keyboard.press("Tab")
    assert page.locator('input[name="study"]:focus').count() == 1
    snapshots = []
    for i, expected in enumerate(EXPECTED):
        if i:
            page.keyboard.press("ArrowRight")
        assert page.locator("#gain").inner_text() == expected
        assert page.locator('input[name="study"]:checked').input_value() == str(i + 1)
        metric = page.evaluate("""() => {
          const cards = [...document.querySelectorAll('.grid > *')].map(el=>el.getBoundingClientRect());
          return {client: document.documentElement.clientWidth, scroll: document.documentElement.scrollWidth,
                  stacked: cards[1].top > cards[0].top,
                  clipped: [...document.querySelectorAll('th, td, button, summary, h2, .select span')]
                      .filter(el=>el.clientWidth && el.scrollWidth>el.clientWidth+1).map(el=>el.innerText)};
        }""")
        assert metric["client"] == metric["scroll"] and not metric["clipped"], metric
        assert metric["stacked"] == (width <= 736), metric
        snapshots.append(metric)
    page.locator("#right").press("Home")
    assert page.locator("#gain").inner_text().startswith("-")
    assert page.locator("#compact").is_visible() == (width <= 736)
    assert page.locator("#gain").inner_text() in page.locator("#compact").text_content()
    page.locator("#restore").press("Enter")
    assert page.locator("#gain").inner_text() == EXPECTED[4]
    page.locator("summary").first.press("Enter")
    assert page.locator("#rows table").is_visible()
    page.locator('input[value="2"][name="study"]').click()
    page.locator("#left").press("End")
    assert page.locator("#rows tbody tr td:nth-child(3)").all_inner_texts() == ["100%"] * 4
    page.locator('input[value="3"][name="study"]').click()
    page.locator("#missing").press("Space")
    assert "3 of 4" in page.locator("#effects").inner_text()
    assert page.locator("#left").is_disabled()
    page.locator('input[value="4"][name="study"]').click()
    page.locator("#seed").select_option(label="83")
    page.locator("#right").press("End")
    assert page.locator("#gain").inner_text() != EXPECTED[3]
    assert page.locator("#rows table").count() == 3
    assert page.evaluate("document.documentElement.clientWidth===document.documentElement.scrollWidth")
    page.locator("#restore").click()
    assert page.locator("#gain").inner_text() == EXPECTED[3]
    page.screenshot(path=str(RUN / f"example-{width}.png"), full_page=True)
    return {"viewport": [width, height], "measurements": snapshots, "default_gains": EXPECTED}


def main():
    RUN.mkdir(exist_ok=True, parents=True)
    browser_path = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe"
    with HTTPServer(("127.0.0.1", 0), OfflineSite) as server, sync_playwright() as runtime:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        url = f"http://127.0.0.1:{server.server_port}/"
        browser = runtime.chromium.launch(executable_path=str(browser_path), headless=True,
                                          args=["--disable-gpu", "--renderer-process-limit=1", "--disable-background-networking"])
        try:
            context = browser.new_context(service_workers="block")
            blocked, errors, runs = [], [], []
            def restrict(route):
                if route.request.url in (url, url + "example.js"):
                    route.continue_()
                else:
                    blocked.append(route.request.url)
                    route.abort()
            context.route("**/*", restrict)
            for width, height in ((1280, 900), (390, 844), (320, 720)):
                page = context.new_page()
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                runs.append(check(page, url, width, height))
                page.close()
            assert not errors and not blocked, (errors, blocked)
            receipt = {"fictional": True, "engine": browser.version, "errors": errors, "blocked": blocked, "runs": runs}
            (RUN / "browser.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(browser.version, "PASS", [(r["viewport"], r["measurements"][0]) for r in runs])
        finally:
            browser.close()
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    main()

"""Inspect and extract the closed synthetic bundle, then test its file URL offline."""

from html.parser import HTMLParser
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "private/runs/16D"


def import_local(name, path):
    spec = spec_from_file_location(name, ROOT / path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bundle = import_local("bundle", "research/16D/package.py")
legacy = import_local("offline_controls", "tests/job15D/browser_check.py")
BAD = re.compile(
    r"(?i)(?:[a-z]:[\\/]|\\\\|(?:https?|file|ftp|data|javascript):|localhost|127\.0\.0\.1"
    r"|users[\\/]|private[\\/]|runs[\\/]|research[\\/]|coordination[\\/]|[.](?:h5|hdf5|csv|parquet|pkl|npz|joblib|npy|pt|onnx)\b"
    r"|(?:2017|2040)[-]?\d\d[-]?\d\d|api[_-]?key|bearer\s|access[_-]?token|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}"
    r"|fetch\s*\(|XMLHttpRequest|WebSocket|@import|url\s*\()"
)


class Dependencies(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag in {"embed", "object", "iframe", "form", "img", "video", "audio", "link", "base"}:
            raise ValueError("Unexpected resource element")
        for name, value in attrs:
            if name.startswith("on") or name in ("srcset", "action", "poster"):
                raise ValueError("Unexpected active attribute")
            if name in ("href", "src"):
                self.links.append((tag, name, value))


def inspect(path):
    allowed = {bundle.PREFIX + name for name in bundle.ALL}
    with ZipFile(path) as archive:
        members = archive.infolist()
        if (set(archive.namelist()) != allowed or len(members) != len(allowed)
                or archive.comment or any(m.file_size > 100_000 or m.extra or m.comment or m.flag_bits
                                          or m.external_attr >> 16 != 0o100644 for m in members)):
            raise ValueError("Unexpected ZIP inventory, attributes or size")
        if archive.testzip() is not None:
            raise ValueError("Bad CRC")
        files = {PurePosixPath(m.filename).name: archive.read(m) for m in members}
    expected_manifest = "".join(f"{bundle.checksum(files[name])}  {name}\n" for name in bundle.FILES)
    if files["SHA256SUMS.txt"].decode("ascii") != expected_manifest:
        raise ValueError("Mismatch in SHA256SUMS")
    for name, data in files.items():
        content = data.decode("utf-8")
        if BAD.search(content) or "\x00" in content:
            raise ValueError(f"Private path, external reference or data marker in {name}")
        if name.endswith(".html"):
            parsed = Dependencies()
            parsed.feed(content)
            expected = ([("script", "src", "example.js"), ("a", "href", "walkthrough.html")] if name == "index.html"
                        else [("a", "href", "index.html")] * 2)
            if parsed.links != expected:
                raise ValueError(f"Unexpected links in {name}")
    assert files == bundle.contents()
    return files


class GuideFirst:
    """Exercise the new first stop before the prior demo keyboard sequence."""

    def __init__(self, page):
        self.page = page

    def __getattr__(self, name):
        return getattr(self.page, name)

    def goto(self, url):
        self.page.goto(url)
        self.page.keyboard.press("Tab")
        assert self.page.locator('a[href="walkthrough.html"]:focus').count() == 1


def verify_browser(folder):
    # Reuse the earlier generated interaction assertions with a new evidence destination.
    legacy.RUN = RUN
    errors, requests = [], set()
    url = (folder / "index.html").as_uri()
    guide = (folder / "walkthrough.html").as_uri()
    script = (folder / "example.js").as_uri()
    chrome = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe"
    with sync_playwright() as api:
        browser = api.chromium.launch(executable_path=str(chrome), headless=True, args=[
            "--disable-gpu", "--renderer-process-limit=1", "--disable-background-networking",
        ])
        try:
            context = browser.new_context(offline=True, service_workers="block")
            context.on("request", lambda req: requests.add(req.url))
            def restrict(route):
                if route.request.url in (url, guide, script):
                    route.continue_()
                else:
                    errors.append("off-bundle resource attempted")
                    route.abort()
            context.route("**/*", restrict)
            runs = []
            for width, height in ((1280, 900), (390, 844), (320, 720)):
                page = context.new_page()
                page.on("pageerror", lambda error: errors.append(str(error)))
                runs.append(legacy.check(GuideFirst(page), url, width, height))
                assert page.url == url and page.url.startswith("file:")
                page.locator('a[href="walkthrough.html"]').press("Enter")
                page.wait_for_url(guide)
                assert page.locator("article").count() == 5
                assert page.locator("h1").is_visible()
                assert page.evaluate("document.documentElement.scrollWidth===document.documentElement.clientWidth")
                notes = page.locator("article b").all_inner_texts()
                assert [line.split()[-1] for line in notes] == legacy.EXPECTED
                page.screenshot(path=str(RUN / f"notes-{width}.png"), full_page=True)
                page.get_by_role("link", name="Return to the fictional exercise").press("Enter")
                page.wait_for_url(url)
                assert page.locator("#gain").inner_text() == legacy.EXPECTED[0]
                page.close()
            assert not errors and requests == {url, guide, script}, (errors, len(requests))
            return {"engine": browser.version, "offline": True, "scheme": "file", "errors": errors,
                    "resources": sorted(Path(x).name for x in requests), "checks": runs}
        finally:
            browser.close()


def main():
    assert sys.flags.optimize == 0, "Run without -O"
    RUN.mkdir(parents=True, exist_ok=True)
    archive = bundle.OUTPUT
    pin = bundle.checksum(archive.read_bytes())
    assert archive.with_suffix(".zip.sha256").read_text(encoding="ascii") == f"{pin}  {archive.name}\n"
    files = inspect(archive)
    with TemporaryDirectory(dir=RUN, prefix="Fictional demo Łódź ") as temp:
        repeat = Path(temp) / "repeat.zip"
        bundle.build(repeat)
        assert repeat.read_bytes() == archive.read_bytes()
        with ZipFile(archive) as opened:
            opened.extractall(temp)
        folder = Path(temp) / bundle.PREFIX
        assert set(p.name for p in folder.iterdir()) == set(bundle.ALL)
        assert all((folder / k).read_bytes() == v for k, v in files.items())
        receipt = verify_browser(folder)
    receipt.update({"synthetic": True, "parent_hashes": bundle.verify_prior(), "archive": pin,
                    "bytes": archive.stat().st_size, "repeat_exact": True,
                    "inventory": {name: bundle.checksum(data) for name, data in files.items()}})
    (RUN / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("PASS", pin, receipt["bytes"], "bytes", receipt["engine"], receipt["resources"])


if __name__ == "__main__":
    main()

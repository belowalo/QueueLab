"""Reproducible offline ZIP of the pinned 15D invented demo. No live input adapter."""

from hashlib import sha256
from html import escape
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo, ZIP_STORED


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "research/15D"
PROOF = ROOT / "private/runs/15D"
OUTPUT = HERE / "Warsaw-five-fictional.zip"
PREFIX = "Warsaw-five-fictional/"
FILES = ("README.md", "example.js", "index.html", "walkthrough.html")
ALL = (*FILES, "SHA256SUMS.txt")


def checksum(data):
    return sha256(data).hexdigest()


def verify_prior():
    handoff = (ROOT / "coordination/handoffs/15D.md").read_text(encoding="utf-8")
    records = re.findall(r"\| `([^\n`]+)` \| `([a-f0-9]{64})` \|", handoff)
    if len(records) != 10:
        raise ValueError("Unexpected 15D receipt inventory")
    for path, expected in records:
        if not path.startswith(("research/15D/", "tests/job15D/", "private/runs/15D/")) or ".." in path:
            raise ValueError("Unrecognized prior output")
        if checksum((ROOT / path).read_bytes()) != expected:
            raise ValueError(f"Prior artifact drift: {path}")
    return len(records)


def guide():
    prose = (SOURCE / "walkthrough.md").read_text(encoding="utf-8")
    sections = prose.split("## Repeat the checks")
    if len(sections) != 2:
        raise ValueError("Unexpected presenter notes boundary")
    paragraphs = []
    for block in sections[0].strip().split("\n\n"):
        if block.startswith("Open [index.html]"):
            continue
        if block.startswith("# "):
            paragraphs.append("<h1>" + escape(block[2:]) + "</h1>")
        elif block.startswith("## "):
            paragraphs.append("<h2>" + escape(block[3:]) + "</h2>")
        elif block.startswith("|"):
            for line in block.splitlines()[2:]:
                title, score, answer = [escape(cell.strip()) for cell in line.strip("|").split("|")]
                paragraphs.append(f"<article><h3>{title}</h3><b>Fictional difference {score}</b><p>{answer}</p></article>")
        else:
            markup = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escape(block))
            paragraphs.append("<p>" + markup + "</p>")
    return """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>QueueLab · Synthetic interview walkthrough</title>
<style>
body{font:1rem/1.6 system-ui,sans-serif;background:#f5f7f2;color:#17362d;margin:auto;width:min(100% - 2rem,44rem);padding-block:1rem 3rem}
h1,h2,h3{line-height:1.2;letter-spacing:-.025em}
h1{font-size:clamp(2rem,6vw,3.1rem)}
h2{border-top:1px solid #a1bbae;padding-top:1rem}
h3{margin-top:0}
a{display:inline-block;padding:.6rem .85rem;color:#fff;background:#1e503e;border-radius:.5rem;font-weight:700}
a:focus-visible{outline:3px solid #633896;outline-offset:3px}
article{margin:1rem 0;padding:1rem;background:#fff;border:1px solid #c0d6c7;border-radius:.8rem}
article p{margin-bottom:0}
b{color:#55378b}
@media print{a{display:none}article{break-inside:avoid}}
</style></head><body><main>
<a href="index.html">Open the five-study demo</a>
<p><strong>Generated exercise only.</strong> Every order and forecast is invented.
Choose each question in sequence. The sliders change probabilities directly.
Use Restore example before moving on. Inspect all invented inputs to see the paired rows.</p>
""" + "\n".join(paragraphs) + """
<a href="index.html">Return to the fictional exercise</a>
</main></body></html>
"""


def contents():
    verify_prior()
    html = (SOURCE / "index.html").read_text(encoding="utf-8")
    if html.count("</h1>") != 1:
        raise ValueError("Expected one demo heading")
    link = '<p><a style="display:inline-block;color:#cbf2ce;padding:.6rem 0;font-weight:700" href="walkthrough.html">Four-minute walkthrough and answers</a></p>'
    html = html.replace("</h1>", "</h1>\n      " + link)
    payload = {
        "README.md": (HERE / "README.md").read_bytes(),
        "example.js": (SOURCE / "example.js").read_bytes(),
        "index.html": html.encode("utf-8"),
        "walkthrough.html": guide().encode("utf-8"),
    }
    payload["SHA256SUMS.txt"] = "".join(f"{checksum(payload[name])}  {name}\n" for name in FILES).encode("ascii")
    return payload


def build(output):
    payload = contents()
    with ZipFile(output, "x", compression=ZIP_STORED) as archive:
        for name in ALL:
            info = ZipInfo(PREFIX + name, (2000, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload[name])


if __name__ == "__main__":
    build(OUTPUT)
    line = f"{checksum(OUTPUT.read_bytes())}  {OUTPUT.name}\n"
    with (HERE / "Warsaw-five-fictional.zip.sha256").open("x", encoding="ascii", newline="\n") as receipt:
        receipt.write(line)
    print(line, end="")

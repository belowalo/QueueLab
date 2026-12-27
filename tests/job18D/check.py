"""Check local citation anchors and emit a deterministic documentation receipt."""
from pathlib import Path
import hashlib
import re

memo = Path("research/18D/decision.md")
body = memo.read_text(encoding="utf-8")
refs = re.findall(r"\[([^\]]+)\]\(([^)]+)#L(\d+)\)", body)
if len(refs) != body.count("](") or len(refs) < 20:
    raise ValueError("Missing line references")
files = {memo, Path(__file__).relative_to(Path.cwd())}
for label, path, number in refs:
    source = (memo.parent / path).resolve().relative_to(Path.cwd())
    if source.suffix != ".md" or label not in (source.stem, source.parent.name):
        raise ValueError(source)
    line = source.read_text(encoding="utf-8-sig").splitlines()[int(number)-1]
    if not line.strip() or int(number) < 1:
        raise ValueError((source, number))
    files.add(source)
for section in ["Conditions for expanding private research", "Public redistribution",
                "Engineering work that can use invented fixtures", "Unsent author questions"]:
    if body.count("## " + section) != 1:
        raise ValueError(section)
print("PASS", len(refs), "anchors")
for file in sorted(files):
    print(hashlib.sha256(file.read_bytes()).hexdigest(), file.as_posix())


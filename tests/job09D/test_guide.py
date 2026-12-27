"""Check the portable public guide against the frozen demo and toy arithmetic."""

from decimal import Decimal
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import unittest
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "public/warsaw-guide/index.html"
DEMO = ROOT / "public/warsaw-demo/index.html"
DEMO_HASH = "322d6b5835d3c7beeb915e387468d42a5dcfb9688d8ea866655ab25ad8f3b4d9"


class Guide(HTMLParser):
    def __init__(self, content):
        super().__init__()
        self.ids = []
        self.links = []
        self.external_resources = []
        self.rows = []
        self.row = None
        self.cell = None
        self.feed(content)

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if "id" in attributes:
            self.ids.append(attributes["id"])
        if tag == "a":
            self.links.append(attributes["href"])
        if tag in {"link", "script", "iframe", "object"} or "src" in attributes:
            self.external_resources.append(tag)
        if tag == "tr":
            self.row = []
        if tag in {"th", "td"}:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in {"th", "td"}:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        if tag == "tr":
            self.rows.append(self.row)
            self.row = None


class GuideChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = Guide(GUIDE.read_text(encoding="utf-8"))

    def test_relative_link_and_original_demo_hash(self):
        self.assertIn("../warsaw-demo/index.html", self.guide.links)
        self.assertEqual((GUIDE.parent / "../warsaw-demo/index.html").resolve(), DEMO)
        self.assertEqual(hashlib.sha256(DEMO.read_bytes()).hexdigest(), DEMO_HASH)

    def test_public_links_and_offline_dependencies(self):
        self.assertEqual(self.guide.external_resources, [])
        self.assertEqual(len(self.guide.ids), len(set(self.guide.ids)))
        citations = set()
        for link in self.guide.links:
            if link.startswith("#"):
                self.assertIn(urlsplit(link).fragment, self.guide.ids)
            elif link.startswith("https://"):
                citations.add(link)
            else:
                self.assertEqual(link, "../warsaw-demo/index.html")
        self.assertEqual(citations, {
            "https://doi.org/10.17632/3g4mhdp899.1",
            "https://creativecommons.org/licenses/by/4.0/",
        })

    def test_brier_table_matches_exact_arithmetic_and_replay_labels(self):
        _, book_a, book_b, means = self.guide.rows
        self.assertEqual((book_a[0], book_b[0]), ("A", "B"))
        labels = [int(2 * remainder <= 100) for remainder in (55, 20)]
        self.assertEqual([int(book_a[1]), int(book_b[1])], labels)
        for column, claimed in zip((2, 3), means[1:], strict=True):
            probabilities = [Decimal(row[column]) for row in (book_a, book_b)]
            errors = [(probability - label) ** 2 for probability, label in zip(probabilities, labels)]
            self.assertEqual(sum(errors) / len(errors), Decimal(claimed))
        self.assertEqual(Decimal(means[1]) - Decimal(means[2]), Decimal("0.195"))

    def test_interview_material_covers_five_minutes_and_six_answers(self):
        content = (ROOT / "research/09D/interview.md").read_text(encoding="utf-8")
        lines = content.splitlines()
        expected = [
            "0:00–0:45", "0:45–1:35", "1:35–2:25",
            "2:25–3:25", "3:25–4:20", "4:20–5:00",
        ]
        segments = [line.split()[1] for line in lines if line.startswith("## ") and " · " in line]
        self.assertEqual(segments, expected)
        self.assertEqual(sum(line.startswith("### ") for line in lines), 6)


if __name__ == "__main__":
    unittest.main()

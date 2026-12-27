"""Run the unchanged 10C pilot on its declared development grid."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "private/runs/11C"
sys.path.insert(0, str(ROOT / "research/10C"))
import pilot

SEEDS = (17, 41, 83)
PERCENTS = (5, 25, 100)


def run(name):
    cfg = json.loads(pilot.CONFIG.read_text(encoding="utf-8"))
    if tuple(cfg["later_seeds"]) != SEEDS or tuple(cfg["later_label_percent"]) != PERCENTS:
        raise ValueError("The declared 10C grid changed")
    original = json.loads((pilot.OUTPUT / "pilot/metrics.json").read_text(encoding="utf-8"))
    if pilot.digest(pilot.CONFIG) != original["config_sha256"] or any(
        pilot.digest(pilot.CONFIG.with_name(path)) != checksum
        for path, checksum in original["code_sha256"].items()
    ):
        raise ValueError("The saved 10C configuration or runner changed")
    argv, output = sys.argv, pilot.OUTPUT
    try:
        pilot.OUTPUT = OUTPUT
        sys.argv = [argv[0], "--name", name, "--seeds", *map(str, SEEDS),
                    "--label-percent", *map(str, PERCENTS)]
        pilot.main()
    finally:
        sys.argv, pilot.OUTPUT = argv, output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="grid", choices=("grid", "repeat"))
    run(parser.parse_args().name)

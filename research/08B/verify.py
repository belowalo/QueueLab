"""Compare and hash WSELOB-2017 strict-prefix books without exporting them.

Adam Marszałek (2023), Mendeley Data V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1
https://creativecommons.org/licenses/by/4.0/
"""
import hashlib
import json

from benchmark import schedule
from queuelab import warsaw_book as baseline
import variant

SOURCE_DIGEST = "3c418a55a492ebe2e39c8513cd7fc7e3e6827dc1a176af09fdcaad9f3485bae6"
GRID_DIGEST = "883951e41d3de83a9d36d2ec8085f0d3463ab920ffae8eda309fb33dab4d6b4b"


def encode(snapshot):
    return json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


def main():
    with (baseline._ROOT / baseline._SOURCE).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SOURCE_DIGEST:
            raise ValueError("source checksum mismatch")
    combined = [hashlib.sha256(), hashlib.sha256()]
    old_grid = hashlib.sha256()
    days = {}
    for day in baseline.DAYS:
        digests = [hashlib.sha256(), hashlib.sha256()]
        times = schedule(day)
        invalid = 0
        for expected_time, original, cached in zip(
            times, baseline.snapshots(day, times), variant.snapshots(day, times), strict=True
        ):
            if original != cached or original["t_ns"] != expected_time:
                raise ValueError(f"snapshot mismatch for {day} at {expected_time}")
            if any(list(original[side]) != list(cached[side]) for side in ("bids", "asks")):
                raise ValueError(f"price iteration mismatch for {day} at {expected_time}")
            invalid += not original["valid"]
            for snapshot, digest, total in zip((original, cached), digests, combined, strict=True):
                line = encode(snapshot)
                digest.update(line)
                total.update(line)
            if expected_time != times.start:
                old_grid.update(encode(original))
        days[day] = {
            "baseline_sha256": digests[0].hexdigest(),
            "variant_sha256": digests[1].hexdigest(),
            "snapshots": len(times), "invalid": invalid,
        }
    if old_grid.hexdigest() != GRID_DIGEST:
        raise ValueError("baseline schedule digest differs from 07B")
    print(json.dumps({
        "days": days, "with_warmup_sha256": [digest.hexdigest() for digest in combined],
        "without_warmup_sha256": old_grid.hexdigest(), "source_sha256": SOURCE_DIGEST,
        "source": (
            "Adam Marszałek (2023), WSELOB-2017 V1, https://doi.org/10.17632/3g4mhdp899.1, "
            "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Local prefix snapshot hashes."
        ),
    }, sort_keys=True))


if __name__ == "__main__":
    main()


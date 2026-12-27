"""Run the generated-only 15A campaign. Each stage is a fresh CPU process."""
from argparse import ArgumentParser

from time import perf_counter, process_time


import os
import sys

from generated import BASE, METHOD, check_pools, fit, gate, peak_bytes, require
from shards import initialize, lab, register, save, score


def stage(action, name, trusted=None, days=60):
    start = perf_counter()
    cpu = process_time()
    root = lab(name)
    if action == "fit":
        identity = initialize(root)
        params = fit()
        params["campaign"] = identity
        value = save(root / "fit.json", params)["sha256"]
    elif action == "freeze":
        value = register(root, trusted, days)
    elif action == "score":
        result = score(root, trusted)
        value = save(root / "score.json", result)["sha256"]
        print("Read counts", result["reads"], file=sys.stderr)
    elif action == "audit":
        rows = gate.audit(root)
        print(gate.encode([{"group": r["study"], "state": r["state"], "release": r["release"],
                            "receipt_sha256": gate.digest(gate.encode(r["receipt"])) if r["receipt"] else None}
                           for r in rows]).decode(), end="")
        return
    else:
        raise ValueError("Unknown operation")
    info = {"source": METHOD, "operation": action, "output_digest": value,
            "cpu_seconds": process_time() - cpu, "wall_seconds": perf_counter() - start,
            "peak_bytes": peak_bytes(), "pools": check_pools(), "pid": os.getpid()}
    save(root / (action + "-receipt.json"), info)
    print(value)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("fit", "freeze", "score", "audit"))
    parser.add_argument("lab")
    parser.add_argument("--pin")
    parser.add_argument("--sessions", type=int, choices=(1, 60), default=60)
    args = parser.parse_args()
    if args.operation in ("freeze", "score") and not args.pin:
        parser.error("Supply the preceding independently carried digest")
    try:
        stage(args.operation, args.lab, args.pin, args.sessions)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(2, f"Rejected: {exc}\n")

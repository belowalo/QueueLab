"""Materialize and run a fictional release under the private 12D workspace."""

import argparse
from contextlib import closing
import os
from pathlib import Path
import sqlite3

from gate import (
    ARMS, BASE, DB, NAME, SOURCES, SOURCE_ROLES, TARGET, GateError, Split, audit, checked_dir,
    connect, digest, encode, fixture_schedule, identity, init, plan_for, record, score, size_matched_keys,
)


def write(path, data):
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def make(root, case, study):
    root = checked_dir(root)
    if not NAME.fullmatch(case):
        raise GateError("Invalid case identifier")
    folder = root / case
    folder.mkdir()
    folder = checked_dir(folder)
    with closing(connect(root)) as db:
        ledger = identity(db)
    split = Split()
    contents = {"plan.json": plan_for(study)}
    sources = SOURCES if study == 5 else SOURCES[:1]
    role_keys = {}
    for role in (() if study == 3 else SOURCE_ROLES):
        role_keys[role] = fixture_schedule(split, study, role, sources)
        contents[f"{role}.json"] = {
            "role": role, "study": study,
            "rows": [{"key": key, "content": i % 2} for i, key in enumerate(role_keys[role])],
        }
    if study == 3:
        upstream = {"study": 2, "arm": "count", "coefficient": 10}
        contents["upstream.json"] = {"model": upstream, "receipt": digest(encode(upstream))}
    model_names = ("count",) if study == 3 else ARMS[study]
    models = {}
    for i, arm in enumerate(model_names):
        dependencies = {role: digest(encode(contents[f"{role}.json"])) for role in role_keys}
        fit_keys = {}
        for role, keys in role_keys.items():
            used = keys
            if study == 5 and arm == "pekao":
                used = [key for key in keys if key[0] == sources[0]]
            if study == 5 and arm == "size-matched" and role == "train":
                used = size_matched_keys(keys)
            fit_keys[role] = digest(encode(used))
        if study == 3:
            dependencies = {"upstream": digest(encode(contents["upstream.json"]))}
        models[arm] = {"study": study, "arm": arm, "coefficient": i + 10,
                       "dependencies": dependencies, "fit_keys": fit_keys}
    contents["models.json"] = models
    held = fixture_schedule(split, study, "holdout", (TARGET if study == 5 else SOURCES[0],))
    known = [key for i, key in enumerate(held) if i != 1]
    contents["coverage.json"] = [{"key": key, "reason": "reset" if i == 1 else None}
                                 for i, key in enumerate(held)]
    contents["features.json"] = [{"key": key, "last_event_ns": key[2] - 1, "values": [i]}
                                 for i, key in enumerate(known)]
    contents["labels.json"] = [{"key": key, "label": i % 2} for i, key in enumerate(known)]
    contents["predictions.json"] = {
        arm: {
            "study": study, "scenario": arm, "coverage": digest(encode(contents["coverage.json"])),
            "features": digest(encode(contents["features.json"])),
            "model": digest(encode(models["count" if study == 3 else arm])),
            "rows": [{"key": key, "p": ((0.6, 0.4, 0.45)[i] if j % 2 == 0 else (0.4, 0.6, 0.55)[i])}
                     for j, key in enumerate(known)],
        }
        for i, arm in enumerate(ARMS[study])
    }
    refs = {}
    for name, content in sorted(contents.items()):
        data = encode(content)
        write(folder / name, data)
        refs[name] = record(data)
    manifest = encode({"scope": "fictional-only", "study": study, "artifacts": refs, "ledger": ledger})
    write(folder / "release.json", manifest)
    return digest(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("init", "make", "score", "audit"))
    parser.add_argument("lab", help="simple fixture directory name under private/runs/12D")
    parser.add_argument("--case")
    parser.add_argument("--study", type=int, choices=tuple(ARMS))
    parser.add_argument("--digest")
    args = parser.parse_args()
    if not NAME.fullmatch(args.lab):
        parser.error("lab must be a simple fixture identifier")
    root = BASE / args.lab
    try:
        if args.operation == "init":
            BASE.mkdir(exist_ok=True, parents=True)
            checked_dir(BASE)
            root.mkdir()
            init(root)
        elif args.operation == "make":
            if args.case is None or args.study is None:
                parser.error("--case and --study required")
            print(make(root, args.case, args.study))
        elif args.operation == "score":
            if args.case is None or args.digest is None:
                parser.error("--case and --digest required")
            print(encode(score(root, args.case, args.digest)).decode("ascii"), end="")
        else:
            print(encode(audit(root)).decode("ascii"), end="")
    except (GateError, OSError, sqlite3.Error, KeyError, TypeError) as error:
        parser.exit(2, f"Rejected: {error}\n")


if __name__ == "__main__":
    main()

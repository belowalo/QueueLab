"""Durable, synthetic-only Warsaw artifact and one-shot score gate."""

from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import uuid


RESEARCH = Path(__file__).resolve().parents[1]
BASE = RESEARCH.parent / "private" / "runs" / "12D"
PARENTS = {
    "09B/partition.py": "7055e83d51cd9a499109f91298cc0c3806cd51eeb54e66c912ca3a8877c8c9f8",
    "09C/preregistration-draft.md": "fdb2b3a57f03a752bb957cd9d80ff515be6a62d9d28b95da1d10fbc8ffdac936",
    "10D/protocol-supplement-v0.1.md": "534a73391f8edd177b3cff4e1b9876d16c5c013a7663c609db356fabbe2c87f7",
    "10D/transfer_split.py": "f6e42794c0bb3512239539237178c79fd6db1c68c2d567afb6caadee85b4cee7",
}
for reference, checksum in PARENTS.items():
    if sha256((RESEARCH / reference).read_bytes()).hexdigest() != checksum:
        raise RuntimeError(f"Historical artifact changed: {reference}")
sys.path.insert(0, str(RESEARCH / "10D"))
from transfer_split import FAMILY, SOURCES, SOURCE_ROLES, TARGET, STEP, Split
sys.path.pop(0)

MAX_BYTES = 1_048_576
NAME = re.compile(r"[a-z][a-z0-9-]{0,31}\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")
ARMS = {
    1: ("count", "order-aware"),
    2: ("prevalence", "count"),
    3: ("clean", "delay-100ms"),
    4: ("scratch-5pct", "masked-5pct"),
    5: ("pekao", "four", "size-matched"),
}
CONTRAST = {**{s: a[:2] for s, a in ARMS.items()}, 3: ("delay-100ms", "clean")}
DB = "fixture-ledger.sqlite3"


class GateError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise GateError(message)


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(value):
    return sha256(value).hexdigest()


def record(data):
    return {"sha256": digest(data), "bytes": len(data)}


def unique(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, "Duplicate JSON field")
        obj[key] = value
    return obj


def decode(data):
    try:
        parsed = json.loads(data, object_pairs_hook=unique)
        require(encode(parsed) == data, "Noncanonical artifact")
        return parsed
    except (UnicodeError, ValueError, RecursionError) as error:
        raise GateError(f"Invalid canonical JSON: {error}") from error


def no_redirect(path, is_dir):
    info = path.lstat()
    reparse = getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    require(not reparse and not stat.S_ISLNK(info.st_mode), "Symlink or reparse point")
    if is_dir:
        require(stat.S_ISDIR(info.st_mode), "Expected a directory")
    else:
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "Expected an unlinked regular artifact")
    return info


def checked_dir(path):
    path = Path(path).absolute()
    require(path.is_relative_to(BASE) and ".." not in path.parts, "Outside fixture directory")
    folders = path.relative_to(BASE).parts
    current = BASE
    for ancestor in (BASE.parent.parent, BASE.parent, BASE):
        no_redirect(ancestor, True)
    for name in folders:
        require(NAME.fullmatch(name) is not None, "Invalid directory identifier")
        current /= name
        no_redirect(current, True)
    return current


def checked_read(path):
    checked_dir(path.parent)
    before = no_redirect(path, False)
    require(0 < before.st_size <= MAX_BYTES, "Artifact size outside fixture limits")
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        require(os.path.samestat(before, opened), "Artifact replaced before open")
        raw = stream.read(MAX_BYTES + 1)
    after = no_redirect(path, False)
    require(os.path.samestat(opened, after) and len(raw) == before.st_size <= MAX_BYTES, "Artifact replaced during read")
    return raw


def fixture_schedule(split, study, role, stocks):
    """Two fixed fictional dates and four side-time keys per instrument-date."""
    keys = []
    for stock in stocks:
        for day in split.family_slots(study, stock, role)[:2]:
            start = split.bounds[day][0]
            keys.extend((stock, day, start + offset * STEP, side) for offset in range(2) for side in ("ask", "bid"))
    return sorted(keys)


def artifact_keys(rows):
    require(isinstance(rows, list), "Expected rows")
    keys = []
    for row in rows:
        key = row["key"]
        require(isinstance(key, list) and len(key) == 4 and type(key[2]) is int, "Malformed observation key")
        require(all(type(key[index]) is str for index in (0, 1, 3)), "Malformed observation key")
        keys.append(tuple(key))
    require(keys == sorted(set(keys)), "Unsorted or duplicate observation keys")
    return keys


def plan_for(study):
    require(type(study) is int and study in FAMILY, "Unknown study")
    return {
        "schema": 1, "scope": "fictional-only", "production_access": False, "study": study,
        "parents": PARENTS, "study_rule": list(FAMILY[study]), "prediction_arms": list(ARMS[study]),
        "scoring_code": digest(Path(__file__).read_bytes()),
        "split": digest((RESEARCH / "09C" / "split_plan.json").read_bytes()),
        "fixture_coverage": {"dates": 2, "rows_per_date": 4, "minimum_known": 3},
        "label_rule": "fixture-binary", "artifact_order": "canonical-json-v1",
    }


def files_for(study):
    if study == 3:
        source = {"upstream.json"}
    else:
        source = {f"{role}.json" for role in SOURCE_ROLES}
    return source | {"plan.json", "coverage.json", "features.json", "models.json", "predictions.json", "labels.json"}


def manifest_for(root, case, trusted):
    require(NAME.fullmatch(case) is not None and HEX.fullmatch(trusted) is not None, "Invalid case or digest")
    folder = checked_dir(root / case)
    data = checked_read(folder / "release.json")
    require(digest(data) == trusted, "Release digest mismatch")
    release = decode(data)
    require(set(release) == {"scope", "study", "artifacts", "ledger"} and release["scope"] == "fictional-only",
            "Bad release schema")
    study = release["study"]
    plan = plan_for(study)
    refs = release["artifacts"]
    require(set(refs) == files_for(study), "Unexpected artifact inventory")
    for ref in refs.values():
        require(isinstance(ref, dict) and set(ref) == {"sha256", "bytes"} and isinstance(ref["sha256"], str)
                and HEX.fullmatch(ref["sha256"]) is not None and type(ref["bytes"]) is int
                and 0 < ref["bytes"] <= MAX_BYTES, "Malformed artifact reference")

    def fetch(name):
        raw = checked_read(folder / name)
        require(record(raw) == refs[name], f"Digest or length mismatch: {name}")
        return decode(raw)

    require(encode(fetch("plan.json")) == encode(plan), "Plan mismatch")
    return study, release["ledger"], refs, fetch


def source_view(root, case, trusted, study, role, arm):
    """Fixture-only export. The trusted broker verifies full source coverage before filtering."""
    plan_for(study)
    require(study != 3 and role in SOURCE_ROLES and arm in ARMS[study], "Source role denied")
    actual, ledger, refs, fetch = manifest_for(checked_dir(root), case, trusted)
    require(study == actual, "Cross-study request denied")
    with closing(connect(root)) as db:
        require(identity(db) == ledger, "Wrong ledger")
        require(db.execute("SELECT 1 FROM claim WHERE study=?", (study,)).fetchone() is None,
                "Source view closed after claim")
    part = fetch(f"{role}.json")
    validate_partition(Split(), study, role, part)
    rows = part["rows"]
    if study == 5 and arm == "pekao":
        rows = [row for row in rows if row["key"][0] == SOURCES[0]]
    if study == 5 and arm == "size-matched" and role == "train":
        keep = set(size_matched_keys(artifact_keys(rows)))
        rows = [row for row in rows if tuple(row["key"]) in keep]
    return rows


def validate_partition(split, study, role, part):
    require(set(part) == {"role", "study", "rows"} and part["role"] == role
            and type(part["study"]) is int and part["study"] == study, "Cross-study or cross-role source artifact")
    keys = artifact_keys(part["rows"])
    stocks = SOURCES if study == 5 else SOURCES[:1]
    require(keys == fixture_schedule(split, study, role, stocks), "Source split or key coverage mismatch")
    for row in part["rows"]:
        require(set(row) == {"key", "content"} and type(row["content"]) is int, "Malformed fictional partition row")
    return keys


def load(root, case, trusted):
    study, ledger, refs, fetch = manifest_for(root, case, trusted)
    with closing(connect(root)) as db:
        require(identity(db) == ledger, "Release belongs to another ledger")
    split = Split()
    role_keys = {}
    if study == 3:
        upstream = fetch("upstream.json")
        require(set(upstream) == {"model", "receipt"} and set(upstream["model"]) == {"study", "arm", "coefficient"}
                and upstream["model"]["study"] == 2 and upstream["model"]["arm"] == "count"
                and upstream["receipt"] == digest(encode(upstream["model"])),
                "Study 3 requires the frozen Study 2 count receipt")
    else:
        for role in SOURCE_ROLES:
            part = fetch(f"{role}.json")
            role_keys[role] = validate_partition(split, study, role, part)

    models = fetch("models.json")
    expected_models = {"count"} if study == 3 else set(ARMS[study])
    require(set(models) == expected_models, "Model inventory mismatch")
    model_ids = {}
    for arm, model in models.items():
        require(set(model) == {"study", "arm", "dependencies", "fit_keys", "coefficient"}
                and model["study"] == study and model["arm"] == arm and type(model["coefficient"]) is int,
                "Model scope or format mismatch")
        if study == 3:
            deps = {"upstream": refs["upstream.json"]["sha256"]}
            keys = {}
            require(model["coefficient"] == upstream["model"]["coefficient"], "Imported count model changed")
        else:
            deps = {role: refs[f"{role}.json"]["sha256"] for role in SOURCE_ROLES}
            keys = {}
            for role, all_keys in role_keys.items():
                used = [key for key in all_keys if study != 5 or arm != "pekao" or key[0] == SOURCES[0]]
                if study == 5 and arm == "size-matched" and role == "train":
                    used = size_matched_keys(all_keys)
                keys[role] = digest(encode(used))
        require(model["dependencies"] == deps and model["fit_keys"] == keys, "Model fit scope or input digest mismatch")
        model_ids[arm] = digest(encode(model))

    held_stock = TARGET if study == 5 else SOURCES[0]
    scheduled = fixture_schedule(split, study, "holdout", (held_stock,))
    coverage = fetch("coverage.json")
    require(artifact_keys(coverage) == scheduled, "Coverage ledger does not match fixed keys")
    mask = []
    for row in coverage:
        require(set(row) == {"key", "reason"} and row["reason"] in (None, "reset", "gap"), "Bad coverage row")
        if row["reason"] is None:
            mask.append(tuple(row["key"]))
    require(all(sum(key[1] == day for key in mask) >= 3 for day in {key[1] for key in scheduled}), "Fixture coverage floor failed")
    features = fetch("features.json")
    require(artifact_keys(features) == mask, "Feature keys differ from frozen mask")
    for row in features:
        require(set(row) == {"key", "last_event_ns", "values"} and type(row["last_event_ns"]) is int
                and row["last_event_ns"] < row["key"][2] and isinstance(row["values"], list) and len(row["values"]) == 1
                and type(row["values"][0]) is int, "Invalid strictly-prior fixture feature")

    predictions = fetch("predictions.json")
    require(set(predictions) == set(ARMS[study]), "Prediction arms mismatch")
    for arm, prediction in predictions.items():
        require(set(prediction) == {"study", "scenario", "model", "features", "coverage", "rows"}
                and type(prediction["study"]) is int and prediction["study"] == study and prediction["scenario"] == arm
                and prediction["model"] == model_ids["count" if study == 3 else arm]
                and prediction["features"] == refs["features.json"]["sha256"]
                and prediction["coverage"] == refs["coverage.json"]["sha256"], "Prediction lineage mismatch")
        require(artifact_keys(prediction["rows"]) == mask, "Unpaired prediction keys")
        for row in prediction["rows"]:
            p = row["p"]
            require(set(row) == {"key", "p"} and type(p) in (float, int) and math.isfinite(p) and 0 <= p <= 1,
                    "Invalid probability")
    return study, ledger, refs, predictions, mask, fetch


def size_matched_keys(all_keys):
    dates = sorted({key[1] for key in all_keys})
    return sorted(
        next(key for key in all_keys if (key[0], key[1], key[3]) == (stock, day, ("ask", "bid")[i % 2]))
        for day in dates for i, stock in enumerate(SOURCES)
    )


def now():
    return datetime.now(timezone.utc).isoformat()


def init(root):
    root = checked_dir(root)
    fd = os.open(root / DB, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    with closing(connect(root)) as db:
        db.executescript("""
            PRAGMA user_version=1;
            CREATE TABLE claim (
                study INTEGER PRIMARY KEY CHECK(study BETWEEN 1 AND 5),
                release TEXT NOT NULL, predictions TEXT NOT NULL, keys_digest TEXT NOT NULL,
                roles TEXT NOT NULL, claimed_utc TEXT NOT NULL
            );
            CREATE TABLE result (study INTEGER PRIMARY KEY REFERENCES claim, receipt TEXT NOT NULL, completed_utc TEXT NOT NULL);
            CREATE TABLE identity (value TEXT PRIMARY KEY);
            CREATE TRIGGER identity_update BEFORE UPDATE ON identity BEGIN SELECT RAISE(ABORT,'immutable identity'); END;
            CREATE TRIGGER identity_delete BEFORE DELETE ON identity BEGIN SELECT RAISE(ABORT,'immutable identity'); END;
            CREATE TRIGGER claim_update BEFORE UPDATE ON claim BEGIN SELECT RAISE(ABORT,'immutable claim'); END;
            CREATE TRIGGER claim_delete BEFORE DELETE ON claim BEGIN SELECT RAISE(ABORT,'immutable claim'); END;
            CREATE TRIGGER result_update BEFORE UPDATE ON result BEGIN SELECT RAISE(ABORT,'immutable result'); END;
            CREATE TRIGGER result_delete BEFORE DELETE ON result BEGIN SELECT RAISE(ABORT,'immutable result'); END;
        """)
        db.execute("INSERT INTO identity VALUES (?)", (uuid.uuid4().hex,))


def identity(db):
    ids = db.execute("SELECT value FROM identity").fetchall()
    require(len(ids) == 1, "Invalid ledger identity")
    return ids[0][0]


def connect(root):
    root = checked_dir(root)
    for suffix in ("", "-journal", "-wal", "-shm"):
        path = root / (DB + suffix)
        try:
            no_redirect(path, False)
        except FileNotFoundError:
            if not suffix:
                raise GateError("Ledger missing. Scoring never initializes a ledger.") from None
    db = sqlite3.connect((root / DB).as_uri() + "?mode=rw", uri=True, timeout=10, isolation_level=None)
    try:
        require(db.execute("PRAGMA journal_mode").fetchone()[0] == "delete", "Unexpected ledger journal mode")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA foreign_keys=ON")
    except BaseException:
        db.close()
        raise
    return db


def score(root, case, trusted, *, after_claim=None):
    """Commit claim before opening labels. A crash after claim consumes the study slot."""
    root = checked_dir(root)
    study, ledger_id, refs, predictions, mask, fetch = load(root, case, trusted)
    key_sha = digest(encode(mask))
    with closing(connect(root)) as db:
        require(db.execute("PRAGMA user_version").fetchone()[0] == 1, "Unexpected ledger version")
        require(identity(db) == ledger_id, "Release belongs to another ledger")
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("INSERT INTO claim VALUES (?, ?, ?, ?, ?, ?)", (
                    study, trusted, refs["predictions.json"]["sha256"], key_sha,
                    encode(refs).decode("ascii"), now(),
                ))
        except sqlite3.IntegrityError:
            raise GateError("Study slot already claimed. Inspect the ledger without rescoring.") from None

        if after_claim is not None:
            after_claim()
        labels = fetch("labels.json")
        require(artifact_keys(labels) == mask, "Target labels differ from frozen mask")
        require(all(set(row) == {"key", "label"} and type(row["label"]) is int and row["label"] in (0, 1)
                    for row in labels), "Invalid binary target labels")
        days = sorted({key[1] for key in mask})
        scores = {}
        for arm, prediction in predictions.items():
            day_losses = {day: [] for day in days}
            for forecast, truth in zip(prediction["rows"], labels, strict=True):
                day_losses[truth["key"][1]].append((forecast["p"] - truth["label"]) ** 2)
            scores[arm] = math.fsum(math.fsum(v) / len(v) for v in day_losses.values()) / len(days)
        a, b = CONTRAST[study]
        receipt = {"study": study, "release": trusted, "key_digest": key_sha, "keys": len(mask),
                   "days": len(days), "brier": scores, "difference": scores[a] - scores[b], "scope": "fictional-only"}
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO result VALUES (?, ?, ?)", (study, encode(receipt).decode("ascii"), now()))
        return receipt


def audit(root):
    with closing(connect(root)) as db:
        rows = db.execute("""SELECT claim.study, release, predictions, keys_digest, roles, claimed_utc,
                             receipt, completed_utc FROM claim LEFT JOIN result USING (study) ORDER BY claim.study""")
        return [
            {"study": study, "release": release, "prediction_digest": p, "key_digest": k,
             "artifacts": json.loads(roles), "claimed_utc": start, "completed_utc": done,
             "state": "completed" if receipt else "claimed", "receipt": json.loads(receipt) if receipt else None}
            for study, release, p, k, roles, start, receipt, done in rows
        ]

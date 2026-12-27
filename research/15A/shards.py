"""Bounded, generated-only campaign scoring gate. No empirical adapter."""
from collections import Counter
from contextlib import closing
from math import fsum, isfinite
import os
import sqlite3
from time import perf_counter


from generated import (ARMS, BASE, CONTRASTS, GROUPS, LIMIT, METHOD, N, PLAN, SEEDS,
                       code_pins, gate, generated_forecasts, generated_labels,
                       interval_receipt, protocol, require, roster)


def save(path, obj):
    data = gate.encode(obj)
    require(0 < len(data) <= gate.MAX_BYTES, "File exceeds the per-shard limit")
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return gate.record(data)


def lab(name):
    require(gate.NAME.fullmatch(name), "Expected simple generated lab identifier")
    return gate.checked_dir(BASE) / name


def filename(group, slot):
    return f"{group}-{slot:02d}.json"


def planned(n):
    require(type(n) is int and n in (1, 60), "One rehearsal or exactly sixty fictional slots required")
    return [(group, slot) for group in GROUPS for slot in range(n)]


def open_pinned(path, ref):
    payload = gate.checked_read(path)
    require(gate.record(payload) == ref, f"Shard length or digest mismatch: {path.name}")
    return gate.decode(payload)


def pin(path, trusted):
    raw = gate.checked_read(path)
    require(gate.digest(raw) == trusted, "Wrong external digest")
    return gate.decode(raw)


def initialize(root):
    gate.checked_dir(root.parent)
    root.mkdir()
    gate.init(root)
    with closing(gate.connect(root)) as db:
        db.executescript("""
            CREATE TABLE freeze (singleton INTEGER PRIMARY KEY CHECK(singleton=1), release TEXT NOT NULL);
            CREATE TRIGGER immutable_freeze BEFORE UPDATE ON freeze BEGIN SELECT RAISE(ABORT,'immutable freeze'); END;
            CREATE TRIGGER frozen_delete BEFORE DELETE ON freeze BEGIN SELECT RAISE(ABORT,'immutable freeze'); END;
            CREATE TRIGGER only_groups BEFORE INSERT ON claim WHEN NEW.study NOT IN (1,5)
                BEGIN SELECT RAISE(ABORT,'group claims only'); END;
        """)
        return gate.identity(db)


def box(group, slot, kind, rows):
    return {"group": group, "slot": slot, "kind": kind, "rows": rows}


def register(root, model_pin, sessions):
    """Fixture producer writes generated labels. No scorer-side label read here."""
    params = pin(root / "fit.json", model_pin)
    require(params["code"] == code_pins() and params["design"] == PLAN, "Changed fit inputs")
    dates = gate.Split()
    for directory in ("forecasts", "targets"):
        (root / directory).mkdir()
    inventory = []
    for group, slot in planned(sessions):
        keys = roster(dates, group, slot)
        name = filename(group, slot)
        prefix, rows = generated_forecasts(group, slot, keys, params)
        forecast = box(group, slot, "forecast", rows)
        forecast.update({"models": ARMS[group], "fit": model_pin, "prefix_digest": prefix})
        frozen = save(root / "forecasts" / name, forecast)
        del rows, forecast
        label = box(group, slot, "binary", generated_labels(group, slot, keys))
        sealed = save(root / "targets" / name, label)
        inventory.append({"name": name, "keys": gate.digest(gate.encode(keys)),
                          "forecast": frozen, "label": sealed})
    with closing(gate.connect(root)) as db:
        require(params["campaign"] == gate.identity(db), "Different ledger")
        release = {
            "schema": "generated-15a-v1", "method": METHOD, "campaign": params["campaign"],
            "formal_groups": ARMS, "fit": model_pin, "days": sessions, "shards": inventory,
            "draft": PLAN, "code": code_pins(),
        }
        trusted = save(root / "release.json", release)["sha256"]
        with db:
            db.execute("INSERT INTO freeze VALUES(1,?)", (trusted,))
    return trusted


def inventory_check(root, expected):
    for group in ("forecasts", "targets"):
        folder = gate.checked_dir(root / group)
        pending = set(expected)
        with os.scandir(folder) as entries:
            for entry in entries:
                require(entry.name in pending, "Unexpected or duplicate shard")
                pending.remove(entry.name)
                # File identity and length only. Never open a target during preflight.
                gate.no_redirect(folder / entry.name, False)
        require(not pending, "Missing scheduled shard")


def check_forecast(payload, group, slot, keys, model_pin):
    require(set(payload) == {"group", "slot", "kind", "rows", "models", "fit", "prefix_digest"}
            and payload["group"] == group and type(payload["slot"]) is int and payload["slot"] == slot
            and payload["kind"] == "forecast" and payload["fit"] == model_pin
            and gate.encode(payload["models"]) == gate.encode(ARMS[group])
            and gate.HEX.fullmatch(payload["prefix_digest"]), "Wrong slot, stream roster or lineage")
    rows = payload["rows"]
    require(type(rows) is list and len(rows) == N, "Incomplete scheduled side-time grid")
    for key, row in zip(keys, rows, strict=True):
        require(type(row) is list and len(row) == 5, "Bad row width")
        obs, cutoff, reason, delayed, values = row
        require(type(obs) is list and len(obs) == 4 and type(obs[2]) is int and obs == list(key),
                "Duplicate, swapped or unexpected scheduled key")
        require(type(cutoff) is int and cutoff == key.t_ns - 1, "Prefix mismatch")
        require(reason in (None, "reset", "session_missing", "gap")
                and (delayed is None or (group == "primary" and not reason and delayed == "delay_gap")),
                "Unregistered availability reason")
        require(type(values) is list and len(values) == len(ARMS[group]), "Missing or duplicate arm")
        for j, p in enumerate(values):
            if reason or (j == 3 and delayed):
                require(p is None, "Excluded input received a forecast")
            else:
                require(type(p) in (int, float) and isfinite(p) and 0 <= p <= 1, "Missing or invalid probability")
    return rows


def preflight(root, trusted):
    release = pin(root / "release.json", trusted)
    expected = planned(release["days"])
    require(set(release) == {"schema", "method", "campaign", "formal_groups", "fit", "days",
                             "shards", "draft", "code"}
            and release["schema"] == "generated-15a-v1" and release["method"] == METHOD
            and release["draft"] == PLAN and release["code"] == code_pins()
            and gate.encode(release["formal_groups"]) == gate.encode(ARMS),
            "Protocol, sources or exact roster changed")
    with closing(gate.connect(root)) as db:
        require(gate.identity(db) == release["campaign"], "Cross-campaign release")
        require(db.execute("SELECT release FROM freeze WHERE singleton=1").fetchone() == (trusted,),
                "Different registered release")
        require(not db.execute("SELECT 1 FROM claim").fetchone(), "Campaign spent")
    fit = pin(root / "fit.json", release["fit"])
    require(fit["code"] == release["code"] and fit["campaign"] == release["campaign"]
            and fit["design"] == PLAN, "Invalid model lineage")
    require(len(release["shards"]) == len(expected), "Incomplete shard inventory")
    inventory_check(root, [filename(*parts) for parts in expected])
    split = gate.Split()
    for (group, slot), ref in zip(expected, release["shards"], strict=True):
        keys = roster(split, group, slot)
        name = filename(group, slot)
        require(set(ref) == {"name", "keys", "forecast", "label"} and ref["name"] == name
                and ref["keys"] == gate.digest(gate.encode(keys)), "Shard order or key root changed")
        for kind in ("label", "forecast"):
            item = ref[kind]
            require(set(item) == {"bytes", "sha256"} and type(item["bytes"]) is int
                    and 0 < item["bytes"] <= gate.MAX_BYTES and gate.HEX.fullmatch(item["sha256"]),
                    "Invalid shard descriptor")
        require(gate.no_redirect(root / "targets" / name, False).st_size == ref["label"]["bytes"],
                "Target size mismatch")
        artifact = open_pinned(root / "forecasts" / name, ref["forecast"])
        check_forecast(artifact, group, slot, keys, release["fit"])
    return release


def reserve(root, trusted, release):
    """Group 1 represents Studies 1–4. Group 5 represents Study 5. Claim atomically."""
    with closing(gate.connect(root)) as db:
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                require(gate.identity(db) == release["campaign"], "Ledger changed")
                require(db.execute("SELECT release FROM freeze").fetchall() == [(trusted,)], "Unregistered pin")
                for group, claim in zip(GROUPS, (1, 5), strict=True):
                    refs = [r for r in release["shards"] if r["name"].startswith(group + "-")]
                    forecasts = gate.digest(gate.encode([r["forecast"] for r in refs]))
                    keys = gate.digest(gate.encode([r["keys"] for r in refs]))
                    db.execute("INSERT INTO claim VALUES(?,?,?,?,?,?)",
                               (claim, trusted, forecasts, keys, gate.encode(refs).decode("ascii"), gate.now()))
        except sqlite3.IntegrityError:
            raise gate.GateError("Campaign spent") from None


def protected_join(root, ref, group, slot, keys, records, counters, *, trusted, campaign):
    """Called only after grouped commit. One checked label open per scheduled shard."""
    require(counters[group] == slot, "Unexpected second read or wrong shard order")
    with closing(gate.connect(root)) as db:
        require(gate.identity(db) == campaign, "Ledger changed after reservation")
        require(db.execute("SELECT study,release FROM claim ORDER BY study").fetchall()
                == [(1, trusted), (5, trusted)], "Missing grouped reservations")
        require(not db.execute("SELECT 1 FROM result").fetchone(), "Already completed")
    target = open_pinned(root / "targets" / ref["name"], ref["label"])
    counters[group] += 1
    require(set(target) == {"group", "slot", "kind", "rows"} and target["group"] == group
            and type(target["slot"]) is int and target["slot"] == slot and target["kind"] == "binary"
            and type(target["rows"]) is list and len(target["rows"]) == N, "Wrong target shard")
    losses = [[] for _ in ARMS[group]]
    reasons = Counter()
    positive = 0
    for key, record, label in zip(keys, records, target["rows"], strict=True):
        require(type(label) is list and len(label) == 2 and type(label[0]) is list and len(label[0]) == 4
                and type(label[0][2]) is int and label[0] == list(key), "Unpaired label key")
        y = label[1]
        if record[2] is not None:
            require(y is None, "Masked endpoint has a label")
            reasons[record[2]] += 1
            continue
        require(type(y) is int and y in (0, 1), "Nonbinary or missing outcome on frozen mask")
        positive += y
        if record[3]:
            reasons[record[3]] += 1
        for arm, p in enumerate(record[4]):
            losses[arm].append(None if p is None else (y - p) ** 2)

    def paired(left, right):
        selected = [(a, b) for a, b in zip(losses[left], losses[right], strict=True)
                    if a is not None and b is not None]
        n = len(selected)
        a = fsum(row[0] for row in selected) / n if n else None
        b = fsum(row[1] for row in selected) / n if n else None
        return {"paired": n, "left_brier": a, "right_brier": b,
                "gain": a - b if n >= LIMIT else None}

    if group == "primary":
        contrasts = {"1": paired(0, 1), "2": paired(2, 0), "3": paired(3, 0)}
        seeds = [paired(j, j + 1) for j in (4, 6, 8)]
        count = seeds[0]["paired"]
        if count >= LIMIT:
            keyed = {seed: ({i: loss for i, loss in enumerate(losses[4 + j * 2])},
                            {i: loss for i, loss in enumerate(losses[5 + j * 2])})
                     for j, seed in enumerate(SEEDS)}
            seed_mean = protocol.paired_seed_delta(keyed)
            require(abs(seed_mean - fsum(r["gain"] for r in seeds) / 3) <= 1e-14,
                    "Seed aggregation mismatch")
        contrasts["4"] = {"paired": count, "seed_scores": seeds,
                          "gain": seed_mean if count >= LIMIT else None}
    else:
        contrasts = {"5": paired(0, 1)}
    return {"slot": slot + 1, "session": keys[0].session, "scheduled": N, "known": len(losses[0]),
            "positive": positive, "reasons": dict(reasons), "contrasts": contrasts}


def summarize(group, daily):
    report = {}
    for study in daily[0]["contrasts"]:
        gains = [day["contrasts"][study]["gain"] for day in daily]
        use = [x for x in gains if x is not None]
        floor = 54 if len(daily) == 60 else 1
        report[study] = {
            "left_minus_right": CONTRASTS[int(study) - 1][:2], "usable_dates": len(use),
            "eligible": len(use) >= floor, "slots": gains,
            "equal_date_gain": fsum(use) / len(use) if len(use) >= floor else None,
            "intervals": interval_receipt(gains, .95 if study == "1" else .9875)
                         if len(daily) == 60 and len(use) >= floor else None,
            "omit_date": {r["session"]: fsum(x for j, x in enumerate(gains) if j != i and x is not None)
                          / (len(use) - 1) for i, r in enumerate(daily) if gains[i] is not None and len(use) > 1},
        }
    return {"instrument_group": group, "scheduled": N * len(daily), "dates": daily, "studies": report}


def score(root, trusted, *, after_claim=None, after_read=None):
    started = perf_counter()
    release = preflight(root, trusted)
    checked = perf_counter()
    reserve(root, trusted, release)
    claimed = perf_counter()
    if after_claim:
        after_claim()
    split = gate.Split()
    opens = Counter()
    daily = {group: [] for group in GROUPS}
    for (group, slot), ref in zip(planned(release["days"]), release["shards"], strict=True):
        keys = roster(split, group, slot)
        payload = open_pinned(root / "forecasts" / ref["name"], ref["forecast"])
        records = check_forecast(payload, group, slot, keys, release["fit"])
        daily[group].append(protected_join(root, ref, group, slot, keys, records, opens,
                                           trusted=trusted, campaign=release["campaign"]))
        del payload, records
        if after_read:
            after_read()
    joined = perf_counter()
    receipts = {name: summarize(name, days) for name, days in daily.items()}
    with closing(gate.connect(root)) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            require(gate.identity(db) == release["campaign"], "Ledger changed before result")
            require(db.execute("SELECT study,release FROM claim ORDER BY study").fetchall()
                    == [(1, trusted), (5, trusted)], "Claim mismatch before result")
            for group, number in zip(GROUPS, (1, 5), strict=True):
                db.execute("INSERT INTO result VALUES(?,?,?)", (number, gate.encode(receipts[group]).decode(), gate.now()))
    finished = perf_counter()
    return {"method": METHOD, "release": trusted, "reads": dict(opens), "groups": receipts,
            "seconds": {"preflight": checked - started, "commit_claim": claimed - checked,
                        "protected_join": joined - claimed, "summarize_commit": finished - joined,
                        "total": finished - started}}

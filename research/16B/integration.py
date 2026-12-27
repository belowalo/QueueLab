"""Generated replay only. No file argument, live input, or target-side fitting."""
import sys
from pathlib import Path
from random import Random
import json
from unittest.mock import patch
from time import perf_counter
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"research/15B"))
from bridge import audit, Replay, generated, Message, T, STEP, transfer, np
import transfer_split as split_api

NAMES = (*transfer.COUNT_FIELDS[1:], "is_ask")


def book(stock, day, perturb=False):
    rng = Random(f"{stock}:{day}")
    events = [x for x in generated() if x.ns == T - 3*STEP]
    for i in range(-2,601):
        stamp = T+i*STEP
        for oid, side, price in ((1,1,10000),(11,2,10002)):
            size = rng.randint(2, 32)
            if perturb and side == 1:
                size *= 4
            events.append(Message(stamp,b"M",oid,side,price,size,size+(4 if side==2 else 0),
                                  2 if side==2 else 1))
    return Replay(events, phase_known=True)


def daily(split, stock, day, role, fixture):
    target = role == "holdout"
    # Held feature generation uses strict prefixes only. No endpoint call here.
    labels = None if target else {(r["t_ns"],r["side"]):r for r in audit.ledger(fixture.fixture, strict_phase=True)}
    start = split.bounds[day][0]
    for key in split.grid(stock,day,role):
        cutoff = T + key[2] - start
        if target:
            matrix, reason = fixture.inputs(cutoff)
            if reason:
                raise ValueError(reason)
            vector = matrix[int(key[-1]=="ask")]
            label = None
        else:
            info = labels[cutoff,key[-1]]
            vector = fixture.inputs(cutoff)[0][int(key[-1]=="ask")]
            if not info["paired"]:
                raise ValueError("unexpected synthetic source mask")
            label = info["loss"]
        last = fixture.before(cutoff)["last_event_ns"]
        yield split_api.Row(key, start + (last-T), key[2]+STEP, tuple(map(float,vector)), label, True)


def matrix(rows):
    values = np.asarray([r.features for r in rows], dtype=float)
    if values.shape != (len(rows),44) or not np.array_equal(values[:,-1],[int(r.key[-1]=="ask") for r in rows]):
        raise ValueError("side or width mismatch")
    return values


def run(perturb=False, flip=False):
    started = perf_counter()
    split = split_api.Split()
    stages = []
    evidence = sha256()
    messages = 0

    def produce(role):
        nonlocal messages
        stages.append(role)
        stocks = (split_api.TARGET,) if role=="holdout" else split_api.SOURCES
        for stock in stocks:
            for j,day in enumerate(split.roles[role]):
                if (role=="train" and stock==stocks[1] and j==3) or (role=="holdout" and j==8):
                    continue
                replay = book(stock,day,perturb and role=="holdout")
                messages += sum(1 for _ in replay.times)*2+10
                for row in daily(split,stock,day,role,replay):
                    evidence.update(json.dumps([row.key,row.features], separators=(",",":"),allow_nan=False).encode())
                    yield row

    def truth(rows):
        stages.append("label_join")
        expected = {r.key for r in rows}
        result = {}
        for day in split.roles["holdout"]:
            if day == split.roles["holdout"][8]:
                continue
            replay = book(split_api.TARGET,day,perturb)
            start = split.bounds[day][0]
            for info in audit.ledger(replay.fixture,strict_phase=True):
                key = (split_api.TARGET,day,start + (info["t_ns"]-T),info["side"])
                if key not in expected or not info["paired"]:
                    raise ValueError("unknown target key")
                result[key] = info["loss"] ^ int(flip)
        return dict(reversed(list(result.items())))

    with patch.object(split_api,"FEATURE_COUNT",44), patch.object(transfer,"fixture_matrix",matrix):
        result = transfer.run(produce,truth)
    if stages != ["train","tune","calibrate","holdout","label_join"]:
        raise ValueError("gate chronology changed")
    result["generated_replay"] = {"stages":stages, "feature_stream":evidence.hexdigest(),
                                  "messages_before_second_truth_replay":messages,
                                  "wall_seconds":perf_counter()-started,
                                  "fields":NAMES,"synthetic_only":True}
    return result


if __name__ == "__main__":
    with transfer.threadpool_limits(limits=1):
        print(json.dumps(run(),sort_keys=True,allow_nan=False))

"""Offline generated-only conformance. No gate claims, label bytes, or producer imports."""
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "private/runs"
PINS = json.loads(Path(__file__).with_name("pins.json").read_bytes())
DAY = date(2040, 1, 2)
DATES = [(DAY + timedelta(days=i)).isoformat() for i in range(240)
         if (DAY + timedelta(days=i)).weekday() < 5][91:151]
STEP = 30_000_000_000
ARMS = {
    "primary": [["count", None], ["order_aware", None], ["train_prevalence", None],
                ["count_delay_100ms", None],
                *[[m, s] for s in (17, 41, 83) for m in ("scratch_5pct", "masked_5pct")]],
    "transfer": [["transfer_pekao", None], ["transfer_four", None]],
}
STOCK = {"primary": "SYNTH-PEKAO", "transfer": "SYNTH-PKOBP"}
PLAN = "a5ffc970655e085ef96fe5224b8bc1a2c6755e44760f5ed9567b06f402252a9d"

# A joint rehearsal must retire the latency surrogate and all stand-ins.
REQUIRED = {"primary": ["replay_fit"]*4 + ["replay_sequence_fit"]*6,
            "transfer": ["replay_transfer_fit"]*2}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def hashed(value):
    return digest(canonical(value))


def is_pin(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value) is not None


def read(path, expected):
    raw = path.read_bytes()
    need(digest(raw) == expected, f"artifact pin changed: {path.name}")
    return json.loads(raw)


def grid(group, slot):
    need(group in STOCK and type(slot) is int and 0 <= slot < 60, "bad schedule")
    day = DATES[slot]
    clock = datetime.combine(date.fromisoformat(day), time(10), ZoneInfo("Europe/Warsaw"))
    origin = int(clock.astimezone(timezone.utc).timestamp()) * 10**9
    return [[STOCK[group], day, origin + i // 2 * STEP, ("ask", "bid")[i % 2]]
            for i in range(1200)]


def check_rows(shard, group, slot, fit):
    """Callable 15A-compatible forecast check, deliberately independent of producer code."""
    need(set(shard) == {"group","slot","kind","rows","models","fit","prefix_digest"}
         and shard["group"] == group and type(shard["slot"]) is int and shard["slot"] == slot
         and shard["kind"] == "forecast" and shard["models"] == ARMS[group]
         and is_pin(fit) and shard["fit"] == fit and is_pin(shard["prefix_digest"]), "roster/lineage")
    scheduled = grid(group, slot)
    rows = shard["rows"]
    need(type(rows) is list and len(rows) == 1200, "incomplete side-time ledger")
    counts = [0]*len(ARMS[group])
    for key, record in zip(scheduled, rows, strict=True):
        need(type(record) is list and len(record)==5, "malformed record")
        observed, end, reason, latency, values = record
        need(observed == key and type(observed[2]) is int, "schedule key drift")
        need(type(end) is int and end == key[2]-1, "cutoff drift")
        need(reason in (None,"reset","gap","session_missing") and
             (latency is None or (group == "primary" and reason is None and latency == "delay_gap")),
             "unknown exclusion")
        need(type(values) is list and len(values)==len(counts), "arm roster")
        for i, p in enumerate(values):
            if reason or (i==3 and latency):
                need(p is None, "masked forecast")
            else:
                need(type(p) in (float,int) and isfinite(p) and 0 <= p <= 1, "invalid forecast")
                counts[i]+=1
    return counts


def verify_joint(shard, evidence, trusted_sha256):
    """Check one decoded 15A shard against an externally pinned generated contract.

    evidence = {group,slot,fit,prefix_digest,streams}, where streams is in the 15A
    model order. Every stream binds its id, book, clean outcome and roster mask,
    model root, producer type, publication scenario and exact projected values.
    """
    need(is_pin(trusted_sha256) and hashed(evidence)==trusted_sha256, "external evidence mismatch")
    group, slot = evidence["group"], evidence["slot"]
    need(evidence["draft"]==PLAN and evidence["generated_only"] is True
         and evidence["production_access"] is False and evidence["forecast"]==hashed(shard),
         "untrusted scope or shard digest")
    coverage = check_rows(shard,group,slot,evidence["fit"])
    need(evidence["prefix_digest"]==shard["prefix_digest"], "prefix binding")
    streams = evidence["streams"]
    need(len(streams)==len(coverage), "incomplete lineage")
    root = streams[0]
    locked = [owner["model"] for i,owner in enumerate(streams) if i!=3]
    need(len(set(locked))==len(locked),"repeated model provenance")
    need(evidence["outcome"]==root["outcome"] and evidence["book"]==root["book"],
         "contradictory roster root")
    need(evidence["roster"]==hashed(grid(group,slot)), "roster binding")
    mask = hashed([[row[0],row[2]] for row in shard["rows"]])
    for i, owner in enumerate(streams):
        need(owner["arm"]==ARMS[group][i] and owner["producer"]==REQUIRED[group][i],
             "placeholder or wrong arm")
        need(all(is_pin(owner[k]) for k in ("book","outcome","model","prefix","values")), "unbound stream")
        need(owner["book"]==root["book"] and owner["outcome"]==root["outcome"]
             and owner["clean_mask"]==mask, "mixed book, endpoint or clean mask")
        lag = 100_000_000 if group=="primary" and i==3 else 0
        need(owner["lag_ns"]==lag and type(owner["lag_ns"]) is int, "wrong scenario")
        need(owner["cutoffs"]==hashed([[r[0],r[0][2]-lag-STEP,r[0][2]-lag] for r in shard["rows"]]),
             "bad flow or decision prefix")
        if lag:
            need(owner["model"]==root["model"] and owner["prefix"]!=root["prefix"], "delay refit or stale prefix")
        else:
            need(owner["prefix"]==root["prefix"],"mixed clean prefixes")
        projection = [[r[0],r[1],r[2],r[3] if lag else None,r[4][i]] for r in shard["rows"]]
        need(hashed(projection)==owner["values"], "forecast projection mismatch")
    return coverage


def verify_campaign(packets, manifest, trusted_sha256):
    """Validate a complete ordered iterable of decoded generated forecast shards.

    The independently trusted manifest has one evidence object per shard.
    It is a dry-run input, never a grant, a gate claim or a label reader.
    """
    need(is_pin(trusted_sha256) and hashed(manifest)==trusted_sha256, "campaign trust root")
    need(manifest["generated_only"] is True and manifest["production_access"] is False
         and manifest["draft"]==PLAN and is_pin(manifest["fit"]), "campaign identity")
    order = [(g,i) for g in ARMS for i in range(60)]
    need(len(manifest["shards"])==len(order), "incomplete joint inventory")
    valid = {}
    for expected, payload, proof in zip(order, packets, manifest["shards"], strict=True):
        need((proof["group"],proof["slot"])==expected and proof["fit"]==manifest["fit"],
             "group, slot or model changed")
        counts = verify_joint(payload,proof,hashed(proof))
        valid[expected] = counts
    return {g:[sum(valid[g,i][arm]>=1080 for i in range(60)) for arm in range(len(ARMS[g]))]
            for g in ARMS}


def code_check(pins, prefix=""):
    for name, pin in pins.items():
        path = (ROOT/prefix/name).resolve()
        need(path.is_relative_to(ROOT/"research") or path.is_relative_to(ROOT/"src"),"code scope")
        need(path.suffix in (".py",".md",".json") and digest(path.read_bytes())==pin,"code drift "+name)


def release(folder, days):
    obj = read(RUN/folder/"release.json",PINS[folder+"/release.json"])
    need(obj["formal_groups"]==ARMS and obj["draft"]==PLAN and obj["days"]==days, "wrong design")
    fit = read(RUN/folder/"fit.json",obj["fit"])
    need(fit["campaign"]==obj["campaign"] and fit["code"]==obj["code"] and fit["design"]==PLAN,
         "wrong fit")
    code_check(obj["code"])
    expected = [f"{g}-{s:02}.json" for g in ARMS for s in range(days)]
    need([r["name"] for r in obj["shards"]]==expected,"missing or duplicate references")
    return obj, fit


def forecast(folder, release_doc, group, slot):
    name = f"{group}-{slot:02}.json"
    ref = release_doc["shards"][slot+(release_doc["days"] if group=="transfer" else 0)]
    need(ref["name"]==name and ref["keys"]==hashed(grid(group,slot)), "key digest")
    raw = (RUN/folder/"forecasts"/name).read_bytes()
    need(ref["forecast"]=={"bytes":len(raw),"sha256":digest(raw)}, "forecast bytes")
    need(is_pin(ref["label"]["sha256"]) and 0 < ref["label"]["bytes"] <= 1048576,"outcome reference")
    payload = json.loads(raw)
    counts = check_rows(payload,group,slot,release_doc["fit"])
    return payload,counts,ref["label"]["sha256"]


def audit():
    code_check({p[5:]:pin for p,pin in PINS.items() if p.startswith("code/")},"research")
    base, baseline = release("15A/fullgrid",60)
    a, afit = release("17A/verified",1)
    b, bfit = release("17B/trial",60)
    need(baseline["pair"]==bfit["pair"],"companion fit changed")
    code_check(bfit["integration_pins"])
    need(afit["adapter"]==PINS["code/17A/connect.py"],"adapter drift")
    trace = read(RUN/"17A/verified/prefix.json",PINS["17A/verified/prefix.json"])
    need(len(trace)==1200,"missing delay evidence")
    need(digest((ROOT/"research/16C/replay.py").read_bytes())==afit["replay"],"replay drift")
    for i,(key,age,delayed) in enumerate(trace):
        need(key==grid0[i] and age>0 and delayed>100_000_000,"wrong delayed age")
    metrics = read(RUN/"17C/formal/metrics.json",PINS["17C/formal/metrics.json"])
    lineage = read(RUN/"17C/formal/lineage.json",metrics["model_pin"])
    need(metrics["model_pin"]==PINS["17C/formal/lineage.json"] and lineage["synthetic"] is True,
         "17C model pin")
    code_check(lineage["code"],"research")
    for seed in ("17","41","83"):
        need(lineage["weights"][seed]==metrics["costs"][seed]["allocated_parameters_hash"]
             and lineage["weights"][seed]["pretrained"]!=lineage["weights"][seed]["scratch"],
             "seed lineage")
    source = read(RUN/"17B/source.json",PINS["17B/source.json"])
    need(bfit["source_pin"]==PINS["17B/source.json"] and bfit["transfer_evidence"]["fit"]==source["fit"],
         "transfer provenance")
    arms = {arm:{tuple(k):p for k,p in rows} for arm,rows in source["probabilities"].items()}
    for arm, weights in source["weights"].items():
        compact = json.dumps(weights,sort_keys=True,separators=(",",":")).encode()
        need(digest(compact)==source["fit"]["models"][arm],"model seal")
    need(set(arms)=={"pekao","four","size_matched"} and set(source["weights"])==set(arms), "transfer inventory")
    ordered_keys = sorted(arms["pekao"])
    compact = json.dumps([(k,[arms[a][k] for a in sorted(arms)]) for k in ordered_keys],
                         sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    need(digest(compact)==source["fit"]["prediction_hash"], "transfer seal")
    totals = {}
    for name in ("15A-primary","15A-transfer","17A-primary","17A-transfer","17B-primary","17B-transfer","17C-primary"):
        totals[name] = []
    collisions = {}
    phase_slots = {}
    for slot in range(60):
        primary, counts, label = forecast("15A/fullgrid",base,"primary",slot)
        other, n, _ = forecast("17B/trial",b,"primary",slot)
        need(primary["rows"]==other["rows"] and primary["prefix_digest"]==other["prefix_digest"]
             and label==b["shards"][slot]["label"]["sha256"],"primary companion divergence")
        for i,row in enumerate(primary["rows"]):
            exclusion = ("session_missing" if slot==12 else "reset" if slot==25 and i>=1079
                         else "gap" if slot==38 and i>=1080 else "reset" if i<(slot*7)%19 else None)
            need(row[2]==exclusion and row[3]==("delay_gap" if not exclusion and i%151==57 else None),
                 "baseline exclusion drift")
        if slot in (12,25,38):
            phase_slots[slot] = [counts[0], counts[3]]
        totals["15A-primary"].append(counts)
        totals["17B-primary"].append(n)
        filename = f"slot_{slot:02}.json"
        seq = read(RUN/"17C/formal"/filename,metrics["predictions"][filename])
        need(digest((RUN/"17C/repeat"/filename).read_bytes())==metrics["predictions"][filename],"repeat drift")
        seq_n = check_rows(seq,"primary",slot,metrics["model_pin"])
        totals["17C-primary"].append(seq_n)
        need(seq_n[4]==metrics["known"][slot] and seq["prefix_digest"]==primary["prefix_digest"],
             "17C prefix/coverage")
        need(all(r[:4]==s[:4] and r[4][:4]==s[4][:4] for r,s in zip(primary["rows"],seq["rows"],strict=True)),
             "17C companion drift")
        for i in range(4,10):
            need(any(r[4][i]!=s[4][i] for r,s in zip(primary["rows"],seq["rows"])) or not seq_n[i],
                 "unreplaced generated companion")
        reference, ref_count, other_label = forecast("15A/fullgrid",base,"transfer",slot)
        actual, actual_count, actual_label = forecast("17B/trial",b,"transfer",slot)
        totals["15A-transfer"].append(ref_count)
        totals["17B-transfer"].append(actual_count)
        need(actual_label!=other_label,"17B unexpectedly reused stand-in label reference")
        prefix = hashed([bfit["source_pin"],slot,[(r[0],r[0][2]-30_000_000_000)
                                               for r in actual["rows"] if slot!=8]])
        need(actual["prefix_digest"]==prefix,"17B actual event mapping")
        for k,_,reason,_,values in actual["rows"]:
            if slot==8:
                need(reason=="session_missing" and all(tuple(k) not in p for p in arms.values()),"slot 9")
            else:
                need(reason is None and values==[arms[arm][tuple(k)] for arm in ("pekao","four")],"parameter stream")
        if slot==0:
            real, ca, la = forecast("17A/verified",a,"primary",0)
            dummy, da, _ = forecast("17A/verified",a,"transfer",0)
            need([i for i,r in enumerate(real["rows"]) if r[3]]==[0,1],"phase mask drift")
            need(all(r[4][2]==afit["calibrated_rate"] for r in real["rows"]), "prevalence drift")
            totals["17A-primary"].append(ca)
            totals["17A-transfer"].append(da)
            need(dummy["rows"]==reference["rows"],"transfer placeholder provenance")
            collisions = {"same_keys": all(u[0]==v[0] for u,v in zip(real["rows"],seq["rows"])),
                          "book_prefix_match":real["prefix_digest"]==seq["prefix_digest"],
                          "outcome_reference_match":la==label,
                          "delay_mask_differences":sum(u[3]!=v[3] for u,v in zip(real["rows"],seq["rows"])),
                          "17A_outcome_pin":la,"15A_outcome_pin":label}
    need(collisions["same_keys"] and not collisions["book_prefix_match"] and
         not collisions["outcome_reference_match"],"unexpected fixture equivalence")
    need([v[0] for v in totals["17B-transfer"]]==[0 if i==8 else 1200 for i in range(60)],
         "changed transfer missing date")
    need(len(arms["four"])==70800 and all(len(a)==70800 for a in arms.values()), "transfer support")
    summary = {name:{"days":len(counts),"known_by_stream":list(map(sum,zip(*counts))),
                     "usable_by_stream":[sum(n>=1080 for n in column) for column in zip(*counts)]}
               for name,counts in totals.items()}
    return {"generated_only":True,"production_access":False,"joint_compatible":False,
            "floor_examples_zero_based":phase_slots,"streams":summary,"slot0_primary":collisions,"prior_roots":PINS,
            "transfer_missing_slots":[i for i,counts in enumerate(totals["17B-transfer"]) if not counts[0]],
            "limitations":"Offline generated commitments and forecasts only. No protected outcome read or model refit."}


grid0 = grid("primary",0)
if __name__=="__main__":
    print(json.dumps(audit(),sort_keys=True,indent=2,allow_nan=False))

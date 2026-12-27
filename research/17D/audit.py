"""Offline aggregate audit. Run from QueueLab with python -B."""
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean

ROOT = Path("private/runs")
OUT = ROOT / "17D"
FILES = "07C/panel/manifest 08A/audit 08C/results/metrics 10A/verified/summary 11B/development/metrics 11C/grid/metrics 15A/fullgrid/score 16B/receipt 16C/varied 16C/replay".split()
DATES = "20170102 20170103 20170104 20170105 20170109 20170110".split()
DAYS = DATES[3:]


def check(condition):
    if not condition:
        raise ValueError("Evidence mismatch")


def same(a, b):
    check(math.isclose(a, b, rel_tol=0, abs_tol=1e-14))


def audit(inputs):
    panel, old, controls, scores, lag, grid, gate, transfer, varied, flat = inputs
    support = scores["base_support"]
    check(sorted(support) == DATES and sorted(old["scores"]) == DAYS)
    check(grid["panel_sha256"] == panel["file_sha256"])
    rows = []
    for d in DATES:
        base = support[d]
        totals = panel["per_day"][d]["total"]
        check(base["known"] == base["scheduled"] == totals["known"] == 1200)
        check(base["positive"] == totals["loss"] == sum(old["positive_by_day_and_side"][d].values()))
        rows.append(f"|{d}|{base['known']}|{base['positive']}|{totals['loss_with_better_quote']}|{base['missing_feature_cells']}|")
    rows.extend(["", "## Development Brier differences", "",
                 "|Left minus right|Jan 5|Jan 9|Jan 10|Equal date|", "|---|---:|---:|---:|---:|"])

    def line(name, values, saved):
        same(mean(values), saved)
        rows.append("|" + name + "|" + "|".join(f"{v:+.15f}" for v in [*values, mean(values)]) + "|")

    for name, result in [("Count minus full", scores["primary_paired_count_minus_full"]),
                         ("Constant minus count", scores["fragility_prevalence_minus_count"]),
                         ("Count minus aggregate", scores["count_minus_other_models"]["aggregate"]),
                         ("Count minus imbalance", scores["count_minus_other_models"]["imbalance_l1"])]:
        values = []
        for i, d in enumerate(DAYS):
            daily = result["daily"][d]
            check(result["coverage"][d]["paired"] == 1200)
            check(old["scores"][d]["training"] == 1200 * (3 + i))
            for arm in ["reference", "candidate"]:
                check(daily[arm]["positive"] == support[d]["positive"])
            diff = daily["reference"]["brier"] - daily["candidate"]["brier"]
            same(diff, daily["brier_gain"])
            if name == "Count minus full":
                metrics = old["scores"][d]["metrics"]
                same(diff, metrics["aggregate_with_count"]["brier"] - metrics["order_aware"]["brier"])
                check(abs(diff - controls["folds"][d]["contrasts"]["full_C1"]) < 1e-10)
            values.append(diff)
        line(name, values, result["equal_date_brier_gain"])
    for key, saved in controls["mean_gain"].items():
        line("08C contrast " + key, [controls["folds"][d]["contrasts"][key] for d in DAYS], saved)
    for scenario, summary in lag["summary"].items():
        values = []
        for d in DAYS:
            r = lag["paired_by_date"][d][scenario]
            check(r["paired"] == 1200 and r["positives"] == support[d]["positive"])
            same(r["clean_brier"], old["scores"][d]["metrics"]["aggregate_with_count"]["brier"])
            values.append(r["brier"] - r["clean_brier"])
            same(values[-1], r["delay_harm"])
        line(scenario + " minus clean", values, summary["equal_date_delay_harm"])
    for pct in [5, 25, 100]:
        runs = [r for r in grid["results"] if r["label_percent"] == pct]
        check(sorted(r["seed"] for r in runs) == [17, 41, 83])
        for arm, field in [("scratch", "gain"), ("scratch_equal_supervised", "equal_supervised_gain")]:
            seeds = []
            for run in runs:
                stages = run["training"]["stages"]
                check([stages[k]["updates"] for k in ("scratch", "masked", "fine_tune")] == [256, 128, 128])
                values = []
                for d in DAYS:
                    day = run["by_day"][d]
                    m = day["metrics"]
                    for k in [arm, "pretrained"]:
                        check(m[k]["n"] == 1200 and m[k]["positives"] == support[d]["positive"])
                    values.append(m[arm]["brier"] - m["pretrained"]["brier"])
                    same(values[-1], day[field])
                line(f"{pct}% {arm} minus masked seed {run['seed']}", values, run["mean_" + field])
                seeds.append(values)
            line(f"{pct}% {arm} minus masked pooled", list(map(mean, zip(*seeds))), mean(map(mean, seeds)))
    gate_error = scores["prior_archive_reproduction_gate"]
    check(gate_error["max_observed_difference"] > gate_error["tolerance"])
    rows.extend(["", f"09A retained failure, maximum probability difference {gate_error['max_observed_difference']} exceeds {gate_error['tolerance']}.",
                 f"11B wall seconds {lag['wall_s']} for {lag['loss_rows']} scenario rows. 11C wall seconds {grid['wall_seconds']}, peak MiB {grid['peak_working_set_mib']}.",
                 "", "## Generated checks only", ""])
    for group, g in gate["groups"].items():
        check(gate["reads"][group] == len(next(iter(g["studies"].values()))["slots"]) == 60)
        for study, r in g["studies"].items():
            valid = [v for v in r["slots"] if v is not None]
            check(len(valid) == r["usable_dates"])
            same(mean(valid), r["equal_date_gain"])
            rows.append(f"- 15A {group} study {study}, {len(valid)} usable slots of 60.")
    check(transfer["synthetic_only"] and not transfer["access"] and varied["synthetic"] and flat["synthetic"])
    for title, result in [("16B single minus pooled", transfer["formal"]),
                          ("16C varied delay minus clean", varied["study3"]["delay_100ms"]),
                          ("16C flat delay minus clean", flat["study3"]["delay_100ms"])]:
        gains = []
        for day in result["daily"].values():
            gains.append(day["reference"]["brier"] - day["candidate"]["brier"])
            same(gains[-1], day["brier_gain"])
        same(mean(gains), result["equal_date_brier_gain"])
        rows.append(f"- {title}, {mean(gains):+.15f} across {len(gains)} generated dates.")
    rows.append(f"- 16B generated replay took {transfer['generated_replay']['wall_seconds']} wall seconds.")
    return "\n".join(rows)


def build():
    files = [ROOT / (name + ".json") for name in FILES]
    blobs = [p.read_bytes() for p in files]
    inputs = [json.loads(b.decode("utf-8-sig")) for b in blobs]
    for path in files[:3:2]:
        check(inputs[3]["inputs_sha256"][path.as_posix()] == hashlib.sha256(blobs[files.index(path)]).hexdigest())
    source = inputs[0]["source"]
    credit = " ".join(str(v) for v in source.values())
    table = "# Private evidence ledger\n\n" + credit + " Additional changes include paired subtraction and date averaging.\n\n|Date|Known|Loss|Loss with improvement|Missing feature cells|\n|---|---:|---:|---:|---:|\n" + audit(inputs)
    return (table + "\n\n## Input SHA256\n\n" + "".join(f"- {hashlib.sha256(b).hexdigest()}  {p.as_posix()}\n" for p,b in zip(files, blobs))).encode()


if __name__ == "__main__":
    target = OUT / "evidence.md"
    data = build()
    if sys.argv[1:] == ["--write"]:
        with target.open("xb") as stream:
            stream.write(data)
    else:
        check(target.read_bytes() == data)
    print("PASS", hashlib.sha256(data).hexdigest())


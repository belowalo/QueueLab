"""Independently check pilot ledgers and render the aggregate feasibility memo."""

from collections import Counter
from fractions import Fraction
from itertools import takewhile
from pathlib import Path

from queuelab import book, ingest, replay
from queuelab.pilot import assemble
from queuelab.pilot.__main__ import DISCOVERY, OUT, read, sha, write


def trace_check(case):
    cross = {}
    joins = {}
    for outcome in case["outcomes"]:
        ahead = passive = swept = notional = Fraction(0)
        remaining = outcome["size"]
        for step in outcome["trace"]:
            event = step["event"]
            if event == "join":
                ahead = Fraction(step["ahead"])
            elif event == "transition":
                old, new, observed = (step[field] for field in ("q", "q_next", "T"))
                matched = min(old, observed)
                post_trade = old - matched
                canceled = max(0, post_trade - new)
                added = max(0, new - post_trade)
                entitled = min(remaining, max(0, matched - ahead))
                ahead = max(0, ahead - matched)
                if outcome["rule"] == "front":
                    ahead = max(0, ahead - canceled)
                elif outcome["rule"] == "back":
                    ahead = min(ahead, new - added)
                elif post_trade:
                    ahead *= Fraction(post_trade - canceled, post_trade)
                remaining -= entitled
                passive += entitled
                notional += step["px"] * entitled
                expected = dict(M=matched, U=observed - matched, C=canceled, A=added,
                                ahead=ahead, fill=entitled, remaining=remaining)
                assert all(Fraction(step[field]) == value for field, value in expected.items())
            elif event == "sweep":
                qty = Fraction(step["qty"])
                swept += qty
                notional += step["px"] * qty
            else:
                assert event != "through_fill"
        assert passive == Fraction(outcome["fill_qty"]) and swept == Fraction(outcome["sweep_qty"])
        assert passive + swept == outcome["size"]
        vwap = notional / outcome["size"]
        assert vwap == Fraction(outcome["vwap"])
        sign = 1 if outcome["side"] == "buy" else -1
        cost = 10_000 * sign * (2 * vwap - outcome["mid2"]) / outcome["mid2"] + outcome["fee_bp"]
        assert cost == Fraction(outcome["cost_bp"])
        costs = cross if outcome["action"] == "cross" else joins
        costs[outcome["rule"]] = cost
    assert len(set(cross.values())) == 1
    computed = {rule: cost - cross[rule] for rule, cost in joins.items()}
    assert computed == {rule: Fraction(cost) for rule, cost in case["deltas"].items()}
    reversal = min(computed.values()) < Fraction(-1, 20) and max(computed.values()) > Fraction(1, 20)
    assert reversal == case.get("D", True)


def spot_check():
    symbol, day = DISCOVERY[0]
    midnight = 1704067200000000
    stop = midnight + 110_000_000
    root = Path("private/raw/pilot")
    depth = root / "incremental_book_L2" / day / f"{symbol}.csv.gz"
    prints = root / "trades" / day / f"{symbol}.csv.gz"

    def before_stop(records):
        return takewhile(lambda row: row["local_us"] < stop, records)

    books = list(book.iter_books(before_stop(ingest.iter_changes(depth))))
    trades = list(before_stop(ingest.iter_trades(prints)))
    checked = 0
    for decision in book.decisions(books, symbol, day):
        if decision["t_us"] >= stop - 10_000_000:
            break
        if not decision["eligible"]:
            continue
        index = next(i for i, item in enumerate(books) if item["batch"] == decision["batch"])
        outcomes = replay.evaluate(decision, books[index:], trades)
        deltas, reversal, reason = assemble(decision, outcomes)
        if reason:
            continue
        trace_check(dict(outcomes=outcomes, deltas=deltas, D=reversal))
        checked += 1
        if checked == 10:
            break
    assert checked == 10
    return checked


def verify_tape(tape, spacing):
    totals = Counter()
    for hour in tape["hourly"]:
        assert hour["scheduled"] == 7200 // spacing
        for outer, prefix, inner in (("scheduled", "book_excluded:", "book_eligible"),
                                     ("book_eligible", "feature_", "feature_eligible"),
                                     ("feature_eligible", "censored:", "complete")):
            excluded = sum(n for k, n in hour.items() if k.startswith(prefix) and k != inner)
            assert hour.get(outer, 0) == hour.get(inner, 0) + excluded
        totals.update(hour)
    for bucket in tape["scenarios"].values():
        assert bucket.get("attempted", 0) == totals["feature_eligible"]
        censors = sum(n for k, n in bucket.items() if k.startswith("censored:"))
        assert bucket.get("complete", 0) + censors == totals["feature_eligible"]
        assert bucket["retained"] + bucket["missing_base_positives"] <= totals["D_positive"]
    base = tape["scenarios"]["base"]
    assert base["D_positive"] == totals["D_positive"]
    assert base.get("complete", 0) == totals["complete"]
    counts = tape["volume"]
    assert counts["input_qty"] == counts["total"] == counts["T"] + counts["unmatched"]
    assert counts["T"] == counts["M"] + counts["U"]
    for case in tape["traces"]:
        trace_check(case)
    return totals


def pct(value):
    return "undefined" if value is None else f"{float(Fraction(value)):.3%}"


def amount(value):
    return f"{value // 100_000_000:,}.{value % 100_000_000:08d}"


def table(lines, headers, rows):
    lines.extend(["", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"])
    lines.extend("| " + " | ".join(f"{v:,}" if isinstance(v, int) else v for v in row) + " |" for row in rows)
    lines.append("")


def report():
    verdict = read(OUT / "verdict.json")
    for path, digest in verdict["sha256"].items():
        assert sha(path) == digest, path
    manual = read(OUT / "jan-btc-20-batches.json")
    assert len(manual) == 20
    lines = ["# QueueLab pilot feasibility", "", f"**Decision {verdict['decision']}**", ""]
    if verdict.get("blocker"):
        lines.extend([verdict["blocker"], ""])
    if verdict["decision"] == "SWITCH":
        failed = [name for name, passed in verdict["stages"][-1]["gates"].items() if passed is False]
        lines.extend([f"The pilot failed the preregistered {', '.join(failed)} criterion. "
                      "ClockShift is the specified continuation.", ""])
    if len(verdict["stages"]) == 1 and verdict["decision"] != "BLOCKED":
        lines.extend(["The 15 s fallback was ineligible under the signed isolated-support rule.", ""])
    lines.extend([
        "The pilot uses the three verified 2024 discovery symbol-days. Feature readiness requires "
        "the 02 strict as-of eligibility and bilateral top ten at each of 128 trailing 100 ms samples, "
        "ending at the decision time. Each sample uses the last book receipt strictly before it. "
        "The trade window must be bracketed by the first and last receipts in a digest-verified "
        "complete archive. Interior market silence can be indistinguishable from capture interruptions.", "",
        "All UTC grid keys on both sides enter the scheduled denominator. A surviving key has "
        "all six paired costs and a completed one-second markout. Markout-only losses are censors "
        "for which all six arms completed execution. All variants receive the same feature-eligible "
        "keys. Missing shifted labels lose their base-positive key. The shifts move only print "
        "receipts within the source partition. Opposite ties are a separate sensitivity.", "",
        "Whole-tape prints-first reconciliation assigns every print once. M is the smaller of "
        "the prior touch inventory and compatible print quantity T. Unmatched includes "
        "incompatible prints and intervals without a valid prior touch. Interrupted and "
        "trailing intervals retain T at valid prior touches with zero M. This tests "
        "compatibility under minimal churn. Aggregate L2 cannot identify FIFO fills.", "",
        "The pilot compares cancellation allocations as in the [local Danait et al. manuscript]"
        "(../../papers/book/2609.13597.pdf). QueueLab uses deterministic proportional removal, "
        "collector receipt time and an abstention target under timing perturbations.", "",
        f"The January BTC first-hour worksheet matched {len(manual)} consecutive transitions, "
        f"with {sum(len(row['edits']) for row in manual)} depth updates and "
        f"{sum(len(row['prints']) for row in manual)} prints. Independent fixed-point arithmetic "
        "matched the top tens, touch attribution and transition conservation on both sides.", "",
    ])
    spot_count = spot_check()
    lines.extend([f"An additional prefix spot check independently recomputed fills, costs and D "
                  f"on {spot_count} complete January BTC decisions without selecting on D.", ""])
    checked = []
    for stage in verdict["stages"]:
        horizon = stage["horizon_s"]
        lines.extend([f"## {horizon} s stage with {stage['spacing_s']} s spacing", ""])
        rows = [
            ("Survival", f"{stage['complete']:,}/{stage['scheduled']:,} ({pct(stage['survival'])})", "≥70%", "survival"),
            ("Pooled at-touch M/T", pct(stage["pooled"]), "≥95%", "reconciliation"),
            ("D support", stage["D_positive"], "≥200 total and ≥30 per tape", "support"),
        ]
        for name, label in (("minus_100ms", "−100 ms"), ("plus_100ms", "+100 ms")):
            rows.append((label, f"{stage['retained'][name]:,}/{stage['D_positive']:,} "
                         f"({pct(stage['retention'][name])})", "≥60%", name))
        status = {None: "unresolved", True: "pass", False: "fail"}
        table(lines, ("Gate", "Observed", "Required", "Result"),
              (row[:3] + (status[stage["gates"][row[3]]],) for row in rows))
        lines.extend([f"Opposite ties retained {stage['retained']['opposite_ties']:,}/"
                      f"{stage['D_positive']:,} base positives ({pct(stage['retention']['opposite_ties'])}). "
                      f"Equal-tape M/T was {pct(stage['equal_tape'])} and equal-symbol M/T "
                      f"was {pct(stage['equal_symbol'])}. The pooled ratio uses both native asset "
                      "quantities, with per-tape quantities below in BTC or ETH.", "",
                      f"Observed D prevalence was {pct(Fraction(stage['D_positive'], stage['complete'])) if stage['complete'] else 'undefined'} "
                      "among complete keys and "
                      f"{pct(Fraction(stage['D_positive'], stage['scheduled']))} across scheduled keys. "
                      "The scheduled share gives the identified opportunity for a gate targeting D.", ""])
        tapes = [read(OUT / f"{symbol}-{day}-{horizon}s.json") for symbol, day in DISCOVERY]
        names = [f"{tape['symbol']} {tape['day']}" for tape in tapes]
        hour_counts = [verify_tape(tape, stage["spacing_s"]) for tape in tapes]
        variants = ("base", "minus_100ms", "plus_100ms", "opposite_ties")
        for field in ("scheduled", "complete", "D_positive"):
            assert sum(hour[field] for hour in hour_counts) == stage[field]
        assert stage["survival"] == str(Fraction(stage["complete"], stage["scheduled"]))
        for field in ("M", "T"):
            assert sum(tape["volume"][field] for tape in tapes) == stage[field]
        if stage["T"]:
            assert stage["pooled"] == str(Fraction(stage["M"], stage["T"]))
        for name in variants:
            retained = sum(tape["scenarios"][name]["retained"] for tape in tapes)
            assert retained == stage["retained"][name]
            expected = str(Fraction(retained, stage["D_positive"])) if stage["D_positive"] else None
            assert stage["retention"][name] == expected
        table(lines, ("Tape", "Scheduled", "Book eligible", "Feature eligible", "Paired costs",
                      "Markout-only loss", "D", "−100 ms kept", "+100 ms kept", "Opposite ties kept"),
              ([name] + [hours[k] for k in ("scheduled", "book_eligible", "feature_eligible",
                                           "complete", "markout_only", "D_positive")] +
               [tape["scenarios"][v]["retained"] for v in variants[1:]]
               for name, tape, hours in zip(names, tapes, hour_counts)))
        volume = []
        for name, tape, value in zip(names, tapes, stage["per_tape"]):
            row = [tape["volume"][k] for k in ("M", "T", "U", "unmatched")]
            row += [sum(counts[k] for counts in tape["excluded_volume"].values()) for k in ("T", "unmatched")]
            volume.append([name, *map(amount, row), pct(value)])
        table(lines, ("Tape", "M", "T", "U", "Unmatched", "Boundary T", "Boundary unmatched", "M/T"), volume)
        lines.extend(["Symbol M/T was " + ", ".join(f"{symbol} {pct(row['ratio'])}"
                      for symbol, row in stage["per_symbol"].items()) + ".", ""])
        table(lines, ("Variant", "Complete", "D positive", "Missing base positives"),
              ([name] + [sum(tape["scenarios"][name].get(k, 0) for tape in tapes)
                         for k in ("complete", "D_positive", "missing_base_positives")] for name in variants))
        table(lines, ("Base rule", "Full passive", "Partial passive", "No passive fill", "Forced sweep"),
              ([rule] + [sum(tape["scenarios"]["base"]["fills"][rule].get(k, 0) for tape in tapes)
                         for k in ("full", "partial", "no_fill", "forced_sweep")]
               for rule in ("front", "proportional", "back")))
        table(lines, ("Tape", "Depth batches", "Epochs", "Reset censors", "Peak books", "Peak prints", "Wall seconds"),
              ([name, tape["books"]["batches"], tape["books"]["epochs"],
                tape["scenarios"]["base"].get("censored:reset", 0), tape["peak_window"]["books"],
                tape["peak_window"]["trades"], f"{tape['wall_seconds']:.2f}"] for name, tape in zip(names, tapes)))
        trace_count = sum(len(tape["traces"]) for tape in tapes)
        assert trace_count == min(10, stage["D_positive"])
        checked.append(dict(horizon_s=horizon, trace_count=trace_count, hourly_rows=24 * len(tapes)))
        if trace_count:
            lines.extend([f"Independent trace arithmetic reproduced fills, VWAP, cost and D on {trace_count} "
                          "stored base-positive cases, selected by tape order, then grid time and side.", ""])
        else:
            lines.extend(["Zero base-positive keys were available for positive tracing.", ""])
        lines.extend(["Private JSON contains all 24 hourly waterfall rows per tape, fill and sweep "
                      "counts on complete keys and mean absolute rule spread by scenario. Forced "
                      "sweeps exclude missed-join immediate crosses.", ""])
        lines.extend([f"- [{name} hourly waterfall and replay counts]"
                      f"(../../private/pilot/{symbol}-{day}-{horizon}s.json)"
                      for name, (symbol, day) in zip(names, DISCOVERY)])
        lines.append("")

    lines.extend(["[Private gate counts, exact ratios and SHA-256](../../private/pilot/verdict.json)",
                  "", "[Private January BTC reconciliation worksheet](../../private/pilot/jan-btc-20-batches.json)", ""])
    Path("research/pilot/feasibility.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(OUT / "verification.json", dict(stages=checked, manual_batches=len(manual), prefix_spot_checks=spot_count))
    print(verdict["decision"], checked)


if __name__ == "__main__":
    report()

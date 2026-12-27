"""10A keyed pairing and slot intervals for the synthetic 12A ladder."""
from dataclasses import asdict

from fixtures import ROLES
from ladder import Stream
from paired_eval import Prediction, circular_slot_interval, index, pair_predictions, paired_report

PRIMARY = (Stream("logistic_count", "clean", "calibrated"), Stream("logistic_full", "clean", "calibrated"))
CONTROL_PAIRS = {
    "raw_logistic": (Stream("logistic_count", "clean", "raw"), Stream("logistic_full", "clean", "raw")),
    "calibrated_forest": (Stream("forest_count", "clean", "calibrated"), Stream("forest_full", "clean", "calibrated")),
    "raw_forest": (Stream("forest_count", "clean", "raw"), Stream("forest_full", "clean", "raw")),
    "raw_prevalence_minus_count": (Stream("train_prevalence", "clean", "raw"), Stream("logistic_count", "clean", "raw")),
}
MARGIN = .002
TARGET_HALF_WIDTH = .002


def as_predictions(rows):
    rows = tuple(rows)
    streams = {row.stream for row in rows}
    if len(streams) != 1:
        raise ValueError("Supply one nonempty model/scenario/probability stream per arm")
    for stream in streams:
        if not stream.model or not stream.scenario or stream.probability_kind not in ("raw", "calibrated"):
            raise ValueError("Invalid prediction stream")
    return next(iter(streams)), tuple(Prediction(r.key, r.probability, r.unavailable_reason) for r in rows)


def interval_receipt(slot_gains, level=.95):
    if len(slot_gains) != 60 or level not in (.95, .9875):
        raise ValueError("Expected 60 fixed slots and a registered interval level")
    intervals = {"five_slot": circular_slot_interval(slot_gains, confidence=level),
                 "ten_slot_sensitivity": circular_slot_interval(slot_gains, block_length=10, confidence=level)}
    lo, hi = (intervals["five_slot"][name] for name in ("lower", "upper"))
    result = {"slot_intervals": intervals, "excludes_zero": lo > 0 or hi < 0}
    if level == .95:
        result.update(
            practical_margin=MARGIN, target_half_width=TARGET_HALF_WIDTH,
            half_width=(hi - lo) / 2, precision_gate_pass=(hi - lo) / 2 <= TARGET_HALF_WIDTH,
            margin_relation=("above_positive_margin" if lo > MARGIN else
                             "below_negative_margin" if hi < -MARGIN else
                             "within_practical_margins" if lo >= -MARGIN and hi <= MARGIN else
                             "spans_practical_boundary"),
        )
    return result


def score_pair(design, outcomes, reference, candidate, *, confidence=None):
    """Score one ordered contrast. Arm order sets the sign."""
    observed = index(outcomes, "held outcomes")
    if observed.keys() != set(design.roster("holdout")):
        raise ValueError("Incomplete or unexpected held outcome roster")
    left_id, left = as_predictions(reference)
    right_id, right = as_predictions(candidate)
    paired = pair_predictions(observed.values(), left, right, minimum_per_date=design.minimum_rows,
                              require_known_predictions=True)
    scored = paired_report(paired)
    if len(scored["daily"]) < design.minimum_dates[ROLES.index("holdout")]:
        raise ValueError("Held usable-date floor failed")
    slots = [scored["daily"].get(day, {}).get("brier_gain") for day in design.held_days]
    return {
        "reference_stream": asdict(left_id), "candidate_stream": asdict(right_id),
        **scored, "gains_by_fixed_slot": slots,
        "interval": interval_receipt(slots, confidence) if confidence is not None else None,
    }


def score_ladder(design, outcomes, predictions):
    """Keep the original calibrated logistic comparison as the fixed primary."""
    outcome_rows = tuple(outcomes)
    by_stream = {}
    for prediction in predictions:
        by_stream.setdefault(prediction.stream, []).append(prediction)
    expected = set(PRIMARY).union(*(set(pair) for pair in CONTROL_PAIRS.values()))
    if by_stream.keys() != expected:
        raise ValueError("Unexpected clean ladder streams")
    result = {"study1_primary": score_pair(
        design, outcome_rows, by_stream[PRIMARY[0]], by_stream[PRIMARY[1]], confidence=.95
    )}
    for name, (left, right) in CONTROL_PAIRS.items():
        result[name] = score_pair(design, outcome_rows, by_stream[left], by_stream[right])
    return result

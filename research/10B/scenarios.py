"""Strict as-of views of WSELOB-2017 (Adam Marszałek, 2023, Mendeley Data V1).
https://doi.org/10.17632/3g4mhdp899.1 · CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Changes: shift displayed-state observation cutoffs and project nested feature views.
"""
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from itertools import chain
from zoneinfo import ZoneInfo

from queuelab.warsaw_targets import SIDES, STEP_NS, VIEWS, feature_values

NS = 10**9
MS = 10**6
DELAYS_MS = (0, 10, 100, 500, 1000)


@dataclass(frozen=True)
class Scenario:
    kind: str
    period_ms: int = 0
    phase_ms: int = 0

    def __post_init__(self):
        if self.kind == "fixed" and self.period_ms in DELAYS_MS and self.phase_ms == 0:
            return
        if (self.kind == "batch" and self.period_ms in DELAYS_MS[1:]
                and self.phase_ms in (0, self.period_ms // 2)):
            return
        raise ValueError("scenario outside the declared fixed-delay or batch grid")

    def cutoff(self, decision_ns: int, midnight_ns: int) -> int:
        width = self.period_ms * MS
        if self.kind == "fixed":
            return decision_ns - width
        anchor = midnight_ns + self.phase_ms * MS
        return anchor + (decision_ns - 1 - anchor) // width * width

    @property
    def name(self):
        if self.kind == "fixed":
            return f"fixed_{self.period_ms}ms"
        return f"batch_{self.period_ms}ms_phase_{self.phase_ms}ms"


def midnight_ns(day):
    midnight = datetime.combine(date.fromisoformat(day), time(), ZoneInfo("Europe/Warsaw"))
    return int(midnight.astimezone(timezone.utc).timestamp()) * NS


def _prefix_issue(snapshot, cutoff, midnight):
    if snapshot["t_ns"] != cutoff:
        raise ValueError("unexpected source snapshot timestamp")
    last = snapshot["last_event_ns"]
    if last is not None and last >= cutoff:
        raise ValueError("source snapshot violates strict prefix")
    if cutoff < midnight or last is None or last < midnight:
        return "missing_history"
    if not snapshot["valid"]:
        return snapshot["reason"] or "invalid_snapshot"
    return None


def rows(day, decisions, scenario, snapshots, view="aggregate_with_count"):
    """Yield decision-keyed features and coverage. Input snapshots stay private."""
    columns = VIEWS[view]
    decisions = tuple(decisions)
    if not decisions:
        return
    if any(b - a != STEP_NS for a, b in zip(decisions, decisions[1:])):
        raise ValueError("decision schedule must be strictly spaced by 30 seconds")
    midnight = midnight_ns(day)
    requests = tuple(scenario.cutoff(t, midnight)
                     for t in chain((decisions[0] - STEP_NS,), decisions))
    source = iter(snapshots(day, requests))
    prior_cutoff = requests[0]
    prior = next(source)
    for t_ns, cutoff, current in zip(decisions, requests[1:], source, strict=True):
        current_issue = _prefix_issue(current, cutoff, midnight)
        prior_issue = _prefix_issue(prior, prior_cutoff, midnight)
        common_issue = None
        if current_issue:
            common_issue = f"current:{current_issue}"
        elif prior_issue:
            common_issue = f"flow_start:{prior_issue}"
        elif current["epoch"] != prior["epoch"]:
            common_issue = "flow_epoch_change"
        values = None
        if common_issue is None:
            features = feature_values(current, prior)
            values = {name: features[name] for name in columns}
        for side in SIDES:
            issue = common_issue or (None if current[side + "s"] else "empty_target_side")
            yield {
                "day": day, "t_ns": t_ns, "side": side, "scenario": scenario.name,
                "source_cutoff_ns": cutoff, "flow_cutoff_ns": prior_cutoff,
                "last_event_ns": current["last_event_ns"], "unavailable_reason": issue,
            }, None if issue else values
        prior_cutoff, prior = cutoff, current


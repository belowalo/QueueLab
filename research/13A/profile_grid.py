"""Full grid generated logistic workload. No target outcomes and no gate enlargement."""
from runtime import BASE, COUNT_FIELDS, EXTRA_FIELDS, Features, Key, Outcome, STEP_NS, check_pools, fit_reference_pair, gate, peak_bytes
from draft_models import Fold
from time import perf_counter, process_time
from math import fsum
import argparse
import sys
import numpy as np


def profile():
    start = perf_counter()
    cpu = process_time()
    split = gate.Split()
    symbol = gate.SOURCES[0]
    rng = np.random.default_rng(13001)
    folds = []
    records = []
    phases = {}
    for role in gate.SOURCE_ROLES:
        outcomes = []
        for day in split.family_slots(1, symbol, role):
            lower = split.bounds[day][0]
            matrices = rng.normal(size=(1200, len(COUNT_FIELDS) + len(EXTRA_FIELDS)))
            matrices[::10, -1] = np.nan
            for i, vector in enumerate(matrices):
                key = Key(symbol, day, lower + i // 2 * STEP_NS, ("ask", "bid")[i % 2])
                vector[0] = int(key.side == "ask")
                records.append(Features(key, tuple(vector[:44]), tuple(vector[44:])))
                outcomes.append(Outcome(key, int(vector[1] + vector[45] + rng.normal() > 1)))
        folds.append(Fold(role, tuple(outcomes)))
        phases[role] = len(outcomes)
    prepared = perf_counter()
    pair = fit_reference_pair(*folds, records)
    fitted = perf_counter()
    del records, folds
    sums = []
    for day in split.family_slots(1, symbol, "holdout"):
        lower = split.bounds[day][0]
        inputs = []
        for i, vector in enumerate(rng.normal(size=(1200, 114))):
            key = Key(symbol, day, lower + i // 2 * STEP_NS, ("ask", "bid")[i % 2])
            vector[0] = int(key.side == "ask")
            inputs.append(Features(key, tuple(vector[:44]), tuple(vector[44:])))
        forecast = pair.predict(inputs)
        sums.append(fsum(r.probability for r in forecast["count"]["calibrated"]))
    result = {"generated_only": True, "scope": "ungated scale profile, no evaluation labels",
              "rows": phases, "forecast_sessions": len(sums), "keys_per_session": 1200,
              "checksum": gate.digest(gate.encode(sums)), "shared_c": pair.selected_c,
              "prepare_seconds": prepared - start, "fit_seconds": fitted - prepared,
              "predict_including_generation_seconds": perf_counter() - fitted,
              "cpu_seconds": process_time() - cpu, "peak_working_set_bytes": peak_bytes(),
              "pools": check_pools()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    name = parser.parse_args().name
    if not gate.NAME.fullmatch(name):
        parser.error("Expected a simple identifier")
    folder = gate.checked_dir(BASE) / name
    folder.mkdir()
    result = profile()
    data = gate.encode(result)
    (folder / "profile.json").open("xb").write(data)
    print(data.decode("ascii"))

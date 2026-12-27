"""Private six-date masked learning pilot.

Adam Marszałek (2023), WSELOB-2017 V1, https://doi.org/10.17632/3g4mhdp899.1
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Changes: past aggregate windows, side reflection, masked and supervised fits.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter, process_time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from encoder import Adam, backward, forward, hide_block, initialize, reconstruction_loss, sigmoid, supervised_loss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from queuelab.warsaw_targets import DAYS, KEY, VIEWS, grid

CONFIG = Path(__file__).with_name("config.json")
PANEL = ROOT / "private/runs/07C/panel"
OUTPUT = ROOT / "private/runs/10C"
COLUMNS = VIEWS["aggregate"]
SIDES = ("ask", "bid")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def side_reflection(features, sides):
    values = np.empty_like(features)
    position = {name: i for i, name in enumerate(COLUMNS)}
    asks = sides == "ask"
    sign = np.where(asks, -1, 1)
    best = np.where(asks, features[:, position["ask_1_price"]], features[:, position["bid_1_price"]])
    for i, name in enumerate(COLUMNS):
        value = features[:, i]
        if name.startswith(("bid_", "ask_")):
            other = ("ask_" if name.startswith("bid_") else "bid_") + name[4:]
            value = np.where(asks, features[:, position[other]], value)
            if name.endswith("_price"):
                value = (value - best) * sign
        elif name.startswith("imbalance"):
            value = value * sign
        values[:, i] = value
    return values


def read_panel():
    manifest = json.loads((PANEL / "manifest.json").read_text(encoding="utf-8"))
    if tuple(manifest["feature_views"]["aggregate"]) != COLUMNS:
        raise ValueError("Aggregate feature allowlist changed")
    keys = [(day, t, side) for day in DAYS for t in grid(day)[:-1] for side in SIDES]

    def load(name, selected):
        if digest(PANEL / name) != manifest["file_sha256"][name]:
            raise ValueError(f"Input digest changed: {name}")
        values = {}
        with (PANEL / name).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["day"], int(row["t_ns"]), row["side"]
                if key in values:
                    raise ValueError("Duplicate panel key")
                values[key] = [float(row[col]) if row[col] else np.nan for col in selected]
        if values.keys() != set(keys):
            raise ValueError("Panel differs from the six-date scheduled keys")
        return np.asarray([values[key] for key in keys])

    features = load("features.csv", COLUMNS)
    labels = load("labels.csv", ("depth_loss",)).ravel()
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Pilot requires the known 07C outcome cohort")
    features = side_reflection(features, np.array([key[2] for key in keys]))
    return keys, features, labels, manifest


def make_windows(keys, length):
    """Return same-day, same-side contiguous prefixes ending at each decision."""
    from queuelab.warsaw_targets import STEP_NS

    row_at = {key: i for i, key in enumerate(keys)}
    if len(row_at) != len(keys):
        raise ValueError("Duplicate sequence key")
    indexes = np.full((len(keys), length), -1, dtype=int)
    for i, (day, t, side) in enumerate(keys):
        for lag in range(length):
            row = row_at.get((day, t - STEP_NS * lag, side))
            if row is None:
                break
            indexes[i, length - lag - 1] = row
    return indexes


def fit_scaler(train):
    if not len(train) or np.any(np.isnan(train).all(axis=0)):
        raise ValueError("Empty training feature column")
    median = np.nanmedian(train, axis=0)
    imputed = np.where(np.isnan(train), median, train)
    mean = imputed.mean(axis=0)
    scale = imputed.std(axis=0)
    return median, mean, np.where(scale == 0, 1, scale)


def transform(tokens, scaler):
    median, mean, scale = scaler
    return (np.where(np.isnan(tokens), median, tokens) - mean) / scale


def pack(tokens, indexes):
    valid = indexes >= 0
    values = tokens[np.maximum(indexes, 0)] * valid[..., None]
    return np.pad(values, ((0, 0), (0, 0), (0, 1))), valid


def label_subset(keys, percent, seed):
    """Nested random priority per date and decision time, shared by bid and ask."""
    days = sorted({key[0] for key in keys})
    rng = np.random.default_rng(np.random.SeedSequence([seed, 73]))
    selected = set()
    for day in days:
        times = sorted({t for d, t, _ in keys if d == day})
        count = (len(times) * percent + 99) // 100
        selected.update((day, times[j]) for j in rng.permutation(len(times))[:count])
    return np.asarray([i for i, (day, t, _) in enumerate(keys) if (day, t) in selected])


def partition(keys, features, labels, train_days, eval_days):
    dates = np.array([day for day, _, _ in keys])
    if (not train_days or not eval_days or tuple(sorted(set(train_days))) != tuple(train_days)
            or tuple(sorted(set(eval_days))) != tuple(eval_days)
            or max(train_days) >= min(eval_days)
            or set(dates) != (set(train_days) | set(eval_days))):
        raise ValueError("Training dates must precede disjoint evaluation dates")
    return tuple(
        ([key for key, keep in zip(keys, mask, strict=True) if keep], features[mask], labels[mask])
        for mask in (np.isin(dates, train_days), np.isin(dates, eval_days))
    )


def run_fit(train_keys, raw, labels, cfg, seed, percent):
    """Fit only training arrays. Return frozen weights and training diagnostics."""
    length, batch = cfg["window_tokens"], cfg["batch_size"]
    total, pre_steps = cfg["total_updates"], cfg["masked_updates"]
    fine_steps = total - pre_steps
    steps_per_phase = {"masked": pre_steps, "fine_tune": fine_steps, "scratch": total}
    if not 0 < pre_steps < total or not 0 < cfg["contiguous_mask_tokens"] < length:
        raise ValueError("Pilot requires non-empty masked and supervised phases")
    scaler = fit_scaler(raw)
    tokens = transform(raw, scaler)
    windows = make_windows(train_keys, length)
    enough_history = np.flatnonzero((windows >= 0).sum(axis=1) > cfg["contiguous_mask_tokens"])
    subset = label_subset(train_keys, percent, seed)
    if not len(enough_history) or len(set(labels[subset])) != 2:
        raise ValueError("Insufficient masking history or selected label support")
    original = initialize(np.random.default_rng(seed), raw.shape[1]+1, cfg["hidden_width"], raw.shape[1])

    def copy(weights):
        return {key: value.copy() for key, value in weights.items()}

    scratch, pretrained = copy(original), copy(original)
    batch_rng = np.random.default_rng(np.random.SeedSequence([seed, 74]))
    batches = batch_rng.choice(subset, size=(total, batch), replace=True)
    mask_rng = np.random.default_rng(np.random.SeedSequence([seed, 75]))
    timings = {}

    def train(weights, phase, rows, num_updates, checkpoint=None):
        wall_start, cpu_start = perf_counter(), process_time()
        adam, losses, saved = Adam(weights, cfg["learning_rate"]), [], None
        for update in range(num_updates):
            selected = rows[update] if rows is not None else mask_rng.choice(enough_history, size=batch)
            inputs, valid = pack(tokens, windows[selected])
            if rows is None:
                masked_inputs, mask = hide_block(inputs, valid, cfg["contiguous_mask_tokens"], mask_rng)
                scores, cache = forward(weights, masked_inputs, valid)
                loss, error = reconstruction_loss(scores, inputs[..., :-1], mask)
            else:
                scores, cache = forward(weights, inputs, valid)
                loss, error = supervised_loss(scores, labels[selected])
            adam.update(weights, backward(weights, cache, error))
            losses.append(loss)
            if update + 1 == checkpoint:
                saved = copy(weights)
        if not np.isfinite(losses).all() or not all(np.isfinite(v).all() for v in weights.values()):
            raise ValueError("Nonfinite fit")
        timings[phase] = dict(
            wall_seconds=perf_counter() - wall_start, cpu_seconds=process_time() - cpu_start,
            updates=steps_per_phase[phase], batch_windows=num_updates*batch,
            first_16_mean_loss=float(np.mean(losses[:16])),
            last_16_mean_loss=float(np.mean(losses[-16:])),
        )
        return saved

    scratch_short = train(scratch, "scratch", batches, total, fine_steps)
    train(pretrained, "masked", None, pre_steps)
    # The supervised head starts identically in both arms. Reconstruction
    # weights and optimizer moments are discarded before supervised training.
    pretrained["c"], pretrained["cb"] = original["c"].copy(), original["cb"].copy()
    train(pretrained, "fine_tune", batches, fine_steps)
    selected_by_day = Counter(train_keys[i][0] for i in subset)
    width, features = cfg["hidden_width"], raw.shape[1]
    gemm_flops = total * batch * length * (4*(features+1)*width + 6*(2*width**2 + width*features))
    return dict(scratch=scratch, pretrained=pretrained, scratch_equal_supervised=scratch_short), scaler, dict(
        stages=timings, per_arm_approx_gemm_flops=gemm_flops,
        parameter_count=sum(v.size for v in original.values()),
        effective_predictor_parameters=sum(v.size for k,v in original.items() if k not in ("c","cb")) + width + 1,
        eligible_unlabeled_windows=len(enough_history), labeled_windows=len(subset),
        labeled_by_day=dict(selected_by_day), labeled_positives=int(labels[subset].sum()),
        distinct_windows_drawn={
            "scratch": int(np.unique(batches).size),
            "fine_tune_or_equal_supervised": int(np.unique(batches[:fine_steps]).size),
        },
        selected_keys_sha256=hashlib.sha256(
            "\n".join(",".join(map(str,train_keys[i])) for i in subset).encode()
        ).hexdigest(),
    )


def predict(weights, raw, keys, scaler, length):
    tokens = transform(raw, scaler)
    windows = make_windows(keys, length)
    predictions = []
    for indexes in np.array_split(windows, (len(windows)+127)//128):
        inputs, valid = pack(tokens, indexes)
        scores, _ = forward(weights, inputs, valid)
        predictions.extend(sigmoid(scores[:, -1, 0]))
    return np.asarray(predictions)


def summarize(probs, truth):
    bins = np.minimum((probs * 10).astype(int), 9)
    return dict(brier=float(np.mean((probs-truth)**2)), n=len(truth), positives=int(truth.sum()),
                calibration_gap=float(probs.mean()-truth.mean()),
                bins=[dict(lower=i/10, n=int((bins == i).sum()),
                           confidence=float(probs[bins == i].mean()), rate=float(truth[bins == i].mean()))
                      for i in range(10) if (bins == i).any()])


def peak_mib():
    if os.name != "nt":
        import resource
        units = 2**20 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in
            ("peak", "working", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "page", "peak_page")
        ]

    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    memory = ctypes.windll.psapi.GetProcessMemoryInfo
    memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not memory(process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.peak / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="pilot")
    parser.add_argument("--seeds", nargs="+", type=int, choices=(17, 41, 83))
    parser.add_argument("--label-percent", nargs="+", type=int, choices=(5, 25, 100))
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.replace("_", "").isalnum():
        parser.error("Use a simple ASCII output name")
    output = OUTPUT / args.name
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if tuple(cfg["train_days"] + cfg["eval_days"]) != DAYS or len(cfg["train_days"]) != 3:
        raise ValueError("Only the fixed three-plus-three PEKAO dates are allowed")
    seeds = args.seeds or cfg["default_seeds"]
    percents = args.label_percent or cfg["default_label_percent"]
    if len(set(seeds)) != len(seeds) or len(set(percents)) != len(percents):
        raise ValueError("Duplicate settings")
    keys, features, labels, manifest = read_panel()
    train, held = partition(keys, features, labels, cfg["train_days"], cfg["eval_days"])
    held_keys, held_features, truth = held
    day_values = np.array([day for day, _, _ in held_keys])
    wall, cpu = perf_counter(), process_time()
    result_rows, results = [], []
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        if not pools or any(pool["num_threads"] != 1 for pool in pools):
            raise ValueError("Expected single-thread numerical runtime")
        for seed in seeds:
            for percent in percents:
                weights, scaler, cost = run_fit(*train, cfg, seed, percent)
                probs = {name: predict(w, held_features, held_keys, scaler, cfg["window_tokens"])
                         for name, w in weights.items()}
                if any(not np.isfinite(values).all() or len(values) != len(truth) for values in probs.values()):
                    raise ValueError("Nonfinite or incomplete predictions")
                probs["train_prevalence"] = np.full(len(truth), train[2][label_subset(train[0], percent, seed)].mean())
                folds = {}
                for day in cfg["eval_days"]:
                    take = day_values == day
                    metrics = {name: summarize(values[take], truth[take]) for name, values in probs.items()}
                    folds[day] = dict(metrics=metrics, gain=metrics["scratch"]["brier"]-metrics["pretrained"]["brier"],
                                      equal_supervised_gain=metrics["scratch_equal_supervised"]["brier"]-metrics["pretrained"]["brier"])
                results.append(dict(seed=seed, label_percent=percent, training=cost, by_day=folds,
                                    mean_gain=float(np.mean([v["gain"] for v in folds.values()])),
                                    mean_equal_supervised_gain=float(np.mean([v["equal_supervised_gain"] for v in folds.values()]))))
                names = ("scratch", "pretrained", "scratch_equal_supervised", "train_prevalence")
                result_rows.extend(("PEKAO", seed, percent, *key, *(probs[name][i] for name in names))
                                   for i, key in enumerate(held_keys))
    summary = dict(
        source=manifest["source"] | {"changes": "Aggregate-only causal windows, contiguous masking and paired sequence scoring."},
        config_sha256=digest(CONFIG), panel_sha256=manifest["file_sha256"], numpy=np.__version__,
        code_sha256={name: digest(CONFIG.with_name(name)) for name in ("pilot.py", "encoder.py")},
        threads={pool["internal_api"]: pool["num_threads"] for pool in pools},
        wall_seconds=perf_counter()-wall, cpu_seconds=process_time()-cpu, peak_working_set_mib=peak_mib(),
        aggregate_features=COLUMNS, config=cfg, results=results,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as staging:
        stage = Path(staging) / "run"
        stage.mkdir()
        csv_path = stage / "predictions.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("instrument", "seed", "label_percent", *KEY, *names))
            writer.writerows(result_rows)
        summary["prediction_sha256"] = digest(csv_path)
        (stage / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)
    for report in results:
        print(report["seed"], report["label_percent"], report["mean_gain"], report["mean_equal_supervised_gain"])


if __name__ == "__main__":
    main()

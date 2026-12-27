"""Compare supervised sequence models on the locked PEKAO development panel.

Adam Marszałek (2023), WSELOB-2017 V1, https://doi.org/10.17632/3g4mhdp899.1
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Changes: side-reflected aggregate histories, causal TCN, lagged logit and scoring.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter, process_time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/10C"))
import pilot

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_info, threadpool_limits

import tcn

DESIGN = Path(__file__).with_name("design.json")
SCRATCH = ROOT / "private/runs/11C/grid"
OUTPUT = ROOT / "private/runs/12C"
MODELS = ("tcn", "linear_history", "scratch", "train_prevalence")
SCORE_KEYS = ("instrument", "seed", "label_percent", *pilot.KEY)


def read_design():
    cfg = json.loads(DESIGN.read_text(encoding="utf-8"))
    files = {
        "pilot_code": pilot.CONFIG.with_name("pilot.py"),
        "encoder_code": pilot.CONFIG.with_name("encoder.py"),
        "pilot_config": pilot.CONFIG,
        "scratch_predictions": SCRATCH / "predictions.csv",
        "scratch_metrics": SCRATCH / "metrics.json",
    }
    if any(pilot.digest(path) != cfg[f"{kind}_sha256"] for kind, path in files.items()):
        raise ValueError("A locked input digest changed")
    previous = json.loads(pilot.CONFIG.read_text(encoding="utf-8"))
    fields = ("train_days", "eval_days", "window_tokens")
    if any(cfg[k] != previous[k] for k in fields) or any(
        cfg["temporal_conv"][k] != previous[k] for k in ("total_updates", "batch_size", "learning_rate")
    ):
        raise ValueError("TCN does not match the pilot history and supervised budget")
    dilations = cfg["temporal_conv"]["dilations"]
    if cfg["temporal_conv"]["kernel_size"] != 2 or 1 + sum(dilations) != cfg["window_tokens"]:
        raise ValueError("Unexpected temporal architecture")
    return cfg


def read_scratch():
    summaries = json.loads((SCRATCH / "metrics.json").read_text(encoding="utf-8"))
    reports = {(entry["seed"], entry["label_percent"]): entry for entry in summaries["results"]}
    outputs = defaultdict(dict)
    with (SCRATCH / "predictions.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            batch = int(row["seed"]), int(row["label_percent"])
            key = row["day"], int(row["t_ns"]), row["side"]
            if row["instrument"] != "PEKAO" or key in outputs[batch]:
                raise ValueError("Bad instrument or duplicate scratch key")
            outputs[batch][key] = float(row["scratch"]), float(row["train_prevalence"])
    return outputs, reports


def lagged_features(tokens, valid):
    return np.concatenate((tokens.reshape(len(tokens), -1), valid.astype(float)), axis=1)


def windows(raw, keys, scaler, length):
    data, valid = pilot.pack(pilot.transform(raw, scaler), pilot.make_windows(keys, length))
    return data[..., :-1], valid


def fit(train, config, seed, percent):
    """Fit the two new arms with arrays from the locked training prefix only."""
    keys, raw, y = train
    scaler = pilot.fit_scaler(raw)
    x, valid = windows(raw, keys, scaler, config["window_tokens"])
    selected = pilot.label_subset(keys, percent, seed)
    if set(y[selected]) != {0, 1}:
        raise ValueError("Both classes required in the selected training pool")
    conv = config["temporal_conv"]
    width, dilations = conv["width"], tuple(conv["dilations"])
    updates, batch = conv["total_updates"], conv["batch_size"]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 74]))
    batches = rng.choice(selected, size=(updates, batch), replace=True)
    weights = tcn.initialize(raw.shape[1], width, dilations, seed)
    optimizer = pilot.Adam(weights, conv["learning_rate"])
    wall, cpu = perf_counter(), process_time()
    for batch_indexes in batches:
        scores, cache = tcn.forward(weights, x[batch_indexes], valid[batch_indexes], dilations)
        _, errors = tcn.loss(scores, y[batch_indexes])
        optimizer.update(weights, tcn.backward(weights, cache, errors, dilations))
    elapsed = dict(wall_seconds=perf_counter()-wall, cpu_seconds=process_time()-cpu)
    if not all(np.isfinite(value).all() for value in weights.values()):
        raise ValueError("Unusable TCN fit")
    flops_per_token = 4*raw.shape[1]*width + 6*(len(dilations)*2*width**2 + width)
    tcn_metrics = dict(
        **elapsed, parameter_count=sum(value.size for value in weights.values()),
        updates=updates, batch_windows=updates*batch, distinct_labeled_windows=np.unique(batches).size,
        approximate_gemm_flops=updates*batch*config["window_tokens"]*flops_per_token,
    )
    linear_inputs = lagged_features(x[selected], valid[selected])
    linear = LogisticRegression(**config["linear_history"])
    wall, cpu = perf_counter(), process_time()
    linear.fit(linear_inputs, y[selected])
    if linear.n_iter_[0] >= config["linear_history"]["max_iter"]:
        raise ValueError("Linear control exhausted its training budget")
    linear_metrics = dict(
        wall_seconds=perf_counter()-wall, cpu_seconds=process_time()-cpu,
        parameter_count=linear.coef_.size + linear.intercept_.size,
        iterations=int(linear.n_iter_[0]),
    )
    chosen_digest = hashlib.sha256("\n".join(",".join(map(str, keys[i])) for i in selected).encode()).hexdigest()
    return (weights, linear, scaler), dict(
        tcn=tcn_metrics, linear_history=linear_metrics, selected_keys_sha256=chosen_digest,
        labeled_windows=len(selected), labeled_positives=int(y[selected].sum()),
    )


def predict(models, raw, keys, config):
    weights, linear, scaler = models
    tokens, valid = windows(raw, keys, scaler, config["window_tokens"])
    chunks = []
    for idx in np.array_split(np.arange(len(tokens)), (len(tokens)+127)//128):
        scores, _ = tcn.forward(weights, tokens[idx], valid[idx], config["temporal_conv"]["dilations"])
        chunks.append(scores[:, -1])
    return pilot.sigmoid(np.concatenate(chunks)), linear.predict_proba(lagged_features(tokens, valid))[:, 1]


def paired_report(keys, truth, probs, dates):
    if any(len(p) != len(keys) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() for p in probs.values()):
        raise ValueError("Prediction cohort or probability validation failed")
    folds = {}
    for day in dates:
        take = np.array([key[0] == day for key in keys])
        metrics = {name: pilot.summarize(probs[name][take], truth[take]) for name in MODELS}
        gain = {name: metrics[name]["brier"]-metrics["tcn"]["brier"] for name in MODELS[1:]}
        folds[day] = dict(metrics=metrics, tcn_gain=gain)
    average = {name: float(np.mean([d["tcn_gain"][name] for d in folds.values()])) for name in MODELS[1:]}
    return folds, average


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=("grid", "repeat"), default="grid")
    output = OUTPUT / parser.parse_args().name
    if output.exists():
        raise FileExistsError(output)
    cfg = read_design()
    keys, raw, truth, panel = pilot.read_panel()
    train, held = pilot.partition(keys, raw, truth, cfg["train_days"], cfg["eval_days"])
    held_keys, held_raw, held_truth = held
    scratch, previous = read_scratch()
    results, prediction_rows = [], []
    wall, cpu = perf_counter(), process_time()
    with threadpool_limits(limits=1):
        threads = [pool["num_threads"] for pool in threadpool_info()]
        if not threads or any(n != 1 for n in threads):
            raise ValueError("One numerical thread required")
        for seed in cfg["seeds"]:
            for percent in cfg["label_percent"]:
                setting = seed, percent
                if set(held_keys) != set(scratch[setting]):
                    raise ValueError("Archived scratch prediction key mismatch")
                models, training = fit(train, cfg, seed, percent)
                archived = previous[setting]["training"]
                if training["selected_keys_sha256"] != archived["selected_keys_sha256"]:
                    raise ValueError("Archived scratch label subset mismatch")
                training["scratch"] = archived["stages"]["scratch"] | {
                    "parameter_count": archived["effective_predictor_parameters"],
                    "allocated_parameter_count": archived["parameter_count"],
                    "approximate_gemm_flops": archived["per_arm_approx_gemm_flops"],
                }
                tcn_p, linear_p = predict(models, held_raw, held_keys, cfg)
                old_p, prevalence = np.asarray([scratch[setting][key] for key in held_keys]).T
                probs = dict(zip(MODELS, (tcn_p, linear_p, old_p, prevalence), strict=True))
                by_day, mean_gain = paired_report(held_keys, held_truth, probs, cfg["eval_days"])
                results.append(dict(seed=seed, label_percent=percent, by_day=by_day,
                                    mean_gain=mean_gain, training=training))
                prediction_rows.extend((cfg["instrument"], *setting, *key, *(probs[m][i] for m in MODELS))
                                       for i, key in enumerate(held_keys))
                print(seed, percent, mean_gain)

    metrics = dict(
        source=panel["source"] | {"changes": "Strict-prefix aggregate histories, causal convolution, lagged logistic control and paired scoring."},
        config=cfg, design_sha256=pilot.digest(DESIGN), design_text_sha256=pilot.digest(DESIGN.with_suffix(".md")),
        panel_sha256=panel["file_sha256"], code_sha256={path.name: pilot.digest(path) for path in (Path(__file__), Path(tcn.__file__))},
        fit_and_score_wall_seconds=perf_counter()-wall, fit_and_score_cpu_seconds=process_time()-cpu,
        peak_working_set_mib=pilot.peak_mib(), runtime_threads=threads, results=results,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as temporary:
        stage = Path(temporary) / "release"
        stage.mkdir()
        predictions = stage / "predictions.csv"
        with predictions.open("w", encoding="utf-8", newline="") as target:
            writer = csv.writer(target, lineterminator="\n")
            writer.writerow((*SCORE_KEYS, *MODELS))
            writer.writerows(prediction_rows)
        metrics["predictions_sha256"] = pilot.digest(predictions)
        (stage / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    main()

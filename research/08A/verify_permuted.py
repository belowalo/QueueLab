"""Rerun the locked baseline on a privately permuted 07C label table.

Adam Marszałek (2023), WSELOB-2017 V1, DOI 10.17632/3g4mhdp899.1,
CC BY 4.0. This audit permutes labels, refits and compares by frozen keys.
"""
import csv
import json
import random
from shutil import copyfile
from tempfile import TemporaryDirectory
from pathlib import Path

from audit import (BASELINE, PANEL, RUN, VIEWS, compare, digest, load_baseline,
                   numeric, read_csv, require, row_key, unique)


def main():
    source_digest = digest(PANEL / "labels.csv")
    saved_metrics = json.loads((BASELINE / "metrics.json").read_text(encoding="utf-8"))
    _, saved_rows = read_csv(BASELINE / "predictions.csv")
    source = saved_metrics["source"]
    saved = unique(saved_rows, "stored predictions")
    model = load_baseline()
    with TemporaryDirectory(prefix="permutation-", dir=RUN) as name:
        directory = Path(name)
        output = directory / "refit"
        copyfile(PANEL / "features.csv", directory / "features.csv")
        header, labels = read_csv(PANEL / "labels.csv")
        original = [row_key(row) for row in labels]
        random.Random(90210).shuffle(labels)
        moved = sum(a != row_key(b) for a, b in zip(original, labels, strict=True))
        require(moved > 0, "label permutation had no effect")
        label_path = directory / "labels.csv"
        with label_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=header)
            writer.writeheader()
            writer.writerows(labels)
        new_digest = digest(label_path)
        require(new_digest != source_digest, "permuted labels have original file hash")
        manifest = json.loads((PANEL / "manifest.json").read_text(encoding="utf-8"))
        manifest["file_sha256"]["labels.csv"] = new_digest
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        model.score(PANEL, directory / "original_refit")
        model.score(directory, output)
        original_refit_path = directory / "original_refit"
        original_refit = json.loads((original_refit_path / "metrics.json").read_text(encoding="utf-8"))

        permuted_metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        require(permuted_metrics["inputs"]["labels.csv"] == new_digest,
                "rerun did not record permuted labels")
        permuted_metrics["inputs"]["labels.csv"] = source_digest
        metrics_error = compare(original_refit, permuted_metrics, "paired native permutation rerun", atol=0.0)
        saved_score_error = compare(saved_metrics, permuted_metrics, "saved-vs-native scores", atol=1e-7)
        _, generated_rows = read_csv(output / "predictions.csv")
        generated = unique(generated_rows, "permuted predictions")
        require(saved.keys() == generated.keys(), "rerun emitted different keys")
        probability_error, error_key, error_view = max(
            (abs(numeric(saved[key][view]) - numeric(generated[key][view])), key, view)
            for key in saved for view in VIEWS
        )
        require(probability_error <= 1e-7, f"saved-vs-native probability difference: {probability_error}")
        native_original_predictions = digest(original_refit_path / "predictions.csv")
        original_predictions = digest(BASELINE / "predictions.csv")
        permuted_predictions = digest(output / "predictions.csv")
        require(native_original_predictions == permuted_predictions, "permutation changed native prediction bytes")
        result = {
            "source": source, "audit_changes": "Physical key-preserving label row permutation and native refit",
            "labels_moved": moved, "prediction_keys": len(generated),
            "original_label_sha256": source_digest, "permuted_label_sha256": new_digest,
            "saved_predictions_sha256": original_predictions,
            "same_environment_original_predictions_sha256": native_original_predictions,
            "permuted_predictions_sha256": permuted_predictions,
            "max_same_environment_permutation_score_error": metrics_error,
            "max_saved_vs_native_score_error": saved_score_error,
            "max_saved_vs_native_probability_error": probability_error,
            "max_error_example": {
                "key": error_key, "view": error_view, "saved": numeric(saved[error_key][error_view]),
                "native": numeric(generated[error_key][error_view]),
            },
        }
    (RUN / "permutation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Physical label permutation moved", moved, "rows")
    print("Same-environment permutation produced byte-identical predictions and exact scores")
    print("Saved-vs-native score difference", saved_score_error, "probability difference", probability_error)


if __name__ == "__main__":
    main()

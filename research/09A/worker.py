"""Fresh-process instrumentation of the locked Warsaw baseline.

Adam Marszałek (2023), WSELOB-2017 V1, DOI 10.17632/3g4mhdp899.1,
CC BY 4.0. Changes include locked chronological refits and numerical probes.
"""
from hashlib import sha256
from importlib import metadata
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import platform
import struct
import sys
from time import perf_counter
from unittest.mock import patch

from compare import digest

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "private/runs/07C/panel"
SCRIPT = ROOT / "research/options/warsaw_baseline.py"
RUN = ROOT / "private/runs/09A"
LOCK = Path(__file__).with_name("requirements.lock")
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS",
              "OMP_DYNAMIC", "MKL_DYNAMIC", "PYTHONHASHSEED")


def read_lock():
    return dict(line.split("==", 1) for line in LOCK.read_text(encoding="utf-8-sig").splitlines() if line)


def platform_manifest():
    from threadpoolctl import threadpool_info

    lock = read_lock()
    versions = {package: metadata.version(package) for package in lock}
    if versions != lock:
        differences = [p for p in lock if lock[p] != versions[p]]
        raise RuntimeError(f"Package lock mismatch: {differences}")
    pools = []
    for pool in threadpool_info():
        path = Path(pool["filepath"])
        info = {key: value for key, value in pool.items() if key != "filepath"}
        pools.append({**info, "binary": path.name, "sha256": digest(path)})
    return {
        "python": platform.python_version(), "python_build": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "pointer_bits": struct.calcsize("P") * 8,
        "byteorder": sys.byteorder, "cpu_count": os.cpu_count(),
        "packages": versions, "thread_environment": {k: os.getenv(k) for k in THREAD_ENV},
        "loaded_pools": pools,
    }


def validate_platform(record, blas, omp):
    if record["python"] != "3.13.14" or not record["platform"].startswith("Windows-"):
        raise RuntimeError("This reproduction lock expects Windows CPython 3.13.14")
    if record["implementation"] != "CPython" or record["pointer_bits"] != 64 or record["machine"] != "AMD64":
        raise RuntimeError("This reproduction lock expects AMD64 CPython")
    for user_api, expected in (("blas", blas), ("openmp", omp)):
        actual = [p["num_threads"] for p in record["loaded_pools"] if p["user_api"] == user_api]
        if not actual or actual != [expected] * len(actual):
            raise RuntimeError(f"{user_api} thread limit mismatch: {actual}, expected {expected}")


def load_baseline():
    spec = spec_from_file_location("locked_warsaw_baseline_09a", SCRIPT)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def array_record(array):
    import numpy as np

    value = np.asarray(array)
    return {
        "shape": value.shape, "dtype": value.dtype.str,
        "layout": [bool(value.flags.c_contiguous), bool(value.flags.f_contiguous)],
        "sha256": sha256(value.tobytes(order="C")).hexdigest(),
    }


def run(mode, output):
    from threadpoolctl import threadpool_info
    import numpy as np
    from scipy import optimize

    baseline = load_baseline()
    original_read = baseline.pd.read_csv
    original_orient = baseline.orient
    original_minimize = optimize.minimize
    blas = int(os.environ["OPENBLAS_NUM_THREADS"])
    omp = int(os.environ["OMP_NUM_THREADS"])
    environment = platform_manifest()
    validate_platform(environment, blas, omp)
    fitted = []
    stages = {}
    parse_comparison = None

    def read_csv(path, *args, **kwargs):
        nonlocal parse_comparison
        name = Path(path).name
        if mode == "roundtrip" and name == "features.csv":
            reference = original_read(path, *args, **kwargs)
            alternate = original_read(path, *args, **kwargs, float_precision="round_trip")
            float_columns = reference.select_dtypes(include="floating").columns
            a = reference[float_columns].to_numpy(dtype="float64")
            b = alternate[float_columns].to_numpy(dtype="float64")
            differing = (a != b) & np.isfinite(a) & np.isfinite(b)
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                raise ValueError("Round-trip parser changed the missing mask")
            parse_comparison = {
                "float_columns": len(float_columns), "different_finite_values": int(differing.sum()),
                "max_abs": float(np.max(np.abs(a[differing] - b[differing]), initial=0)),
            }
            return alternate
        frame = original_read(path, *args, **kwargs)
        if mode == "permutation" and name in ("features.csv", "labels.csv"):
            seed = 31 if name == "features.csv" else 47
            permuted = frame.sample(frac=1, random_state=seed).reset_index(drop=True)
            keys = list(baseline.KEY)
            stages[f"{name}_moved_rows"] = int((frame[keys] != permuted[keys]).any(axis=1).sum())
            return permuted
        return frame

    def orient(data):
        normalized = original_orient(data)
        stages["oriented_data"] = array_record(normalized.to_numpy(dtype="float64"))
        return normalized

    def minimize(fun, x0, *, args, method, jac, options, **kwargs):
        if method != "L-BFGS-B":
            raise ValueError(f"Expected the locked optimizer, got {method}")
        options = dict(options)
        if mode == "tighter_lbfgs":
            options.update(gtol=1e-8, ftol=1e-15)
        matrix, target, _, l2, solver_threads = args
        pools = {Path(p["filepath"]).name: p["num_threads"] for p in threadpool_info()}
        result = original_minimize(fun, x0, args=args, method=method, jac=jac, options=options, **kwargs)
        fitted.append({
            "train_rows": matrix.shape[0], "columns": matrix.shape[1],
            "matrix": array_record(matrix), "target": array_record(target),
            "initial": array_record(x0), "coefficients_intercept": array_record(result.x),
            "l2": l2, "internal_loss_threads": solver_threads, "runtime_pools": pools,
            "gtol": options["gtol"], "ftol": options["ftol"], "maxiter": options["maxiter"],
            "iterations": int(result.nit), "evaluations": int(result.nfev),
            "gradient_inf_norm": float(np.max(np.abs(result.jac))),
            "objective": float(result.fun), "status": int(result.status), "stop": str(result.message),
        })
        return result

    start = perf_counter()
    with patch.object(baseline.pd, "read_csv", read_csv), patch.object(
        baseline, "orient", orient
    ), patch.object(optimize, "minimize", minimize):
        baseline.score(PANEL, output)
    if len(fitted) != 9 or any(fit["status"] != 0 for fit in fitted):
        raise ValueError("Unexpected optimizer count or failure")
    receipt = {
        "source": json.loads((PANEL / "manifest.json").read_text(encoding="utf-8"))["source"],
        "changes": "Instrumented native chronological refit, keyed output and numerical diagnostics.",
        "case": mode, "environment": environment, "stages": stages, "solver": fitted,
        "parse_comparison": parse_comparison, "wall_seconds": round(perf_counter() - start, 6),
        "outputs_sha256": {name: digest(output / name) for name in ("metrics.json", "predictions.csv")},
    }
    (output / "worker.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    mode, name = sys.argv[1:]
    output = (RUN / name).resolve()
    if not output.is_relative_to(RUN.resolve()) or output == RUN.resolve():
        raise SystemExit("Worker output must be inside private/runs/09A")
    output.mkdir(exist_ok=False)
    run(mode, output)

"""Synthetic-only common imports for 13A. No archive readers."""
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
import os
import sys

for env_name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env_name] = "1"

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "private/runs/13A"
sys.path.insert(0, str(ROOT / "research/12A"))
from fixtures import FixtureDesign, Partition, ROLES
from ladder import (COUNT_FIELDS, EXTRA_FIELDS, Forecast, Key,
                    fitting_block, fit_reference_pair)
from paired_eval import Outcome
from scoring import PRIMARY, score_pair
from draft_models import Features, InterceptCalibrator, STEP_NS
from threadpoolctl import threadpool_info


def isolated_gate():
    """Preserve every original gate check and relocate only the private sandbox."""
    spec = spec_from_file_location("isolated_12d_gate", ROOT / "research/12D/gate.py")
    gate = module_from_spec(spec)
    spec.loader.exec_module(gate)
    gate.BASE = BASE
    return gate


gate = isolated_gate()


def check_pools():
    pools = [(p["internal_api"], p["num_threads"]) for p in threadpool_info()]
    if not pools or any(n != 1 for _, n in pools):
        raise RuntimeError("Expected a single thread per numerical pool")
    return pools


def peak_bytes():
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes as wt

        class Counters(ct.Structure):
            _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD)] + [
                (field, ct.c_size_t) for field in ("peak", "working", "paged", "paged_now",
                                                  "nonpaged", "nonpaged_now", "file", "file_peak")
            ]
        psapi = ct.WinDLL("psapi")
        kernel = ct.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = (wt.HANDLE, ct.POINTER(Counters), wt.DWORD)
        info = Counters()
        info.cb = ct.sizeof(info)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ct.byref(info), info.cb):
            raise OSError("Peak working set unavailable")
        return info.peak
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


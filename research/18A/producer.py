"""Generated Study 5 producer only. No empirical interface."""
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[var]="1"
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research/17B"))
import connect as transfer
from generated import gate, check_pools, peak_bytes
BASE=ROOT/"private/runs/18A"
gate.BASE=BASE
transfer.gate.BASE=BASE
transfer.BASE=BASE

if __name__=="__main__":
    gate.require(gate.NAME.fullmatch(sys.argv[1]),"Bad folder")
    root=gate.checked_dir(BASE)/sys.argv[1]
    root.mkdir()
    transfer.BASE=root
    pin=transfer.save_source()
    print(pin,peak_bytes(),check_pools())

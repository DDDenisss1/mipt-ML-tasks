import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "RecSys" / "01"), str(ROOT / "RecSys" / "02")]

# Avoid oversubscription when testing very small fixtures.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"

from pathlib import Path
import sys
from mesh_smoothing import run_kratos_main


SMOOTHING_DIR = Path(__file__).resolve().parents[1]
for p in (SMOOTHING_DIR, SMOOTHING_DIR / "optimization"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))



if __name__ == "__main__":
    run_kratos_main()

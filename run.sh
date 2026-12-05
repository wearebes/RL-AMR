#!/usr/bin/env bash
set -e

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case_dir="$root/Smoothing/falling_disc"
output="${1:-$root/Smoothing/data/falling(mesh1CA)}"
python_bin="${PYTHON:-python}"
export OMP_NUM_THREADS="${THREADS:-4}"

mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"

run() {
    local name="$1" motion="$2" method="$3" dir="$output/$1"
    mkdir -- "$dir"
    "$python_bin" - "$case_dir" "$motion" "$method" > "$dir/ProjectParameters.json" <<'PY'
import json, sys
from pathlib import Path

case, motion, method = sys.argv[1:]
case = Path(case)
cfg = json.loads((case / "ProjectParameters.json").read_text())
solvers = cfg["solver_settings"]
fluid = solvers["fluid_solver_settings"]
mesh = fluid["model_import_settings"]
mesh["input_filename"] = str(case / mesh["input_filename"])
for solver in (fluid, solvers["structure_solver_settings"]):
    materials = solver["material_import_settings"]
    materials["materials_filename"] = str(case / materials["materials_filename"])
solvers["mesh_solver_settings"]["solver_type"] = motion
cfg["smoothing_settings"].update(method=method, enable_smoothing=method != "none")
print(json.dumps(cfg, indent=4))
PY
    echo "Running $name ($dir/solver.log)"
    (cd -- "$dir" && "$python_bin" -u "$case_dir/MainKratos.py" > solver.log 2>&1)
}

run similarity        structural_similarity none
run laplacian         laplacian             none
run laplacian_smart   laplacian             smart_laplacian
run laplacian_prcg    laplacian             prcg
run laplacian_vasonet laplacian             vasonet

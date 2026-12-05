#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
# Run Turek-Hron FSI2 smoothing suite locally with bash or submit via sbatch.
# Usage:
#   bash Smoothing/FSI2/run_suite.sh [end_time=20] [output_root=Smoothing/data/FSI2_20s]
set -euo pipefail

threads="${SLURM_CPUS_PER_TASK:-${OMP_NUM_THREADS:-1}}"
conda_env="${CONDA_ENV:-fsi}"
conda_exe="${CONDA_EXE:-conda}"
end_time="${1:-20}"
case_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$case_dir/../.." && pwd)"
output_root="${2:-$repo_root/Smoothing/data/FSI2_20s}"

export OMP_NUM_THREADS="$threads"
export OMP_DYNAMIC=FALSE
export VECLIB_MAXIMUM_THREADS="$threads"
export OPENBLAS_NUM_THREADS="$threads"
export MKL_NUM_THREADS="$threads"

if [[ -n "${PYTHON:-}" ]]; then
    python_cmd=("$PYTHON")
elif [[ -x "/opt/anaconda3/envs/$conda_env/bin/python" ]]; then
    python_cmd=("/opt/anaconda3/envs/$conda_env/bin/python")
else
    python_cmd=("$conda_exe" run --no-capture-output -n "$conda_env" python)
fi

names=(similarity laplacian laplacian_smart laplacian_prcg laplacian_vasonet)
motions=(structural_similarity laplacian laplacian laplacian laplacian)
methods=(none none smart_laplacian prcg vasonet)

failed=0
for i in "${!names[@]}"; do
    name="${names[$i]}"
    motion="${motions[$i]}"
    method="${methods[$i]}"
    run_dir="$output_root/$name"
    mkdir -p "$run_dir"
    prep_rc=0
    "${python_cmd[@]}" - "$case_dir" "$run_dir" "$motion" "$method" "$end_time" <<'PY' || prep_rc=$?
import csv, json, sys
from pathlib import Path

case_dir, run_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
motion, method, end_time = sys.argv[3], sys.argv[4], float(sys.argv[5])

cfg = json.loads((case_dir / "ProjectParameters.json").read_text())
cfg["problem_data"]["end_time"] = end_time
cfg["solver_settings"]["mesh_solver_settings"]["solver_type"] = motion
for s_key in ("structure_solver_settings", "fluid_solver_settings"):
    s = cfg["solver_settings"][s_key]
    s["model_import_settings"]["input_filename"] = str(case_dir / s["model_import_settings"]["input_filename"])
    s["material_import_settings"]["materials_filename"] = str(case_dir / s["material_import_settings"]["materials_filename"])
cfg["smoothing_settings"]["enable_smoothing"] = (method != "none")
cfg["smoothing_settings"]["method"] = method

out_json = run_dir / "ProjectParameters.json"
sm_csv = run_dir / "mesh_smoothing.csv"
if sm_csv.is_file():
    completed_ok = False
    with sm_csv.open("r") as f:
        for row in csv.DictReader(f):
            if row.get("record_type") == "summary" and row.get("completed") == "True":
                completed_ok = True
    same_cfg = out_json.is_file() and json.loads(out_json.read_text()) == cfg
    if completed_ok and same_cfg:
        sys.exit(10)
    sys.stderr.write(f"Existing incomplete or mismatched output in {run_dir}; clean directory or choose new output_root.\n")
    sys.exit(2)

out_json.write_text(json.dumps(cfg, indent=4) + "\n")
PY
    if [[ "$prep_rc" -eq 10 ]]; then
        echo "[SKIP]   FSI2/$name (completed with matching config)"
        continue
    elif [[ "$prep_rc" -ne 0 ]]; then
        failed=1
        continue
    fi
    echo "[START]  FSI2/$name (motion=$motion method=$method end_time=$end_time)"
    if (cd "$run_dir" && "${python_cmd[@]}" -u "$case_dir/MainKratos.py" > solver.log 2>&1); then
        echo "[DONE]   FSI2/$name"
    else
        echo "[FAILED] FSI2/$name (see $run_dir/solver.log)" >&2
        failed=1
    fi
done
exit "$failed"

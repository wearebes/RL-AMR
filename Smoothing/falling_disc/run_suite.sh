#!/usr/bin/env bash
# Run Glowinski (2001) Sec. 8.3 single falling disc benchmark suite via MainKratos.py.
# Usage:
#   bash Smoothing/falling_disc/run_suite.sh
#   MAX_JOBS=4 bash Smoothing/falling_disc/run_suite.sh
#   SETTINGS="rho1250_nu01" MESHES="mesh1" END_TIME=0.05 bash Smoothing/falling_disc/run_suite.sh
set -euo pipefail

case_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$case_dir/../.." && pwd)"
output_root="${OUTPUT_ROOT:-$repo_root/Smoothing/data/falling_disc}"
python_bin="${PYTHON:-/opt/anaconda3/envs/fsi/bin/python}"
threads="${THREADS:-1}"
max_jobs="${MAX_JOBS:-1}"
end_time_override="${END_TIME:-}"

export OMP_NUM_THREADS="$threads"
export OMP_DYNAMIC=FALSE
export VECLIB_MAXIMUM_THREADS="$threads"
export OPENBLAS_NUM_THREADS="$threads"
export MKL_NUM_THREADS="$threads"

read -r -a settings <<< "${SETTINGS:-rho1250_nu01 rho1500_nu001}"
read -r -a meshes <<< "${MESHES:-mesh1 mesh2 mesh3}"

names=(similarity laplacian laplacian_smart laplacian_prcg laplacian_vasonet)
motions=(structural_similarity laplacian laplacian laplacian laplacian)
methods=(none none smart_laplacian prcg vasonet)

running=0
pids=()
labels=()
failed=0

wait_one() {
    local pid="${pids[0]}"
    local lbl="${labels[0]}"
    if ! wait "$pid"; then
        echo "[FAILED] $lbl" >&2
        failed=1
    else
        echo "[DONE]   $lbl"
    fi
    pids=("${pids[@]:1}")
    labels=("${labels[@]:1}")
    running=$((running - 1))
}

for m in "${meshes[@]}"; do
    for s in "${settings[@]}"; do
        for i in "${!names[@]}"; do
            name="${names[$i]}"
            motion="${motions[$i]}"
            method="${methods[$i]}"
            run_dir="$output_root/${s}_${m}/${name}"
            lbl="falling_disc/${s}_${m}/${name}"
            mkdir -p "$run_dir"
            prep_rc=0
            "$python_bin" - "$case_dir" "$run_dir" "$s" "$m" "$motion" "$method" "$end_time_override" <<'PY' || prep_rc=$?
import csv, json, sys
from pathlib import Path

case_dir, run_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
setting, mesh, motion, method, t_override = sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7]

cfg = json.loads((case_dir / "ProjectParameters.json").read_text())
f_mat = json.loads((case_dir / "FluidMaterials.json").read_text())
s_mat = json.loads((case_dir / "StructuralMaterials.json").read_text())

regimes = {
    "rho1250_nu01": (1250.0, 0.01, 0.80, 100.0),
    "rho1500_nu001": (1500.0, 0.001, 0.40, 300.0),
}
mesh_dt = {"mesh1": 0.001, "mesh2": 0.00075, "mesh3": 0.0005}
rho_s, nu, t_end, grad_u = regimes[setting]

s_mat["properties"][0]["Material"]["Variables"]["DENSITY"] = rho_s
f_mat["properties"][0]["Material"]["Variables"]["DYNAMIC_VISCOSITY"] = nu

cfg["problem_data"]["end_time"] = float(t_override) if t_override else t_end
cfg["solver_settings"]["fluid_solver_settings"]["model_import_settings"]["input_filename"] = str(case_dir / f"falling_disc_{mesh}")
cfg["solver_settings"]["fluid_solver_settings"]["material_import_settings"]["materials_filename"] = str(run_dir / "FluidMaterials.json")
cfg["solver_settings"]["structure_solver_settings"]["material_import_settings"]["materials_filename"] = str(run_dir / "StructuralMaterials.json")
cfg["solver_settings"]["fluid_solver_settings"]["time_stepping"]["time_step"] = mesh_dt[mesh]
cfg["solver_settings"]["mesh_solver_settings"]["solver_type"] = motion
cfg["solver_settings"]["remeshing_settings"]["grad_u_hmin"] = grad_u
cfg["smoothing_settings"]["enable_smoothing"] = (method != "none")
cfg["smoothing_settings"]["method"] = method

out_json = run_dir / "ProjectParameters.json"
out_fmat = run_dir / "FluidMaterials.json"
out_smat = run_dir / "StructuralMaterials.json"
sm_csv = run_dir / "mesh_smoothing.csv"
rm_csv = run_dir / "remeshing.csv"

if any(p.is_file() for p in (sm_csv, rm_csv, run_dir / "trajectory.csv")):
    completed_ok = False
    if sm_csv.is_file() and rm_csv.is_file():
        with sm_csv.open("r") as f:
            sm_ok = any(r.get("record_type") == "summary" and r.get("completed") == "True" for r in csv.DictReader(f))
        with rm_csv.open("r") as f:
            rm_ok = any(r.get("record_type") == "summary" for r in csv.DictReader(f))
        completed_ok = sm_ok and rm_ok
    same_cfg = (
        out_json.is_file() and json.loads(out_json.read_text()) == cfg
        and out_fmat.is_file() and json.loads(out_fmat.read_text()) == f_mat
        and out_smat.is_file() and json.loads(out_smat.read_text()) == s_mat
    )
    if completed_ok and same_cfg:
        sys.exit(10)
    sys.stderr.write(f"Existing incomplete or mismatched output in {run_dir}; clean directory or choose new OUTPUT_ROOT.\n")
    sys.exit(2)

out_fmat.write_text(json.dumps(f_mat, indent=4) + "\n")
out_smat.write_text(json.dumps(s_mat, indent=4) + "\n")
out_json.write_text(json.dumps(cfg, indent=4) + "\n")
PY
            if [[ "$prep_rc" -eq 10 ]]; then
                echo "[SKIP]   $lbl (completed with matching config)"
                continue
            elif [[ "$prep_rc" -ne 0 ]]; then
                failed=1
                continue
            fi
            echo "[START]  $lbl (motion=$motion method=$method threads=$threads)"
            (cd "$run_dir" && "$python_bin" -u "$case_dir/MainKratos.py" > solver.log 2>&1) &
            pids+=($!)
            labels+=("$lbl")
            running=$((running + 1))
            if (( running >= max_jobs )); then
                wait_one
            fi
        done
    done
done

while (( running > 0 )); do
    wait_one
done
exit "$failed"

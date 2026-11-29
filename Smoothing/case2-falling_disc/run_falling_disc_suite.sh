#!/usr/bin/env bash
# Run the full 2 x 3 x 4 = 24 Glowinski (2001) Sec. 8.3 single falling disc benchmark suite.
#
# Usage:
#   bash Smoothing/case2-falling_disc/run_falling_disc_suite.sh                          # 24 cases sequentially (1 thread each, fair timing)
#   MAX_JOBS=4 bash Smoothing/case2-falling_disc/run_falling_disc_suite.sh               # 4 cases in parallel (1 thread each)
#   THREADS=4 MAX_JOBS=1 bash Smoothing/case2-falling_disc/run_falling_disc_suite.sh     # OpenMP threads per case
#   SETTINGS="rho1500_nu001" MESHES="mesh1" bash Smoothing/case2-falling_disc/run_falling_disc_suite.sh
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
case_script="$repo_root/Smoothing/case2-falling_disc/run_falling_disc.py"
output_root="${OUTPUT_ROOT:-$repo_root/Smoothing/data/case2_falling_disc}"
python_bin="${PYTHON:-/opt/anaconda3/envs/fsi/bin/python}"
threads="${THREADS:-1}"
max_jobs="${MAX_JOBS:-1}"

read -r -a settings <<< "${SETTINGS:-rho1250_nu01 rho1500_nu001}"
read -r -a meshes <<< "${MESHES:-mesh1 mesh2 mesh3}"

names=(similarity laplacian laplacian_prcg laplacian_vasonet)
motions=(structural_similarity laplacian laplacian laplacian)
methods=(o o prcg vasonet)

echo "Falling Disc 24-case suite | python=$python_bin | threads/job=$threads | max_jobs=$max_jobs | out=$output_root"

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
            lbl="${s}_${m}/${name}"
            if [[ -f "$run_dir/remeshing.csv" ]] && grep -q '^summary,' "$run_dir/remeshing.csv"; then
                echo "[SKIP]   $lbl (already completed)"
                continue
            fi
            mkdir -p "$run_dir"
            echo "[START]  $lbl (motion=$motion method=$method threads=$threads)"
            "$python_bin" -u "$case_script" \
                --setting "$s" --mesh "$m" \
                --mesh-motion "$motion" --method "$method" \
                --threads "$threads" --output "$run_dir" \
                > "$run_dir/solver.log" 2>&1 &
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

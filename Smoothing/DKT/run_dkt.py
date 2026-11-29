"""DKT (Glowinski et al. 2001 Sec. 8.4.2-8.4.3 two circular disks) experiment runner."""
import argparse
import json
import os
from pathlib import Path
import sys

CASE_DIR = Path(__file__).resolve().parent
SMOOTHING_DIR = CASE_DIR.parent
for path in (CASE_DIR, SMOOTHING_DIR, SMOOTHING_DIR / "optimization"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

SETTING_PRESETS = {
    "rho1500": dict(density=1500.0, end_time=0.30, grad_u_hmin=300.0),
    "rho1250": dict(density=1250.0, end_time=0.40, grad_u_hmin=200.0),
}

MESH_PRESETS = {
    "mesh1": dict(h_min=5.208e-05, h_max=0.00050, curvature_segments_N_kappa=152),
    "mesh2": dict(h_min=3.906e-05, h_max=0.000375, curvature_segments_N_kappa=200),
    "mesh3": dict(h_min=2.604e-05, h_max=0.00025, curvature_segments_N_kappa=304),
}


def _resolve_library_path(raw_path: str) -> str:
    path = (CASE_DIR / raw_path).resolve()
    if not path.exists() and path.suffix == ".so":
        dylib = path.with_suffix(".dylib")
        if dylib.exists():
            return str(dylib)
    return str(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Glowinski (2001) Sec. 8.4.2-8.4.3 2D DKT benchmark.")
    parser.add_argument("--setting", choices=list(SETTING_PRESETS), default="rho1500", help="Density setting: rho1500 (Setting 1) or rho1250 (Setting 2)")
    parser.add_argument("--mesh", choices=list(MESH_PRESETS), default="mesh1", help="Mesh preset: mesh1 (1/192 cm), mesh2 (1/256 cm), or mesh3 (1/384 cm)")
    parser.add_argument("--method", choices=["o", "prcg", "smart_laplacian", "vasonet"], default="o")
    parser.add_argument("--mesh-motion", choices=["structural_similarity", "laplacian"], default="laplacian")
    parser.add_argument("--h-max", type=float, help="Override preset h_max")
    parser.add_argument("--particle-range-ratio", type=float, help="Override repulsion particle_range_ratio")
    parser.add_argument("--particle-range-h", type=float, help="Set repulsion range to N * h_min (overrides particle_range_ratio)")
    parser.add_argument("--particle-eps", type=float, help="Override repulsion particle_stiffness_eps")
    parser.add_argument("--perturb-x", type=float, help="Apply +/- lateral perturbation (in meters) to Disc_1 / Disc_2 initial x")
    parser.add_argument("--end-time", type=float, help="Override preset end_time")
    parser.add_argument("--dt", type=float, help="Override time_step")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "1")), help="OpenMP threads per process (default: 1)")
    parser.add_argument("--quality-only", action="store_true", help="Disable size-field remesh trigger (remesh only on quality/inversion)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ.setdefault("OMP_DYNAMIC", "FALSE")
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    from dkt_analysis import DKTAnalysis

    parameters = json.loads((CASE_DIR / "ProjectParameters.json").read_text())
    remesh_parameters = json.loads((CASE_DIR / "RemeshingParameters.json").read_text())
    smoothing_settings = json.loads((CASE_DIR / "mesh_smoothing_settings.json").read_text())

    # Apply physical setting preset
    sp = SETTING_PRESETS[args.setting]
    for disc in parameters["problem_data"]["discs"]:
        disc["density"] = sp["density"]
    parameters["problem_data"]["end_time"] = sp["end_time"]
    remesh_parameters["size_field"]["grad_u_hmin"] = sp["grad_u_hmin"]

    # Apply mesh preset
    mp = MESH_PRESETS[args.mesh]
    remesh_parameters["size_field"].update(mp)
    if args.h_max is not None:
        remesh_parameters["size_field"]["h_max"] = args.h_max
    if args.particle_range_ratio is not None:
        parameters["problem_data"]["repulsion"]["particle_range_ratio"] = args.particle_range_ratio
    if args.particle_range_h is not None:
        r_ref = 0.5 * sum(d["radius"] for d in parameters["problem_data"]["discs"])
        parameters["problem_data"]["repulsion"]["particle_range_ratio"] = (args.particle_range_h * mp["h_min"]) / r_ref
    if args.particle_eps is not None:
        parameters["problem_data"]["repulsion"]["particle_stiffness_eps"] = args.particle_eps
    if args.perturb_x is not None:
        discs = parameters["problem_data"]["discs"]
        discs[0]["initial_center"][0] += args.perturb_x
        discs[1]["initial_center"][0] -= args.perturb_x

    # Apply smoothing & solver flags
    smoothing_settings["library_path"] = _resolve_library_path(smoothing_settings["library_path"])
    smoothing_settings["model_path"] = str((CASE_DIR / smoothing_settings["model_path"]).resolve())
    smoothing_settings["enable_smoothing"] = args.method != "o"
    smoothing_settings["method"] = "prcg" if args.method == "o" else args.method

    if args.quality_only:
        remesh_parameters["quality_only"] = True

    parameters["solver_settings"]["fluid_ale_solver_settings"]["mesh_motion_solver_settings"]["solver_type"] = args.mesh_motion
    if args.dt is not None:
        parameters["problem_data"]["time_step"] = args.dt
    if args.end_time is not None:
        if args.end_time <= parameters["problem_data"]["start_time"]:
            parser.error("--end-time must be greater than start_time")
        parameters["problem_data"]["end_time"] = args.end_time

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(out_dir)
    Path("run_settings.json").write_text(
        json.dumps(
            dict(
                setting=args.setting,
                mesh=args.mesh,
                mesh_motion=args.mesh_motion,
                smoothing=args.method,
                threads=args.threads,
                parameters=parameters,
                remesh_parameters=remesh_parameters,
                smoothing_settings=smoothing_settings,
            ),
            indent=4,
        )
        + "\n"
    )

    simulation = DKTAnalysis(CASE_DIR, parameters, remesh_parameters, smoothing_settings)
    simulation.Run()

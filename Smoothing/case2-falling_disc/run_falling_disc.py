"""Case 2 (Falling Disc, Glowinski et al. 2001 Sec. 8.3) experiment runner."""
import argparse
import json
import os
from pathlib import Path
import sys

CASE_DIR = Path(__file__).resolve().parent
for path in (CASE_DIR, CASE_DIR.parent, CASE_DIR.parent / "optimization"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

SETTING_PRESETS = {
    "rho1250_nu01": dict(density=1250.0, dynamic_viscosity=0.01, end_time=0.80, grad_u_hmin=100.0),
    "rho1500_nu001": dict(density=1500.0, dynamic_viscosity=0.001, end_time=0.40, grad_u_hmin=300.0),
}

MESH_PRESETS = {
    "default": dict(h_min=7.8125e-05, h_max=0.0014, curvature_segments_N_kappa=32, gradation_value=1.3, dt=0.001),
    "mesh1": dict(h_min=5.208e-05, h_max=0.00050, curvature_segments_N_kappa=152, gradation_value=1.25, dt=0.001),
    "mesh2": dict(h_min=3.906e-05, h_max=0.000375, curvature_segments_N_kappa=200, gradation_value=1.25, dt=0.00075),
    "mesh3": dict(h_min=2.604e-05, h_max=0.00025, curvature_segments_N_kappa=304, gradation_value=1.25, dt=0.0005),
}


def _resolve_library_path(raw_path: str) -> str:
    path = (CASE_DIR / raw_path).resolve()
    if not path.exists() and path.suffix == ".so":
        dylib = path.with_suffix(".dylib")
        if dylib.exists():
            return str(dylib)
    return str(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Glowinski (2001) Sec. 8.3 single falling disc benchmark.")
    parser.add_argument("--setting", choices=list(SETTING_PRESETS), default="rho1250_nu01", help="Physical regime: rho1250_nu01 (Case A) or rho1500_nu001 (Case B)")
    parser.add_argument("--mesh", choices=list(MESH_PRESETS), default="default", help="Mesh preset: default, mesh1 (1/192 cm), mesh2 (1/256 cm), or mesh3 (1/384 cm)")
    parser.add_argument("--method", choices=["o", "prcg", "smart_laplacian", "vasonet"], default="o")
    parser.add_argument("--mesh-motion", choices=["structural_similarity", "laplacian"], default="structural_similarity")
    parser.add_argument("--h-max", type=float, help="Override preset h_max")
    parser.add_argument("--gamma-max", type=float, help="Override remesh_triggers.radius_ratio_max")
    parser.add_argument("--dt", type=float, help="Override preset time_step")
    parser.add_argument("--end-time", type=float, help="Override preset end_time")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "1")), help="OpenMP threads per process (default: 1)")
    parser.add_argument("--quality-only", action="store_true", help="Disable size-field remesh trigger (default: size + quality dual trigger)")
    parser.add_argument("--max-selected-vertices", type=int, default=None, help="Override smoothing vertex budget (e.g. 1000000 for unlimited)")
    parser.add_argument("--outer-iteration-limit", type=int, default=None, help="Override smoothing outer iteration limit")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ.setdefault("OMP_DYNAMIC", "FALSE")
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    from operations import FallingDiscAnalysis

    parameters = json.loads((CASE_DIR / "ProjectParameters.json").read_text())
    remesh_parameters = json.loads((CASE_DIR / "RemeshingParameters.json").read_text())
    smoothing_settings = json.loads((CASE_DIR / "mesh_smoothing_settings.json").read_text())
    materials = json.loads((CASE_DIR / "FluidMaterials.json").read_text())

    # Apply physical regime preset
    sp = SETTING_PRESETS[args.setting]
    parameters["problem_data"]["disc"]["density"] = sp["density"]
    parameters["problem_data"]["end_time"] = sp["end_time"]
    if args.mesh != "default" or args.setting != "rho1250_nu01":
        remesh_parameters["size_field"]["grad_u_hmin"] = sp["grad_u_hmin"]
    materials["properties"][0]["Material"]["Variables"]["DYNAMIC_VISCOSITY"] = sp["dynamic_viscosity"]

    # Apply mesh & time-step preset
    mp = dict(MESH_PRESETS[args.mesh])
    preset_dt = mp.pop("dt")
    remesh_parameters["size_field"].update(mp)
    if args.h_max is not None:
        remesh_parameters["size_field"]["h_max"] = args.h_max
    if args.gamma_max is not None:
        remesh_parameters["remesh_triggers"]["radius_ratio_max"] = args.gamma_max
    parameters["problem_data"]["time_step"] = args.dt if args.dt is not None else preset_dt

    # Apply smoothing & remesh flags (default: size + quality dual trigger)
    smoothing_settings["library_path"] = _resolve_library_path(smoothing_settings["library_path"])
    smoothing_settings["model_path"] = str((CASE_DIR / smoothing_settings["model_path"]).resolve())
    smoothing_settings["enable_smoothing"] = args.method != "o"
    smoothing_settings["method"] = "prcg" if args.method == "o" else args.method
    if args.max_selected_vertices is not None:
        smoothing_settings["max_selected_vertices"] = args.max_selected_vertices
    if args.outer_iteration_limit is not None:
        smoothing_settings["outer_iteration_limit"] = args.outer_iteration_limit
    elif args.method == "vasonet":
        smoothing_settings["outer_iteration_limit"] = 10
    if args.quality_only:
        remesh_parameters["quality_only"] = True

    parameters["solver_settings"]["fluid_ale_solver_settings"]["mesh_motion_solver_settings"]["solver_type"] = args.mesh_motion
    if args.end_time is not None:
        if args.end_time <= parameters["problem_data"]["start_time"]:
            parser.error("--end-time must be greater than start_time")
        parameters["problem_data"]["end_time"] = args.end_time

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(out_dir)

    mat_out = out_dir / "FluidMaterials.json"
    mat_out.write_text(json.dumps(materials, indent=4) + "\n")
    parameters["solver_settings"]["fluid_ale_solver_settings"]["fluid_solver_settings"]["material_import_settings"]["materials_filename"] = str(mat_out)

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

    simulation = FallingDiscAnalysis(CASE_DIR, parameters, remesh_parameters, smoothing_settings)
    simulation.Run()

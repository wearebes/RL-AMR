"""Unified Kratos mesh smoothing & quality bridge: Mesquite (PR-CG, Smart Laplacian) and C++ VASONet."""
import csv
import ctypes as ct
import importlib
import json
from pathlib import Path
import sys
import time
import weakref

import numpy as np
import KratosMultiphysics as K

OPT_DIR = Path(__file__).resolve().parent
SMOOTHING_DIR = OPT_DIR.parent

DEFAULT_SETTINGS = {
    "enable_smoothing": False,
    "method": "none",
    "quality_threshold": 0.5,
    "max_selected_vertices": 100,
    "inner_iteration_limit": 10,
    "outer_iteration_limit": 1,
    "regularization_delta": 2.5e-05,
    "softmin_alpha": 50.0,
    "library_path": str(OPT_DIR / "build-mesquite" / "libmesquite_smoothing.so"),
    "model_path": str(SMOOTHING_DIR / "data" / "model" / "MLP_tri.bin"),
}


class NativeResult(ct.Structure):
    _fields_ = [(name, ct.c_int32) for name in ("status", "called", "selected", "moved")] + [
        ("seconds", ct.c_double)
    ]


def _resolve_asset(raw_path: str, swap_shared_ext: bool = False) -> Path:
    raw = Path(raw_path)
    candidates = [raw] if raw.is_absolute() else [
        Path.cwd() / raw,
        SMOOTHING_DIR / raw,
        (SMOOTHING_DIR / "FSI2" / raw),
        OPT_DIR / raw.name,
    ]
    for base in candidates:
        p = base.resolve()
        if p.exists():
            return p
        if swap_shared_ext:
            alt = p.with_suffix(".dylib" if p.suffix == ".so" else ".so")
            if alt.exists():
                return alt
    resolved = candidates[0].resolve()
    if swap_shared_ext and not resolved.exists():
        alt = resolved.with_suffix(".dylib" if resolved.suffix == ".so" else ".so")
        if alt.exists():
            return alt
    return resolved


class MesquiteLibrary:
    """Single authoritative C++ geometry/quality & Mesquite solver bridge across all benchmarks."""

    _cache = {}

    def __new__(cls, path=None):
        raw = str(path or DEFAULT_SETTINGS["library_path"])
        resolved = str(_resolve_asset(raw, swap_shared_ext=True))
        inst = cls._cache.get(resolved)
        if inst is not None:
            return inst
        inst = super().__new__(cls)
        inst._init_lib(resolved)
        cls._cache[resolved] = inst
        return inst

    def _init_lib(self, resolved: str):
        self.library = ct.CDLL(resolved)
        self.library.mesquite_smoothing_abi.restype = ct.c_int
        if self.library.mesquite_smoothing_abi() != 7:
            raise RuntimeError("Incompatible Mesquite bridge ABI: expected ABI 7, rebuild libmesquite_smoothing")
        self.library.mesquite_smoothing_version.restype = ct.c_char_p
        self.version = self.library.mesquite_smoothing_version().decode()
        if "2.3.0" not in self.version:
            raise RuntimeError(f"Expected Mesquite 2.3.0, got {self.version}")
        array = np.ctypeslib.ndpointer
        self.run = self.library.mesquite_smooth
        self.run.argtypes = [
            ct.c_int64, array(np.float64, ndim=2, flags="C_CONTIGUOUS"),
            ct.c_int64, array(np.int64, ndim=2, flags="C_CONTIGUOUS"),
            array(np.int32, ndim=1, flags="C_CONTIGUOUS"), ct.c_int32, ct.c_double, ct.c_int64,
            ct.c_int32, ct.c_int32, ct.c_double, ct.c_double,
            ct.POINTER(NativeResult), ct.POINTER(ct.c_char), ct.c_uint64,
        ]
        self.run.restype = ct.c_int
        self.measure_run = self.library.mesquite_measure
        self.measure_run.argtypes = [
            ct.c_int64, array(np.float64, ndim=2, flags="C_CONTIGUOUS"),
            ct.c_int64, array(np.int64, ndim=2, flags="C_CONTIGUOUS"),
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_char), ct.c_uint64,
        ]
        self.measure_run.restype = ct.c_int

    def measure(self, coordinates: np.ndarray, triangles: np.ndarray, allow_inverted: bool = False, with_gamma: bool = False):
        """Single-pass C++ evaluation of (mean_q, min_q, min_J[, max_gamma])."""
        coords = np.ascontiguousarray(coordinates, dtype=np.float64)
        tris = np.ascontiguousarray(triangles, dtype=np.int64)
        mean, minimum, min_j, max_gamma = ct.c_double(), ct.c_double(), ct.c_double(), ct.c_double()
        message = ct.create_string_buffer(4096)
        status = self.measure_run(
            len(coords), coords, len(tris), tris,
            None, ct.byref(mean), ct.byref(minimum), ct.byref(min_j),
            ct.byref(max_gamma) if with_gamma else None,
            message, len(message),
        )
        if status == 0:
            res = (mean.value, minimum.value, min_j.value)
            return (*res, max_gamma.value) if with_gamma else res
        if status == 5 and allow_inverted:
            res = (0.0, 0.0, min_j.value)
            return (*res, float("inf")) if with_gamma else res
        raise RuntimeError(message.value.decode("utf8", errors="replace"))

    def min_jacobian(self, coordinates: np.ndarray, triangles: np.ndarray) -> float:
        """Fast C++ signed Jacobian (2*area) minimum without constructing QualityAssessor."""
        coords = np.ascontiguousarray(coordinates, dtype=np.float64)
        tris = np.ascontiguousarray(triangles, dtype=np.int64)
        min_j = ct.c_double()
        message = ct.create_string_buffer(4096)
        status = self.measure_run(
            len(coords), coords, len(tris), tris,
            None, None, None, ct.byref(min_j), None, message, len(message),
        )
        if status in (0, 5):
            return min_j.value
        raise RuntimeError(message.value.decode("utf8", errors="replace"))

    def jacobian_and_gamma(self, coordinates: np.ndarray, triangles: np.ndarray) -> tuple[float, float]:
        """Fast C++ (min_J, max_radius_ratio) scan for remeshing triggers."""
        coords = np.ascontiguousarray(coordinates, dtype=np.float64)
        tris = np.ascontiguousarray(triangles, dtype=np.int64)
        min_j, max_gamma = ct.c_double(), ct.c_double()
        message = ct.create_string_buffer(4096)
        status = self.measure_run(
            len(coords), coords, len(tris), tris,
            None, None, None, ct.byref(min_j), ct.byref(max_gamma), message, len(message),
        )
        if status in (0, 5):
            return min_j.value, max_gamma.value
        raise RuntimeError(message.value.decode("utf8", errors="replace"))

    def smooth(self, coordinates, triangles, fixed, settings):
        method = settings["method"]
        if method == "prcg":
            method_id = 0
        elif method == "smart_laplacian":
            method_id = 1
        else:
            raise ValueError(f"MesquiteLibrary does not support method: {method}")
        result = NativeResult()
        message = ct.create_string_buffer(4096)
        self.run(
            len(coordinates), coordinates, len(triangles), triangles, fixed,
            method_id, settings["quality_threshold"], settings["max_selected_vertices"],
            settings["inner_iteration_limit"], settings["outer_iteration_limit"],
            settings["regularization_delta"], settings["softmin_alpha"],
            ct.byref(result), message, len(message),
        )
        return result, message.value.decode("utf8", errors="replace")


class VasonetOptimizer:
    _libs = {}

    @classmethod
    def _load_lib(cls, lib_path: Path):
        key = str(lib_path)
        lib = cls._libs.get(key)
        if lib is not None:
            return lib
        lib = ct.CDLL(key)
        array = np.ctypeslib.ndpointer
        lib.vasonet_smoothing_abi.restype = ct.c_int
        if lib.vasonet_smoothing_abi() != 2:
            raise RuntimeError("Incompatible VASONet C++ bridge ABI: expected ABI 2, rebuild libvasonet_smoothing")
        lib.vasonet_create.argtypes = [
            ct.c_char_p, ct.c_int64, ct.c_int64,
            array(np.int64, ndim=2, flags="C_CONTIGUOUS"),
            ct.POINTER(ct.c_char), ct.c_uint64,
        ]
        lib.vasonet_create.restype = ct.c_void_p
        lib.vasonet_destroy.argtypes = [ct.c_void_p]
        lib.vasonet_destroy.restype = None
        lib.vasonet_smooth.argtypes = [
            ct.c_void_p,
            ct.c_int64, array(np.float64, ndim=2, flags="C_CONTIGUOUS"),
            ct.c_int64, array(np.int64, ndim=2, flags="C_CONTIGUOUS"),
            array(np.int32, ndim=1, flags="C_CONTIGUOUS"),
            ct.c_double, ct.c_int64, ct.c_int32,
            ct.POINTER(NativeResult), ct.POINTER(ct.c_char), ct.c_uint64,
        ]
        lib.vasonet_smooth.restype = ct.c_int
        cls._libs[key] = lib
        return lib

    def __init__(self, settings: dict, triangles: np.ndarray, vertex_count: int):
        msq_lib = _resolve_asset(settings["library_path"], swap_shared_ext=True)
        raw_vaso = settings.get("vasonet_library_path") or str(msq_lib.with_name("libvasonet_smoothing" + msq_lib.suffix))
        lib_path = _resolve_asset(raw_vaso, swap_shared_ext=True)
        bin_path = _resolve_asset(str(Path(settings["model_path"]).with_suffix(".bin")))
        if not lib_path.is_file():
            raise FileNotFoundError(f"VASONet native library not found: {lib_path}")
        if not bin_path.is_file():
            raise FileNotFoundError(f"VASONet binary weights not found: {bin_path} (run export_vasonet.py)")
        self._lib = self._load_lib(lib_path)
        message = ct.create_string_buffer(4096)
        tri_c = np.ascontiguousarray(triangles, dtype=np.int64)
        self._handle = self._lib.vasonet_create(
            str(bin_path).encode("utf8"), vertex_count, len(tri_c), tri_c, message, len(message)
        )
        if not self._handle:
            raise RuntimeError(message.value.decode("utf8", errors="replace") or "vasonet_create failed")

    def __del__(self):
        handle = getattr(self, "_handle", None)
        if handle and getattr(self, "_lib", None) is not None:
            self._lib.vasonet_destroy(handle)
            self._handle = None

    def smooth(self, coordinates, triangles, fixed, settings):
        result = NativeResult()
        message = ct.create_string_buffer(4096)
        self._lib.vasonet_smooth(
            self._handle,
            len(coordinates), coordinates,
            len(triangles), triangles,
            fixed,
            settings["quality_threshold"],
            settings["max_selected_vertices"],
            settings["outer_iteration_limit"],
            ct.byref(result), message, len(message),
        )
        return result, message.value.decode("utf8", errors="replace")


def normalize_smoothing_settings(raw) -> dict:
    if isinstance(raw, K.Parameters):
        user_cfg = json.loads(raw.WriteJsonString())
    elif raw is None:
        user_cfg = {}
    else:
        user_cfg = dict(raw)
    cfg = dict(DEFAULT_SETTINGS)
    cfg.update(user_cfg)
    method = str(cfg.get("method", "none")).lower()
    if method in ("o", "none", "off", ""):
        cfg["method"] = "none"
        cfg["enable_smoothing"] = False
    elif method in ("prcg", "smart_laplacian", "vasonet"):
        cfg["method"] = method
        if "enable_smoothing" not in user_cfg:
            cfg["enable_smoothing"] = True
    else:
        raise ValueError(f"Unknown smoothing method: {cfg.get('method')}")
    return cfg


class MeshSmoothing:
    """Single Kratos MoveMesh smoothing hook with unified C++ Mesquite quality assessment."""

    def __init__(self, mesh_solver, settings=None, output_dir=".", triangles: np.ndarray | None = None):
        self._init_with_triangles(mesh_solver, settings, output_dir, triangles)

    def _init_with_triangles(self, mesh_solver, settings=None, output_dir=".", triangles: np.ndarray | None = None):
        self.settings = normalize_smoothing_settings(settings)
        if not 0.0 <= self.settings["quality_threshold"] <= 1.0:
            raise ValueError("quality_threshold must be between 0 and 1")
        for name in ("max_selected_vertices", "inner_iteration_limit", "outer_iteration_limit"):
            value = int(self.settings[name])
            self.settings[name] = value
            if value < (0 if name == "max_selected_vertices" else 1):
                raise ValueError(f"Invalid {name}: {value}")

        self.vu = K.VariableUtils()
        # Always load MesquiteLibrary so all cases & methods share identical C++ quality/Jacobian checks.
        self.native = MesquiteLibrary(self.settings["library_path"])
        self.mesh_solver = None
        self.part = None
        self.original_move = None
        self.triangles = None
        self.reference = None
        self.coordinates = None
        self._disp_buf = None
        self.fixed = None
        self.optimizer = None
        self.last_move_inverted = None
        self.last_step_coords = None
        self.last_step_max_gamma = None

        self.calls = self.step_calls = 0
        self.selected = self.step_selected = 0
        self.moved = self.step_moved = 0
        self.rejections = self.step_rejections = 0
        self.seconds = self.step_seconds = 0.0
        self.smoothing_seconds = self.step_smoothing_seconds = 0.0
        self.closed = False

        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        csv_path = self.output / "mesh_smoothing.csv"
        if csv_path.exists():
            raise FileExistsError(f"Refusing to overwrite previous smoothing records in {self.output}")
        self.file = csv_path.open("w", newline="")
        self.writer = csv.DictWriter(
            self.file,
            fieldnames=[
                "record_type", "step", "time", "min_J", "min_q", "mean_q",
                "optimizer_calls", "selected_vertices", "moved_vertices",
                "optimizer_seconds", "smoothing_seconds", "rejected_calls",
                "reason", "total_seconds", "completed",
            ],
        )
        self.writer.writeheader()

        self.bind(mesh_solver, triangles=triangles)

        obj_name = {
            "prcg": "regularized_mean_ratio_logsumexp",
            "smart_laplacian": "mesquite_smart_laplacian",
            "vasonet": "vasonet_cpp_fp64",
            "none": "none",
        }[self.settings["method"]]
        self._row(
            "configuration",
            reason=json.dumps(
                dict(
                    settings=self.settings,
                    kratos_version=K.KratosGlobals.Kernel.Version(),
                    mesquite_version=self.native.version,
                    threads=K.ParallelUtilities.GetNumThreads(),
                    jacobian="2*signed_area, XY, m^2",
                    optimization_objective=obj_name,
                    reported_quality="mesquite_ideal_weight_mean_ratio",
                    candidate_order="ascending_node_id",
                    bridge_abi=7,
                )
            ),
        )

    def detach(self):
        if self.mesh_solver is not None and self.original_move is not None:
            self.mesh_solver.MoveMesh = self.original_move
            if hasattr(self.mesh_solver, "_smoothing_hook"):
                del self.mesh_solver._smoothing_hook
        self.original_move = None
        self.mesh_solver = None
        self.last_move_inverted = None
        self.last_step_coords = None
        self.last_step_max_gamma = None

    def bind(self, mesh_solver, triangles: np.ndarray | None = None):
        """Attach (or re-attach after topological remeshing) to a Kratos mesh motion solver."""
        self.detach()
        if hasattr(mesh_solver, "_smoothing_hook"):
            raise RuntimeError("Mesh smoothing is already installed on this mesh_solver")
        part = mesh_solver.GetMeshMotionSolvingStrategy().GetModelPart() if not hasattr(mesh_solver, "mesh_model_part") else mesh_solver.mesh_model_part
        if part.GetCommunicator().GetDataCommunicator().Size() != 1:
            raise ValueError("MeshSmoothing supports serial/OpenMP runs, not MPI")
        if part.ProcessInfo[K.DOMAIN_SIZE] != 2:
            raise ValueError("MeshSmoothing supports 2D triangular meshes only")

        self.part = part
        self.mesh_solver = mesh_solver
        if triangles is not None:
            self.triangles = np.ascontiguousarray(triangles, dtype=np.int64)
        else:
            node_ids = [node.Id for node in part.Nodes]
            if any(a >= b for a, b in zip(node_ids, node_ids[1:])):
                raise ValueError("Expected model part nodes in strictly ascending Node ID order")
            id_to_index = {nid: i for i, nid in enumerate(node_ids)}
            if any(len(e.GetGeometry()) != 3 for e in part.Elements):
                raise ValueError("Only linear triangles are supported")
            self.triangles = np.array([[id_to_index[n.Id] for n in e.GetGeometry()] for e in part.Elements], dtype=np.int64)
        self.reference = np.asarray(self.vu.GetInitialPositionsVector(part.Nodes, 3), dtype=np.float64).reshape(-1, 3)
        self.coordinates = np.empty_like(self.reference)
        self._disp_buf = np.empty_like(self.reference)
        boundary_ids = {n.Id for c in part.Conditions for n in c.GetGeometry()}
        self.fixed = np.array(
            [
                1
                if (
                    n.Id in boundary_ids
                    or n.Is(K.INTERFACE)
                    or n.IsFixed(K.MESH_DISPLACEMENT_X)
                    or n.IsFixed(K.MESH_DISPLACEMENT_Y)
                )
                else 0
                for n in part.Nodes
            ],
            dtype=np.int32,
        )
        # Validate reference mesh via C++ Mesquite QualityAssessor
        self.native.measure(self.reference, self.triangles, allow_inverted=False)

        if self.settings["enable_smoothing"]:
            if self.settings["method"] in ("prcg", "smart_laplacian"):
                self.optimizer = self.native
            elif self.settings["method"] == "vasonet":
                self.optimizer = VasonetOptimizer(self.settings, self.triangles, len(self.reference))

            self.original_move = mesh_solver.MoveMesh
            hook = weakref.ref(self)

            def move_mesh():
                owner = hook()
                if owner is None:
                    raise RuntimeError("Mesh smoothing hook was destroyed without detaching")
                return owner._move_mesh()

            mesh_solver.MoveMesh = move_mesh
            mesh_solver._smoothing_hook = True

    def _row(self, record_type, **values):
        step = int(self.part.ProcessInfo[K.STEP]) if self.part is not None else 0
        curr_t = float(self.part.ProcessInfo[K.TIME]) if self.part is not None else 0.0
        self.writer.writerow(dict(record_type=record_type, step=step, time=curr_t, **values))
        if record_type != "step" or step % 50 == 0:
            self.file.flush()

    def _reject(self, reason):
        self.rejections += 1
        self.step_rejections += 1
        self._row("rejection", reason=reason)

    def _move_mesh(self):
        started = time.perf_counter()
        try:
            if len(self.part.Nodes) != len(self.reference) or len(self.part.Elements) != len(self.triangles):
                ms = self.mesh_solver
                orig = self.original_move
                self.detach()
                ms.MoveMesh = orig
                self.bind(ms)
            nodes = self.part.Nodes
            disp = np.asarray(self.vu.GetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, 0, 3), dtype=np.float64).reshape(-1, 3)
            np.add(self.reference, disp, out=self.coordinates)
            self._smooth(nodes, disp)
        finally:
            elapsed = time.perf_counter() - started
            self.smoothing_seconds += elapsed
            self.step_smoothing_seconds += elapsed
        return self.original_move()

    def _smooth(self, nodes, disp):
        result, message = self.optimizer.smooth(self.coordinates, self.triangles, self.fixed, self.settings)
        self.calls += int(result.called)
        self.step_calls += int(result.called)
        self.selected += int(result.selected)
        self.step_selected += int(result.selected)
        self.moved += int(result.moved)
        self.step_moved += int(result.moved)
        self.seconds += float(result.seconds)
        self.step_seconds += float(result.seconds)
        if result.status in (3, 4):
            raise RuntimeError("Smoothing bridge error: " + message)
        self.last_move_inverted = (result.status == 5)
        if result.status == 0:
            return
        if result.status != 1:
            # status=2 (post-smoothing rejection) or status=5 (input ALE displacement already inverted mesh):
            # leave MESH_DISPLACEMENT untouched so outer coupling/remeshing can handle rollback recovery.
            self._reject(message or f"Rejected with native status {result.status}")
            return
        if result.moved == 0:
            return

        try:
            np.subtract(self.coordinates, self.reference, out=self._disp_buf)
            self.vu.SetSolutionStepValuesVector(
                nodes, K.MESH_DISPLACEMENT, K.Vector(self._disp_buf.ravel()), 0
            )
        except Exception as error:
            self.vu.SetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, K.Vector(disp.ravel()), 0)
            self._reject(f"{type(error).__name__}: {error}")

    def record_step(self):
        started = time.perf_counter()
        current = np.asarray(self.vu.GetCurrentPositionsVector(self.part.Nodes, 3), dtype=np.float64).reshape(-1, 3)
        mean_q, min_q, min_j, max_gamma = self.native.measure(current, self.triangles, allow_inverted=True, with_gamma=True)
        self.last_step_coords = current
        self.last_step_max_gamma = max_gamma
        elapsed = time.perf_counter() - started
        self.smoothing_seconds += elapsed
        self.step_smoothing_seconds += elapsed
        self._row(
            "step",
            min_J=min_j,
            min_q=min_q,
            mean_q=mean_q,
            optimizer_calls=self.step_calls,
            selected_vertices=self.step_selected,
            moved_vertices=self.step_moved,
            optimizer_seconds=self.step_seconds,
            smoothing_seconds=self.step_smoothing_seconds,
            rejected_calls=self.step_rejections,
        )
        self.step_calls = self.step_selected = self.step_moved = self.step_rejections = 0
        self.step_seconds = self.step_smoothing_seconds = 0.0

    def close(self, total_seconds, completed=False):
        if self.closed:
            return
        self.detach()
        self._row(
            "summary",
            total_seconds=total_seconds,
            completed=bool(completed),
            optimizer_calls=self.calls,
            selected_vertices=self.selected,
            moved_vertices=self.moved,
            optimizer_seconds=self.seconds,
            smoothing_seconds=self.smoothing_seconds,
            rejected_calls=self.rejections,
        )
        self.file.close()
        self.closed = True


def attach_smoothing(mesh_solver, settings=None, output_dir=".", triangles: np.ndarray | None = None) -> MeshSmoothing:
    """Attach unified mesh smoothing hook to any Kratos mesh motion solver."""
    ms = MeshSmoothing.__new__(MeshSmoothing)
    ms._init_with_triangles(mesh_solver, settings, output_dir, triangles)
    return ms


def CreateAnalysisStageWithFlushInstance(cls, global_model, parameters, smoothing_settings=None):
    class AnalysisStageWithFlush(cls):

        def __init__(self, model, project_parameters, flush_frequency=10.0):
            self.started = time.perf_counter()
            self.smoothing = None
            super().__init__(model, project_parameters)
            self.flush_frequency = flush_frequency
            self.last_flush = time.time()
            sys.stdout.flush()

        def Initialize(self):
            super().Initialize()
            self.smoothing = attach_smoothing(
                self._GetSolver().mesh_solver, smoothing_settings, triangles=getattr(self, "triangles", None)
            )
            sys.stdout.flush()

        def FinalizeSolutionStep(self):
            super().FinalizeSolutionStep()
            if self.parallel_type == "OpenMP":
                now = time.time()
                if now - self.last_flush > self.flush_frequency:
                    sys.stdout.flush()
                    self.last_flush = now

        def OutputSolutionStep(self):
            super().OutputSolutionStep()
            if self.smoothing is not None:
                self.smoothing.record_step()
            if hasattr(self, "AdaptMeshAfterOutput"):
                self.AdaptMeshAfterOutput()

        def CloseSmoothing(self, completed=False):
            if self.smoothing is not None:
                self.smoothing.close(time.perf_counter() - self.started, completed)

        def Finalize(self):
            completed = not self.KeepAdvancingSolutionLoop()
            super().Finalize()
            self.CloseSmoothing(completed)

    return AnalysisStageWithFlush(global_model, parameters)


def run_kratos_main(argv=None):
    """Standard MainKratos entry shared across FSI2, falling_disc, and DKT."""
    args = sys.argv if argv is None else argv
    param_file = args[1] if len(args) == 2 else "ProjectParameters.json"
    for existing_csv in ("mesh_smoothing.csv", "remeshing.csv", "trajectory.csv"):
        if Path(existing_csv).exists():
            raise FileExistsError(f"Refusing to overwrite existing output '{existing_csv}' in {Path.cwd()}")

    with open(param_file, "r") as parameter_file:
        parameters = K.Parameters(parameter_file.read())

    smoothing_settings = None
    if parameters.Has("smoothing_settings"):
        smoothing_settings = parameters["smoothing_settings"].Clone()
        parameters.RemoveValue("smoothing_settings")

    analysis_stage_module_name = parameters["analysis_stage"].GetString()
    analysis_stage_class_name = analysis_stage_module_name.split(".")[-1]
    analysis_stage_class_name = "".join(x.title() for x in analysis_stage_class_name.split("_"))

    analysis_stage_module = importlib.import_module(analysis_stage_module_name)
    analysis_stage_class = getattr(analysis_stage_module, analysis_stage_class_name)

    global_model = K.Model()
    simulation = CreateAnalysisStageWithFlushInstance(
        analysis_stage_class, global_model, parameters, smoothing_settings
    )
    try:
        simulation.Run()
    finally:
        simulation.CloseSmoothing(False)
        mesh_solver = getattr(simulation._GetSolver(), "mesh_solver", None)
        if mesh_solver is not None and hasattr(mesh_solver, "_mesh_motion_solving_strategy"):
            del mesh_solver._mesh_motion_solving_strategy
        del simulation

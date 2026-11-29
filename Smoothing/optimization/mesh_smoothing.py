"""FSI2 mesh smoothing: Mesquite PR-CG, Smart Laplacian and dual MLP inference."""
import csv
import ctypes as ct
import json
from pathlib import Path
import time
import weakref

import numpy as np
import KratosMultiphysics as K


class NativeResult(ct.Structure):
    _fields_ = [(name, ct.c_int32) for name in ('status', 'called', 'selected', 'moved')] + [
        ('seconds', ct.c_double)]


def quality(points, faces):
    a, b, c = points[faces, :2].transpose(1, 0, 2)
    u, v = b-a, c-a
    det = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
    denom = (u*u).sum(1)+(v*v).sum(1)+((v-u)**2).sum(1)
    return det, 2*np.sqrt(3)*det/denom


class PatchSmoother:
    _vasonet_libs = {}

    @classmethod
    def _load_vasonet_lib(cls, lib_path):
        key = str(lib_path)
        lib = cls._vasonet_libs.get(key)
        if lib is not None:
            return lib
        lib = ct.CDLL(key)
        array = np.ctypeslib.ndpointer
        lib.vasonet_smoothing_abi.restype = ct.c_int
        if lib.vasonet_smoothing_abi() != 1:
            raise RuntimeError('Incompatible VASONet C++ bridge ABI')
        lib.vasonet_create.argtypes = [
            ct.c_char_p, ct.c_int64, ct.c_int64,
            array(np.int64, ndim=2, flags='C_CONTIGUOUS'),
            ct.POINTER(ct.c_char), ct.c_uint64,
        ]
        lib.vasonet_create.restype = ct.c_void_p
        lib.vasonet_destroy.argtypes = [ct.c_void_p]
        lib.vasonet_destroy.restype = None
        lib.vasonet_smooth.argtypes = [
            ct.c_void_p,
            ct.c_int64, array(np.float64, ndim=2, flags='C_CONTIGUOUS'),
            ct.c_int64, array(np.int64, ndim=2, flags='C_CONTIGUOUS'),
            array(np.int32, ndim=1, flags='C_CONTIGUOUS'),
            ct.c_double, ct.c_int64, ct.c_int32,
            ct.POINTER(NativeResult), ct.POINTER(ct.c_char), ct.c_uint64,
        ]
        lib.vasonet_smooth.restype = ct.c_int
        cls._vasonet_libs[key] = lib
        return lib

    def __init__(self, native, settings, triangles, count):
        self.native = native
        self.method = settings['method']
        self._cpp_lib = None
        self._cpp_handle = None
        if self.method == 'vasonet':
            lib_path = Path(settings.get('vasonet_library_path') or Path(settings['library_path']).with_name(
                'libvasonet_smoothing' + Path(settings['library_path']).suffix))
            bin_path = Path(settings['model_path']).with_suffix('.bin')
            if lib_path.is_file() and bin_path.is_file():
                lib = self._load_vasonet_lib(lib_path)
                message = ct.create_string_buffer(4096)
                tri_c = np.ascontiguousarray(triangles, dtype=np.int64)
                handle = lib.vasonet_create(
                    str(bin_path).encode('utf8'), count, len(tri_c), tri_c, message, len(message))
                if not handle:
                    raise RuntimeError(message.value.decode('utf8', errors='replace') or 'vasonet_create failed')
                self._cpp_lib = lib
                self._cpp_handle = handle
                return
        self.incident = [[] for _ in range(count)]
        for face, vertices in enumerate(triangles):
            for vertex in vertices:
                self.incident[vertex].append(face)
        self.rings = []
        for vertex, incident in enumerate(self.incident):
            # Recover the oriented topological cycle; angle sorting can hide holes.
            links = {}
            for face in triangles[incident]:
                k = list(face).index(vertex)
                links[int(face[(k+1)%3])] = int(face[(k+2)%3])
            ring = []
            if links:
                current = min(links)
                while current not in ring and current in links:
                    ring.append(current)
                    current = links[current]
                if current != ring[0] or len(ring) != len(incident):
                    ring = []
            self.rings.append(np.asarray(ring, dtype=np.int64))
        if self.method == 'vasonet':
            solver_threads = K.ParallelUtilities.GetNumThreads()
            import torch
            # PyTorch import changes shared OpenMP state; retain the solver budget.
            torch.set_num_threads(solver_threads)
            import sys
            smoothing_root = str(Path(__file__).resolve().parents[1])
            if smoothing_root not in sys.path:
                sys.path.insert(0, smoothing_root)
            from model import VASONet
            self.torch = torch
            self.model = VASONet().cpu().eval()
            self.model.load_state_dict(torch.load(settings['model_path'], map_location='cpu', weights_only=True))
            self.model.double()

    def __del__(self):
        handle = getattr(self, '_cpp_handle', None)
        lib = getattr(self, '_cpp_lib', None)
        if handle and lib is not None:
            lib.vasonet_destroy(handle)
            self._cpp_handle = None

    def smooth(self, coordinates, triangles, fixed, settings):
        if self._cpp_handle:
            result = NativeResult()
            message = ct.create_string_buffer(4096)
            self._cpp_lib.vasonet_smooth(
                self._cpp_handle,
                len(coordinates), coordinates,
                len(triangles), triangles,
                fixed,
                settings['quality_threshold'],
                settings['max_selected_vertices'],
                settings['outer_iteration_limit'],
                ct.byref(result), message, len(message))
            return result, message.value.decode('utf8', errors='replace')
        # Vectorized fast-path: only trigger smoothing when q_min < quality_threshold.
        det, q = quality(coordinates, triangles)
        if not (np.all(np.isfinite(det)) and np.all(np.isfinite(q)) and det.min() > 0.0):
            return NativeResult(status=3, called=0, selected=0, moved=0,
                                seconds=0.0), 'Non-positive Jacobian or invalid coordinates'
        threshold = settings['quality_threshold']
        if q.min() >= threshold:
            return NativeResult(status=0, called=0, selected=0, moved=0, seconds=0.0), ''
        candidates = np.unique(triangles[q < threshold])
        candidates = candidates[fixed[candidates] == 0][:settings['max_selected_vertices']]
        if len(candidates) == 0:
            return NativeResult(status=0, called=0, selected=0, moved=0, seconds=0.0), ''
        result = NativeResult(called=1, selected=len(candidates))
        opt_started = time.perf_counter()
        work = coordinates.copy()
        for _ in range(settings['outer_iteration_limit']):
            for vertex in candidates:
                ring_ids = self.rings[vertex]
                if len(ring_ids) < 3:
                    continue
                ring = work[ring_ids, :2]
                if self.method == 'smart_laplacian':
                    proposal = ring.mean(axis=0)
                else:
                    # Unsupported valences remain unchanged: no hidden CG fallback.
                    if len(ring) > 9:
                        continue
                    lower = ring.min(axis=0)
                    scale = np.ptp(ring, axis=0).max()
                    if scale <= 0:
                        continue
                    padded = np.zeros((9, 2), dtype=np.float64)
                    padded[:len(ring)] = (ring-lower)/scale
                    with self.torch.inference_mode():
                        prediction = self.model(self.torch.from_numpy(padded.reshape(1, 18)),
                            self.torch.tensor([[len(ring)]], dtype=self.torch.float64))[0].numpy()
                    proposal = prediction*scale+lower
                if not np.isfinite(proposal).all():
                    continue
                faces = triangles[self.incident[vertex]]
                before = quality(work, faces)[1].min()
                original = work[vertex, :2].copy()
                work[vertex, :2] = proposal
                det_local, after = quality(work, faces)
                if np.all(det_local > 0) and after.min() > before:
                    result.moved += 1
                else:
                    work[vertex, :2] = original
        result.seconds = time.perf_counter() - opt_started
        if result.moved:
            det_after, q_after = quality(work, triangles)
            if not (np.all(np.isfinite(det_after)) and np.all(np.isfinite(q_after)) and det_after.min() > 0.0):
                return NativeResult(status=2, called=1, selected=result.selected, moved=0,
                                    seconds=result.seconds), 'Post-smoothing validation failed'
            coordinates[:] = work
            result.status = 1
        else:
            result.status = 0
        return result, ''


class MesquiteLibrary:
    def __init__(self, path):
        self.library = ct.CDLL(str(path))
        self.library.mesquite_smoothing_abi.restype = ct.c_int
        if self.library.mesquite_smoothing_abi() != 5:
            raise RuntimeError('Incompatible Mesquite bridge ABI: the new objective requires a rebuild')
        self.library.mesquite_smoothing_version.restype = ct.c_char_p
        self.version = self.library.mesquite_smoothing_version().decode()
        if '2.3.0' not in self.version:
            raise RuntimeError(f'Expected Mesquite 2.3.0, got {self.version}')
        self.run = self.library.mesquite_smooth
        array = np.ctypeslib.ndpointer
        self.run.argtypes = [ct.c_int64, array(np.float64, ndim=2, flags='C_CONTIGUOUS'),
            ct.c_int64, array(np.int64, ndim=2, flags='C_CONTIGUOUS'),
            array(np.int32, ndim=1, flags='C_CONTIGUOUS'), ct.c_double, ct.c_int64,
            ct.c_int32, ct.c_int32, ct.c_double, ct.c_double,
            ct.POINTER(NativeResult), ct.POINTER(ct.c_char), ct.c_uint64]
        self.run.restype = ct.c_int
        self.measure_run = self.library.mesquite_measure
        self.measure_run.argtypes = [ct.c_int64, array(np.float64, ndim=2, flags='C_CONTIGUOUS'),
            ct.c_int64, array(np.int64, ndim=2, flags='C_CONTIGUOUS'),
            array(np.float64, ndim=1, flags='C_CONTIGUOUS'),
            ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_char), ct.c_uint64]
        self.measure_run.restype = ct.c_int

    def measure(self, coordinates, triangles, with_jacobian=False):
        if coordinates.ndim != 2 or coordinates.shape[1] != 3 or triangles.ndim != 2 or triangles.shape[1] != 3:
            raise ValueError('Expected coordinates (N, 3) and triangle connectivity (E, 3)')
        quality = np.empty(len(triangles), dtype=np.float64)
        mean, minimum = ct.c_double(), ct.c_double()
        min_j = ct.c_double()
        message = ct.create_string_buffer(4096)
        status = self.measure_run(len(coordinates), coordinates, len(triangles), triangles,
            quality, ct.byref(mean), ct.byref(minimum),
            ct.byref(min_j) if with_jacobian else None, message, len(message))
        if status:
            raise RuntimeError(message.value.decode('utf8', errors='replace'))
        result = (quality, mean.value, minimum.value)
        return (*result, min_j.value) if with_jacobian else result

    def smooth(self, coordinates, triangles, fixed, settings):
        if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not coordinates.flags.writeable:
            raise ValueError('Coordinates must be a writable (N, 3) array')
        if triangles.ndim != 2 or triangles.shape[1] != 3 or fixed.shape != (len(coordinates),):
            raise ValueError('Expected triangle connectivity (E, 3) and fixed flags (N,)')
        result = NativeResult()
        message = ct.create_string_buffer(4096)
        self.run(len(coordinates), coordinates, len(triangles), triangles, fixed,
            settings['quality_threshold'], settings['max_selected_vertices'],
            settings['inner_iteration_limit'], settings['outer_iteration_limit'],
            settings['regularization_delta'], settings['softmin_alpha'],
            ct.byref(result), message, len(message))
        return result, message.value.decode('utf8', errors='replace')


class MeshSmoothing:
    def __init__(self, mesh_solver, settings, output_dir='.'):
        if hasattr(mesh_solver, '_fsi2_smoothing_hook'):
            raise RuntimeError('Mesh smoothing is already installed')
        self.settings = dict(settings)
        if self.settings['method'] not in ('prcg', 'smart_laplacian', 'vasonet'):
            raise ValueError(f"Unknown smoothing method: {self.settings['method']}")
        if not 0 <= self.settings['quality_threshold'] <= 1:
            raise ValueError('quality_threshold must be between 0 and 1')
        for name in ('max_selected_vertices', 'inner_iteration_limit', 'outer_iteration_limit'):
            value = self.settings[name]
            if type(value) is not int or value < (0 if name == 'max_selected_vertices' else 1):
                raise ValueError(f'Invalid {name}')
        self.mesh_solver = mesh_solver
        self.part = mesh_solver.mesh_model_part
        if self.part.GetCommunicator().GetDataCommunicator().Size() != 1:
            raise ValueError('This FSI2 bridge supports serial/OpenMP runs, not MPI')
        if self.part.ProcessInfo[K.DOMAIN_SIZE] != 2:
            raise ValueError('This bridge supports 2D FSI2 triangles only')
        if mesh_solver.settings['superimpose_mesh_disp_with'].size() or mesh_solver.settings['superimpose_mesh_velocity_with'].size():
            raise ValueError('Superimposed mesh fields are outside this FSI2 integration')
        self.vu = K.VariableUtils()
        # Kratos PointerVectorSet stores nodes in ascending real Node ID order.
        node_ids = [node.Id for node in self.part.Nodes]
        if any(a >= b for a, b in zip(node_ids, node_ids[1:])):
            raise ValueError('Expected model part nodes in strictly ascending Node ID order')
        id_to_index = {nid: i for i, nid in enumerate(node_ids)}
        if any(len(e.GetGeometry()) != 3 for e in self.part.Elements):
            raise ValueError('Only linear triangles are supported')
        self.triangles = np.array([[id_to_index[n.Id] for n in e.GetGeometry()]
                                  for e in self.part.Elements], dtype=np.int64)
        self.reference = np.asarray(self.vu.GetInitialPositionsVector(self.part.Nodes, 3), dtype=np.float64).reshape(-1, 3)
        self.coordinates = np.empty_like(self.reference)
        boundary_ids = {n.Id for c in self.part.Conditions for n in c.GetGeometry()}
        self.fixed = np.array([
            1 if (n.Id in boundary_ids or n.Is(K.INTERFACE)
                  or n.IsFixed(K.MESH_DISPLACEMENT_X) or n.IsFixed(K.MESH_DISPLACEMENT_Y)) else 0
            for n in self.part.Nodes
        ], dtype=np.int32)
        ref_det, ref_q = quality(self.reference, self.triangles)
        if not (np.all(np.isfinite(ref_det)) and np.all(np.isfinite(ref_q)) and ref_det.min() > 0.0):
            raise RuntimeError('Initial reference mesh has non-positive Jacobian or invalid coordinates')
        self.native = None
        self.optimizer = None
        if self.settings['enable_smoothing']:
            if self.settings['method'] == 'prcg':
                self.native = MesquiteLibrary(self.settings['library_path'])
                self.optimizer = self.native
            else:
                self.optimizer = PatchSmoother(None, self.settings, self.triangles, len(self.reference))
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output/'mesh_smoothing.csv').exists():
            raise FileExistsError(f'Refusing to overwrite previous smoothing records in {self.output}')
        self.file = (self.output/'mesh_smoothing.csv').open('w', newline='')
        self.writer = csv.DictWriter(self.file, fieldnames=[
            'record_type','step','time','min_J','min_q','mean_q','prcg_calls','prcg_seconds',
            'smoothing_seconds','rejected_calls','reason','total_seconds','completed'])
        self.metric_prefix = 'prcg' if self.settings['method'] == 'prcg' else 'optimizer'
        self.writer.fieldnames = [name.replace('prcg_', self.metric_prefix+'_') for name in self.writer.fieldnames]
        self.writer.writeheader()
        self._row('configuration', reason=json.dumps(dict(settings=self.settings,
            kratos_version=K.KratosGlobals.Kernel.Version(),
            mesquite_version=(self.native.version if self.native is not None else 'unused'),
            threads=K.ParallelUtilities.GetNumThreads(),jacobian='2*signed_area, XY, m^2',
            optimization_objective=('regularized_mean_ratio_logsumexp' if self.settings['method'] == 'prcg' else self.settings['method']),
            reported_quality='ordinary_mean_ratio',
            candidate_order='ascending_node_id',bridge_abi=5)))
        self.calls = self.step_calls = self.rejections = self.step_rejections = 0
        self.seconds = self.step_seconds = 0.0
        self.smoothing_seconds = self.step_smoothing_seconds = 0.0
        self.original_move = None
        if self.settings['enable_smoothing']:
            self.original_move = mesh_solver.MoveMesh
            # Weak ownership: do not create mesh_solver -> callback -> mesh_solver cycle.
            hook = weakref.ref(self)
            def move_mesh():
                owner = hook()
                if owner is None:
                    raise RuntimeError('Mesh smoothing hook was destroyed without detaching')
                return owner._move_mesh()
            mesh_solver.MoveMesh = move_mesh
            mesh_solver._fsi2_smoothing_hook = True
        self.closed = False

    def _reject(self, reason):
        self.rejections += 1
        self.step_rejections += 1
        self._row('rejection', reason=reason)

    def _row(self, record_type, **values):
        values = {key.replace('prcg_', self.metric_prefix+'_'): value for key, value in values.items()}
        self.writer.writerow(dict(record_type=record_type,step=int(self.part.ProcessInfo[K.STEP]),
            time=float(self.part.ProcessInfo[K.TIME]),**values))
        self.file.flush()

    def _add_smoothing_time(self, started):
        elapsed = time.perf_counter()-started
        self.smoothing_seconds += elapsed
        self.step_smoothing_seconds += elapsed

    def _move_mesh(self):
        started = time.perf_counter()
        try:
            nodes = self.part.Nodes
            disp = np.asarray(self.vu.GetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, 0, 3), dtype=np.float64).reshape(-1, 3)
            np.add(self.reference, disp, out=self.coordinates)
            self._smooth(nodes, disp)
        finally:
            self._add_smoothing_time(started)
        # Exactly one call: native Kratos owns coordinate/velocity/acceleration updates.
        return self.original_move()

    def _smooth(self, nodes, disp):
        result, message = self.optimizer.smooth(
            self.coordinates, self.triangles, self.fixed, self.settings)
        self.calls += result.called
        self.step_calls += result.called
        self.seconds += result.seconds
        self.step_seconds += result.seconds
        if result.status == 3:
            raise RuntimeError('Original mesh/input rejected: '+message)
        if result.status == 0:
            return
        if result.status != 1:
            self._reject(message or f'Unexpected native status {result.status}')
            return

        # The optimizer has validated geometry and preserved fixed vertices.
        try:
            self.vu.SetSolutionStepValuesVector(
                nodes, K.MESH_DISPLACEMENT, K.Vector((self.coordinates - self.reference).ravel()), 0)
        except Exception as error:
            self.vu.SetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, K.Vector(disp.ravel()), 0)
            self._reject(f'{type(error).__name__}: {error}')

    def record_step(self):
        current = np.asarray(self.vu.GetCurrentPositionsVector(self.part.Nodes, 3), dtype=np.float64).reshape(-1, 3)
        det, q = quality(current, self.triangles)
        self._row('step', min_J=float(det.min()), min_q=float(q.min()), mean_q=float(q.mean()),
            prcg_calls=self.step_calls, prcg_seconds=self.step_seconds,
            smoothing_seconds=self.step_smoothing_seconds, rejected_calls=self.step_rejections)
        self.step_calls = self.step_rejections = 0
        self.step_seconds = self.step_smoothing_seconds = 0.0

    def close(self, total_seconds, completed=False):
        if self.closed:
            return
        if self.original_move is not None:
            self.mesh_solver.MoveMesh = self.original_move
            del self.mesh_solver._fsi2_smoothing_hook
        self._row('summary',total_seconds=total_seconds,completed=bool(completed),
            prcg_calls=self.calls,prcg_seconds=self.seconds,smoothing_seconds=self.smoothing_seconds,
            rejected_calls=self.rejections)
        self.file.close()
        self.closed = True
        self.original_move = self.mesh_solver = None

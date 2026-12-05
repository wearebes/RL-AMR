"""Read triangle geometry and point fields from Kratos binary legacy VTK."""

import numpy as np


def vtk_frames(run_dir):
    frames = ((float(path.stem.rsplit("_", 1)[-1]), path) for path in (run_dir / "vtk_fluid").glob("*.vtk"))
    return sorted(frames)


def read_kratos_vtk(path):
    data = path.read_bytes()
    point_start = data.index(b"POINTS ")
    point_end = data.index(b"\n", point_start)
    _, size, point_type = data[point_start:point_end].split()
    point_count = int(size)
    dtypes = {b"int": ">i4", b"float": ">f4", b"double": ">f8"}
    points = np.frombuffer(data, dtype=dtypes[point_type], count=point_count * 3, offset=point_end + 1)

    cell_start = data.index(b"CELLS ", point_end + 1 + points.nbytes)
    cell_end = data.index(b"\n", cell_start)
    _, size, values = data[cell_start:cell_end].split()
    packed = np.frombuffer(data, dtype=">i4", count=int(values), offset=cell_end + 1).reshape(int(size), -1)
    if packed.shape[1] != 4 or not np.all(packed[:, 0] == 3):
        raise ValueError(f"Expected triangle cells in {path}")

    point_data = data.index(b"POINT_DATA ", cell_end + 1 + packed.nbytes)
    field_start = data.index(b"FIELD ", point_data)
    field_end = data.index(b"\n", field_start)
    field_count = int(data[field_start:field_end].split()[2])
    fields = {}
    offset = field_end + 1
    for _ in range(field_count):
        while data[offset:offset + 1] in (b"\n", b"\r"):
            offset += 1
        end = data.index(b"\n", offset)
        name, components, tuples, kind = data[offset:end].split()
        components, tuples = int(components), int(tuples)
        array = np.frombuffer(data, dtype=dtypes[kind], count=components * tuples, offset=end + 1)
        fields[name.decode("ascii")] = array.reshape(tuples, components).astype(np.float64)
        offset = end + 1 + array.nbytes

    return points.reshape(point_count, 3).astype(np.float64), packed[:, 1:].astype(np.int64), fields


def triangle_metrics(points, triangles):
    p0, p1, p2 = points[triangles, :2].transpose(1, 0, 2)
    e01, e12, e20 = p1 - p0, p2 - p1, p0 - p2
    det = e01[:, 0] * e12[:, 1] - e01[:, 1] * e12[:, 0]
    squared_lengths = np.column_stack([np.sum(edge * edge, axis=1) for edge in (e01, e12, e20)])
    denominator = squared_lengths.sum(axis=1)
    quality = np.divide(2.0 * np.sqrt(3.0) * det, denominator, out=np.zeros_like(det), where=denominator > 0)
    return det, quality, squared_lengths

"""Generate center-relocation targets for synthetic tetrahedral 1-rings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp


VALENCES = np.arange(4, 19)
VALENCE_MEAN = 11.0
VALENCE_SIGMA = 4.5
THETA_FRACTION = 0.5
RADIAL_JITTER = 0.9
DELTA = 2.5e-5
ALPHA = 50.0
DET_MIN = 1e-12


def sphere_template(valence):
    if valence == 4:
        return np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3.0)

    index = np.arange(valence)
    z = 1.0 - 2.0 * (index + 0.5) / valence
    azimuth = np.pi * (3.0 - np.sqrt(5.0)) * index
    radius = np.sqrt(1.0 - z**2)
    return np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))


def sample_shell(template, max_angles, rng):
    tangent = rng.standard_normal(template.shape)
    tangent -= (tangent * template).sum(axis=1)[:, None] * template
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    angle = rng.uniform(-max_angles, max_angles)[:, None]
    directions = np.cos(angle) * template + np.sin(angle) * tangent
    hull = ConvexHull(directions)
    if np.any(hull.equations[:, 3] >= 0.0):
        return None

    faces = hull.simplices.copy()
    a, b, c = directions[faces].transpose(1, 0, 2)
    flipped = np.einsum("ij,ij->i", a, np.cross(b - a, c - a)) < 0.0
    faces[flipped] = faces[flipped][:, [0, 2, 1]]
    radii = 1.0 - rng.uniform(-RADIAL_JITTER, RADIAL_JITTER, len(template))
    points = Rotation.random(random_state=rng).apply(radii[:, None] * directions)
    return points, faces


class PatchQuality:
    def __init__(self, points, faces):
        self.corners = points[faces]
        a, b, c = self.corners.transpose(1, 0, 2)
        self.det_gradient = -np.sqrt(2.0) * np.cross(b - a, c - a)
        self.corner_sum = self.corners.sum(axis=1)
        self.fixed_length2 = np.sum((a - b)**2 + (b - c)**2 + (c - a)**2, axis=1)

    def evaluate(self, center):
        # det is the Jacobian determinant relative to a unit equilateral tetrahedron.
        det = np.einsum("ij,ij->i", center - self.corners[:, 0], self.det_gradient)
        root = np.hypot(det, 2.0 * DELTA)
        stable_sum = root + np.abs(det)
        h = np.where(det >= 0.0, 0.5 * stable_sum, 2.0 * DELTA**2 / stable_sum)
        length2 = self.fixed_length2 + np.sum((self.corners - center)**2, axis=(1, 2))
        quality = 6.0 * h**(2.0 / 3.0) / length2
        length2_gradient = 2.0 * (3.0 * center - self.corner_sum)
        gradient = quality[:, None] * (
            (2.0 / 3.0) * self.det_gradient / root[:, None] - length2_gradient / length2[:, None]
        )
        return quality, det, gradient

    def objective(self, center):
        quality, _, gradient = self.evaluate(center)
        logits = -ALPHA * quality
        total = logsumexp(logits)
        return total / ALPHA, -np.exp(logits - total) @ gradient


def generate_patch(valence, rng):
    template = sphere_template(valence)
    cosine = template @ template.T
    np.fill_diagonal(cosine, -1.0)
    max_angles = THETA_FRACTION * np.arccos(np.clip(cosine.max(axis=1), -1.0, 1.0))
    origin = np.zeros(3)

    for attempt in range(1, 501):
        try:
            shell = sample_shell(template, max_angles, rng)
        except QhullError:
            continue
        if shell is None:
            continue
        points, faces = shell
        patch = PatchQuality(points, faces)
        before, det, _ = patch.evaluate(origin)
        if np.any(det <= DET_MIN):
            continue

        objective_before, _ = patch.objective(origin)
        result = minimize(patch.objective, origin, method="CG", jac=True,
                          options={"gtol": 1e-7, "maxiter": 300})
        if not np.all(np.isfinite(result.x)) or not np.isfinite(result.fun):
            continue
        after, det, _ = patch.evaluate(result.x)
        if np.all(det > DET_MIN) and result.fun <= objective_before + 1e-12:
            return points, faces, result.x, (before.min(), after.min()), (
                objective_before, result.fun), result.status, attempt

    raise RuntimeError(f"Failed to generate a valid valence-{valence} patch after 500 attempts")


def generate_block(valences, seed):
    rng = np.random.default_rng(seed)
    return [generate_patch(int(valence), rng) for valence in valences]


def iter_patches(valences, rng, workers):
    if workers == 1:
        yield from (generate_patch(int(valence), rng) for valence in valences)
        return

    blocks = [valences[start:start + 512] for start in range(0, len(valences), 512)]
    seeds = rng.integers(0, np.iinfo(np.int64).max, size=len(blocks))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        yield from chain.from_iterable(executor.map(generate_block, blocks, seeds))


def generate_dataset(count, include_valence, seed, output, *, workers=1):
    rng = np.random.default_rng(seed)
    weights = np.exp(-0.5 * ((VALENCES - VALENCE_MEAN) / VALENCE_SIGMA)**2)
    sampled = rng.choice(VALENCES, size=count, p=weights / weights.sum())
    valences = np.concatenate((np.asarray(include_valence, dtype=VALENCES.dtype), sampled))
    ring_offsets = np.r_[0, np.cumsum(valences, dtype=np.int64)]
    tet_offsets = np.r_[0, np.cumsum(2 * valences - 4, dtype=np.int64)]
    coordinates = np.empty((ring_offsets[-1], 3))
    faces = np.empty((tet_offsets[-1], 3), dtype=np.int32)
    targets = np.empty((len(valences), 3))
    quality = np.empty((len(valences), 2))
    objectives = np.empty_like(quality)
    scales = np.empty(len(valences))
    status = np.empty(len(valences), dtype=np.int8)
    attempts = np.empty(len(valences), dtype=np.int16)
    for index, patch in enumerate(iter_patches(valences, rng, workers)):
        points, connectivity, targets[index], quality[index], objectives[index], status[index], attempts[index] = patch
        coordinates[ring_offsets[index]:ring_offsets[index + 1]] = points
        faces[tet_offsets[index]:tet_offsets[index + 1]] = connectivity
        scales[index] = np.ptp(points, axis=0).max()
        if (index + 1) % 10000 == 0:
            print(f"Generated {index + 1:,}/{len(valences):,} patches", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(
            temporary,
            ring_points=coordinates, ring_offsets=ring_offsets,
            tet_faces=faces, tet_offsets=tet_offsets,
            valence=valences.astype(np.int16), target=targets,
            center_initial=np.zeros_like(targets), scale=scales,
            min_quality=quality, objective=objectives,
            group_id=np.arange(len(valences), dtype=np.int32),
            cg_status=status, attempts=attempts,
            seed=seed, workers=workers, valence_mean=VALENCE_MEAN, valence_sigma=VALENCE_SIGMA,
            theta_fraction=THETA_FRACTION, radial_jitter=RADIAL_JITTER, delta=DELTA, alpha=ALPHA,
        )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return valences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=5, help="Number of randomly sampled patches")
    parser.add_argument("--include-valence", nargs="+", type=int, choices=VALENCES.tolist(), default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.count < 0 or (args.count == 0 and not args.include_valence):
        parser.error("--count must be nonnegative and at least one patch is required")
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    valences = generate_dataset(args.count, args.include_valence, args.seed, args.output, workers=args.workers)
    print(f"{args.output} | {len(valences):,} patches")


if __name__ == "__main__":
    main()

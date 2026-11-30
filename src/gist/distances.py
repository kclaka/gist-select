from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt


class DistanceMetric(ABC):
    """Abstract base class for distance metrics."""

    def prepare(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Optional preprocessing called once before the algorithm runs.

        Can store precomputed data on ``self`` and return (possibly
        transformed) points.  The default implementation is the identity.
        """
        return points

    @abstractmethod
    def from_point(
        self,
        points: npt.NDArray[np.floating],
        source: int,
        targets: npt.NDArray[np.intp],
    ) -> npt.NDArray[np.floating]:
        """Distances from ``points[source]`` to ``points[targets]``.

        Returns a 1-D array with the same length as *targets*.
        """
        ...


class PrecomputedDistance(DistanceMetric):
    """Read pairwise distances directly from a square matrix passed as ``points``.

    The matrix must be real, finite, nonnegative and symmetric with a zero
    diagonal. Preparation validates it in O(n²) time with O(n) temporary
    space. Each subsequent query reads only the requested entries.
    """

    def prepare(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        if points.ndim != 2 or points.shape[0] != points.shape[1]:
            raise ValueError("precomputed distance matrix must be square")
        if points.dtype.kind not in "biuf":
            raise ValueError("precomputed distances must be real numbers")
        if np.any(points.diagonal() != 0):
            raise ValueError("precomputed distance matrix must have a zero diagonal")
        for i, row in enumerate(points):
            upper = row[i + 1:]
            if not np.isfinite(upper).all() or np.any(upper < 0):
                raise ValueError("precomputed distances must be finite and nonnegative")
            if not np.array_equal(upper, points[i + 1:, i]):
                raise ValueError("precomputed distance matrix must be symmetric")
        return points

    def from_point(
        self,
        points: npt.NDArray[np.floating],
        source: int,
        targets: npt.NDArray[np.intp],
    ) -> npt.NDArray[np.floating]:
        distances = points[source, targets]
        return distances.astype(np.result_type(distances.dtype, np.float32), copy=False)


class EuclideanDistance(DistanceMetric):
    """Euclidean distance using the norm identity trick.

    ``||a - b||^2 = ||a||^2 + ||b||^2 - 2 * (a . b)``

    ``prepare`` precomputes squared norms so the hot path is a single
    BLAS GEMV (dot product) plus cheap vector arithmetic.
    """

    _norms_sq: npt.NDArray[np.floating]

    def prepare(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        self._norms_sq = np.einsum("ij,ij->i", points, points)
        return points

    def from_point(
        self,
        points: npt.NDArray[np.floating],
        source: int,
        targets: npt.NDArray[np.intp],
    ) -> npt.NDArray[np.floating]:
        dots = points[targets] @ points[source]
        sq = self._norms_sq[targets] + self._norms_sq[source] - 2.0 * dots
        np.maximum(sq, 0.0, out=sq)
        return np.sqrt(sq)


class CosineDistance(DistanceMetric):
    """Cosine distance: ``1 - cos(a, b)``.

    ``prepare`` normalises the points to unit length so the hot path
    reduces to ``1 - dot(a, b)``. Two zero vectors have distance zero.
    The distance between a zero vector and a nonzero vector is one.
    """

    def prepare(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        unit = np.array(points, dtype=np.result_type(points.dtype, np.float32), copy=True)
        # Scale first so even very small or large finite rows have usable norms.
        # The two reductions avoid allocating a matrix of absolute values.
        scale = np.maximum(
            unit.max(axis=1, keepdims=True, initial=0),
            -unit.min(axis=1, keepdims=True, initial=0),
        )
        np.divide(unit, scale, out=unit, where=scale != 0)
        norms = np.sqrt(np.einsum("ij,ij->i", unit, unit))[:, None]
        np.divide(unit, norms, out=unit, where=norms != 0)
        return unit

    def from_point(
        self,
        points: npt.NDArray[np.floating],
        source: int,
        targets: npt.NDArray[np.intp],
    ) -> npt.NDArray[np.floating]:
        if not np.any(points[source]):
            return np.any(points[targets], axis=1).astype(points.dtype)
        distances = 1.0 - points[targets] @ points[source]
        np.clip(distances, 0.0, 2.0, out=distances)
        distances[targets == source] = 0.0
        return distances


class CallableDistance(DistanceMetric):
    """Wraps a user-provided vectorised distance function.

    Parameters
    ----------
    fn : callable
        ``fn(source_vector, target_matrix) -> distances`` where
        *source_vector* has shape ``(d,)`` and *target_matrix* has shape
        ``(m, d)``.  Must return a 1-D array of length *m*.
    """

    def __init__(
        self,
        fn: "callable[[npt.NDArray, npt.NDArray], npt.NDArray]",
    ) -> None:
        self._fn = fn

    def from_point(
        self,
        points: npt.NDArray[np.floating],
        source: int,
        targets: npt.NDArray[np.intp],
    ) -> npt.NDArray[np.floating]:
        return self._fn(points[source], points[targets])


def exact_diameter(
    points: npt.NDArray[np.floating],
    metric: DistanceMetric,
) -> tuple[float, int, int]:
    """Exact diameter via exhaustive O(n²) pairwise distance computation.

    Returns the true maximum pairwise distance and the pair of indices
    that achieve it. When paired with a true metric (satisfying the
    triangle inequality) and a monotone submodular utility, this
    guarantees that the paper's theoretical approximation bounds hold.

    Suitable for small datasets (n ≲ 5 000) due to the O(n² d) pairwise
    distance evaluations. For large datasets, prefer
    :func:`approximate_diameter` which runs in O(n d) time.

    Parameters
    ----------
    points : ndarray, shape ``(n, d)``
        Preprocessed data points (after ``metric.prepare``).
    metric : DistanceMetric
        Distance metric to use.

    Returns
    -------
    tuple of (d_max, idx_u, idx_v)

    Raises
    ------
    ValueError
        If ``points`` is empty.
    """
    n = len(points)
    if n == 0:
        raise ValueError("points must contain at least one point")
    if n == 1:
        return 0.0, 0, 0

    best_dist = -1.0
    best_u = 0
    best_v = 0
    all_indices = np.arange(n, dtype=np.intp)

    for i in range(n - 1):
        targets = all_indices[i + 1 :]
        dists = metric.from_point(points, i, targets)
        j_local = int(np.argmax(dists))
        d = float(dists[j_local])
        if d > best_dist:
            best_dist = d
            best_u = i
            best_v = int(targets[j_local])

    return best_dist, best_u, best_v


def approximate_diameter(
    points: npt.NDArray[np.floating],
    metric: DistanceMetric,
    rng: np.random.Generator,
    n_starts: int = 5,
) -> tuple[float, int, int]:
    """Multi-start double-scan heuristic for the approximate diameter.

    Runs *n_starts* independent double-scans from random starting points
    and returns the pair with the largest distance found.  Cost is
    ``2 * n_starts`` one-to-all distance computations.
    """
    n = len(points)
    if n == 0:
        raise ValueError("points must contain at least one point")
    if n == 1:
        return 0.0, 0, 0
    all_indices = np.arange(n, dtype=np.intp)

    best_dist = -1.0
    best_u = 0
    best_v = 0

    for _ in range(n_starts):
        start = int(rng.integers(n))

        dists = metric.from_point(points, start, all_indices)
        u = int(np.argmax(dists))

        dists = metric.from_point(points, u, all_indices)
        v = int(np.argmax(dists))

        d = float(dists[v])
        if d > best_dist:
            best_dist = d
            best_u = u
            best_v = v

    return best_dist, best_u, best_v

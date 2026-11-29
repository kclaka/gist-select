import numpy as np
import pytest

from gist import EuclideanDistance, LinearUtility, PrecomputedDistance, gist


def test_lookup_in_read_only_matrix(tmp_path):
    matrix = np.array([[0, 2, 5], [2, 0, 7], [5, 7, 0]], dtype=np.float32)
    path = tmp_path / "distances.npy"
    np.save(path, matrix)
    mapped = np.load(path, mmap_mode="r")
    metric = PrecomputedDistance()
    prepared = metric.prepare(mapped)

    assert np.shares_memory(prepared, mapped)
    np.testing.assert_array_equal(metric.from_point(prepared, 1, np.array([2, 0, 1, 2])),
                                  [7, 2, 0, 7])
    assert metric.from_point(prepared, 0, np.array([], dtype=np.intp)).shape == (0,)


@pytest.mark.parametrize("matrix, message", [
    (np.zeros((3, 2)), "square"),
    (np.zeros((2, 2), dtype=complex), "real"),
    (np.array([[0, 1], [1, 1]]), "zero diagonal"),
    (np.array([[0, 1], [2, 0]]), "symmetric"),
    (np.array([[0, -1], [-1, 0]]), "nonnegative"),
    (np.array([[0, np.nan], [np.nan, 0]]), "finite"),
    (np.array([[0, np.inf], [np.inf, 0]]), "finite"),
])
def test_rejects_invalid_matrix(matrix, message):
    with pytest.raises(ValueError, match=message):
        gist(matrix, LinearUtility(np.ones(len(matrix))), PrecomputedDistance(), k=2)


@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.parametrize("diameter", [None, (10., 0, 3)])
def test_selection_matches_coordinate_distances(n_jobs, diameter):
    if n_jobs != 1:
        pytest.importorskip("joblib")
    x = np.array([0, 1, 5, 10])
    matrix = np.abs(x[:, None] - x)
    weights = LinearUtility(np.array([6., 5., 1., 2.]))
    options = dict(k=3, lam=2., eps=0.1, seed=1, diameter=diameter, n_jobs=n_jobs)

    expected = gist(x[:, None].astype(float), weights, EuclideanDistance(), **options)
    result = gist(matrix, weights, PrecomputedDistance(), **options)

    np.testing.assert_array_equal(result.indices, expected.indices)
    assert result.objective_value == expected.objective_value
    assert result.utility_value == expected.utility_value
    assert result.diversity == expected.diversity

# gist-select

Select up to `k` items that are valuable together and far apart from one another. `gist-select` implements Greedy Independent Set Thresholding (GIST) in Python. Use it to sample training examples, select features, or choose locations when taking the highest-scoring items would give you several near duplicates.

[PyPI package](https://pypi.org/project/gist-select/) · [Release notes](https://github.com/kclaka/gist-select/releases) · [Issue tracker](https://github.com/kclaka/gist-select/issues)

## Installation

Install on Python 3.10 or later. The package uses NumPy 1.24+ and SciPy 1.10+.

```sh
python -m pip install gist-select
```

For parallel selection, install the extra that includes joblib.

```sh
python -m pip install "gist-select[parallel]"
```

## Quick start

Choose two survey sites along a trail. The two highest-scoring sites are only one kilometre apart.

```python
import numpy as np
from gist import EuclideanDistance, LinearUtility, gist

locations = np.array([[0.0], [1.0], [8.0]])  # kilometres along the trail
scores = np.array([5.0, 4.0, 3.0])

result = gist(
    points=locations,
    utility=LinearUtility(scores),
    distance=EuclideanDistance(),
    k=2,
    lam=1.0,
    seed=0,
)

print(result.indices.tolist())  # [0, 2]
print(result.objective_value)   # 16.0
```

Sites 0 and 2 have a combined utility of 8 and are 8 kilometres apart. Their objective is `8 + 1.0 * 8 = 16`. Setting `lam=0` selects sites 0 and 1 by their scores alone.

## Inputs and results

Pass one item per row of `points`, usually a floating-point array of shape `(n, d)`. The utility scores the selected rows as a set. GIST searches for a high value of `utility + lam * diversity` and returns a `GISTResult`.

| Result field | Meaning |
| --- | --- |
| `indices` | NumPy array of zero-based row indices into the input. `k` is an upper bound, so a result may contain fewer items. |
| `utility_value` | Utility of the selected set. |
| `diversity` | Smallest distance between two selected items. For a single item, this is the supplied or estimated dataset diameter. |
| `objective_value` | `utility_value + lam * diversity`. |

### Utilities

- **`LinearUtility(weights)`** sums one nonnegative weight per selected row. For embedding-based data sampling, the weights can be uncertainty scores. For feature selection, pass one feature per row (`X.T` for a samples-by-features matrix) and one relevance score per feature.
- **`CoverageFunction(coverage_matrix, element_weights=None)`** counts distinct elements covered by the selected rows of a 2-D SciPy sparse matrix or sparse array. Duplicate entries cover an element once, and stored zeros contribute nothing. Optional nonnegative weights assign a value to each column.
- **`SubmodularFunction`** supports custom utilities. Implement `value(selected)` to score the set and `marginal_gains(selected, candidates)` to return one gain per candidate in input order. Adding an item should give a nonnegative gain that stays the same or decreases as the selected set grows.

### Distances

| Distance | Input and behaviour |
| --- | --- |
| `EuclideanDistance()` | Euclidean (L2) distance between coordinate rows. |
| `CosineDistance()` | One minus the cosine similarity between embeddings. Two zero vectors have distance 0, and a zero vector and a nonzero vector have distance 1. |
| `PrecomputedDistance()` | Pass a real, finite, nonnegative, symmetric `(n, n)` distance matrix with a zero diagonal as `points`. Rows and columns must use the same item order. Read-only NumPy memory maps work too. |
| `CallableDistance(fn)` | Supply `fn(source, targets)`. Given shapes `(d,)` and `(m, d)`, it returns a distance vector of shape `(m,)`. |

For example, a vectorised Manhattan distance fits the callable interface.

```python
import numpy as np
from gist import CallableDistance


def manhattan(source, targets):
    return np.abs(targets - source).sum(axis=1)


distance = CallableDistance(manhattan)
```

### Example with sparse coverage and precomputed distances

Suppose the sites cover different habitats. A habitat contributes once even if both selected sites cover it. Here each row of `habitats` is a site, each column is a habitat, and `distances[i, j]` is the travel distance between sites `i` and `j`.

```python
import numpy as np
from scipy.sparse import csr_matrix
from gist import CoverageFunction, PrecomputedDistance, gist

habitats = csr_matrix([[1, 1, 0], [1, 1, 0], [0, 1, 1]])
distances = np.array([[0, 1, 8], [1, 0, 7], [8, 7, 0]])

result = gist(
    points=distances,
    utility=CoverageFunction(habitats),
    distance=PrecomputedDistance(),
    k=2,
    diameter=(8.0, 0, 2),
)

print(result.indices.tolist())  # [0, 2]
print(result.utility_value)     # 3.0
```

## Selection options

| Option | Default | Effect |
| --- | --- | --- |
| `lam` | `1.0` | Nonnegative weight on diversity. Increasing it gives more value to the closest pair’s separation. At zero, GIST returns the standard greedy utility selection. |
| `eps` | `0.05` | Positive spacing parameter for the distance thresholds. Smaller values search a finer grid and take more work. |
| `n_jobs` | `1` | Workers for the threshold sweep. Install the `parallel` extra for multiple workers. `-1` uses all available CPUs. |
| `seed` | `None` | Set an integer seed to reproduce the randomized diameter estimate on the same input. |
| `diameter` | `None` | By default, GIST estimates the diameter with a multi-start search. If you know a farthest pair, pass `(distance, row_i, row_j)`. You can reuse it across runs on the same data and metric. |

For large embedding arrays, `float32` halves coordinate storage compared with `float64`. The coordinate-based distances compute distances as needed. A precomputed matrix stores `n²` entries and is useful when those distances are already available.

## How GIST works

GIST compares a greedy utility selection, a pair from the diameter search, and selections built at a sequence of minimum-distance thresholds. At each threshold it chooses the remaining item with the largest marginal utility and eliminates items too close to it. Lazy greedy evaluation (CELF) reuses earlier gain estimates. The selection with the highest objective wins.

For nonnegative monotone submodular utility, the paper proves a `1/2 − ε` approximation ratio. For nonnegative linear weights, it proves `2/3 − ε`. Both bounds assume a metric and the true dataset diameter. The default diameter search is a heuristic, and cosine dissimilarity can violate the triangle inequality. [Algorithm and guarantees](https://arxiv.org/html/2405.18754v3#S3)

## Contributing

Kenny Claka maintains this project. Use the issue tracker for questions, bug reports, and feature requests. For a selection bug, include a small input, the package version, and the expected and actual results. [GitHub issues](https://github.com/kclaka/gist-select/issues) · [Maintainer](https://github.com/kclaka)

To work on the code, clone the repository and create a virtual environment. If you plan to contribute a patch, use your fork’s URL in the clone command.

```sh
git clone https://github.com/kclaka/gist-select.git
cd gist-select
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Install the development dependencies and run the regular tests.

```sh
python -m pip install -e ".[dev]"
python -m pytest --ignore=tests/test_scale.py
```

To run the scale test separately, use `python -m pytest -s tests/test_scale.py`. It generates 1.5 million 64-dimensional points and runs with four workers. [Scale test](https://github.com/kclaka/gist-select/blob/main/tests/test_scale.py)

Open a pull request from a branch on your fork. Describe the behaviour it affects and how you tested it. [Pull requests](https://github.com/kclaka/gist-select/pulls)

## Citation

If you use GIST in research, cite the original NeurIPS 2025 paper by Fahrbach et al. [Paper on arXiv](https://arxiv.org/abs/2405.18754)

```bibtex
@inproceedings{fahrbach2025gist,
  title = {{GIST}: Greedy Independent Set Thresholding for Max-Min Diversification with Submodular Utility},
  author = {Fahrbach, Matthew and Ramalingam, Srikumar and Zadimoghaddam, Morteza and Ahmadian, Sara and Citovsky, Gui and DeSalvo, Giulia},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {38},
  year = {2025},
  doi = {10.52202/085713-1542}
}
```

## License

Distributed under the [MIT License](https://github.com/kclaka/gist-select/blob/main/LICENSE).

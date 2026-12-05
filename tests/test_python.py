import math
import random
import fenwick_mmd as fm


def _gen_gaussian(n: int, dim: int, shift: float, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        row = [rng.gauss(shift if j == 0 else 0.0, 1.0) for j in range(dim)]
        out.append(row)
    return out


def test_laplace_exact_parity_1d_2d_3d():
    for dim in (1, 2, 3):
        x = _gen_gaussian(60, dim, 0.0, 10 + dim)
        y = _gen_gaussian(55, dim, 0.35, 20 + dim)
        bws = [0.9] * dim
        fast = fm.mmd_squared(x, y, bws, kernel="laplace")
        exact = fm.mmd_squared_exact(x, y, bws, kernel="laplace")
        assert abs(fast - exact) < 1e-11


def test_matern32_and_matern52_parity():
    x = _gen_gaussian(50, 2, 0.0, 31)
    y = _gen_gaussian(50, 2, 0.4, 32)
    for kind in ("matern32", "matern52"):
        fast = fm.mmd_squared(x, y, [1.0, 1.2], kernel=kind)
        exact = fm.mmd_squared_exact(x, y, [1.0, 1.2], kernel=kind)
        assert abs(fast - exact) < 1e-10


def test_gaussian_aps_bound():
    x = _gen_gaussian(60, 2, 0.0, 41)
    y = _gen_gaussian(60, 2, 0.5, 42)
    fast = fm.mmd_squared(x, y, [1.0, 1.0], kernel="gaussian", gaussian_tol=1e-4)
    exact = fm.mmd_squared_exact(x, y, [1.0, 1.0], kernel="gaussian")
    assert abs(fast - exact) < 1e-4


def test_permutation_test_and_median_bandwidths():
    x = _gen_gaussian(150, 2, 0.0, 51)
    y = _gen_gaussian(150, 2, 0.6, 52)
    bws = fm.median_bandwidths(x, y)
    assert len(bws) == 2 and all(b > 0 and math.isfinite(b) for b in bws)

    res = fm.permutation_test(x, y, kernel="laplace", num_permutations=199, alpha=0.05, seed=7)
    assert res.reject is True
    assert res.p_value <= 0.05
    assert res.aos_error_bound == 0.0


def test_aggregated_and_pca_mmd():
    x = _gen_gaussian(160, 15, 0.0, 61)
    y = _gen_gaussian(160, 15, 0.0, 62)
    for row in x:
        row[0] *= 3.0
        row[1] *= 3.0
    for row in y:
        row[0] = row[0] * 3.0 + 1.8
        row[1] = row[1] * 3.0 - 1.2

    pca_res = fm.pca_mmd_test(x, y, proj_dim=2, kernel="laplace", num_permutations=199, alpha=0.05, seed=9)
    assert pca_res.reject is True

    xa = _gen_gaussian(120, 1, 0.0, 71)
    ya = _gen_gaussian(120, 1, 0.5, 72)
    agg = fm.aggregated_mmd_test(xa, ya, [[0.3], [1.0], [3.0]], kernel="laplace", num_permutations=199, alpha=0.05, seed=11)
    assert agg.reject is True
    assert len(agg.per_kernel) == 3

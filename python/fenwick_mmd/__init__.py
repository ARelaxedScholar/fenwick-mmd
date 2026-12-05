"""Formally verified, sub-quadratic minimax-optimal kernel two-sample testing (MMD)."""

from fenwick_mmd._core import (
    AggregatedTestResult,
    PermutationTestResult,
    py_aggregated_mmd_test as aggregated_mmd_test,
    py_median_bandwidths as median_bandwidths,
    py_mmd_squared as mmd_squared,
    py_mmd_squared_exact as mmd_squared_exact,
    py_pca_mmd_test as pca_mmd_test,
    py_permutation_test as permutation_test,
)

__all__ = [
    "AggregatedTestResult",
    "PermutationTestResult",
    "aggregated_mmd_test",
    "median_bandwidths",
    "mmd_squared",
    "mmd_squared_exact",
    "pca_mmd_test",
    "permutation_test",
]
__version__ = "0.3.0"

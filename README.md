# fenwick-mmd

Formally verified, CPU-native, sub-quadratic minimax-optimal kernel two-sample testing (MMD) in safe Rust (`#![forbid(unsafe_code)]`) with full Python (`PyO3`) parity.

Implements the compressed multidimensional Fenwick tree algorithm, orthantwise separable (OS) and almost orthantwise separable (AOS) product kernels, finite-sample level-$\alpha$ permutation testing, multi-bandwidth aggregation, and sample-splitting PCA-MMD from:

> Ikjun Choi, Shourya Pandey, & Purnamrita Sarkar (2026). *"Minimax-Optimal Kernel Two-sample Testing in Sub-quadratic Time."* [arXiv:2612.05470](https://arxiv.org/abs/2612.05470).

## Features

- **Exact sub-quadratic MMD** ($O(2^{d-1} N \log^{(d-1) \vee 1} N)$ time, $O(2^{d-1} N \log^{(d-2) \vee 0} N)$ memory) for **Laplace** and **half-integer Matérn** ($\nu = 3/2, 5/2$) product kernels using compressed multidimensional Fenwick trees and auxiliary rank flips.
- **Near-exact sub-quadratic MMD** for **Gaussian** product kernels via the exponentially convergent trapezoidal rule (Lemma 2 & Lemma 3 of arXiv:2612.05470) with explicit uniform error bound $\delta$.
- **Zero-allocation permutation reuse:** Pre-sorts the pooled sample $\mathbf{Z} = \mathbf{X} \cup \mathbf{Y}$ once, computes $K_{ZZ}$ once, and resets the pre-built compressed Fenwick trees in-place across all $B$ permutations.
- **High-dimensional & adaptive extensions:** Sample-splitting **PCA-MMD** (Algorithm 7) for latent low-dimensional signals and **multi-bandwidth aggregated MMD** for unknown smoothness.
- **Zero unsafe Rust, zero external math/BLAS dependencies, full Python parity.**

## Benchmarks (CPU, Release Build)

Exact $O(N^2)$ quadratic MMD vs. `fenwick-mmd` compressed Fenwick sweep:

| Kernel | Dim | $n = m$ ($N$) | Exact $O(N^2)$ | `fenwick-mmd` | Speedup | Abs Error |
|---|---:|---:|---:|---:|---:|---:|
| Laplace | 1 | 2,000 (4,000) | 36.38 ms | 0.50 ms | **73.4x** | `2.59e-14` |
| Laplace | 1 | 5,000 (10,000) | 238.54 ms | 1.31 ms | **182.1x** | `4.40e-14` |
| Laplace | 2 | 2,000 (4,000) | 74.58 ms | 2.43 ms | **30.7x** | `3.33e-16` |
| Laplace | 2 | 5,000 (10,000) | 471.34 ms | 6.87 ms | **68.6x** | `4.66e-15` |
| Laplace | 3 | 2,000 (4,000) | 105.86 ms | 18.23 ms | **5.8x** | `6.91e-15` |

Full 2D Laplace permutation test ($n = m = 2000, N = 4000, B = 99$ permutations): **69.8 ms** total.

## Formal Verification (`spec/invariants.dfy`)

Core theorems and invariants verified in **Dafny 4** (zero `assume`, zero `{:axiom}`, zero `{:verify false}`):

- Exact pooled lower-triangular decomposition ($K_{ZZ} = K_{XX} + K_{YY} + K_{XY}$ and exact U-statistic identity).
- Adjacent-transposition permutation invariance of $K_{ZZ}$ (justifying the dimension-saving sort along coordinate 1).
- Exact auxiliary rank-flip equivalence converting suffix sums into single prefix queries without inclusion-exclusion.
- 1D Fenwick tree (`Lowbit`, `FenwickQuery`, `FenwickUpdateRec`) exactness and invariant preservation.
- Exact equivalence of the $O(N)$ sorted 1D sweep to the $O(N^2)$ lower-triangular sum.
- **Theorem 1** (AOS product kernel uniform error bound $d (U + \delta_0)^{d-1} \delta_{\max}$).
- **Lemma 1** ($4\delta$ uniform perturbation bound on $\widehat{\mathrm{MMD}}^2$ and exact $8\delta$ permutation-test decision sandwich).
- Exact algebraic separability of Matérn $\nu = 3/2$ and $\nu = 5/2$.

**Refinement boundary:** Dafny proofs hold over exact mathematical reals (`real`) and integers (`int`); the Rust implementation executes in IEEE-754 `f64` with `libm` transcendentals and a deterministic seeded PRNG (`Xoshiro256**`).

## Quickstart

### Rust
```rust
use fenwick_mmd::{permutation_test, ProductKernel, median_bandwidths};

let bws = median_bandwidths(&x, &y, 512)?;
let kernel = ProductKernel::laplace(&bws)?;
let res = permutation_test(&x, &y, &kernel, 199, 0.05, 42)?;
println!("mmd^2={:.6e}, p={:.4}, reject={}", res.mmd_squared, res.p_value, res.reject);
```

### Python
```python
import fenwick_mmd as fm

res = fm.permutation_test(x, y, kernel="laplace", num_permutations=199, alpha=0.05, seed=42)
print(res.mmd_squared, res.p_value, res.reject)

# High-dimensional embeddings / OOD drift gating via sample-splitting PCA-MMD:
pca_res = fm.pca_mmd_test(x_emb, y_emb, proj_dim=2, kernel="laplace", num_permutations=199)
```

## License

Dual-licensed under MIT or Apache-2.0.

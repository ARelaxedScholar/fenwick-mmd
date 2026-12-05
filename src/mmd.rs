//! Sub-quadratic MMD computation, finite-sample permutation testing,
//! multi-bandwidth aggregation, and sample-splitting PCA-MMD.
//!
//! Reference: Choi, Pandey, & Sarkar (2026), arXiv:2612.05470.

use crate::fenwick::{lowbit, CompressedFenwick, MultiChannelFenwick};
use crate::kernels::{ProductKernel, PsTerm1D};

/// Error type for invalid inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MmdError(pub String);

impl std::fmt::Display for MmdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MmdError: {}", self.0)
    }
}

impl std::error::Error for MmdError {}

/// Deterministic SplitMix64 + Xoshiro256** PRNG (zero external dependencies, `#![forbid(unsafe_code)]`).
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn from_seed(mut seed: u64) -> Self {
        let mut next_sm = || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform integer in `0..bound` using Lemire's rejection-free-bias method.
    #[inline]
    pub fn gen_range(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % b) as usize;
            }
        }
    }

    /// Fisher-Yates shuffle in-place.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Result of a finite-sample level-$\alpha$ MMD permutation test.
#[derive(Debug, Clone)]
pub struct PermutationTestResult {
    /// Observed unbiased $\widehat{\mathrm{MMD}}^2(X, Y; \tilde{k})$.
    pub mmd_squared: f64,
    /// Critical threshold $q_{1-\alpha, B}$ (the $\lceil(1-\alpha)(B+1)\rceil$-th order statistic).
    pub threshold: f64,
    /// Exact permutation p-value: $(1 + \#\{b \ge 1 : T_b \ge T_0\}) / (B + 1)$.
    pub p_value: f64,
    /// Whether $H_0: P = Q$ is rejected (`mmd_squared > threshold`).
    pub reject: bool,
    /// Number of permutations $B$.
    pub num_permutations: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
    /// Theoretical uniform AOS error bound $\delta$ (0.0 for exact Laplace/Matérn).
    pub aos_error_bound: f64,
}

/// Result of a multi-bandwidth aggregated MMD test (Schrab et al. / Appendix D.1).
#[derive(Debug, Clone)]
pub struct AggregatedTestResult {
    /// Whether $H_0$ is rejected by the Bonferroni-adjusted multi-bandwidth test.
    pub reject: bool,
    /// Minimum adjusted p-value across all candidate kernels.
    pub min_adjusted_p_value: f64,
    /// Index of the most significant candidate kernel.
    pub best_kernel_index: usize,
    /// Individual permutation test results for each candidate kernel.
    pub per_kernel: Vec<PermutationTestResult>,
}

/// Validate a 2D dataset of points (each point must have length `dim` and finite entries).
fn validate_samples(
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    expected_dim: usize,
) -> Result<(), MmdError> {
    if x.len() < 2 || y.len() < 2 {
        return Err(MmdError(format!(
            "Both samples must have at least 2 points (got n={}, m={})",
            x.len(),
            y.len()
        )));
    }
    for (idx, p) in x.iter().enumerate() {
        if p.len() != expected_dim {
            return Err(MmdError(format!(
                "X[{idx}] has dim {} but expected {expected_dim}",
                p.len()
            )));
        }
        if p.iter().any(|v| !v.is_finite()) {
            return Err(MmdError(format!("X[{idx}] contains non-finite value")));
        }
    }
    for (idx, p) in y.iter().enumerate() {
        if p.len() != expected_dim {
            return Err(MmdError(format!(
                "Y[{idx}] has dim {} but expected {expected_dim}",
                p.len()
            )));
        }
        if p.iter().any(|v| !v.is_finite()) {
            return Err(MmdError(format!("Y[{idx}] contains non-finite value")));
        }
    }
    Ok(())
}

/// Compute tie-preserving 1-based ranks for a slice of `f64` values:
/// `r[i] = 1 + #{distinct c : c < vals[i]}`.
fn compute_ranks(vals: &[f64]) -> Vec<usize> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut ranks = vec![0usize; n];
    let mut current_rank = 0usize;
    let mut prev: Option<f64> = None;
    for idx in order {
        let v = vals[idx];
        if prev != Some(v) {
            current_rank += 1;
            prev = Some(v);
        }
        ranks[idx] = current_rank;
    }
    ranks
}

/// Enumerate all Cartesian product index tuples `prod_{l=0}^{d-1} (0..counts[l])`.
fn cartesian_tuples(counts: &[usize]) -> Vec<Vec<usize>> {
    let mut result = vec![Vec::with_capacity(counts.len())];
    for &c in counts {
        let mut next = Vec::with_capacity(result.len() * c);
        for prefix in &result {
            for idx in 0..c {
                let mut item = prefix.clone();
                item.push(idx);
                next.push(item);
            }
        }
        result = next;
    }
    result
}

/// Immutable precomputed plan over a pooled sample `Z` sorted by coordinate 0.
///
/// Safe to share across threads (`&PooledFenwickPlan`) during parallel permutation sweeps;
/// each worker thread allocates a single reusable [`SweepWorkspace`].
struct PooledFenwickPlan {
    n_total: usize,
    dim: usize,
    channels: usize,
    /// For `dim == 1`: precomputed `(f_1d, g_1d)` laid out as `i * channels + c`.
    f_1d: Vec<f64>,
    g_1d: Vec<f64>,
    /// Per-orthant (`0..(1 << (d - 1))`) immutable ranks, bounds, factor tables, and tree template.
    orthants: Vec<OrthantPlan>,
    /// True if max exponent would overflow `f64`, triggering safe exact fallback.
    overflow_fallback: bool,
    /// Original points in sorted dim-0 order (only populated if `overflow_fallback` is true).
    raw_sorted: Vec<Vec<f64>>,
}

#[derive(Clone)]
enum OrthantTreeTemplate {
    /// Direct dense-rank 1D Fenwick array for `dim == 2` (zero binary searches).
    Direct1DScalar { max_rank: usize },
    Direct1DMulti { max_rank: usize, channels: usize },
    /// General compressed `(d - 1)`-dimensional Fenwick tree for `dim >= 3`.
    CompressedScalar(CompressedFenwick),
    CompressedMulti(MultiChannelFenwick),
}

enum OrthantWorkspace {
    Direct1DScalar(Vec<f64>),
    Direct1DMulti { bit: Vec<f64>, channels: usize },
    CompressedScalar(CompressedFenwick),
    CompressedMulti(MultiChannelFenwick),
}

impl OrthantTreeTemplate {
    fn instantiate(&self) -> OrthantWorkspace {
        match self {
            Self::Direct1DScalar { max_rank } => {
                OrthantWorkspace::Direct1DScalar(vec![0.0; max_rank + 1])
            }
            Self::Direct1DMulti { max_rank, channels } => OrthantWorkspace::Direct1DMulti {
                bit: vec![0.0; (max_rank + 1) * channels],
                channels: *channels,
            },
            Self::CompressedScalar(t) => OrthantWorkspace::CompressedScalar(t.clone()),
            Self::CompressedMulti(t) => OrthantWorkspace::CompressedMulti(t.clone()),
        }
    }
}

struct SweepWorkspace {
    scratch: Vec<f64>,
    orthant_trees: Vec<OrthantWorkspace>,
}

struct OrthantPlan {
    /// Flat 1D ranks/bounds for `dim == 2` (direct array indexing, no per-point `Vec` indirection).
    rho_1d: Vec<usize>,
    bound_1d: Vec<usize>,
    /// Multi-dimensional auxiliary ranks `rho[i]` (length `d - 1`) for `dim >= 3`.
    rho: Vec<Vec<usize>>,
    /// Multi-dimensional query bounds `bound[i]` (length `d - 1`) for `dim >= 3`.
    bound: Vec<Vec<usize>>,
    /// Precomputed `f_s(z_i)` for all `channels`, laid out as `i * channels + c`.
    f_table: Vec<f64>,
    /// Precomputed `g_s(z_i)` for all `channels`, laid out as `i * channels + c`.
    g_table: Vec<f64>,
    /// Template for per-thread mutable Fenwick workspace.
    tree_template: OrthantTreeTemplate,
}

impl PooledFenwickPlan {
    fn new_workspace(&self) -> SweepWorkspace {
        SweepWorkspace {
            scratch: vec![0.0; self.channels],
            orthant_trees: self
                .orthants
                .iter()
                .map(|o| o.tree_template.instantiate())
                .collect(),
        }
    }

    /// Build a reusable plan on `points` (sorted by coordinate 0).
    /// Returns `(plan, sorted_indices)` where `sorted_indices[pos]` is the original index in `points`.
    fn build(points: &[Vec<f64>], kernel: &ProductKernel) -> (Self, Vec<usize>) {
        let n_total = points.len();
        let dim = kernel.dim();

        // Sort indices by coordinate 0 (dimension-saving trick, Appendix E.3)
        let mut sorted_indices: Vec<usize> = (0..n_total).collect();
        sorted_indices.sort_by(|&a, &b| points[a][0].total_cmp(&points[b][0]));

        // Compute per-dimension midpoint for translation-invariant overflow protection
        let mut center = vec![0.0_f64; dim];
        let mut max_half_span = vec![0.0_f64; dim];
        for l in 0..dim {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for p in points {
                if p[l] < lo {
                    lo = p[l];
                }
                if p[l] > hi {
                    hi = p[l];
                }
            }
            center[l] = 0.5 * (lo + hi);
            max_half_span[l] = 0.5 * (hi - lo);
        }

        let terms_per_dim: Vec<Vec<PsTerm1D>> =
            kernel.factors.iter().map(|f| f.ps_terms()).collect();
        let term_counts: Vec<usize> = terms_per_dim.iter().map(Vec::len).collect();
        let term_tuples = cartesian_tuples(&term_counts);
        let channels = term_tuples.len();

        // Check overflow safety: max_exp = max_rate * (max_half_span / bandwidth)
        let mut overflow_fallback = false;
        for l in 0..dim {
            let bw = kernel.factors[l].bandwidth();
            let max_rate = terms_per_dim[l]
                .iter()
                .map(PsTerm1D::exp_rate)
                .fold(0.0_f64, f64::max);
            if max_rate * (max_half_span[l] / bw) > 650.0 {
                overflow_fallback = true;
                break;
            }
        }

        let mut scaled = Vec::with_capacity(n_total);
        let mut raw_sorted = Vec::new();
        if overflow_fallback {
            raw_sorted.reserve(n_total);
        }
        for &orig_idx in &sorted_indices {
            let p = &points[orig_idx];
            if overflow_fallback {
                raw_sorted.push(p.clone());
            }
            let mut sp = Vec::with_capacity(dim);
            for l in 0..dim {
                sp.push((p[l] - center[l]) / kernel.factors[l].bandwidth());
            }
            scaled.push(sp);
        }

        let mut f_1d = Vec::new();
        let mut g_1d = Vec::new();
        let mut orthants = Vec::new();

        if !overflow_fallback && dim == 1 {
            f_1d = Vec::with_capacity(n_total * channels);
            g_1d = Vec::with_capacity(n_total * channels);
            for pt in &scaled {
                let x0 = pt[0];
                for term in &terms_per_dim[0] {
                    let (fm, gm) = term.eval_minus(x0);
                    f_1d.push(fm);
                    g_1d.push(gm);
                }
            }
        } else if !overflow_fallback && dim >= 2 {
            // Precompute 1D factor evaluations ONCE per point, dimension, and sign
            let mut minus_1d: Vec<Vec<Vec<(f64, f64)>>> = Vec::with_capacity(dim);
            let mut plus_1d: Vec<Vec<Vec<(f64, f64)>>> = Vec::with_capacity(dim);
            for (l, terms) in terms_per_dim.iter().enumerate() {
                let mut m_col = Vec::with_capacity(n_total);
                let mut p_col = Vec::with_capacity(n_total);
                for pt in &scaled {
                    let xl = pt[l];
                    let mut m_terms = Vec::with_capacity(terms.len());
                    let mut p_terms = Vec::with_capacity(if l == 0 { 0 } else { terms.len() });
                    for term in terms {
                        m_terms.push(term.eval_minus(xl));
                        if l > 0 {
                            p_terms.push(term.eval_plus(xl));
                        }
                    }
                    m_col.push(m_terms);
                    p_col.push(p_terms);
                }
                minus_1d.push(m_col);
                plus_1d.push(p_col);
            }

            // Compute tie-preserving ranks along coordinates 1..dim
            let mut ranks_per_dim: Vec<Vec<usize>> = Vec::with_capacity(dim - 1);
            for l in 1..dim {
                let col: Vec<f64> = scaled.iter().map(|p| p[l]).collect();
                ranks_per_dim.push(compute_ranks(&col));
            }

            let num_orthants = 1usize << (dim - 1);
            orthants.reserve(num_orthants);
            for sign_mask in 0..num_orthants {
                let mut f_table = Vec::with_capacity(n_total * channels);
                let mut g_table = Vec::with_capacity(n_total * channels);
                for i in 0..n_total {
                    for tuple in &term_tuples {
                        let (mut f_val, mut g_val) = minus_1d[0][i][tuple[0]];
                        for l in 1..dim {
                            let is_plus = ((sign_mask >> (l - 1)) & 1) == 1;
                            let (fl, gl) = if is_plus {
                                plus_1d[l][i][tuple[l]]
                            } else {
                                minus_1d[l][i][tuple[l]]
                            };
                            f_val *= fl;
                            g_val *= gl;
                        }
                        f_table.push(f_val);
                        g_table.push(g_val);
                    }
                }

                if dim == 2 {
                    // Direct dense-rank 1D Fenwick fast path (zero binary searches)
                    let col_ranks = &ranks_per_dim[0];
                    let max_r = col_ranks.iter().copied().max().unwrap_or(1);
                    let is_plus = (sign_mask & 1) == 1;
                    let mut rho_1d = Vec::with_capacity(n_total);
                    let mut bound_1d = Vec::with_capacity(n_total);
                    for &r in col_ranks {
                        if is_plus {
                            let aux = max_r - r + 1;
                            rho_1d.push(aux);
                            bound_1d.push(aux - 1);
                        } else {
                            rho_1d.push(r);
                            bound_1d.push(r);
                        }
                    }
                    let tree_template = if channels == 1 {
                        OrthantTreeTemplate::Direct1DScalar { max_rank: max_r }
                    } else {
                        OrthantTreeTemplate::Direct1DMulti {
                            max_rank: max_r,
                            channels,
                        }
                    };
                    orthants.push(OrthantPlan {
                        rho_1d,
                        bound_1d,
                        rho: Vec::new(),
                        bound: Vec::new(),
                        f_table,
                        g_table,
                        tree_template,
                    });
                } else {
                    let mut rho = Vec::with_capacity(n_total);
                    let mut bound = Vec::with_capacity(n_total);
                    for i in 0..n_total {
                        let mut r_vec = Vec::with_capacity(dim - 1);
                        let mut b_vec = Vec::with_capacity(dim - 1);
                        for (j, col_ranks) in ranks_per_dim.iter().enumerate() {
                            let r = col_ranks[i];
                            let is_plus = ((sign_mask >> j) & 1) == 1;
                            if is_plus {
                                let aux = n_total - r + 1;
                                r_vec.push(aux);
                                b_vec.push(aux - 1);
                            } else {
                                r_vec.push(r);
                                b_vec.push(r);
                            }
                        }
                        rho.push(r_vec);
                        bound.push(b_vec);
                    }
                    let tree_template = if channels == 1 {
                        OrthantTreeTemplate::CompressedScalar(CompressedFenwick::build(
                            &rho,
                            dim - 1,
                        ))
                    } else {
                        OrthantTreeTemplate::CompressedMulti(MultiChannelFenwick::build(
                            &rho,
                            dim - 1,
                            channels,
                        ))
                    };
                    orthants.push(OrthantPlan {
                        rho_1d: Vec::new(),
                        bound_1d: Vec::new(),
                        rho,
                        bound,
                        f_table,
                        g_table,
                        tree_template,
                    });
                }
            }
        }

        (
            Self {
                n_total,
                dim,
                channels,
                f_1d,
                g_1d,
                orthants,
                overflow_fallback,
                raw_sorted,
            },
            sorted_indices,
        )
    }

    /// Compute the lower-triangular sum $\sum_{j < i, \text{mask}(i), \text{mask}(j)} \tilde{k}(z_i, z_j)$
    /// using a thread-local [`SweepWorkspace`].
    fn lower_triangular_sum_masked<F>(
        &self,
        ws: &mut SweepWorkspace,
        kernel: &ProductKernel,
        include: F,
    ) -> f64
    where
        F: Fn(usize) -> bool,
    {
        if self.overflow_fallback {
            let active: Vec<usize> = (0..self.n_total).filter(|&i| include(i)).collect();
            let mut sum = 0.0;
            for (a, &idx_a) in active.iter().enumerate().skip(1) {
                let pa = &self.raw_sorted[idx_a];
                for &idx_b in &active[..a] {
                    sum += kernel.eval_exact(pa, &self.raw_sorted[idx_b]);
                }
            }
            return sum;
        }

        let c = self.channels;
        if self.dim == 1 {
            let mut total = 0.0;
            if c == 1 {
                let mut prefix_g = 0.0;
                for i in 0..self.n_total {
                    if !include(i) {
                        continue;
                    }
                    total += self.f_1d[i] * prefix_g;
                    prefix_g += self.g_1d[i];
                }
            } else {
                ws.scratch.fill(0.0);
                for i in 0..self.n_total {
                    if !include(i) {
                        continue;
                    }
                    let base = i * c;
                    let f_slice = &self.f_1d[base..base + c];
                    let g_slice = &self.g_1d[base..base + c];
                    for ((&fv, &gv), pg) in f_slice
                        .iter()
                        .zip(g_slice.iter())
                        .zip(ws.scratch.iter_mut())
                    {
                        total += fv * (*pg);
                        *pg += gv;
                    }
                }
            }
            return total;
        }

        let mut total = 0.0;
        for (orthant, tree_ws) in self.orthants.iter().zip(ws.orthant_trees.iter_mut()) {
            match tree_ws {
                OrthantWorkspace::Direct1DScalar(bit) => {
                    bit.fill(0.0);
                    let m = bit.len() - 1;
                    for i in 0..self.n_total {
                        if !include(i) {
                            continue;
                        }
                        let mut prefix = 0.0;
                        let mut q = orthant.bound_1d[i];
                        while q > 0 {
                            prefix += bit[q];
                            q -= lowbit(q);
                        }
                        total += orthant.f_table[i] * prefix;
                        let gv = orthant.g_table[i];
                        let mut u = orthant.rho_1d[i];
                        while u <= m {
                            bit[u] += gv;
                            u += lowbit(u);
                        }
                    }
                }
                OrthantWorkspace::Direct1DMulti { bit, channels } => {
                    bit.fill(0.0);
                    let ch = *channels;
                    let m = bit.len() / ch - 1;
                    for i in 0..self.n_total {
                        if !include(i) {
                            continue;
                        }
                        ws.scratch.fill(0.0);
                        let mut q = orthant.bound_1d[i];
                        while q > 0 {
                            let slot = &bit[q * ch..q * ch + ch];
                            for (dst, &sv) in ws.scratch.iter_mut().zip(slot.iter()) {
                                *dst += sv;
                            }
                            q -= lowbit(q);
                        }
                        let base = i * ch;
                        let f_slice = &orthant.f_table[base..base + ch];
                        let g_slice = &orthant.g_table[base..base + ch];
                        for (&fv, &pv) in f_slice.iter().zip(ws.scratch.iter()) {
                            total += fv * pv;
                        }
                        let mut u = orthant.rho_1d[i];
                        while u <= m {
                            let slot = &mut bit[u * ch..u * ch + ch];
                            for (dst, &gv) in slot.iter_mut().zip(g_slice.iter()) {
                                *dst += gv;
                            }
                            u += lowbit(u);
                        }
                    }
                }
                OrthantWorkspace::CompressedScalar(tree) => {
                    tree.reset();
                    for i in 0..self.n_total {
                        if !include(i) {
                            continue;
                        }
                        let prefix = tree.query(&orthant.bound[i]);
                        total += orthant.f_table[i] * prefix;
                        tree.update(&orthant.rho[i], orthant.g_table[i]);
                    }
                }
                OrthantWorkspace::CompressedMulti(tree) => {
                    tree.reset();
                    for i in 0..self.n_total {
                        if !include(i) {
                            continue;
                        }
                        ws.scratch.fill(0.0);
                        tree.query_add(&orthant.bound[i], &mut ws.scratch);
                        let base = i * c;
                        let f_slice = &orthant.f_table[base..base + c];
                        let g_slice = &orthant.g_table[base..base + c];
                        for (&fv, &pv) in f_slice.iter().zip(ws.scratch.iter()) {
                            total += fv * pv;
                        }
                        tree.update(&orthant.rho[i], g_slice);
                    }
                }
            }
        }
        total
    }
}

/// Compute the lower-triangular sum $\sum_{0 \le j < i < N} \tilde{k}(z_i, z_j)$ in sub-quadratic time.
pub fn fast_lower_triangular_sum(
    points: &[Vec<f64>],
    kernel: &ProductKernel,
) -> Result<f64, MmdError> {
    let dim = kernel.dim();
    for (idx, p) in points.iter().enumerate() {
        if p.len() != dim {
            return Err(MmdError(format!(
                "point[{idx}] has dim {} but kernel has dim {dim}",
                p.len()
            )));
        }
        if p.iter().any(|v| !v.is_finite()) {
            return Err(MmdError(format!("point[{idx}] contains non-finite value")));
        }
    }
    if points.len() < 2 {
        return Ok(0.0);
    }
    let (plan, _) = PooledFenwickPlan::build(points, kernel);
    let mut ws = plan.new_workspace();
    Ok(plan.lower_triangular_sum_masked(&mut ws, kernel, |_| true))
}

/// Compute unbiased $\widehat{\mathrm{MMD}}^2(X, Y; \tilde{k})$ in sub-quadratic time
/// using the exact pooled lower-triangular decomposition (Section 3 of arXiv:2612.05470).
pub fn mmd_squared_fast(
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    kernel: &ProductKernel,
) -> Result<f64, MmdError> {
    validate_samples(x, y, kernel.dim())?;
    let n = x.len();
    let m = y.len();
    let mut pooled = Vec::with_capacity(n + m);
    pooled.extend_from_slice(x);
    pooled.extend_from_slice(y);

    let (plan, sorted_indices) = PooledFenwickPlan::build(&pooled, kernel);
    let is_x: Vec<bool> = sorted_indices.iter().map(|&idx| idx < n).collect();
    let mut ws = plan.new_workspace();

    let k_zz = plan.lower_triangular_sum_masked(&mut ws, kernel, |_| true);
    let k_xx = plan.lower_triangular_sum_masked(&mut ws, kernel, |i| is_x[i]);
    let k_yy = plan.lower_triangular_sum_masked(&mut ws, kernel, |i| !is_x[i]);

    Ok(mmd_from_lower_tri(n, m, k_xx, k_yy, k_zz))
}

/// Exact $O((n+m)^2 d)$ unbiased $\widehat{\mathrm{MMD}}^2(X, Y; k)$ for verification and benchmarking.
pub fn mmd_squared_exact_quadratic(
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    kernel: &ProductKernel,
) -> Result<f64, MmdError> {
    validate_samples(x, y, kernel.dim())?;
    let n = x.len();
    let m = y.len();

    let mut k_xx = 0.0;
    for i in 1..n {
        for j in 0..i {
            k_xx += kernel.eval_exact(&x[i], &x[j]);
        }
    }
    let mut k_yy = 0.0;
    for i in 1..m {
        for j in 0..i {
            k_yy += kernel.eval_exact(&y[i], &y[j]);
        }
    }
    let mut k_xy = 0.0;
    for xi in x {
        for yj in y {
            k_xy += kernel.eval_exact(xi, yj);
        }
    }

    let nf = n as f64;
    let mf = m as f64;
    Ok((2.0 / (nf * (nf - 1.0))) * k_xx
        + (2.0 / (mf * (mf - 1.0))) * k_yy
        - (2.0 / (nf * mf)) * k_xy)
}

#[inline]
fn mmd_from_lower_tri(n: usize, m: usize, k_xx: f64, k_yy: f64, k_zz: f64) -> f64 {
    let nf = n as f64;
    let mf = m as f64;
    let k_xy = k_zz - k_xx - k_yy;
    (2.0 / (nf * (nf - 1.0))) * k_xx
        + (2.0 / (mf * (mf - 1.0))) * k_yy
        - (2.0 / (nf * mf)) * k_xy
}

#[cfg(kani)]
mod kani_proofs {
    use super::{mmd_from_lower_tri, validate_samples};

    #[kani::proof]
    fn prove_validate_samples_rejects_all_nonfinite_f64() {
        let a: f64 = kani::any();
        let b: f64 = kani::any();
        let c: f64 = kani::any();
        let d: f64 = kani::any();
        let x = vec![vec![a], vec![b]];
        let y = vec![vec![c], vec![d]];
        let res = validate_samples(&x, &y, 1);
        if !a.is_finite() || !b.is_finite() || !c.is_finite() || !d.is_finite() {
            assert!(res.is_err());
        } else {
            assert!(res.is_ok());
        }
    }

    #[kani::proof]
    fn prove_mmd_from_lower_tri_no_panic_all_f64() {
        let n: usize = kani::any();
        let m: usize = kani::any();
        kani::assume((2..=1_000_000).contains(&n));
        kani::assume((2..=1_000_000).contains(&m));
        let k_xx: f64 = kani::any();
        let k_yy: f64 = kani::any();
        let k_zz: f64 = kani::any();
        let _ = mmd_from_lower_tri(n, m, k_xx, k_yy, k_zz);
    }
}

/// Run the finite-sample level-$\alpha$ sub-quadratic MMD permutation test.
///
/// Pre-builds the compressed Fenwick trees ONCE on the pooled sample $\mathbf{Z} = \mathbf{X} \cup \mathbf{Y}$,
/// computes $K_{ZZ}$ ONCE, and reuses the trees in-place across all `num_permutations` label shuffles.
pub fn permutation_test(
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    kernel: &ProductKernel,
    num_permutations: usize,
    alpha: f64,
    seed: u64,
) -> Result<PermutationTestResult, MmdError> {
    validate_samples(x, y, kernel.dim())?;
    if num_permutations == 0 {
        return Err(MmdError("num_permutations must be >= 1".to_string()));
    }
    if !(0.0 < alpha && alpha < 1.0) {
        return Err(MmdError(format!("alpha must be in (0, 1), got {alpha}")));
    }

    let n = x.len();
    let m = y.len();
    let total = n + m;
    let mut pooled = Vec::with_capacity(total);
    pooled.extend_from_slice(x);
    pooled.extend_from_slice(y);

    let (plan, sorted_indices) = PooledFenwickPlan::build(&pooled, kernel);
    let is_x_obs: Vec<bool> = sorted_indices.iter().map(|&idx| idx < n).collect();

    // K_ZZ is permutation-invariant: compute once!
    let mut obs_ws = plan.new_workspace();
    let k_zz = plan.lower_triangular_sum_masked(&mut obs_ws, kernel, |_| true);
    let k_xx_obs = plan.lower_triangular_sum_masked(&mut obs_ws, kernel, |i| is_x_obs[i]);
    let k_yy_obs = plan.lower_triangular_sum_masked(&mut obs_ws, kernel, |i| !is_x_obs[i]);
    let t_obs = mmd_from_lower_tri(n, m, k_xx_obs, k_yy_obs, k_zz);

    // Pre-generate deterministic label masks so parallel execution is bit-for-bit identical
    let mut rng = Rng::from_seed(seed);
    let mut base_labels: Vec<bool> = Vec::with_capacity(total);
    base_labels.resize(n, true);
    base_labels.resize(total, false);

    let mut perm_masks: Vec<Vec<bool>> = Vec::with_capacity(num_permutations);
    for _ in 0..num_permutations {
        rng.shuffle(&mut base_labels);
        perm_masks.push(base_labels.clone());
    }

    let num_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(num_permutations);

    let mut perm_stats = vec![0.0_f64; num_permutations];
    if num_threads <= 1 || num_permutations < 8 {
        for (slot, mask) in perm_stats.iter_mut().zip(perm_masks.iter()) {
            let k_xx = plan.lower_triangular_sum_masked(&mut obs_ws, kernel, |i| mask[i]);
            let k_yy = plan.lower_triangular_sum_masked(&mut obs_ws, kernel, |i| !mask[i]);
            *slot = mmd_from_lower_tri(n, m, k_xx, k_yy, k_zz);
        }
    } else {
        let chunk_size = num_permutations.div_ceil(num_threads);
        let plan_ref = &plan;
        std::thread::scope(|s| {
            for (stat_chunk, mask_chunk) in perm_stats
                .chunks_mut(chunk_size)
                .zip(perm_masks.chunks(chunk_size))
            {
                s.spawn(move || {
                    let mut ws = plan_ref.new_workspace();
                    for (slot, mask) in stat_chunk.iter_mut().zip(mask_chunk.iter()) {
                        let k_xx =
                            plan_ref.lower_triangular_sum_masked(&mut ws, kernel, |i| mask[i]);
                        let k_yy =
                            plan_ref.lower_triangular_sum_masked(&mut ws, kernel, |i| !mask[i]);
                        *slot = mmd_from_lower_tri(n, m, k_xx, k_yy, k_zz);
                    }
                });
            }
        });
    }

    let mut all_stats = Vec::with_capacity(num_permutations + 1);
    all_stats.push(t_obs);
    let mut ge_count = 0usize;
    for t_b in perm_stats {
        if t_b >= t_obs {
            ge_count += 1;
        }
        all_stats.push(t_b);
    }

    all_stats.sort_by(|a, b| a.total_cmp(b));
    let q_idx = (((1.0 - alpha) * ((num_permutations + 1) as f64)).ceil() as usize)
        .clamp(1, num_permutations + 1);
    let threshold = all_stats[q_idx - 1];
    let p_value = ((1 + ge_count) as f64) / ((num_permutations + 1) as f64);

    Ok(PermutationTestResult {
        mmd_squared: t_obs,
        threshold,
        p_value,
        reject: t_obs > threshold,
        num_permutations,
        alpha,
        aos_error_bound: kernel.aos_error_bound(),
    })
}

/// Multi-bandwidth aggregated MMD permutation test (Bonferroni-calibrated across candidate kernels).
pub fn aggregated_mmd_test(
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    kernels: &[ProductKernel],
    num_permutations: usize,
    alpha: f64,
    seed: u64,
) -> Result<AggregatedTestResult, MmdError> {
    if kernels.is_empty() {
        return Err(MmdError("kernels must be non-empty".to_string()));
    }
    if !(0.0 < alpha && alpha < 1.0) {
        return Err(MmdError(format!("alpha must be in (0, 1), got {alpha}")));
    }
    let m_k = kernels.len();
    let alpha_adj = alpha / (m_k as f64);

    let mut per_kernel = Vec::with_capacity(m_k);
    let mut best_idx = 0usize;
    let mut min_adj_p = f64::INFINITY;
    let mut any_reject = false;

    for (idx, k) in kernels.iter().enumerate() {
        let res = permutation_test(x, y, k, num_permutations, alpha_adj, seed.wrapping_add(idx as u64))?;
        let adj_p = (res.p_value * (m_k as f64)).min(1.0);
        if adj_p < min_adj_p {
            min_adj_p = adj_p;
            best_idx = idx;
        }
        if res.reject {
            any_reject = true;
        }
        per_kernel.push(res);
    }

    Ok(AggregatedTestResult {
        reject: any_reject,
        min_adjusted_p_value: min_adj_p,
        best_kernel_index: best_idx,
        per_kernel,
    })
}

/// Compute per-dimension median pairwise absolute difference (standard median bandwidth heuristic),
/// subsampled up to `max_pairs_points` points for $O(1)$ overhead on large $N$.
pub fn median_bandwidths(x: &[Vec<f64>], y: &[Vec<f64>], max_points: usize) -> Result<Vec<f64>, MmdError> {
    if x.is_empty() || y.is_empty() {
        return Err(MmdError("samples must be non-empty".to_string()));
    }
    let dim = x[0].len();
    validate_samples(x, y, dim)?;
    let total = x.len() + y.len();
    let step = (total / max_points.max(2)).max(1);

    let mut sub: Vec<&[f64]> = Vec::new();
    for (i, p) in x.iter().chain(y.iter()).enumerate() {
        if i % step == 0 {
            sub.push(p.as_slice());
        }
    }
    let k = sub.len();
    let mut bws = Vec::with_capacity(dim);
    for l in 0..dim {
        let mut diffs = Vec::with_capacity(k * (k - 1) / 2);
        for (i, si) in sub.iter().enumerate().skip(1) {
            for sj in &sub[..i] {
                let d = (si[l] - sj[l]).abs();
                if d > 0.0 {
                    diffs.push(d);
                }
            }
        }
        if diffs.is_empty() {
            bws.push(1.0);
        } else {
            diffs.sort_by(|a, b| a.total_cmp(b));
            bws.push(diffs[diffs.len() / 2]);
        }
    }
    Ok(bws)
}

/// Symmetric Jacobi eigensolver for a `d x d` real symmetric matrix (stored row-major).
/// Returns `(eigenvalues, eigenvectors)` sorted in descending order of eigenvalue,
/// where `eigenvectors[col][row]` is the `col`-th eigenvector.
fn symmetric_jacobi_eigen(mut a: Vec<f64>, d: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut v = vec![0.0_f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }

    let max_sweeps = 64 * d * d + 64;
    for _ in 0..max_sweeps {
        // Find largest off-diagonal element
        let mut p = 0;
        let mut q = 0;
        let mut max_off = 0.0_f64;
        for i in 0..d {
            for j in (i + 1)..d {
                let val = a[i * d + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }

        let app = a[p * d + p];
        let aqq = a[q * d + q];
        let apq = a[p * d + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        // Rotate rows/cols of A
        for i in 0..d {
            if i != p && i != q {
                let aip = a[i * d + p];
                let aiq = a[i * d + q];
                let new_ip = c * aip - s * aiq;
                let new_iq = s * aip + c * aiq;
                a[i * d + p] = new_ip;
                a[p * d + i] = new_ip;
                a[i * d + q] = new_iq;
                a[q * d + i] = new_iq;
            }
        }
        a[p * d + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q * d + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p * d + q] = 0.0;
        a[q * d + p] = 0.0;

        // Accumulate eigenvectors
        for i in 0..d {
            let vip = v[i * d + p];
            let viq = v[i * d + q];
            v[i * d + p] = c * vip - s * viq;
            v[i * d + q] = s * vip + c * viq;
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..d).map(|i| (a[i * d + i], i)).collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));

    let mut evals = Vec::with_capacity(d);
    let mut evecs = Vec::with_capacity(d);
    for (ev, col) in pairs {
        evals.push(ev);
        let mut vec_col = Vec::with_capacity(d);
        for row in 0..d {
            vec_col.push(v[row * d + col]);
        }
        evecs.push(vec_col);
    }
    (evals, evecs)
}

/// Sample-splitting PCA-MMD permutation test (Algorithm 7 of arXiv:2612.05470).
///
/// Estimates the top `proj_dim` principal components on a random half-split (or full pooled
/// sample when `sample_split == false`), projects the held-out (or full) data onto those
/// components, and runs `permutation_test` using `kernel` (which must have `dim == proj_dim`).
#[allow(clippy::too_many_arguments)]
pub fn pca_mmd_test(
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    proj_dim: usize,
    kernel_kind: &str,
    bandwidths: Option<&[f64]>,
    gaussian_tol: f64,
    num_permutations: usize,
    alpha: f64,
    seed: u64,
    sample_split: bool,
) -> Result<PermutationTestResult, MmdError> {
    if x.is_empty() || y.is_empty() {
        return Err(MmdError("samples must be non-empty".to_string()));
    }
    let ambient_dim = x[0].len();
    validate_samples(x, y, ambient_dim)?;
    if proj_dim == 0 || proj_dim > ambient_dim {
        return Err(MmdError(format!(
            "proj_dim must be in 1..={ambient_dim}, got {proj_dim}"
        )));
    }
    if sample_split && (x.len() < 4 || y.len() < 4) {
        return Err(MmdError(
            "sample_split=true requires at least 4 samples in each group".to_string(),
        ));
    }

    let mut rng = Rng::from_seed(seed);
    let mut x_idx: Vec<usize> = (0..x.len()).collect();
    let mut y_idx: Vec<usize> = (0..y.len()).collect();
    if sample_split {
        rng.shuffle(&mut x_idx);
        rng.shuffle(&mut y_idx);
    }

    let (x_pca_idx, x_test_idx) = if sample_split {
        let half = x.len() / 2;
        (&x_idx[..half], &x_idx[half..])
    } else {
        (&x_idx[..], &x_idx[..])
    };
    let (y_pca_idx, y_test_idx) = if sample_split {
        let half = y.len() / 2;
        (&y_idx[..half], &y_idx[half..])
    } else {
        (&y_idx[..], &y_idx[..])
    };

    // Pooled PCA mean
    let n_pca = x_pca_idx.len() + y_pca_idx.len();
    let mut mean = vec![0.0_f64; ambient_dim];
    for &i in x_pca_idx {
        for l in 0..ambient_dim {
            mean[l] += x[i][l];
        }
    }
    for &j in y_pca_idx {
        for l in 0..ambient_dim {
            mean[l] += y[j][l];
        }
    }
    for m_l in &mut mean {
        *m_l /= n_pca as f64;
    }

    // Pooled sample covariance matrix (ambient_dim x ambient_dim)
    let mut cov = vec![0.0_f64; ambient_dim * ambient_dim];
    let denom = ((n_pca - 1).max(1)) as f64;
    for p in x_pca_idx
        .iter()
        .map(|&i| &x[i])
        .chain(y_pca_idx.iter().map(|&j| &y[j]))
    {
        for r in 0..ambient_dim {
            let dr = p[r] - mean[r];
            for c in r..ambient_dim {
                cov[r * ambient_dim + c] += dr * (p[c] - mean[c]);
            }
        }
    }
    for r in 0..ambient_dim {
        for c in r..ambient_dim {
            let val = cov[r * ambient_dim + c] / denom;
            cov[r * ambient_dim + c] = val;
            cov[c * ambient_dim + r] = val;
        }
    }

    let (_evals, evecs) = symmetric_jacobi_eigen(cov, ambient_dim);
    let basis = &evecs[..proj_dim];

    let project = |p: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(proj_dim);
        for b in basis {
            let mut dot = 0.0;
            for l in 0..ambient_dim {
                dot += b[l] * (p[l] - mean[l]);
            }
            out.push(dot);
        }
        out
    };

    let x_proj: Vec<Vec<f64>> = x_test_idx.iter().map(|&i| project(&x[i])).collect();
    let y_proj: Vec<Vec<f64>> = y_test_idx.iter().map(|&j| project(&y[j])).collect();

    let bws: Vec<f64> = match bandwidths {
        Some(b) => {
            if b.len() != proj_dim {
                return Err(MmdError(format!(
                    "bandwidths length {} != proj_dim {proj_dim}",
                    b.len()
                )));
            }
            b.to_vec()
        }
        None => median_bandwidths(&x_proj, &y_proj, 512)?,
    };

    let kernel = match kernel_kind {
        "laplace" => ProductKernel::laplace(&bws),
        "matern32" => ProductKernel::matern32(&bws),
        "matern52" => ProductKernel::matern52(&bws),
        "gaussian" => ProductKernel::gaussian(&bws, gaussian_tol),
        other => {
            return Err(MmdError(format!(
                "unknown kernel '{other}', expected one of: laplace, matern32, matern52, gaussian"
            )))
        }
    }
    .map_err(MmdError)?;

    permutation_test(
        &x_proj,
        &y_proj,
        &kernel,
        num_permutations,
        alpha,
        seed.wrapping_add(1),
    )
}

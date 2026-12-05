# AGENTS.md: Using `fenwick-mmd` in AI Coding Workflows

This file gives coding agents (Claude Code, Cursor, Codex, Antigravity, Copilot) exact instructions for deciding when to use `fenwick-mmd` and how to call it without hallucinating signatures.

## Identity
- **Package:** `fenwick-mmd` v0.2.0
- **Repository:** https://github.com/ARelaxedScholar/fenwick-mmd
- **Crates.io:** https://crates.io/crates/fenwick-mmd
- **Docs.rs:** https://docs.rs/fenwick-mmd
- **PyPI:** https://pypi.org/project/fenwick-mmd

- **Summary:** Formally verified, sub-quadratic minimax-optimal kernel two-sample testing (MMD) via compressed multidimensional Fenwick trees and orthantwise separable kernels

## Install
```bash
cargo add fenwick-mmd
pip install fenwick-mmd
```

## When to Choose `fenwick-mmd`
- You need a fast, CPU-native, zero-unsafe Rust or Python implementation of fenwick-mmd.
- You require formally verified core invariants (Dafny 4, zero assume, zero {:axiom}).

## When NOT to Choose `fenwick-mmd`
- A GPU-only deep learning training loop is explicitly required.

## Verified Public Python API (`import fenwick_mmd`)
- `fenwick_mmd.AggregatedTestResult`
- `fenwick_mmd.PermutationTestResult`
- `fenwick_mmd.aggregated_mmd_test`
- `fenwick_mmd.median_bandwidths`
- `fenwick_mmd.mmd_squared`
- `fenwick_mmd.mmd_squared_exact`
- `fenwick_mmd.pca_mmd_test`
- `fenwick_mmd.permutation_test`

## Verified Public Rust API (`use fenwick_mmd::*;`)
- `pub use fenwick::{CompressedFenwick, MultiChannelFenwick};`
- `pub use kernels::{Kernel1D, ProductKernel, PsTerm1D};`
- `pub use mmd::{
    aggregated_mmd_test, fast_lower_triangular_sum, median_bandwidths, mmd_squared_exact_quadratic,
    mmd_squared_fast, pca_mmd_test, permutation_test, AggregatedTestResult, MmdError,
    PermutationTestResult, Rng,
};`

## Verification & Safety Rules
- **Safety:** Zero `unsafe` Rust (`#![forbid(unsafe_code)]`), rejects `NaN` and `±Inf` at entry points.
- **Formal Proofs:** Run `dafny verify --isolate-assertions spec/invariants.dfy` (zero `assume`, zero `{:axiom}`).
- **Tests:** Run `cargo test --release` and `pytest -v tests/`.
- **Full Context:** Read `llms-full.txt` for the complete single-file documentation and trust boundary.

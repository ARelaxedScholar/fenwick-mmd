#![forbid(unsafe_code)]
//! # `fenwick-mmd`
//!
//! Formally verified, sub-quadratic minimax-optimal kernel two-sample testing (MMD)
//! via compressed multidimensional Fenwick trees and orthantwise separable kernels.
//!
//! Based on Choi, Pandey, & Sarkar (2026), *"Minimax-Optimal Kernel Two-sample Testing
//! in Sub-quadratic Time"* ([arXiv:2612.05470](https://arxiv.org/abs/2612.05470)).

pub mod fenwick;
pub mod kernels;
pub mod mmd;

#[cfg(feature = "python")]
mod python;

pub use fenwick::{CompressedFenwick, MultiChannelFenwick};
pub use kernels::{Kernel1D, ProductKernel, PsTerm1D};
pub use mmd::{
    aggregated_mmd_test, fast_lower_triangular_sum, median_bandwidths, mmd_squared_exact_quadratic,
    mmd_squared_fast, pca_mmd_test, permutation_test, AggregatedTestResult, MmdError,
    PermutationTestResult, Rng,
};

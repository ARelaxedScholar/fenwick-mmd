use fenwick_mmd::{
    aggregated_mmd_test, fast_lower_triangular_sum, median_bandwidths, mmd_squared_exact_quadratic,
    mmd_squared_fast, pca_mmd_test, permutation_test, CompressedFenwick, Kernel1D, ProductKernel,
    Rng,
};

fn normal_pair(rng: &mut Rng) -> (f64, f64) {
    let u1 = ((rng.next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
    let u2 = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = 2.0 * std::f64::consts::PI * u2;
    (r * theta.cos(), r * theta.sin())
}

fn sample_gaussian(n: usize, dim: usize, mean_shift: f64, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Rng::from_seed(seed);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut p = Vec::with_capacity(dim);
        let mut i = 0;
        while i < dim {
            let (z1, z2) = normal_pair(&mut rng);
            p.push(z1 + if i == 0 { mean_shift } else { 0.0 });
            if i + 1 < dim {
                p.push(z2);
            }
            i += 2;
        }
        out.push(p);
    }
    out
}

#[test]
fn compressed_fenwick_3d_matches_naive_box_sum() {
    let points = vec![
        vec![2, 8, 5],
        vec![4, 1, 7],
        vec![7, 6, 2],
        vec![9, 3, 9],
        vec![12, 5, 4],
        vec![7, 6, 2], // duplicate coordinate test
    ];
    let values = [1.5, -2.0, 3.25, 4.0, 5.5, 0.75];
    let mut tree = CompressedFenwick::build(&points, 3);
    for (p, &v) in points.iter().zip(values.iter()) {
        tree.update(p, v);
    }
    // Paper Appendix E.4 example: query (12, 6, 6) should sum (7,6,2) [3.25 + 0.75] and (12,5,4) [5.5]
    let got = tree.query(&[12, 6, 6]);
    let expected = 3.25 + 0.75 + 5.5;
    assert!((got - expected).abs() < 1e-12, "got={got}, expected={expected}");

    // Reset and verify zero
    tree.reset();
    assert_eq!(tree.query(&[12, 12, 12]), 0.0);
}

#[test]
fn exact_match_laplace_1d_2d_3d_including_ties() {
    for dim in [1usize, 2, 3] {
        let mut x = sample_gaussian(60, dim, 0.0, 100 + dim as u64);
        let mut y = sample_gaussian(55, dim, 0.4, 200 + dim as u64);
        // Inject exact duplicate ties across coordinates
        x[5] = x[0].clone();
        y[3][0] = x[0][0];
        let bws = vec![0.8; dim];
        let k = ProductKernel::laplace(&bws).unwrap();

        let fast = mmd_squared_fast(&x, &y, &k).unwrap();
        let exact = mmd_squared_exact_quadratic(&x, &y, &k).unwrap();
        assert!(
            (fast - exact).abs() < 1e-11,
            "dim={dim} Laplace mismatch: fast={fast}, exact={exact}"
        );
    }
}

#[test]
fn exact_match_matern32_and_matern52_2d() {
    let x = sample_gaussian(50, 2, 0.0, 301);
    let y = sample_gaussian(50, 2, 0.35, 302);

    let k32 = ProductKernel::matern32(&[1.1, 0.9]).unwrap();
    let f32 = mmd_squared_fast(&x, &y, &k32).unwrap();
    let e32 = mmd_squared_exact_quadratic(&x, &y, &k32).unwrap();
    assert!(
        (f32 - e32).abs() < 1e-11,
        "Matern32 mismatch: fast={f32}, exact={e32}"
    );

    let k52 = ProductKernel::matern52(&[1.1, 0.9]).unwrap();
    let f52 = mmd_squared_fast(&x, &y, &k52).unwrap();
    let e52 = mmd_squared_exact_quadratic(&x, &y, &k52).unwrap();
    assert!(
        (f52 - e52).abs() < 1e-10,
        "Matern52 mismatch: fast={f52}, exact={e52}"
    );
}

#[test]
fn gaussian_aps_respects_lemma1_4delta_bound() {
    let x = sample_gaussian(60, 2, 0.0, 401);
    let y = sample_gaussian(60, 2, 0.5, 402);
    let k = ProductKernel::gaussian(&[1.0, 1.2], 1e-4).unwrap();

    let fast = mmd_squared_fast(&x, &y, &k).unwrap();
    let exact = mmd_squared_exact_quadratic(&x, &y, &k).unwrap();
    let delta = k.aos_error_bound();
    let err = (fast - exact).abs();
    assert!(
        err <= 4.0 * delta + 1e-10,
        "Gaussian AOS error {err:.3e} exceeded Lemma 1 bound 4*delta={:.3e}",
        4.0 * delta
    );
    assert!(err < 1e-4, "Gaussian error too large: {err:.3e}");
}

#[test]
fn mixed_product_kernel_exact_match() {
    let x = sample_gaussian(40, 2, 0.0, 501);
    let y = sample_gaussian(45, 2, 0.3, 502);
    let k = ProductKernel::new(vec![
        Kernel1D::Laplace { bandwidth: 1.0 },
        Kernel1D::Matern32 { bandwidth: 1.3 },
    ])
    .unwrap();
    let fast = mmd_squared_fast(&x, &y, &k).unwrap();
    let exact = mmd_squared_exact_quadratic(&x, &y, &k).unwrap();
    assert!((fast - exact).abs() < 1e-11);
}

#[test]
fn permutation_test_null_and_alternative() {
    // Under H1 (clear mean shift), must reject
    let x1 = sample_gaussian(200, 2, 0.0, 601);
    let y1 = sample_gaussian(200, 2, 0.6, 602);
    let bws = median_bandwidths(&x1, &y1, 256).unwrap();
    let k = ProductKernel::laplace(&bws).unwrap();
    let res1 = permutation_test(&x1, &y1, &k, 199, 0.05, 777).unwrap();
    assert!(res1.reject, "Expected rejection under H1, got {res1:?}");
    assert!(res1.p_value <= 0.05);

    // Under H0 (identical distribution), should not reject on this seed
    let x0 = sample_gaussian(200, 2, 0.0, 701);
    let y0 = sample_gaussian(200, 2, 0.0, 702);
    let res0 = permutation_test(&x0, &y0, &k, 199, 0.05, 888).unwrap();
    assert!(!res0.reject, "Unexpected rejection under H0: {res0:?}");
}

#[test]
fn aggregated_and_pca_mmd_detect_latent_shift() {
    // 20D ambient space with 2D shifted signal + isotropic noise
    let mut x = sample_gaussian(180, 20, 0.0, 801);
    let mut y = sample_gaussian(180, 20, 0.0, 802);
    for p in &mut x {
        p[0] *= 3.0;
        p[1] *= 3.0;
    }
    for p in &mut y {
        p[0] = p[0] * 3.0 + 1.8;
        p[1] = p[1] * 3.0 - 1.2;
    }
    let pca_res = pca_mmd_test(&x, &y, 2, "laplace", None, 1e-4, 199, 0.05, 999, true).unwrap();
    assert!(pca_res.reject, "PCA-MMD failed to detect 2D latent shift: {pca_res:?}");

    // Aggregated test in 1D
    let xa = sample_gaussian(150, 1, 0.0, 901);
    let ya = sample_gaussian(150, 1, 0.5, 902);
    let kernels = vec![
        ProductKernel::laplace(&[0.25]).unwrap(),
        ProductKernel::laplace(&[1.0]).unwrap(),
        ProductKernel::laplace(&[4.0]).unwrap(),
    ];
    let agg = aggregated_mmd_test(&xa, &ya, &kernels, 199, 0.05, 1001).unwrap();
    assert!(agg.reject, "Aggregated test failed to reject: {agg:?}");
}

#[test]
fn overflow_safe_extreme_outliers() {
    let x = vec![vec![-1e6], vec![0.0], vec![1e6], vec![2.0]];
    let y = vec![vec![-1e6 + 0.1], vec![0.2], vec![1e6 - 0.1], vec![2.1]];
    let k = ProductKernel::laplace(&[1.0]).unwrap();
    let fast = mmd_squared_fast(&x, &y, &k).unwrap();
    let exact = mmd_squared_exact_quadratic(&x, &y, &k).unwrap();
    assert!(fast.is_finite());
    assert!((fast - exact).abs() < 1e-12);

    let lt = fast_lower_triangular_sum(&x, &k).unwrap();
    assert!(lt.is_finite());
}

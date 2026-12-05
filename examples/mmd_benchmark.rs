use std::time::Instant;

use fenwick_mmd::{
    mmd_squared_exact_quadratic, mmd_squared_fast, permutation_test, ProductKernel, Rng,
};

fn normal_pair(rng: &mut Rng) -> (f64, f64) {
    let u1 = ((rng.next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
    let u2 = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = 2.0 * std::f64::consts::PI * u2;
    (r * theta.cos(), r * theta.sin())
}

fn gen_data(n: usize, dim: usize, shift: f64, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Rng::from_seed(seed);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut p = Vec::with_capacity(dim);
        let mut i = 0;
        while i < dim {
            let (z1, z2) = normal_pair(&mut rng);
            p.push(z1 + if i == 0 { shift } else { 0.0 });
            if i + 1 < dim {
                p.push(z2);
            }
            i += 2;
        }
        out.push(p);
    }
    out
}

fn main() {
    println!("=== fenwick-mmd Benchmark (Exact O(N^2) vs Sub-quadratic Compressed Fenwick) ===");
    println!(
        "{:<10} {:>6} {:>6} {:>12} {:>12} {:>10} {:>12}",
        "Kernel", "Dim", "n=m", "Exact (ms)", "Fenwick (ms)", "Speedup", "Abs Err"
    );

    for &(dim, n) in &[(1usize, 2000usize), (1, 5000), (2, 2000), (2, 5000), (3, 2000)] {
        let x = gen_data(n, dim, 0.0, 11);
        let y = gen_data(n, dim, 0.15, 22);
        let k = ProductKernel::laplace(&vec![1.0; dim]).unwrap();

        let t0 = Instant::now();
        let exact = mmd_squared_exact_quadratic(&x, &y, &k).unwrap();
        let dt_exact = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let fast = mmd_squared_fast(&x, &y, &k).unwrap();
        let dt_fast = t1.elapsed().as_secs_f64() * 1e3;

        println!(
            "{:<10} {:>6} {:>6} {:>12.2} {:>12.2} {:>9.1}x {:>12.2e}",
            "Laplace",
            dim,
            n,
            dt_exact,
            dt_fast,
            dt_exact / dt_fast,
            (fast - exact).abs()
        );
    }

    // Also benchmark full B=99 permutation test at n=m=2000 (N=4000) in 2D
    let x = gen_data(2000, 2, 0.0, 33);
    let y = gen_data(2000, 2, 0.12, 44);
    let k = ProductKernel::laplace(&[1.0, 1.0]).unwrap();
    let t0 = Instant::now();
    let res = permutation_test(&x, &y, &k, 99, 0.05, 55).unwrap();
    let dt_perm = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "\n2D Laplace Permutation Test (n=m=2000, N=4000, B=99): {:.1} ms | mmd^2={:.6e} | p={:.4} | reject={}",
        dt_perm, res.mmd_squared, res.p_value, res.reject
    );
}

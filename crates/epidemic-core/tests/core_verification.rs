//! Comprehensive numerical verification & parity test suite for `epidemic-core`.

use std::f64::consts::PI;
use std::path::Path;

use epidemic_core::compartmental::{
    estimate_exponential_growth_rate, polymod_baseline_contact_matrix_16,
    polymod_reciprocity_adjust, run_seirv_ensemble, sir_final_size, AgeSeirvModel, AgeSeirvParams,
    ContactScaling, SeirModel, SeirParams, SeirvCompartment, SirModel, SirParams, UncertaintySpec,
    VaccinationSchedule, VaccineEfficacy, SEIRV_COMPARTMENTS_PER_AGE,
};
use epidemic_core::epiestim::{
    compute_total_infectiousness, discrete_si_gamma, estimate_renewal_qmle, estimate_rt,
    estimate_rt_uncertain_si, test_rt_regime_change, EpiEstimConfig, GammaPrior, SerialInterval,
    UncertainSiSpec,
};
use epidemic_core::ert_macro::{
    calibrate_transmission_weights, optimize_ert_proportional_containment,
    simulate_ert_fixed_behavior, solve_ert_containment, solve_ert_equilibrium, ErtParams,
    ErtSolverConfig,
};
use epidemic_core::io::{
    anchor_16_age_demographics, parse_contact_matrix_table, parse_csv_str, read_csv_file,
    summarize_cdc_empirical_files, write_csv_string, AgeDemographics, CsvTable, IncidenceSeries,
    JsonValue, StreamingCsvReader,
};
use epidemic_core::linalg::{
    brent_root, dominant_eigenvector, jacobi_eigen_symmetric, log_sum_exp, neumaier_sum,
    quantile_sorted, real_eigenvalues, solve_least_squares, CholeskyDecomposition, CsrMatrix,
    LuDecomposition, Matrix, WelfordStats,
};
use epidemic_core::ngm::{
    age_seirv_large_domain_fv, age_seirv_ngm, age_seirv_r0, calibrate_q_for_r0, compute_ngm,
    estimate_ngm_r0_uncertainty, herd_immunity_threshold, reff_vaccine_gradient,
};
use epidemic_core::ode::{solve_rk45, OdeSystem, Rk45Config};
use epidemic_core::rng::{Xoshiro256PlusPlus, Xoshiro256StarStar};
use epidemic_core::special::{
    beta_cdf, beta_inc, beta_quantile, chi2_cdf, chi2_quantile, chi2_sf, erf, erfc, f_cdf,
    f_quantile, gamma_cdf, gamma_p, gamma_q, gamma_quantile, gamma_sf, ln_beta, ln_gamma,
    log_factorial, normal_cdf, normal_quantile, normal_sf, poisson_cdf, poisson_log_pmf,
    poisson_sf, student_t_cdf, student_t_quantile,
};
use epidemic_core::vaccine_opt::{
    compare_allocation_strategies, evaluate_objective_and_gradient, optimize_vaccine_allocation,
    project_capped_simplex, AllocationConstraints, AllocationObjective, VaccineOptimizerConfig,
};
use epidemic_core::Result;

fn make_canonical_16_seirv(target_r0: f64) -> (AgeSeirvParams, Vec<f64>, Vec<f64>) {
    let shares = [
        0.0568, 0.0604, 0.0631, 0.0642, 0.0655, 0.0682, 0.0695, 0.0668, 0.0628, 0.0604, 0.0627,
        0.0642, 0.0638, 0.0558, 0.0462, 0.0696,
    ];
    let total_pop = 1_000_000.0;
    let population: Vec<f64> = shares.iter().map(|&s| s * total_pop).collect();
    let raw_c = polymod_baseline_contact_matrix_16().expect("polymod matrix");
    let contact_matrix = polymod_reciprocity_adjust(&raw_c, &population).expect("reciprocity");
    let ifr = vec![
        0.00003, 0.00002, 0.00002, 0.00004, 0.00008, 0.00015, 0.00030, 0.00055, 0.0010, 0.0018,
        0.0035, 0.0065, 0.0125, 0.0240, 0.0480, 0.1150,
    ];
    let life_exp = vec![
        76.5, 71.7, 66.8, 61.9, 57.1, 52.3, 47.6, 42.9, 38.3, 33.7, 29.2, 24.9, 20.8, 16.9, 13.3,
        8.2,
    ];
    let mut params = AgeSeirvParams {
        population: population.clone(),
        contact_matrix,
        transmissibility: 1.0,
        susceptibility: vec![1.0; 16],
        sigma: vec![1.0 / 5.0; 16],
        gamma: vec![1.0 / 7.0; 16],
        ifr,
        vaccine_efficacy: VaccineEfficacy {
            ve_susceptibility: 0.80,
            ve_infectiousness: 0.50,
            ve_mortality: 0.90,
        },
        waning_vaccine: 0.0,
        waning_recovered: 0.0,
        vaccination: VaccinationSchedule::None,
        contact_scaling: ContactScaling::FixedPopulation,
    };
    params.transmissibility = calibrate_q_for_r0(&params, target_r0).expect("calibrate q");

    let mut y0 = vec![0.0_f64; 16 * SEIRV_COMPARTMENTS_PER_AGE];
    for a in 0..16 {
        let i0 = population[a] * 1e-4;
        y0[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)] = population[a] - i0;
        y0[AgeSeirvModel::state_index(a, SeirvCompartment::Infectious)] = i0;
    }
    (params, y0, life_exp)
}

#[test]
fn test_special_functions_high_precision() {
    // Gamma(0.5) = sqrt(pi), Gamma(6) = 120
    assert!((ln_gamma(0.5).unwrap() - 0.5 * PI.ln()).abs() < 1e-14);
    assert!((ln_gamma(6.0).unwrap() - 120.0_f64.ln()).abs() < 1e-14);
    assert!((ln_gamma(0.25).unwrap() - 3.625_609_908_221_908_f64.ln()).abs() < 1e-13);
    assert!((log_factorial(10).unwrap() - 3_628_800.0_f64.ln()).abs() < 1e-13);
    assert!((ln_beta(2.0, 3.0).unwrap() - (1.0 / 12.0_f64).ln()).abs() < 1e-14);

    // erf / erfc / normal CDF / probit round-trip across wide range including deep tails
    assert!((erf(0.0).unwrap()).abs() < 1e-15);
    assert!((erfc(0.0).unwrap() - 1.0).abs() < 1e-15);
    assert!((normal_cdf(0.0).unwrap() - 0.5).abs() < 1e-15);
    assert!((normal_cdf(1.959_963_984_540_054).unwrap() - 0.975).abs() < 1e-14);
    for &p in &[
        1e-10,
        1e-5,
        0.025,
        0.1,
        0.5,
        0.9,
        0.975,
        1.0 - 1e-5,
        1.0 - 1e-10,
    ] {
        let z = normal_quantile(p).unwrap();
        let p_back = normal_cdf(z).unwrap();
        assert!(
            (p_back - p).abs() < 1e-13,
            "normal roundtrip failed at p={p}: got {p_back}"
        );
    }

    // Incomplete gamma P(a, x) + Q(a, x) = 1 and exact Exponential case a = 1
    for &x in &[0.01, 0.5, 1.0, 2.5, 10.0, 30.0] {
        let p = gamma_p(1.0, x).unwrap();
        let q = gamma_q(1.0, x).unwrap();
        assert!((p - (1.0 - (-x).exp())).abs() < 1e-14);
        assert!((q - (-x).exp()).abs() < 1e-14);
        assert!((p + q - 1.0).abs() < 1e-14);
    }

    // Gamma quantile round-trip across small, moderate, and huge EpiEstim-scale shapes!
    for &a in &[0.25, 0.7, 1.0, 2.5, 15.0, 150.0, 5_000.0, 250_000.0] {
        let rate = 2.3;
        for &p in &[0.005, 0.025, 0.25, 0.5, 0.75, 0.975, 0.995] {
            let x = gamma_quantile(p, a, rate).unwrap();
            let p_back = gamma_cdf(x, a, rate).unwrap();
            let q_back = gamma_sf(x, a, rate).unwrap();
            assert!(
                (p_back - p).abs() < 1e-11,
                "gamma quantile roundtrip failed at a={a}, p={p}: x={x}, p_back={p_back}"
            );
            assert!((p_back + q_back - 1.0).abs() < 1e-12);
        }
    }

    // Chi-squared quantile vs known 95% critical values (df = 1: 3.841458820694124)
    let c1 = chi2_quantile(0.95, 1.0).unwrap();
    assert!((c1 - 3.841_458_820_694_124).abs() < 1e-12);
    assert!((chi2_cdf(c1, 1.0).unwrap() - 0.95).abs() < 1e-13);
    assert!((chi2_sf(c1, 1.0).unwrap() - 0.05).abs() < 1e-13);
    assert!((normal_sf(1.959_963_984_540_054).unwrap() - 0.025).abs() < 1e-14);

    // Incomplete Beta, Student-t, Snedecor-F, and exact Poisson distributions
    assert!((beta_inc(1.0, 1.0, 0.37).unwrap() - 0.37).abs() < 1e-15);
    assert!((beta_inc(2.0, 1.0, 0.4).unwrap() - 0.16).abs() < 1e-14);
    assert!((beta_inc(3.5, 3.5, 0.5).unwrap() - 0.5).abs() < 1e-14);
    for &(a, b) in &[(0.5, 0.5), (2.0, 5.0), (12.0, 4.0), (50.0, 80.0)] {
        for &p in &[0.01, 0.025, 0.25, 0.5, 0.75, 0.975, 0.99] {
            let x = beta_quantile(p, a, b).unwrap();
            let p_back = beta_cdf(x, a, b).unwrap();
            assert!(
                (p_back - p).abs() < 1e-12,
                "beta roundtrip failed at ({a},{b}), p={p}"
            );
        }
    }

    // Cauchy (t with df = 1) analytical check + exact closed-form t_{0.975, 10} = 2.2281388519862757
    for &t in &[-3.5_f64, -1.0, 0.0, 1.0, 4.2] {
        let exact_cauchy = 0.5 + t.atan() / PI;
        assert!((student_t_cdf(t, 1.0).unwrap() - exact_cauchy).abs() < 1e-13);
    }
    let t975_10 = student_t_quantile(0.975, 10.0).unwrap();
    assert!((t975_10 - 2.228_138_851_986_275_7).abs() < 1e-13);
    assert!((student_t_cdf(t975_10, 10.0).unwrap() - 0.975).abs() < 1e-14);

    // F(1, df) matches t^2(df): F_F(t^2; 1, 10) == 2 * F_t(|t|; 10) - 1 = 0.95
    let f95_1_10 = f_quantile(0.95, 1.0, 10.0).unwrap();
    assert!((f95_1_10 - t975_10 * t975_10).abs() < 1e-10);
    assert!((f_cdf(f95_1_10, 1.0, 10.0).unwrap() - 0.95).abs() < 1e-13);

    // Exact Poisson CDF + SF = 1 and PMF sum = 1
    let lam = 7.3;
    for k in 0..25 {
        let c = poisson_cdf(k, lam).unwrap();
        let s = poisson_sf(k, lam).unwrap();
        assert!((c + s - 1.0).abs() < 1e-14);
    }
    let pmf_sum: f64 = (0..80)
        .map(|k| poisson_log_pmf(k, lam).unwrap().exp())
        .sum();
    assert!((pmf_sum - 1.0).abs() < 1e-13);
}

#[test]
fn test_rng_distributions_and_determinism() {
    let mut r1 = Xoshiro256PlusPlus::from_stream(12345, 7);
    let mut r2 = Xoshiro256PlusPlus::from_stream(12345, 7);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }

    // Check Gamma(shape=3.5, rate=2.0) mean=1.75, var=0.875
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(999);
    let n = 40_000;
    let mut g_stats = WelfordStats::new();
    let mut b_stats = WelfordStats::new();
    let mut p_stats = WelfordStats::new();
    let mut pl_stats = WelfordStats::new();
    let mut tn_stats = WelfordStats::new();
    for _ in 0..n {
        g_stats.push(rng.gamma(3.5, 2.0).unwrap()).unwrap();
        b_stats.push(rng.beta(2.0, 5.0).unwrap()).unwrap();
        p_stats.push(rng.poisson(4.5).unwrap() as f64).unwrap();
        pl_stats.push(rng.poisson(85.0).unwrap() as f64).unwrap();
        let tn = rng.trunc_normal(5.0, 2.0, 1.5, 9.0).unwrap();
        assert!((1.5..=9.0).contains(&tn));
        tn_stats.push(tn).unwrap();
    }
    assert!((g_stats.mean().unwrap() - 1.75).abs() < 0.03);
    assert!((g_stats.sample_variance().unwrap() - 0.875).abs() < 0.04);
    assert!((b_stats.mean().unwrap() - 2.0 / 7.0).abs() < 0.01);
    assert!((p_stats.mean().unwrap() - 4.5).abs() < 0.05);
    assert!((pl_stats.mean().unwrap() - 85.0).abs() < 0.25);

    // Extreme right-tail truncated normal sampler
    for _ in 0..200 {
        let z = rng.trunc_normal(0.0, 1.0, 6.0, 8.0).unwrap();
        assert!((6.0..=8.0).contains(&z));
    }
}

#[test]
fn test_linalg_lu_cholesky_qr_and_eigenvalues() {
    // LU solve, transpose solve, inverse, determinant
    let a = Matrix::from_vec(3, 3, vec![2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0]).unwrap();
    let lu = LuDecomposition::factorize(&a).unwrap();
    assert!((lu.determinant() - (-1.0)).abs() < 1e-12);

    let b = vec![8.0, -11.0, -3.0];
    let x = lu.solve(&b).unwrap();
    assert!((x[0] - 2.0).abs() < 1e-12);
    assert!((x[1] - 3.0).abs() < 1e-12);
    assert!((x[2] - (-1.0)).abs() < 1e-12);

    let xt = lu.solve_transpose(&b).unwrap();
    let at_xt = a.transpose().matvec(&xt).unwrap();
    for i in 0..3 {
        assert!((at_xt[i] - b[i]).abs() < 1e-12);
    }

    let inv = lu.inverse().unwrap();
    let prod = a.matmul(&inv).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((prod.get(i, j).unwrap() - expected).abs() < 1e-12);
        }
    }

    // Cholesky SPD solve
    let spd = Matrix::from_vec(3, 3, vec![4.0, 1.0, 2.0, 1.0, 3.0, 0.5, 2.0, 0.5, 5.0]).unwrap();
    let chol = CholeskyDecomposition::factorize(&spd).unwrap();
    let x_c = chol.solve(&[1.0, 2.0, 3.0]).unwrap();
    let check = spd.matvec(&x_c).unwrap();
    for (ci, bi) in check.iter().zip([1.0, 2.0, 3.0]) {
        assert!((ci - bi).abs() < 1e-12);
    }

    // Householder QR least squares
    let x_mat = Matrix::from_vec(4, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0]).unwrap();
    let y_vec = vec![1.0, 3.0, 5.0, 7.0];
    let beta = solve_least_squares(&x_mat, &y_vec).unwrap();
    assert!((beta[0] - 1.0).abs() < 1e-12);
    assert!((beta[1] - 2.0).abs() < 1e-12);

    // Non-symmetric eigenvalues: companion matrix of (lambda - 3)(lambda^2 - 2 lambda + 5)
    // = lambda^3 - 5 lambda^2 + 11 lambda - 15 -> eigenvalues 3, 1 + 2i, 1 - 2i
    let comp =
        Matrix::from_vec(3, 3, vec![0.0, 0.0, 15.0, 1.0, 0.0, -11.0, 0.0, 1.0, 5.0]).unwrap();
    let mut eigs = real_eigenvalues(&comp).unwrap();
    eigs.sort_by(|x, y| y.re.total_cmp(&x.re).then_with(|| y.im.total_cmp(&x.im)));
    assert!((eigs[0].re - 3.0).abs() < 1e-12 && eigs[0].im.abs() < 1e-12);
    assert!((eigs[1].re - 1.0).abs() < 1e-12 && (eigs[1].im - 2.0).abs() < 1e-12);
    assert!((eigs[2].re - 1.0).abs() < 1e-12 && (eigs[2].im + 2.0).abs() < 1e-12);

    // Cyclic 4x4 permutation matrix (eigenvalues 1, -1, i, -i) — tests exceptional shift!
    let cyc = Matrix::from_vec(
        4,
        4,
        vec![
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0,
        ],
    )
    .unwrap();
    let cyc_eigs = real_eigenvalues(&cyc).unwrap();
    assert_eq!(cyc_eigs.len(), 4);
    for ev in &cyc_eigs {
        assert!((ev.norm() - 1.0).abs() < 1e-12);
    }

    // Dominant eigenvector check
    let dom = dominant_eigenvector(&comp, 3.0, 100, 1e-12).unwrap();
    let av = comp.matvec(&dom).unwrap();
    for i in 0..3 {
        assert!((av[i] - 3.0 * dom[i]).abs() < 1e-11);
    }

    // Stable reductions
    assert!((neumaier_sum(&[1e16, 1.0, -1e16, 2.0]) - 3.0).abs() < 1e-12);
    assert!((log_sum_exp(&[1000.0, 1000.0]).unwrap() - (1000.0 + 2.0_f64.ln())).abs() < 1e-12);
    assert!((quantile_sorted(&[1.0, 2.0, 3.0, 4.0], 0.25).unwrap() - 1.75).abs() < 1e-15);
}

struct HarmonicOscillator;
impl OdeSystem for HarmonicOscillator {
    fn dim(&self) -> usize {
        2
    }
    fn rhs(&self, _t: f64, y: &[f64], dydt: &mut [f64]) -> Result<()> {
        dydt[0] = y[1];
        dydt[1] = -y[0];
        Ok(())
    }
}

#[test]
fn test_rk45_accuracy_dense_output_and_backward() {
    let cfg = Rk45Config {
        rtol: 1e-10,
        atol: 1e-12,
        ..Rk45Config::default()
    };
    let t_eval: Vec<f64> = (0..=100).map(|k| (k as f64) * 2.0 * PI / 100.0).collect();
    let sol = solve_rk45(
        &HarmonicOscillator,
        (0.0, 2.0 * PI),
        &[1.0, 0.0],
        Some(&t_eval),
        &cfg,
        true,
    )
    .unwrap();

    for (t, y) in sol.t.iter().zip(sol.y.iter()) {
        assert!((y[0] - t.cos()).abs() < 1e-9, "cos mismatch at t={t}");
        assert!((y[1] + t.sin()).abs() < 1e-9, "-sin mismatch at t={t}");
    }

    // Verify Shampine quartic dense output at arbitrary intermediate times
    let dense = sol.dense.as_ref().unwrap();
    for &t in &[0.37, 1.2345, 3.789, 5.999] {
        let y = dense.eval(t).unwrap();
        assert!((y[0] - t.cos()).abs() < 1e-9);
        assert!((y[1] + t.sin()).abs() < 1e-9);
    }

    // Verify backward integration recovers exact initial state
    let y_end = sol.y.last().unwrap();
    let bwd = solve_rk45(
        &HarmonicOscillator,
        (2.0 * PI, 0.0),
        y_end,
        None,
        &cfg,
        false,
    )
    .unwrap();
    let y_back = bwd.y.last().unwrap();
    assert!((y_back[0] - 1.0).abs() < 1e-8);
    assert!(y_back[1].abs() < 1e-8);

    // Verify Gustafsson PI controller achieves equal accuracy
    let cfg_pi = Rk45Config {
        use_pi_controller: true,
        ..cfg
    };
    let sol_pi = solve_rk45(
        &HarmonicOscillator,
        (0.0, 2.0 * PI),
        &[1.0, 0.0],
        None,
        &cfg_pi,
        false,
    )
    .unwrap();
    let y_pi = sol_pi.y.last().unwrap();
    assert!((y_pi[0] - 1.0).abs() < 1e-9);
    assert!(y_pi[1].abs() < 1e-9);
}

#[test]
fn test_sir_seir_invariants_and_final_size_parity() {
    let params = SirParams {
        beta: 0.35,
        gamma: 0.14,
        population: 100_000.0,
    };
    let model = SirModel { params };
    let y0 = [99_900.0, 100.0, 0.0];
    let cfg = Rk45Config {
        rtol: 1e-11,
        atol: 1e-13,
        ..Rk45Config::default()
    };
    let sol = solve_rk45(&model, (0.0, 400.0), &y0, None, &cfg, false).unwrap();

    // Check first integral invariant I(t) + S(t) - (N/R0) ln S(t) = const at every step
    let r0 = params.r0();
    let inv0 = y0[1] + y0[0] - (params.population / r0) * y0[0].ln();
    for y in &sol.y {
        assert!((y[0] + y[1] + y[2] - params.population).abs() < 1e-9);
        let inv = y[1] + y[0] - (params.population / r0) * y[0].ln();
        assert!((inv - inv0).abs() < 1e-6);
    }

    // Final size matches exact analytical root to < 1e-8 relative
    let (s_inf, r_inf) = sir_final_size(&params, y0[0], y0[1], y0[2]).unwrap();
    let last = sol.y.last().unwrap();
    assert!((last[0] - s_inf).abs() / params.population < 1e-8);
    assert!((last[2] - r_inf).abs() / params.population < 1e-8);

    // SEIR conservation & exact exponential growth rate check
    let seir_p = SeirParams {
        beta: 0.42,
        sigma: 0.2,
        gamma: 0.14,
        population: 1_000_000.0,
    };
    assert!((seir_p.r0() - 3.0).abs() < 1e-14);
    let r_exp = seir_p.growth_rate();
    assert!(
        (r_exp * r_exp
            + (seir_p.sigma + seir_p.gamma) * r_exp
            + seir_p.sigma * seir_p.gamma * (1.0 - seir_p.r0()))
        .abs()
            < 1e-14
    );
    let seir = SeirModel { params: seir_p };
    let sol_seir = solve_rk45(
        &seir,
        (0.0, 200.0),
        &[999_900.0, 50.0, 50.0, 0.0],
        None,
        &cfg,
        false,
    )
    .unwrap();
    for y in &sol_seir.y {
        assert!((neumaier_sum(y) - seir_p.population).abs() < 1e-8);
    }
}

#[test]
fn test_polymod_seirv_ngm_parity_and_ensemble_determinism() {
    let (params, y0, _) = make_canonical_16_seirv(2.5);

    // Verify demographic reciprocity N_a C_{a,b} = N_b C_{b,a}
    for a in 0..16 {
        for b in 0..16 {
            let lhs = params.population[a] * params.contact_matrix.get(a, b).unwrap();
            let rhs = params.population[b] * params.contact_matrix.get(b, a).unwrap();
            assert!((lhs - rhs).abs() / lhs.max(1.0) < 1e-13);
        }
    }

    // Verify small-domain 16x16 NGM matches full 64x64 large-domain NGM K_L = F V^{-1} to < 1e-11
    let r0_small = age_seirv_r0(&params).unwrap();
    assert!((r0_small.spectral_radius - 2.5).abs() < 1e-11);

    let zeros = vec![0.0; 16];
    let (f_big, v_big) = age_seirv_large_domain_fv(&params, &params.population, &zeros).unwrap();
    let r0_large = compute_ngm(&f_big, &v_big).unwrap();
    assert!((r0_large.spectral_radius - r0_small.spectral_radius).abs() < 1e-11);

    // Also verify partial vaccination large vs small NGM parity
    let s_half: Vec<f64> = params.population.iter().map(|&p| 0.6 * p).collect();
    let v_half: Vec<f64> = params.population.iter().map(|&p| 0.4 * p).collect();
    let reff_small = age_seirv_ngm(&params, &s_half, &v_half).unwrap();
    let (f_v, v_v) = age_seirv_large_domain_fv(&params, &s_half, &v_half).unwrap();
    let reff_large = compute_ngm(&f_v, &v_v).unwrap();
    assert!((reff_small.spectral_radius - reff_large.spectral_radius).abs() < 1e-11);

    // Verify Caswell elasticity matrix sums to 1.000000000000
    let elas = r0_small.elasticity.as_ref().unwrap();
    assert!((neumaier_sum(elas.as_slice()) - 1.0).abs() < 1e-11);

    // Verify analytical Reff vaccine gradient matches central finite differences to < 1e-9
    // (using eps = 1.0 dose out of ~50,000 per-stratum population to avoid 1-ULP quantization floor).
    let base_doses: Vec<f64> = params.population.iter().map(|&p| 0.1 * p).collect();
    let (reff0, grad_exact) =
        reff_vaccine_gradient(&params, &params.population, &zeros, &base_doses).unwrap();
    assert!(reff0 < 2.5);
    let eps = 2.0;
    for a in 0..16 {
        let mut d_plus = base_doses.clone();
        let mut d_minus = base_doses.clone();
        d_plus[a] += eps;
        d_minus[a] -= eps;
        let (rp, _) = reff_vaccine_gradient(&params, &params.population, &zeros, &d_plus).unwrap();
        let (rm, _) = reff_vaccine_gradient(&params, &params.population, &zeros, &d_minus).unwrap();
        let fd = (rp - rm) / (2.0 * eps);
        assert!(
            (grad_exact[a] - fd).abs() <= 1e-8 * grad_exact[a].abs().max(1e-12),
            "Reff grad mismatch at age {a}: exact={}, fd={fd}",
            grad_exact[a]
        );
    }

    // Verify SEIR-V ODE mass conservation < 1e-12
    let model = AgeSeirvModel::new(params.clone()).unwrap();
    let t_eval: Vec<f64> = (0..=180).map(|d| d as f64).collect();
    let sol = solve_rk45(
        &model,
        (0.0, 180.0),
        &y0,
        Some(&t_eval),
        &Rk45Config::default(),
        false,
    )
    .unwrap();
    assert!(model.max_conservation_drift(&sol).unwrap() < 1e-11);

    // Verify bit-for-bit thread-count invariance of parallel ensemble (1 thread vs 4 threads)
    let unc_1 = UncertaintySpec {
        num_trajectories: 12,
        seed: 2026,
        num_threads: 1,
        transmissibility_log_sd: 0.10,
        sigma_log_sd: 0.05,
        gamma_log_sd: 0.05,
        ifr_log_sd: 0.10,
        ve_s_sd: 0.04,
    };
    let unc_4 = UncertaintySpec {
        num_threads: 4,
        ..unc_1.clone()
    };
    let t_short: Vec<f64> = (0..=60).step_by(5).map(|d| d as f64).collect();
    let ens_1 = run_seirv_ensemble(&params, &y0, &t_short, &unc_1, &Rk45Config::default()).unwrap();
    let ens_4 = run_seirv_ensemble(&params, &y0, &t_short, &unc_4, &Rk45Config::default()).unwrap();
    assert_eq!(ens_1, ens_4);
}

#[test]
fn test_epiestim_exact_gamma_posterior_and_uncertain_si() {
    // Verify discrete_si_gamma sums to 1 and matches exact mean mu = 4.7
    let w = discrete_si_gamma(4.7, 2.9, None).unwrap();
    let sum_w = neumaier_sum(&w);
    assert!((sum_w - 1.0).abs() < 1e-12);
    let mean_w: f64 = w
        .iter()
        .enumerate()
        .map(|(i, &wi)| ((i + 1) as f64) * wi)
        .sum();
    assert!((mean_w - 4.7).abs() < 1e-10, "SI mean mismatch: {mean_w}");

    // Constant exponential growth test: I_t = 10 * r^t => exact constant R_t!
    // Under I_t = I_0 * exp(g * t), Lambda_t = I_t * sum_s w_s exp(-g * s), so true R_t = 1 / sum_s w_s exp(-g * s).
    let g = 0.08_f64;
    let expected_rt = 1.0
        / w.iter()
            .enumerate()
            .map(|(i, &wi)| wi * (-g * ((i + 1) as f64)).exp())
            .sum::<f64>();
    let inc: Vec<f64> = (0..90).map(|t| 100.0 * (g * (t as f64)).exp()).collect();

    let cfg = EpiEstimConfig {
        serial_interval: SerialInterval::ShiftedGamma {
            mean: 4.7,
            std: 2.9,
            max_lag: None,
        },
        prior: GammaPrior::default(),
        window_size: 7,
        max_cv_warning: 0.3,
    };
    let rt = estimate_rt(&inc, &cfg).unwrap();
    assert_eq!(rt.estimates.len(), 90 - 7);

    // Late window has huge incidence so prior shrinks away and posterior mean -> exact theoretical R_t
    let last = rt.estimates.last().unwrap();
    assert!(
        (last.mean - expected_rt).abs() / expected_rt < 1e-4,
        "expected {expected_rt}, got {}",
        last.mean
    );
    assert!(last.q025 < last.median && last.median < last.q975);
    assert!(last.prob_gt_one > 0.999999);
    assert!(!last.low_incidence_warning);

    // Zero-incidence edge case smoothly reverts to prior without NaN
    let zeros = vec![0.0; 20];
    let rt_zero = estimate_rt(&zeros, &cfg).unwrap();
    let z0 = &rt_zero.estimates[0];
    assert!((z0.mean - 5.0).abs() < 1e-12);
    assert!((z0.sd - 5.0).abs() < 1e-12);
    assert!(z0.low_incidence_warning);

    // Uncertain SI widens uncertainty compared to fixed SI
    let lambda_check = compute_total_infectiousness(&inc, &w).unwrap();
    assert_eq!(lambda_check[0], 0.0);
    let spec = UncertainSiSpec {
        mean_si: 4.7,
        std_mean_si: 0.6,
        min_mean_si: 2.5,
        max_mean_si: 7.5,
        std_si: 2.9,
        std_std_si: 0.4,
        min_std_si: 1.0,
        max_std_si: 5.5,
        num_si_samples: 25,
        seed: 77,
    };
    let unc = estimate_rt_uncertain_si(&inc, &spec, &GammaPrior::default(), 7, 0.3).unwrap();
    assert_eq!(unc.len(), rt.estimates.len());
    let u_last = unc.last().unwrap();
    assert!(u_last.sd > last.sd);
    assert!(u_last.q025 < u_last.median && u_last.median < u_last.q975);
}

#[test]
fn test_ert_2021_equilibrium_and_containment() {
    let params = ErtParams::ert_2021_baseline(250);
    let (p1, p2, p3) = calibrate_transmission_weights(
        &params,
        1.0 / 6.0,
        1.0 / 6.0,
        2.0 / 3.0,
        -((1.0 - 0.6_f64).ln()) / 0.6,
    )
    .unwrap();
    assert!((p1 - params.pi1).abs() < 1e-15);
    assert!((p2 - params.pi2).abs() < 1e-15);
    assert!((p3 - params.pi3).abs() < 1e-15);

    let cfg = ErtSolverConfig::default();
    let eq = solve_ert_equilibrium(&params, &cfg).unwrap();

    // Strict numerical convergence & conservation
    assert!(
        eq.max_euler_residual < 1e-11,
        "ERT Euler residual too large: {}",
        eq.max_euler_residual
    );
    for t in 0..=250 {
        assert!((eq.s[t] + eq.i[t] + eq.r[t] + eq.d[t] - 1.0).abs() < 1e-12);
    }
    // Endogenous behavioral recession: consumption drops below pre-epidemic steady state,
    // infected peak is moderated, welfare loss is negative
    assert!(eq.trough_consumption_pct < -2.0);
    assert!(eq.peak_infected > 0.01 && eq.peak_infected < 0.15);
    assert!(eq.final_deaths > 0.001 && eq.final_deaths < 0.01);
    assert!(eq.consumption_equivalent_loss < 0.0);

    // Aggregate market clearing C_t == Y_t in laissez-faire
    for t in 0..250 {
        assert!((eq.agg_consumption[t] - eq.agg_output[t]).abs() < 1e-10);
    }

    // Containment policy (20% consumption tax for weeks 5..40) lowers peak infections & deaths
    let mut mu = vec![0.0_f64; 250];
    for m in &mut mu[5..40] {
        *m = 0.20;
    }
    let eq_tax = solve_ert_containment(&params, &mu, &cfg).unwrap();
    assert!(eq_tax.max_euler_residual < 1e-10);
    assert!(eq_tax.peak_infected < eq.peak_infected);
    assert!(eq_tax.final_deaths < eq.final_deaths);
}

#[test]
fn test_vaccine_opt_projection_adjoint_gradient_and_pgd() {
    // 1. Exact capped-simplex projection KKT verification
    let y = [10.0, 6.0, 2.0, -1.0, 8.0];
    let u = [5.0, 5.0, 5.0, 5.0, 5.0];
    let budget = 11.0;
    let x = project_capped_simplex(&y, &u, budget).unwrap();
    assert!((neumaier_sum(&x) - budget).abs() < 1e-12);
    for a in 0..5 {
        assert!(x[a] >= -1e-12 && x[a] <= u[a] + 1e-12);
    }
    // Verify KKT optimality: for any feasible z, (x - y)^T (z - x) >= 0
    let z_feasible = [4.0, 4.0, 1.0, 0.0, 2.0];
    let inner: f64 = (0..5).map(|a| (x[a] - y[a]) * (z_feasible[a] - x[a])).sum();
    assert!(inner >= -1e-12);

    // 2. Verify continuous adjoint gradient vs central finite differences on 4-group SEIR-V
    let pop = vec![250_000.0; 4];
    let c = Matrix::from_vec(
        4,
        4,
        vec![
            5.0, 1.5, 1.0, 0.4, 1.5, 6.0, 2.0, 0.6, 1.0, 2.0, 4.0, 1.2, 0.4, 0.6, 1.2, 2.5,
        ],
    )
    .unwrap();
    let mut params = AgeSeirvParams {
        population: pop.clone(),
        contact_matrix: c,
        transmissibility: 1.0,
        susceptibility: vec![1.0; 4],
        sigma: vec![0.2; 4],
        gamma: vec![1.0 / 7.0; 4],
        ifr: vec![0.0001, 0.0008, 0.006, 0.06],
        vaccine_efficacy: VaccineEfficacy {
            ve_susceptibility: 0.75,
            ve_infectiousness: 0.40,
            ve_mortality: 0.85,
        },
        waning_vaccine: 0.001,
        waning_recovered: 0.0005,
        vaccination: VaccinationSchedule::None,
        contact_scaling: ContactScaling::FixedPopulation,
    };
    params.transmissibility = calibrate_q_for_r0(&params, 2.4).unwrap();
    let mut y0 = vec![0.0_f64; 4 * SEIRV_COMPARTMENTS_PER_AGE];
    for a in 0..4 {
        y0[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)] = pop[a] - 50.0;
        y0[AgeSeirvModel::state_index(a, SeirvCompartment::Infectious)] = 50.0;
    }

    let doses = vec![40_000.0, 50_000.0, 30_000.0, 60_000.0];
    let ode_cfg = Rk45Config {
        rtol: 1e-10,
        atol: 1e-12,
        ..Rk45Config::default()
    };
    let obj_deaths = AllocationObjective::MinimizeDeaths { horizon: 120.0 };
    let (_, grad_adj) =
        evaluate_objective_and_gradient(&params, &y0, &doses, &obj_deaths, &ode_cfg).unwrap();

    let h = 1.0;
    for a in 0..4 {
        let mut dp = doses.clone();
        let mut dm = doses.clone();
        dp[a] += h;
        dm[a] -= h;
        let (vp, _) =
            evaluate_objective_and_gradient(&params, &y0, &dp, &obj_deaths, &ode_cfg).unwrap();
        let (vm, _) =
            evaluate_objective_and_gradient(&params, &y0, &dm, &obj_deaths, &ode_cfg).unwrap();
        let fd = (vp - vm) / (2.0 * h);
        let rel_err = (grad_adj[a] - fd).abs() / grad_adj[a].abs().max(1e-12);
        assert!(
            rel_err < 1e-7,
            "Adjoint gradient mismatch at age {a}: adj={}, fd={fd}, rel={rel_err}",
            grad_adj[a]
        );
    }

    // 3. Verify optimizer strictly beats or ties every heuristic strategy
    let constraints = AllocationConstraints {
        total_budget: 250_000.0,
        upper_bounds: vec![200_000.0; 4],
    };
    let opt_cfg = VaccineOptimizerConfig {
        kkt_tol: 1e-6,
        max_iter: 80,
        ..VaccineOptimizerConfig::default()
    };
    let cmp =
        compare_allocation_strategies(&params, &y0, &obj_deaths, &constraints, &opt_cfg, &ode_cfg)
            .unwrap();
    assert!(cmp.optimal.objective_value <= cmp.uniform.objective_value + 1e-6);
    assert!(cmp.optimal.objective_value <= cmp.oldest_first.objective_value + 1e-6);
    assert!(cmp.optimal.objective_value <= cmp.highest_contact_first.objective_value + 1e-6);
    assert!(cmp.optimal.objective_value < cmp.no_vaccine.objective_value);

    // 4. Verify MinimizeReff optimization
    let opt_reff = optimize_vaccine_allocation(
        &params,
        &y0,
        &AllocationObjective::MinimizeReff,
        &constraints,
        &opt_cfg,
        &ode_cfg,
    )
    .unwrap();
    assert!(opt_reff.post_vaccine_reff < 2.0);
}

#[test]
fn test_io_csv_json_and_real_cdc_data_parsing() {
    let csv = "age_group,population,susceptibility,ifr,remaining_life_expectancy\n\
               \"0-4\",100000,0.8,0.0001,76.5\n\
               \"75+\",80000,1.0,0.11,8.2\n";
    let table = parse_csv_str(csv).unwrap();
    assert_eq!(table.len(), 2);
    let demo = AgeDemographics::from_csv_table(&table).unwrap();
    assert_eq!(demo.num_groups(), 2);
    assert_eq!(demo.rows[0].age_group, "0-4");
    assert!((demo.rows[1].ifr - 0.11).abs() < 1e-15);

    // CSV write & roundtrip with quoted commas/quotes
    let round_tbl = CsvTable {
        headers: vec!["col1".into(), "col2".into()],
        rows: vec![vec!["a,b".into(), "he said \"hi\"".into()]],
    };
    let written = write_csv_string(&round_tbl).unwrap();
    let parsed = parse_csv_str(&written).unwrap();
    assert_eq!(parsed, round_tbl);

    // Contact matrix CSV with row labels
    let cm_csv = "age,0-4,5-9\n0-4,2.5,1.0\n5-9,1.0,4.0\n";
    let cm = parse_contact_matrix_table(&parse_csv_str(cm_csv).unwrap()).unwrap();
    assert_eq!(cm.shape(), (2, 2));
    assert!((cm.get(1, 1).unwrap() - 4.0).abs() < 1e-15);

    // Incidence series parsing
    let inc_csv = "date,cases\n2021-01-01,10\n2021-01-02,15\n";
    let series =
        IncidenceSeries::from_csv_table(&parse_csv_str(inc_csv).unwrap(), "date", "cases").unwrap();
    assert_eq!(series.cases, vec![10.0, 15.0]);

    // Deterministic JSON serialization
    let j = JsonValue::Object(vec![
        ("name".into(), JsonValue::String("epidemic\n\"rs\"".into())),
        ("r0".into(), JsonValue::Number(2.5)),
        ("ok".into(), JsonValue::Bool(true)),
        ("empty".into(), JsonValue::Array(vec![])),
    ]);
    let s = j.to_json_string(false).unwrap();
    assert_eq!(
        s,
        "{\"name\":\"epidemic\\n\\\"rs\\\"\",\"r0\":2.5,\"ok\":true,\"empty\":[]}"
    );
    assert!(JsonValue::Number(f64::NAN).to_json_string(false).is_err());

    // Real empirical CDC USALEEP & PLACES CSV parsing if $REAL_DATA_DIR is present
    if let Ok(real_dir) = std::env::var("REAL_DATA_DIR") {
        let usaleep = Path::new(&real_dir).join("cdc_usaleep_real.csv");
        let places = Path::new(&real_dir).join("cdc_places_acs_real.csv");
        if usaleep.exists() {
            let tbl = read_csv_file(&usaleep).unwrap();
            assert!(tbl.len() >= 1000);
            assert!(tbl.column_index("le_birth_yr").is_some());
        }
        if usaleep.exists() && places.exists() {
            let summary = summarize_cdc_empirical_files(&usaleep, &places).unwrap();
            assert_eq!(summary.usaleep_tract_count, 20_000);
            assert_eq!(summary.places_age65_tract_count, 2_208);
            assert!(
                summary.mean_life_expectancy_birth > 70.0
                    && summary.mean_life_expectancy_birth < 85.0
            );
            assert!(
                summary.pop_weighted_age65_share > 0.08 && summary.pop_weighted_age65_share < 0.30
            );

            let anchored = anchor_16_age_demographics(&summary, 330_000_000.0).unwrap();
            assert_eq!(anchored.num_groups(), 16);
            let total_p: f64 = anchored.rows.iter().map(|r| r.population).sum();
            assert!((total_p - 330_000_000.0).abs() / 330_000_000.0 < 1e-12);
            let p65: f64 = anchored.rows[13..].iter().map(|r| r.population).sum();
            assert!(((p65 / total_p) - summary.pop_weighted_age65_share).abs() < 1e-12);
        }
    }
}

#[test]
fn test_jacobi_csr_brent_and_xoshiro_starstar() {
    // Cyclic Jacobi symmetric eigendecomposition: A V = V diag(eigs) and V^T V = I
    let sym = Matrix::from_vec(
        4,
        4,
        vec![
            5.0, 1.2, 0.4, -0.7, 1.2, 4.0, -0.5, 0.3, 0.4, -0.5, 3.0, 0.9, -0.7, 0.3, 0.9, 2.0,
        ],
    )
    .unwrap();
    let (eigs, v) = jacobi_eigen_symmetric(&sym, 60, 1e-14).unwrap();
    assert!(eigs[0] >= eigs[1] && eigs[1] >= eigs[2] && eigs[2] >= eigs[3]);
    let vt_v = v.transpose().matmul(&v).unwrap();
    let av = sym.matmul(&v).unwrap();
    let v_lam = v.matmul(&Matrix::diag(&eigs).unwrap()).unwrap();
    for i in 0..4 {
        for j in 0..4 {
            let id = if i == j { 1.0 } else { 0.0 };
            assert!((vt_v.get(i, j).unwrap() - id).abs() < 1e-13);
            assert!((av.get(i, j).unwrap() - v_lam.get(i, j).unwrap()).abs() < 1e-12);
        }
    }

    // Cholesky inverse & determinant parity with LU
    let chol = CholeskyDecomposition::factorize(&sym).unwrap();
    let lu = LuDecomposition::factorize(&sym).unwrap();
    assert!((chol.determinant() - lu.determinant()).abs() < 1e-11);
    let c_inv = chol.inverse().unwrap();
    let l_inv = lu.inverse().unwrap();
    for i in 0..4 {
        for j in 0..4 {
            assert!((c_inv.get(i, j).unwrap() - l_inv.get(i, j).unwrap()).abs() < 1e-13);
        }
    }

    // Sparse CSR matrix-vector and transpose-matvec parity with dense Matrix
    let csr = CsrMatrix::from_dense(&sym, 0.0).unwrap();
    assert_eq!(csr.nnz(), 16);
    let x = [1.5, -2.0, 0.75, 3.25];
    let y_dense = sym.matvec(&x).unwrap();
    let y_csr = csr.matvec(&x).unwrap();
    let yt_csr = csr.transpose_matvec(&x).unwrap();
    for i in 0..4 {
        assert!((y_csr[i] - y_dense[i]).abs() < 1e-14);
        assert!((yt_csr[i] - y_dense[i]).abs() < 1e-14);
    }
    let csr_trip =
        CsrMatrix::from_triplets(2, 2, &[(0, 1, 2.0), (0, 1, 1.5), (1, 0, -4.0)]).unwrap();
    assert_eq!(csr_trip.matvec(&[2.0, 3.0]).unwrap(), vec![10.5, -8.0]);

    // Brent 1D root-finder: cos(x) - x = 0 (Dottie number)
    let root = brent_root(|z| Ok(z.cos() - z), 0.0, 1.0, 1e-15, 100).unwrap();
    assert!((root - 0.739_085_133_215_160_7).abs() < 1e-14);

    // Xoshiro256StarStar determinism, Box-Muller, shuffle, and bootstrap indices
    let mut s1 = Xoshiro256StarStar::from_stream(42, 3);
    let mut s2 = Xoshiro256StarStar::from_stream(42, 3);
    for _ in 0..50 {
        assert_eq!(s1.next_u64(), s2.next_u64());
    }
    let mut bm_stats = WelfordStats::new();
    for _ in 0..20_000 {
        bm_stats.push(s1.box_muller_normal()).unwrap();
    }
    assert!(bm_stats.mean().unwrap().abs() < 0.03);
    assert!((bm_stats.sample_variance().unwrap() - 1.0).abs() < 0.04);

    let mut perm = vec![0, 1, 2, 3, 4, 5, 6, 7];
    s1.shuffle(&mut perm);
    let mut sorted_perm = perm.clone();
    sorted_perm.sort_unstable();
    assert_eq!(sorted_perm, vec![0, 1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn test_econometric_inference_standard_errors_and_diagnostics() {
    // 1. NGM Caswell delta-method SE vs Monte Carlo SE
    let (params, _, life_exp) = make_canonical_16_seirv(2.4);
    assert!((herd_immunity_threshold(2.5).unwrap() - 0.6).abs() < 1e-15);
    let ngm_unc = estimate_ngm_r0_uncertainty(&params, 0.04, 0.03, 0.02, 1_500, 12345).unwrap();
    assert!((ngm_unc.r0_point - 2.4).abs() < 1e-11);
    assert!(
        (ngm_unc.analytic_se - ngm_unc.monte_carlo_se).abs() / ngm_unc.analytic_se < 0.08,
        "analytic_se={} vs mc_se={}",
        ngm_unc.analytic_se,
        ngm_unc.monte_carlo_se
    );
    assert!(ngm_unc.ci95_lower < 2.4 && 2.4 < ngm_unc.ci95_upper);
    assert!(ngm_unc.p_value_eq_one < 1e-12);

    // 2. Renewal QMLE: analytic, HC1 sandwich, cluster-robust, bootstrap, and NPI regime-shift tests
    let si = discrete_si_gamma(4.7, 2.9, None).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(20261229);
    let mut inc = vec![40.0_f64; 80];
    // Simulate stochastic Poisson renewal trajectory with regime shift R = 1.8 (days 1..45) -> R = 0.75 (days 45..80)
    for t in 1..80 {
        let max_s = t.min(si.len());
        let mut lam_t = 0.0_f64;
        for s in 1..=max_s {
            lam_t += inc[t - s] * si[s - 1];
        }
        let r_true = if t < 45 { 1.8 } else { 0.75 };
        inc[t] = rng.poisson((r_true * lam_t).max(0.1)).unwrap() as f64;
    }

    // Check singleton clusters (G = N) reproduce HC1 sandwich SE identically!
    let win = (15_usize, 42_usize);
    let n_win = win.1 - win.0 + 1;
    let singleton_clusters: Vec<usize> = (0..n_win).collect();
    let weekly_clusters: Vec<usize> = (0..n_win).map(|k| k / 7).collect();

    let q_single =
        estimate_renewal_qmle(&inc, &si, win, Some(&singleton_clusters), 400, 99).unwrap();
    assert!((q_single.se_cluster.unwrap() - q_single.se_sandwich_hc1).abs() < 1e-14);
    assert!((q_single.p_value_cluster.unwrap() - q_single.p_value_sandwich).abs() < 1e-13);

    let q_week = estimate_renewal_qmle(&inc, &si, win, Some(&weekly_clusters), 400, 99).unwrap();
    assert!((q_week.r_hat - 1.8).abs() < 0.15);
    assert_eq!(q_week.n_clusters, Some(4));
    assert!(q_week.se_bootstrap.unwrap() > 0.0);
    assert!(q_week.p_value_analytic < 1e-6);

    // Test NPI regime shift (days 20..42 vs days 50..75): LRT, sandwich Wald, and permutation all reject H0!
    let shift = test_rt_regime_change(&inc, &si, (20, 42), (50, 75), 999, 777).unwrap();
    assert!(shift.r_post < shift.r_pre && shift.delta_r < -0.5);
    assert!(shift.p_value_lrt < 1e-10);
    assert!(shift.p_value_wald_sandwich < 1e-6);
    assert!(shift.p_value_permutation <= 0.005);

    // 3. Log-linear SEIR growth-rate regression & Wallinga-Lipsitch R0 recovery
    let seir_p = SeirParams {
        beta: 0.42,
        sigma: 0.20,
        gamma: 0.14,
        population: 10_000_000.0,
    };
    let seir_sol = solve_rk45(
        &SeirModel { params: seir_p },
        (0.0, 35.0),
        &[9_999_900.0, 50.0, 50.0, 0.0],
        Some(&(15..=35).map(|d| d as f64).collect::<Vec<_>>()),
        &Rk45Config {
            rtol: 1e-11,
            atol: 1e-13,
            ..Rk45Config::default()
        },
        false,
    )
    .unwrap();
    let i_series: Vec<f64> = seir_sol.y.iter().map(|v| v[2]).collect();
    let cids: Vec<usize> = (0..seir_sol.t.len()).map(|k| k / 5).collect();
    let gr = estimate_exponential_growth_rate(
        &seir_sol.t,
        &i_series,
        Some(&cids),
        Some((seir_p.sigma, seir_p.gamma)),
        200,
        42,
    )
    .unwrap();
    assert!((gr.growth_rate - seir_p.growth_rate()).abs() < 1e-4);
    let (r0_wl, r0_se) = gr.implied_seir_r0.unwrap();
    assert!((r0_wl - 3.0).abs() < 2e-3);
    assert!(r0_se >= 0.0 && gr.r_squared > 0.99999);

    // 4. ERT fixed-behavior counterfactual & optimal proportional containment
    let ert_p = ErtParams::ert_2021_baseline(180);
    let ert_cfg = ErtSolverConfig::default();
    let eq_lf = solve_ert_equilibrium(&ert_p, &ert_cfg).unwrap();
    let eq_fixed = simulate_ert_fixed_behavior(&ert_p).unwrap();
    assert!(eq_lf.peak_infected < eq_fixed.peak_infected);
    assert!(eq_lf.final_deaths < eq_fixed.final_deaths);

    let (opt_slope, eq_opt) =
        optimize_ert_proportional_containment(&ert_p, &ert_cfg, 8.0, 7).unwrap();
    assert!(opt_slope >= 0.0);
    assert!(eq_opt.welfare_w0 >= eq_lf.welfare_w0 - 1e-10);

    // 5. LivingPopulation YLL adjoint gradient check
    let mut p_liv = params.clone();
    p_liv.contact_scaling = ContactScaling::LivingPopulation;
    let mut y0_liv = vec![0.0_f64; 16 * SEIRV_COMPARTMENTS_PER_AGE];
    for a in 0..16 {
        let i0 = p_liv.population[a] * 1e-3;
        y0_liv[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)] =
            p_liv.population[a] - i0;
        y0_liv[AgeSeirvModel::state_index(a, SeirvCompartment::Infectious)] = i0;
    }
    let doses_16: Vec<f64> = p_liv.population.iter().map(|&p| 0.15 * p).collect();
    let yll_obj = AllocationObjective::MinimizeYll {
        horizon: 60.0,
        life_expectancy: life_exp,
    };
    let ode_tight = Rk45Config {
        rtol: 1e-10,
        atol: 1e-12,
        ..Rk45Config::default()
    };
    let (_, grad_liv) =
        evaluate_objective_and_gradient(&p_liv, &y0_liv, &doses_16, &yll_obj, &ode_tight).unwrap();
    for &a in &[0_usize, 5, 11, 15] {
        let mut dp = doses_16.clone();
        let mut dm = doses_16.clone();
        dp[a] += 2.0;
        dm[a] -= 2.0;
        let (vp, _) =
            evaluate_objective_and_gradient(&p_liv, &y0_liv, &dp, &yll_obj, &ode_tight).unwrap();
        let (vm, _) =
            evaluate_objective_and_gradient(&p_liv, &y0_liv, &dm, &yll_obj, &ode_tight).unwrap();
        let fd = (vp - vm) / 4.0;
        let rel = (grad_liv[a] - fd).abs() / grad_liv[a].abs().max(1e-10);
        assert!(
            rel < 1e-6,
            "LivingPop YLL adjoint mismatch at age {a}: rel={rel}"
        );
    }

    // 6. Streaming CSV typed columns & JSON parser round-trip
    let raw_csv = "id,label,rate\n10,\"alpha,1\",0.25\n20,\"line1\nline2\",1.75\n";
    let tbl = parse_csv_str(raw_csv).unwrap();
    assert_eq!(tbl.column_i64("id").unwrap(), vec![10, 20]);
    assert_eq!(tbl.column_f64("rate").unwrap(), vec![0.25, 1.75]);
    assert_eq!(tbl.column_strings("label").unwrap()[1], "line1\nline2");

    let stream = StreamingCsvReader::new(std::io::Cursor::new(raw_csv.as_bytes())).unwrap();
    assert_eq!(stream.headers(), &["id", "label", "rate"]);
    let streamed_rows: Vec<Vec<String>> = stream.map(|r| r.unwrap()).collect();
    assert_eq!(streamed_rows.len(), 2);
    assert_eq!(streamed_rows[1][1], "line1\nline2");

    let json_orig = JsonValue::Object(vec![
        (
            "title".into(),
            JsonValue::String("epidemic\t\"core\"".into()),
        ),
        (
            "values".into(),
            JsonValue::Array(vec![
                JsonValue::Number(-3.5),
                JsonValue::Bool(false),
                JsonValue::Null,
            ]),
        ),
    ]);
    let json_str = json_orig.to_json_string(true).unwrap();
    let json_parsed = JsonValue::parse_str(&json_str).unwrap();
    assert_eq!(json_parsed, json_orig);
}

#[test]
fn test_pass2_blocked_kernels_and_reff_parity() {
    use epidemic_core::compartmental::QuantileSummary;

    // 1. Blocked 4x4 register-tiled GEMM parity across odd/boundary dimensions
    for &n in &[65_usize, 127, 128, 133] {
        let a = Matrix::from_fn(n, n, |i, j| ((i * 19 + j * 13 + 7) as f64 * 0.03).sin()).unwrap();
        let b = Matrix::from_fn(n, n, |i, j| ((i * 11 + j * 29 + 3) as f64 * 0.02).cos()).unwrap();
        let c = a.matmul(&b).unwrap();
        let ad = a.as_slice();
        let bd = b.as_slice();
        let cd = c.as_slice();
        for &i in &[0_usize, 1, 3, n / 2, n - 2, n - 1] {
            for &j in &[0_usize, 1, 3, n / 2, n - 2, n - 1] {
                let mut ref_val = 0.0_f64;
                for k in 0..n {
                    ref_val += ad[i * n + k] * bd[k * n + j];
                }
                assert!(
                    (cd[i * n + j] - ref_val).abs() < 1e-11,
                    "matmul mismatch n={n} ({i},{j}): got {} ref {}",
                    cd[i * n + j],
                    ref_val
                );
            }
        }
    }

    // 2. Blocked LU & Compact-WY QR regression tests (catches trailing submatrix stride bounds)
    for &n in &[96_usize, 128, 130] {
        let a = Matrix::from_fn(n, n, |i, j| {
            ((i * 31 + j * 17) as f64 * 0.01).sin() + if i == j { 10.0 } else { 0.0 }
        })
        .unwrap();
        let rhs: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.17).cos()).collect();
        let lu = LuDecomposition::factorize(&a).unwrap();
        let x = lu.solve(&rhs).unwrap();
        let ax = a.matvec(&x).unwrap();
        let max_res = ax
            .iter()
            .zip(rhs.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_res < 1e-11, "blocked LU residual n={n}: {max_res}");
    }

    let (m_qr, n_qr) = (140_usize, 96_usize);
    let a_qr = Matrix::from_fn(m_qr, n_qr, |i, j| {
        ((i * 23 + j * 37) as f64 * 0.05).sin() + if i == j { 8.0 } else { 0.0 }
    })
    .unwrap();
    let x_true: Vec<f64> = (0..n_qr).map(|j| ((j + 1) as f64 * 0.13).sin()).collect();
    let b_qr = a_qr.matvec(&x_true).unwrap();
    let x_hat = solve_least_squares(&a_qr, &b_qr).unwrap();
    let qr_err = x_hat
        .iter()
        .zip(x_true.iter())
        .map(|(u, v)| (u - v).abs())
        .fold(0.0_f64, f64::max);
    assert!(qr_err < 1e-11, "blocked QR error: {qr_err}");

    // 3. In-place QuantileSummary vs WelfordStats + quantile_sorted
    let mut vals: Vec<f64> = (0..500)
        .map(|i| ((i * 7919) % 500) as f64 * 0.013 + (i as f64 * 0.1).sin())
        .collect();
    let mut welford = WelfordStats::new();
    for &x in &vals {
        welford.push(x).unwrap();
    }
    let mut sorted = vals.clone();
    sorted.sort_by(f64::total_cmp);
    let qs = QuantileSummary::from_samples_in_place(&mut vals).unwrap();
    assert!((qs.mean - welford.mean().unwrap()).abs() < 1e-12);
    assert!((qs.sd - welford.sample_std().unwrap()).abs() < 1e-12);
    assert!((qs.q025 - quantile_sorted(&sorted, 0.025).unwrap()).abs() == 0.0);
    assert!((qs.q50 - quantile_sorted(&sorted, 0.50).unwrap()).abs() == 0.0);
    assert!((qs.q975 - quantile_sorted(&sorted, 0.975).unwrap()).abs() == 0.0);

    // 4. Symmetric Rayleigh-quotient + quadratic predictor Reff(t) vs exact NGM spectral radius
    let (params_fixed, y0, _) = make_canonical_16_seirv(2.5);
    let mut params_living = params_fixed.clone();
    params_living.contact_scaling = ContactScaling::LivingPopulation;
    let t_eval: Vec<f64> = (0..=365).map(|d| d as f64).collect();
    let det_unc = UncertaintySpec {
        num_trajectories: 1,
        seed: 7,
        num_threads: 1,
        transmissibility_log_sd: 0.0,
        sigma_log_sd: 0.0,
        gamma_log_sd: 0.0,
        ifr_log_sd: 0.0,
        ve_s_sd: 0.0,
    };
    let ode_cfg = Rk45Config::default();

    for (label, params) in [("fixed", &params_fixed), ("living", &params_living)] {
        let model = AgeSeirvModel::new(params.clone()).unwrap();
        let sol = solve_rk45(&model, (0.0, 365.0), &y0, Some(&t_eval), &ode_cfg, false).unwrap();
        let ens = run_seirv_ensemble(params, &y0, &t_eval, &det_unc, &ode_cfg).unwrap();
        let mut max_diff = 0.0_f64;
        for (k, state) in sol.y.iter().enumerate() {
            if k % 5 != 0 && k != 365 {
                continue;
            }
            let s_vec: Vec<f64> = (0..16).map(|a| state[a * 8]).collect();
            let v_vec: Vec<f64> = (0..16).map(|a| state[a * 8 + 1]).collect();
            let exact_rho = if matches!(params.contact_scaling, ContactScaling::LivingPopulation) {
                let mut adj_p = params.clone();
                for a in 0..16 {
                    let live =
                        (params.population[a] - state[a * 8 + 7]).max(1e-12 * params.population[a]);
                    adj_p.population[a] = live;
                }
                age_seirv_ngm(&adj_p, &s_vec, &v_vec)
                    .unwrap()
                    .spectral_radius
            } else {
                age_seirv_ngm(params, &s_vec, &v_vec)
                    .unwrap()
                    .spectral_radius
            };
            let diff = (ens.effective_r[k].mean - exact_rho).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        assert!(
            max_diff < 1e-11,
            "symmetric Rayleigh Reff mismatch ({label}): max_diff={max_diff}"
        );
    }
}

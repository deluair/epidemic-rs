//! Comprehensive integration and property test suite for `epidemic-core`.
//!
//! Covers:
//! 1. Exact closed-form analytical solutions verified to <= 1e-10.
//! 2. Central finite-difference verification of every analytical gradient and sensitivity
//!    (NGM `reff_vaccine_gradient`, Caswell sensitivity, continuous adjoint ODE gradients for
//!    `MinimizeDeaths`, `MinimizeYll`, `MinimizeInfections`, `MinimizeEconomicLoss`,
//!    `MinimizeReff`, and ERT household Bellman optimality / FOCs).
//! 3. Monte Carlo unbiasedness and 95% confidence/credible interval coverage on synthetic DGPs.
//! 4. Numerical invariance tests (population scaling, age-stratum & row permutations, and
//!    single-thread vs multi-thread determinism across all parallel APIs).
//! 5. Edge-case & robustness tests (singular/rank-deficient matrices, NaN/Inf rejection,
//!    tiny N, extreme parameters, boundary constraints — zero panics).
//! 6. Real empirical CDC/ACS data validation when `$REAL_DATA_DIR` or `benchmarks/data` exists.

use std::f64::consts::{E, PI};
use std::path::Path;

use epidemic_core::compartmental::{
    estimate_exponential_growth_rate, estimate_exponential_growth_rate_parallel,
    polymod_baseline_contact_matrix_16, polymod_reciprocity_adjust, run_seirv_ensemble,
    sir_final_size, AgeSeirvModel, AgeSeirvParams, ContactScaling, SeirModel, SeirParams,
    SeirvCompartment, SirModel, SirParams, UncertaintySpec, VaccinationSchedule, VaccineEfficacy,
    SEIRV_COMPARTMENTS_PER_AGE,
};
use epidemic_core::epiestim::{
    compute_total_infectiousness, discrete_si_gamma, estimate_renewal_qmle,
    estimate_renewal_qmle_parallel, estimate_rt, estimate_rt_parallel,
    estimate_rt_uncertain_si_parallel, test_rt_regime_change_parallel, EpiEstimConfig, GammaPrior,
    SerialInterval, UncertainSiSpec,
};
use epidemic_core::ert_macro::{
    calibrate_transmission_weights, optimize_ert_proportional_containment_parallel,
    solve_ert_containment, solve_ert_equilibrium, ErtParams, ErtSolverConfig,
};
use epidemic_core::io::{
    anchor_16_age_demographics, parse_csv_str, read_csv_file, summarize_cdc_empirical_files,
    AgeDemographics, CsvTable, IncidenceSeries, JsonValue,
};
use epidemic_core::linalg::{
    brent_root, jacobi_eigen_symmetric, log_sum_exp, neumaier_sum, quantile_sorted,
    solve_least_squares, CholeskyDecomposition, LuDecomposition, Matrix, WelfordStats,
};
use epidemic_core::ngm::{
    age_seirv_large_domain_fv, age_seirv_ngm, age_seirv_r0, calibrate_q_for_r0, compute_ngm,
    estimate_ngm_r0_uncertainty_parallel, herd_immunity_threshold, reff_vaccine_gradient,
};
use epidemic_core::ode::{solve_rk45, OdeSystem, Rk45Config};
use epidemic_core::rng::{Xoshiro256PlusPlus, Xoshiro256StarStar};
use epidemic_core::special::{
    beta_cdf, beta_quantile, chi2_cdf, chi2_quantile, erf, erfc, gamma_cdf, gamma_p, gamma_q,
    gamma_quantile, gamma_sf, ln_beta, ln_gamma, log_factorial, normal_cdf, normal_quantile,
    poisson_cdf, poisson_sf, student_t_cdf, student_t_quantile,
};
use epidemic_core::vaccine_opt::{
    build_heuristic_allocation, compare_allocation_strategies_parallel,
    evaluate_objective_and_gradient, optimize_vaccine_allocation,
    optimize_vaccine_allocation_parallel, project_capped_simplex, AllocationConstraints,
    AllocationObjective, HeuristicStrategy, VaccineOptimizerConfig,
};
use epidemic_core::{EpidemicError, Result};

fn canonical_16_seirv(target_r0: f64) -> (AgeSeirvParams, Vec<f64>, Vec<f64>) {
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

fn canonical_4_seirv(target_r0: f64) -> (AgeSeirvParams, Vec<f64>, Vec<f64>) {
    let pop = vec![250_000.0; 4];
    let c = Matrix::from_vec(
        4,
        4,
        vec![
            5.0, 1.5, 1.0, 0.4, 1.5, 6.0, 2.0, 0.6, 1.0, 2.0, 4.0, 1.2, 0.4, 0.6, 1.2, 2.5,
        ],
    )
    .expect("4x4 contact matrix");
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
    params.transmissibility = calibrate_q_for_r0(&params, target_r0).expect("calibrate q");
    let mut y0 = vec![0.0_f64; 4 * SEIRV_COMPARTMENTS_PER_AGE];
    for a in 0..4 {
        y0[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)] = pop[a] - 50.0;
        y0[AgeSeirvModel::state_index(a, SeirvCompartment::Infectious)] = 50.0;
    }
    let life_exp = vec![68.0, 50.0, 32.0, 14.0];
    (params, y0, life_exp)
}

// ============================================================================
// 1. Exact Closed-Form Analytical Solutions (checked to <= 1e-10)
// ============================================================================

struct LinearAndLogisticOde {
    k: f64,
    r: f64,
    cap: f64,
}

impl OdeSystem for LinearAndLogisticOde {
    fn dim(&self) -> usize {
        2
    }

    fn rhs(&self, _t: f64, y: &[f64], dydt: &mut [f64]) -> Result<()> {
        dydt[0] = self.k * y[0];
        dydt[1] = self.r * y[1] * (1.0 - y[1] / self.cap);
        Ok(())
    }
}

#[test]
fn test_analytical_rk45_exponential_and_logistic_ode() {
    let sys = LinearAndLogisticOde {
        k: -0.35,
        r: 0.45,
        cap: 100.0,
    };
    let y0 = [10.0, 2.0];
    let cfg = Rk45Config {
        rtol: 1e-12,
        atol: 1e-14,
        ..Rk45Config::default()
    };
    let t_eval: Vec<f64> = (0..=20).map(|i| i as f64).collect();
    let sol = solve_rk45(&sys, (0.0, 20.0), &y0, Some(&t_eval), &cfg, true).unwrap();

    for (&t, y) in sol.t.iter().zip(sol.y.iter()) {
        let exact_exp = y0[0] * (sys.k * t).exp();
        let exact_log = sys.cap / (1.0 + ((sys.cap - y0[1]) / y0[1]) * (-sys.r * t).exp());
        assert!((y[0] - exact_exp).abs() < 1e-10);
        assert!((y[1] - exact_log).abs() < 1e-10);
    }

    // Off-grid dense output check
    let dense = sol.dense.as_ref().unwrap();
    for &t in &[0.125, 3.7, 9.42, 16.875] {
        let y = dense.eval(t).unwrap();
        let exact_exp = y0[0] * (sys.k * t).exp();
        let exact_log = sys.cap / (1.0 + ((sys.cap - y0[1]) / y0[1]) * (-sys.r * t).exp());
        assert!((y[0] - exact_exp).abs() < 1e-10);
        assert!((y[1] - exact_log).abs() < 1e-10);
    }
}

#[test]
fn test_analytical_sir_conservation_first_integral_and_final_size() {
    let params = SirParams {
        beta: 0.40,
        gamma: 0.10,
        population: 500_000.0,
    };
    let y0 = [499_500.0, 500.0, 0.0];
    let cfg = Rk45Config {
        rtol: 1e-12,
        atol: 1e-14,
        ..Rk45Config::default()
    };
    let sol = solve_rk45(&SirModel { params }, (0.0, 500.0), &y0, None, &cfg, false).unwrap();
    let r0 = params.r0();
    assert!((r0 - 4.0).abs() < 1e-14);

    let inv0 = y0[1] + y0[0] - (params.population / r0) * y0[0].ln();
    for y in &sol.y {
        assert!((neumaier_sum(y) - params.population).abs() < 1e-8);
        let inv = y[1] + y[0] - (params.population / r0) * y[0].ln();
        assert!((inv - inv0).abs() / params.population < 1e-10);
    }

    // Exact transcendental root check: S_inf = S0 * exp(-R0 * (R_inf - R0_init) / N)
    let (s_inf, r_inf) = sir_final_size(&params, y0[0], y0[1], y0[2]).unwrap();
    let rhs_exact = y0[0] * (-r0 * r_inf / params.population).exp();
    assert!((s_inf - rhs_exact).abs() / params.population < 1e-13);
    let last = sol.y.last().unwrap();
    assert!((last[0] - s_inf).abs() / params.population < 1e-10);
    assert!((last[2] - r_inf).abs() / params.population < 1e-10);

    // Subcritical R0 < 1 decays monotonically and S_inf remains close to S0
    let sub_p = SirParams {
        beta: 0.08,
        gamma: 0.16,
        population: 100_000.0,
    };
    let (s_sub, r_sub) = sir_final_size(&sub_p, 99_900.0, 100.0, 0.0).unwrap();
    assert!((s_sub + r_sub - 100_000.0).abs() < 1e-9);
    assert!(r_sub < 250.0);
}

#[test]
fn test_analytical_seir_characteristic_growth_and_r0() {
    let params = SeirParams {
        beta: 0.56,
        sigma: 0.25,
        gamma: 0.14,
        population: 10_000_000.0,
    };
    let r0 = params.r0();
    assert!((r0 - 4.0).abs() < 1e-14);
    let g = params.growth_rate();
    // Exact Wallinga-Lipsitch quadratic identity: (g + sigma)(g + gamma) = beta * sigma
    assert!(((g + params.sigma) * (g + params.gamma) - params.beta * params.sigma).abs() < 1e-14);

    // Exact linearized eigenvector initial condition: E/I = (g + gamma)/sigma stays pure exponential early on
    let ratio = (g + params.gamma) / params.sigma;
    let i0 = 10.0;
    let e0 = ratio * i0;
    let s0 = params.population - e0 - i0;
    let cfg = Rk45Config {
        rtol: 1e-12,
        atol: 1e-14,
        ..Rk45Config::default()
    };
    let sol = solve_rk45(
        &SeirModel { params },
        (0.0, 10.0),
        &[s0, e0, i0, 0.0],
        Some(&[0.0, 5.0, 10.0]),
        &cfg,
        false,
    )
    .unwrap();
    // With S/N ~ 0.999997, I(t) matches i0 * exp(g*t) tightly
    let i5_exact = i0 * (g * 5.0).exp();
    assert!((sol.y[1][2] - i5_exact).abs() / i5_exact < 1e-4);
}

#[test]
fn test_analytical_special_functions_identities() {
    // Gamma & Beta exact identities
    assert!((ln_gamma(0.5).unwrap() - 0.5 * PI.ln()).abs() < 1e-14);
    assert!((ln_gamma(7.0).unwrap() - log_factorial(6).unwrap()).abs() < 1e-14);
    assert!((ln_beta(3.0, 4.0).unwrap() - (1.0 / 60.0_f64).ln()).abs() < 1e-14);
    assert!((ln_beta(2.7, 5.3).unwrap() - ln_beta(5.3, 2.7).unwrap()).abs() < 1e-14);

    // Erf / Erfc exact identities
    assert!(erf(0.0).unwrap().abs() < 1e-15);
    assert!((erfc(0.0).unwrap() - 1.0).abs() < 1e-15);
    for &x in &[-2.5, -0.7, 0.4, 3.1] {
        assert!((erf(x).unwrap() + erfc(x).unwrap() - 1.0).abs() < 1e-14);
        assert!((erf(-x).unwrap() + erf(x).unwrap()).abs() < 1e-14);
    }

    // Exponential special case: Gamma(shape = 1, rate) == Exp(rate)
    let rate = 1.75;
    for &p in &[0.01_f64, 0.1, 0.5, 0.9, 0.99] {
        let q_exact = -(1.0 - p).ln() / rate;
        let q_num = gamma_quantile(p, 1.0, rate).unwrap();
        assert!((q_num - q_exact).abs() < 1e-12);
        assert!((gamma_cdf(q_exact, 1.0, rate).unwrap() - p).abs() < 1e-14);
        assert!((gamma_sf(q_exact, 1.0, rate).unwrap() - (1.0 - p)).abs() < 1e-14);
        assert!(
            (gamma_p(1.0, rate * q_exact).unwrap() + gamma_q(1.0, rate * q_exact).unwrap() - 1.0)
                .abs()
                < 1e-14
        );
    }

    // Chi-squared df = 2 == Exp(rate = 0.5)
    for &p in &[0.05_f64, 0.5, 0.95, 0.99] {
        let c2_exact = -2.0 * (1.0 - p).ln();
        assert!((chi2_quantile(p, 2.0).unwrap() - c2_exact).abs() < 1e-12);
        assert!((chi2_cdf(c2_exact, 2.0).unwrap() - p).abs() < 1e-14);
    }

    // Cauchy (Student-t df = 1) closed-form quantile tan(pi * (p - 0.5))
    for &p in &[0.05, 0.25, 0.5, 0.75, 0.95] {
        let t_exact = (PI * (p - 0.5)).tan();
        assert!((student_t_quantile(p, 1.0).unwrap() - t_exact).abs() < 1e-12);
        assert!((student_t_cdf(t_exact, 1.0).unwrap() - p).abs() < 1e-13);
    }

    // Beta(1, b) closed-form CDF 1 - (1 - x)^b
    for &x in &[0.1, 0.35, 0.8] {
        let b = 4.2;
        assert!((beta_cdf(x, 1.0, b).unwrap() - (1.0 - (1.0 - x).powf(b))).abs() < 1e-14);
        assert!((beta_quantile(1.0 - (1.0 - x).powf(b), 1.0, b).unwrap() - x).abs() < 1e-12);
    }

    // Poisson(lambda) exact k=0 probability exp(-lambda)
    assert!((poisson_cdf(0, 3.2).unwrap() - (-3.2_f64).exp()).abs() < 1e-14);
    assert!((poisson_cdf(5, 3.2).unwrap() + poisson_sf(5, 3.2).unwrap() - 1.0).abs() < 1e-14);
    assert!((normal_cdf(normal_quantile(0.975).unwrap()).unwrap() - 0.975).abs() < 1e-14);
}

#[test]
fn test_analytical_epiestim_exact_gamma_conjugate_posterior() {
    // Hand-constructed 10-day series with known discrete SI weights [0.5, 0.5]
    let inc = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
    let prior = GammaPrior {
        shape: 2.0,
        rate: 0.4,
    };
    let cfg = EpiEstimConfig {
        serial_interval: SerialInterval::Custom(vec![0.5, 0.5]),
        prior,
        window_size: 3,
        max_cv_warning: 0.3,
    };
    let res = estimate_rt(&inc, &cfg).unwrap();
    let lambda = compute_total_infectiousness(&inc, &[0.5, 0.5]).unwrap();
    // lambda[0] = 0, lambda[1] = 5, lambda[2] = 15, lambda[3] = 25, ...
    assert!((lambda[0] - 0.0).abs() < 1e-15);
    assert!((lambda[1] - 5.0).abs() < 1e-15);
    assert!((lambda[2] - 15.0).abs() < 1e-15);

    for pt in &res.estimates {
        let sum_i: f64 = inc[pt.t_start..=pt.t_end].iter().sum();
        let sum_l: f64 = lambda[pt.t_start..=pt.t_end].iter().sum();
        let a_post = prior.shape + sum_i;
        let b_post = prior.rate + sum_l;
        assert!((pt.posterior_shape - a_post).abs() < 1e-12);
        assert!((pt.posterior_rate - b_post).abs() < 1e-12);
        assert!((pt.mean - a_post / b_post).abs() < 1e-12);
        assert!((pt.sd - a_post.sqrt() / b_post).abs() < 1e-12);
        assert!((pt.q025 - gamma_quantile(0.025, a_post, b_post).unwrap()).abs() < 1e-11);
        assert!((pt.median - gamma_quantile(0.5, a_post, b_post).unwrap()).abs() < 1e-11);
        assert!((pt.q975 - gamma_quantile(0.975, a_post, b_post).unwrap()).abs() < 1e-11);
        assert!((pt.prob_gt_one - gamma_sf(1.0, a_post, b_post).unwrap()).abs() < 1e-12);
    }
}

#[test]
fn test_analytical_epiestim_exact_renewal_fixed_r() {
    // Exact deterministic renewal series I_t = R_true * Lambda_t with large counts
    let w = discrete_si_gamma(4.7, 2.9, None).unwrap();
    let r_true = 1.85;
    let n_days = 160_usize;
    let mut inc = vec![1_000_000.0; n_days];
    for t in 1..n_days {
        let mut lam = 0.0;
        for s in 1..=t.min(w.len()) {
            lam += inc[t - s] * w[s - 1];
        }
        if t >= w.len() {
            inc[t] = r_true * lam;
        } else {
            inc[t] = 1_000_000.0 * (1.0 + 0.05 * (t as f64));
        }
    }
    let prior = GammaPrior::default();
    let cfg = EpiEstimConfig {
        serial_interval: SerialInterval::Custom(w.clone()),
        prior,
        window_size: 7,
        max_cv_warning: 0.3,
    };
    let res = estimate_rt(&inc, &cfg).unwrap();
    let lambda = compute_total_infectiousness(&inc, &w).unwrap();
    let last = res.estimates.last().unwrap();
    let sum_l: f64 = lambda[last.t_start..=last.t_end].iter().sum();
    let exact_post_mean = (prior.shape + r_true * sum_l) / (prior.rate + sum_l);
    assert!((last.mean - exact_post_mean).abs() < 1e-12);
    assert!((last.mean - r_true).abs() < 1e-7);
}

#[test]
fn test_analytical_ngm_rank1_separable_and_homogeneous() {
    // Separable rank-1 contact matrix C_{a,b} = c_a * c_b => exact K_{a,b} = (q * u_a * c_a) * (c_b / gamma_b)
    // Exact spectral radius rho(K) = q * sum_a (u_a * c_a^2 / gamma_a)
    let c_vec = [2.0, 4.0, 1.5, 3.0];
    let u_vec = [0.8, 1.0, 1.2, 0.9];
    let gamma_vec = [0.1, 0.2, 0.15, 0.25];
    let q = 0.03;
    let mut c_data = vec![0.0; 16];
    for a in 0..4 {
        for b in 0..4 {
            c_data[a * 4 + b] = c_vec[a] * c_vec[b];
        }
    }
    let params = AgeSeirvParams {
        population: vec![100_000.0; 4],
        contact_matrix: Matrix::from_vec(4, 4, c_data).unwrap(),
        transmissibility: q,
        susceptibility: u_vec.to_vec(),
        sigma: vec![0.2; 4],
        gamma: gamma_vec.to_vec(),
        ifr: vec![0.001; 4],
        vaccine_efficacy: VaccineEfficacy {
            ve_susceptibility: 0.8,
            ve_infectiousness: 0.5,
            ve_mortality: 0.9,
        },
        waning_vaccine: 0.0,
        waning_recovered: 0.0,
        vaccination: VaccinationSchedule::None,
        contact_scaling: ContactScaling::FixedPopulation,
    };
    let exact_r0: f64 = (0..4)
        .map(|a| q * u_vec[a] * c_vec[a] * c_vec[a] / gamma_vec[a])
        .sum();
    let ngm = age_seirv_r0(&params).unwrap();
    assert!((ngm.spectral_radius - exact_r0).abs() < 1e-12);

    // Check small-domain vs 16x16 large-domain NGM equivalence
    let zeros = vec![0.0; 4];
    let (f_big, v_big) = age_seirv_large_domain_fv(&params, &params.population, &zeros).unwrap();
    let ngm_big = compute_ngm(&f_big, &v_big).unwrap();
    assert!((ngm_big.spectral_radius - exact_r0).abs() < 1e-12);

    // Check homogeneous herd-immunity threshold identity 1 - 1/R0
    assert!((herd_immunity_threshold(4.0).unwrap() - 0.75).abs() < 1e-15);
    assert_eq!(herd_immunity_threshold(0.8).unwrap(), 0.0);
}

#[test]
fn test_analytical_ert_zero_transmission_steady_state() {
    let mut params = ErtParams::ert_2021_baseline(60);
    // Zero out all transmission channels -> households remain at exact steady state
    params.pi1 = 0.0;
    params.pi2 = 0.0;
    params.pi3 = 0.0;
    params.pi_d0 = 0.0;
    params.kappa = 0.0;

    let eq = solve_ert_equilibrium(&params, &ErtSolverConfig::default()).unwrap();
    let n_ss = params.steady_state_hours();
    let c_ss = params.steady_state_consumption();
    let u_r_ss = params.steady_state_utility();

    assert!(eq.max_euler_residual < 1e-12);
    for t in 0..params.horizon {
        assert!((eq.n_s[t] - n_ss).abs() < 1e-11);
        assert!((eq.c_s[t] - c_ss).abs() < 1e-10);
        assert!((eq.n_r[t] - n_ss).abs() < 1e-11);
        assert!((eq.c_r[t] - c_ss).abs() < 1e-10);
        assert!((eq.tau[t]).abs() < 1e-15);
    }
    assert!((eq.u_r[0] - u_r_ss).abs() < 1e-10);

    // Calibrate weights round-trip
    let base = ErtParams::ert_2021_baseline(250);
    let (p1, p2, p3) = calibrate_transmission_weights(
        &base,
        1.0 / 6.0,
        1.0 / 6.0,
        2.0 / 3.0,
        -((1.0 - 0.60_f64).ln()) / 0.60,
    )
    .unwrap();
    assert!((p1 - base.pi1).abs() < 1e-15);
    assert!((p2 - base.pi2).abs() < 1e-15);
    assert!((p3 - base.pi3).abs() < 1e-15);
}

#[test]
fn test_analytical_linalg_and_brent_root() {
    // 3x3 exact LU determinant, solve, inverse
    let a = Matrix::from_vec(3, 3, vec![4.0, 2.0, 1.0, 0.0, 3.0, -1.0, 2.0, 1.0, 5.0]).unwrap();
    let lu = LuDecomposition::factorize(&a).unwrap();
    // det = 4*(15 - (-1)) - 2*(0 - (-2)) + 1*(0 - 6) = 64 - 4 - 6 = 54
    assert!((lu.determinant() - 54.0).abs() < 1e-12);
    let b = vec![7.0, 2.0, 8.0];
    let x = lu.solve(&b).unwrap();
    let ax = a.matvec(&x).unwrap();
    for i in 0..3 {
        assert!((ax[i] - b[i]).abs() < 1e-13);
    }

    // Exact Cholesky SPD factorization L * L^T = A
    let spd = Matrix::from_vec(3, 3, vec![9.0, 3.0, 6.0, 3.0, 5.0, 4.0, 6.0, 4.0, 14.0]).unwrap();
    let chol = CholeskyDecomposition::factorize(&spd).unwrap();
    assert!(
        (chol.determinant() - LuDecomposition::factorize(&spd).unwrap().determinant()).abs()
            < 1e-11
    );

    // Exact Jacobi orthogonal diagonalization on 3x3 symmetric matrix with known eigenvalues 6, 3, 1
    // Construct Q * diag(6, 3, 1) * Q^T using rotation in (0,1)
    let theta = 0.43_f64;
    let (s, c) = theta.sin_cos();
    let q = Matrix::from_vec(3, 3, vec![c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]).unwrap();
    let d = Matrix::diag(&[6.0, 3.0, 1.0]).unwrap();
    let sym = q.matmul(&d).unwrap().matmul(&q.transpose()).unwrap();
    let (eigs, vecs) = jacobi_eigen_symmetric(&sym, 50, 1e-14).unwrap();
    assert!((eigs[0] - 6.0).abs() < 1e-13);
    assert!((eigs[1] - 3.0).abs() < 1e-13);
    assert!((eigs[2] - 1.0).abs() < 1e-13);
    let vt_v = vecs.transpose().matmul(&vecs).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((vt_v.get(i, j).unwrap() - expected).abs() < 1e-13);
        }
    }

    // Brent root: x^3 - 2x - 5 = 0 -> 2.0945514815423265
    let r1 = brent_root(|x| Ok(x * x * x - 2.0 * x - 5.0), 2.0, 3.0, 1e-15, 100).unwrap();
    assert!((r1 - 2.094_551_481_542_326_5).abs() < 1e-14);
    // Brent root: e^x - 4 = 0 -> ln(4)
    let r2 = brent_root(|x| Ok(E.powf(x) - 4.0), 0.0, 2.0, 1e-15, 100).unwrap();
    assert!((r2 - 4.0_f64.ln()).abs() < 1e-14);
}

#[test]
fn test_analytical_kkt_capped_simplex_projection() {
    // Active lower and upper bounds simultaneously
    let y = [12.0, 4.0, -3.0, 7.0, 2.5];
    let u = [5.0, 6.0, 4.0, 3.0, 5.0];
    let budget = 11.5;
    let x = project_capped_simplex(&y, &u, budget).unwrap();

    assert!((neumaier_sum(&x) - budget).abs() < 1e-12);
    for i in 0..5 {
        assert!(x[i] >= -1e-13 && x[i] <= u[i] + 1e-13);
    }

    // KKT Lagrange multiplier lambda:
    //   x_i = 0 => y_i - lambda <= 0
    //   0 < x_i < u_i => y_i - lambda == x_i
    //   x_i = u_i => y_i - lambda >= u_i
    let free_idx = (0..5).find(|&i| x[i] > 1e-9 && x[i] < u[i] - 1e-9).unwrap();
    let lambda = y[free_idx] - x[free_idx];
    for i in 0..5 {
        if x[i] <= 1e-10 {
            assert!(y[i] - lambda <= 1e-10);
        } else if x[i] >= u[i] - 1e-10 {
            assert!(y[i] - lambda >= u[i] - 1e-10);
        } else {
            assert!((x[i] - (y[i] - lambda)).abs() < 1e-11);
        }
    }

    // When budget > sum(u), projection clamps every coordinate to min(max(y_i, 0), u_i)
    let x_slack = project_capped_simplex(&y, &u, 100.0).unwrap();
    for i in 0..5 {
        assert!((x_slack[i] - y[i].clamp(0.0, u[i])).abs() < 1e-13);
    }
}

// ============================================================================
// 2. Finite-Difference Verification of ALL Analytical Gradients & Sensitivities
// ============================================================================

#[test]
fn test_fd_ngm_reff_vaccine_gradient_all_16_ages() {
    let (params, _, _) = canonical_16_seirv(2.5);
    let zeros = vec![0.0; 16];
    let doses: Vec<f64> = params
        .population
        .iter()
        .enumerate()
        .map(|(a, &p)| (0.05 + 0.015 * (a as f64)) * p)
        .collect();

    let (reff0, grad) = reff_vaccine_gradient(&params, &params.population, &zeros, &doses).unwrap();
    assert!(reff0 < 2.5 && reff0 > 0.5);

    let h = 2.0;
    for a in 0..16 {
        let mut dp = doses.clone();
        let mut dm = doses.clone();
        dp[a] += h;
        dm[a] -= h;
        let (rp, _) = reff_vaccine_gradient(&params, &params.population, &zeros, &dp).unwrap();
        let (rm, _) = reff_vaccine_gradient(&params, &params.population, &zeros, &dm).unwrap();
        let fd = (rp - rm) / (2.0 * h);
        let rel = (grad[a] - fd).abs() / grad[a].abs().max(1e-12);
        assert!(
            rel < 1e-8,
            "NGM Reff gradient mismatch at age {a}: exact={}, fd={fd}, rel={rel}",
            grad[a]
        );
    }
}

#[test]
fn test_fd_ngm_caswell_sensitivity_matrix() {
    let (params, _, _) = canonical_16_seirv(2.5);
    let res = age_seirv_r0(&params).unwrap();
    let k = &res.ngm;
    let sens = res.sensitivity.as_ref().unwrap();
    let elas = res.elasticity.as_ref().unwrap();

    assert!((neumaier_sum(elas.as_slice()) - 1.0).abs() < 1e-11);

    // Optimal central-difference step (~eps^(1/3) * R0) for small off-diagonal entry sens ~ 4.6e-3.
    let h = 1e-5;
    let identity = Matrix::identity(16);
    for &(a, b) in &[(0, 0), (2, 7), (7, 7), (10, 14), (15, 12)] {
        let mut kp = k.clone();
        let mut km = k.clone();
        let val = k.get(a, b).unwrap();
        kp.set(a, b, val + h).unwrap();
        km.set(a, b, val - h).unwrap();
        let rp = compute_ngm(&kp, &identity).unwrap().spectral_radius;
        let rm = compute_ngm(&km, &identity).unwrap().spectral_radius;
        let fd = (rp - rm) / (2.0 * h);
        let s_ab = sens.get(a, b).unwrap();
        let rel = (s_ab - fd).abs() / s_ab.abs().max(1e-12);
        assert!(
            rel < 1e-7,
            "Caswell sensitivity mismatch at ({a},{b}): sens={s_ab}, fd={fd}, rel={rel}"
        );
    }
}

#[test]
fn test_fd_adjoint_gradient_minimize_deaths_and_living_pop() {
    let (mut params, y0, _) = canonical_4_seirv(2.4);
    let doses = vec![40_000.0, 50_000.0, 30_000.0, 60_000.0];
    let ode_cfg = Rk45Config {
        rtol: 1e-10,
        atol: 1e-12,
        ..Rk45Config::default()
    };
    let obj = AllocationObjective::MinimizeDeaths { horizon: 120.0 };

    for scaling in [
        ContactScaling::FixedPopulation,
        ContactScaling::LivingPopulation,
    ] {
        params.contact_scaling = scaling;
        let (_, grad) =
            evaluate_objective_and_gradient(&params, &y0, &doses, &obj, &ode_cfg).unwrap();
        let h = 1.0;
        for a in 0..4 {
            let mut dp = doses.clone();
            let mut dm = doses.clone();
            dp[a] += h;
            dm[a] -= h;
            let (vp, _) =
                evaluate_objective_and_gradient(&params, &y0, &dp, &obj, &ode_cfg).unwrap();
            let (vm, _) =
                evaluate_objective_and_gradient(&params, &y0, &dm, &obj, &ode_cfg).unwrap();
            let fd = (vp - vm) / (2.0 * h);
            let rel = (grad[a] - fd).abs() / grad[a].abs().max(1e-10);
            assert!(
                rel < 1e-7,
                "MinimizeDeaths ({scaling:?}) adjoint mismatch at age {a}: grad={}, fd={fd}",
                grad[a]
            );
        }
    }
}

#[test]
fn test_fd_adjoint_gradient_minimize_yll() {
    let (params, y0, life_exp) = canonical_4_seirv(2.4);
    let doses = vec![35_000.0, 45_000.0, 55_000.0, 25_000.0];
    let ode_cfg = Rk45Config {
        rtol: 1e-10,
        atol: 1e-12,
        ..Rk45Config::default()
    };
    let obj = AllocationObjective::MinimizeYll {
        horizon: 120.0,
        life_expectancy: life_exp,
    };
    let (_, grad) = evaluate_objective_and_gradient(&params, &y0, &doses, &obj, &ode_cfg).unwrap();
    let h = 1.0;
    for a in 0..4 {
        let mut dp = doses.clone();
        let mut dm = doses.clone();
        dp[a] += h;
        dm[a] -= h;
        let (vp, _) = evaluate_objective_and_gradient(&params, &y0, &dp, &obj, &ode_cfg).unwrap();
        let (vm, _) = evaluate_objective_and_gradient(&params, &y0, &dm, &obj, &ode_cfg).unwrap();
        let fd = (vp - vm) / (2.0 * h);
        let rel = (grad[a] - fd).abs() / grad[a].abs().max(1e-10);
        assert!(
            rel < 1e-7,
            "MinimizeYll adjoint mismatch at age {a}: grad={}, fd={fd}",
            grad[a]
        );
    }
}

#[test]
fn test_fd_adjoint_gradient_minimize_infections() {
    let (params, y0, _) = canonical_4_seirv(2.3);
    let doses = vec![20_000.0, 60_000.0, 40_000.0, 15_000.0];
    let ode_cfg = Rk45Config {
        rtol: 1e-10,
        atol: 1e-12,
        ..Rk45Config::default()
    };
    let obj = AllocationObjective::MinimizeInfections { horizon: 100.0 };
    let (_, grad) = evaluate_objective_and_gradient(&params, &y0, &doses, &obj, &ode_cfg).unwrap();
    let h = 1.0;
    for a in 0..4 {
        let mut dp = doses.clone();
        let mut dm = doses.clone();
        dp[a] += h;
        dm[a] -= h;
        let (vp, _) = evaluate_objective_and_gradient(&params, &y0, &dp, &obj, &ode_cfg).unwrap();
        let (vm, _) = evaluate_objective_and_gradient(&params, &y0, &dm, &obj, &ode_cfg).unwrap();
        let fd = (vp - vm) / (2.0 * h);
        let rel = (grad[a] - fd).abs() / grad[a].abs().max(1e-10);
        assert!(
            rel < 1e-7,
            "MinimizeInfections adjoint mismatch at age {a}: grad={}, fd={fd}",
            grad[a]
        );
    }
}

#[test]
fn test_fd_adjoint_gradient_minimize_economic_loss() {
    let (mut params, y0, _) = canonical_4_seirv(2.4);
    params.contact_scaling = ContactScaling::LivingPopulation;
    let doses = vec![30_000.0, 40_000.0, 50_000.0, 70_000.0];
    let ode_cfg = Rk45Config {
        rtol: 1e-10,
        atol: 1e-12,
        ..Rk45Config::default()
    };
    let obj = AllocationObjective::MinimizeEconomicLoss {
        horizon: 110.0,
        vsl_by_age: vec![10_000_000.0, 8_000_000.0, 5_000_000.0, 2_000_000.0],
        infection_cost_by_age: vec![1_200.0, 2_500.0, 4_000.0, 9_500.0],
    };
    let (_, grad) = evaluate_objective_and_gradient(&params, &y0, &doses, &obj, &ode_cfg).unwrap();
    let h = 1.0;
    for a in 0..4 {
        let mut dp = doses.clone();
        let mut dm = doses.clone();
        dp[a] += h;
        dm[a] -= h;
        let (vp, _) = evaluate_objective_and_gradient(&params, &y0, &dp, &obj, &ode_cfg).unwrap();
        let (vm, _) = evaluate_objective_and_gradient(&params, &y0, &dm, &obj, &ode_cfg).unwrap();
        let fd = (vp - vm) / (2.0 * h);
        let rel = (grad[a] - fd).abs() / grad[a].abs().max(1e-6);
        assert!(
            rel < 1e-6,
            "MinimizeEconomicLoss adjoint mismatch at age {a}: grad={}, fd={fd}",
            grad[a]
        );
    }
}

#[test]
fn test_fd_vaccine_opt_minimize_reff_and_16group_adjoint() {
    let (params, y0, _) = canonical_16_seirv(2.5);
    let doses: Vec<f64> = params
        .population
        .iter()
        .enumerate()
        .map(|(a, &p)| (0.08 + 0.01 * (a as f64)) * p)
        .collect();
    let ode_cfg = Rk45Config {
        rtol: 1e-10,
        atol: 1e-12,
        ..Rk45Config::default()
    };

    // MinimizeReff gradient through evaluate_objective_and_gradient across all 16 strata
    let (_, grad_reff) = evaluate_objective_and_gradient(
        &params,
        &y0,
        &doses,
        &AllocationObjective::MinimizeReff,
        &ode_cfg,
    )
    .unwrap();
    let h = 2.0;
    for a in 0..16 {
        let mut dp = doses.clone();
        let mut dm = doses.clone();
        dp[a] += h;
        dm[a] -= h;
        let (vp, _) = evaluate_objective_and_gradient(
            &params,
            &y0,
            &dp,
            &AllocationObjective::MinimizeReff,
            &ode_cfg,
        )
        .unwrap();
        let (vm, _) = evaluate_objective_and_gradient(
            &params,
            &y0,
            &dm,
            &AllocationObjective::MinimizeReff,
            &ode_cfg,
        )
        .unwrap();
        let fd = (vp - vm) / (2.0 * h);
        let rel = (grad_reff[a] - fd).abs() / grad_reff[a].abs().max(1e-12);
        assert!(rel < 1e-8, "MinimizeReff grad mismatch at {a}: rel={rel}");
    }

    // Spot-check 16-group MinimizeDeaths continuous adjoint gradient
    let obj_d = AllocationObjective::MinimizeDeaths { horizon: 90.0 };
    let (_, grad_d) =
        evaluate_objective_and_gradient(&params, &y0, &doses, &obj_d, &ode_cfg).unwrap();
    for &a in &[0_usize, 4, 9, 15] {
        let mut dp = doses.clone();
        let mut dm = doses.clone();
        dp[a] += h;
        dm[a] -= h;
        let (vp, _) = evaluate_objective_and_gradient(&params, &y0, &dp, &obj_d, &ode_cfg).unwrap();
        let (vm, _) = evaluate_objective_and_gradient(&params, &y0, &dm, &obj_d, &ode_cfg).unwrap();
        let fd = (vp - vm) / (2.0 * h);
        let rel = (grad_d[a] - fd).abs() / grad_d[a].abs().max(1e-10);
        assert!(
            rel < 1e-6,
            "16-group MinimizeDeaths adjoint mismatch at {a}: rel={rel}"
        );
    }
}

#[test]
fn test_fd_ert_bellman_foc_and_euler_optimality() {
    let params = ErtParams::ert_2021_baseline(150);
    let mut mu = vec![0.0; 150];
    for m in &mut mu[10..35] {
        *m = 0.15;
    }
    let eq = solve_ert_containment(&params, &mu, &ErtSolverConfig::default()).unwrap();
    assert!(eq.max_euler_residual < 1e-11);

    let a = params.productivity_a;
    let theta = params.theta;
    let beta = params.beta;
    // Check Bellman derivative dV/dn_s == 0 at equilibrium n_s[t] using central finite differences
    for &t in &[5_usize, 15, 25, 50] {
        let gam = eq.transfer[t];
        let one_plus_mu = 1.0 + mu[t];
        let it = eq.i[t];
        let ci = eq.c_i[t];
        let ni = eq.n_i[t];
        let ns_opt = eq.n_s[t];

        let bellman_rhs = |ns: f64| -> f64 {
            let cs = (a * ns + gam) / one_plus_mu;
            let u = params.u_bar + cs.ln() - 0.5 * theta * ns * ns;
            let tau = (params.pi1 * cs * (it * ci) + params.pi2 * ns * (it * ni) + params.pi3 * it)
                .clamp(0.0, 1.0);
            u + beta * ((1.0 - tau) * eq.u_s[t + 1] + tau * eq.u_i[t + 1])
        };

        let eps = 1e-3;
        let dv_dn = (bellman_rhs(ns_opt + eps) - bellman_rhs(ns_opt - eps)) / (2.0 * eps);
        assert!(
            dv_dn.abs() < 1e-8,
            "ERT Bellman FOC violated at t={t}: dV/dn={dv_dn}"
        );
        // Strict concavity check: perturbed choices achieve strictly lower value
        assert!(bellman_rhs(ns_opt) >= bellman_rhs(ns_opt + 0.05) - 1e-12);
        assert!(bellman_rhs(ns_opt) >= bellman_rhs(ns_opt - 0.05) - 1e-12);
    }
}

// ============================================================================
// 3. Monte Carlo Unbiasedness & CI Coverage on Synthetic DGPs
// ============================================================================

#[test]
fn test_mc_renewal_qmle_unbiasedness_and_coverage() {
    let si = discrete_si_gamma(4.7, 2.9, None).unwrap();
    let r_true = 1.65_f64;
    let m_reps = 250_usize;
    let n_days = 45_usize;
    let win = (16_usize, 44_usize);
    let df = (win.1 - win.0) as f64;
    let t_crit = student_t_quantile(0.975, df).unwrap();

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(202601);
    let mut r_hats = WelfordStats::new();
    let mut phi_hats = WelfordStats::new();
    let mut covered_hc1 = 0_usize;
    let mut covered_analytic = 0_usize;

    for _ in 0..m_reps {
        let mut inc = vec![35.0_f64; n_days];
        for t in 1..n_days {
            let mut lam = 0.0_f64;
            for s in 1..=t.min(si.len()) {
                lam += inc[t - s] * si[s - 1];
            }
            inc[t] = rng.poisson((r_true * lam).max(0.1)).unwrap() as f64;
        }
        let res = estimate_renewal_qmle(&inc, &si, win, None, 0, 1).unwrap();
        r_hats.push(res.r_hat).unwrap();
        phi_hats.push(res.dispersion_phi).unwrap();
        if (res.r_hat - r_true).abs() <= t_crit * res.se_sandwich_hc1 {
            covered_hc1 += 1;
        }
        if (res.r_hat - r_true).abs() <= 1.959_963_984_540_054 * res.se_analytic {
            covered_analytic += 1;
        }
    }

    let mean_r = r_hats.mean().unwrap();
    let mc_se = r_hats.sample_std().unwrap() / (m_reps as f64).sqrt();
    assert!(
        (mean_r - r_true).abs() < 4.0 * mc_se + 0.01,
        "QMLE bias check failed: mean={mean_r}, true={r_true}, mc_se={mc_se}"
    );
    let mean_phi = phi_hats.mean().unwrap();
    assert!(
        (mean_phi - 1.0).abs() < 0.12,
        "Poisson dispersion should be ~1.0, got {mean_phi}"
    );
    let cov_hc1 = (covered_hc1 as f64) / (m_reps as f64);
    let cov_ana = (covered_analytic as f64) / (m_reps as f64);
    assert!(
        (0.89..=0.99).contains(&cov_hc1),
        "HC1 95% CI coverage out of bounds: {cov_hc1}"
    );
    assert!(
        (0.90..=0.99).contains(&cov_ana),
        "Analytic 95% CI coverage out of bounds: {cov_ana}"
    );
}

#[test]
fn test_mc_epiestim_bayesian_credible_interval_coverage() {
    let si = discrete_si_gamma(4.7, 2.9, None).unwrap();
    let r_true = 1.45_f64;
    let m_reps = 200_usize;
    let n_days = 42_usize;
    let cfg = EpiEstimConfig {
        serial_interval: SerialInterval::Custom(si.clone()),
        prior: GammaPrior::default(),
        window_size: 7,
        max_cv_warning: 0.3,
    };

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(202602);
    let mut post_means = WelfordStats::new();
    let mut covered = 0_usize;

    for _ in 0..m_reps {
        let mut inc = vec![30.0_f64; n_days];
        for t in 1..n_days {
            let mut lam = 0.0_f64;
            for s in 1..=t.min(si.len()) {
                lam += inc[t - s] * si[s - 1];
            }
            inc[t] = rng.poisson((r_true * lam).max(0.1)).unwrap() as f64;
        }
        let rt = estimate_rt(&inc, &cfg).unwrap();
        let pt = rt.estimates.last().unwrap();
        post_means.push(pt.mean).unwrap();
        if r_true >= pt.q025 && r_true <= pt.q975 {
            covered += 1;
        }
    }

    let mean_est = post_means.mean().unwrap();
    assert!(
        (mean_est - r_true).abs() < 0.02,
        "EpiEstim posterior mean mismatch: {mean_est} vs {r_true}"
    );
    let coverage = (covered as f64) / (m_reps as f64);
    assert!(
        (0.89..=0.99).contains(&coverage),
        "EpiEstim 95% CrI coverage out of bounds: {coverage}"
    );
}

#[test]
fn test_mc_growth_rate_regression_unbiasedness_and_coverage() {
    let r_true = 0.12_f64;
    let alpha_true = 3.5_f64;
    let n_obs = 25_usize;
    let times: Vec<f64> = (0..n_obs).map(|i| i as f64).collect();
    let df = (n_obs - 2) as f64;
    let t_crit = student_t_quantile(0.975, df).unwrap();

    let m_reps = 250_usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(202603);
    let mut r_stats = WelfordStats::new();
    let mut covered = 0_usize;

    for _ in 0..m_reps {
        // Heteroskedastic log-normal noise: sd scales gently with t
        let inc: Vec<f64> = times
            .iter()
            .map(|&t| {
                let sd = 0.04 + 0.003 * t;
                let eps = rng.normal(0.0, sd).unwrap();
                (alpha_true + r_true * t + eps).exp()
            })
            .collect();
        let est = estimate_exponential_growth_rate(&times, &inc, None, None, 0, 1).unwrap();
        r_stats.push(est.growth_rate).unwrap();
        if (est.growth_rate - r_true).abs() <= t_crit * est.se_sandwich_hc1 {
            covered += 1;
        }
    }

    let mean_r = r_stats.mean().unwrap();
    let se_mean = r_stats.sample_std().unwrap() / (m_reps as f64).sqrt();
    assert!(
        (mean_r - r_true).abs() < 4.0 * se_mean,
        "OLS growth rate bias: {mean_r} vs {r_true}"
    );
    let coverage = (covered as f64) / (m_reps as f64);
    assert!(
        (0.89..=0.99).contains(&coverage),
        "HC1 95% CI coverage out of bounds: {coverage}"
    );
}

#[test]
fn test_mc_ngm_delta_method_vs_monte_carlo_se() {
    let (params, _, _) = canonical_16_seirv(2.4);
    let res =
        estimate_ngm_r0_uncertainty_parallel(&params, 0.04, 0.03, 0.02, 4_000, 777, 2).unwrap();
    let rel_se_diff = (res.analytic_se - res.monte_carlo_se).abs() / res.analytic_se;
    assert!(
        rel_se_diff < 0.06,
        "Delta SE {} vs MC SE {} diverged (rel={rel_se_diff})",
        res.analytic_se,
        res.monte_carlo_se
    );
    assert!(res.ci95_lower < res.r0_point && res.r0_point < res.ci95_upper);
}

#[test]
fn test_mc_rng_moments_both_engines() {
    let mut r_pp = Xoshiro256PlusPlus::seed_from_u64(111);
    let mut r_ss = Xoshiro256StarStar::seed_from_u64(222);
    let n = 40_000;
    let mut g_stats = WelfordStats::new();
    let mut b_stats = WelfordStats::new();
    let mut p_stats = WelfordStats::new();
    let mut n_stats = WelfordStats::new();

    for _ in 0..n {
        g_stats.push(r_pp.gamma(4.0, 2.0).unwrap()).unwrap(); // mean=2, var=1
        b_stats.push(r_pp.beta(3.0, 6.0).unwrap()).unwrap(); // mean=1/3, var=2/90=0.0222
        p_stats.push(r_pp.poisson(12.0).unwrap() as f64).unwrap(); // mean=12, var=12
        n_stats.push(r_ss.box_muller_normal()).unwrap(); // mean=0, var=1
    }
    assert!((g_stats.mean().unwrap() - 2.0).abs() < 0.03);
    assert!((g_stats.sample_variance().unwrap() - 1.0).abs() < 0.04);
    assert!((b_stats.mean().unwrap() - 1.0 / 3.0).abs() < 0.01);
    assert!((p_stats.mean().unwrap() - 12.0).abs() < 0.12);
    assert!((p_stats.sample_variance().unwrap() - 12.0).abs() < 0.35);
    assert!(n_stats.mean().unwrap().abs() < 0.03);
    assert!((n_stats.sample_variance().unwrap() - 1.0).abs() < 0.04);
}

// ============================================================================
// 4. Numerical Invariance Tests (Scaling, Permutation, Thread Determinism)
// ============================================================================

#[test]
fn test_invariance_population_scaling_sir_seir_seirv() {
    let scale = 37.5_f64;
    let t_eval: Vec<f64> = (0..=120).step_by(10).map(|d| d as f64).collect();
    let cfg = Rk45Config {
        rtol: 1e-11,
        atol: 1e-13,
        ..Rk45Config::default()
    };

    // SIR scaling invariance
    let p1 = SirParams {
        beta: 0.35,
        gamma: 0.14,
        population: 100_000.0,
    };
    let p2 = SirParams {
        population: p1.population * scale,
        ..p1
    };
    let s1 = solve_rk45(
        &SirModel { params: p1 },
        (0.0, 120.0),
        &[99_900.0, 100.0, 0.0],
        Some(&t_eval),
        &cfg,
        false,
    )
    .unwrap();
    let s2 = solve_rk45(
        &SirModel { params: p2 },
        (0.0, 120.0),
        &[99_900.0 * scale, 100.0 * scale, 0.0],
        Some(&t_eval),
        &cfg,
        false,
    )
    .unwrap();
    for (y1, y2) in s1.y.iter().zip(s2.y.iter()) {
        for c in 0..3 {
            assert!((y1[c] / p1.population - y2[c] / p2.population).abs() < 1e-11);
        }
    }

    // 16-group POLYMOD SEIR-V population scaling invariance
    let (mut sp1, y0_1, _) = canonical_16_seirv(2.3);
    let mut sp2 = sp1.clone();
    for pop in &mut sp2.population {
        *pop *= scale;
    }
    let y0_2: Vec<f64> = y0_1.iter().map(|&v| v * scale).collect();
    sp1.contact_scaling = ContactScaling::LivingPopulation;
    sp2.contact_scaling = ContactScaling::LivingPopulation;

    let r0_1 = age_seirv_r0(&sp1).unwrap().spectral_radius;
    let r0_2 = age_seirv_r0(&sp2).unwrap().spectral_radius;
    assert!((r0_1 - r0_2).abs() < 1e-13);

    let sol1 = solve_rk45(
        &AgeSeirvModel::new(sp1.clone()).unwrap(),
        (0.0, 120.0),
        &y0_1,
        Some(&t_eval),
        &cfg,
        false,
    )
    .unwrap();
    let sol2 = solve_rk45(
        &AgeSeirvModel::new(sp2.clone()).unwrap(),
        (0.0, 120.0),
        &y0_2,
        Some(&t_eval),
        &cfg,
        false,
    )
    .unwrap();
    let pop1 = neumaier_sum(&sp1.population);
    let pop2 = neumaier_sum(&sp2.population);
    for (a1, a2) in sol1.y.iter().zip(sol2.y.iter()) {
        for k in 0..a1.len() {
            assert!((a1[k] / pop1 - a2[k] / pop2).abs() < 1e-10);
        }
    }
}

#[test]
fn test_invariance_age_stratum_permutation_seirv_ngm_and_vaccine_opt() {
    let (params, y0, life_exp) = canonical_4_seirv(2.4);
    let perm = [2_usize, 0, 3, 1];

    let mut c_perm_data = Vec::with_capacity(16);
    for &pa in &perm {
        for &pb in &perm {
            c_perm_data.push(params.contact_matrix.get(pa, pb).unwrap());
        }
    }
    let p_perm = AgeSeirvParams {
        population: perm.iter().map(|&i| params.population[i]).collect(),
        contact_matrix: Matrix::from_vec(4, 4, c_perm_data).unwrap(),
        transmissibility: params.transmissibility,
        susceptibility: perm.iter().map(|&i| params.susceptibility[i]).collect(),
        sigma: perm.iter().map(|&i| params.sigma[i]).collect(),
        gamma: perm.iter().map(|&i| params.gamma[i]).collect(),
        ifr: perm.iter().map(|&i| params.ifr[i]).collect(),
        vaccine_efficacy: params.vaccine_efficacy,
        waning_vaccine: params.waning_vaccine,
        waning_recovered: params.waning_recovered,
        vaccination: VaccinationSchedule::None,
        contact_scaling: params.contact_scaling,
    };

    let mut y0_perm = vec![0.0; y0.len()];
    for (new_a, &old_a) in perm.iter().enumerate() {
        for c in 0..SEIRV_COMPARTMENTS_PER_AGE {
            y0_perm[new_a * SEIRV_COMPARTMENTS_PER_AGE + c] =
                y0[old_a * SEIRV_COMPARTMENTS_PER_AGE + c];
        }
    }
    let le_perm: Vec<f64> = perm.iter().map(|&i| life_exp[i]).collect();

    // NGM R0 permutation invariance
    let r0_orig = age_seirv_r0(&params).unwrap().spectral_radius;
    let r0_perm = age_seirv_r0(&p_perm).unwrap().spectral_radius;
    assert!((r0_orig - r0_perm).abs() < 1e-13);

    // Adjoint YLL objective & gradient permutation equivariance
    let doses_orig = vec![30_000.0, 40_000.0, 50_000.0, 20_000.0];
    let doses_perm: Vec<f64> = perm.iter().map(|&i| doses_orig[i]).collect();
    let ode_cfg = Rk45Config {
        rtol: 1e-10,
        atol: 1e-12,
        ..Rk45Config::default()
    };
    let (v_orig, g_orig) = evaluate_objective_and_gradient(
        &params,
        &y0,
        &doses_orig,
        &AllocationObjective::MinimizeYll {
            horizon: 90.0,
            life_expectancy: life_exp,
        },
        &ode_cfg,
    )
    .unwrap();
    let (v_perm, g_perm) = evaluate_objective_and_gradient(
        &p_perm,
        &y0_perm,
        &doses_perm,
        &AllocationObjective::MinimizeYll {
            horizon: 90.0,
            life_expectancy: le_perm,
        },
        &ode_cfg,
    )
    .unwrap();
    assert!((v_orig - v_perm).abs() < 1e-9);
    for (new_a, &old_a) in perm.iter().enumerate() {
        assert!((g_perm[new_a] - g_orig[old_a]).abs() < 1e-9);
    }

    // Optimal allocation invariance under permutation
    let ub_orig = vec![200_000.0; 4];
    let ub_perm = vec![200_000.0; 4];
    let opt_cfg = VaccineOptimizerConfig {
        kkt_tol: 1e-7,
        max_iter: 100,
        ..VaccineOptimizerConfig::default()
    };
    let res_orig = optimize_vaccine_allocation(
        &params,
        &y0,
        &AllocationObjective::MinimizeDeaths { horizon: 90.0 },
        &AllocationConstraints {
            total_budget: 250_000.0,
            upper_bounds: ub_orig,
        },
        &opt_cfg,
        &ode_cfg,
    )
    .unwrap();
    let res_perm = optimize_vaccine_allocation(
        &p_perm,
        &y0_perm,
        &AllocationObjective::MinimizeDeaths { horizon: 90.0 },
        &AllocationConstraints {
            total_budget: 250_000.0,
            upper_bounds: ub_perm,
        },
        &opt_cfg,
        &ode_cfg,
    )
    .unwrap();
    assert!((res_orig.objective_value - res_perm.objective_value).abs() < 1e-6);
}

#[test]
fn test_invariance_row_permutation_regression_and_least_squares() {
    let times = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let inc = [100.0, 118.0, 134.0, 160.0, 185.0, 219.0, 260.0, 305.0];
    let cids = [0, 0, 1, 1, 2, 2, 3, 3];

    let perm = [5_usize, 1, 7, 0, 4, 2, 6, 3];
    let times_p: Vec<f64> = perm.iter().map(|&i| times[i]).collect();
    let inc_p: Vec<f64> = perm.iter().map(|&i| inc[i]).collect();
    let cids_p: Vec<usize> = perm.iter().map(|&i| cids[i]).collect();

    let e1 = estimate_exponential_growth_rate(&times, &inc, Some(&cids), Some((0.2, 0.14)), 0, 1)
        .unwrap();
    let e2 =
        estimate_exponential_growth_rate(&times_p, &inc_p, Some(&cids_p), Some((0.2, 0.14)), 0, 1)
            .unwrap();
    assert!((e1.growth_rate - e2.growth_rate).abs() < 1e-14);
    assert!((e1.intercept - e2.intercept).abs() < 1e-13);
    assert!((e1.se_ols - e2.se_ols).abs() < 1e-14);
    assert!((e1.se_sandwich_hc1 - e2.se_sandwich_hc1).abs() < 1e-14);
    assert!((e1.se_cluster.unwrap() - e2.se_cluster.unwrap()).abs() < 1e-14);
    assert!((e1.r_squared - e2.r_squared).abs() < 1e-14);

    // Householder QR least squares row permutation invariance
    let a = Matrix::from_vec(
        5,
        2,
        vec![1.0, 2.0, 1.0, 5.0, 1.0, -1.0, 1.0, 3.5, 1.0, 0.5],
    )
    .unwrap();
    let b = [4.1, 10.2, -1.8, 7.1, 1.2];
    let perm5 = [3_usize, 0, 4, 1, 2];
    let a_p = Matrix::from_vec(
        5,
        2,
        perm5
            .iter()
            .flat_map(|&r| [a.get(r, 0).unwrap(), a.get(r, 1).unwrap()])
            .collect(),
    )
    .unwrap();
    let b_p: Vec<f64> = perm5.iter().map(|&r| b[r]).collect();

    let beta1 = solve_least_squares(&a, &b).unwrap();
    let beta2 = solve_least_squares(&a_p, &b_p).unwrap();
    assert!((beta1[0] - beta2[0]).abs() < 1e-13);
    assert!((beta1[1] - beta2[1]).abs() < 1e-13);
}

#[test]
fn test_invariance_multithread_vs_singlethread_all_parallel_apis() {
    let (params, y0, life_exp) = canonical_4_seirv(2.4);
    let t_eval: Vec<f64> = (0..=60).step_by(10).map(|d| d as f64).collect();
    let ode_cfg = Rk45Config::default();

    // 1. SEIR-V ensemble
    let unc1 = UncertaintySpec {
        num_trajectories: 16,
        seed: 42,
        num_threads: 1,
        transmissibility_log_sd: 0.10,
        sigma_log_sd: 0.05,
        gamma_log_sd: 0.05,
        ifr_log_sd: 0.10,
        ve_s_sd: 0.04,
    };
    let unc4 = UncertaintySpec {
        num_threads: 4,
        ..unc1.clone()
    };
    let ens1 = run_seirv_ensemble(&params, &y0, &t_eval, &unc1, &ode_cfg).unwrap();
    let ens4 = run_seirv_ensemble(&params, &y0, &t_eval, &unc4, &ode_cfg).unwrap();
    assert_eq!(ens1, ens4);

    // 2. EpiEstim parallel Rt & uncertain SI
    let si = discrete_si_gamma(4.7, 2.9, None).unwrap();
    let inc: Vec<f64> = (0..60).map(|t| 20.0 * (0.05 * (t as f64)).exp()).collect();
    let epi_cfg = EpiEstimConfig::default();
    let rt1 = estimate_rt_parallel(&inc, &epi_cfg, 1).unwrap();
    let rt4 = estimate_rt_parallel(&inc, &epi_cfg, 4).unwrap();
    assert_eq!(rt1, rt4);

    let spec = UncertainSiSpec {
        mean_si: 4.7,
        std_mean_si: 0.5,
        min_mean_si: 2.5,
        max_mean_si: 7.5,
        std_si: 2.9,
        std_std_si: 0.4,
        min_std_si: 1.0,
        max_std_si: 5.5,
        num_si_samples: 20,
        seed: 99,
    };
    let u1 =
        estimate_rt_uncertain_si_parallel(&inc, &spec, &GammaPrior::default(), 7, 0.3, 1).unwrap();
    let u4 =
        estimate_rt_uncertain_si_parallel(&inc, &spec, &GammaPrior::default(), 7, 0.3, 4).unwrap();
    assert_eq!(u1, u4);

    // 3. Renewal QMLE & regime change
    let q1 = estimate_renewal_qmle_parallel(&inc, &si, (15, 45), None, 200, 17, 1).unwrap();
    let q4 = estimate_renewal_qmle_parallel(&inc, &si, (15, 45), None, 200, 17, 4).unwrap();
    assert_eq!(q1, q4);

    let rc1 = test_rt_regime_change_parallel(&inc, &si, (15, 30), (35, 55), 200, 77, 1).unwrap();
    let rc4 = test_rt_regime_change_parallel(&inc, &si, (15, 30), (35, 55), 200, 77, 4).unwrap();
    assert_eq!(rc1, rc4);

    // 4. Growth rate regression
    let times: Vec<f64> = (0..25).map(|t| t as f64).collect();
    let gr1 = estimate_exponential_growth_rate_parallel(
        &times,
        &inc[..25],
        None,
        Some((0.2, 0.14)),
        200,
        55,
        1,
    )
    .unwrap();
    let gr4 = estimate_exponential_growth_rate_parallel(
        &times,
        &inc[..25],
        None,
        Some((0.2, 0.14)),
        200,
        55,
        4,
    )
    .unwrap();
    assert_eq!(gr1, gr4);

    // 5. NGM R0 uncertainty
    let ngm1 =
        estimate_ngm_r0_uncertainty_parallel(&params, 0.04, 0.03, 0.02, 200, 123, 1).unwrap();
    let ngm4 =
        estimate_ngm_r0_uncertainty_parallel(&params, 0.04, 0.03, 0.02, 200, 123, 4).unwrap();
    assert_eq!(ngm1, ngm4);

    // 6. Vaccine allocation optimization & strategy comparison
    let constraints = AllocationConstraints {
        total_budget: 200_000.0,
        upper_bounds: vec![150_000.0; 4],
    };
    let opt_cfg = VaccineOptimizerConfig {
        max_iter: 40,
        ..VaccineOptimizerConfig::default()
    };
    let obj = AllocationObjective::MinimizeYll {
        horizon: 60.0,
        life_expectancy: life_exp,
    };
    let vo1 = optimize_vaccine_allocation_parallel(
        &params,
        &y0,
        &obj,
        &constraints,
        &opt_cfg,
        &ode_cfg,
        1,
    )
    .unwrap();
    let vo4 = optimize_vaccine_allocation_parallel(
        &params,
        &y0,
        &obj,
        &constraints,
        &opt_cfg,
        &ode_cfg,
        4,
    )
    .unwrap();
    assert_eq!(vo1, vo4);

    let cmp1 = compare_allocation_strategies_parallel(
        &params,
        &y0,
        &obj,
        &constraints,
        &opt_cfg,
        &ode_cfg,
        1,
    )
    .unwrap();
    let cmp4 = compare_allocation_strategies_parallel(
        &params,
        &y0,
        &obj,
        &constraints,
        &opt_cfg,
        &ode_cfg,
        4,
    )
    .unwrap();
    assert_eq!(cmp1, cmp4);

    // 7. ERT proportional containment grid search
    let ert_p = ErtParams::ert_2021_baseline(60);
    let ert_cfg = ErtSolverConfig::default();
    let ep1 = optimize_ert_proportional_containment_parallel(&ert_p, &ert_cfg, 4.0, 4, 1).unwrap();
    let ep4 = optimize_ert_proportional_containment_parallel(&ert_p, &ert_cfg, 4.0, 4, 4).unwrap();
    assert!((ep1.0 - ep4.0).abs() < 1e-15);
    assert!((ep1.1.welfare_w0 - ep4.1.welfare_w0).abs() < 1e-14);
}

// ============================================================================
// 5. Edge-Case & Robustness Tests (Zero Panics!)
// ============================================================================

#[test]
fn test_edge_nan_inf_rejection_across_all_modules() {
    // Special functions
    assert!(matches!(
        ln_gamma(f64::NAN),
        Err(EpidemicError::InvalidParameter { .. })
    ));
    assert!(matches!(
        ln_gamma(f64::INFINITY),
        Err(EpidemicError::InvalidParameter { .. })
    ));
    assert!(matches!(
        normal_cdf(f64::NAN),
        Err(EpidemicError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        normal_quantile(f64::NAN),
        Err(EpidemicError::InvalidParameter { .. })
    ));
    assert!(matches!(
        gamma_quantile(0.5, f64::NAN, 1.0),
        Err(EpidemicError::InvalidParameter { .. })
    ));

    // Matrix & linear algebra
    assert!(Matrix::from_vec(2, 2, vec![1.0, f64::NAN, 0.0, 1.0]).is_err());
    assert!(Matrix::from_vec(2, 2, vec![1.0, f64::INFINITY, 0.0, 1.0]).is_err());
    assert!(log_sum_exp(&[1.0, f64::NAN]).is_err());
    let mut ws = WelfordStats::new();
    assert!(ws.push(f64::NAN).is_err());
    assert!(ws.push(f64::NEG_INFINITY).is_err());
    assert!(quantile_sorted(&[1.0, f64::NAN], 0.5).is_err());

    // ODE solver
    let sir = SirModel {
        params: SirParams {
            beta: 0.3,
            gamma: 0.1,
            population: 1000.0,
        },
    };
    assert!(solve_rk45(
        &sir,
        (0.0, f64::NAN),
        &[990.0, 10.0, 0.0],
        None,
        &Rk45Config::default(),
        false
    )
    .is_err());
    assert!(solve_rk45(
        &sir,
        (0.0, 10.0),
        &[990.0, f64::NAN, 0.0],
        None,
        &Rk45Config::default(),
        false
    )
    .is_err());
    assert!(SirParams {
        beta: f64::INFINITY,
        gamma: 0.1,
        population: 1000.0
    }
    .validate()
    .is_err());
    assert!(SeirParams {
        beta: 0.3,
        sigma: f64::NAN,
        gamma: 0.1,
        population: 1000.0
    }
    .validate()
    .is_err());

    // EpiEstim
    assert!(discrete_si_gamma(f64::NAN, 2.0, None).is_err());
    assert!(estimate_rt(&[10.0, f64::NAN, 12.0, 14.0], &EpiEstimConfig::default()).is_err());
    assert!(estimate_rt(
        &[10.0, f64::INFINITY, 12.0, 14.0],
        &EpiEstimConfig::default()
    )
    .is_err());

    // ERT Macro
    let mut ert_bad = ErtParams::ert_2021_baseline(20);
    ert_bad.beta = f64::NAN;
    assert!(solve_ert_equilibrium(&ert_bad, &ErtSolverConfig::default()).is_err());
    let ert_ok = ErtParams::ert_2021_baseline(20);
    let mut mu_bad = vec![0.0; 20];
    mu_bad[3] = f64::INFINITY;
    assert!(solve_ert_containment(&ert_ok, &mu_bad, &ErtSolverConfig::default()).is_err());

    // Vaccine Opt & JSON
    assert!(project_capped_simplex(&[1.0, f64::NAN], &[2.0, 2.0], 1.0).is_err());
    assert!(project_capped_simplex(&[1.0, 1.0], &[2.0, 2.0], f64::INFINITY).is_err());
    assert!(JsonValue::Number(f64::NAN).to_json_string(false).is_err());
    assert!(JsonValue::Number(f64::NEG_INFINITY)
        .to_json_string(false)
        .is_err());
}

#[test]
fn test_edge_singular_collinear_and_rank_deficient_inputs() {
    // Singular square matrix -> LU error
    let singular =
        Matrix::from_vec(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 1.0, 1.0]).unwrap();
    assert!(matches!(
        LuDecomposition::factorize(&singular),
        Err(EpidemicError::SingularMatrix { .. })
    ));

    // Zero matrix -> LU error
    let zero_mat = Matrix::zeros(3, 3);
    assert!(LuDecomposition::factorize(&zero_mat).is_err());

    // Non-SPD (indefinite) matrix -> Cholesky error
    let indef = Matrix::from_vec(2, 2, vec![1.0, 3.0, 3.0, 1.0]).unwrap();
    assert!(matches!(
        CholeskyDecomposition::factorize(&indef),
        Err(EpidemicError::SingularMatrix { .. })
    ));

    // Rank-deficient rectangular design matrix -> least squares error
    let collinear = Matrix::from_vec(4, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0]).unwrap();
    assert!(matches!(
        solve_least_squares(&collinear, &[1.0, 2.0, 3.0, 4.0]),
        Err(EpidemicError::SingularMatrix { .. })
    ));

    // Singular transition matrix V in compute_ngm -> clean error
    let f = Matrix::identity(2);
    let v_sing = Matrix::from_vec(2, 2, vec![1.0, 0.0, 2.0, 0.0]).unwrap();
    assert!(matches!(
        compute_ngm(&f, &v_sing),
        Err(EpidemicError::SingularMatrix { .. })
    ));

    // Constant time vector in exponential growth regression -> clean error
    assert!(estimate_exponential_growth_rate(
        &[5.0, 5.0, 5.0, 5.0],
        &[10.0, 20.0, 30.0, 40.0],
        None,
        None,
        0,
        1
    )
    .is_err());

    // Single-cluster error when cluster_ids has < 2 clusters or non-positive incidence
    assert!(estimate_exponential_growth_rate(
        &[0.0, 1.0, 2.0, 3.0],
        &[10.0, 0.0, 20.0, 30.0],
        None,
        None,
        0,
        1
    )
    .is_err());
}

#[test]
fn test_edge_tiny_n_zero_incidence_and_degenerate_inputs() {
    // Empty or too-short incidence
    assert!(estimate_rt(&[], &EpiEstimConfig::default()).is_err());
    assert!(estimate_rt(&[10.0], &EpiEstimConfig::default()).is_err());
    assert!(estimate_rt(&[10.0, 12.0, 14.0], &EpiEstimConfig::default()).is_err());

    // All-zero incidence smoothly returns prior without NaN
    let zeros = vec![0.0; 15];
    let rt_z = estimate_rt(&zeros, &EpiEstimConfig::default()).unwrap();
    for pt in &rt_z.estimates {
        assert!(pt.mean.is_finite() && (pt.mean - 5.0).abs() < 1e-12);
        assert!(pt.low_incidence_warning);
    }

    // Negative incidence rejected
    assert!(estimate_rt(
        &[10.0, -1.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0],
        &EpiEstimConfig::default()
    )
    .is_err());

    // Tiny N = 2 for Welford & quantile
    let mut ws = WelfordStats::new();
    ws.push(3.0).unwrap();
    assert!(ws.sample_variance().is_none());
    ws.push(5.0).unwrap();
    assert!((ws.mean().unwrap() - 4.0).abs() < 1e-15);
    assert!((ws.sample_variance().unwrap() - 2.0).abs() < 1e-15);
    assert!((quantile_sorted(&[42.0], 0.5).unwrap() - 42.0).abs() < 1e-15);
    assert!(quantile_sorted(&[], 0.5).is_err());

    // Zero vaccine budget & zero upper bounds
    let (params, y0, _) = canonical_4_seirv(2.0);
    let constraints_zero = AllocationConstraints {
        total_budget: 0.0,
        upper_bounds: vec![100_000.0; 4],
    };
    let zero_opt = optimize_vaccine_allocation(
        &params,
        &y0,
        &AllocationObjective::MinimizeDeaths { horizon: 60.0 },
        &constraints_zero,
        &VaccineOptimizerConfig::default(),
        &Rk45Config::default(),
    )
    .unwrap();
    assert!(neumaier_sum(&zero_opt.doses).abs() < 1e-12);

    let zero_h = build_heuristic_allocation(
        &params,
        &AllocationConstraints {
            total_budget: 50_000.0,
            upper_bounds: vec![0.0; 4],
        },
        HeuristicStrategy::OldestFirst,
    )
    .unwrap();
    assert_eq!(zero_h, vec![0.0; 4]);

    // Invalid ODE t_eval grids
    let sir = SirModel {
        params: SirParams {
            beta: 0.3,
            gamma: 0.1,
            population: 1000.0,
        },
    };
    assert!(solve_rk45(
        &sir,
        (0.0, 10.0),
        &[990.0, 10.0, 0.0],
        Some(&[0.0, 5.0, 3.0]),
        &Rk45Config::default(),
        false
    )
    .is_err());
    assert!(solve_rk45(
        &sir,
        (0.0, 10.0),
        &[990.0, 10.0, 0.0],
        Some(&[0.0, 15.0]),
        &Rk45Config::default(),
        false
    )
    .is_err());

    // Malformed CSV / JSON
    assert!(parse_csv_str("").is_err());
    assert!(parse_csv_str("a,b\n1,\"unterminated").is_err());
    assert!(JsonValue::parse_str("{\"a\": }").is_err());
    assert!(JsonValue::parse_str("{\"a\": 1} trailing").is_err());
}

#[test]
fn test_edge_extreme_parameters_vaccination_schedules_and_constraints() {
    // 1. Zero transmissibility (q = 0) -> R0 = 0, zero new infections, zero deaths when I0 = 0
    let (mut params, _, _) = canonical_4_seirv(2.0);
    params.transmissibility = 0.0;
    let r0_zero = age_seirv_r0(&params).unwrap();
    assert_eq!(r0_zero.spectral_radius, 0.0);

    // 2. Ongoing ConstantWindow & PiecewiseConstant vaccination schedules preserve total mass
    params.transmissibility = calibrate_q_for_r0(&params, 2.5).unwrap();
    params.vaccination = VaccinationSchedule::ConstantWindow {
        t_start: 10.0,
        t_end: 40.0,
        rates: vec![0.01, 0.02, 0.015, 0.03],
    };
    let m_const = AgeSeirvModel::new(params.clone()).unwrap();
    let mut y0 = vec![0.0; 4 * SEIRV_COMPARTMENTS_PER_AGE];
    for a in 0..4 {
        y0[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)] =
            params.population[a] - 50.0;
        y0[AgeSeirvModel::state_index(a, SeirvCompartment::Infectious)] = 50.0;
    }
    let sol_c = solve_rk45(
        &m_const,
        (0.0, 60.0),
        &y0,
        None,
        &Rk45Config::default(),
        false,
    )
    .unwrap();
    assert!(m_const.max_conservation_drift(&sol_c).unwrap() < 1e-11);

    params.vaccination = VaccinationSchedule::PiecewiseConstant {
        knots: vec![0.0, 20.0, 50.0, 80.0],
        interval_rates: vec![vec![0.005; 4], vec![0.02; 4], vec![0.001; 4]],
    };
    let m_pw = AgeSeirvModel::new(params.clone()).unwrap();
    let sol_pw = solve_rk45(&m_pw, (0.0, 80.0), &y0, None, &Rk45Config::default(), false).unwrap();
    assert!(m_pw.max_conservation_drift(&sol_pw).unwrap() < 1e-11);

    // 3. Extreme vaccine efficacy boundaries ve_S = 0 and ve_S = 1
    params.vaccination = VaccinationSchedule::None;
    params.vaccine_efficacy = VaccineEfficacy {
        ve_susceptibility: 1.0,
        ve_infectiousness: 1.0,
        ve_mortality: 1.0,
    };
    let s_zero = vec![0.0; 4];
    let v_all = params.population.clone();
    let reff_perf = age_seirv_ngm(&params, &s_zero, &v_all).unwrap();
    assert_eq!(reff_perf.spectral_radius, 0.0);

    // 4. MaxStepsExceeded on intentionally tiny step budget
    let tight_budget = Rk45Config {
        max_steps: 2,
        ..Rk45Config::default()
    };
    assert!(matches!(
        solve_rk45(&m_pw, (0.0, 80.0), &y0, None, &tight_budget, false),
        Err(EpidemicError::MaxStepsExceeded { .. })
    ));

    // 5. Invalid upper bound > S0 rejected cleanly by AllocationConstraints
    let bad_constraints = AllocationConstraints {
        total_budget: 1000.0,
        upper_bounds: vec![params.population[0] * 2.0, 1000.0, 1000.0, 1000.0],
    };
    assert!(optimize_vaccine_allocation(
        &params,
        &y0,
        &AllocationObjective::MinimizeReff,
        &bad_constraints,
        &VaccineOptimizerConfig::default(),
        &Rk45Config::default(),
    )
    .is_err());

    // 6. Unsorted or empty CSV table checks
    let t_bad = CsvTable {
        headers: vec!["x".into()],
        rows: vec![vec!["not_a_num".into()]],
    };
    assert!(t_bad.column_f64("x").is_err());
    assert!(t_bad.column_f64("missing_col").is_err());
}

// ============================================================================
// 6. Real Empirical CDC/ACS Data & Benchmark Dataset Validation
// ============================================================================

#[test]
fn test_real_cdc_data_and_benchmark_csvs() {
    if let Ok(real_dir) = std::env::var("REAL_DATA_DIR") {
        let usaleep = Path::new(&real_dir).join("cdc_usaleep_real.csv");
        let places = Path::new(&real_dir).join("cdc_places_acs_real.csv");
        if usaleep.exists() && places.exists() {
            let summary = summarize_cdc_empirical_files(&usaleep, &places).unwrap();
            assert_eq!(summary.usaleep_tract_count, 20_000);
            assert_eq!(summary.places_age65_tract_count, 2_208);
            assert!((summary.mean_life_expectancy_birth - 78.775_585).abs() < 1e-3);
            assert!((summary.pop_weighted_age65_share - 0.162_372_77).abs() < 1e-5);

            let demo = anchor_16_age_demographics(&summary, 1_000_000.0).unwrap();
            assert_eq!(demo.num_groups(), 16);
            let pop: Vec<f64> = demo.rows.iter().map(|r| r.population).collect();
            let raw_c = polymod_baseline_contact_matrix_16().unwrap();
            let c_adj = polymod_reciprocity_adjust(&raw_c, &pop).unwrap();
            let mut p = AgeSeirvParams {
                population: pop,
                contact_matrix: c_adj,
                transmissibility: 1.0,
                susceptibility: demo.rows.iter().map(|r| r.susceptibility).collect(),
                sigma: vec![0.2; 16],
                gamma: vec![1.0 / 7.0; 16],
                ifr: demo.rows.iter().map(|r| r.ifr).collect(),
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
            p.transmissibility = calibrate_q_for_r0(&p, 2.5).unwrap();
            assert!((age_seirv_r0(&p).unwrap().spectral_radius - 2.5).abs() < 1e-11);
        }
    }

    // Verify repository's deterministic CDC-anchored CSVs if present
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let demo_csv = repo_root.join("benchmarks/data/demographics_cdc_16.csv");
    let parity_csv = repo_root.join("benchmarks/data/parity.csv");
    let scale_csv = repo_root.join("benchmarks/data/scale.csv");
    if demo_csv.exists() {
        let demo = AgeDemographics::from_csv_file(&demo_csv).unwrap();
        assert_eq!(demo.num_groups(), 16);
    }
    if parity_csv.exists() {
        let tbl = read_csv_file(&parity_csv).unwrap();
        let series = IncidenceSeries::from_csv_table(&tbl, "date", "cases").unwrap();
        assert_eq!(series.cases.len(), 150);
    }
    if scale_csv.exists() {
        let tbl = read_csv_file(&scale_csv).unwrap();
        let series = IncidenceSeries::from_csv_table(&tbl, "date", "cases").unwrap();
        assert_eq!(series.cases.len(), 500);
        let rt = estimate_rt_parallel(&series.cases, &EpiEstimConfig::default(), 2).unwrap();
        assert_eq!(rt.estimates.len(), 500 - 7);
    }
}

// ============================================================================
// 7. Adversarial Stage-7 Audit Regression Tests (Numerical Stability & Rigor)
// ============================================================================

#[test]
fn test_audit_extreme_special_functions_and_linalg_overflow_safety() {
    use epidemic_core::special::{f_cdf, student_t_sf};

    // 1. Incomplete gamma across the a = 200 crossover and a = 1e6 against SciPy reference values
    let gamma_cases = [
        (
            200.5,
            199.5,
            0.481_182_183_416_907_4,
            0.518_817_816_583_092_7,
        ),
        (
            200.5,
            199.6,
            0.484_005_460_995_408_4,
            0.515_994_539_004_591_6,
        ),
        (
            200.5,
            200.5,
            0.509_391_685_092_137_4,
            0.490_608_314_907_862_6,
        ),
        (
            200.5,
            285.0,
            0.999_999_945_864_600_3,
            5.413_539_967_800_233e-8,
        ),
        (
            200.5,
            286.0,
            0.999_999_960_247_251_4,
            3.975_274_862_441_607e-8,
        ),
        (
            1e6,
            997_000.0,
            0.001_338_104_167_313_598_6,
            0.998_661_895_832_686_4,
        ),
        (
            1e6,
            1_003_000.0,
            0.998_638_259_353_782_5,
            0.001_361_740_646_217_591_3,
        ),
        (
            1e6,
            1_006_500.0,
            0.999_999_999_956_016,
            4.398_409_101_052_503e-11,
        ),
    ];
    for (a, x, p_ref, q_ref) in gamma_cases {
        let p = gamma_p(a, x).unwrap();
        let q = gamma_q(a, x).unwrap();
        assert!(
            (p - p_ref).abs() <= 1e-11 * p_ref.max(1e-12),
            "gamma_p({a}, {x}) mismatch: got {p}, ref {p_ref}"
        );
        assert!(
            (q - q_ref).abs() <= 1e-11 * q_ref.max(1e-12),
            "gamma_q({a}, {x}) mismatch: got {q}, ref {q_ref}"
        );
    }

    // 2. Student-t overflow safety for |t| = 1e200 and large-df CDF/SF/quantile precision
    assert_eq!(student_t_cdf(1e200, 10.0).unwrap(), 1.0);
    assert_eq!(student_t_cdf(-1e200, 10.0).unwrap(), 0.0);
    assert_eq!(student_t_sf(1e200, 10.0).unwrap(), 0.0);
    assert_eq!(student_t_sf(-1e200, 10.0).unwrap(), 1.0);
    for (p, df, q_ref) in [
        (0.975, 1e6, 1.959_966_356_814_107),
        (0.9999, 1e6, 3.719_030_274_762_571),
        (0.975, 1e9, 1.959_963_986_912_325),
        (0.975, 1e12, 1.959_963_984_542_426),
    ] {
        let q = student_t_quantile(p, df).unwrap();
        assert!(
            (q - q_ref).abs() < 1e-12,
            "student_t_quantile({p}, {df:.0e}) mismatch: got {q}, ref {q_ref}"
        );
        let p_back = student_t_cdf(q, df).unwrap();
        let sf_back = student_t_sf(q, df).unwrap();
        assert!((p_back - p).abs() < 1e-13);
        assert!((sf_back - (1.0 - p)).abs() < 1e-13);
    }

    // 2b. Upper-tail Beta quantile precision near p -> 1 (zero 1 - 1 cancellation)
    for (p, a, b) in [
        (1.0 - 1e-10, 2.0, 5.0),
        (1.0 - 1e-12, 2.0, 5.0),
        (1.0 - 1e-10, 0.5, 50.0),
    ] {
        let x = beta_quantile(p, a, b).unwrap();
        let tail_back = beta_cdf(1.0 - x, b, a).unwrap();
        let q_target = 1.0 - p;
        assert!(
            (tail_back - q_target).abs() <= 1e-11 * q_target,
            "beta_quantile({p}, {a}, {b}) upper tail mismatch: x={x}, tail_back={tail_back}, target={q_target}"
        );
    }

    // 3. F-distribution extreme right-tail overflow & cancellation safety
    assert!((f_cdf(1e16, 5.0, 10.0).unwrap() - 1.0).abs() < 1e-15);
    assert!((f_cdf(1e250, 5.0, 10.0).unwrap() - 1.0).abs() < 1e-15);

    // 4. Householder QR least squares overflow/underflow safety at 1e±180 scaling
    for scale in [1e180_f64, 1e-180_f64] {
        let a_scaled =
            Matrix::from_vec(3, 2, vec![scale, 0.0, scale, scale, scale, 2.0 * scale]).unwrap();
        let b_scaled = [2.0 * scale, 5.0 * scale, 8.0 * scale];
        let beta = solve_least_squares(&a_scaled, &b_scaled).unwrap();
        assert!((beta[0] - 2.0).abs() < 1e-12);
        assert!((beta[1] - 3.0).abs() < 1e-12);
    }

    // 5. Jacobi symmetric eigensolver overflow safety when |aqq - app| >> |apq| (tau > 1e154)
    let tiny_off = Matrix::from_vec(2, 2, vec![1.0, 1e-160, 1e-160, 2.0]).unwrap();
    let (eigs, vecs) = jacobi_eigen_symmetric(&tiny_off, 20, 1e-14).unwrap();
    assert!((eigs[0] - 2.0).abs() < 1e-14 && (eigs[1] - 1.0).abs() < 1e-14);
    assert!(vecs.as_slice().iter().all(|v| v.is_finite()));
}

#[test]
fn test_audit_capped_simplex_extreme_tie_and_ert_market_clearing_vaccine_hazard() {
    // 1. Degenerate extreme ties where y_a - u_a == y_a collapses breakpoints in IEEE-754 f64
    let x_tie = project_capped_simplex(&[1e20, 1e20], &[100.0, 100.0], 50.0).unwrap();
    assert!((neumaier_sum(&x_tie) - 50.0).abs() < 1e-12);
    assert!((x_tie[0] - 25.0).abs() < 1e-12 && (x_tie[1] - 25.0).abs() < 1e-12);

    let x_single = project_capped_simplex(&[1e20], &[100.0], 50.0).unwrap();
    assert!((x_single[0] - 50.0).abs() < 1e-12);

    // Multi-tier extreme scale separation (1e20 > 1e19 > 1e18 with tiny u = 100)
    let x_tier2 = project_capped_simplex(&[1e20, 1e19], &[100.0, 100.0], 150.0).unwrap();
    assert!((neumaier_sum(&x_tier2) - 150.0).abs() < 1e-12);
    assert!((x_tier2[0] - 100.0).abs() < 1e-12 && (x_tier2[1] - 50.0).abs() < 1e-12);

    let x_tier3 =
        project_capped_simplex(&[1e20, 1e19, 1e18], &[100.0, 100.0, 100.0], 250.0).unwrap();
    assert!((neumaier_sum(&x_tier3) - 250.0).abs() < 1e-12);
    assert!(
        (x_tier3[0] - 100.0).abs() < 1e-12
            && (x_tier3[1] - 100.0).abs() < 1e-12
            && (x_tier3[2] - 50.0).abs() < 1e-12
    );

    let x_tier3_mid =
        project_capped_simplex(&[1e20, 1e19, 1e18], &[100.0, 100.0, 100.0], 150.0).unwrap();
    assert!((neumaier_sum(&x_tier3_mid) - 150.0).abs() < 1e-12);
    assert!(
        (x_tier3_mid[0] - 100.0).abs() < 1e-12
            && (x_tier3_mid[1] - 50.0).abs() < 1e-12
            && x_tier3_mid[2].abs() < 1e-12
    );

    // 2. ERT Eq. 18 aggregate goods market clearing C_t == Y_t under 20% containment tax when D_t > 0
    let p = ErtParams::ert_2021_baseline(250);
    let mut mu_tax = vec![0.0_f64; 250];
    for m in &mut mu_tax[5..40] {
        *m = 0.20;
    }
    let eq_tax = solve_ert_containment(&p, &mu_tax, &ErtSolverConfig::default()).unwrap();
    assert!(eq_tax.max_euler_residual < 1e-11);
    for t in 0..250 {
        let gap = (eq_tax.agg_consumption[t] - eq_tax.agg_output[t]).abs();
        assert!(
            gap < 1e-10,
            "ERT goods market clearing C_t == Y_t violated at week {t}: gap={gap}"
        );
    }

    // 3. ERT Sec. 3.4 Eq. 14 vaccine arrival hazard (delta_v > 0) increases precautionary restraint
    let eq_novax = solve_ert_equilibrium(&p, &ErtSolverConfig::default()).unwrap();
    let mut p_vax = p;
    p_vax.vaccine_arrival_prob = 1.0 / 52.0; // expected 1-year arrival
    let eq_vax = solve_ert_equilibrium(&p_vax, &ErtSolverConfig::default()).unwrap();
    assert!(eq_vax.max_euler_residual < 1e-11);
    assert!(
        eq_vax.peak_infected < eq_novax.peak_infected,
        "Higher vaccine arrival hazard must increase precautionary restraint and lower peak I"
    );
    assert!(eq_vax.final_deaths < eq_novax.final_deaths);
}

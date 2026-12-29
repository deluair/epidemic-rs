//! Worked PhD Empirical Replication & Monte Carlo Finite-Sample Power Study (`epidemic-rs`).
//!
//! Run from the workspace root with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Strictly zero external dependencies (`std` + `epidemic_core` only), `#![deny(unsafe_code)]`,
//! deterministic thread-count-invariant PRNG streams (`Xoshiro256PlusPlus::from_stream`), and
//! publication-ready LaTeX `booktabs`/`threeparttable` tables printed to stdout.

#![deny(unsafe_code)]

use std::path::Path;
use std::time::Instant;

use epidemic_core::compartmental::{
    estimate_exponential_growth_rate_parallel, polymod_baseline_contact_matrix_16,
    polymod_reciprocity_adjust, AgeSeirvModel, AgeSeirvParams, ContactScaling, SeirvCompartment,
    VaccinationSchedule, VaccineEfficacy, POLYMOD_AGE_LABELS_16, SEIRV_COMPARTMENTS_PER_AGE,
};
use epidemic_core::epiestim::{
    discrete_si_gamma, estimate_renewal_qmle_parallel, estimate_rt_parallel,
    estimate_rt_uncertain_si_parallel, test_rt_regime_change_parallel, EpiEstimConfig, GammaPrior,
    SerialInterval, UncertainSiSpec,
};
use epidemic_core::ert_macro::{
    optimize_ert_proportional_containment_parallel, simulate_ert_fixed_behavior,
    solve_ert_equilibrium, ErtEquilibrium, ErtParams, ErtSolverConfig,
};
use epidemic_core::io::{AgeDemographics, IncidenceSeries};
use epidemic_core::linalg::{neumaier_sum, WelfordStats};
use epidemic_core::ngm::{
    age_seirv_large_domain_fv, age_seirv_r0, calibrate_q_for_r0, compute_ngm,
    estimate_ngm_r0_uncertainty_parallel,
};
use epidemic_core::ode::{solve_rk45, Rk45Config};
use epidemic_core::rng::Xoshiro256PlusPlus;
use epidemic_core::special::{normal_quantile, student_t_quantile};
use epidemic_core::vaccine_opt::{
    compare_allocation_strategies_parallel, AllocationConstraints, AllocationObjective,
    AllocationResult, StrategyComparison, VaccineOptimizerConfig,
};
use epidemic_core::{EpidemicError, Result};

const BURN_IN_DAYS: usize = 20;
const BURN_IN_R: f64 = 1.05;
const INITIAL_CASES: f64 = 60.0;
const SI_MEAN: f64 = 4.7;
const SI_STD: f64 = 2.9;
const SI_MAX_LAG: usize = 25;

/// Embedded CDC USALEEP / PLACES 16-age-group fallback (exact copy of `benchmarks/data/demographics_cdc_16.csv`).
const FALLBACK_POP_16: [f64; 16] = [
    57_432.673_303,
    61_072.772_315,
    63_802.846_574,
    64_915.099_050,
    66_229.579_249,
    68_959.653_508,
    70_274.133_706,
    67_544.059_447,
    63_499.504_989,
    61_072.772_315,
    63_398.391_128,
    64_915.099_050,
    64_510.643_604,
    52_799.537_671,
    43_715.746_244,
    65_857.487_848,
];

const FALLBACK_IFR_16: [f64; 16] = [
    0.000_03, 0.000_02, 0.000_02, 0.000_04, 0.000_08, 0.000_15, 0.000_30, 0.000_55, 0.001_00,
    0.001_80, 0.003_50, 0.006_50, 0.012_50, 0.024_00, 0.048_00, 0.115_00,
];

const FALLBACK_LE_16: [f64; 16] = [
    76.525_585, 71.723_980, 66.822_341, 61.920_702, 57.119_097, 52.317_491, 47.615_920, 42.914_348,
    38.312_809, 33.711_271, 29.209_766, 24.908_328, 20.806_956, 16.905_652, 13.304_448, 8.202_742,
];

/// Summary row for Panel A: bias, RMSE, and 95% CI/CrI empirical coverage.
#[derive(Debug, Clone)]
struct CoverageRow {
    phi_true: f64,
    window_w: usize,
    valid_reps: usize,
    qmle_bias: f64,
    qmle_rmse: f64,
    mean_phi_hat: f64,
    cov_analytic: f64,
    cov_quasi: f64,
    cov_hc1: f64,
    bayes_rmse: f64,
    cov_bayes_cri: f64,
}

/// Summary row for Panel B: finite-sample size and power at alpha = 0.05.
#[derive(Debug, Clone)]
struct PowerRow {
    phi_true: f64,
    window_w: usize,
    r_post: f64,
    delta_r: f64,
    valid_reps: usize,
    rej_lrt: f64,
    rej_wald_hc1: f64,
    rej_perm: f64,
}

/// Per-replication outcome for Panel A (thread-local collection before ordered reduction).
#[derive(Debug, Clone, Copy)]
struct PanelARep {
    qmle_r: f64,
    phi_hat: f64,
    hit_analytic: bool,
    hit_quasi: bool,
    hit_hc1: bool,
    bayes_mean: f64,
    hit_bayes: bool,
}

/// Per-replication outcome for Panel B.
#[derive(Debug, Clone, Copy)]
struct PanelBRep {
    rej_lrt: bool,
    rej_wald_hc1: bool,
    rej_perm: bool,
}

/// Compact ERT scenario result for reporting and Table 3 Panel B.
struct ErtScenarioRow {
    label: &'static str,
    latex_label: &'static str,
    alpha_tax: f64,
    peak_tax_pct: f64,
    eq: ErtEquilibrium,
    ce_vs_lf_pct: f64,
}

/// Simulates daily incidence from a renewal process with discrete serial interval `si_weights`.
///
/// For `phi == 1.0`, draws `I_t ~ Poisson(mu_t)` where `mu_t = R_t * Lambda_t`.
/// For `phi > 1.0`, draws a Gamma-Poisson (Negative Binomial) mixture:
/// `mu_tilde ~ Gamma(shape = mu_t / (phi - 1), rate = 1 / (phi - 1))`, `I_t ~ Poisson(mu_tilde)`,
/// preserving exact conditional mean `mu_t` and exact conditional variance `phi * mu_t`.
fn simulate_renewal_series(
    rng: &mut Xoshiro256PlusPlus,
    si_weights: &[f64],
    r_schedule: &[f64],
    i0: f64,
    phi: f64,
    inc_out: &mut Vec<f64>,
) -> Result<()> {
    let t_len = r_schedule.len();
    inc_out.clear();
    if inc_out.capacity() < t_len {
        inc_out.reserve(t_len - inc_out.capacity());
    }
    inc_out.push(i0);

    let s_max = si_weights.len();
    let nb_rate = if phi > 1.0 { 1.0 / (phi - 1.0) } else { 0.0 };

    for (t, &r_t) in r_schedule.iter().enumerate().skip(1) {
        let max_lag = t.min(s_max);
        let mut lambda_t = 0.0_f64;
        for s in 1..=max_lag {
            lambda_t += inc_out[t - s] * si_weights[s - 1];
        }
        let mu_t = (r_t * lambda_t).max(0.0);
        if mu_t <= 0.0 {
            inc_out.push(0.0);
            continue;
        }
        let draw_mean = if phi > 1.0 {
            let shape = mu_t / (phi - 1.0);
            rng.gamma(shape, nb_rate)?
        } else {
            mu_t
        };
        let count = rng.poisson(draw_mean)?;
        inc_out.push(count as f64);
    }
    Ok(())
}

/// Runs Panel A Monte Carlo cell across `num_threads` worker threads with deterministic stream seeding.
fn run_panel_a_cell(
    si_weights: &[f64],
    r_true: f64,
    phi_true: f64,
    window_w: usize,
    total_reps: usize,
    master_seed: u64,
    num_threads: usize,
) -> Result<CoverageRow> {
    let t_len = BURN_IN_DAYS + window_w;
    let mut r_schedule = vec![BURN_IN_R; t_len];
    for r in &mut r_schedule[BURN_IN_DAYS..] {
        *r = r_true;
    }

    let z_crit = normal_quantile(0.975)?;
    let t_crit = student_t_quantile(0.975, (window_w - 1) as f64)?;

    let epi_cfg = EpiEstimConfig {
        serial_interval: SerialInterval::Custom(si_weights.to_vec()),
        prior: GammaPrior::default(),
        window_size: window_w,
        max_cv_warning: 0.3,
    };

    let workers = num_threads.min(total_reps).max(1);
    let chunk = total_reps.div_ceil(workers);
    let mut slots: Vec<Option<PanelARep>> = vec![None; total_reps];
    let mut worker_results: Vec<Result<()>> = Vec::with_capacity(workers);

    let r_ref = &r_schedule;
    let cfg_ref = &epi_cfg;

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut rem = slots.as_mut_slice();
        let mut start = 0_usize;

        while start < total_reps {
            let len = chunk.min(total_reps - start);
            let (slice, next_rem) = rem.split_at_mut(len);
            rem = next_rem;
            let base_id = start;
            start += len;

            handles.push(scope.spawn(move || -> Result<()> {
                let mut inc = Vec::with_capacity(t_len);
                for (offset, slot) in slice.iter_mut().enumerate() {
                    let rep_id = (base_id + offset) as u64;
                    let mut rng = Xoshiro256PlusPlus::from_stream(master_seed, rep_id);
                    simulate_renewal_series(
                        &mut rng,
                        si_weights,
                        r_ref,
                        INITIAL_CASES,
                        phi_true,
                        &mut inc,
                    )?;

                    let qmle = match estimate_renewal_qmle_parallel(
                        &inc,
                        si_weights,
                        (BURN_IN_DAYS, t_len - 1),
                        None,
                        0,
                        master_seed.wrapping_add(rep_id),
                        1,
                    ) {
                        Ok(res) => res,
                        Err(EpidemicError::InvalidParameter {
                            name: "window_infectiousness",
                            ..
                        }) => continue,
                        Err(e) => return Err(e),
                    };

                    if !qmle.r_hat.is_finite() || qmle.se_analytic <= 0.0 {
                        continue;
                    }

                    let rt_series = estimate_rt_parallel(&inc, cfg_ref, 1)?;
                    let Some(pt) = rt_series.estimates.last() else {
                        continue;
                    };

                    let hit_analytic = (qmle.r_hat - z_crit * qmle.se_analytic <= r_true)
                        && (r_true <= qmle.r_hat + z_crit * qmle.se_analytic);
                    let hit_quasi = (qmle.r_hat - t_crit * qmle.se_quasi_poisson <= r_true)
                        && (r_true <= qmle.r_hat + t_crit * qmle.se_quasi_poisson);
                    let hit_hc1 = (qmle.r_hat - t_crit * qmle.se_sandwich_hc1 <= r_true)
                        && (r_true <= qmle.r_hat + t_crit * qmle.se_sandwich_hc1);
                    let hit_bayes = (pt.q025 <= r_true) && (r_true <= pt.q975);

                    *slot = Some(PanelARep {
                        qmle_r: qmle.r_hat,
                        phi_hat: qmle.dispersion_phi,
                        hit_analytic,
                        hit_quasi,
                        hit_hc1,
                        bayes_mean: pt.mean,
                        hit_bayes,
                    });
                }
                Ok(())
            }));
        }

        for h in handles {
            match h.join() {
                Ok(res) => worker_results.push(res),
                Err(_) => worker_results.push(Err(EpidemicError::ConvergenceFailure {
                    algorithm: "phd_replication::run_panel_a_cell worker panicked",
                    iterations: 0,
                    residual: f64::NAN,
                })),
            }
        }
    });

    for res in worker_results {
        res?;
    }

    let mut qmle_err_stats = WelfordStats::new();
    let mut phi_stats = WelfordStats::new();
    let mut qmle_sq_errs = Vec::with_capacity(total_reps);
    let mut bayes_sq_errs = Vec::with_capacity(total_reps);
    let mut c_analytic = 0_usize;
    let mut c_quasi = 0_usize;
    let mut c_hc1 = 0_usize;
    let mut c_bayes = 0_usize;

    for rep in slots.into_iter().flatten() {
        let eq = rep.qmle_r - r_true;
        let eb = rep.bayes_mean - r_true;
        qmle_err_stats.push(eq)?;
        phi_stats.push(rep.phi_hat)?;
        qmle_sq_errs.push(eq * eq);
        bayes_sq_errs.push(eb * eb);
        if rep.hit_analytic {
            c_analytic += 1;
        }
        if rep.hit_quasi {
            c_quasi += 1;
        }
        if rep.hit_hc1 {
            c_hc1 += 1;
        }
        if rep.hit_bayes {
            c_bayes += 1;
        }
    }

    let valid = qmle_sq_errs.len();
    if valid == 0 {
        return Err(EpidemicError::ConvergenceFailure {
            algorithm: "phd_replication::run_panel_a_cell (zero valid draws)",
            iterations: total_reps,
            residual: f64::NAN,
        });
    }
    let inv_v = 1.0 / (valid as f64);

    Ok(CoverageRow {
        phi_true,
        window_w,
        valid_reps: valid,
        qmle_bias: qmle_err_stats.mean().unwrap_or(f64::NAN),
        qmle_rmse: (neumaier_sum(&qmle_sq_errs) * inv_v).sqrt(),
        mean_phi_hat: phi_stats.mean().unwrap_or(f64::NAN),
        cov_analytic: (c_analytic as f64) * inv_v,
        cov_quasi: (c_quasi as f64) * inv_v,
        cov_hc1: (c_hc1 as f64) * inv_v,
        bayes_rmse: (neumaier_sum(&bayes_sq_errs) * inv_v).sqrt(),
        cov_bayes_cri: (c_bayes as f64) * inv_v,
    })
}

/// Runs Panel B Monte Carlo cell for NPI regime-change size and power across `num_threads`.
#[allow(clippy::too_many_arguments)]
fn run_panel_b_cell(
    si_weights: &[f64],
    r_pre: f64,
    r_post: f64,
    phi_true: f64,
    window_w: usize,
    total_reps: usize,
    num_permutations: usize,
    master_seed: u64,
    num_threads: usize,
) -> Result<PowerRow> {
    let t_len = BURN_IN_DAYS + 2 * window_w;
    let mut r_schedule = vec![BURN_IN_R; t_len];
    for r in &mut r_schedule[BURN_IN_DAYS..BURN_IN_DAYS + window_w] {
        *r = r_pre;
    }
    for r in &mut r_schedule[BURN_IN_DAYS + window_w..] {
        *r = r_post;
    }

    let pre_win = (BURN_IN_DAYS, BURN_IN_DAYS + window_w - 1);
    let post_win = (BURN_IN_DAYS + window_w, t_len - 1);

    let workers = num_threads.min(total_reps).max(1);
    let chunk = total_reps.div_ceil(workers);
    let mut slots: Vec<Option<PanelBRep>> = vec![None; total_reps];
    let mut worker_results: Vec<Result<()>> = Vec::with_capacity(workers);
    let r_ref = &r_schedule;

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut rem = slots.as_mut_slice();
        let mut start = 0_usize;

        while start < total_reps {
            let len = chunk.min(total_reps - start);
            let (slice, next_rem) = rem.split_at_mut(len);
            rem = next_rem;
            let base_id = start;
            start += len;

            handles.push(scope.spawn(move || -> Result<()> {
                let mut inc = Vec::with_capacity(t_len);
                for (offset, slot) in slice.iter_mut().enumerate() {
                    let rep_id = (base_id + offset) as u64;
                    let mut rng = Xoshiro256PlusPlus::from_stream(master_seed, rep_id);
                    simulate_renewal_series(
                        &mut rng,
                        si_weights,
                        r_ref,
                        INITIAL_CASES,
                        phi_true,
                        &mut inc,
                    )?;

                    let perm_seed = master_seed
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(rep_id);
                    let test = match test_rt_regime_change_parallel(
                        &inc,
                        si_weights,
                        pre_win,
                        post_win,
                        num_permutations,
                        perm_seed,
                        1,
                    ) {
                        Ok(res) => res,
                        Err(EpidemicError::InvalidParameter {
                            name: "window_infectiousness",
                            ..
                        }) => continue,
                        Err(e) => return Err(e),
                    };

                    *slot = Some(PanelBRep {
                        rej_lrt: test.p_value_lrt < 0.05,
                        rej_wald_hc1: test.p_value_wald_sandwich < 0.05,
                        rej_perm: test.p_value_permutation < 0.05,
                    });
                }
                Ok(())
            }));
        }

        for h in handles {
            match h.join() {
                Ok(res) => worker_results.push(res),
                Err(_) => worker_results.push(Err(EpidemicError::ConvergenceFailure {
                    algorithm: "phd_replication::run_panel_b_cell worker panicked",
                    iterations: 0,
                    residual: f64::NAN,
                })),
            }
        }
    });

    for res in worker_results {
        res?;
    }

    let mut valid = 0_usize;
    let mut r_lrt = 0_usize;
    let mut r_wald = 0_usize;
    let mut r_perm = 0_usize;
    for rep in slots.into_iter().flatten() {
        valid += 1;
        if rep.rej_lrt {
            r_lrt += 1;
        }
        if rep.rej_wald_hc1 {
            r_wald += 1;
        }
        if rep.rej_perm {
            r_perm += 1;
        }
    }
    if valid == 0 {
        return Err(EpidemicError::ConvergenceFailure {
            algorithm: "phd_replication::run_panel_b_cell (zero valid draws)",
            iterations: total_reps,
            residual: f64::NAN,
        });
    }
    let inv_v = 1.0 / (valid as f64);

    Ok(PowerRow {
        phi_true,
        window_w,
        r_post,
        delta_r: r_post - r_pre,
        valid_reps: valid,
        rej_lrt: (r_lrt as f64) * inv_v,
        rej_wald_hc1: (r_wald as f64) * inv_v,
        rej_perm: (r_perm as f64) * inv_v,
    })
}

/// Loads CDC-anchored 16-age-group demographics from disk if available, else returns the exact embedded fallback.
fn load_demographics_16() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, String) {
    let candidates = [
        Path::new("benchmarks/data/demographics_cdc_16.csv"),
        Path::new("../../benchmarks/data/demographics_cdc_16.csv"),
    ];
    for p in candidates {
        if p.is_file() {
            if let Ok(demo) = AgeDemographics::from_csv_file(p) {
                if demo.num_groups() == 16 {
                    let pop: Vec<f64> = demo.rows.iter().map(|r| r.population).collect();
                    let susc: Vec<f64> = demo.rows.iter().map(|r| r.susceptibility).collect();
                    let ifr: Vec<f64> = demo.rows.iter().map(|r| r.ifr).collect();
                    let le: Vec<f64> = demo
                        .rows
                        .iter()
                        .map(|r| r.remaining_life_expectancy)
                        .collect();
                    return (pop, susc, ifr, le, p.display().to_string());
                }
            }
        }
    }
    (
        FALLBACK_POP_16.to_vec(),
        vec![1.0; 16],
        FALLBACK_IFR_16.to_vec(),
        FALLBACK_LE_16.to_vec(),
        "embedded CDC USALEEP/PLACES 16-bracket fallback".to_string(),
    )
}

/// Generates a deterministic 500-day SEIR-V daily incidence series as fallback if `scale.csv` is absent.
fn simulate_fallback_incidence(
    params: &AgeSeirvParams,
    y0: &[f64],
    days: usize,
) -> Result<Vec<f64>> {
    let model = AgeSeirvModel::new(params.clone())?;
    let t_eval: Vec<f64> = (0..days).map(|d| d as f64).collect();
    let cfg = Rk45Config {
        rtol: 1e-9,
        atol: 1e-11,
        ..Rk45Config::default()
    };
    let sol = solve_rk45(
        &model,
        (0.0, (days - 1) as f64),
        y0,
        Some(&t_eval),
        &cfg,
        false,
    )?;
    let n = params.num_groups();
    let mut cum_inf = Vec::with_capacity(days);
    for state in &sol.y {
        let mut s_v = 0.0_f64;
        for a in 0..n {
            let base = a * SEIRV_COMPARTMENTS_PER_AGE;
            s_v += state[base] + state[base + 1];
        }
        let total_pop = neumaier_sum(&params.population);
        cum_inf.push((total_pop - s_v).max(0.0));
    }
    let mut inc = Vec::with_capacity(days);
    inc.push(cum_inf[0].round().max(1.0));
    for d in 1..days {
        inc.push((cum_inf[d] - cum_inf[d - 1]).max(1.0).round());
    }
    Ok(inc)
}

/// Loads `benchmarks/data/scale.csv` if present, else generates a deterministic SEIR-V fallback series.
fn load_surveillance_series(
    params: &AgeSeirvParams,
    y0: &[f64],
) -> Result<(Vec<String>, Vec<f64>, String)> {
    let candidates = [
        Path::new("benchmarks/data/scale.csv"),
        Path::new("../../benchmarks/data/scale.csv"),
    ];
    for p in candidates {
        if p.is_file() {
            if let Ok(series) = IncidenceSeries::from_csv_file(p, "date", "cases") {
                if series.cases.len() >= 180 {
                    return Ok((series.dates, series.cases, p.display().to_string()));
                }
            }
        }
    }
    let inc = simulate_fallback_incidence(params, y0, 300)?;
    let dates: Vec<String> = (0..inc.len()).map(|d| format!("day-{d:03}")).collect();
    Ok((
        dates,
        inc,
        "deterministic POLYMOD SEIR-V ODE fallback (300d)".to_string(),
    ))
}

/// Computes exact YLL for a terminal dose allocation by re-integrating the forward ODE over `horizon`.
fn compute_allocation_yll(
    params: &AgeSeirvParams,
    y0_base: &[f64],
    doses: &[f64],
    life_exp: &[f64],
    horizon: f64,
    ode_config: &Rk45Config,
) -> Result<f64> {
    let n = params.num_groups();
    let mut y0 = y0_base.to_vec();
    for (a, &d_a) in doses.iter().enumerate() {
        let base = a * SEIRV_COMPARTMENTS_PER_AGE;
        y0[base] -= d_a;
        y0[base + 1] += d_a;
    }
    let model = AgeSeirvModel::new(params.clone())?;
    let sol = solve_rk45(&model, (0.0, horizon), &y0, None, ode_config, false)?;
    let Some(y_end) = sol.y.last() else {
        return Err(EpidemicError::ConvergenceFailure {
            algorithm: "phd_replication::compute_allocation_yll (empty ODE output)",
            iterations: 0,
            residual: f64::NAN,
        });
    };
    let mut yll_terms = Vec::with_capacity(n);
    for (a, &le_a) in life_exp.iter().enumerate() {
        let d_a = y_end[a * SEIRV_COMPARTMENTS_PER_AGE + 7];
        yll_terms.push(le_a * d_a);
    }
    Ok(neumaier_sum(&yll_terms))
}

/// Formats top targeted age brackets (coverage >= 5%) as a concise string.
fn top_targeted_brackets(doses: &[f64], s0: &[f64]) -> String {
    let mut cov: Vec<(usize, f64)> = doses
        .iter()
        .zip(s0.iter())
        .enumerate()
        .map(|(a, (&d, &s))| (a, if s > 0.0 { d / s } else { 0.0 }))
        .filter(|&(_, c)| c >= 0.05)
        .collect();
    cov.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| y.0.cmp(&x.0)));
    if cov.is_empty() {
        return "none".to_string();
    }
    let parts: Vec<String> = cov
        .iter()
        .take(4)
        .map(|&(a, c)| format!("{} ({:.0}%)", POLYMOD_AGE_LABELS_16[a], 100.0 * c))
        .collect();
    parts.join(", ")
}

fn print_vaccine_table_console(
    label: &str,
    comp: &StrategyComparison,
    params: &AgeSeirvParams,
    y0_base: &[f64],
    life_exp: &[f64],
    horizon: f64,
    ode_config: &Rk45Config,
) -> Result<[f64; 5]> {
    let s0: Vec<f64> = (0..16)
        .map(|a| y0_base[a * SEIRV_COMPARTMENTS_PER_AGE])
        .collect();
    let rows: [(&str, &AllocationResult); 5] = [
        ("No Vaccine", &comp.no_vaccine),
        ("Uniform", &comp.uniform),
        ("Oldest-First", &comp.oldest_first),
        ("Highest-Contact", &comp.highest_contact_first),
        ("Adjoint-Optimal", &comp.optimal),
    ];

    println!("\n  Objective: {label} (horizon = {horizon:.0}d, budget = 25%, cap = 85%)");
    println!(
        "  {:<16} {:>12} {:>10} {:>12} {:>12} {:>8} {:>10}  Top Targeted",
        "Strategy", "Objective", "Deaths", "YLL", "Infections", "Reff", "KKT Res"
    );
    println!("  {}", "-".repeat(106));
    let mut ylls = [0.0_f64; 5];
    for (idx, (name, res)) in rows.iter().enumerate() {
        let yll =
            compute_allocation_yll(params, y0_base, &res.doses, life_exp, horizon, ode_config)?;
        ylls[idx] = yll;
        let top = top_targeted_brackets(&res.doses, &s0);
        println!(
            "  {:<16} {:>12.2} {:>10.2} {:>12.2} {:>12.1} {:>8.4} {:>10.2e}  {top}",
            name,
            res.objective_value,
            res.total_deaths,
            yll,
            res.total_infections,
            res.post_vaccine_reff,
            res.kkt_residual
        );
    }
    Ok(ylls)
}

fn tex(line: &str) {
    println!("{line}");
}

fn print_latex_table_1(rows: &[CoverageRow], total_reps: usize, r_true: f64) {
    println!("\n% ===== BEGIN LATEX TABLE 1 =====");
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Bias, RMSE, and 95\% CI/CrI Coverage of Renewal $R_t$ Estimators ($R_{{\mathrm{{true}}}} = {r_true:.2}$, $M = {total_reps}$ replications per cell)}}"
    );
    tex(r"\label{tab:mc_coverage}");
    tex(r"\small");
    tex(r"\begin{tabular}{@{}rrrrrrrrrr@{}}");
    tex(r"\toprule");
    tex(
        r" & & \multicolumn{2}{c}{QMLE} & & \multicolumn{3}{c}{QMLE 95\% CI Coverage} & \multicolumn{2}{c}{Cori Bayesian} \\",
    );
    tex(r"\cmidrule(lr){3-4} \cmidrule(lr){6-8} \cmidrule(l){9-10}");
    tex(
        r"$\phi$ & $W$ & Bias & RMSE & $\overline{\hat{\phi}}$ & Analytic & Quasi-P & HC1 & RMSE & 95\% CrI \\",
    );
    tex(r"\midrule");
    for (idx, r) in rows.iter().enumerate() {
        if idx > 0 && rows[idx - 1].phi_true != r.phi_true {
            tex(r"\midrule");
        }
        println!(
            r"{:.1} & {:>3} & {:>+.4} & {:.4} & {:.2} & {:.3} & {:.3} & {:.3} & {:.4} & {:.3} \\",
            r.phi_true,
            r.window_w,
            r.qmle_bias,
            r.qmle_rmse,
            r.mean_phi_hat,
            r.cov_analytic,
            r.cov_quasi,
            r.cov_hc1,
            r.bayes_rmse,
            r.cov_bayes_cri
        );
    }
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}[flushleft]\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Data generated from a discrete shifted-Gamma renewal process ($\mu_{{\mathrm{{si}}}} = {SI_MEAN:.1}$, $\sigma_{{\mathrm{{si}}}} = {SI_STD:.1}$, $S_{{\max}} = {SI_MAX_LAG}$, {BURN_IN_DAYS}-day burn-in at $R = {BURN_IN_R:.2}$, $I_0 = {INITIAL_CASES:.0}$). $\phi = 1.0$ denotes equidispersed Poisson counts; $\phi = 3.0$ denotes a Gamma-Poisson (Negative Binomial) mixture with conditional variance $\phi \mu_t$. Analytic CI uses $z_{{0.975}}$; Quasi-Poisson (Quasi-P) and HC1 Sandwich CIs use $t_{{0.975, W-1}}$. Cori Bayesian uses the conjugate $\mathrm{{Gamma}}(1.0, 0.2)$ prior and exact equal-tailed 95\% credible intervals."
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
    println!("% ===== END LATEX TABLE 1 =====");
}

fn print_latex_table_2(rows: &[PowerRow], total_reps: usize, r_pre: f64, num_permutations: usize) {
    println!("\n% ===== BEGIN LATEX TABLE 2 =====");
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Size ($\Delta R = 0$) and Power ($\Delta R < 0$) of NPI Regime-Change Tests ($\alpha = 0.05$, $R_{{\mathrm{{pre}}}} = {r_pre:.2}$, $M = {total_reps}$ replications per cell)}}"
    );
    tex(r"\label{tab:mc_power}");
    tex(r"\small");
    tex(r"\begin{tabular}{@{}rrrrrrr@{}}");
    tex(r"\toprule");
    tex(
        r"$\phi$ & $W$ & $R_{\mathrm{post}}$ & $\Delta R$ & Poisson LRT & HC1 Wald & Permutation \\",
    );
    tex(r"\midrule");
    for (idx, r) in rows.iter().enumerate() {
        if idx > 0 && (rows[idx - 1].phi_true != r.phi_true || rows[idx - 1].window_w != r.window_w)
        {
            tex(r"\midrule");
        }
        println!(
            r"{:.1} & {:>2} & {:.2} & {:>+.2} & {:.3} & {:.3} & {:.3} \\",
            r.phi_true, r.window_w, r.r_post, r.delta_r, r.rej_lrt, r.rej_wald_hc1, r.rej_perm
        );
    }
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}[flushleft]\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Empirical rejection probabilities at the 5\% nominal level comparing pre-window $[{BURN_IN_DAYS}, {BURN_IN_DAYS}+W-1]$ against post-window $[{BURN_IN_DAYS}+W, {BURN_IN_DAYS}+2W-1]$. Poisson LRT is the likelihood-ratio $\chi^2_1$ test; HC1 Wald uses heteroskedasticity-robust sandwich SEs; Permutation uses {num_permutations} Monte Carlo draws with the Phipson-Smyth finite-sample correction. Under $\phi = 3.0$, $\Delta R = 0$ reveals severe Poisson LRT size distortion; moreover, unstudentized pair permutation exhibits Type-I inflation under exponential growth ($R = 1.40$) because mixing small early and large late $\Lambda_t$ artificially shrinks the permuted variance."
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
    println!("% ===== END LATEX TABLE 2 =====");
}

fn print_latex_table_3(
    deaths_comp: &StrategyComparison,
    deaths_ylls: &[f64; 5],
    yll_comp: &StrategyComparison,
    yll_ylls: &[f64; 5],
    ert_rows: &[ErtScenarioRow],
    demo_source: &str,
) {
    println!("\n% ===== BEGIN LATEX TABLE 3 =====");
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    tex(
        r"\caption{Empirical Policy Evaluation: Optimal Vaccine Allocation and ERT (2021) Epi-Macro Equilibrium}",
    );
    tex(r"\label{tab:policy_eval}");
    tex(r"\small");
    tex(r"\begin{tabular}{@{}lrrrrrr@{}}");
    tex(r"\toprule");
    tex(
        r"\multicolumn{7}{@{}l}{\textit{Panel A: CDC-Anchored 16-Age-Group POLYMOD SEIR-V Vaccine Allocation ($\mathcal{R}_0 = 2.50$, 25\% supply, $T = 365$d)}} \\",
    );
    tex(r"\midrule");
    tex(
        r"Strategy & Deaths & YLL & Infections & $R_{\mathrm{eff}}(v)$ & KKT Res. & Deaths Saved \\",
    );
    tex(r"\midrule");
    let base_d = deaths_comp.no_vaccine.total_deaths;
    let panel_a: [(&str, &AllocationResult, f64); 6] = [
        ("No Vaccine", &deaths_comp.no_vaccine, deaths_ylls[0]),
        ("Uniform (pro-rata)", &deaths_comp.uniform, deaths_ylls[1]),
        ("Oldest-First", &deaths_comp.oldest_first, deaths_ylls[2]),
        (
            "Highest-Contact",
            &deaths_comp.highest_contact_first,
            deaths_ylls[3],
        ),
        (
            "Adjoint-Optimal (Min Deaths)",
            &deaths_comp.optimal,
            deaths_ylls[4],
        ),
        ("Adjoint-Optimal (Min YLL)", &yll_comp.optimal, yll_ylls[4]),
    ];
    for (name, res, yll) in panel_a {
        let saved_pct = if base_d > 0.0 {
            100.0 * (base_d - res.total_deaths) / base_d
        } else {
            0.0
        };
        println!(
            r"{name:<28} & {:>8.1} & {:>10.1} & {:>10.0} & {:.4} & {:.1e} & {:>5.1}\% \\",
            res.total_deaths,
            yll,
            res.total_infections,
            res.post_vaccine_reff,
            res.kkt_residual,
            saved_pct
        );
    }
    tex(r"\midrule");
    tex(
        r"\multicolumn{7}{@{}l}{\textit{Panel B: Eichenbaum, Rebelo \& Trabandt (2021) Weekly Epi-Macro Equilibrium ($H = 250$ weeks)}} \\",
    );
    tex(r"\midrule");
    tex(
        r"Scenario & Peak $I_t$ (\%) & Deaths (\%) & Trough $\hat{C}_t$ (\%) & $W_0$ & $\lambda_{\mathrm{CE}}$ (\%) & Euler Res. \\",
    );
    tex(r"\midrule");
    for row in ert_rows {
        println!(
            r"{:<28} & {:>6.2} & {:>6.3} & {:>7.2} & {:>9.2} & {:>+6.3} & {:.1e} \\",
            row.latex_label,
            100.0 * row.eq.peak_infected,
            100.0 * row.eq.final_deaths,
            row.eq.trough_consumption_pct,
            row.eq.welfare_w0,
            100.0 * row.eq.consumption_equivalent_loss,
            row.eq.max_euler_residual
        );
    }
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}[flushleft]\footnotesize");
    let escaped_src = demo_source.replace('_', r"\_");
    println!(
        r"\item \textit{{Notes:}} Panel A calibrates the 16-age-group reciprocity-adjusted POLYMOD contact matrix to exact $\mathcal{{R}}_0 = 2.50$ using demographic data from \texttt{{{escaped_src}}} (per-stratum uptake cap 85\%, leaky vaccine efficacy $(\mathrm{{ve}}_S, \mathrm{{ve}}_I, \mathrm{{ve}}_D) = (0.80, 0.50, 0.90)$). Panel B uses the ERT (2021, \textit{{RFS}}, Table~1) weekly baseline ($\beta = 0.96^{{1/52}}$, $A = 39.835$, $\theta = 1/28^2$, $\phi = 0.8$, 18-day mean illness, baseline CFR 0.5\%); $\lambda_{{\mathrm{{CE}}}}$ is the permanent consumption-equivalent welfare change relative to the pre-epidemic steady state."
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
    println!("% ===== END LATEX TABLE 3 =====");
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let num_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);

    println!("================================================================================");
    println!("  epidemic-rs PhD Empirical Replication & Monte Carlo Power Study");
    println!("  Pure Base Rust (std only) | Threads: {num_threads} | Deterministic Xoshiro256++");
    println!("================================================================================");

    // ------------------------------------------------------------------------
    // PART 1: MONTE CARLO FINITE-SAMPLE COVERAGE, SIZE & POWER STUDY
    // ------------------------------------------------------------------------
    let si_weights = discrete_si_gamma(SI_MEAN, SI_STD, Some(SI_MAX_LAG))?;
    let t_p1 = Instant::now();
    println!(
        "\n[PART 1A] Monte Carlo Finite-Sample Bias, RMSE & 95% CI/CrI Coverage (R_true = 1.35, M = 1000)"
    );
    let r_true = 1.35;
    let m_cov = 1_000_usize;
    let windows_a = [14_usize, 30, 60, 120];
    let phis = [1.0_f64, 3.0];

    let mut cov_rows = Vec::with_capacity(windows_a.len() * phis.len());
    println!(
        "  {:>4} {:>4} {:>5} {:>8} {:>7} {:>6} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "phi",
        "W",
        "valid",
        "Q_Bias",
        "Q_RMSE",
        "phi^",
        "Analyt",
        "QuasiP",
        "HC1",
        "B_RMSE",
        "B_CrI"
    );
    println!("  {}", "-".repeat(86));
    for (p_idx, &phi) in phis.iter().enumerate() {
        for (w_idx, &w) in windows_a.iter().enumerate() {
            let seed = 0x2026_1229_0000_0000_u64 + ((p_idx as u64) << 16) + (w_idx as u64) * 10_000;
            let row = run_panel_a_cell(&si_weights, r_true, phi, w, m_cov, seed, num_threads)?;
            println!(
                "  {:>4.1} {:>4} {:>5} {:>+8.4} {:>7.4} {:>6.2} {:>7.3} {:>7.3} {:>7.3} {:>7.4} {:>7.3}",
                row.phi_true,
                row.window_w,
                row.valid_reps,
                row.qmle_bias,
                row.qmle_rmse,
                row.mean_phi_hat,
                row.cov_analytic,
                row.cov_quasi,
                row.cov_hc1,
                row.bayes_rmse,
                row.cov_bayes_cri
            );
            cov_rows.push(row);
        }
    }

    println!(
        "\n[PART 1B] Monte Carlo Finite-Sample Size & Power of NPI Regime-Change Tests (alpha = 0.05, R_pre = 1.40, M = 400, B_perm = 199)"
    );
    let r_pre = 1.40;
    let r_posts = [1.40_f64, 1.30, 1.20, 1.05];
    let windows_b = [14_usize, 30, 60];
    let m_pow = 400_usize;
    let num_perms = 199_usize;

    let mut pow_rows = Vec::with_capacity(phis.len() * windows_b.len() * r_posts.len());
    println!(
        "  {:>4} {:>4} {:>6} {:>6} {:>5} {:>8} {:>8} {:>8}",
        "phi", "W", "R_post", "dR", "valid", "LRT", "HC1_Wald", "Perm"
    );
    println!("  {}", "-".repeat(58));
    for (p_idx, &phi) in phis.iter().enumerate() {
        for (w_idx, &w) in windows_b.iter().enumerate() {
            for (r_idx, &r_post) in r_posts.iter().enumerate() {
                let seed = 0xCAFE_BABE_0000_0000_u64
                    + ((p_idx as u64) << 24)
                    + ((w_idx as u64) << 12)
                    + (r_idx as u64) * 1_000;
                let row = run_panel_b_cell(
                    &si_weights,
                    r_pre,
                    r_post,
                    phi,
                    w,
                    m_pow,
                    num_perms,
                    seed,
                    num_threads,
                )?;
                println!(
                    "  {:>4.1} {:>4} {:>6.2} {:>+6.2} {:>5} {:>8.3} {:>8.3} {:>8.3}",
                    row.phi_true,
                    row.window_w,
                    row.r_post,
                    row.delta_r,
                    row.valid_reps,
                    row.rej_lrt,
                    row.rej_wald_hc1,
                    row.rej_perm
                );
                pow_rows.push(row);
            }
        }
    }
    println!("  [Part 1 elapsed: {:.2}s]", t_p1.elapsed().as_secs_f64());

    // ------------------------------------------------------------------------
    // PART 2A: CDC-ANCHORED 16-AGE-GROUP POLYMOD SEIR-V & VACCINE OPTIMIZATION
    // ------------------------------------------------------------------------
    let t_p2 = Instant::now();
    println!(
        "\n[PART 2A] CDC-Anchored 16-Age-Group POLYMOD SEIR-V, NGM Verification & Optimal Vaccine Allocation"
    );
    let (population, susceptibility, ifr, life_exp, demo_source) = load_demographics_16();
    let total_pop = neumaier_sum(&population);
    let raw_c = polymod_baseline_contact_matrix_16()?;
    let contact_matrix = polymod_reciprocity_adjust(&raw_c, &population)?;

    let mut seirv_params = AgeSeirvParams {
        population: population.clone(),
        contact_matrix,
        transmissibility: 1.0,
        susceptibility,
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
    let target_r0 = 2.50;
    seirv_params.transmissibility = calibrate_q_for_r0(&seirv_params, target_r0)?;
    let ngm_small = age_seirv_r0(&seirv_params)?;
    let (f_large, v_large) = age_seirv_large_domain_fv(&seirv_params, &population, &[0.0; 16])?;
    let ngm_large = compute_ngm(&f_large, &v_large)?;
    let ngm_diff = (ngm_small.spectral_radius - ngm_large.spectral_radius).abs();
    let elas_sum = match &ngm_small.elasticity {
        Some(e) => neumaier_sum(e.as_slice()),
        None => f64::NAN,
    };
    let ngm_unc = estimate_ngm_r0_uncertainty_parallel(
        &seirv_params,
        0.05,
        0.03,
        0.05,
        500,
        2026,
        num_threads,
    )?;
    println!("  Demographics source: {demo_source} (total N = {total_pop:.1})");
    println!(
        "  NGM R0 (16x16 small) = {:.12} | (64x64 large) = {:.12} | |diff| = {:.2e}",
        ngm_small.spectral_radius, ngm_large.spectral_radius, ngm_diff
    );
    println!("  Caswell elasticity sum = {elas_sum:.12}");
    println!(
        "  NGM R0 Uncertainty (500 draws): SE_analytic = {:.4}, SE_MC = {:.4}, 95% CI = [{:.4}, {:.4}], z(H0:R0=1) = {:.2}",
        ngm_unc.analytic_se,
        ngm_unc.monte_carlo_se,
        ngm_unc.ci95_lower,
        ngm_unc.ci95_upper,
        ngm_unc.wald_z_gt_one
    );

    let mut y0_base = vec![0.0_f64; 16 * SEIRV_COMPARTMENTS_PER_AGE];
    let mut upper_bounds = Vec::with_capacity(16);
    for (a, &pop_a) in population.iter().enumerate() {
        let i0 = pop_a * 1e-4;
        let s0 = pop_a - i0;
        y0_base[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)] = s0;
        y0_base[AgeSeirvModel::state_index(a, SeirvCompartment::Infectious)] = i0;
        upper_bounds.push(0.85 * s0);
    }
    let constraints = AllocationConstraints {
        total_budget: 0.25 * total_pop,
        upper_bounds,
    };
    let ode_cfg = Rk45Config {
        rtol: 1e-8,
        atol: 1e-10,
        ..Rk45Config::default()
    };
    let opt_cfg = VaccineOptimizerConfig::default();
    let horizon = 365.0;

    let comp_deaths = compare_allocation_strategies_parallel(
        &seirv_params,
        &y0_base,
        &AllocationObjective::MinimizeDeaths { horizon },
        &constraints,
        &opt_cfg,
        &ode_cfg,
        num_threads,
    )?;
    let deaths_ylls = print_vaccine_table_console(
        "MinimizeDeaths",
        &comp_deaths,
        &seirv_params,
        &y0_base,
        &life_exp,
        horizon,
        &ode_cfg,
    )?;

    let comp_yll = compare_allocation_strategies_parallel(
        &seirv_params,
        &y0_base,
        &AllocationObjective::MinimizeYll {
            horizon,
            life_expectancy: life_exp.clone(),
        },
        &constraints,
        &opt_cfg,
        &ode_cfg,
        num_threads,
    )?;
    let yll_ylls = print_vaccine_table_console(
        "MinimizeYll",
        &comp_yll,
        &seirv_params,
        &y0_base,
        &life_exp,
        horizon,
        &ode_cfg,
    )?;

    let comp_inf = compare_allocation_strategies_parallel(
        &seirv_params,
        &y0_base,
        &AllocationObjective::MinimizeInfections { horizon },
        &constraints,
        &opt_cfg,
        &ode_cfg,
        num_threads,
    )?;
    let _ = print_vaccine_table_console(
        "MinimizeInfections",
        &comp_inf,
        &seirv_params,
        &y0_base,
        &life_exp,
        horizon,
        &ode_cfg,
    )?;

    // ------------------------------------------------------------------------
    // PART 2B: ERT (2021, RFS) EPI-MACRO POLICY ANALYSIS (H = 250 WEEKS)
    // ------------------------------------------------------------------------
    println!(
        "\n[PART 2B] Eichenbaum, Rebelo & Trabandt (2021, RFS) Epi-Macro Equilibrium (H = 250 weeks)"
    );
    let ert_cfg = ErtSolverConfig::default();
    let ert_base = ErtParams::ert_2021_baseline(250);
    let ert_fixed = simulate_ert_fixed_behavior(&ert_base)?;
    let ert_lf = solve_ert_equilibrium(&ert_base, &ert_cfg)?;
    let (alpha_base, ert_opt) =
        optimize_ert_proportional_containment_parallel(&ert_base, &ert_cfg, 25.0, 51, num_threads)?;

    let mut ert_cong = ert_base;
    ert_cong.kappa = 0.90;
    let ert_cong_lf = solve_ert_equilibrium(&ert_cong, &ert_cfg)?;
    let (alpha_cong, ert_cong_opt) =
        optimize_ert_proportional_containment_parallel(&ert_cong, &ert_cfg, 25.0, 51, num_threads)?;

    let ce_gain =
        |w_a: f64, w_ref: f64| -> f64 { 100.0 * ((1.0 - ert_base.beta) * (w_a - w_ref)).exp_m1() };

    let ert_rows = vec![
        ErtScenarioRow {
            label: "Fixed-behavior SIR (k=0)",
            latex_label: "Fixed-behavior SIR ($\\kappa=0$)",
            alpha_tax: 0.0,
            peak_tax_pct: 0.0,
            ce_vs_lf_pct: ce_gain(ert_fixed.welfare_w0, ert_lf.welfare_w0),
            eq: ert_fixed,
        },
        ErtScenarioRow {
            label: "Laissez-faire (k=0)",
            latex_label: "Laissez-faire ($\\kappa=0$)",
            alpha_tax: 0.0,
            peak_tax_pct: 0.0,
            ce_vs_lf_pct: 0.0,
            eq: ert_lf.clone(),
        },
        ErtScenarioRow {
            label: "Optimal tax (k=0)",
            latex_label: "Optimal tax ($\\kappa=0$)",
            alpha_tax: alpha_base,
            peak_tax_pct: 100.0 * alpha_base * ert_lf.peak_infected,
            ce_vs_lf_pct: ce_gain(ert_opt.welfare_w0, ert_lf.welfare_w0),
            eq: ert_opt,
        },
        ErtScenarioRow {
            label: "Congestion LF (k=0.90)",
            latex_label: "Congestion LF ($\\kappa=0.90$)",
            alpha_tax: 0.0,
            peak_tax_pct: 0.0,
            ce_vs_lf_pct: 0.0,
            eq: ert_cong_lf.clone(),
        },
        ErtScenarioRow {
            label: "Congestion opt tax (k=0.90)",
            latex_label: "Congestion opt. tax ($\\kappa=0.90$)",
            alpha_tax: alpha_cong,
            peak_tax_pct: 100.0 * alpha_cong * ert_cong_lf.peak_infected,
            ce_vs_lf_pct: ce_gain(ert_cong_opt.welfare_w0, ert_cong_lf.welfare_w0),
            eq: ert_cong_opt,
        },
    ];

    println!(
        "  {:<28} {:>8} {:>8} {:>9} {:>10} {:>9} {:>7} {:>8} {:>9}",
        "Scenario",
        "Peak I%",
        "Death%",
        "TroughC%",
        "W0",
        "lam_CE%",
        "alpha*",
        "pk_mu%",
        "EulerRes"
    );
    println!("  {}", "-".repeat(104));
    for row in &ert_rows {
        println!(
            "  {:<28} {:>8.3} {:>8.4} {:>9.2} {:>10.3} {:>+9.4} {:>7.3} {:>8.2} {:>9.2e}",
            row.label,
            100.0 * row.eq.peak_infected,
            100.0 * row.eq.final_deaths,
            row.eq.trough_consumption_pct,
            row.eq.welfare_w0,
            100.0 * row.eq.consumption_equivalent_loss,
            row.alpha_tax,
            row.peak_tax_pct,
            row.eq.max_euler_residual
        );
    }
    println!(
        "  Welfare gain of optimal tax vs own LF: (k=0) {:+.4}% CE | (k=0.90) {:+.4}% CE",
        ert_rows[2].ce_vs_lf_pct, ert_rows[4].ce_vs_lf_pct
    );

    // ------------------------------------------------------------------------
    // PART 2C: REAL-TIME SURVEILLANCE & NPI REGIME-CHANGE IDENTIFICATION
    // ------------------------------------------------------------------------
    println!("\n[PART 2C] Real-Time Surveillance & NPI Regime-Change Identification");
    let (dates, cases, surv_source) = load_surveillance_series(&seirv_params, &y0_base)?;
    let n_days = cases.len();
    println!("  Surveillance source: {surv_source} (T = {n_days} days)");

    // Dynamically locate first-wave peak (within first half if multi-wave) and initial trough.
    let search_half = (n_days / 2).max(30).min(n_days);
    let mut peak_idx = 0_usize;
    let mut peak_val = f64::NEG_INFINITY;
    for (idx, &c) in cases.iter().enumerate().take(search_half) {
        if c > peak_val {
            peak_val = c;
            peak_idx = idx;
        }
    }
    let trough_end = peak_idx.clamp(1, 10);
    let mut trough_idx = 0_usize;
    let mut trough_val = f64::INFINITY;
    for (idx, &c) in cases.iter().enumerate().take(trough_end) {
        if c > 0.0 && c < trough_val {
            trough_val = c;
            trough_idx = idx;
        }
    }

    let growth_start = trough_idx.max(1);
    let growth_end = (growth_start + 34)
        .min(peak_idx.saturating_sub(5))
        .min(n_days - 1);
    let growth_times: Vec<f64> = (growth_start..=growth_end).map(|t| t as f64).collect();
    let growth_cases: Vec<f64> = cases[growth_start..=growth_end]
        .iter()
        .map(|&c| c.max(1.0))
        .collect();
    let gr = estimate_exponential_growth_rate_parallel(
        &growth_times,
        &growth_cases,
        None,
        Some((1.0 / 5.0, 1.0 / 7.0)),
        500,
        2026,
        num_threads,
    )?;
    let (r0_wl, r0_wl_se) = gr.implied_seir_r0.unwrap_or((f64::NAN, f64::NAN));
    println!(
        "  Early growth [{growth_start}..={growth_end}] ({} to {}): r^ = {:.5}/d (SE_OLS={:.5}, SE_HC1={:.5}, SE_boot={:.5})",
        dates[growth_start],
        dates[growth_end],
        gr.growth_rate,
        gr.se_ols,
        gr.se_sandwich_hc1,
        gr.se_bootstrap.unwrap_or(f64::NAN)
    );
    println!(
        "    R^2 = {:.4}, DW = {:.3}, Doubling time = {:.2}d, Wallinga-Lipsitch R0 = {:.3} (SE_HC1 = {:.3})",
        gr.r_squared, gr.durbin_watson, gr.doubling_time, r0_wl, r0_wl_se
    );

    let epi_fixed_cfg = EpiEstimConfig {
        serial_interval: SerialInterval::ShiftedGamma {
            mean: SI_MEAN,
            std: SI_STD,
            max_lag: Some(SI_MAX_LAG),
        },
        prior: GammaPrior::default(),
        window_size: 7,
        max_cv_warning: 0.3,
    };
    let rt_fixed = estimate_rt_parallel(&cases, &epi_fixed_cfg, num_threads)?;
    let usi_spec = UncertainSiSpec {
        mean_si: SI_MEAN,
        std_mean_si: 0.5,
        min_mean_si: 3.0,
        max_mean_si: 7.0,
        std_si: SI_STD,
        std_std_si: 0.4,
        min_std_si: 1.5,
        max_std_si: 5.0,
        num_si_samples: 100,
        seed: 2026,
    };
    let rt_uncertain = estimate_rt_uncertain_si_parallel(
        &cases,
        &usi_spec,
        &GammaPrior::default(),
        7,
        0.3,
        num_threads,
    )?;

    let peak_win_pos = rt_fixed
        .estimates
        .iter()
        .position(|p| p.t_end >= peak_idx)
        .unwrap_or(rt_fixed.estimates.len().saturating_sub(1));
    let last_pos = rt_fixed.estimates.len().saturating_sub(1);
    for (tag, pos) in [("Peak window", peak_win_pos), ("Final window", last_pos)] {
        let f_pt = rt_fixed.estimates[pos];
        let u_pt = rt_uncertain[pos];
        let f_width = f_pt.q975 - f_pt.q025;
        let u_width = u_pt.q975 - u_pt.q025;
        println!(
            "  {tag:<12} [{}..={}] ({}): fixed Rt = {:.4} [{:.4}, {:.4}] (w={:.4}) | uncertain-SI = {:.4} [{:.4}, {:.4}] (w={:.4})",
            f_pt.t_start,
            f_pt.t_end,
            dates[f_pt.t_end],
            f_pt.mean,
            f_pt.q025,
            f_pt.q975,
            f_width,
            u_pt.mean,
            u_pt.q025,
            u_pt.q975,
            u_width
        );
    }

    let pre_win = (
        growth_start + 5,
        (growth_start + 34).min(peak_idx.saturating_sub(5)),
    );
    let post_start = (peak_idx + 15).min(n_days.saturating_sub(31));
    let post_end = (post_start + 29).min(n_days - 1);
    let post_win = (post_start, post_end);
    let pre_qmle = estimate_renewal_qmle_parallel(&cases, &si_weights, pre_win, None, 0, 2026, 1)?;
    let post_qmle =
        estimate_renewal_qmle_parallel(&cases, &si_weights, post_win, None, 0, 2026, 1)?;
    let regime = test_rt_regime_change_parallel(
        &cases,
        &si_weights,
        pre_win,
        post_win,
        999,
        2026,
        num_threads,
    )?;
    println!(
        "  Regime-change test: pre [{}..={}] R^={:.4} (phi^={:.2}, p_disp={:.3e}) vs post [{}..={}] R^={:.4} (phi^={:.2}, p_disp={:.3e})",
        pre_win.0,
        pre_win.1,
        regime.r_pre,
        pre_qmle.dispersion_phi,
        pre_qmle.overdispersion_p_value,
        post_win.0,
        post_win.1,
        regime.r_post,
        post_qmle.dispersion_phi,
        post_qmle.overdispersion_p_value
    );
    println!(
        "    dR^ = {:+.4} (ratio = {:.3}), SE_HC1 = {:.4}, z_HC1 = {:.2}, p_HC1 = {:.3e}, LRT chi2 = {:.2} (p = {:.3e}), p_perm = {:.4}",
        regime.delta_r,
        regime.ratio_r,
        regime.se_delta_sandwich,
        regime.wald_z_sandwich,
        regime.p_value_wald_sandwich,
        regime.lr_chi2_stat,
        regime.p_value_lrt,
        regime.p_value_permutation
    );
    println!("  [Part 2 elapsed: {:.2}s]", t_p2.elapsed().as_secs_f64());

    // ------------------------------------------------------------------------
    // PUBLICATION-READY LATEX TABLES
    // ------------------------------------------------------------------------
    print_latex_table_1(&cov_rows, m_cov, r_true);
    print_latex_table_2(&pow_rows, m_pow, r_pre, num_perms);
    print_latex_table_3(
        &comp_deaths,
        &deaths_ylls,
        &comp_yll,
        &yll_ylls,
        &ert_rows,
        &demo_source,
    );

    println!("\n================================================================================");
    println!(
        "  COMPLETE | Total wall time: {:.2}s | All checks executed cleanly.",
        t0.elapsed().as_secs_f64()
    );
    println!("================================================================================");

    Ok(())
}

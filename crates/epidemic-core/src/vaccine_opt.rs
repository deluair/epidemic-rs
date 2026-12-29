//! Optimal age-targeted vaccine allocation via continuous adjoint ODE gradients,
//! exact NGM spectral gradients, and $O(A \log A)$ capped-simplex projected gradient descent.

use crate::compartmental::{
    AgeSeirvModel, AgeSeirvParams, ContactScaling, SeirvCompartment, SEIRV_COMPARTMENTS_PER_AGE,
};
use crate::error::{EpidemicError, Result};
use crate::linalg::{matvec_4row_unrolled, neumaier_sum};
use crate::ngm::{age_seirv_ngm, reff_vaccine_gradient};
use crate::ode::{
    solve_rk45_terminal_with_workspace, FlatDenseTrajectory, OdeSystem, Rk45Config, Rk45Workspace,
};

/// Policy loss objective $J(v)$ minimized over age-targeted vaccine dose allocations $v \in \mathcal{C}$.
#[derive(Debug, Clone, PartialEq)]
pub enum AllocationObjective {
    /// Minimize cumulative deaths $\sum_a D_a(T)$ at terminal horizon $T$.
    MinimizeDeaths {
        /// Evaluation horizon $T > 0$ (days).
        horizon: f64,
    },
    /// Minimize Years of Life Lost $\sum_a e_a D_a(T)$ anchored to age-specific remaining life expectancy.
    MinimizeYll {
        /// Evaluation horizon $T > 0$ (days).
        horizon: f64,
        /// Remaining life expectancy $e_a > 0$ in years for each age stratum.
        life_expectancy: Vec<f64>,
    },
    /// Minimize total cumulative infections $\sum_a (N_a - S_a(T) - V_a(T))$.
    MinimizeInfections {
        /// Evaluation horizon $T > 0$ (days).
        horizon: f64,
    },
    /// Minimize immediate post-vaccination effective reproduction number $\rho(K_S(S^0 - v, V^0 + v))$.
    MinimizeReff,
    /// Minimize combined monetized mortality and morbidity loss $\sum_a (\mathrm{VSL}_a D_a(T) + c_a^{\mathrm{inf}} \mathrm{Inf}_a(T))$.
    MinimizeEconomicLoss {
        /// Evaluation horizon $T > 0$ (days).
        horizon: f64,
        /// Value of a statistical life per age stratum ($\ge 0$).
        vsl_by_age: Vec<f64>,
        /// Economic cost per infection by age stratum ($\ge 0$).
        infection_cost_by_age: Vec<f64>,
    },
}

impl AllocationObjective {
    fn validate(&self, num_groups: usize) -> Result<()> {
        match self {
            Self::MinimizeDeaths { horizon } | Self::MinimizeInfections { horizon } => {
                if !horizon.is_finite() || *horizon <= 0.0 {
                    return Err(EpidemicError::InvalidParameter {
                        name: "horizon",
                        value: *horizon,
                        reason: "horizon must be finite and > 0",
                    });
                }
                Ok(())
            }
            Self::MinimizeYll {
                horizon,
                life_expectancy,
            } => {
                if !horizon.is_finite() || *horizon <= 0.0 {
                    return Err(EpidemicError::InvalidParameter {
                        name: "horizon",
                        value: *horizon,
                        reason: "horizon must be finite and > 0",
                    });
                }
                if life_expectancy.len() != num_groups {
                    return Err(EpidemicError::DimensionMismatch {
                        expected: format!("life_expectancy len == {num_groups}"),
                        actual: format!("len == {}", life_expectancy.len()),
                    });
                }
                for &e in life_expectancy {
                    if !e.is_finite() || e < 0.0 {
                        return Err(EpidemicError::InvalidParameter {
                            name: "life_expectancy",
                            value: e,
                            reason: "life_expectancy must be finite and >= 0",
                        });
                    }
                }
                Ok(())
            }
            Self::MinimizeReff => Ok(()),
            Self::MinimizeEconomicLoss {
                horizon,
                vsl_by_age,
                infection_cost_by_age,
            } => {
                if !horizon.is_finite() || *horizon <= 0.0 {
                    return Err(EpidemicError::InvalidParameter {
                        name: "horizon",
                        value: *horizon,
                        reason: "horizon must be finite and > 0",
                    });
                }
                if vsl_by_age.len() != num_groups || infection_cost_by_age.len() != num_groups {
                    return Err(EpidemicError::DimensionMismatch {
                        expected: format!("economic cost vectors len == {num_groups}"),
                        actual: format!(
                            "vsl={}, inf_cost={}",
                            vsl_by_age.len(),
                            infection_cost_by_age.len()
                        ),
                    });
                }
                for &v in vsl_by_age.iter().chain(infection_cost_by_age.iter()) {
                    if !v.is_finite() || v < 0.0 {
                        return Err(EpidemicError::InvalidParameter {
                            name: "economic_cost",
                            value: v,
                            reason: "economic cost parameters must be finite and >= 0",
                        });
                    }
                }
                Ok(())
            }
        }
    }

    fn horizon(&self) -> Option<f64> {
        match self {
            Self::MinimizeDeaths { horizon }
            | Self::MinimizeYll { horizon, .. }
            | Self::MinimizeInfections { horizon }
            | Self::MinimizeEconomicLoss { horizon, .. } => Some(*horizon),
            Self::MinimizeReff => None,
        }
    }
}

/// Feasible capped-simplex constraints $\mathcal{C} = \{v : 0 \le v_a \le u_a, \sum_a v_a \le B\}$.
#[derive(Debug, Clone, PartialEq)]
pub struct AllocationConstraints {
    /// Total available vaccine dose budget $B \ge 0$.
    pub total_budget: f64,
    /// Per-stratum upper allocation caps $0 \le u_a \le S_a^0$ (e.g., max uptake $\times S_a^0$).
    pub upper_bounds: Vec<f64>,
}

impl AllocationConstraints {
    /// Validates non-negativity, finiteness, and compatibility against initial susceptibles `s0`.
    pub fn validate(&self, s0: &[f64]) -> Result<()> {
        if self.upper_bounds.len() != s0.len() {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("upper_bounds len == {}", s0.len()),
                actual: format!("len == {}", self.upper_bounds.len()),
            });
        }
        if !self.total_budget.is_finite() || self.total_budget < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "total_budget",
                value: self.total_budget,
                reason: "total_budget must be finite and >= 0",
            });
        }
        for (&u, &s) in self.upper_bounds.iter().zip(s0.iter()) {
            if !u.is_finite() || u < 0.0 || u > s + 1e-9 * s.max(1.0) {
                return Err(EpidemicError::InvalidParameter {
                    name: "upper_bounds",
                    value: u,
                    reason: "every upper bound must lie in [0, S_a(0)]",
                });
            }
        }
        Ok(())
    }
}

/// Configuration for spectral projected gradient descent with Armijo backtracking and multi-start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VaccineOptimizerConfig {
    /// KKT stationarity tolerance $\|\Pi_{\mathcal{C}}(v - \nabla J(v)) - v\|_\infty < \text{kkt\_tol}$ (default `1e-7`).
    pub kkt_tol: f64,
    /// Maximum PGD iterations per start (default `200`).
    pub max_iter: usize,
    /// Armijo sufficient-decrease constant $c_1 \in (0, 0.5)$ (default `1e-4`).
    pub armijo_c1: f64,
    /// Backtracking step shrink factor $\rho \in (0, 1)$ (default `0.5`).
    pub backtrack_factor: f64,
    /// Maximum backtracking trials per iteration (default `30`).
    pub max_backtracks: usize,
    /// Whether to run multi-start from Uniform, OldestFirst, and HighestContactFirst policies (default `true`).
    pub multi_start: bool,
}

impl Default for VaccineOptimizerConfig {
    fn default() -> Self {
        Self {
            kkt_tol: 1e-7,
            max_iter: 200,
            armijo_c1: 1e-4,
            backtrack_factor: 0.5,
            max_backtracks: 30,
            multi_start: true,
        }
    }
}

impl VaccineOptimizerConfig {
    fn validate(&self) -> Result<()> {
        if !self.kkt_tol.is_finite() || self.kkt_tol <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "kkt_tol",
                value: self.kkt_tol,
                reason: "kkt_tol must be finite and > 0",
            });
        }
        if self.max_iter == 0 {
            return Err(EpidemicError::InvalidParameter {
                name: "max_iter",
                value: 0.0,
                reason: "max_iter must be >= 1",
            });
        }
        if !self.armijo_c1.is_finite() || self.armijo_c1 <= 0.0 || self.armijo_c1 >= 0.5 {
            return Err(EpidemicError::InvalidParameter {
                name: "armijo_c1",
                value: self.armijo_c1,
                reason: "armijo_c1 must lie in (0, 0.5)",
            });
        }
        if !self.backtrack_factor.is_finite()
            || self.backtrack_factor <= 0.0
            || self.backtrack_factor >= 1.0
        {
            return Err(EpidemicError::InvalidParameter {
                name: "backtrack_factor",
                value: self.backtrack_factor,
                reason: "backtrack_factor must lie in (0, 1)",
            });
        }
        if self.max_backtracks == 0 {
            return Err(EpidemicError::InvalidParameter {
                name: "max_backtracks",
                value: 0.0,
                reason: "max_backtracks must be >= 1",
            });
        }
        Ok(())
    }
}

/// Standard benchmark vaccine prioritization heuristics for policy comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeuristicStrategy {
    /// Pro-rata allocation proportional to eligible susceptibles `upper_bounds`.
    Uniform,
    /// Greedy priority descending by age group index (or IFR).
    OldestFirst,
    /// Greedy priority descending by contact matrix row sum (social activity).
    HighestContactFirst,
}

/// Outcome of a vaccine allocation optimization or policy evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct AllocationResult {
    /// Optimal (or policy) allocated doses per age stratum $v_a$.
    pub doses: Vec<f64>,
    /// Coverage fraction $v_a / S_a^0$ per age stratum.
    pub coverage_fraction: Vec<f64>,
    /// Achieved objective value $J(v)$.
    pub objective_value: f64,
    /// Gradient $\nabla J(v)$ at the returned allocation.
    pub gradient: Vec<f64>,
    /// Final KKT projected-gradient residual $\|\Pi_{\mathcal{C}}(v - \nabla J(v)) - v\|_\infty$.
    pub kkt_residual: f64,
    /// Post-allocation cumulative deaths at horizon (when horizon-based).
    pub total_deaths: f64,
    /// Post-allocation total infections at horizon (when horizon-based).
    pub total_infections: f64,
    /// Immediate post-vaccination effective reproduction number $R_{\mathrm{eff}}(v)$.
    pub post_vaccine_reff: f64,
    /// Total optimizer iterations executed.
    pub iterations: usize,
}

/// Side-by-side policy comparison between optimal allocation and standard heuristics.
#[derive(Debug, Clone, PartialEq)]
pub struct StrategyComparison {
    /// Baseline outcome with zero vaccine doses ($v = 0$).
    pub no_vaccine: AllocationResult,
    /// Pro-rata uniform allocation.
    pub uniform: AllocationResult,
    /// Greedy oldest-first allocation.
    pub oldest_first: AllocationResult,
    /// Greedy highest-contact-first allocation.
    pub highest_contact_first: AllocationResult,
    /// Optimized KKT-stationary age-targeted allocation.
    pub optimal: AllocationResult,
}

/// Reusable scratch buffers for zero-allocation capped-simplex Euclidean projections.
#[derive(Debug, Default)]
struct SimplexProjScratch {
    bps: Vec<f64>,
    free_idx: Vec<usize>,
    jump_idx: Vec<usize>,
}

impl SimplexProjScratch {
    fn with_capacity(n: usize) -> Self {
        Self {
            bps: Vec::with_capacity(2 * n),
            free_idx: Vec::with_capacity(n),
            jump_idx: Vec::with_capacity(n),
        }
    }
}

/// Zero-allocation exact $O(A \log A)$ Euclidean projection onto the capped simplex
/// $\mathcal{C} = \{x \in \mathbb{R}^A : 0 \le x_a \le u_a,\; \sum_a x_a \le B\}$,
/// writing the projected point directly into `out`.
fn project_capped_simplex_into(
    y: &[f64],
    upper_bounds: &[f64],
    budget: f64,
    scratch: &mut SimplexProjScratch,
    out: &mut [f64],
) -> Result<()> {
    if y.len() != upper_bounds.len() || y.len() != out.len() || y.is_empty() {
        return Err(EpidemicError::DimensionMismatch {
            expected: "matching non-empty y, upper_bounds, and out".to_string(),
            actual: format!("y={}, u={}, out={}", y.len(), upper_bounds.len(), out.len()),
        });
    }
    if !budget.is_finite() || budget < 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "budget",
            value: budget,
            reason: "budget must be finite and >= 0",
        });
    }
    for (&yi, &ui) in y.iter().zip(upper_bounds.iter()) {
        if !yi.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "vaccine_opt::project_capped_simplex y",
            });
        }
        if !ui.is_finite() || ui < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "upper_bounds",
                value: ui,
                reason: "upper bounds must be finite and >= 0",
            });
        }
    }

    let n = y.len();
    if budget == 0.0 {
        out.fill(0.0);
        return Ok(());
    }

    // Check unconstrained box projection (nu = 0).
    for a in 0..n {
        out[a] = y[a].clamp(0.0, upper_bounds[a]);
    }
    if neumaier_sum(out) <= budget {
        return Ok(());
    }

    // Collect all unique piecewise-linear breakpoints {y_a, y_a - u_a} sorted descending.
    scratch.bps.clear();
    for a in 0..n {
        if upper_bounds[a] > 0.0 {
            scratch.bps.push(y[a]);
            scratch.bps.push(y[a] - upper_bounds[a]);
        }
    }
    scratch.bps.sort_by(|a, b| b.total_cmp(a));
    scratch.bps.dedup();

    let eval_sum = |nu: f64| -> f64 {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for a in 0..n {
            let x = (y[a] - nu).clamp(0.0, upper_bounds[a]);
            let t = sum + x;
            if sum.abs() >= x.abs() {
                comp += (sum - t) + x;
            } else {
                comp += (x - t) + sum;
            }
            sum = t;
        }
        sum + comp
    };

    // Binary search on descending breakpoints where eval_sum(bps[k]) increases strictly with k.
    let mut lo = 0_usize;
    let mut hi = scratch.bps.len() - 1;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if eval_sum(scratch.bps[mid]) <= budget {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let nu_mid = 0.5 * (scratch.bps[lo] + scratch.bps[hi]);
    scratch.free_idx.clear();
    let mut sat_sum = 0.0_f64;
    let mut sat_comp = 0.0_f64;
    out.fill(0.0);
    for a in 0..n {
        let u_a = upper_bounds[a];
        if u_a <= 0.0 {
            continue;
        }
        let val = y[a] - nu_mid;
        if val >= u_a {
            let t = sat_sum + u_a;
            if sat_sum.abs() >= u_a.abs() {
                sat_comp += (sat_sum - t) + u_a;
            } else {
                sat_comp += (u_a - t) + sat_sum;
            }
            sat_sum = t;
            out[a] = u_a;
        } else if val > 0.0 {
            scratch.free_idx.push(a);
        }
    }

    if !scratch.free_idx.is_empty() {
        let mut fy_sum = 0.0_f64;
        let mut fy_comp = 0.0_f64;
        for &a in &scratch.free_idx {
            let ya = y[a];
            let t = fy_sum + ya;
            if fy_sum.abs() >= ya.abs() {
                fy_comp += (fy_sum - t) + ya;
            } else {
                fy_comp += (ya - t) + fy_sum;
            }
            fy_sum = t;
        }
        let m_free = scratch.free_idx.len() as f64;
        let y_bar = (fy_sum + fy_comp) / m_free;
        let rem_budget = (budget - (sat_sum + sat_comp)).max(0.0);
        let avg_alloc = rem_budget / m_free;
        for &a in &scratch.free_idx {
            out[a] = ((y[a] - y_bar) + avg_alloc).clamp(0.0, upper_bounds[a]);
        }
        return Ok(());
    }

    // Degenerate IEEE-754 tie case.
    out.fill(0.0);
    let nu_jump = if eval_sum(scratch.bps[hi]) <= budget {
        scratch.bps[hi]
    } else {
        scratch.bps[lo]
    };
    let mut s_sum = 0.0_f64;
    let mut s_comp = 0.0_f64;
    scratch.jump_idx.clear();
    for a in 0..n {
        let u_a = upper_bounds[a];
        if u_a <= 0.0 {
            continue;
        }
        let at_jump = (y[a] - nu_jump).clamp(0.0, u_a);
        if at_jump > 0.0 {
            out[a] = at_jump;
            let t = s_sum + at_jump;
            if s_sum.abs() >= at_jump.abs() {
                s_comp += (s_sum - t) + at_jump;
            } else {
                s_comp += (at_jump - t) + s_sum;
            }
            s_sum = t;
        } else if y[a] >= nu_jump {
            scratch.jump_idx.push(a);
        }
    }
    let mut rem = (budget - (s_sum + s_comp)).max(0.0);
    if !scratch.jump_idx.is_empty() && rem > 0.0 {
        scratch
            .jump_idx
            .sort_by(|&i, &j| upper_bounds[i].total_cmp(&upper_bounds[j]));
        let mut active = scratch.jump_idx.len();
        for &a in &scratch.jump_idx {
            let share = rem / (active as f64);
            let give = share.min(upper_bounds[a]);
            out[a] = give;
            rem = (rem - give).max(0.0);
            active -= 1;
        }
    }
    Ok(())
}

/// Exact $O(A \log A)$ Euclidean projection onto the capped simplex
/// $\mathcal{C} = \{x \in \mathbb{R}^A : 0 \le x_a \le u_a,\; \sum_a x_a \le B\}$.
pub fn project_capped_simplex(y: &[f64], upper_bounds: &[f64], budget: f64) -> Result<Vec<f64>> {
    let mut out = vec![0.0_f64; y.len()];
    let mut scratch = SimplexProjScratch::with_capacity(y.len());
    project_capped_simplex_into(y, upper_bounds, budget, &mut scratch, &mut out)?;
    Ok(out)
}

/// Linear continuous adjoint ODE system $\dot{\psi} = -(\partial f / \partial y)^T \psi$
/// borrowing precomputed `ut_ct_scaled` and a reusable [`FlatDenseTrajectory`] so inner
/// backward ODE evaluations perform zero heap allocations.
struct AdjointSeirvSystem<'a> {
    model: &'a AgeSeirvModel,
    forward_dense: &'a FlatDenseTrajectory,
    /// Precomputed row-major $A \times A$ matrix with entry `(a, c) = q * u_c * C_{c, a}`.
    ut_ct_scaled: &'a [f64],
}

impl<'a> OdeSystem for AdjointSeirvSystem<'a> {
    fn dim(&self) -> usize {
        self.model.dim()
    }

    fn rhs(&self, t: f64, psi: &[f64], dpsidt: &mut [f64]) -> Result<()> {
        let params = &self.model.params;
        let n = params.num_groups();
        let expected = n * SEIRV_COMPARTMENTS_PER_AGE;
        if psi.len() != expected || dpsidt.len() != expected {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("len == {expected}"),
                actual: format!("psi={}, dpsidt={}", psi.len(), dpsidt.len()),
            });
        }

        // Stack-allocated fast path for A <= 64 (including canonical A = 16, expected = 128).
        let mut stack_y = [0.0_f64; 512];
        let mut stack_eff = [0.0_f64; 64];
        let mut stack_g = [0.0_f64; 64];
        let mut stack_lam = [0.0_f64; 64];
        let mut stack_trans = [0.0_f64; 64];
        let mut heap_y;
        let mut heap_eff;
        let mut heap_g;
        let mut heap_lam;
        let mut heap_trans;

        let (y, eff_i, g_vec, lam_vec, trans_vec) = if n <= 64 {
            (
                &mut stack_y[..expected],
                &mut stack_eff[..n],
                &mut stack_g[..n],
                &mut stack_lam[..n],
                &mut stack_trans[..n],
            )
        } else {
            heap_y = vec![0.0_f64; expected];
            heap_eff = vec![0.0_f64; n];
            heap_g = vec![0.0_f64; n];
            heap_lam = vec![0.0_f64; n];
            heap_trans = vec![0.0_f64; n];
            (
                &mut heap_y[..expected],
                &mut heap_eff[..n],
                &mut heap_g[..n],
                &mut heap_lam[..n],
                &mut heap_trans[..n],
            )
        };

        self.forward_dense.eval_into(t, y)?;
        params.effective_infectious_ratios(y, eff_i);

        let c_data = params.contact_matrix.as_slice();
        let q = params.transmissibility;
        let one_minus_ves = 1.0 - params.vaccine_efficacy.ve_susceptibility;
        let one_minus_vei = 1.0 - params.vaccine_efficacy.ve_infectiousness;
        let one_minus_ved = 1.0 - params.vaccine_efficacy.ve_mortality;
        let omega_v = params.waning_vaccine;
        let omega_r = params.waning_recovered;
        let active_vacc_rates = self.model.active_vacc_rates_at(t);

        for (c, g_slot) in g_vec.iter_mut().enumerate().take(n) {
            let base = c * SEIRV_COMPARTMENTS_PER_AGE;
            let s_c = y[base];
            let v_c = y[base + 1];
            *g_slot = (psi[base + 2] - psi[base]) * s_c
                + one_minus_ves * (psi[base + 3] - psi[base + 1]) * v_c;
        }
        matvec_4row_unrolled(c_data, n, eff_i, lam_vec);
        matvec_4row_unrolled(self.ut_ct_scaled, n, g_vec, trans_vec);
        for c in 0..n {
            lam_vec[c] *= q * params.susceptibility[c];
        }

        for a in 0..n {
            let base = a * SEIRV_COMPARTMENTS_PER_AGE;
            let lam_a = lam_vec[a];
            let phi_a = match active_vacc_rates {
                Some(rates) => rates[a],
                None => 0.0,
            };
            let sigma_a = params.sigma[a];
            let gamma_a = params.gamma[a];
            let ifr_a = params.ifr[a];
            let ifr_va = one_minus_ved * ifr_a;

            let denom_a = match params.contact_scaling {
                ContactScaling::FixedPopulation => params.population[a],
                ContactScaling::LivingPopulation => {
                    let d_a = y[base + 7];
                    (params.population[a] - d_a).max(1e-12 * params.population[a])
                }
            };

            let trans_sum = trans_vec[a];
            let coupling_a = trans_sum / denom_a;

            let psi_s = psi[base];
            let psi_v = psi[base + 1];
            let psi_e = psi[base + 2];
            let psi_ev = psi[base + 3];
            let psi_i = psi[base + 4];
            let psi_iv = psi[base + 5];
            let psi_r = psi[base + 6];
            let psi_d = psi[base + 7];

            dpsidt[base] = lam_a * (psi_s - psi_e) + phi_a * (psi_s - psi_v);
            dpsidt[base + 1] = one_minus_ves * lam_a * (psi_v - psi_ev) + omega_v * (psi_v - psi_s);
            dpsidt[base + 2] = sigma_a * (psi_e - psi_i);
            dpsidt[base + 3] = sigma_a * (psi_ev - psi_iv);
            dpsidt[base + 4] =
                gamma_a * (psi_i - (1.0 - ifr_a) * psi_r - ifr_a * psi_d) - coupling_a;
            dpsidt[base + 5] = gamma_a * (psi_iv - (1.0 - ifr_va) * psi_r - ifr_va * psi_d)
                - one_minus_vei * coupling_a;
            dpsidt[base + 6] = omega_r * (psi_r - psi_s);
            dpsidt[base + 7] = match params.contact_scaling {
                ContactScaling::FixedPopulation => 0.0,
                ContactScaling::LivingPopulation => {
                    let living = params.population[a] - y[base + 7];
                    if living > 1e-12 * params.population[a] {
                        let eff_num = y[base + 4] + one_minus_vei * y[base + 5];
                        -(eff_num / (denom_a * denom_a)) * trans_sum
                    } else {
                        0.0
                    }
                }
            };
        }
        Ok(())
    }
}

/// Reusable per-thread scratch workspace for zero-allocation forward/adjoint ODE solves,
/// capped-simplex projections, and spectral PGD iterations in vaccine allocation optimization.
struct VaccineOptScratch {
    ut_ct_scaled: Vec<f64>,
    rk45_ws: Rk45Workspace,
    flat_dense: FlatDenseTrajectory,
    y0: Vec<f64>,
    y_end: Vec<f64>,
    psi_t: Vec<f64>,
    psi_0: Vec<f64>,
    s0_base: Vec<f64>,
    v0_base: Vec<f64>,
    deaths_by_age: Vec<f64>,
    inf_by_age: Vec<f64>,
    terms_buf: Vec<f64>,
    y_cand: Vec<f64>,
    kkt_trial: Vec<f64>,
    kkt_proj: Vec<f64>,
    proj: SimplexProjScratch,
}

impl VaccineOptScratch {
    fn new(model: &AgeSeirvModel) -> Self {
        let params = &model.params;
        let n = params.num_groups();
        let dim = model.dim();
        let q = params.transmissibility;
        let c_data = params.contact_matrix.as_slice();
        let mut ut_ct_scaled = vec![0.0_f64; n * n];
        for a in 0..n {
            for c in 0..n {
                ut_ct_scaled[a * n + c] = q * params.susceptibility[c] * c_data[c * n + a];
            }
        }
        Self {
            ut_ct_scaled,
            rk45_ws: Rk45Workspace::with_capacity(dim),
            flat_dense: FlatDenseTrajectory::with_capacity(dim, 128),
            y0: vec![0.0_f64; dim],
            y_end: vec![0.0_f64; dim],
            psi_t: vec![0.0_f64; dim],
            psi_0: vec![0.0_f64; dim],
            s0_base: vec![0.0_f64; n],
            v0_base: vec![0.0_f64; n],
            deaths_by_age: vec![0.0_f64; n],
            inf_by_age: vec![0.0_f64; n],
            terms_buf: vec![0.0_f64; n],
            y_cand: vec![0.0_f64; n],
            kkt_trial: vec![0.0_f64; n],
            kkt_proj: vec![0.0_f64; n],
            proj: SimplexProjScratch::with_capacity(n),
        }
    }
}

/// Internal detailed evaluation returning objective, gradient, deaths, infections, and post-vaccine Reff.
struct DetailedEval {
    objective: f64,
    gradient: Vec<f64>,
    total_deaths: f64,
    total_infections: f64,
    post_vaccine_reff: f64,
}

/// Forward-only evaluation populating `scratch.flat_dense`, `scratch.y_end`, and `scratch.psi_t`
/// with zero heap allocations. For `MinimizeReff`, also computes the exact NGM gradient directly.
struct ForwardEval {
    objective: f64,
    total_deaths: f64,
    total_infections: f64,
    reff_grad: Option<Vec<f64>>,
}

fn evaluate_forward_with_scratch(
    model: &AgeSeirvModel,
    y0_base: &[f64],
    doses: &[f64],
    objective: &AllocationObjective,
    ode_config: &Rk45Config,
    scratch: &mut VaccineOptScratch,
) -> Result<ForwardEval> {
    let params = &model.params;
    let n = params.num_groups();
    let expected_dim = n * SEIRV_COMPARTMENTS_PER_AGE;
    if y0_base.len() != expected_dim {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("y0_base len == {expected_dim}"),
            actual: format!("len == {}", y0_base.len()),
        });
    }
    if doses.len() != n {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("doses len == {n}"),
            actual: format!("len == {}", doses.len()),
        });
    }
    objective.validate(n)?;

    scratch.y0.copy_from_slice(y0_base);
    for (a, &d_a) in doses.iter().enumerate() {
        let base = a * SEIRV_COMPARTMENTS_PER_AGE;
        let s_a = y0_base[base];
        let v_a = y0_base[base + 1];
        if !d_a.is_finite() || d_a < -1e-12 || d_a > s_a + 1e-9 * s_a.max(1.0) {
            return Err(EpidemicError::InvalidParameter {
                name: "doses",
                value: d_a,
                reason: "doses must lie in [0, S_a(0)]",
            });
        }
        let d_clamped = d_a.clamp(0.0, s_a);
        scratch.s0_base[a] = s_a;
        scratch.v0_base[a] = v_a;
        scratch.y0[base] = s_a - d_clamped;
        scratch.y0[base + 1] = v_a + d_clamped;
    }

    if let AllocationObjective::MinimizeReff = objective {
        let (reff, grad) =
            reff_vaccine_gradient(params, &scratch.s0_base, &scratch.v0_base, doses)?;
        return Ok(ForwardEval {
            objective: reff,
            total_deaths: 0.0,
            total_infections: 0.0,
            reff_grad: Some(grad),
        });
    }

    let horizon = objective.horizon().unwrap_or(365.0);
    solve_rk45_terminal_with_workspace(
        model,
        (0.0, horizon),
        &scratch.y0,
        ode_config,
        &mut scratch.rk45_ws,
        Some(&mut scratch.flat_dense),
        &mut scratch.y_end,
    )?;

    for (a, &pop_a) in params.population.iter().enumerate() {
        let base = a * SEIRV_COMPARTMENTS_PER_AGE;
        scratch.deaths_by_age[a] = scratch.y_end[base + 7];
        scratch.inf_by_age[a] = (pop_a - scratch.y_end[base] - scratch.y_end[base + 1]).max(0.0);
    }
    let total_deaths = neumaier_sum(&scratch.deaths_by_age);
    let total_infections = neumaier_sum(&scratch.inf_by_age);

    scratch.psi_t.fill(0.0);
    let obj_val = match objective {
        AllocationObjective::MinimizeDeaths { .. } => {
            for a in 0..n {
                scratch.psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Dead)] = 1.0;
            }
            total_deaths
        }
        AllocationObjective::MinimizeYll {
            life_expectancy, ..
        } => {
            for a in 0..n {
                scratch.psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Dead)] =
                    life_expectancy[a];
                scratch.terms_buf[a] = life_expectancy[a] * scratch.deaths_by_age[a];
            }
            neumaier_sum(&scratch.terms_buf)
        }
        AllocationObjective::MinimizeInfections { .. } => {
            for a in 0..n {
                scratch.psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)] = -1.0;
                scratch.psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Vaccinated)] = -1.0;
            }
            total_infections
        }
        AllocationObjective::MinimizeEconomicLoss {
            vsl_by_age,
            infection_cost_by_age,
            ..
        } => {
            for a in 0..n {
                scratch.psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Dead)] =
                    vsl_by_age[a];
                scratch.psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)] =
                    -infection_cost_by_age[a];
                scratch.psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Vaccinated)] =
                    -infection_cost_by_age[a];
                scratch.terms_buf[a] = vsl_by_age[a] * scratch.deaths_by_age[a]
                    + infection_cost_by_age[a] * scratch.inf_by_age[a];
            }
            neumaier_sum(&scratch.terms_buf)
        }
        AllocationObjective::MinimizeReff => unreachable!(),
    };

    Ok(ForwardEval {
        objective: obj_val,
        total_deaths,
        total_infections,
        reff_grad: None,
    })
}

/// Integrates the linear adjoint ODE backward from `horizon` to `0.0` using the already-stored
/// `scratch.flat_dense` and `scratch.psi_t`, writing the exact gradient into `grad_out` with
/// zero heap allocations.
fn evaluate_adjoint_gradient_into(
    model: &AgeSeirvModel,
    horizon: f64,
    ode_config: &Rk45Config,
    scratch: &mut VaccineOptScratch,
    grad_out: &mut [f64],
) -> Result<()> {
    let n = model.params.num_groups();
    let adj_sys = AdjointSeirvSystem {
        model,
        forward_dense: &scratch.flat_dense,
        ut_ct_scaled: &scratch.ut_ct_scaled,
    };
    solve_rk45_terminal_with_workspace(
        &adj_sys,
        (horizon, 0.0),
        &scratch.psi_t,
        ode_config,
        &mut scratch.rk45_ws,
        None,
        &mut scratch.psi_0,
    )?;
    for (a, g_slot) in grad_out.iter_mut().enumerate().take(n) {
        let base = a * SEIRV_COMPARTMENTS_PER_AGE;
        *g_slot = scratch.psi_0[base + 1] - scratch.psi_0[base];
    }
    Ok(())
}

fn compute_post_vaccine_reff(
    params: &AgeSeirvParams,
    y0_base: &[f64],
    doses: &[f64],
    scratch: &mut VaccineOptScratch,
) -> Result<f64> {
    let n = params.num_groups();
    for a in 0..n {
        let base = a * SEIRV_COMPARTMENTS_PER_AGE;
        let s_a = y0_base[base];
        let v_a = y0_base[base + 1];
        let d_clamped = doses[a].clamp(0.0, s_a);
        scratch.s0_base[a] = s_a - d_clamped;
        scratch.v0_base[a] = v_a + d_clamped;
    }
    Ok(age_seirv_ngm(params, &scratch.s0_base, &scratch.v0_base)?.spectral_radius)
}

fn evaluate_detailed_with_scratch(
    model: &AgeSeirvModel,
    y0_base: &[f64],
    doses: &[f64],
    objective: &AllocationObjective,
    ode_config: &Rk45Config,
    scratch: &mut VaccineOptScratch,
) -> Result<DetailedEval> {
    let n = model.params.num_groups();
    let fwd = evaluate_forward_with_scratch(model, y0_base, doses, objective, ode_config, scratch)?;
    if let Some(grad) = fwd.reff_grad {
        return Ok(DetailedEval {
            objective: fwd.objective,
            gradient: grad,
            total_deaths: 0.0,
            total_infections: 0.0,
            post_vaccine_reff: fwd.objective,
        });
    }
    let horizon = objective.horizon().unwrap_or(365.0);
    let mut gradient = vec![0.0_f64; n];
    evaluate_adjoint_gradient_into(model, horizon, ode_config, scratch, &mut gradient)?;
    let post_vaccine_reff = compute_post_vaccine_reff(&model.params, y0_base, doses, scratch)?;
    Ok(DetailedEval {
        objective: fwd.objective,
        gradient,
        total_deaths: fwd.total_deaths,
        total_infections: fwd.total_infections,
        post_vaccine_reff,
    })
}

fn evaluate_detailed(
    params: &AgeSeirvParams,
    y0_base: &[f64],
    doses: &[f64],
    objective: &AllocationObjective,
    ode_config: &Rk45Config,
) -> Result<DetailedEval> {
    let model = AgeSeirvModel::new(params.clone())?;
    let mut scratch = VaccineOptScratch::new(&model);
    evaluate_detailed_with_scratch(&model, y0_base, doses, objective, ode_config, &mut scratch)
}

/// Evaluates `objective` and its exact gradient $\nabla_v J(v)$ via continuous adjoint ODE
/// (for dynamic objectives) or exact Perron-Frobenius sensitivity (for [`AllocationObjective::MinimizeReff`]).
pub fn evaluate_objective_and_gradient(
    params: &AgeSeirvParams,
    y0_base: &[f64],
    doses: &[f64],
    objective: &AllocationObjective,
    ode_config: &Rk45Config,
) -> Result<(f64, Vec<f64>)> {
    let det = evaluate_detailed(params, y0_base, doses, objective, ode_config)?;
    Ok((det.objective, det.gradient))
}

/// Builds a feasible allocation vector following a benchmark [`HeuristicStrategy`].
pub fn build_heuristic_allocation(
    params: &AgeSeirvParams,
    constraints: &AllocationConstraints,
    strategy: HeuristicStrategy,
) -> Result<Vec<f64>> {
    params.validate()?;
    let n = params.num_groups();
    if constraints.upper_bounds.len() != n {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("upper_bounds len == {n}"),
            actual: format!("len == {}", constraints.upper_bounds.len()),
        });
    }
    if !constraints.total_budget.is_finite() || constraints.total_budget < 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "total_budget",
            value: constraints.total_budget,
            reason: "total_budget must be finite and >= 0",
        });
    }
    for &u in &constraints.upper_bounds {
        if !u.is_finite() || u < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "upper_bounds",
                value: u,
                reason: "upper bounds must be finite and >= 0",
            });
        }
    }

    let max_cap = neumaier_sum(&constraints.upper_bounds);
    let budget = constraints.total_budget.min(max_cap);
    if budget <= 0.0 || max_cap <= 0.0 {
        return Ok(vec![0.0; n]);
    }

    match strategy {
        HeuristicStrategy::Uniform => {
            let ratio = budget / max_cap;
            Ok(constraints
                .upper_bounds
                .iter()
                .map(|&u| (u * ratio).min(u))
                .collect())
        }
        HeuristicStrategy::OldestFirst => {
            let mut doses = vec![0.0_f64; n];
            let mut rem = budget;
            for a in (0..n).rev() {
                let take = rem.min(constraints.upper_bounds[a]);
                doses[a] = take;
                rem -= take;
                if rem <= 0.0 {
                    break;
                }
            }
            Ok(doses)
        }
        HeuristicStrategy::HighestContactFirst => {
            let c_data = params.contact_matrix.as_slice();
            let mut order: Vec<(usize, f64)> = (0..n)
                .map(|a| {
                    let row_sum = neumaier_sum(&c_data[a * n..(a + 1) * n]);
                    (a, row_sum)
                })
                .collect();
            order.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| y.0.cmp(&x.0)));
            let mut doses = vec![0.0_f64; n];
            let mut rem = budget;
            for (a, _) in order {
                let take = rem.min(constraints.upper_bounds[a]);
                doses[a] = take;
                rem -= take;
                if rem <= 0.0 {
                    break;
                }
            }
            Ok(doses)
        }
    }
}

/// Computes the KKT projected-gradient residual $\|\Pi_{\mathcal{C}}(v - \nabla J(v)) - v\|_\infty$.
fn compute_kkt_residual(
    v: &[f64],
    grad: &[f64],
    constraints: &AllocationConstraints,
) -> Result<f64> {
    let trial: Vec<f64> = v
        .iter()
        .zip(grad.iter())
        .map(|(&vi, &gi)| vi - gi)
        .collect();
    let proj = project_capped_simplex(&trial, &constraints.upper_bounds, constraints.total_budget)?;
    Ok(proj
        .iter()
        .zip(v.iter())
        .map(|(&pi, &vi)| (pi - vi).abs())
        .fold(0.0_f64, f64::max))
}

/// Computes a scale-invariant dimensionless KKT stationarity residual
/// $\|\Pi_{\mathcal{C}}(v - s \nabla J(v)) - v\|_\infty / B$ with $s = B / \|\nabla J(v)\|_\infty$,
/// reusing preallocated scratch buffers without heap allocations.
fn compute_scaled_kkt_residual_with_scratch(
    v: &[f64],
    grad: &[f64],
    constraints: &AllocationConstraints,
    scratch: &mut VaccineOptScratch,
) -> Result<f64> {
    let grad_inf = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
    if grad_inf <= 1e-30 {
        return Ok(0.0);
    }
    let budget_scale = constraints.total_budget.max(1.0);
    let step_scale = budget_scale / grad_inf;
    for (slot, (&vi, &gi)) in scratch.kkt_trial.iter_mut().zip(v.iter().zip(grad.iter())) {
        *slot = vi - step_scale * gi;
    }
    project_capped_simplex_into(
        &scratch.kkt_trial,
        &constraints.upper_bounds,
        constraints.total_budget,
        &mut scratch.proj,
        &mut scratch.kkt_proj,
    )?;
    let max_diff = scratch
        .kkt_proj
        .iter()
        .zip(v.iter())
        .map(|(&pi, &vi)| (pi - vi).abs())
        .fold(0.0_f64, f64::max);
    Ok(max_diff / budget_scale)
}

/// Converts an evaluated dose vector into a full [`AllocationResult`].
fn build_allocation_result(
    doses: Vec<f64>,
    s0: &[f64],
    eval: DetailedEval,
    constraints: &AllocationConstraints,
    iterations: usize,
) -> Result<AllocationResult> {
    let kkt_residual = compute_kkt_residual(&doses, &eval.gradient, constraints)?;
    let coverage_fraction: Vec<f64> = doses
        .iter()
        .zip(s0.iter())
        .map(|(&d, &s)| {
            if s > 0.0 {
                (d / s).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    Ok(AllocationResult {
        doses,
        coverage_fraction,
        objective_value: eval.objective,
        gradient: eval.gradient,
        kkt_residual,
        total_deaths: eval.total_deaths,
        total_infections: eval.total_infections,
        post_vaccine_reff: eval.post_vaccine_reff,
        iterations,
    })
}

/// Runs spectral Barzilai-Borwein projected gradient descent with Armijo backtracking from `v_init`,
/// reusing a single [`VaccineOptScratch`] (flat dense trajectory, RK45 workspace, simplex scratch),
/// deferring adjoint ODE solves until Armijo accepts, and computing NGM `post_vaccine_reff` once at the end.
fn run_pgd_from_start(
    model: &AgeSeirvModel,
    y0_base: &[f64],
    v_init: Vec<f64>,
    objective: &AllocationObjective,
    constraints: &AllocationConstraints,
    opt_config: &VaccineOptimizerConfig,
    ode_config: &Rk45Config,
) -> Result<AllocationResult> {
    let n = model.params.num_groups();
    let mut scratch = VaccineOptScratch::new(model);
    let s0: Vec<f64> = (0..n)
        .map(|a| y0_base[a * SEIRV_COMPARTMENTS_PER_AGE])
        .collect();

    let mut v = vec![0.0_f64; n];
    let mut v_trial = vec![0.0_f64; n];
    project_capped_simplex_into(
        &v_init,
        &constraints.upper_bounds,
        constraints.total_budget,
        &mut scratch.proj,
        &mut v,
    )?;

    let init_fwd =
        evaluate_forward_with_scratch(model, y0_base, &v, objective, ode_config, &mut scratch)?;
    let mut cur_obj = init_fwd.objective;
    let mut cur_deaths = init_fwd.total_deaths;
    let mut cur_infections = init_fwd.total_infections;
    let mut cur_grad = match init_fwd.reff_grad {
        Some(g) => g,
        None => {
            let mut g = vec![0.0_f64; n];
            evaluate_adjoint_gradient_into(
                model,
                objective.horizon().unwrap_or(365.0),
                ode_config,
                &mut scratch,
                &mut g,
            )?;
            g
        }
    };
    let mut new_grad = vec![0.0_f64; n];
    let mut iters = 0_usize;

    let grad_inf = cur_grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
    if grad_inf <= 1e-30 {
        let post_reff = match objective {
            AllocationObjective::MinimizeReff => cur_obj,
            _ => compute_post_vaccine_reff(&model.params, y0_base, &v, &mut scratch)?,
        };
        let eval = DetailedEval {
            objective: cur_obj,
            gradient: cur_grad,
            total_deaths: cur_deaths,
            total_infections: cur_infections,
            post_vaccine_reff: post_reff,
        };
        return build_allocation_result(v, &s0, eval, constraints, 0);
    }

    let base_scale = constraints.total_budget.max(1.0) / grad_inf;
    let alpha_min = 1e-12 * base_scale;
    let alpha_max = 1e6 * base_scale;
    let mut alpha = 0.25 * base_scale;

    for iter in 1..=opt_config.max_iter {
        let kkt_scaled =
            compute_scaled_kkt_residual_with_scratch(&v, &cur_grad, constraints, &mut scratch)?;
        if kkt_scaled <= opt_config.kkt_tol {
            break;
        }
        iters = iter;

        let mut step_alpha = alpha.clamp(alpha_min, alpha_max);
        let mut accepted = false;
        let mut next_obj = cur_obj;
        let mut next_deaths = cur_deaths;
        let mut next_infections = cur_infections;

        for _ in 0..opt_config.max_backtracks {
            for a in 0..n {
                scratch.y_cand[a] = v[a] - step_alpha * cur_grad[a];
            }
            project_capped_simplex_into(
                &scratch.y_cand,
                &constraints.upper_bounds,
                constraints.total_budget,
                &mut scratch.proj,
                &mut v_trial,
            )?;

            let mut dir_dot_g = 0.0_f64;
            let mut step_inf = 0.0_f64;
            for a in 0..n {
                let d_a = v_trial[a] - v[a];
                dir_dot_g += cur_grad[a] * d_a;
                step_inf = step_inf.max(d_a.abs());
            }

            if step_inf <= 1e-13 * constraints.total_budget.max(1.0) {
                break;
            }

            // Forward-only ODE evaluation during backtracking; defer backward adjoint until accepted!
            let trial_fwd = evaluate_forward_with_scratch(
                model,
                y0_base,
                &v_trial,
                objective,
                ode_config,
                &mut scratch,
            )?;
            if trial_fwd.objective <= cur_obj + opt_config.armijo_c1 * dir_dot_g {
                next_obj = trial_fwd.objective;
                next_deaths = trial_fwd.total_deaths;
                next_infections = trial_fwd.total_infections;
                match trial_fwd.reff_grad {
                    Some(g) => new_grad.copy_from_slice(&g),
                    None => {
                        evaluate_adjoint_gradient_into(
                            model,
                            objective.horizon().unwrap_or(365.0),
                            ode_config,
                            &mut scratch,
                            &mut new_grad,
                        )?;
                    }
                }
                accepted = true;
                break;
            }
            step_alpha *= opt_config.backtrack_factor;
        }

        if !accepted {
            break;
        }

        let mut dv_dv = 0.0_f64;
        let mut dv_dg = 0.0_f64;
        for a in 0..n {
            let dv = v_trial[a] - v[a];
            let dg = new_grad[a] - cur_grad[a];
            dv_dv += dv * dv;
            dv_dg += dv * dg;
        }
        if dv_dg > 1e-30 * dv_dv.max(1.0) {
            alpha = (dv_dv / dv_dg).clamp(alpha_min, alpha_max);
        } else {
            alpha = (step_alpha * 1.5).clamp(alpha_min, alpha_max);
        }
        let obj_rel_change = (cur_obj - next_obj).abs() / cur_obj.abs().max(1.0);
        v.copy_from_slice(&v_trial);
        cur_obj = next_obj;
        cur_deaths = next_deaths;
        cur_infections = next_infections;
        std::mem::swap(&mut cur_grad, &mut new_grad);

        if obj_rel_change <= 1e-13
            && compute_scaled_kkt_residual_with_scratch(&v, &cur_grad, constraints, &mut scratch)?
                <= opt_config.kkt_tol
        {
            break;
        }
    }

    let post_reff = match objective {
        AllocationObjective::MinimizeReff => cur_obj,
        _ => compute_post_vaccine_reff(&model.params, y0_base, &v, &mut scratch)?,
    };
    let final_eval = DetailedEval {
        objective: cur_obj,
        gradient: cur_grad,
        total_deaths: cur_deaths,
        total_infections: cur_infections,
        post_vaccine_reff: post_reff,
    };
    build_allocation_result(v, &s0, final_eval, constraints, iters)
}

/// Solves the constrained age-targeted optimal vaccine allocation problem $\min_{v \in \mathcal{C}} J(v)$,
/// evaluating multi-start trajectories in parallel via `std::thread::scope` (`num_threads == 0` uses all cores).
pub fn optimize_vaccine_allocation_parallel(
    params: &AgeSeirvParams,
    y0_base: &[f64],
    objective: &AllocationObjective,
    constraints: &AllocationConstraints,
    opt_config: &VaccineOptimizerConfig,
    ode_config: &Rk45Config,
    num_threads: usize,
) -> Result<AllocationResult> {
    let model = AgeSeirvModel::new(params.clone())?;
    opt_config.validate()?;
    let n = params.num_groups();
    let expected_dim = n * SEIRV_COMPARTMENTS_PER_AGE;
    if y0_base.len() != expected_dim {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("y0_base len == {expected_dim}"),
            actual: format!("len == {}", y0_base.len()),
        });
    }
    objective.validate(n)?;
    let s0: Vec<f64> = (0..n)
        .map(|a| y0_base[a * SEIRV_COMPARTMENTS_PER_AGE])
        .collect();
    constraints.validate(&s0)?;

    let strategies: &[HeuristicStrategy] = if opt_config.multi_start {
        &[
            HeuristicStrategy::Uniform,
            HeuristicStrategy::OldestFirst,
            HeuristicStrategy::HighestContactFirst,
        ]
    } else {
        &[HeuristicStrategy::Uniform]
    };

    let hw = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let requested = if num_threads == 0 { hw } else { num_threads };

    let start_results: Vec<Result<AllocationResult>> = if strategies.len() > 1 && requested > 1 {
        let mut results = Vec::with_capacity(strategies.len());
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(strategies.len());
            for &strat in strategies {
                let model_ref = &model;
                handles.push(scope.spawn(move || -> Result<AllocationResult> {
                    let start = build_heuristic_allocation(params, constraints, strat)?;
                    run_pgd_from_start(
                        model_ref,
                        y0_base,
                        start,
                        objective,
                        constraints,
                        opt_config,
                        ode_config,
                    )
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => results.push(res),
                    Err(_) => results.push(Err(EpidemicError::ConvergenceFailure {
                        algorithm: "vaccine_opt::optimize_vaccine_allocation worker panicked",
                        iterations: 0,
                        residual: f64::NAN,
                    })),
                }
            }
        });
        results
    } else {
        let mut results = Vec::with_capacity(strategies.len());
        for &strat in strategies {
            let start = build_heuristic_allocation(params, constraints, strat)?;
            results.push(run_pgd_from_start(
                &model,
                y0_base,
                start,
                objective,
                constraints,
                opt_config,
                ode_config,
            ));
        }
        results
    };

    let mut best: Option<AllocationResult> = None;
    let mut total_iters = 0_usize;
    for res_item in start_results {
        let res = res_item?;
        total_iters += res.iterations;
        let better = match &best {
            None => true,
            Some(prev) => res.objective_value < prev.objective_value,
        };
        if better {
            best = Some(res);
        }
    }

    let mut winner = match best {
        Some(w) => w,
        None => {
            return Err(EpidemicError::ConvergenceFailure {
                algorithm: "vaccine_opt::optimize_vaccine_allocation",
                iterations: 0,
                residual: f64::NAN,
            });
        }
    };
    winner.iterations = total_iters;
    Ok(winner)
}

/// Solves the constrained age-targeted optimal vaccine allocation problem $\min_{v \in \mathcal{C}} J(v)$,
/// evaluating multi-start trajectories in parallel via `std::thread::scope`.
pub fn optimize_vaccine_allocation(
    params: &AgeSeirvParams,
    y0_base: &[f64],
    objective: &AllocationObjective,
    constraints: &AllocationConstraints,
    opt_config: &VaccineOptimizerConfig,
    ode_config: &Rk45Config,
) -> Result<AllocationResult> {
    optimize_vaccine_allocation_parallel(
        params,
        y0_base,
        objective,
        constraints,
        opt_config,
        ode_config,
        0,
    )
}

/// Evaluates no-vaccine, uniform, oldest-first, highest-contact-first, and optimal allocations
/// in parallel via `std::thread::scope` (`num_threads == 0` uses `available_parallelism`).
pub fn compare_allocation_strategies_parallel(
    params: &AgeSeirvParams,
    y0_base: &[f64],
    objective: &AllocationObjective,
    constraints: &AllocationConstraints,
    opt_config: &VaccineOptimizerConfig,
    ode_config: &Rk45Config,
    num_threads: usize,
) -> Result<StrategyComparison> {
    let model = AgeSeirvModel::new(params.clone())?;
    opt_config.validate()?;
    let n = params.num_groups();
    let expected_dim = n * SEIRV_COMPARTMENTS_PER_AGE;
    if y0_base.len() != expected_dim {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("y0_base len == {expected_dim}"),
            actual: format!("len == {}", y0_base.len()),
        });
    }
    objective.validate(n)?;
    let s0: Vec<f64> = (0..n)
        .map(|a| y0_base[a * SEIRV_COMPARTMENTS_PER_AGE])
        .collect();
    constraints.validate(&s0)?;

    let d_zero = vec![0.0; n];
    let d_unif = build_heuristic_allocation(params, constraints, HeuristicStrategy::Uniform)?;
    let d_old = build_heuristic_allocation(params, constraints, HeuristicStrategy::OldestFirst)?;
    let d_hc =
        build_heuristic_allocation(params, constraints, HeuristicStrategy::HighestContactFirst)?;

    let hw = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let requested = if num_threads == 0 { hw } else { num_threads };

    let (no_vaccine, uniform, oldest_first, highest_contact_first) = if requested > 1 {
        let model_ref = &model;
        let s0_ref = &s0;
        let fixed_doses = [d_zero, d_unif, d_old, d_hc];
        let mut results: Vec<Result<AllocationResult>> = Vec::with_capacity(4);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(4);
            for doses in fixed_doses {
                handles.push(scope.spawn(move || -> Result<AllocationResult> {
                    let mut scratch = VaccineOptScratch::new(model_ref);
                    let det = evaluate_detailed_with_scratch(
                        model_ref,
                        y0_base,
                        &doses,
                        objective,
                        ode_config,
                        &mut scratch,
                    )?;
                    build_allocation_result(doses, s0_ref, det, constraints, 0)
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => results.push(res),
                    Err(_) => results.push(Err(EpidemicError::ConvergenceFailure {
                        algorithm: "vaccine_opt::compare_allocation_strategies worker panicked",
                        iterations: 0,
                        residual: f64::NAN,
                    })),
                }
            }
        });
        let mut iter = results.into_iter();
        let r0 = iter.next().ok_or(EpidemicError::ConvergenceFailure {
            algorithm: "vaccine_opt::compare_allocation_strategies",
            iterations: 0,
            residual: f64::NAN,
        })??;
        let r1 = iter.next().ok_or(EpidemicError::ConvergenceFailure {
            algorithm: "vaccine_opt::compare_allocation_strategies",
            iterations: 0,
            residual: f64::NAN,
        })??;
        let r2 = iter.next().ok_or(EpidemicError::ConvergenceFailure {
            algorithm: "vaccine_opt::compare_allocation_strategies",
            iterations: 0,
            residual: f64::NAN,
        })??;
        let r3 = iter.next().ok_or(EpidemicError::ConvergenceFailure {
            algorithm: "vaccine_opt::compare_allocation_strategies",
            iterations: 0,
            residual: f64::NAN,
        })??;
        (r0, r1, r2, r3)
    } else {
        let mut scratch = VaccineOptScratch::new(&model);
        let mut eval_fixed = |doses: Vec<f64>| -> Result<AllocationResult> {
            let det = evaluate_detailed_with_scratch(
                &model,
                y0_base,
                &doses,
                objective,
                ode_config,
                &mut scratch,
            )?;
            build_allocation_result(doses, &s0, det, constraints, 0)
        };
        (
            eval_fixed(d_zero)?,
            eval_fixed(d_unif)?,
            eval_fixed(d_old)?,
            eval_fixed(d_hc)?,
        )
    };

    let optimal = optimize_vaccine_allocation_parallel(
        params,
        y0_base,
        objective,
        constraints,
        opt_config,
        ode_config,
        num_threads,
    )?;

    Ok(StrategyComparison {
        no_vaccine,
        uniform,
        oldest_first,
        highest_contact_first,
        optimal,
    })
}

/// Evaluates no-vaccine, uniform, oldest-first, highest-contact-first, and optimal allocations
/// under identical constraints and objective for policy benchmarking.
pub fn compare_allocation_strategies(
    params: &AgeSeirvParams,
    y0_base: &[f64],
    objective: &AllocationObjective,
    constraints: &AllocationConstraints,
    opt_config: &VaccineOptimizerConfig,
    ode_config: &Rk45Config,
) -> Result<StrategyComparison> {
    compare_allocation_strategies_parallel(
        params,
        y0_base,
        objective,
        constraints,
        opt_config,
        ode_config,
        0,
    )
}

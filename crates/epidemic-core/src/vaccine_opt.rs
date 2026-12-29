//! Optimal age-targeted vaccine allocation via continuous adjoint ODE gradients,
//! exact NGM spectral gradients, and $O(A \log A)$ capped-simplex projected gradient descent.

use crate::compartmental::{
    AgeSeirvModel, AgeSeirvParams, ContactScaling, SeirvCompartment, SEIRV_COMPARTMENTS_PER_AGE,
};
use crate::error::{EpidemicError, Result};
use crate::linalg::{dot_unrolled, neumaier_sum};
use crate::ngm::{age_seirv_ngm, reff_vaccine_gradient};
use crate::ode::{
    solve_rk45_with_workspace, DenseTrajectory, OdeSystem, Rk45Config, Rk45Workspace,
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

/// Exact $O(A \log A)$ Euclidean projection onto the capped simplex
/// $\mathcal{C} = \{x \in \mathbb{R}^A : 0 \le x_a \le u_a,\; \sum_a x_a \le B\}$.
pub fn project_capped_simplex(y: &[f64], upper_bounds: &[f64], budget: f64) -> Result<Vec<f64>> {
    if y.len() != upper_bounds.len() || y.is_empty() {
        return Err(EpidemicError::DimensionMismatch {
            expected: "matching non-empty y and upper_bounds".to_string(),
            actual: format!("y={}, u={}", y.len(), upper_bounds.len()),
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
        return Ok(vec![0.0; n]);
    }

    // Check unconstrained box projection (nu = 0).
    let x0: Vec<f64> = (0..n).map(|a| y[a].clamp(0.0, upper_bounds[a])).collect();
    if neumaier_sum(&x0) <= budget {
        return Ok(x0);
    }

    // Collect all unique piecewise-linear breakpoints {y_a, y_a - u_a} sorted descending.
    let mut bps = Vec::with_capacity(2 * n);
    for a in 0..n {
        if upper_bounds[a] > 0.0 {
            bps.push(y[a]);
            bps.push(y[a] - upper_bounds[a]);
        }
    }
    bps.sort_by(|a, b| b.total_cmp(a));
    bps.dedup();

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
    let mut hi = bps.len() - 1;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if eval_sum(bps[mid]) <= budget {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    // On (bps[hi], bps[lo]), active free & upper-saturated sets are strictly constant.
    // Using the shift-invariant formula x_a = (y_a - y_bar_free) + (B - sum_sat) / m_free
    // eliminates catastrophic cancellation when |y_a| >> u_a.
    let nu_mid = 0.5 * (bps[lo] + bps[hi]);
    let mut free_idx = Vec::with_capacity(n);
    let mut sat_u = Vec::with_capacity(n);
    let mut out = vec![0.0_f64; n];
    for a in 0..n {
        let u_a = upper_bounds[a];
        if u_a <= 0.0 {
            continue;
        }
        let val = y[a] - nu_mid;
        if val >= u_a {
            sat_u.push(u_a);
            out[a] = u_a;
        } else if val > 0.0 {
            free_idx.push(a);
        }
    }

    if !free_idx.is_empty() {
        let free_y: Vec<f64> = free_idx.iter().map(|&a| y[a]).collect();
        let y_bar = neumaier_sum(&free_y) / (free_idx.len() as f64);
        let rem_budget = (budget - neumaier_sum(&sat_u)).max(0.0);
        let avg_alloc = rem_budget / (free_idx.len() as f64);
        for &a in &free_idx {
            out[a] = ((y[a] - y_bar) + avg_alloc).clamp(0.0, upper_bounds[a]);
        }
        return Ok(out);
    }

    // Degenerate IEEE-754 tie case (|y_a| >> u_a so y_a - u_a == y_a collapsed onto a single
    // breakpoint, or all eligible y_a are equal): locate the exact jump breakpoint nu_jump where
    // the cumulative mass crosses `budget`, saturate coordinates strictly above nu_jump, and
    // water-fill the remaining budget across coordinates tied at nu_jump.
    out.fill(0.0);
    let nu_jump = if eval_sum(bps[hi]) <= budget {
        bps[hi]
    } else {
        bps[lo]
    };
    let mut strict_sat = Vec::with_capacity(n);
    let mut jump_idx = Vec::with_capacity(n);
    for a in 0..n {
        let u_a = upper_bounds[a];
        if u_a <= 0.0 {
            continue;
        }
        let at_jump = (y[a] - nu_jump).clamp(0.0, u_a);
        if at_jump > 0.0 {
            out[a] = at_jump;
            strict_sat.push(at_jump);
        } else if y[a] >= nu_jump {
            jump_idx.push(a);
        }
    }
    let mut rem = (budget - neumaier_sum(&strict_sat)).max(0.0);
    if !jump_idx.is_empty() && rem > 0.0 {
        jump_idx.sort_by(|&i, &j| upper_bounds[i].total_cmp(&upper_bounds[j]));
        let mut active = jump_idx.len();
        for &a in &jump_idx {
            let share = rem / (active as f64);
            let give = share.min(upper_bounds[a]);
            out[a] = give;
            rem = (rem - give).max(0.0);
            active -= 1;
        }
    }
    Ok(out)
}

/// Linear continuous adjoint ODE system $\dot{\psi} = -(\partial f / \partial y)^T \psi$
/// for the age-stratified SEIR-V dynamics, precomputing the transposed scaled contact matrix
/// so inner RHS calls perform contiguous 4x-unrolled dot products with zero heap allocations.
struct AdjointSeirvSystem<'a> {
    model: &'a AgeSeirvModel,
    forward_dense: &'a DenseTrajectory,
    /// Precomputed row-major $A \times A$ matrix with entry `(a, c) = q * u_c * C_{c, a}`.
    ut_ct_scaled: Vec<f64>,
}

impl<'a> AdjointSeirvSystem<'a> {
    fn new(model: &'a AgeSeirvModel, forward_dense: &'a DenseTrajectory) -> Self {
        let params = &model.params;
        let n = params.num_groups();
        let q = params.transmissibility;
        let c_data = params.contact_matrix.as_slice();
        let mut ut_ct_scaled = vec![0.0_f64; n * n];
        for a in 0..n {
            for c in 0..n {
                ut_ct_scaled[a * n + c] = q * params.susceptibility[c] * c_data[c * n + a];
            }
        }
        Self {
            model,
            forward_dense,
            ut_ct_scaled,
        }
    }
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

        // Stack-allocated fast path for A <= 32 (including canonical A = 16, expected = 128).
        let mut stack_y = [0.0_f64; 256];
        let mut stack_eff = [0.0_f64; 32];
        let mut stack_g = [0.0_f64; 32];
        let mut stack_lam = [0.0_f64; 32];
        let mut heap_y;
        let mut heap_eff;
        let mut heap_g;
        let mut heap_lam;

        let (y, eff_i, g_vec, lam_vec): (&mut [f64], &mut [f64], &mut [f64], &mut [f64]) =
            if n <= 32 {
                (
                    &mut stack_y[..expected],
                    &mut stack_eff[..n],
                    &mut stack_g[..n],
                    &mut stack_lam[..n],
                )
            } else {
                heap_y = vec![0.0_f64; expected];
                heap_eff = vec![0.0_f64; n];
                heap_g = vec![0.0_f64; n];
                heap_lam = vec![0.0_f64; n];
                (
                    &mut heap_y[..expected],
                    &mut heap_eff[..n],
                    &mut heap_g[..n],
                    &mut heap_lam[..n],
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

        for c in 0..n {
            let base = c * SEIRV_COMPARTMENTS_PER_AGE;
            let s_c = y[base];
            let v_c = y[base + 1];
            g_vec[c] = (psi[base + 2] - psi[base]) * s_c
                + one_minus_ves * (psi[base + 3] - psi[base + 1]) * v_c;

            let row = &c_data[c * n..(c + 1) * n];
            lam_vec[c] = q * params.susceptibility[c] * dot_unrolled(row, eff_i);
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

            let trans_sum = dot_unrolled(&self.ut_ct_scaled[a * n..(a + 1) * n], g_vec);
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

/// Internal detailed evaluation returning objective, gradient, deaths, infections, and post-vaccine Reff.
struct DetailedEval {
    objective: f64,
    gradient: Vec<f64>,
    total_deaths: f64,
    total_infections: f64,
    post_vaccine_reff: f64,
}

fn evaluate_detailed_with_workspace(
    model: &AgeSeirvModel,
    y0_base: &[f64],
    doses: &[f64],
    objective: &AllocationObjective,
    ode_config: &Rk45Config,
    rk45_ws: &mut Rk45Workspace,
) -> Result<DetailedEval> {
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

    let mut s0_base = Vec::with_capacity(n);
    let mut v0_base = Vec::with_capacity(n);
    let mut y0 = y0_base.to_vec();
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
        s0_base.push(s_a);
        v0_base.push(v_a);
        y0[base] = s_a - d_clamped;
        y0[base + 1] = v_a + d_clamped;
    }

    if let AllocationObjective::MinimizeReff = objective {
        let (reff, grad) = reff_vaccine_gradient(params, &s0_base, &v0_base, doses)?;
        return Ok(DetailedEval {
            objective: reff,
            gradient: grad,
            total_deaths: 0.0,
            total_infections: 0.0,
            post_vaccine_reff: reff,
        });
    }

    let horizon = objective.horizon().unwrap_or(365.0);
    let fwd =
        solve_rk45_with_workspace(model, (0.0, horizon), &y0, None, ode_config, true, rk45_ws)?;
    let dense = match fwd.dense.as_ref() {
        Some(d) => d,
        None => {
            return Err(EpidemicError::ConvergenceFailure {
                algorithm: "vaccine_opt::evaluate_detailed (missing dense output)",
                iterations: 0,
                residual: f64::NAN,
            });
        }
    };
    let y_end = match fwd.y.last() {
        Some(y) => y,
        None => {
            return Err(EpidemicError::ConvergenceFailure {
                algorithm: "vaccine_opt::evaluate_detailed (empty ODE solution)",
                iterations: 0,
                residual: f64::NAN,
            });
        }
    };

    let mut deaths_by_age = Vec::with_capacity(n);
    let mut inf_by_age = Vec::with_capacity(n);
    for (a, &pop_a) in params.population.iter().enumerate() {
        let base = a * SEIRV_COMPARTMENTS_PER_AGE;
        deaths_by_age.push(y_end[base + 7]);
        inf_by_age.push((pop_a - y_end[base] - y_end[base + 1]).max(0.0));
    }
    let total_deaths = neumaier_sum(&deaths_by_age);
    let total_infections = neumaier_sum(&inf_by_age);

    let mut psi_t = vec![0.0_f64; expected_dim];
    let obj_val = match objective {
        AllocationObjective::MinimizeDeaths { .. } => {
            for a in 0..n {
                psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Dead)] = 1.0;
            }
            total_deaths
        }
        AllocationObjective::MinimizeYll {
            life_expectancy, ..
        } => {
            let mut terms = Vec::with_capacity(n);
            for a in 0..n {
                psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Dead)] = life_expectancy[a];
                terms.push(life_expectancy[a] * deaths_by_age[a]);
            }
            neumaier_sum(&terms)
        }
        AllocationObjective::MinimizeInfections { .. } => {
            for a in 0..n {
                psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)] = -1.0;
                psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Vaccinated)] = -1.0;
            }
            total_infections
        }
        AllocationObjective::MinimizeEconomicLoss {
            vsl_by_age,
            infection_cost_by_age,
            ..
        } => {
            let mut terms = Vec::with_capacity(n);
            for a in 0..n {
                psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Dead)] = vsl_by_age[a];
                psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)] =
                    -infection_cost_by_age[a];
                psi_t[AgeSeirvModel::state_index(a, SeirvCompartment::Vaccinated)] =
                    -infection_cost_by_age[a];
                terms.push(
                    vsl_by_age[a] * deaths_by_age[a] + infection_cost_by_age[a] * inf_by_age[a],
                );
            }
            neumaier_sum(&terms)
        }
        AllocationObjective::MinimizeReff => {
            return Err(EpidemicError::InvalidParameter {
                name: "objective",
                value: 0.0,
                reason: "MinimizeReff is handled directly without ODE integration",
            });
        }
    };

    // Integrate linear adjoint system backward from horizon to 0.0 reusing rk45_ws.
    let adj_sys = AdjointSeirvSystem::new(model, dense);
    let bwd = solve_rk45_with_workspace(
        &adj_sys,
        (horizon, 0.0),
        &psi_t,
        None,
        ode_config,
        false,
        rk45_ws,
    )?;
    let psi_0 = match bwd.y.last() {
        Some(p) => p,
        None => {
            return Err(EpidemicError::ConvergenceFailure {
                algorithm: "vaccine_opt::evaluate_detailed (empty adjoint solution)",
                iterations: 0,
                residual: f64::NAN,
            });
        }
    };

    let mut gradient = Vec::with_capacity(n);
    for a in 0..n {
        let base = a * SEIRV_COMPARTMENTS_PER_AGE;
        gradient.push(psi_0[base + 1] - psi_0[base]);
    }

    let s_post: Vec<f64> = (0..n).map(|a| y0[a * SEIRV_COMPARTMENTS_PER_AGE]).collect();
    let v_post: Vec<f64> = (0..n)
        .map(|a| y0[a * SEIRV_COMPARTMENTS_PER_AGE + 1])
        .collect();
    let post_vaccine_reff = age_seirv_ngm(params, &s_post, &v_post)?.spectral_radius;

    Ok(DetailedEval {
        objective: obj_val,
        gradient,
        total_deaths,
        total_infections,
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
    let mut rk45_ws = Rk45Workspace::with_capacity(model.dim());
    evaluate_detailed_with_workspace(&model, y0_base, doses, objective, ode_config, &mut rk45_ws)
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
/// preventing premature termination when objective gradients are very small (e.g. `MinimizeReff`).
fn compute_scaled_kkt_residual(
    v: &[f64],
    grad: &[f64],
    constraints: &AllocationConstraints,
) -> Result<f64> {
    let grad_inf = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
    if grad_inf <= 1e-30 {
        return Ok(0.0);
    }
    let budget_scale = constraints.total_budget.max(1.0);
    let step_scale = budget_scale / grad_inf;
    let trial: Vec<f64> = v
        .iter()
        .zip(grad.iter())
        .map(|(&vi, &gi)| vi - step_scale * gi)
        .collect();
    let proj = project_capped_simplex(&trial, &constraints.upper_bounds, constraints.total_budget)?;
    let max_diff = proj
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
/// reusing a single [`Rk45Workspace`] and `y_cand` scratch buffer across all iterations.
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
    let mut rk45_ws = Rk45Workspace::with_capacity(model.dim());
    let s0: Vec<f64> = (0..n)
        .map(|a| y0_base[a * SEIRV_COMPARTMENTS_PER_AGE])
        .collect();
    let mut v =
        project_capped_simplex(&v_init, &constraints.upper_bounds, constraints.total_budget)?;
    let mut eval =
        evaluate_detailed_with_workspace(model, y0_base, &v, objective, ode_config, &mut rk45_ws)?;
    let mut iters = 0_usize;

    let grad_inf = eval
        .gradient
        .iter()
        .map(|g| g.abs())
        .fold(0.0_f64, f64::max);
    if grad_inf <= 1e-30 {
        return build_allocation_result(v, &s0, eval, constraints, 0);
    }

    let base_scale = constraints.total_budget.max(1.0) / grad_inf;
    let alpha_min = 1e-12 * base_scale;
    let alpha_max = 1e6 * base_scale;
    let mut alpha = 0.25 * base_scale;
    let mut y_cand = vec![0.0_f64; n];

    for iter in 1..=opt_config.max_iter {
        let kkt_scaled = compute_scaled_kkt_residual(&v, &eval.gradient, constraints)?;
        if kkt_scaled <= opt_config.kkt_tol {
            break;
        }
        iters = iter;

        let mut step_alpha = alpha.clamp(alpha_min, alpha_max);
        let mut accepted = false;
        let mut best_v = v.clone();
        let mut best_eval_opt: Option<DetailedEval> = None;

        for _ in 0..opt_config.max_backtracks {
            for a in 0..n {
                y_cand[a] = v[a] - step_alpha * eval.gradient[a];
            }
            let v_trial = project_capped_simplex(
                &y_cand,
                &constraints.upper_bounds,
                constraints.total_budget,
            )?;

            let mut dir_dot_g = 0.0_f64;
            let mut step_inf = 0.0_f64;
            for a in 0..n {
                let d_a = v_trial[a] - v[a];
                dir_dot_g += eval.gradient[a] * d_a;
                step_inf = step_inf.max(d_a.abs());
            }

            if step_inf <= 1e-13 * constraints.total_budget.max(1.0) {
                break;
            }

            let trial_eval = evaluate_detailed_with_workspace(
                model,
                y0_base,
                &v_trial,
                objective,
                ode_config,
                &mut rk45_ws,
            )?;
            if trial_eval.objective <= eval.objective + opt_config.armijo_c1 * dir_dot_g {
                best_v = v_trial;
                best_eval_opt = Some(trial_eval);
                accepted = true;
                break;
            }
            step_alpha *= opt_config.backtrack_factor;
        }

        if !accepted {
            break;
        }

        if let Some(new_eval) = best_eval_opt {
            let mut dv_dv = 0.0_f64;
            let mut dv_dg = 0.0_f64;
            for a in 0..n {
                let dv = best_v[a] - v[a];
                let dg = new_eval.gradient[a] - eval.gradient[a];
                dv_dv += dv * dv;
                dv_dg += dv * dg;
            }
            if dv_dg > 1e-30 * dv_dv.max(1.0) {
                alpha = (dv_dv / dv_dg).clamp(alpha_min, alpha_max);
            } else {
                alpha = (step_alpha * 1.5).clamp(alpha_min, alpha_max);
            }
            let obj_rel_change =
                (eval.objective - new_eval.objective).abs() / eval.objective.abs().max(1.0);
            v = best_v;
            eval = new_eval;
            if obj_rel_change <= 1e-13
                && compute_scaled_kkt_residual(&v, &eval.gradient, constraints)?
                    <= opt_config.kkt_tol
            {
                break;
            }
        }
    }

    build_allocation_result(v, &s0, eval, constraints, iters)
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
                    let mut ws = Rk45Workspace::with_capacity(model_ref.dim());
                    let det = evaluate_detailed_with_workspace(
                        model_ref, y0_base, &doses, objective, ode_config, &mut ws,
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
        let mut ws = Rk45Workspace::with_capacity(model.dim());
        let mut eval_fixed = |doses: Vec<f64>| -> Result<AllocationResult> {
            let det = evaluate_detailed_with_workspace(
                &model, y0_base, &doses, objective, ode_config, &mut ws,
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

//! Compartmental epidemic models: homogeneous SIR, SEIR, and 16-age-group POLYMOD SEIR-V
//! with multi-core (`std::thread::scope`) parameter-uncertainty ensembles.

use crate::error::{EpidemicError, Result};
use crate::linalg::{dot_unrolled, neumaier_sum, quantile_sorted, Matrix, WelfordStats};
use crate::ngm::age_seirv_ngm;
use crate::ode::{
    solve_rk45_flat_with_workspace, OdeSolution, OdeSystem, Rk45Config, Rk45Workspace,
};
use crate::rng::Xoshiro256PlusPlus;

/// Canonical 16 five-year POLYMOD age-group labels (`0-4` through `75+`).
pub const POLYMOD_AGE_LABELS_16: [&str; 16] = [
    "0-4", "5-9", "10-14", "15-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
    "55-59", "60-64", "65-69", "70-74", "75+",
];

/// Number of compartments per age stratum in [`AgeSeirvModel`]:
/// `(S, V, E, E_v, I, I_v, R, D)`.
pub const SEIRV_COMPARTMENTS_PER_AGE: usize = 8;

/// Compartment offset indices within each age stratum block of size 8.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeirvCompartment {
    /// Unvaccinated susceptible $S_a$.
    Susceptible = 0,
    /// Vaccinated susceptible $V_a$.
    Vaccinated = 1,
    /// Unvaccinated exposed $E_a$.
    Exposed = 2,
    /// Vaccinated breakthrough exposed $E_a^V$.
    ExposedVaccinated = 3,
    /// Unvaccinated infectious $I_a$.
    Infectious = 4,
    /// Vaccinated breakthrough infectious $I_a^V$.
    InfectiousVaccinated = 5,
    /// Recovered $R_a$.
    Recovered = 6,
    /// Cumulative deaths $D_a$.
    Dead = 7,
}

/// Parameters for the homogeneous 3-compartment SIR model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SirParams {
    /// Transmission rate $\beta > 0$ ($\mathrm{day}^{-1}$).
    pub beta: f64,
    /// Recovery rate $\gamma > 0$ ($\mathrm{day}^{-1}$).
    pub gamma: f64,
    /// Constant total population $N > 0$.
    pub population: f64,
}

impl SirParams {
    /// Validates positivity and finiteness of SIR parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "beta",
                value: self.beta,
                reason: "beta must be finite and >= 0",
            });
        }
        if !self.gamma.is_finite() || self.gamma <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "gamma",
                value: self.gamma,
                reason: "gamma must be finite and > 0",
            });
        }
        if !self.population.is_finite() || self.population <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "population",
                value: self.population,
                reason: "population must be finite and > 0",
            });
        }
        Ok(())
    }

    /// Exact basic reproduction number $\mathcal{R}_0 = \beta / \gamma$.
    pub fn r0(&self) -> f64 {
        self.beta / self.gamma
    }
}

/// Homogeneous SIR ODE system (`y = [S, I, R]`).
#[derive(Debug, Clone, Copy)]
pub struct SirModel {
    /// Model parameters.
    pub params: SirParams,
}

impl OdeSystem for SirModel {
    fn dim(&self) -> usize {
        3
    }

    fn rhs(&self, _t: f64, y: &[f64], dydt: &mut [f64]) -> Result<()> {
        if y.len() != 3 || dydt.len() != 3 {
            return Err(EpidemicError::DimensionMismatch {
                expected: "len == 3".to_string(),
                actual: format!("y={}, dydt={}", y.len(), dydt.len()),
            });
        }
        let s = y[0];
        let i = y[1];
        let inf = self.params.beta * s * i / self.params.population;
        let rec = self.params.gamma * i;
        dydt[0] = -inf;
        dydt[1] = inf - rec;
        dydt[2] = rec;
        Ok(())
    }
}

/// Solves the exact analytical SIR final-size equation for $(S_\infty, R_\infty)$ given $(S_0, I_0, R_0)$.
pub fn sir_final_size(params: &SirParams, s0: f64, i0: f64, r0_init: f64) -> Result<(f64, f64)> {
    params.validate()?;
    for (name, val) in [("s0", s0), ("i0", i0), ("r0_init", r0_init)] {
        if !val.is_finite() || val < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name,
                value: val,
                reason: "initial compartment must be finite and >= 0",
            });
        }
    }
    let total = s0 + i0 + r0_init;
    let n = params.population;
    if (total - n).abs() > 1e-6 * n.max(1.0) {
        return Err(EpidemicError::NonConservation {
            max_drift: (total - n).abs() / n,
            tolerance: 1e-6,
        });
    }
    if s0 == 0.0 || i0 == 0.0 || params.beta == 0.0 {
        return Ok((s0, r0_init + i0));
    }

    let r0 = params.r0();
    let k = r0 / n;
    let active0 = s0 + i0;

    // Solve g(s) = s - s0 * exp(-k * (active0 - s)) = 0 on (0, s0).
    let eval_g = |s: f64| -> (f64, f64) {
        let e = s0 * (-k * (active0 - s)).exp();
        (s - e, 1.0 - k * e)
    };

    let mut lo = 0.0_f64;
    let mut hi = s0;
    let mut s = 0.5 * (lo + hi);

    for _ in 0..100 {
        let (g, gp) = eval_g(s);
        if g.abs() <= 1e-15 * n {
            break;
        }
        if g < 0.0 {
            lo = s;
        } else {
            hi = s;
        }
        let next = if gp.abs() > 1e-15 {
            let cand = s - g / gp;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - s).abs() <= 1e-15 * n.max(1.0) || (hi - lo) <= 1e-15 * n.max(1.0) {
            s = next;
            break;
        }
        s = next;
    }

    Ok((s, n - s))
}

/// Parameters for the homogeneous 4-compartment SEIR model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeirParams {
    /// Transmission rate $\beta > 0$ ($\mathrm{day}^{-1}$).
    pub beta: f64,
    /// Latent progression rate $\sigma > 0$ ($\mathrm{day}^{-1}$, mean latent period $1/\sigma$).
    pub sigma: f64,
    /// Recovery rate $\gamma > 0$ ($\mathrm{day}^{-1}$, mean infectious period $1/\gamma$).
    pub gamma: f64,
    /// Constant total population $N > 0$.
    pub population: f64,
}

impl SeirParams {
    /// Validates SEIR parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "beta",
                value: self.beta,
                reason: "beta must be finite and >= 0",
            });
        }
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "sigma",
                value: self.sigma,
                reason: "sigma must be finite and > 0",
            });
        }
        if !self.gamma.is_finite() || self.gamma <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "gamma",
                value: self.gamma,
                reason: "gamma must be finite and > 0",
            });
        }
        if !self.population.is_finite() || self.population <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "population",
                value: self.population,
                reason: "population must be finite and > 0",
            });
        }
        Ok(())
    }

    /// Exact basic reproduction number $\mathcal{R}_0 = \beta / \gamma$.
    pub fn r0(&self) -> f64 {
        self.beta / self.gamma
    }

    /// Exact initial exponential epidemic growth rate $r$ solving $r^2 + (\sigma + \gamma) r + \sigma \gamma (1 - \mathcal{R}_0) = 0$.
    pub fn growth_rate(&self) -> f64 {
        let disc = (self.sigma - self.gamma).powi(2) + 4.0 * self.sigma * self.gamma * self.r0();
        0.5 * (-(self.sigma + self.gamma) + disc.sqrt())
    }
}

/// Homogeneous SEIR ODE system (`y = [S, E, I, R]`).
#[derive(Debug, Clone, Copy)]
pub struct SeirModel {
    /// Model parameters.
    pub params: SeirParams,
}

impl OdeSystem for SeirModel {
    fn dim(&self) -> usize {
        4
    }

    fn rhs(&self, _t: f64, y: &[f64], dydt: &mut [f64]) -> Result<()> {
        if y.len() != 4 || dydt.len() != 4 {
            return Err(EpidemicError::DimensionMismatch {
                expected: "len == 4".to_string(),
                actual: format!("y={}, dydt={}", y.len(), dydt.len()),
            });
        }
        let s = y[0];
        let e = y[1];
        let i = y[2];
        let inf = self.params.beta * s * i / self.params.population;
        let prog = self.params.sigma * e;
        let rec = self.params.gamma * i;
        dydt[0] = -inf;
        dydt[1] = inf - prog;
        dydt[2] = prog - rec;
        dydt[3] = rec;
        Ok(())
    }
}

/// Denominator convention used inside the age-stratified force of infection $\lambda_a(t)$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContactScaling {
    /// Standard POLYMOD / Bubar et al. (2021) convention dividing by fixed stratum size $N_b$.
    #[default]
    FixedPopulation,
    /// Dynamic living-population convention dividing by $\max(N_b - D_b(t), \epsilon)$.
    LivingPopulation,
}

/// Time-varying per-capita susceptible vaccination schedule $\phi_a(t)$ ($\mathrm{day}^{-1}$).
#[derive(Debug, Clone, PartialEq)]
pub enum VaccinationSchedule {
    /// No ongoing vaccination during integration (initial vaccinated state $V_a(0)$ may still be non-zero).
    None,
    /// Constant per-capita vaccination rates $\phi_a \ge 0$ for each age stratum over `[t_start, t_end]`.
    ConstantWindow {
        /// Campaign start day (inclusive).
        t_start: f64,
        /// Campaign end day (exclusive).
        t_end: f64,
        /// Per-capita rate $\phi_a \ge 0$ per age group.
        rates: Vec<f64>,
    },
    /// Piecewise-constant daily/interval schedule `(time_knots, rate_matrix[interval][age])`.
    PiecewiseConstant {
        /// Monotonic interval boundary times of length `K + 1`.
        knots: Vec<f64>,
        /// Per-interval age-specific vaccination rates (`K` vectors each of length `A`).
        interval_rates: Vec<Vec<f64>>,
    },
}

impl VaccinationSchedule {
    /// Validates schedule dimensions and rate non-negativity for `num_groups` age strata.
    pub fn validate(&self, num_groups: usize) -> Result<()> {
        match self {
            Self::None => Ok(()),
            Self::ConstantWindow {
                t_start,
                t_end,
                rates,
            } => {
                if !t_start.is_finite() || !t_end.is_finite() || t_end < t_start {
                    return Err(EpidemicError::InvalidTimeSpan {
                        t0: *t_start,
                        t1: *t_end,
                    });
                }
                if rates.len() != num_groups {
                    return Err(EpidemicError::DimensionMismatch {
                        expected: format!("rates len == {num_groups}"),
                        actual: format!("len == {}", rates.len()),
                    });
                }
                for &r in rates {
                    if !r.is_finite() || r < 0.0 {
                        return Err(EpidemicError::InvalidParameter {
                            name: "vaccination.rates",
                            value: r,
                            reason: "vaccination rate must be finite and >= 0",
                        });
                    }
                }
                Ok(())
            }
            Self::PiecewiseConstant {
                knots,
                interval_rates,
            } => {
                if knots.len() < 2 || interval_rates.len() + 1 != knots.len() {
                    return Err(EpidemicError::DimensionMismatch {
                        expected: "knots.len() == interval_rates.len() + 1 >= 2".to_string(),
                        actual: format!(
                            "knots={}, intervals={}",
                            knots.len(),
                            interval_rates.len()
                        ),
                    });
                }
                for i in 0..knots.len() {
                    if !knots[i].is_finite() {
                        return Err(EpidemicError::NonFiniteValue {
                            context: "VaccinationSchedule::PiecewiseConstant knots",
                        });
                    }
                    if i > 0 && knots[i] <= knots[i - 1] {
                        return Err(EpidemicError::InvalidTimeSpan {
                            t0: knots[i - 1],
                            t1: knots[i],
                        });
                    }
                }
                for row in interval_rates {
                    if row.len() != num_groups {
                        return Err(EpidemicError::DimensionMismatch {
                            expected: format!("interval rate len == {num_groups}"),
                            actual: format!("len == {}", row.len()),
                        });
                    }
                    for &r in row {
                        if !r.is_finite() || r < 0.0 {
                            return Err(EpidemicError::InvalidParameter {
                                name: "vaccination.interval_rates",
                                value: r,
                                reason: "vaccination rate must be finite and >= 0",
                            });
                        }
                    }
                }
                Ok(())
            }
        }
    }

    /// Evaluates per-capita vaccination rate $\phi_a(t)$ at time `t` for age group `age`.
    #[inline]
    pub fn rate_at(&self, t: f64, age: usize) -> f64 {
        match self.rates_slice_at(t) {
            Some(rates) => rates[age],
            None => 0.0,
        }
    }

    /// Returns the active age-stratified vaccination rate slice at time `t`, or `None` if all rates are zero.
    #[inline]
    pub fn rates_slice_at(&self, t: f64) -> Option<&[f64]> {
        match self {
            Self::None => None,
            Self::ConstantWindow {
                t_start,
                t_end,
                rates,
            } => {
                if t >= *t_start && t < *t_end {
                    Some(rates.as_slice())
                } else {
                    None
                }
            }
            Self::PiecewiseConstant {
                knots,
                interval_rates,
            } => {
                if t < knots[0] || t >= knots[knots.len() - 1] {
                    return None;
                }
                let pos = knots.partition_point(|&k| k <= t);
                let idx = pos.saturating_sub(1).min(interval_rates.len() - 1);
                Some(interval_rates[idx].as_slice())
            }
        }
    }
}

/// Vaccine efficacy triplet (Halloran et al., 1999; Bubar et al., 2021).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VaccineEfficacy {
    /// Efficacy against susceptibility / infection $\mathrm{ve}_S \in [0, 1]$.
    pub ve_susceptibility: f64,
    /// Efficacy against onward infectiousness of breakthrough cases $\mathrm{ve}_I \in [0, 1]$.
    pub ve_infectiousness: f64,
    /// Efficacy against severe mortality of breakthrough cases $\mathrm{ve}_D \in [0, 1]$.
    pub ve_mortality: f64,
}

impl VaccineEfficacy {
    /// Validates that all three efficacies lie in `[0.0, 1.0]`.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("ve_susceptibility", self.ve_susceptibility),
            ("ve_infectiousness", self.ve_infectiousness),
            ("ve_mortality", self.ve_mortality),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(EpidemicError::InvalidParameter {
                    name,
                    value: val,
                    reason: "vaccine efficacy must be finite and in [0, 1]",
                });
            }
        }
        Ok(())
    }
}

/// Complete parameterization of an $A$-age-group contact-matrix SEIR-V model.
#[derive(Debug, Clone, PartialEq)]
pub struct AgeSeirvParams {
    /// Stratum population counts $N_a > 0$ (length $A$).
    pub population: Vec<f64>,
    /// Contact matrix $C \in \mathbb{R}_{\ge 0}^{A \times A}$ (mean daily contacts of group $a$ with group $b$).
    pub contact_matrix: Matrix,
    /// Baseline transmissibility per infectious contact $q \ge 0$.
    pub transmissibility: f64,
    /// Age-specific relative susceptibility $u_a > 0$ (length $A$).
    pub susceptibility: Vec<f64>,
    /// Age-specific latent progression rates $\sigma_a > 0$ (length $A$).
    pub sigma: Vec<f64>,
    /// Age-specific infectious removal rates $\gamma_a > 0$ (length $A$).
    pub gamma: Vec<f64>,
    /// Age-specific unvaccinated infection fatality ratios $\mathrm{ifr}_a \in [0, 1]$ (length $A$).
    pub ifr: Vec<f64>,
    /// Vaccine protection parameters $(\mathrm{ve}_S, \mathrm{ve}_I, \mathrm{ve}_D)$.
    pub vaccine_efficacy: VaccineEfficacy,
    /// Vaccine immunity waning rate $\omega_V \ge 0$ ($\mathrm{day}^{-1}$).
    pub waning_vaccine: f64,
    /// Infection-acquired immunity waning rate $\omega_R \ge 0$ ($\mathrm{day}^{-1}$).
    pub waning_recovered: f64,
    /// Ongoing vaccination rate schedule $\phi_a(t)$.
    pub vaccination: VaccinationSchedule,
    /// Force-of-infection denominator scaling convention.
    pub contact_scaling: ContactScaling,
}

impl AgeSeirvParams {
    /// Returns the number of age strata $A$.
    pub fn num_groups(&self) -> usize {
        self.population.len()
    }

    /// Validates all parameter shapes, positivity, probability bounds, and contact matrix entries.
    pub fn validate(&self) -> Result<()> {
        let n = self.population.len();
        if n == 0 {
            return Err(EpidemicError::InvalidParameter {
                name: "population",
                value: 0.0,
                reason: "at least one age group is required",
            });
        }
        if self.contact_matrix.shape() != (n, n) {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("{n}x{n} contact matrix"),
                actual: format!(
                    "{}x{}",
                    self.contact_matrix.rows(),
                    self.contact_matrix.cols()
                ),
            });
        }
        for (name, len) in [
            ("susceptibility", self.susceptibility.len()),
            ("sigma", self.sigma.len()),
            ("gamma", self.gamma.len()),
            ("ifr", self.ifr.len()),
        ] {
            if len != n {
                return Err(EpidemicError::DimensionMismatch {
                    expected: format!("{name} len == {n}"),
                    actual: format!("len == {len}"),
                });
            }
        }
        if !self.transmissibility.is_finite() || self.transmissibility < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "transmissibility",
                value: self.transmissibility,
                reason: "transmissibility must be finite and >= 0",
            });
        }
        if !self.waning_vaccine.is_finite() || self.waning_vaccine < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "waning_vaccine",
                value: self.waning_vaccine,
                reason: "waning_vaccine must be finite and >= 0",
            });
        }
        if !self.waning_recovered.is_finite() || self.waning_recovered < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "waning_recovered",
                value: self.waning_recovered,
                reason: "waning_recovered must be finite and >= 0",
            });
        }
        self.vaccine_efficacy.validate()?;
        self.vaccination.validate(n)?;
        for &pop in &self.population {
            if !pop.is_finite() || pop <= 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name: "population",
                    value: pop,
                    reason: "every stratum population must be finite and > 0",
                });
            }
        }
        for &u in &self.susceptibility {
            if !u.is_finite() || u < 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name: "susceptibility",
                    value: u,
                    reason: "susceptibility must be finite and >= 0",
                });
            }
        }
        for &s in &self.sigma {
            if !s.is_finite() || s <= 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name: "sigma",
                    value: s,
                    reason: "sigma must be finite and > 0",
                });
            }
        }
        for &g in &self.gamma {
            if !g.is_finite() || g <= 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name: "gamma",
                    value: g,
                    reason: "gamma must be finite and > 0",
                });
            }
        }
        for &ifr in &self.ifr {
            if !ifr.is_finite() || !(0.0..=1.0).contains(&ifr) {
                return Err(EpidemicError::InvalidParameter {
                    name: "ifr",
                    value: ifr,
                    reason: "IFR must be finite and in [0, 1]",
                });
            }
        }
        if self
            .contact_matrix
            .as_slice()
            .iter()
            .any(|&c| !c.is_finite() || c < 0.0)
        {
            return Err(EpidemicError::InvalidParameter {
                name: "contact_matrix",
                value: -1.0,
                reason: "contact matrix entries must be finite and >= 0",
            });
        }
        Ok(())
    }

    /// Computes effective infectious prevalence ratio $(I_b + (1-\mathrm{ve}_I) I_b^V) / \tilde{N}_b$
    /// into `buf` (length $A$) using fixed-width 8-compartment blocks (zero per-compartment bounds checks).
    #[inline]
    pub(crate) fn effective_infectious_ratios(&self, y: &[f64], buf: &mut [f64]) {
        let one_minus_vei = 1.0 - self.vaccine_efficacy.ve_infectiousness;
        let (y_blocks, _) = y.as_chunks::<SEIRV_COMPARTMENTS_PER_AGE>();
        match self.contact_scaling {
            ContactScaling::FixedPopulation => {
                for ((slot, blk), &pop_b) in buf
                    .iter_mut()
                    .zip(y_blocks.iter())
                    .zip(self.population.iter())
                {
                    *slot = (blk[4] + one_minus_vei * blk[5]) / pop_b;
                }
            }
            ContactScaling::LivingPopulation => {
                for ((slot, blk), &pop_b) in buf
                    .iter_mut()
                    .zip(y_blocks.iter())
                    .zip(self.population.iter())
                {
                    let denom = (pop_b - blk[7]).max(1e-12 * pop_b);
                    *slot = (blk[4] + one_minus_vei * blk[5]) / denom;
                }
            }
        }
    }
}

/// Age-stratified SEIR-V ODE system of state dimension $8A$, pre-flattening any
/// piecewise-constant vaccination schedules into a contiguous `Vec<f64>` buffer so inner
/// RK45 evaluations perform zero nested-vector indirections or heap allocations.
#[derive(Debug, Clone)]
pub struct AgeSeirvModel {
    /// Validated model parameters.
    pub params: AgeSeirvParams,
    flat_vacc_knots: Vec<f64>,
    flat_vacc_rates: Vec<f64>,
}

impl AgeSeirvModel {
    /// Constructs a validated [`AgeSeirvModel`].
    pub fn new(params: AgeSeirvParams) -> Result<Self> {
        params.validate()?;
        let (flat_vacc_knots, flat_vacc_rates) = Self::flatten_schedule(&params);
        Ok(Self {
            params,
            flat_vacc_knots,
            flat_vacc_rates,
        })
    }

    fn flatten_schedule(params: &AgeSeirvParams) -> (Vec<f64>, Vec<f64>) {
        match &params.vaccination {
            VaccinationSchedule::PiecewiseConstant {
                knots,
                interval_rates,
            } => {
                let n = params.num_groups();
                let mut flat = Vec::with_capacity(interval_rates.len() * n);
                for row in interval_rates {
                    flat.extend_from_slice(row);
                }
                (knots.clone(), flat)
            }
            _ => (Vec::new(), Vec::new()),
        }
    }

    /// Returns the active age-stratified vaccination rate slice at time `t` from contiguous flat storage.
    #[inline]
    pub(crate) fn active_vacc_rates_at(&self, t: f64) -> Option<&[f64]> {
        match &self.params.vaccination {
            VaccinationSchedule::None => None,
            VaccinationSchedule::ConstantWindow {
                t_start,
                t_end,
                rates,
            } => {
                if t >= *t_start && t < *t_end {
                    Some(rates.as_slice())
                } else {
                    None
                }
            }
            VaccinationSchedule::PiecewiseConstant { .. } => {
                let knots = &self.flat_vacc_knots;
                if knots.len() < 2 || t < knots[0] || t >= knots[knots.len() - 1] {
                    return None;
                }
                let n = self.params.num_groups();
                let n_intervals = knots.len() - 1;
                let pos = knots.partition_point(|&k| k <= t);
                let idx = pos.saturating_sub(1).min(n_intervals - 1);
                Some(&self.flat_vacc_rates[idx * n..(idx + 1) * n])
            }
        }
    }

    /// Computes flat state index for `(age_group, compartment)`.
    pub const fn state_index(age: usize, comp: SeirvCompartment) -> usize {
        age * SEIRV_COMPARTMENTS_PER_AGE + (comp as usize)
    }

    /// Evaluates total instantaneous incidence rate $\sum_a \lambda_a (S_a + (1 - \mathrm{ve}_S) V_a)$ at state `y`.
    pub fn instantaneous_incidence(&self, y: &[f64]) -> Result<f64> {
        let n = self.params.num_groups();
        if y.len() != n * SEIRV_COMPARTMENTS_PER_AGE {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("len == {}", n * SEIRV_COMPARTMENTS_PER_AGE),
                actual: format!("len == {}", y.len()),
            });
        }
        let mut stack_eff = [0.0_f64; 32];
        let mut stack_terms = [0.0_f64; 32];
        let mut heap_eff;
        let mut heap_terms;
        let (eff_i, terms): (&mut [f64], &mut [f64]) = if n <= 32 {
            (&mut stack_eff[..n], &mut stack_terms[..n])
        } else {
            heap_eff = vec![0.0_f64; n];
            heap_terms = vec![0.0_f64; n];
            (&mut heap_eff[..n], &mut heap_terms[..n])
        };
        self.params.effective_infectious_ratios(y, eff_i);
        let c_data = self.params.contact_matrix.as_slice();
        let q = self.params.transmissibility;
        let one_minus_ves = 1.0 - self.params.vaccine_efficacy.ve_susceptibility;
        for a in 0..n {
            let row = &c_data[a * n..(a + 1) * n];
            let mix = dot_unrolled(row, eff_i);
            let lam_a = q * self.params.susceptibility[a] * mix;
            let base = a * SEIRV_COMPARTMENTS_PER_AGE;
            let s_a = y[base + SeirvCompartment::Susceptible as usize];
            let v_a = y[base + SeirvCompartment::Vaccinated as usize];
            terms[a] = lam_a * (s_a + one_minus_ves * v_a);
        }
        Ok(neumaier_sum(terms))
    }

    /// Computes the maximum relative population conservation drift across all strata and time points.
    pub fn max_conservation_drift(&self, solution: &OdeSolution) -> Result<f64> {
        let n = self.params.num_groups();
        let expected_dim = n * SEIRV_COMPARTMENTS_PER_AGE;
        let mut max_drift = 0.0_f64;
        for state in &solution.y {
            if state.len() != expected_dim {
                return Err(EpidemicError::DimensionMismatch {
                    expected: format!("state len == {expected_dim}"),
                    actual: format!("len == {}", state.len()),
                });
            }
            for (a, &pop_a) in self.params.population.iter().enumerate() {
                let base = a * SEIRV_COMPARTMENTS_PER_AGE;
                let total = neumaier_sum(&state[base..base + SEIRV_COMPARTMENTS_PER_AGE]);
                let drift = (total - pop_a).abs() / pop_a;
                if drift > max_drift {
                    max_drift = drift;
                }
            }
        }
        Ok(max_drift)
    }
}

impl OdeSystem for AgeSeirvModel {
    fn dim(&self) -> usize {
        self.params.num_groups() * SEIRV_COMPARTMENTS_PER_AGE
    }

    fn rhs(&self, t: f64, y: &[f64], dydt: &mut [f64]) -> Result<()> {
        let n = self.params.num_groups();
        let expected = n * SEIRV_COMPARTMENTS_PER_AGE;
        if y.len() != expected || dydt.len() != expected {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("len == {expected}"),
                actual: format!("y={}, dydt={}", y.len(), dydt.len()),
            });
        }

        // Stack-allocated fast path for A <= 32 (including canonical A = 16) to avoid heap churn.
        let mut stack_buf = [0.0_f64; 32];
        let mut heap_buf;
        let eff_i: &mut [f64] = if n <= 32 {
            &mut stack_buf[..n]
        } else {
            heap_buf = vec![0.0_f64; n];
            &mut heap_buf[..n]
        };
        self.params.effective_infectious_ratios(y, eff_i);

        let c_data = self.params.contact_matrix.as_slice();
        let q = self.params.transmissibility;
        let one_minus_ves = 1.0 - self.params.vaccine_efficacy.ve_susceptibility;
        let one_minus_ved = 1.0 - self.params.vaccine_efficacy.ve_mortality;
        let omega_v = self.params.waning_vaccine;
        let omega_r = self.params.waning_recovered;
        let active_vacc_rates = self.active_vacc_rates_at(t);

        let (y_blocks, _) = y.as_chunks::<SEIRV_COMPARTMENTS_PER_AGE>();
        let (dy_blocks, _) = dydt.as_chunks_mut::<SEIRV_COMPARTMENTS_PER_AGE>();

        for (a, (yb, dyb)) in y_blocks
            .iter()
            .zip(dy_blocks.iter_mut())
            .enumerate()
            .take(n)
        {
            let row = &c_data[a * n..(a + 1) * n];
            let mix = dot_unrolled(row, eff_i);
            let lam = q * self.params.susceptibility[a] * mix;
            let phi = match active_vacc_rates {
                Some(rates) => rates[a],
                None => 0.0,
            };
            let sigma = self.params.sigma[a];
            let gamma = self.params.gamma[a];
            let ifr = self.params.ifr[a];
            let ifr_v = one_minus_ved * ifr;

            let s = yb[0];
            let v = yb[1];
            let e = yb[2];
            let ev = yb[3];
            let i = yb[4];
            let iv = yb[5];
            let r = yb[6];

            let inf_s = lam * s;
            let inf_v = one_minus_ves * lam * v;
            let vacc = phi * s;
            let wane_v = omega_v * v;
            let wane_r = omega_r * r;
            let prog_e = sigma * e;
            let prog_ev = sigma * ev;
            let rem_i = gamma * i;
            let rem_iv = gamma * iv;

            dyb[0] = -inf_s - vacc + wane_v + wane_r;
            dyb[1] = vacc - inf_v - wane_v;
            dyb[2] = inf_s - prog_e;
            dyb[3] = inf_v - prog_ev;
            dyb[4] = prog_e - rem_i;
            dyb[5] = prog_ev - rem_iv;
            dyb[6] = (1.0 - ifr) * rem_i + (1.0 - ifr_v) * rem_iv - wane_r;
            dyb[7] = ifr * rem_i + ifr_v * rem_iv;
        }
        Ok(())
    }
}

/// Enforces demographic reciprocity $N_a C_{a,b} = N_b C_{b,a}$ (Arregui et al., 2018) on a raw contact matrix.
pub fn polymod_reciprocity_adjust(raw_contact: &Matrix, population: &[f64]) -> Result<Matrix> {
    let n = population.len();
    if raw_contact.shape() != (n, n) || n == 0 {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("{n}x{n} non-empty square matrix"),
            actual: format!("{}x{}", raw_contact.rows(), raw_contact.cols()),
        });
    }
    for &p in population {
        if !p.is_finite() || p <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "population",
                value: p,
                reason: "every stratum population must be finite and > 0",
            });
        }
    }
    let raw = raw_contact.as_slice();
    if raw.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(EpidemicError::InvalidParameter {
            name: "raw_contact",
            value: -1.0,
            reason: "contact matrix entries must be finite and >= 0",
        });
    }
    let mut out = vec![0.0_f64; n * n];
    for a in 0..n {
        for b in 0..n {
            out[a * n + b] = (population[a] * raw[a * n + b] + population[b] * raw[b * n + a])
                / (2.0 * population[a]);
        }
    }
    Matrix::from_vec(n, n, out)
}

/// Returns the canonical 16-age-group POLYMOD baseline all-contacts matrix (Mossong et al., 2008;
/// Prem et al., 2017) for 5-year age strata `0-4` through `75+`.
pub fn polymod_baseline_contact_matrix_16() -> Result<Matrix> {
    #[rustfmt::skip]
    let data: Vec<f64> = vec![
        // 0-4
        2.35, 1.05, 0.45, 0.28, 0.42, 0.92, 1.38, 1.15, 0.72, 0.45, 0.36, 0.32, 0.28, 0.21, 0.14, 0.10,
        // 5-9
        0.95, 5.10, 1.42, 0.42, 0.34, 0.56, 1.18, 1.48, 1.12, 0.62, 0.38, 0.31, 0.26, 0.20, 0.14, 0.09,
        // 10-14
        0.38, 1.35, 6.85, 1.55, 0.48, 0.41, 0.68, 1.16, 1.36, 0.95, 0.52, 0.34, 0.25, 0.18, 0.12, 0.08,
        // 15-19
        0.24, 0.39, 1.48, 7.20, 1.82, 0.78, 0.66, 0.85, 1.18, 1.15, 0.74, 0.42, 0.26, 0.17, 0.11, 0.07,
        // 20-24
        0.38, 0.32, 0.46, 1.75, 4.10, 1.85, 1.15, 0.94, 0.96, 1.05, 0.92, 0.58, 0.32, 0.19, 0.12, 0.08,
        // 25-29
        0.84, 0.52, 0.39, 0.75, 1.82, 3.25, 1.78, 1.24, 1.05, 0.96, 0.88, 0.65, 0.38, 0.22, 0.13, 0.09,
        // 30-34
        1.26, 1.10, 0.65, 0.64, 1.14, 1.76, 2.95, 1.72, 1.28, 1.04, 0.84, 0.64, 0.44, 0.28, 0.16, 0.10,
        // 35-39
        1.04, 1.38, 1.12, 0.82, 0.92, 1.22, 1.70, 2.82, 1.68, 1.22, 0.92, 0.66, 0.46, 0.32, 0.19, 0.12,
        // 40-44
        0.65, 1.05, 1.30, 1.14, 0.95, 1.04, 1.26, 1.66, 2.65, 1.58, 1.12, 0.78, 0.48, 0.34, 0.22, 0.15,
        // 45-49
        0.41, 0.58, 0.92, 1.12, 1.04, 0.95, 1.02, 1.20, 1.56, 2.42, 1.48, 0.98, 0.58, 0.36, 0.24, 0.18,
        // 50-54
        0.33, 0.36, 0.50, 0.72, 0.91, 0.87, 0.83, 0.91, 1.10, 1.46, 2.25, 1.35, 0.78, 0.45, 0.28, 0.21,
        // 55-59
        0.30, 0.29, 0.33, 0.41, 0.57, 0.64, 0.63, 0.65, 0.77, 0.97, 1.34, 1.98, 1.12, 0.62, 0.35, 0.25,
        // 60-64
        0.26, 0.25, 0.24, 0.26, 0.32, 0.38, 0.44, 0.46, 0.48, 0.58, 0.78, 1.12, 1.75, 0.95, 0.52, 0.34,
        // 65-69
        0.20, 0.19, 0.18, 0.17, 0.19, 0.22, 0.28, 0.32, 0.34, 0.36, 0.45, 0.62, 0.95, 1.52, 0.84, 0.48,
        // 70-74
        0.14, 0.14, 0.12, 0.11, 0.12, 0.13, 0.16, 0.19, 0.22, 0.24, 0.28, 0.35, 0.52, 0.84, 1.28, 0.72,
        // 75+
        0.10, 0.09, 0.08, 0.07, 0.08, 0.09, 0.10, 0.12, 0.15, 0.18, 0.21, 0.25, 0.34, 0.48, 0.72, 1.35,
    ];
    Matrix::from_vec(16, 16, data)
}

/// Parameter uncertainty specification for multi-core SEIR-V Monte Carlo ensembles.
#[derive(Debug, Clone, PartialEq)]
pub struct UncertaintySpec {
    /// Number of trajectories $M$ (benchmark: `5_000`).
    pub num_trajectories: usize,
    /// Master 64-bit PRNG seed (ensures thread-count-invariant outputs).
    pub seed: u64,
    /// Number of worker threads (`0` = `std::thread::available_parallelism()`).
    pub num_threads: usize,
    /// Relative log-normal standard deviation on transmissibility $q$ (0 = fixed).
    pub transmissibility_log_sd: f64,
    /// Relative log-normal standard deviation on latent rate $\sigma$ (0 = fixed).
    pub sigma_log_sd: f64,
    /// Relative log-normal standard deviation on recovery rate $\gamma$ (0 = fixed).
    pub gamma_log_sd: f64,
    /// Relative log-normal standard deviation multiplying IFR vector (0 = fixed).
    pub ifr_log_sd: f64,
    /// Additive normal SD on vaccine susceptibility efficacy (clamped to `[0, 1]`; 0 = fixed).
    pub ve_s_sd: f64,
}

impl UncertaintySpec {
    fn validate(&self) -> Result<()> {
        if self.num_trajectories == 0 {
            return Err(EpidemicError::InvalidParameter {
                name: "num_trajectories",
                value: 0.0,
                reason: "num_trajectories must be >= 1",
            });
        }
        for (name, v) in [
            ("transmissibility_log_sd", self.transmissibility_log_sd),
            ("sigma_log_sd", self.sigma_log_sd),
            ("gamma_log_sd", self.gamma_log_sd),
            ("ifr_log_sd", self.ifr_log_sd),
            ("ve_s_sd", self.ve_s_sd),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name,
                    value: v,
                    reason: "uncertainty SD must be finite and >= 0",
                });
            }
        }
        Ok(())
    }
}

/// Point-wise ensemble summary statistics across $M$ trajectories at a single time point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantileSummary {
    /// Sample mean (Welford).
    pub mean: f64,
    /// Unbiased sample standard deviation (`M - 1` DOF; `0.0` if `M == 1`).
    pub sd: f64,
    /// 2.5th percentile.
    pub q025: f64,
    /// 5th percentile.
    pub q05: f64,
    /// 25th percentile.
    pub q25: f64,
    /// Median (50th percentile).
    pub q50: f64,
    /// 75th percentile.
    pub q75: f64,
    /// 95th percentile.
    pub q95: f64,
    /// 97.5th percentile.
    pub q975: f64,
}

impl QuantileSummary {
    /// Computes Welford mean/SD and Hyndman-Fan Type 7 quantiles using caller-supplied `sort_buf`
    /// without allocating when `sort_buf` already has capacity `samples.len()`.
    pub fn from_samples_with_buf(samples: &[f64], sort_buf: &mut Vec<f64>) -> Result<Self> {
        if samples.is_empty() {
            return Err(EpidemicError::InvalidParameter {
                name: "samples",
                value: 0.0,
                reason: "QuantileSummary requires at least one sample",
            });
        }
        let mut stats = WelfordStats::new();
        for &x in samples {
            stats.push(x)?;
        }
        sort_buf.clear();
        sort_buf.extend_from_slice(samples);
        sort_buf.sort_by(f64::total_cmp);
        Ok(Self {
            mean: stats.mean().unwrap_or(0.0),
            sd: stats.sample_std().unwrap_or(0.0),
            q025: quantile_sorted(sort_buf, 0.025)?,
            q05: quantile_sorted(sort_buf, 0.05)?,
            q25: quantile_sorted(sort_buf, 0.25)?,
            q50: quantile_sorted(sort_buf, 0.50)?,
            q75: quantile_sorted(sort_buf, 0.75)?,
            q95: quantile_sorted(sort_buf, 0.95)?,
            q975: quantile_sorted(sort_buf, 0.975)?,
        })
    }

    /// Computes Welford mean/SD and Hyndman-Fan Type 7 quantiles from a non-empty sample.
    pub fn from_samples(samples: &[f64]) -> Result<Self> {
        let mut sort_buf = Vec::with_capacity(samples.len());
        Self::from_samples_with_buf(samples, &mut sort_buf)
    }
}

/// Aggregated uncertainty bands over a daily evaluation grid for an $M$-trajectory SEIR-V ensemble.
#[derive(Debug, Clone, PartialEq)]
pub struct SeirvEnsembleSummary {
    /// Evaluation timestamps (e.g., days `0.0..=365.0`).
    pub t_eval: Vec<f64>,
    /// Total daily incidence rate quantiles at each `t_eval`.
    pub incidence: Vec<QuantileSummary>,
    /// Total active infectious prevalence ($I + I^V$) quantiles at each `t_eval`.
    pub infectious: Vec<QuantileSummary>,
    /// Cumulative deaths quantiles at each `t_eval`.
    pub cumulative_deaths: Vec<QuantileSummary>,
    /// Effective reproduction number $R_{\mathrm{eff}}(t)$ quantiles at each `t_eval`.
    pub effective_r: Vec<QuantileSummary>,
    /// Final attack rate distribution across the $M$ trajectories.
    pub final_attack_rate: QuantileSummary,
    /// Final cumulative deaths distribution across the $M$ trajectories.
    pub final_deaths: QuantileSummary,
    /// Total RHS evaluations across all trajectories.
    pub total_fev: usize,
}

/// Reusable per-thread workspace for zero-allocation SEIR-V Monte Carlo trajectory integrations.
struct SeirvThreadWorkspace {
    model: AgeSeirvModel,
    rk45: Rk45Workspace,
    y_flat: Vec<f64>,
    s_vec: Vec<f64>,
    v_vec: Vec<f64>,
    eff_i: Vec<f64>,
    inc_terms: Vec<f64>,
    q_susc: Vec<f64>,
    c_col_scaled: Vec<f64>,
    col_denom_ratio: Vec<f64>,
    warm_v: Vec<f64>,
    warm_w: Vec<f64>,
    row_scale: Vec<f64>,
    has_warm: bool,
}

impl SeirvThreadWorkspace {
    fn new(base_params: &AgeSeirvParams, nt: usize) -> Result<Self> {
        let n = base_params.num_groups();
        let dim = n * SEIRV_COMPARTMENTS_PER_AGE;
        Ok(Self {
            model: AgeSeirvModel::new(base_params.clone())?,
            rk45: Rk45Workspace::with_capacity(dim),
            y_flat: vec![0.0_f64; nt * dim],
            s_vec: vec![0.0_f64; n],
            v_vec: vec![0.0_f64; n],
            eff_i: vec![0.0_f64; n],
            inc_terms: vec![0.0_f64; n],
            q_susc: vec![0.0_f64; n],
            c_col_scaled: vec![0.0_f64; n * n],
            col_denom_ratio: vec![1.0_f64; n],
            warm_v: vec![1.0 / (n as f64); n],
            warm_w: vec![0.0_f64; n],
            row_scale: vec![0.0_f64; n],
            has_warm: false,
        })
    }
}

/// Zero-allocation warm-started Perron spectral radius for $K_S(S(t), V(t))$ using pre-scaled
/// contiguous contact matrix `c_col_scaled[a * n + b] = C_{a,b} / (N_b * gamma_b)` and optional
/// living-population ratio `col_denom_ratio[b] = N_b / max(N_b - D_b(t), eps)`, falling back to
/// exact Francis QR whenever power iteration does not certify residual `< 1e-11`.
#[allow(clippy::too_many_arguments)]
fn fast_reff_with_fallback_ws(
    params: &AgeSeirvParams,
    s_vec: &[f64],
    v_vec: &[f64],
    q_susc: &[f64],
    c_col_scaled: &[f64],
    col_denom_ratio: &[f64],
    living_scaling: bool,
    warm_v: &mut [f64],
    warm_w: &mut [f64],
    row_scale: &mut [f64],
    has_warm: &mut bool,
) -> Result<f64> {
    let n = params.num_groups();
    let eff_v = (1.0 - params.vaccine_efficacy.ve_susceptibility)
        * (1.0 - params.vaccine_efficacy.ve_infectiousness);

    for a in 0..n {
        row_scale[a] = (s_vec[a] + eff_v * v_vec[a]) * q_susc[a];
    }

    // Reset warm vector if uninitialized or if any active row lost support (reducible guard).
    let needs_reset = !*has_warm || (0..n).any(|a| row_scale[a] > 0.0 && warm_v[a] <= 0.0);
    if needs_reset {
        let inv_n = 1.0 / (n as f64);
        warm_v.fill(inv_n);
    }

    let mut scaled_v_buf = [0.0_f64; 32];
    let mut heap_scaled_v;
    let v_mul: &mut [f64] = if n <= 32 {
        &mut scaled_v_buf[..n]
    } else {
        heap_scaled_v = vec![0.0_f64; n];
        &mut heap_scaled_v[..n]
    };

    for _ in 0..48 {
        let v_rhs: &[f64] = if living_scaling {
            for b in 0..n {
                v_mul[b] = warm_v[b] * col_denom_ratio[b];
            }
            v_mul
        } else {
            warm_v
        };
        let mut norm1 = 0.0_f64;
        for a in 0..n {
            let rs = row_scale[a];
            let val = if rs == 0.0 {
                0.0
            } else {
                rs * dot_unrolled(&c_col_scaled[a * n..(a + 1) * n], v_rhs)
            };
            warm_w[a] = val;
            norm1 += val.abs();
        }
        if norm1 == 0.0 {
            *has_warm = false;
            return Ok(0.0);
        }
        let rho = norm1;
        let inv = 1.0 / norm1;
        let mut max_res = 0.0_f64;
        for a in 0..n {
            let res = (warm_w[a] - rho * warm_v[a]).abs();
            if res > max_res {
                max_res = res;
            }
            warm_v[a] = warm_w[a] * inv;
        }
        if max_res <= 1e-11 * rho.max(1.0) {
            *has_warm = true;
            return Ok(rho);
        }
    }

    if living_scaling {
        let mut k_buf = vec![0.0_f64; n * n];
        let mut hess_work = vec![0.0_f64; n];
        for a in 0..n {
            let rs = row_scale[a];
            for b in 0..n {
                k_buf[a * n + b] = rs * c_col_scaled[a * n + b] * col_denom_ratio[b];
            }
        }
        *has_warm = false;
        return crate::linalg::spectral_radius_in_place(&mut k_buf, n, &mut hess_work);
    }

    let ngm = age_seirv_ngm(params, s_vec, v_vec)?;
    if let Some(rv) = ngm.right_eigenvector {
        warm_v.copy_from_slice(&rv);
        *has_warm = true;
    } else {
        *has_warm = false;
    }
    Ok(ngm.spectral_radius)
}

/// Runs a single deterministic parameter-uncertainty SEIR-V trajectory `stream_id` directly into
/// caller-provided contiguous output slices with zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn run_single_trajectory_into(
    base_params: &AgeSeirvParams,
    total_pop: f64,
    y0: &[f64],
    t_eval: &[f64],
    uncertainty: &UncertaintySpec,
    ode_config: &Rk45Config,
    stream_id: u64,
    ws: &mut SeirvThreadWorkspace,
    out_inc: &mut [f64],
    out_inf: &mut [f64],
    out_deaths: &mut [f64],
    out_reff: &mut [f64],
) -> Result<(f64, f64, usize)> {
    let mut rng = Xoshiro256PlusPlus::from_stream(uncertainty.seed, stream_id);
    let n = base_params.num_groups();

    ws.model.params.transmissibility = base_params.transmissibility;
    ws.model.params.sigma.copy_from_slice(&base_params.sigma);
    ws.model.params.gamma.copy_from_slice(&base_params.gamma);
    ws.model.params.ifr.copy_from_slice(&base_params.ifr);
    ws.model.params.vaccine_efficacy = base_params.vaccine_efficacy;

    if uncertainty.transmissibility_log_sd > 0.0 {
        ws.model.params.transmissibility *=
            rng.log_normal(0.0, uncertainty.transmissibility_log_sd)?;
    }
    if uncertainty.sigma_log_sd > 0.0 {
        let mult = rng.log_normal(0.0, uncertainty.sigma_log_sd)?;
        for s in &mut ws.model.params.sigma {
            *s *= mult;
        }
    }
    if uncertainty.gamma_log_sd > 0.0 {
        let mult = rng.log_normal(0.0, uncertainty.gamma_log_sd)?;
        for g in &mut ws.model.params.gamma {
            *g *= mult;
        }
    }
    if uncertainty.ifr_log_sd > 0.0 {
        let mult = rng.log_normal(0.0, uncertainty.ifr_log_sd)?;
        for ifr in &mut ws.model.params.ifr {
            *ifr = (*ifr * mult).clamp(0.0, 1.0);
        }
    }
    if uncertainty.ve_s_sd > 0.0 {
        let delta = rng.normal(0.0, uncertainty.ve_s_sd)?;
        ws.model.params.vaccine_efficacy.ve_susceptibility =
            (ws.model.params.vaccine_efficacy.ve_susceptibility + delta).clamp(0.0, 1.0);
    }

    // Validate perturbed rates remain strictly positive and finite.
    if !ws.model.params.transmissibility.is_finite()
        || ws.model.params.transmissibility < 0.0
        || ws
            .model
            .params
            .sigma
            .iter()
            .any(|&s| !s.is_finite() || s <= 0.0)
        || ws
            .model
            .params
            .gamma
            .iter()
            .any(|&g| !g.is_finite() || g <= 0.0)
    {
        return Err(EpidemicError::NonFiniteValue {
            context: "compartmental::run_single_trajectory_into perturbed rates",
        });
    }

    let q = ws.model.params.transmissibility;
    let c_data = ws.model.params.contact_matrix.as_slice();
    for a in 0..n {
        ws.q_susc[a] = q * ws.model.params.susceptibility[a];
        for b in 0..n {
            ws.c_col_scaled[a * n + b] =
                c_data[a * n + b] / (ws.model.params.population[b] * ws.model.params.gamma[b]);
        }
    }
    ws.has_warm = false;

    let nt = t_eval.len();
    let dim = n * SEIRV_COMPARTMENTS_PER_AGE;
    let t_start = t_eval[0];
    let t_end = t_eval[nt - 1];
    let diag = solve_rk45_flat_with_workspace(
        &ws.model,
        (t_start, t_end),
        y0,
        t_eval,
        ode_config,
        &mut ws.rk45,
        &mut ws.y_flat,
    )?;

    let one_minus_ves = 1.0 - ws.model.params.vaccine_efficacy.ve_susceptibility;
    let one_minus_vei = 1.0 - ws.model.params.vaccine_efficacy.ve_infectiousness;
    let living_scaling = matches!(
        ws.model.params.contact_scaling,
        ContactScaling::LivingPopulation
    );
    let c_data = ws.model.params.contact_matrix.as_slice();

    for k in 0..nt {
        let state = &ws.y_flat[k * dim..(k + 1) * dim];
        let (blocks, _) = state.as_chunks::<SEIRV_COMPARTMENTS_PER_AGE>();
        let mut inf_sum = 0.0_f64;
        let mut d_sum = 0.0_f64;
        for (a, blk) in blocks.iter().enumerate().take(n) {
            let pop_a = ws.model.params.population[a];
            ws.s_vec[a] = blk[0];
            ws.v_vec[a] = blk[1];
            inf_sum += blk[4] + blk[5];
            d_sum += blk[7];
            let denom = if living_scaling {
                let d_live = (pop_a - blk[7]).max(1e-12 * pop_a);
                ws.col_denom_ratio[a] = pop_a / d_live;
                d_live
            } else {
                pop_a
            };
            ws.eff_i[a] = (blk[4] + one_minus_vei * blk[5]) / denom;
        }
        for a in 0..n {
            let mix = dot_unrolled(&c_data[a * n..(a + 1) * n], &ws.eff_i);
            let lam_a = ws.q_susc[a] * mix;
            ws.inc_terms[a] = lam_a * (ws.s_vec[a] + one_minus_ves * ws.v_vec[a]);
        }
        out_inc[k] = neumaier_sum(&ws.inc_terms);
        out_inf[k] = inf_sum;
        out_deaths[k] = d_sum;
        out_reff[k] = fast_reff_with_fallback_ws(
            &ws.model.params,
            &ws.s_vec,
            &ws.v_vec,
            &ws.q_susc,
            &ws.c_col_scaled,
            &ws.col_denom_ratio,
            living_scaling,
            &mut ws.warm_v,
            &mut ws.warm_w,
            &mut ws.row_scale,
            &mut ws.has_warm,
        )?;
    }

    let last = &ws.y_flat[(nt - 1) * dim..nt * dim];
    let mut uninfected = 0.0_f64;
    for a in 0..n {
        let base = a * SEIRV_COMPARTMENTS_PER_AGE;
        uninfected += last[base] + last[base + 1];
    }
    let final_attack_rate = ((total_pop - uninfected) / total_pop).clamp(0.0, 1.0);
    let final_deaths = out_deaths[nt - 1];

    Ok((final_attack_rate, final_deaths, diag.n_fev))
}

/// Runs an $M$-trajectory parameter-uncertainty SEIR-V ensemble in parallel using `std::thread::scope`
/// with contiguous flat buffers and zero per-trajectory heap allocations.
pub fn run_seirv_ensemble(
    base_params: &AgeSeirvParams,
    y0: &[f64],
    t_eval: &[f64],
    uncertainty: &UncertaintySpec,
    ode_config: &Rk45Config,
) -> Result<SeirvEnsembleSummary> {
    base_params.validate()?;
    uncertainty.validate()?;
    let expected_dim = base_params.num_groups() * SEIRV_COMPARTMENTS_PER_AGE;
    if y0.len() != expected_dim {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("y0 len == {expected_dim}"),
            actual: format!("len == {}", y0.len()),
        });
    }
    if t_eval.len() < 2 {
        return Err(EpidemicError::InvalidParameter {
            name: "t_eval",
            value: t_eval.len() as f64,
            reason: "t_eval must contain at least 2 timestamps",
        });
    }

    let m = uncertainty.num_trajectories;
    let nt = t_eval.len();
    let total_pop = neumaier_sum(&base_params.population);

    let hw_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let requested_threads = if uncertainty.num_threads == 0 {
        hw_threads
    } else {
        uncertainty.num_threads
    }
    .max(1);
    let n_threads = requested_threads.min(m);

    // Contiguous trajectory-major flat storage (m * nt): disjoint slices per worker thread!
    let total_cells = m.saturating_mul(nt);
    let mut inc_flat = vec![0.0_f64; total_cells];
    let mut inf_flat = vec![0.0_f64; total_cells];
    let mut deaths_flat = vec![0.0_f64; total_cells];
    let mut reff_flat = vec![0.0_f64; total_cells];
    let mut final_ar_vec = vec![0.0_f64; m];
    let mut final_d_vec = vec![0.0_f64; m];

    let chunk_size = m.div_ceil(n_threads);
    let mut chunk_fevs: Vec<Result<usize>> = Vec::with_capacity(n_threads);

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        let mut rem_inc = inc_flat.as_mut_slice();
        let mut rem_inf = inf_flat.as_mut_slice();
        let mut rem_deaths = deaths_flat.as_mut_slice();
        let mut rem_reff = reff_flat.as_mut_slice();
        let mut rem_ar = final_ar_vec.as_mut_slice();
        let mut rem_fd = final_d_vec.as_mut_slice();

        let mut start = 0_usize;
        while start < m {
            let len = chunk_size.min(m - start);
            let (c_inc, next_inc) = rem_inc.split_at_mut(len * nt);
            let (c_inf, next_inf) = rem_inf.split_at_mut(len * nt);
            let (c_deaths, next_deaths) = rem_deaths.split_at_mut(len * nt);
            let (c_reff, next_reff) = rem_reff.split_at_mut(len * nt);
            let (c_ar, next_ar) = rem_ar.split_at_mut(len);
            let (c_fd, next_fd) = rem_fd.split_at_mut(len);

            rem_inc = next_inc;
            rem_inf = next_inf;
            rem_deaths = next_deaths;
            rem_reff = next_reff;
            rem_ar = next_ar;
            rem_fd = next_fd;

            let chunk_start = start;
            start += len;

            handles.push(scope.spawn(move || -> Result<usize> {
                let mut ws = SeirvThreadWorkspace::new(base_params, nt)?;
                let mut local_fev = 0_usize;
                for offset in 0..len {
                    let stream_id = (chunk_start + offset) as u64;
                    let sl = offset * nt..(offset + 1) * nt;
                    let (ar, fd, n_fev) = run_single_trajectory_into(
                        base_params,
                        total_pop,
                        y0,
                        t_eval,
                        uncertainty,
                        ode_config,
                        stream_id,
                        &mut ws,
                        &mut c_inc[sl.clone()],
                        &mut c_inf[sl.clone()],
                        &mut c_deaths[sl.clone()],
                        &mut c_reff[sl],
                    )?;
                    c_ar[offset] = ar;
                    c_fd[offset] = fd;
                    local_fev += n_fev;
                }
                Ok(local_fev)
            }));
        }

        for handle in handles {
            match handle.join() {
                Ok(res) => chunk_fevs.push(res),
                Err(_) => chunk_fevs.push(Err(EpidemicError::ConvergenceFailure {
                    algorithm: "compartmental::run_seirv_ensemble worker thread panicked",
                    iterations: 0,
                    residual: f64::NAN,
                })),
            }
        }
    });

    let mut total_fev = 0_usize;
    for res in chunk_fevs {
        total_fev += res?;
    }

    // Parallel Phase 2: aggregate Welford moments + Type-7 quantiles across time points 0..nt
    // with reusable per-thread sample & sort buffers (preserving exact 0..m order for 0-ULP determinism).
    let zero_q = QuantileSummary {
        mean: 0.0,
        sd: 0.0,
        q025: 0.0,
        q05: 0.0,
        q25: 0.0,
        q50: 0.0,
        q75: 0.0,
        q95: 0.0,
        q975: 0.0,
    };
    let mut incidence = vec![zero_q; nt];
    let mut infectious = vec![zero_q; nt];
    let mut cumulative_deaths = vec![zero_q; nt];
    let mut effective_r = vec![zero_q; nt];

    let agg_threads = requested_threads.min(nt).max(1);
    let t_chunk = nt.div_ceil(agg_threads);
    let mut agg_results: Vec<Result<()>> = Vec::with_capacity(agg_threads);

    let inc_ref = &inc_flat;
    let inf_ref = &inf_flat;
    let deaths_ref = &deaths_flat;
    let reff_ref = &reff_flat;

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(agg_threads);
        let mut rem_q_inc = incidence.as_mut_slice();
        let mut rem_q_inf = infectious.as_mut_slice();
        let mut rem_q_d = cumulative_deaths.as_mut_slice();
        let mut rem_q_r = effective_r.as_mut_slice();

        let mut k_start = 0_usize;
        while k_start < nt {
            let k_len = t_chunk.min(nt - k_start);
            let (q_inc, next_qi) = rem_q_inc.split_at_mut(k_len);
            let (q_inf, next_qf) = rem_q_inf.split_at_mut(k_len);
            let (q_d, next_qd) = rem_q_d.split_at_mut(k_len);
            let (q_r, next_qr) = rem_q_r.split_at_mut(k_len);

            rem_q_inc = next_qi;
            rem_q_inf = next_qf;
            rem_q_d = next_qd;
            rem_q_r = next_qr;

            let ks = k_start;
            k_start += k_len;

            handles.push(scope.spawn(move || -> Result<()> {
                let mut sample_buf = vec![0.0_f64; m];
                let mut sort_buf = Vec::with_capacity(m);
                for offset in 0..k_len {
                    let k = ks + offset;
                    for s in 0..m {
                        sample_buf[s] = inc_ref[s * nt + k];
                    }
                    q_inc[offset] =
                        QuantileSummary::from_samples_with_buf(&sample_buf, &mut sort_buf)?;

                    for s in 0..m {
                        sample_buf[s] = inf_ref[s * nt + k];
                    }
                    q_inf[offset] =
                        QuantileSummary::from_samples_with_buf(&sample_buf, &mut sort_buf)?;

                    for s in 0..m {
                        sample_buf[s] = deaths_ref[s * nt + k];
                    }
                    q_d[offset] =
                        QuantileSummary::from_samples_with_buf(&sample_buf, &mut sort_buf)?;

                    for s in 0..m {
                        sample_buf[s] = reff_ref[s * nt + k];
                    }
                    q_r[offset] =
                        QuantileSummary::from_samples_with_buf(&sample_buf, &mut sort_buf)?;
                }
                Ok(())
            }));
        }

        for handle in handles {
            match handle.join() {
                Ok(res) => agg_results.push(res),
                Err(_) => agg_results.push(Err(EpidemicError::ConvergenceFailure {
                    algorithm: "compartmental::run_seirv_ensemble quantile worker panicked",
                    iterations: 0,
                    residual: f64::NAN,
                })),
            }
        }
    });

    for res in agg_results {
        res?;
    }

    let mut sort_buf = Vec::with_capacity(m);
    let final_attack_rate = QuantileSummary::from_samples_with_buf(&final_ar_vec, &mut sort_buf)?;
    let final_deaths = QuantileSummary::from_samples_with_buf(&final_d_vec, &mut sort_buf)?;

    Ok(SeirvEnsembleSummary {
        t_eval: t_eval.to_vec(),
        incidence,
        infectious,
        cumulative_deaths,
        effective_r,
        final_attack_rate,
        final_deaths,
        total_fev,
    })
}

/// Log-linear exponential epidemic growth rate and Wallinga-Lipsitch SEIR $\mathcal{R}_0$
/// econometric estimate with analytic OLS, HC1 sandwich, cluster-robust, and bootstrap SEs.
#[derive(Debug, Clone, PartialEq)]
pub struct GrowthRateEstimate {
    /// Number of positive incidence observations used ($n \ge 3$).
    pub n_obs: usize,
    /// Estimated exponential growth rate $\hat{r}$ ($\mathrm{day}^{-1}$).
    pub growth_rate: f64,
    /// Intercept $\hat{\alpha}$ in $\ln(I_t) = \alpha + r t + \varepsilon_t$.
    pub intercept: f64,
    /// Homoskedastic OLS standard error of $\hat{r}$ (`df = n - 2`).
    pub se_ols: f64,
    /// White HC1 heteroskedasticity-robust sandwich standard error ($\frac{n}{n - 2}$ correction).
    pub se_sandwich_hc1: f64,
    /// Optional cluster-robust standard error ($\frac{G}{G - 1}\frac{n - 1}{n - 2}$ correction).
    pub se_cluster: Option<f64>,
    /// Optional pairs-bootstrap standard error (`DOF = B - 1`).
    pub se_bootstrap: Option<f64>,
    /// Robust $t$-statistic $\hat{r} / \mathrm{SE}_{\mathrm{HC1}}$ (`df = n - 2`).
    pub t_stat_hc1: f64,
    /// Exact two-sided Student-$t$ (`df = n - 2`) p-value testing $H_0: r = 0$.
    pub p_value_hc1: f64,
    /// Coefficient of determination $R^2 \in [0, 1]$.
    pub r_squared: f64,
    /// Adjusted $R^2 = 1 - (1 - R^2)\frac{n - 1}{n - 2}$.
    pub adj_r_squared: f64,
    /// Durbin-Watson first-order residual serial correlation diagnostic $\mathrm{DW} \in [0, 4]$.
    pub durbin_watson: f64,
    /// Epidemic doubling time $\ln(2)/\hat{r}$ (negative indicates halving time).
    pub doubling_time: f64,
    /// Implied SEIR Wallinga-Lipsitch reproduction number $(1 + \hat{r}/\sigma)(1 + \hat{r}/\gamma)$ and delta-method HC1 SE.
    pub implied_seir_r0: Option<(f64, f64)>,
}

/// Estimates exponential epidemic growth rate $r$ from `(times, incidence)` via centered
/// log-linear regression $\ln(I_k) = \alpha + r t_k + \varepsilon_k$ ($I_k > 0$), returning
/// OLS, HC1 sandwich, optional cluster-robust, and optional multi-core bootstrap SEs (`num_threads == 0` uses all cores).
pub fn estimate_exponential_growth_rate_parallel(
    times: &[f64],
    incidence: &[f64],
    cluster_ids: Option<&[usize]>,
    seir_rates: Option<(f64, f64)>,
    num_bootstrap: usize,
    seed: u64,
    num_threads: usize,
) -> Result<GrowthRateEstimate> {
    if times.len() != incidence.len() || times.len() < 3 {
        return Err(EpidemicError::DimensionMismatch {
            expected: "matching times and incidence slices of length >= 3".to_string(),
            actual: format!("times={}, incidence={}", times.len(), incidence.len()),
        });
    }
    if let Some(cids) = cluster_ids {
        if cids.len() != times.len() {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("cluster_ids len == {}", times.len()),
                actual: format!("len == {}", cids.len()),
            });
        }
    }
    if let Some((sigma, gamma)) = seir_rates {
        if !sigma.is_finite() || sigma <= 0.0 || !gamma.is_finite() || gamma <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "seir_rates",
                value: sigma.min(gamma),
                reason: "sigma and gamma must be finite and > 0",
            });
        }
    }

    let n = times.len();
    let mut log_y = Vec::with_capacity(n);
    for (&t, &inc) in times.iter().zip(incidence.iter()) {
        if !t.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "estimate_exponential_growth_rate times",
            });
        }
        if !inc.is_finite() || inc <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "incidence",
                value: inc,
                reason: "log-linear growth regression requires strictly positive finite incidence",
            });
        }
        log_y.push(inc.ln());
    }

    let n_f = n as f64;
    let t_mean = neumaier_sum(times) / n_f;
    let y_mean = neumaier_sum(&log_y) / n_f;

    let dt: Vec<f64> = times.iter().map(|&t| t - t_mean).collect();
    let dy: Vec<f64> = log_y.iter().map(|&y| y - y_mean).collect();

    let stt_terms: Vec<f64> = dt.iter().map(|&x| x * x).collect();
    let sty_terms: Vec<f64> = dt.iter().zip(dy.iter()).map(|(&x, &y)| x * y).collect();
    let syy_terms: Vec<f64> = dy.iter().map(|&y| y * y).collect();

    let stt = neumaier_sum(&stt_terms);
    if stt <= 0.0 {
        return Err(EpidemicError::SingularMatrix {
            context: "estimate_exponential_growth_rate (zero variance in times)",
        });
    }
    let sty = neumaier_sum(&sty_terms);
    let syy = neumaier_sum(&syy_terms);

    let r_hat = sty / stt;
    let intercept = y_mean - r_hat * t_mean;

    let residuals: Vec<f64> = (0..n)
        .map(|k| log_y[k] - (intercept + r_hat * times[k]))
        .collect();
    let rss_terms: Vec<f64> = residuals.iter().map(|&e| e * e).collect();
    let rss = neumaier_sum(&rss_terms);

    let df = (n - 2) as f64;
    let s2 = rss / df;
    let se_ols = (s2 / stt).sqrt();

    let hc_terms: Vec<f64> = dt
        .iter()
        .zip(residuals.iter())
        .map(|(&x, &e)| (x * e) * (x * e))
        .collect();
    let se_sandwich_hc1 = ((n_f / df) * neumaier_sum(&hc_terms)).sqrt() / stt;

    let se_cluster = if let Some(cids) = cluster_ids {
        let mut uniq: Vec<usize> = cids.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        let g = uniq.len();
        if g < 2 {
            return Err(EpidemicError::InvalidParameter {
                name: "cluster_ids",
                value: g as f64,
                reason: "cluster-robust SE requires at least 2 clusters",
            });
        }
        let mut c_scores = vec![0.0_f64; g];
        for (k, &cid) in cids.iter().enumerate() {
            if let Ok(pos) = uniq.binary_search(&cid) {
                c_scores[pos] += dt[k] * residuals[k];
            }
        }
        let c_sq: Vec<f64> = c_scores.iter().map(|&s| s * s).collect();
        let g_f = g as f64;
        let corr = (g_f / (g_f - 1.0)) * ((n_f - 1.0) / df);
        Some((corr * neumaier_sum(&c_sq)).sqrt() / stt)
    } else {
        None
    };

    let se_bootstrap = if num_bootstrap >= 2 {
        let hw = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let n_threads = if num_threads == 0 {
            if num_bootstrap >= 128 {
                hw
            } else {
                1
            }
        } else {
            num_threads
        }
        .min(num_bootstrap)
        .max(1);
        let mut b_slopes = vec![f64::NAN; num_bootstrap];
        let chunk = num_bootstrap.div_ceil(n_threads);
        let times_ref = times;
        let log_y_ref = &log_y;

        if let Some(cids) = cluster_ids {
            let mut uniq: Vec<usize> = cids.to_vec();
            uniq.sort_unstable();
            uniq.dedup();
            let g = uniq.len();
            // Precompute cluster sufficient statistics (count, sum_t, sum_y, sum_tt, sum_ty) in O(G) per draw.
            let mut c_n = vec![0_usize; g];
            let mut c_st = vec![0.0_f64; g];
            let mut c_sy = vec![0.0_f64; g];
            let mut c_stt = vec![0.0_f64; g];
            let mut c_sty = vec![0.0_f64; g];
            for (k, &cid) in cids.iter().enumerate() {
                if let Ok(pos) = uniq.binary_search(&cid) {
                    let dt_k = dt[k];
                    let dy_k = dy[k];
                    c_n[pos] += 1;
                    c_st[pos] += dt_k;
                    c_sy[pos] += dy_k;
                    c_stt[pos] += dt_k * dt_k;
                    c_sty[pos] += dt_k * dy_k;
                }
            }
            let (cn_r, cst_r, csy_r, cstt_r, csty_r) = (&c_n, &c_st, &c_sy, &c_stt, &c_sty);

            std::thread::scope(|scope| {
                let mut rem = b_slopes.as_mut_slice();
                let mut b_start = 0_usize;
                while b_start < num_bootstrap {
                    let len = chunk.min(num_bootstrap - b_start);
                    let (slot, next_rem) = rem.split_at_mut(len);
                    rem = next_rem;
                    let bs = b_start;
                    b_start += len;

                    scope.spawn(move || {
                        for (offset, out_slope) in slot.iter_mut().enumerate() {
                            let mut rng =
                                Xoshiro256PlusPlus::from_stream(seed, (bs + offset) as u64);
                            let mut bn = 0_usize;
                            let mut st = 0.0_f64;
                            let mut sy = 0.0_f64;
                            let mut stt_b = 0.0_f64;
                            let mut sty_b = 0.0_f64;
                            for _ in 0..g {
                                let pick = rng.next_usize(g).unwrap_or(0);
                                bn += cn_r[pick];
                                st += cst_r[pick];
                                sy += csy_r[pick];
                                stt_b += cstt_r[pick];
                                sty_b += csty_r[pick];
                            }
                            if bn >= 2 {
                                let bn_f = bn as f64;
                                let var_t = stt_b - (st * st) / bn_f;
                                if var_t > 1e-15 * stt_b.max(1.0) {
                                    *out_slope = (sty_b - (st * sy) / bn_f) / var_t;
                                }
                            }
                        }
                    });
                }
            });
        } else {
            std::thread::scope(|scope| {
                let mut rem = b_slopes.as_mut_slice();
                let mut b_start = 0_usize;
                while b_start < num_bootstrap {
                    let len = chunk.min(num_bootstrap - b_start);
                    let (slot, next_rem) = rem.split_at_mut(len);
                    rem = next_rem;
                    let bs = b_start;
                    b_start += len;

                    scope.spawn(move || {
                        let mut bt = vec![0.0_f64; n];
                        let mut by = vec![0.0_f64; n];
                        for (offset, out_slope) in slot.iter_mut().enumerate() {
                            let mut rng =
                                Xoshiro256PlusPlus::from_stream(seed, (bs + offset) as u64);
                            let mut sum_t = 0.0_f64;
                            let mut sum_y = 0.0_f64;
                            for j in 0..n {
                                let idx = rng.next_usize(n).unwrap_or(0);
                                let tj = times_ref[idx];
                                let yj = log_y_ref[idx];
                                bt[j] = tj;
                                by[j] = yj;
                                sum_t += tj;
                                sum_y += yj;
                            }
                            let btm = sum_t / n_f;
                            let bym = sum_y / n_f;
                            for j in 0..n {
                                bt[j] -= btm;
                                by[j] -= bym;
                            }
                            let bstt = crate::linalg::sum_sq_unrolled(&bt);
                            if bstt > 0.0 {
                                *out_slope = dot_unrolled(&bt, &by) / bstt;
                            }
                        }
                    });
                }
            });
        }

        let mut b_stats = WelfordStats::new();
        for &slope in &b_slopes {
            if slope.is_finite() {
                b_stats.push(slope)?;
            }
        }
        b_stats.sample_std()
    } else {
        None
    };

    let (t_stat_hc1, p_value_hc1) = if se_sandwich_hc1 > 0.0 {
        let t_val = r_hat / se_sandwich_hc1;
        let p_val = (2.0 * crate::special::student_t_sf(t_val.abs(), df)?).clamp(0.0, 1.0);
        (t_val, p_val)
    } else {
        (0.0, if r_hat == 0.0 { 1.0 } else { 0.0 })
    };

    let r_squared = if syy > 0.0 {
        (1.0 - rss / syy).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let adj_r_squared = 1.0 - (1.0 - r_squared) * ((n_f - 1.0) / df);

    let durbin_watson = if rss > 0.0 {
        let diff_sq: Vec<f64> = (1..n)
            .map(|k| {
                let d = residuals[k] - residuals[k - 1];
                d * d
            })
            .collect();
        neumaier_sum(&diff_sq) / rss
    } else {
        2.0
    };

    let doubling_time = if r_hat != 0.0 {
        std::f64::consts::LN_2 / r_hat
    } else {
        f64::INFINITY
    };

    let implied_seir_r0 = seir_rates.map(|(sigma, gamma)| {
        let f_s = 1.0 + r_hat / sigma;
        let f_g = 1.0 + r_hat / gamma;
        if f_s <= 0.0 || f_g <= 0.0 {
            (0.0, 0.0)
        } else {
            let r0_est = f_s * f_g;
            let dr0_dr = (1.0 / sigma + 1.0 / gamma + 2.0 * r_hat / (sigma * gamma)).abs();
            (r0_est, dr0_dr * se_sandwich_hc1)
        }
    });

    Ok(GrowthRateEstimate {
        n_obs: n,
        growth_rate: r_hat,
        intercept,
        se_ols,
        se_sandwich_hc1,
        se_cluster,
        se_bootstrap,
        t_stat_hc1,
        p_value_hc1,
        r_squared,
        adj_r_squared,
        durbin_watson,
        doubling_time,
        implied_seir_r0,
    })
}

/// Estimates exponential epidemic growth rate $r$ from `(times, incidence)` via centered
/// log-linear regression $\ln(I_k) = \alpha + r t_k + \varepsilon_k$ ($I_k > 0$), returning
/// OLS, HC1 sandwich, optional cluster-robust, and optional bootstrap SEs plus diagnostics.
pub fn estimate_exponential_growth_rate(
    times: &[f64],
    incidence: &[f64],
    cluster_ids: Option<&[usize]>,
    seir_rates: Option<(f64, f64)>,
    num_bootstrap: usize,
    seed: u64,
) -> Result<GrowthRateEstimate> {
    estimate_exponential_growth_rate_parallel(
        times,
        incidence,
        cluster_ids,
        seir_rates,
        num_bootstrap,
        seed,
        0,
    )
}

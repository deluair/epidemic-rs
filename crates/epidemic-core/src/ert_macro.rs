//! Eichenbaum, Rebelo & Trabandt (2021, RFS) Epi-Macro decentralized behavioral equilibrium.
//!
//! Solves the full weekly dynamic general equilibrium where susceptible households endogenously
//! cut consumption and hours worked in response to infection risk, supporting both constant and
//! healthcare-congestion convex mortality ($\pi_d(I_t) = \pi_{d0} + \kappa I_t^2$), optional
//! vaccine arrival hazard $\delta_v$, and revenue-rebated containment taxes $\mu_t$.

use crate::error::{EpidemicError, Result};
use crate::linalg::{axpy_unrolled, dot_unrolled, solve_linear_in_place};

/// Parameters of the Eichenbaum-Rebelo-Trabandt (2021) weekly Epi-Macro model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErtParams {
    /// Weekly discount factor $\beta \in (0, 1)$ (ERT baseline: $0.96^{1/52}$).
    pub beta: f64,
    /// Labor disutility parameter $\theta > 0$ (ERT baseline: $1 / 28^2$).
    pub theta: f64,
    /// Linear labor productivity / weekly real wage $A > 0$ (ERT baseline: `39.835`).
    pub productivity_a: f64,
    /// Relative productivity of infected workers $\phi \in (0, 1]$ (ERT baseline: `0.8`).
    pub infected_productivity: f64,
    /// Optional additive utility-of-life constant $\bar{u}$ (ERT baseline: `0.0`).
    pub u_bar: f64,
    /// Consumption-channel infection parameter $\pi_1 \ge 0$.
    pub pi1: f64,
    /// Work-channel infection parameter $\pi_2 \ge 0$.
    pub pi2: f64,
    /// General-contact infection parameter $\pi_3 \ge 0$.
    pub pi3: f64,
    /// Weekly recovery probability $\pi_r \in (0, 1)$.
    pub pi_r: f64,
    /// Baseline weekly mortality probability $\pi_{d0} \in [0, 1)$.
    pub pi_d0: f64,
    /// Healthcare-congestion quadratic mortality parameter $\kappa \ge 0$ in $\pi_d(I) = \pi_{d0} + \kappa I^2$.
    pub kappa: f64,
    /// Optional weekly arrival probability of a perfect vaccine $\delta_v \in [0, 1)$ (baseline `0.0`).
    pub vaccine_arrival_prob: f64,
    /// Initial infected share $I_0 = \varepsilon \in (0, 1)$ (ERT baseline: `0.001`).
    pub initial_infected: f64,
    /// Discrete weekly simulation horizon $H$ (benchmark: `250`).
    pub horizon: usize,
}

impl ErtParams {
    /// Returns the canonical Eichenbaum, Rebelo & Trabandt (2021, RFS, Table 1) baseline
    /// calibration over `horizon` weeks (with $\pi_1, \pi_2, \pi_3$ targeting pre-behavioral
    /// 1/6 consumption, 1/6 work, 2/3 general transmission shares and $\mathcal{R}_0^{\mathrm{SIR}} = 1.527$).
    pub fn ert_2021_baseline(horizon: usize) -> Self {
        let beta = 0.96_f64.powf(1.0 / 52.0);
        let theta = 1.0 / (28.0 * 28.0);
        let productivity_a = 39.835;
        let infected_productivity = 0.8;
        let exit_rate = 7.0 / 18.0;
        let cfr = 0.005;
        let pi_d0 = cfr * exit_rate;
        let pi_r = (1.0 - cfr) * exit_rate;
        // Pre-behavioral steady state: n_ss = 28, c_ss^s = A * 28, c_ss^i = 0.8 * A * 28
        let n_ss = 28.0;
        let c_s_ss = productivity_a * n_ss;
        let c_i_ss = infected_productivity * c_s_ss;
        let r0_sir = -((1.0 - 0.60_f64).ln()) / 0.60;
        let beta_tot = r0_sir * (pi_r + pi_d0);
        Self {
            beta,
            theta,
            productivity_a,
            infected_productivity,
            u_bar: 0.0,
            pi1: (beta_tot / 6.0) / (c_s_ss * c_i_ss),
            pi2: (beta_tot / 6.0) / (n_ss * n_ss),
            pi3: (2.0 / 3.0) * beta_tot,
            pi_r,
            pi_d0,
            kappa: 0.0,
            vaccine_arrival_prob: 0.0,
            initial_infected: 0.001,
            horizon,
        }
    }

    /// Pre-epidemic steady-state hours $n_{ss} = \theta^{-1/2}$.
    pub fn steady_state_hours(&self) -> f64 {
        1.0 / self.theta.sqrt()
    }

    /// Pre-epidemic steady-state consumption $c_{ss} = A \theta^{-1/2}$.
    pub fn steady_state_consumption(&self) -> f64 {
        self.productivity_a * self.steady_state_hours()
    }

    /// Pre-epidemic steady-state lifetime utility $U_{ss}^r = u(c_{ss}, n_{ss}) / (1 - \beta)$.
    pub fn steady_state_utility(&self) -> f64 {
        let n = self.steady_state_hours();
        let c = self.steady_state_consumption();
        let flow = self.flow_utility(c, n);
        flow / (1.0 - self.beta)
    }

    /// Per-period flow utility $u(c, n) = \bar{u} + \ln(c) - \frac{\theta}{2} n^2$.
    #[inline]
    fn flow_utility(&self, c: f64, n: f64) -> f64 {
        self.u_bar + c.ln() - 0.5 * self.theta * n * n
    }

    /// Validates all economic and epidemiological parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.beta.is_finite() || self.beta <= 0.0 || self.beta >= 1.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "beta",
                value: self.beta,
                reason: "discount factor beta must lie in (0, 1)",
            });
        }
        if !self.theta.is_finite() || self.theta <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "theta",
                value: self.theta,
                reason: "labor disutility theta must be > 0",
            });
        }
        if !self.productivity_a.is_finite() || self.productivity_a <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "productivity_a",
                value: self.productivity_a,
                reason: "productivity A must be > 0",
            });
        }
        if !self.infected_productivity.is_finite()
            || self.infected_productivity <= 0.0
            || self.infected_productivity > 1.0
        {
            return Err(EpidemicError::InvalidParameter {
                name: "infected_productivity",
                value: self.infected_productivity,
                reason: "infected productivity phi must lie in (0, 1]",
            });
        }
        if !self.u_bar.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "ErtParams::u_bar",
            });
        }
        for (name, val) in [
            ("pi1", self.pi1),
            ("pi2", self.pi2),
            ("pi3", self.pi3),
            ("kappa", self.kappa),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name,
                    value: val,
                    reason: "must be finite and >= 0",
                });
            }
        }
        if !self.pi_r.is_finite()
            || !self.pi_d0.is_finite()
            || self.pi_r <= 0.0
            || self.pi_d0 < 0.0
            || (self.pi_r + self.pi_d0) >= 1.0
        {
            return Err(EpidemicError::InvalidParameter {
                name: "pi_r + pi_d0",
                value: self.pi_r + self.pi_d0,
                reason: "requires pi_r > 0, pi_d0 >= 0, and pi_r + pi_d0 < 1",
            });
        }
        if !self.vaccine_arrival_prob.is_finite()
            || !(0.0..1.0).contains(&self.vaccine_arrival_prob)
        {
            return Err(EpidemicError::InvalidParameter {
                name: "vaccine_arrival_prob",
                value: self.vaccine_arrival_prob,
                reason: "vaccine arrival probability must lie in [0, 1)",
            });
        }
        if !self.initial_infected.is_finite()
            || self.initial_infected <= 0.0
            || self.initial_infected >= 1.0
        {
            return Err(EpidemicError::InvalidParameter {
                name: "initial_infected",
                value: self.initial_infected,
                reason: "initial_infected must lie in (0, 1)",
            });
        }
        if self.horizon < 2 {
            return Err(EpidemicError::InvalidParameter {
                name: "horizon",
                value: self.horizon as f64,
                reason: "horizon must be at least 2 weeks",
            });
        }
        Ok(())
    }
}

/// Solver settings for forward-backward ERT equilibrium fixed-point shooting with Anderson acceleration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErtSolverConfig {
    /// Infinity-norm residual tolerance (default `1e-12`).
    pub tol: f64,
    /// Maximum fixed-point iterations (default `2_000`).
    pub max_iter: usize,
    /// Picard/Anderson relaxation weight $\alpha \in (0, 1]$ (default `0.5`).
    pub damping: f64,
    /// Anderson acceleration history depth $m$ (`0` disables Anderson; default `6`).
    pub anderson_memory: usize,
}

impl Default for ErtSolverConfig {
    fn default() -> Self {
        Self {
            tol: 1e-12,
            max_iter: 2_000,
            damping: 0.5,
            anderson_memory: 6,
        }
    }
}

impl ErtSolverConfig {
    fn validate(&self) -> Result<()> {
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "tol",
                value: self.tol,
                reason: "tol must be finite and > 0",
            });
        }
        if self.max_iter == 0 {
            return Err(EpidemicError::InvalidParameter {
                name: "max_iter",
                value: 0.0,
                reason: "max_iter must be >= 1",
            });
        }
        if !self.damping.is_finite() || self.damping <= 0.0 || self.damping > 1.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "damping",
                value: self.damping,
                reason: "damping must lie in (0, 1]",
            });
        }
        Ok(())
    }
}

/// Complete equilibrium trajectory and macroeconomic/welfare diagnostics from the ERT (2021) model.
#[derive(Debug, Clone, PartialEq)]
pub struct ErtEquilibrium {
    /// Susceptible population share $S_t$ (`horizon + 1` points).
    pub s: Vec<f64>,
    /// Infected population share $I_t$ (`horizon + 1` points).
    pub i: Vec<f64>,
    /// Recovered population share $R_t$ (`horizon + 1` points).
    pub r: Vec<f64>,
    /// Cumulative deceased share $D_t$ (`horizon + 1` points).
    pub d: Vec<f64>,
    /// Weekly new infections $T_t$ (`horizon` points).
    pub new_infections: Vec<f64>,
    /// Endogenous susceptible infection probability $\tau_t$ (`horizon` points).
    pub tau: Vec<f64>,
    /// Susceptible consumption $c_t^s$ (`horizon` points).
    pub c_s: Vec<f64>,
    /// Susceptible hours worked $n_t^s$ (`horizon` points).
    pub n_s: Vec<f64>,
    /// Infected consumption $c_t^i$ (`horizon` points).
    pub c_i: Vec<f64>,
    /// Infected hours worked $n_t^i$ (`horizon` points).
    pub n_i: Vec<f64>,
    /// Recovered consumption $c_t^r$ (`horizon` points).
    pub c_r: Vec<f64>,
    /// Recovered hours worked $n_t^r$ (`horizon` points).
    pub n_r: Vec<f64>,
    /// Susceptible value function $U_t^s$ (`horizon + 1` points).
    pub u_s: Vec<f64>,
    /// Infected value function $U_t^i$ (`horizon + 1` points).
    pub u_i: Vec<f64>,
    /// Recovered value function $U_t^r$ (`horizon + 1` points).
    pub u_r: Vec<f64>,
    /// Lump-sum containment tax rebate $\Gamma_t$ (`horizon` points).
    pub transfer: Vec<f64>,
    /// Aggregate consumption $C_t$ (`horizon` points).
    pub agg_consumption: Vec<f64>,
    /// Aggregate hours worked $N_t$ (`horizon` points).
    pub agg_hours: Vec<f64>,
    /// Aggregate output $Y_t$ (`horizon` points).
    pub agg_output: Vec<f64>,
    /// Aggregate consumption % deviation from pre-epidemic steady state (`horizon` points).
    pub consumption_pct_dev: Vec<f64>,
    /// Aggregate hours % deviation from pre-epidemic steady state (`horizon` points).
    pub hours_pct_dev: Vec<f64>,
    /// Aggregate output % deviation from pre-epidemic steady state (`horizon` points).
    pub output_pct_dev: Vec<f64>,
    /// Initial aggregate present-value welfare $W_0 = S_0 U_0^s + I_0 U_0^i + R_0 U_0^r$.
    pub welfare_w0: f64,
    /// Permanent consumption-equivalent welfare change $\lambda_{\mathrm{CE}} = \exp((1-\beta)(W_0 - U_{ss}^r)) - 1$.
    pub consumption_equivalent_loss: f64,
    /// Peak weekly infection share $\max_t I_t$.
    pub peak_infected: f64,
    /// Final cumulative death share $D_H$.
    pub final_deaths: f64,
    /// Peak percentage drop in aggregate consumption $\min_t \hat{C}_t$.
    pub trough_consumption_pct: f64,
    /// Number of fixed-point iterations executed.
    pub iterations: usize,
    /// Maximum Euler / FOC / budget residual across all periods.
    pub max_euler_residual: f64,
}

/// Calibrates $(\pi_1, \pi_2, \pi_3)$ for exact pre-behavioral transmission shares `(share_c, share_n, share_other)`
/// and target pre-behavioral SIR reproduction number `target_r0_sir`.
pub fn calibrate_transmission_weights(
    params: &ErtParams,
    share_c: f64,
    share_n: f64,
    share_other: f64,
    target_r0_sir: f64,
) -> Result<(f64, f64, f64)> {
    params.validate()?;
    for (name, val) in [
        ("share_c", share_c),
        ("share_n", share_n),
        ("share_other", share_other),
    ] {
        if !val.is_finite() || val < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name,
                value: val,
                reason: "transmission share must be finite and >= 0",
            });
        }
    }
    let sum = share_c + share_n + share_other;
    if (sum - 1.0).abs() > 1e-6 {
        return Err(EpidemicError::InvalidParameter {
            name: "share_sum",
            value: sum,
            reason: "transmission shares must sum to 1.0",
        });
    }
    if !target_r0_sir.is_finite() || target_r0_sir <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "target_r0_sir",
            value: target_r0_sir,
            reason: "target_r0_sir must be finite and > 0",
        });
    }

    let n_ss = params.steady_state_hours();
    let c_s_ss = params.steady_state_consumption();
    let c_i_ss = params.infected_productivity * c_s_ss;
    let beta_tot = target_r0_sir * (params.pi_r + params.pi_d0);

    let pi1 = (share_c * beta_tot) / (c_s_ss * c_i_ss);
    let pi2 = (share_n * beta_tot) / (n_ss * n_ss);
    let pi3 = share_other * beta_tot;
    Ok((pi1, pi2, pi3))
}

/// Cancellation-free exact positive root of static FOC $a_{\mathrm{eff}} / (a_{\mathrm{eff}} n + \Gamma) = \theta n$.
#[inline]
fn solve_static_labor(a_eff: f64, theta: f64, gamma_t: f64) -> f64 {
    let b = theta * gamma_t;
    let disc = (b * b + 4.0 * theta * a_eff * a_eff).sqrt();
    2.0 * a_eff / (b + disc)
}

/// Cancellation-free exact optimal susceptible labor solving
/// $A / (A n + \Gamma) - \theta n - M = 0$ with $n \ge 0$.
#[inline]
fn solve_susceptible_labor(a: f64, theta: f64, gamma_t: f64, m_t: f64) -> f64 {
    if gamma_t > 0.0 && m_t * gamma_t >= a {
        return 0.0;
    }
    let b = m_t * a + theta * gamma_t;
    let diff = m_t * a - theta * gamma_t;
    let disc = (diff * diff + 4.0 * theta * a * a).sqrt();
    if b <= 0.0 {
        ((-b + disc) / (2.0 * theta * a)).max(0.0)
    } else {
        (2.0 * (a - m_t * gamma_t) / (b + disc)).max(0.0)
    }
}

/// Preallocated flat buffers for zero-allocation forward-backward ERT equilibrium sweeps.
struct SweepState {
    s: Vec<f64>,
    i: Vec<f64>,
    r: Vec<f64>,
    d: Vec<f64>,
    new_inf: Vec<f64>,
    tau: Vec<f64>,
    c_s: Vec<f64>,
    n_s_in: Vec<f64>,
    c_i: Vec<f64>,
    n_i: Vec<f64>,
    c_r: Vec<f64>,
    n_r: Vec<f64>,
    u_s: Vec<f64>,
    u_i: Vec<f64>,
    u_r: Vec<f64>,
    gamma_in: Vec<f64>,
    n_s_out: Vec<f64>,
    gamma_out: Vec<f64>,
    m_marginal: Vec<f64>,
}

impl SweepState {
    fn with_horizon(h: usize) -> Self {
        Self {
            s: vec![0.0_f64; h + 1],
            i: vec![0.0_f64; h + 1],
            r: vec![0.0_f64; h + 1],
            d: vec![0.0_f64; h + 1],
            new_inf: vec![0.0_f64; h],
            tau: vec![0.0_f64; h],
            c_s: vec![0.0_f64; h],
            n_s_in: vec![0.0_f64; h],
            c_i: vec![0.0_f64; h],
            n_i: vec![0.0_f64; h],
            c_r: vec![0.0_f64; h],
            n_r: vec![0.0_f64; h],
            u_s: vec![0.0_f64; h + 1],
            u_i: vec![0.0_f64; h + 1],
            u_r: vec![0.0_f64; h + 1],
            gamma_in: vec![0.0_f64; h],
            n_s_out: vec![0.0_f64; h],
            gamma_out: vec![0.0_f64; h],
            m_marginal: vec![0.0_f64; h],
        }
    }
}

/// Executes one forward epidemiological pass and backward Bellman pass into preallocated `out`
/// with zero heap allocations, fast-pathing laissez-faire (`!has_tax`) to avoid redundant
/// static-labor square roots and steady-state recovered/infected log utilities.
fn forward_backward_sweep_into(
    params: &ErtParams,
    mu_path: &[f64],
    has_tax: bool,
    n_s_in: &[f64],
    gamma_in: &[f64],
    out: &mut SweepState,
) -> Result<()> {
    let h = params.horizon;
    let a = params.productivity_a;
    let phi = params.infected_productivity;
    let theta = params.theta;
    let beta = params.beta;
    let delta_v = params.vaccine_arrival_prob;

    out.n_s_in.copy_from_slice(n_s_in);
    out.gamma_in.copy_from_slice(gamma_in);

    out.s[0] = 1.0 - params.initial_infected;
    out.i[0] = params.initial_infected;
    out.r[0] = 0.0;
    out.d[0] = 0.0;

    let n_ss = params.steady_state_hours();
    let c_ss = params.steady_state_consumption();
    let c_i_ss = phi * c_ss;
    let u_r_ss = params.steady_state_utility();
    let flow_i_ss = params.flow_utility(c_i_ss, n_ss);
    let u_i_ss = (flow_i_ss + beta * params.pi_r * u_r_ss)
        / (1.0 - beta * (1.0 - params.pi_r - params.pi_d0));

    // Forward epidemic pass t = 0 .. h-1
    if !has_tax {
        for t in 0..h {
            let ns = n_s_in[t].max(0.0);
            let cs = a * ns;
            if cs <= 0.0 || !cs.is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "ert_macro::forward_backward_sweep (non-positive consumption)",
                });
            }
            out.n_r[t] = n_ss;
            out.c_r[t] = c_ss;
            out.n_i[t] = n_ss;
            out.c_i[t] = c_i_ss;
            out.c_s[t] = cs;
            out.gamma_out[t] = 0.0;

            let it = out.i[t];
            let st = out.s[t];
            let rt = out.r[t];

            let tau_t =
                (params.pi1 * cs * (it * c_i_ss) + params.pi2 * ns * (it * n_ss) + params.pi3 * it)
                    .clamp(0.0, 1.0);
            let t_new = st * tau_t;
            let pi_d_t = (params.pi_d0 + params.kappa * it * it).min(1.0 - params.pi_r);

            out.tau[t] = tau_t;
            out.new_inf[t] = t_new;
            out.s[t + 1] = (st - t_new).max(0.0);
            out.i[t + 1] = (it + t_new - (params.pi_r + pi_d_t) * it).max(0.0);
            out.r[t + 1] = rt + params.pi_r * it;
            out.d[t + 1] = out.d[t] + pi_d_t * it;
        }
    } else {
        for t in 0..h {
            let mu = mu_path[t];
            let gam = gamma_in[t].max(0.0);
            let one_plus_mu = 1.0 + mu;

            let nr = solve_static_labor(a, theta, gam);
            let cr = (a * nr + gam) / one_plus_mu;
            let ni = solve_static_labor(phi * a, theta, gam);
            let ci = (phi * a * ni + gam) / one_plus_mu;
            let ns = n_s_in[t].max(0.0);
            let cs = (a * ns + gam) / one_plus_mu;
            if cs <= 0.0 || !cs.is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "ert_macro::forward_backward_sweep (non-positive consumption)",
                });
            }

            out.n_r[t] = nr;
            out.c_r[t] = cr;
            out.n_i[t] = ni;
            out.c_i[t] = ci;
            out.c_s[t] = cs;

            let it = out.i[t];
            let st = out.s[t];
            let rt = out.r[t];

            let tau_t =
                (params.pi1 * cs * (it * ci) + params.pi2 * ns * (it * ni) + params.pi3 * it)
                    .clamp(0.0, 1.0);
            let t_new = st * tau_t;
            let pi_d_t = (params.pi_d0 + params.kappa * it * it).min(1.0 - params.pi_r);

            out.tau[t] = tau_t;
            out.new_inf[t] = t_new;
            out.s[t + 1] = (st - t_new).max(0.0);
            out.i[t + 1] = (it + t_new - (params.pi_r + pi_d_t) * it).max(0.0);
            out.r[t + 1] = rt + params.pi_r * it;
            out.d[t + 1] = out.d[t] + pi_d_t * it;

            // Exact ERT (2021, RFS, Eq. 18) government budget balance over living population (S_t + I_t + R_t):
            // (S_t + I_t + R_t) * Gamma_t = mu_t * (S_t * c_t^s + I_t * c_t^i + R_t * c_t^r), preserving C_t == Y_t.
            let living = st + it + rt;
            out.gamma_out[t] = if living > 0.0 {
                mu * (st * cs + it * ci + rt * cr) / living
            } else {
                0.0
            };
        }
    }

    // Terminal steady-state Bellman values at t = H
    out.u_r[h] = u_r_ss;
    out.u_i[h] = u_i_ss;
    out.u_s[h] = u_r_ss;

    // Backward Bellman pass t = H-1 .. 0
    if !has_tax {
        let m_pref = params.pi1 * a * c_i_ss + params.pi2 * n_ss;
        let tau_pref = params.pi1 * a * c_i_ss + params.pi2 * n_ss;
        for t in (0..h).rev() {
            let it = out.i[t];
            let pi_d_t = (params.pi_d0 + params.kappa * it * it).min(1.0 - params.pi_r);

            out.u_r[t] = u_r_ss;
            out.u_i[t] = flow_i_ss
                + beta * ((1.0 - params.pi_r - pi_d_t) * out.u_i[t + 1] + params.pi_r * u_r_ss);

            let u_uninfected_next = (1.0 - delta_v) * out.u_s[t + 1] + delta_v * u_r_ss;
            let delta_next = beta * (u_uninfected_next - out.u_i[t + 1]);
            let m_t = delta_next * m_pref * it;
            out.m_marginal[t] = m_t;

            // Exact zero-transfer susceptible labor root: A / (A n) - theta n - M = 0 => theta n^2 + M n - 1 = 0
            let disc = (m_t * m_t + 4.0 * theta).sqrt();
            let ns_opt = if m_t <= 0.0 {
                ((-m_t + disc) / (2.0 * theta)).max(0.0)
            } else {
                (2.0 / (m_t + disc)).max(0.0)
            };
            let cs_opt = a * ns_opt;
            if cs_opt <= 0.0 || !cs_opt.is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "ert_macro::forward_backward_sweep (backward optimal consumption)",
                });
            }
            let tau_opt = (tau_pref * ns_opt * it + params.pi3 * it).clamp(0.0, 1.0);
            out.u_s[t] = params.flow_utility(cs_opt, ns_opt)
                + beta * ((1.0 - tau_opt) * u_uninfected_next + tau_opt * out.u_i[t + 1]);
            out.n_s_out[t] = ns_opt;
        }
    } else {
        for t in (0..h).rev() {
            let mu = mu_path[t];
            let gam = gamma_in[t].max(0.0);
            let one_plus_mu = 1.0 + mu;
            let it = out.i[t];
            let pi_d_t = (params.pi_d0 + params.kappa * it * it).min(1.0 - params.pi_r);

            out.u_r[t] = params.flow_utility(out.c_r[t], out.n_r[t]) + beta * out.u_r[t + 1];
            out.u_i[t] = params.flow_utility(out.c_i[t], out.n_i[t])
                + beta
                    * ((1.0 - params.pi_r - pi_d_t) * out.u_i[t + 1]
                        + params.pi_r * out.u_r[t + 1]);

            let u_uninfected_next = (1.0 - delta_v) * out.u_s[t + 1] + delta_v * out.u_r[t + 1];
            let delta_next = beta * (u_uninfected_next - out.u_i[t + 1]);
            let m_t = delta_next
                * (params.pi1 * (a / one_plus_mu) * (it * out.c_i[t])
                    + params.pi2 * (it * out.n_i[t]));
            out.m_marginal[t] = m_t;

            let ns_opt = solve_susceptible_labor(a, theta, gam, m_t);
            let cs_opt = (a * ns_opt + gam) / one_plus_mu;
            if cs_opt <= 0.0 || !cs_opt.is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "ert_macro::forward_backward_sweep (backward optimal consumption)",
                });
            }
            let tau_opt = (params.pi1 * cs_opt * (it * out.c_i[t])
                + params.pi2 * ns_opt * (it * out.n_i[t])
                + params.pi3 * it)
                .clamp(0.0, 1.0);

            out.u_s[t] = params.flow_utility(cs_opt, ns_opt)
                + beta * ((1.0 - tau_opt) * u_uninfected_next + tau_opt * out.u_i[t + 1]);
            out.n_s_out[t] = ns_opt;
        }
    }

    Ok(())
}

/// Computes Type-II Anderson acceleration candidate update into `z_next` using contiguous flat
/// ring-buffer histories `dz_flat` and `df_flat` (`hist_len` rows of length `dim`) with zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn anderson_step_flat_into(
    z_curr: &[f64],
    f_curr: &[f64],
    dz_flat: &[f64],
    df_flat: &[f64],
    hist_len: usize,
    dim: usize,
    damping: f64,
    gram_buf: &mut [f64],
    rhs_buf: &mut [f64],
    z_next: &mut [f64],
) -> bool {
    let m = hist_len;
    if m == 0 {
        return false;
    }

    let mut trace = 0.0_f64;
    for i in 0..m {
        let df_i = &df_flat[i * dim..(i + 1) * dim];
        rhs_buf[i] = dot_unrolled(df_i, f_curr);
        for j in i..m {
            let df_j = &df_flat[j * dim..(j + 1) * dim];
            let dot = dot_unrolled(df_i, df_j);
            gram_buf[i * m + j] = dot;
            gram_buf[j * m + i] = dot;
            if i == j {
                trace += dot;
            }
        }
    }
    let reg = 1e-14 * (trace / (m as f64)).max(1e-30);
    for i in 0..m {
        gram_buf[i * m + i] += reg;
    }

    if solve_linear_in_place(&mut gram_buf[..m * m], &mut rhs_buf[..m], m).is_err() {
        return false;
    }
    if rhs_buf[..m].iter().any(|g| !g.is_finite()) {
        return false;
    }

    for k in 0..dim {
        z_next[k] = z_curr[k] + damping * f_curr[k];
    }
    for (i, &gi) in rhs_buf[..m].iter().enumerate() {
        if gi != 0.0 {
            axpy_unrolled(-gi, &dz_flat[i * dim..(i + 1) * dim], z_next);
            axpy_unrolled(-damping * gi, &df_flat[i * dim..(i + 1) * dim], z_next);
        }
    }
    true
}

/// Reusable workspace for zero-allocation repeated ERT (2021) containment equilibria solves
/// (e.g., policy grid search and golden-section refinement).
struct ErtWorkspace {
    sweep: SweepState,
    cand_sweep: SweepState,
    z: Vec<f64>,
    f_curr: Vec<f64>,
    cand_f: Vec<f64>,
    cand_z: Vec<f64>,
    zero_gamma: Vec<f64>,
    dz_flat: Vec<f64>,
    df_flat: Vec<f64>,
    gram_buf: Vec<f64>,
    rhs_buf: Vec<f64>,
}

impl ErtWorkspace {
    fn new(horizon: usize, max_dim: usize, anderson_memory: usize) -> Self {
        let m_cap = anderson_memory.max(1);
        Self {
            sweep: SweepState::with_horizon(horizon),
            cand_sweep: SweepState::with_horizon(horizon),
            z: vec![0.0_f64; max_dim],
            f_curr: vec![0.0_f64; max_dim],
            cand_f: vec![0.0_f64; max_dim],
            cand_z: vec![0.0_f64; max_dim],
            zero_gamma: vec![0.0_f64; horizon],
            dz_flat: vec![0.0_f64; anderson_memory * max_dim],
            df_flat: vec![0.0_f64; anderson_memory * max_dim],
            gram_buf: vec![0.0_f64; m_cap * m_cap],
            rhs_buf: vec![0.0_f64; m_cap],
        }
    }
}

/// Solves the laissez-faire ($\mu_t \equiv 0$) Eichenbaum-Rebelo-Trabandt (2021) decentralized
/// behavioral equilibrium over `params.horizon` weeks.
pub fn solve_ert_equilibrium(
    params: &ErtParams,
    config: &ErtSolverConfig,
) -> Result<ErtEquilibrium> {
    params.validate()?;
    let zero_mu = vec![0.0_f64; params.horizon];
    solve_ert_containment(params, &zero_mu, config)
}

/// Solves the decentralized ERT (2021) equilibrium using reusable `ws` without allocating
/// any solver scratch vectors inside the outer policy-optimization loop.
fn solve_ert_containment_with_workspace(
    params: &ErtParams,
    mu_path: &[f64],
    config: &ErtSolverConfig,
    ws: &mut ErtWorkspace,
) -> Result<ErtEquilibrium> {
    params.validate()?;
    config.validate()?;
    if mu_path.len() != params.horizon {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("mu_path len == {}", params.horizon),
            actual: format!("len == {}", mu_path.len()),
        });
    }
    for &mu in mu_path {
        if !mu.is_finite() || mu < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "mu_path",
                value: mu,
                reason: "containment tax rate must be finite and >= 0",
            });
        }
    }

    let h = params.horizon;
    let has_tax = mu_path.iter().any(|&mu| mu > 0.0);
    let dim = if has_tax { 2 * h } else { h };
    let a = params.productivity_a;
    let theta = params.theta;

    if ws.z.len() < dim {
        ws.z.resize(dim, 0.0);
        ws.f_curr.resize(dim, 0.0);
        ws.cand_f.resize(dim, 0.0);
        ws.cand_z.resize(dim, 0.0);
    }
    let m_cap = config.anderson_memory;
    if ws.dz_flat.len() < m_cap * dim {
        ws.dz_flat.resize(m_cap * dim, 0.0);
        ws.df_flat.resize(m_cap * dim, 0.0);
    }

    // Exact tax-distorted steady-state initialization.
    for t in 0..h {
        let mu = mu_path[t];
        let n0 = 1.0 / (theta * (1.0 + mu)).sqrt();
        ws.z[t] = n0;
        if has_tax {
            ws.z[h + t] = mu * a * n0;
        }
    }

    let c_scale = params.steady_state_consumption().max(1.0);
    let zero_gamma = &ws.zero_gamma;
    let eval_operator_into =
        |z_vec: &[f64], sw: &mut SweepState, f_out: &mut [f64]| -> Result<f64> {
            let n_in = &z_vec[0..h];
            let g_in = if has_tax {
                &z_vec[h..2 * h]
            } else {
                &zero_gamma[..]
            };
            forward_backward_sweep_into(params, mu_path, has_tax, n_in, g_in, sw)?;
            let mut res_inf = 0.0_f64;
            for t in 0..h {
                let diff_n = sw.n_s_out[t] - z_vec[t];
                f_out[t] = diff_n;
                res_inf = res_inf.max(diff_n.abs());
            }
            if has_tax {
                for t in 0..h {
                    let diff_g = sw.gamma_out[t] - z_vec[h + t];
                    f_out[h + t] = diff_g;
                    res_inf = res_inf.max(diff_g.abs() / c_scale);
                }
            }
            Ok(res_inf)
        };

    let mut res_inf = eval_operator_into(&ws.z[..dim], &mut ws.sweep, &mut ws.f_curr[..dim])?;

    let mut hist_len = 0_usize;
    let mut ring_pos = 0_usize;
    let mut iterations = 0_usize;

    while res_inf > config.tol && iterations < config.max_iter {
        iterations += 1;

        let mut accepted = false;
        if m_cap > 0 && hist_len > 0 {
            let ok = anderson_step_flat_into(
                &ws.z[..dim],
                &ws.f_curr[..dim],
                &ws.dz_flat[..m_cap * dim],
                &ws.df_flat[..m_cap * dim],
                hist_len,
                dim,
                config.damping,
                &mut ws.gram_buf,
                &mut ws.rhs_buf,
                &mut ws.cand_z[..dim],
            );
            if ok {
                for v in &mut ws.cand_z[..dim] {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
                if let Ok(cand_res) =
                    eval_operator_into(&ws.cand_z[..dim], &mut ws.cand_sweep, &mut ws.cand_f[..dim])
                {
                    if cand_res.is_finite() && cand_res <= 10.0 * res_inf.max(config.tol) {
                        let slot = ring_pos * dim..(ring_pos + 1) * dim;
                        for (k, idx) in slot.enumerate() {
                            ws.dz_flat[idx] = ws.cand_z[k] - ws.z[k];
                            ws.df_flat[idx] = ws.cand_f[k] - ws.f_curr[k];
                        }
                        ring_pos = (ring_pos + 1) % m_cap;
                        if hist_len < m_cap {
                            hist_len += 1;
                        }
                        std::mem::swap(&mut ws.z, &mut ws.cand_z);
                        std::mem::swap(&mut ws.sweep, &mut ws.cand_sweep);
                        std::mem::swap(&mut ws.f_curr, &mut ws.cand_f);
                        res_inf = cand_res;
                        accepted = true;
                    }
                }
            }
        }

        if !accepted {
            for k in 0..dim {
                ws.cand_z[k] = (ws.z[k] + config.damping * ws.f_curr[k]).max(0.0);
            }
            let next_res =
                eval_operator_into(&ws.cand_z[..dim], &mut ws.cand_sweep, &mut ws.cand_f[..dim])?;
            if m_cap > 0 {
                let slot = ring_pos * dim..(ring_pos + 1) * dim;
                for (k, idx) in slot.enumerate() {
                    ws.dz_flat[idx] = ws.cand_z[k] - ws.z[k];
                    ws.df_flat[idx] = ws.cand_f[k] - ws.f_curr[k];
                }
                ring_pos = (ring_pos + 1) % m_cap;
                if hist_len < m_cap {
                    hist_len += 1;
                }
            }
            std::mem::swap(&mut ws.z, &mut ws.cand_z);
            std::mem::swap(&mut ws.sweep, &mut ws.cand_sweep);
            std::mem::swap(&mut ws.f_curr, &mut ws.cand_f);
            res_inf = next_res;
        }
    }

    if res_inf > config.tol {
        return Err(EpidemicError::ConvergenceFailure {
            algorithm: "ert_macro::solve_ert_containment",
            iterations,
            residual: res_inf,
        });
    }

    let sweep = &ws.sweep;

    // Independent verification of Euler/FOC, budget, and population conservation residuals.
    let mut max_euler_residual = 0.0_f64;
    for t in 0..h {
        let gam = sweep.gamma_in[t];
        let ns = sweep.n_s_in[t];
        let foc_s = if ns == 0.0 && gam > 0.0 && sweep.m_marginal[t] * gam >= a {
            0.0
        } else {
            (a / (a * ns + gam) - theta * ns - sweep.m_marginal[t]).abs()
        };
        let foc_r = (a / (a * sweep.n_r[t] + gam) - theta * sweep.n_r[t]).abs();
        let phi_a = params.infected_productivity * a;
        let foc_i = (phi_a / (phi_a * sweep.n_i[t] + gam) - theta * sweep.n_i[t]).abs();
        let budget_res =
            (gam - sweep.gamma_out[t]).abs() / params.steady_state_consumption().max(1.0);
        let mass_res = (sweep.s[t] + sweep.i[t] + sweep.r[t] + sweep.d[t] - 1.0).abs();
        max_euler_residual = max_euler_residual
            .max(foc_s)
            .max(foc_r)
            .max(foc_i)
            .max(budget_res)
            .max(mass_res);
    }
    let final_mass_res = (sweep.s[h] + sweep.i[h] + sweep.r[h] + sweep.d[h] - 1.0).abs();
    max_euler_residual = max_euler_residual.max(final_mass_res);

    // Compute aggregate macroeconomic series and welfare metrics.
    let n_ss = params.steady_state_hours();
    let c_ss = params.steady_state_consumption();
    let y_ss = c_ss;

    let mut agg_consumption = Vec::with_capacity(h);
    let mut agg_hours = Vec::with_capacity(h);
    let mut agg_output = Vec::with_capacity(h);
    let mut consumption_pct_dev = Vec::with_capacity(h);
    let mut hours_pct_dev = Vec::with_capacity(h);
    let mut output_pct_dev = Vec::with_capacity(h);
    let mut trough_consumption_pct = f64::INFINITY;

    for t in 0..h {
        let st = sweep.s[t];
        let it = sweep.i[t];
        let rt = sweep.r[t];
        let ct = st * sweep.c_s[t] + it * sweep.c_i[t] + rt * sweep.c_r[t];
        let nt = st * sweep.n_s_in[t] + it * sweep.n_i[t] + rt * sweep.n_r[t];
        let yt = a
            * (st * sweep.n_s_in[t]
                + params.infected_productivity * it * sweep.n_i[t]
                + rt * sweep.n_r[t]);
        let c_dev = 100.0 * (ct - c_ss) / c_ss;
        let n_dev = 100.0 * (nt - n_ss) / n_ss;
        let y_dev = 100.0 * (yt - y_ss) / y_ss;
        if c_dev < trough_consumption_pct {
            trough_consumption_pct = c_dev;
        }
        agg_consumption.push(ct);
        agg_hours.push(nt);
        agg_output.push(yt);
        consumption_pct_dev.push(c_dev);
        hours_pct_dev.push(n_dev);
        output_pct_dev.push(y_dev);
    }

    let welfare_w0 =
        sweep.s[0] * sweep.u_s[0] + sweep.i[0] * sweep.u_i[0] + sweep.r[0] * sweep.u_r[0];
    let u_ss = params.steady_state_utility();
    let consumption_equivalent_loss = ((1.0 - params.beta) * (welfare_w0 - u_ss)).exp_m1();
    let peak_infected = sweep.i.iter().copied().fold(0.0_f64, f64::max);
    let final_deaths = sweep.d[h];

    Ok(ErtEquilibrium {
        s: sweep.s.clone(),
        i: sweep.i.clone(),
        r: sweep.r.clone(),
        d: sweep.d.clone(),
        new_infections: sweep.new_inf.clone(),
        tau: sweep.tau.clone(),
        c_s: sweep.c_s.clone(),
        n_s: sweep.n_s_in.clone(),
        c_i: sweep.c_i.clone(),
        n_i: sweep.n_i.clone(),
        c_r: sweep.c_r.clone(),
        n_r: sweep.n_r.clone(),
        u_s: sweep.u_s.clone(),
        u_i: sweep.u_i.clone(),
        u_r: sweep.u_r.clone(),
        transfer: sweep.gamma_in.clone(),
        agg_consumption,
        agg_hours,
        agg_output,
        consumption_pct_dev,
        hours_pct_dev,
        output_pct_dev,
        welfare_w0,
        consumption_equivalent_loss,
        peak_infected,
        final_deaths,
        trough_consumption_pct,
        iterations,
        max_euler_residual,
    })
}

/// Solves the decentralized ERT (2021) equilibrium under a given containment consumption tax
/// path `mu_path` (length `params.horizon`) with balanced-budget lump-sum transfers $\Gamma_t$.
pub fn solve_ert_containment(
    params: &ErtParams,
    mu_path: &[f64],
    config: &ErtSolverConfig,
) -> Result<ErtEquilibrium> {
    params.validate()?;
    config.validate()?;
    let h = params.horizon;
    let has_tax = mu_path.iter().any(|&mu| mu > 0.0);
    let dim = if has_tax { 2 * h } else { h };
    let mut ws = ErtWorkspace::new(h, dim, config.anderson_memory);
    solve_ert_containment_with_workspace(params, mu_path, config, &mut ws)
}

/// Simulates the non-behavioral pre-precaution SIR macroeconomic counterfactual
/// (ERT 2021, Section 3.1) where susceptible agents hold labor fixed at $n_{ss} = \theta^{-1/2}$
/// and ignore private infection risk.
pub fn simulate_ert_fixed_behavior(params: &ErtParams) -> Result<ErtEquilibrium> {
    params.validate()?;
    let h = params.horizon;
    let n_ss = params.steady_state_hours();
    let c_ss = params.steady_state_consumption();
    let zero_mu = vec![0.0_f64; h];
    let zero_gamma = vec![0.0_f64; h];
    let fixed_ns = vec![n_ss; h];

    let mut sweep = SweepState::with_horizon(h);
    forward_backward_sweep_into(params, &zero_mu, false, &fixed_ns, &zero_gamma, &mut sweep)?;
    let a = params.productivity_a;
    let beta = params.beta;
    let delta_v = params.vaccine_arrival_prob;

    // Recompute susceptible realized utility along the fixed-labor path (not optimal n_s_out).
    let mut u_s_fixed = vec![0.0_f64; h + 1];
    u_s_fixed[h] = sweep.u_r[h];
    for t in (0..h).rev() {
        let u_uninf_next = (1.0 - delta_v) * u_s_fixed[t + 1] + delta_v * sweep.u_r[t + 1];
        u_s_fixed[t] = params.flow_utility(c_ss, n_ss)
            + beta * ((1.0 - sweep.tau[t]) * u_uninf_next + sweep.tau[t] * sweep.u_i[t + 1]);
    }

    let mut agg_consumption = Vec::with_capacity(h);
    let mut agg_hours = Vec::with_capacity(h);
    let mut agg_output = Vec::with_capacity(h);
    let mut consumption_pct_dev = Vec::with_capacity(h);
    let mut hours_pct_dev = Vec::with_capacity(h);
    let mut output_pct_dev = Vec::with_capacity(h);
    let mut trough_consumption_pct = f64::INFINITY;

    for t in 0..h {
        let st = sweep.s[t];
        let it = sweep.i[t];
        let rt = sweep.r[t];
        let ct = st * sweep.c_s[t] + it * sweep.c_i[t] + rt * sweep.c_r[t];
        let nt = st * fixed_ns[t] + it * sweep.n_i[t] + rt * sweep.n_r[t];
        let yt = a
            * (st * fixed_ns[t]
                + params.infected_productivity * it * sweep.n_i[t]
                + rt * sweep.n_r[t]);
        let c_dev = 100.0 * (ct - c_ss) / c_ss;
        let n_dev = 100.0 * (nt - n_ss) / n_ss;
        let y_dev = 100.0 * (yt - c_ss) / c_ss;
        if c_dev < trough_consumption_pct {
            trough_consumption_pct = c_dev;
        }
        agg_consumption.push(ct);
        agg_hours.push(nt);
        agg_output.push(yt);
        consumption_pct_dev.push(c_dev);
        hours_pct_dev.push(n_dev);
        output_pct_dev.push(y_dev);
    }

    let welfare_w0 =
        sweep.s[0] * u_s_fixed[0] + sweep.i[0] * sweep.u_i[0] + sweep.r[0] * sweep.u_r[0];
    let u_ss = params.steady_state_utility();
    let consumption_equivalent_loss = ((1.0 - beta) * (welfare_w0 - u_ss)).exp_m1();
    let peak_infected = sweep.i.iter().copied().fold(0.0_f64, f64::max);
    let final_deaths = sweep.d[h];

    Ok(ErtEquilibrium {
        s: sweep.s,
        i: sweep.i,
        r: sweep.r,
        d: sweep.d,
        new_infections: sweep.new_inf,
        tau: sweep.tau,
        c_s: sweep.c_s,
        n_s: fixed_ns,
        c_i: sweep.c_i,
        n_i: sweep.n_i,
        c_r: sweep.c_r,
        n_r: sweep.n_r,
        u_s: u_s_fixed,
        u_i: sweep.u_i,
        u_r: sweep.u_r,
        transfer: zero_gamma,
        agg_consumption,
        agg_hours,
        agg_output,
        consumption_pct_dev,
        hours_pct_dev,
        output_pct_dev,
        welfare_w0,
        consumption_equivalent_loss,
        peak_infected,
        final_deaths,
        trough_consumption_pct,
        iterations: 1,
        max_euler_residual: 0.0,
    })
}

/// Finds the social-welfare-maximizing simple infection-proportional containment rule
/// $\mu_t = \alpha_{\mathrm{tax}} I_t^{\mathrm{LF}}$ ($\alpha_{\mathrm{tax}} \in [0, \text{max\_slope}]$)
/// via parallel coarse grid search (`num_threads == 0` uses `available_parallelism`) + golden-section refinement.
pub fn optimize_ert_proportional_containment_parallel(
    params: &ErtParams,
    solver_config: &ErtSolverConfig,
    max_slope: f64,
    grid_points: usize,
    num_threads: usize,
) -> Result<(f64, ErtEquilibrium)> {
    params.validate()?;
    solver_config.validate()?;
    if !max_slope.is_finite() || max_slope <= 0.0 || grid_points < 3 {
        return Err(EpidemicError::InvalidParameter {
            name: "max_slope/grid_points",
            value: max_slope,
            reason: "requires finite max_slope > 0 and grid_points >= 3",
        });
    }

    let lf = solve_ert_equilibrium(params, solver_config)?;
    let h = params.horizon;
    let mut gs_ws = ErtWorkspace::new(h, 2 * h, solver_config.anderson_memory);
    let mut gs_mu = vec![0.0_f64; h];
    let mut eval_alpha = |alpha: f64| -> Result<ErtEquilibrium> {
        if alpha <= 0.0 {
            return Ok(lf.clone());
        }
        for t in 0..h {
            gs_mu[t] = (alpha * lf.i[t]).max(0.0);
        }
        solve_ert_containment_with_workspace(params, &gs_mu, solver_config, &mut gs_ws)
    };

    let n_grid_evals = grid_points - 1;
    let hw = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let requested = if num_threads == 0 { hw } else { num_threads };
    let workers = requested.min(n_grid_evals).max(1);
    let chunk = n_grid_evals.div_ceil(workers);
    let lf_ref = &lf;
    let mut grid_outcomes: Vec<Option<ErtEquilibrium>> = vec![None; n_grid_evals];

    std::thread::scope(|scope| {
        let mut rem = grid_outcomes.as_mut_slice();
        let mut g_start = 0_usize;
        while g_start < n_grid_evals {
            let len = chunk.min(n_grid_evals - g_start);
            let (slot, next_rem) = rem.split_at_mut(len);
            rem = next_rem;
            let gs = g_start;
            g_start += len;

            scope.spawn(move || {
                let mut mu = vec![0.0_f64; h];
                let mut thread_ws = ErtWorkspace::new(h, 2 * h, solver_config.anderson_memory);
                for (offset, out_eq) in slot.iter_mut().enumerate() {
                    let k = gs + offset + 1;
                    let alpha = max_slope * (k as f64) / ((grid_points - 1) as f64);
                    for t in 0..h {
                        mu[t] = (alpha * lf_ref.i[t]).max(0.0);
                    }
                    if let Ok(eq) = solve_ert_containment_with_workspace(
                        params,
                        &mu,
                        solver_config,
                        &mut thread_ws,
                    ) {
                        *out_eq = Some(eq);
                    }
                }
            });
        }
    });

    let mut best_idx = 0_usize;
    let mut best_eq = lf.clone();
    for (offset, maybe_eq) in grid_outcomes.into_iter().enumerate() {
        if let Some(eq) = maybe_eq {
            if eq.welfare_w0 > best_eq.welfare_w0 {
                best_idx = offset + 1;
                best_eq = eq;
            }
        }
    }

    let step = max_slope / ((grid_points - 1) as f64);
    let mut lo = if best_idx == 0 {
        0.0
    } else {
        ((best_idx - 1) as f64) * step
    };
    let mut hi = if best_idx + 1 >= grid_points {
        max_slope
    } else {
        ((best_idx + 1) as f64) * step
    };

    // Golden-section search on [lo, hi].
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut x1 = hi - INV_PHI * (hi - lo);
    let mut x2 = lo + INV_PHI * (hi - lo);
    let mut eq1 = eval_alpha(x1)?;
    let mut eq2 = eval_alpha(x2)?;

    for _ in 0..16 {
        if (hi - lo) <= 1e-4 * max_slope {
            break;
        }
        if eq1.welfare_w0 >= eq2.welfare_w0 {
            hi = x2;
            x2 = x1;
            eq2 = eq1;
            x1 = hi - INV_PHI * (hi - lo);
            eq1 = eval_alpha(x1)?;
        } else {
            lo = x1;
            x1 = x2;
            eq1 = eq2;
            x2 = lo + INV_PHI * (hi - lo);
            eq2 = eval_alpha(x2)?;
        }
    }

    let mut best_alpha = (best_idx as f64) * step;
    for (cand_a, cand_eq) in [(x1, eq1), (x2, eq2)] {
        if cand_eq.welfare_w0 > best_eq.welfare_w0 {
            best_alpha = cand_a;
            best_eq = cand_eq;
        }
    }
    Ok((best_alpha, best_eq))
}

/// Finds the social-welfare-maximizing simple infection-proportional containment rule
/// $\mu_t = \alpha_{\mathrm{tax}} I_t^{\mathrm{LF}}$ ($\alpha_{\mathrm{tax}} \in [0, \text{max\_slope}]$)
/// via coarse grid search + golden-section refinement (ERT 2021, Section 5).
pub fn optimize_ert_proportional_containment(
    params: &ErtParams,
    solver_config: &ErtSolverConfig,
    max_slope: f64,
    grid_points: usize,
) -> Result<(f64, ErtEquilibrium)> {
    optimize_ert_proportional_containment_parallel(params, solver_config, max_slope, grid_points, 0)
}

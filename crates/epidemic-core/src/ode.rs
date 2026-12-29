//! Adaptive Dormand-Prince RK45(4) ODE solver with FSAL and Shampine quartic dense output.
//!
//! Implements the 7-stage explicit embedded Runge-Kutta pair of Dormand & Prince (1980)
//! with Hairer-Nørsett-Wanner initial step selection, RMS mixed relative/absolute error
//! control, optional Gustafsson PI step-size control, and the exact $C^1$-continuous
//! 4th-order Shampine (1986) quartic interpolant matching `scipy.integrate.solve_ivp(method="RK45")`.

use crate::error::{EpidemicError, Result};

/// Exact Dormand-Prince 5(4) node abscissae $c_1, \dots, c_7$.
pub const DP5_C: [f64; 7] = [0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0];

/// Exact Dormand-Prince 5(4) lower-triangular Runge-Kutta weights $a_{i,j}$ (rows 1..=6).
pub const DP5_A21: f64 = 1.0 / 5.0;
/// Stage 3 weight $a_{3,1}$.
pub const DP5_A31: f64 = 3.0 / 40.0;
/// Stage 3 weight $a_{3,2}$.
pub const DP5_A32: f64 = 9.0 / 40.0;
/// Stage 4 weight $a_{4,1}$.
pub const DP5_A41: f64 = 44.0 / 45.0;
/// Stage 4 weight $a_{4,2}$.
pub const DP5_A42: f64 = -56.0 / 15.0;
/// Stage 4 weight $a_{4,3}$.
pub const DP5_A43: f64 = 32.0 / 9.0;
/// Stage 5 weight $a_{5,1}$.
pub const DP5_A51: f64 = 19372.0 / 6561.0;
/// Stage 5 weight $a_{5,2}$.
pub const DP5_A52: f64 = -25360.0 / 2187.0;
/// Stage 5 weight $a_{5,3}$.
pub const DP5_A53: f64 = 64448.0 / 6561.0;
/// Stage 5 weight $a_{5,4}$.
pub const DP5_A54: f64 = -212.0 / 729.0;
/// Stage 6 weight $a_{6,1}$.
pub const DP5_A61: f64 = 9017.0 / 3168.0;
/// Stage 6 weight $a_{6,2}$.
pub const DP5_A62: f64 = -355.0 / 33.0;
/// Stage 6 weight $a_{6,3}$.
pub const DP5_A63: f64 = 46732.0 / 5247.0;
/// Stage 6 weight $a_{6,4}$.
pub const DP5_A64: f64 = 49.0 / 176.0;
/// Stage 6 weight $a_{6,5}$.
pub const DP5_A65: f64 = -5103.0 / 18656.0;

/// Exact 5th-order propagating weights $b_i = a_{7,i}$ (FSAL).
pub const DP5_B: [f64; 7] = [
    35.0 / 384.0,
    0.0,
    500.0 / 1113.0,
    125.0 / 192.0,
    -2187.0 / 6784.0,
    11.0 / 84.0,
    0.0,
];

/// Exact local error weights $e_i = b_i - \hat{b}_i$ between 5th-order and embedded 4th-order estimates.
pub const DP5_E: [f64; 7] = [
    71.0 / 57600.0,
    0.0,
    -71.0 / 16695.0,
    71.0 / 1920.0,
    -17253.0 / 339200.0,
    22.0 / 525.0,
    -1.0 / 40.0,
];

/// Exact $7 \times 4$ Shampine (1986) quartic dense-output polynomial coefficient matrix $P$.
pub const DP5_DENSE_P: [[f64; 4]; 7] = [
    [
        1.0,
        -8048581381.0 / 2820520608.0,
        8663915743.0 / 2820520608.0,
        -12715105075.0 / 11282082432.0,
    ],
    [0.0, 0.0, 0.0, 0.0],
    [
        0.0,
        131558114200.0 / 32700410799.0,
        -68118460800.0 / 10900136933.0,
        87487479700.0 / 32700410799.0,
    ],
    [
        0.0,
        -1754552775.0 / 470086768.0,
        14199869525.0 / 1410260304.0,
        -10690763975.0 / 1880347072.0,
    ],
    [
        0.0,
        127303824393.0 / 49829197408.0,
        -318862633887.0 / 49829197408.0,
        701980252875.0 / 199316789632.0,
    ],
    [
        0.0,
        -282668133.0 / 205662961.0,
        2019193451.0 / 616988883.0,
        -1453857185.0 / 822651844.0,
    ],
    [
        0.0,
        40617522.0 / 29380423.0,
        -110615467.0 / 29380423.0,
        69997945.0 / 29380423.0,
    ],
];

/// Right-hand-side trait for a first-order ODE system $\dot{y} = f(t, y)$.
pub trait OdeSystem {
    /// State vector dimension $d$.
    fn dim(&self) -> usize;

    /// Evaluates `dydt = f(t, y)` in place without allocating.
    fn rhs(&self, t: f64, y: &[f64], dydt: &mut [f64]) -> Result<()>;
}

/// Configuration for the adaptive Dormand-Prince RK45 solver.
#[derive(Debug, Clone, PartialEq)]
pub struct Rk45Config {
    /// Relative local error tolerance (default `1e-9`, well below `1e-8` parity target).
    pub rtol: f64,
    /// Scalar absolute local error tolerance (default `1e-11`).
    pub atol: f64,
    /// Optional per-component absolute tolerance vector (overrides scalar `atol` when `Some`).
    pub atol_vec: Option<Vec<f64>>,
    /// Optional manual initial step size magnitude; if `None`, computed via Hairer-Nørsett-Wanner heuristic.
    pub initial_step: Option<f64>,
    /// Minimum allowed step size magnitude before declaring underflow (default `0.0`, machine-scaled).
    pub min_step: f64,
    /// Maximum allowed step size magnitude (default `f64::INFINITY`).
    pub max_step: f64,
    /// Maximum total (accepted + rejected) step attempts (default `1_000_000`).
    pub max_steps: usize,
    /// Step-size safety factor $S \in (0, 1)$ (default `0.9`).
    pub safety_factor: f64,
    /// Minimum step shrink multiplier per update (default `0.2`).
    pub min_factor: f64,
    /// Maximum step growth multiplier per update (default `10.0`).
    pub max_factor: f64,
    /// Use Gustafsson PI controller instead of standard I-controller (default `false` for exact SciPy parity).
    pub use_pi_controller: bool,
}

impl Default for Rk45Config {
    fn default() -> Self {
        Self {
            rtol: 1e-9,
            atol: 1e-11,
            atol_vec: None,
            initial_step: None,
            min_step: 0.0,
            max_step: f64::INFINITY,
            max_steps: 1_000_000,
            safety_factor: 0.9,
            min_factor: 0.2,
            max_factor: 10.0,
            use_pi_controller: false,
        }
    }
}

impl Rk45Config {
    /// Validates all solver tolerances and controller bounds for a system of dimension `dim`.
    pub fn validate(&self, dim: usize) -> Result<()> {
        if !self.rtol.is_finite() || self.rtol <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "rtol",
                value: self.rtol,
                reason: "rtol must be finite and > 0",
            });
        }
        if !self.atol.is_finite() || self.atol <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "atol",
                value: self.atol,
                reason: "atol must be finite and > 0",
            });
        }
        if let Some(ref vec) = self.atol_vec {
            if vec.len() != dim {
                return Err(EpidemicError::DimensionMismatch {
                    expected: format!("atol_vec len == {dim}"),
                    actual: format!("len == {}", vec.len()),
                });
            }
            if vec.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err(EpidemicError::InvalidParameter {
                    name: "atol_vec",
                    value: 0.0,
                    reason: "all entries of atol_vec must be finite and > 0",
                });
            }
        }
        if let Some(h0) = self.initial_step {
            if !h0.is_finite() || h0 <= 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name: "initial_step",
                    value: h0,
                    reason: "initial_step must be finite and > 0",
                });
            }
        }
        if !self.min_step.is_finite() || self.min_step < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "min_step",
                value: self.min_step,
                reason: "min_step must be finite and >= 0",
            });
        }
        if self.max_step.is_nan() || self.max_step <= 0.0 || self.max_step < self.min_step {
            return Err(EpidemicError::InvalidParameter {
                name: "max_step",
                value: self.max_step,
                reason: "max_step must be > 0 and >= min_step",
            });
        }
        if self.max_steps == 0 {
            return Err(EpidemicError::InvalidParameter {
                name: "max_steps",
                value: 0.0,
                reason: "max_steps must be >= 1",
            });
        }
        if !self.safety_factor.is_finite() || self.safety_factor <= 0.0 || self.safety_factor >= 1.0
        {
            return Err(EpidemicError::InvalidParameter {
                name: "safety_factor",
                value: self.safety_factor,
                reason: "safety_factor must lie in (0, 1)",
            });
        }
        if !self.min_factor.is_finite()
            || !self.max_factor.is_finite()
            || self.min_factor <= 0.0
            || self.max_factor <= self.min_factor
        {
            return Err(EpidemicError::InvalidParameter {
                name: "min_factor/max_factor",
                value: self.max_factor,
                reason: "requires 0 < min_factor < max_factor",
            });
        }
        Ok(())
    }

    #[inline]
    fn atol_at(&self, idx: usize) -> f64 {
        match &self.atol_vec {
            Some(v) => v[idx],
            None => self.atol,
        }
    }
}

/// Computes Shampine (1986) quartic dense-output polynomial coefficients `q_coeffs` (`dim * 4`)
/// in place from RK45 stages `k1..k7` without allocating.
#[inline]
fn compute_dense_q_coeffs(dim: usize, stages: [&[f64]; 7], q_coeffs: &mut [f64]) {
    let k0 = &stages[0][..dim];
    let k2 = &stages[2][..dim];
    let k3 = &stages[3][..dim];
    let k4 = &stages[4][..dim];
    let k5 = &stages[5][..dim];
    let k6 = &stages[6][..dim];
    let (q_chunks, _) = q_coeffs.as_chunks_mut::<4>();
    for (j, q_chunk) in q_chunks.iter_mut().take(dim).enumerate() {
        let s0 = k0[j];
        let s2 = k2[j];
        let s3 = k3[j];
        let s4 = k4[j];
        let s5 = k5[j];
        let s6 = k6[j];
        q_chunk[0] = s0 * DP5_DENSE_P[0][0];
        q_chunk[1] = s0 * DP5_DENSE_P[0][1]
            + s2 * DP5_DENSE_P[2][1]
            + s3 * DP5_DENSE_P[3][1]
            + s4 * DP5_DENSE_P[4][1]
            + s5 * DP5_DENSE_P[5][1]
            + s6 * DP5_DENSE_P[6][1];
        q_chunk[2] = s0 * DP5_DENSE_P[0][2]
            + s2 * DP5_DENSE_P[2][2]
            + s3 * DP5_DENSE_P[3][2]
            + s4 * DP5_DENSE_P[4][2]
            + s5 * DP5_DENSE_P[5][2]
            + s6 * DP5_DENSE_P[6][2];
        q_chunk[3] = s0 * DP5_DENSE_P[0][3]
            + s2 * DP5_DENSE_P[2][3]
            + s3 * DP5_DENSE_P[3][3]
            + s4 * DP5_DENSE_P[4][3]
            + s5 * DP5_DENSE_P[5][3]
            + s6 * DP5_DENSE_P[6][3];
    }
}

/// Evaluates Shampine quartic polynomial directly at a single `theta = (t - t_start) / h` from
/// stages `k1, k3..k7` by computing the 6 scalar basis weights once (3.5x fewer FLOPs than
/// materializing the full `dim * 4` coefficient matrix when only 1 `t_eval` falls in a step).
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_dense_single_theta(
    h: f64,
    theta: f64,
    y_start: &[f64],
    k0: &[f64],
    k2: &[f64],
    k3: &[f64],
    k4: &[f64],
    k5: &[f64],
    k6: &[f64],
    out: &mut [f64],
) {
    let ht = h * theta;
    let w0 = ht
        * (((DP5_DENSE_P[0][3] * theta + DP5_DENSE_P[0][2]) * theta + DP5_DENSE_P[0][1]) * theta
            + DP5_DENSE_P[0][0]);
    let w2 = ht
        * (((DP5_DENSE_P[2][3] * theta + DP5_DENSE_P[2][2]) * theta + DP5_DENSE_P[2][1]) * theta);
    let w3 = ht
        * (((DP5_DENSE_P[3][3] * theta + DP5_DENSE_P[3][2]) * theta + DP5_DENSE_P[3][1]) * theta);
    let w4 = ht
        * (((DP5_DENSE_P[4][3] * theta + DP5_DENSE_P[4][2]) * theta + DP5_DENSE_P[4][1]) * theta);
    let w5 = ht
        * (((DP5_DENSE_P[5][3] * theta + DP5_DENSE_P[5][2]) * theta + DP5_DENSE_P[5][1]) * theta);
    let w6 = ht
        * (((DP5_DENSE_P[6][3] * theta + DP5_DENSE_P[6][2]) * theta + DP5_DENSE_P[6][1]) * theta);

    let dim = out.len();
    let (yc, yr) = y_start[..dim].as_chunks::<4>();
    let (k0c, k0r) = k0[..dim].as_chunks::<4>();
    let (k2c, k2r) = k2[..dim].as_chunks::<4>();
    let (k3c, k3r) = k3[..dim].as_chunks::<4>();
    let (k4c, k4r) = k4[..dim].as_chunks::<4>();
    let (k5c, k5r) = k5[..dim].as_chunks::<4>();
    let (k6c, k6r) = k6[..dim].as_chunks::<4>();
    let (oc, or) = out.as_chunks_mut::<4>();
    for (((((((y4, s0), s2), s3), s4), s5), s6), o4) in yc
        .iter()
        .zip(k0c.iter())
        .zip(k2c.iter())
        .zip(k3c.iter())
        .zip(k4c.iter())
        .zip(k5c.iter())
        .zip(k6c.iter())
        .zip(oc.iter_mut())
    {
        o4[0] =
            y4[0] + (w0 * s0[0] + w2 * s2[0] + w3 * s3[0] + w4 * s4[0] + w5 * s5[0] + w6 * s6[0]);
        o4[1] =
            y4[1] + (w0 * s0[1] + w2 * s2[1] + w3 * s3[1] + w4 * s4[1] + w5 * s5[1] + w6 * s6[1]);
        o4[2] =
            y4[2] + (w0 * s0[2] + w2 * s2[2] + w3 * s3[2] + w4 * s4[2] + w5 * s5[2] + w6 * s6[2]);
        o4[3] =
            y4[3] + (w0 * s0[3] + w2 * s2[3] + w3 * s3[3] + w4 * s4[3] + w5 * s5[3] + w6 * s6[3]);
    }
    for (((((((&yj, &s0), &s2), &s3), &s4), &s5), &s6), oj) in yr
        .iter()
        .zip(k0r.iter())
        .zip(k2r.iter())
        .zip(k3r.iter())
        .zip(k4r.iter())
        .zip(k5r.iter())
        .zip(k6r.iter())
        .zip(or.iter_mut())
    {
        *oj = yj + (w0 * s0 + w2 * s2 + w3 * s3 + w4 * s4 + w5 * s5 + w6 * s6);
    }
}

/// Evaluates Shampine quartic polynomial at normalized coordinate `theta = (t - t_start) / h` into `out`.
#[inline]
fn eval_dense_q_coeffs(h: f64, theta: f64, y_start: &[f64], q_coeffs: &[f64], out: &mut [f64]) {
    let h_theta = h * theta;
    let (q_chunks, _) = q_coeffs.as_chunks::<4>();
    for ((out_j, &y0_j), q_chunk) in out.iter_mut().zip(y_start.iter()).zip(q_chunks.iter()) {
        let p = ((q_chunk[3] * theta + q_chunk[2]) * theta + q_chunk[1]) * theta + q_chunk[0];
        *out_j = y0_j + h_theta * p;
    }
}

/// Quartic $C^1$-continuous dense-output polynomial over a single accepted RK45 step $[t_n, t_{n+1}]$.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseOutputSegment {
    /// Step start time $t_n$.
    pub t_start: f64,
    /// Step end time $t_{n+1}$.
    pub t_end: f64,
    /// Signed step size $h = t_{n+1} - t_n$.
    pub h: f64,
    /// State vector at `t_start`.
    pub y_start: Vec<f64>,
    /// Polynomial coefficients $Q \in \mathbb{R}^{d \times 4}$ stored row-major (`dim * 4`).
    pub q_coeffs: Vec<f64>,
}

impl DenseOutputSegment {
    /// Builds a quartic dense-output segment from step `(t_start, t_end, y_start)` and stages `k1..k7`.
    fn from_stages(t_start: f64, t_end: f64, h: f64, y_start: &[f64], stages: [&[f64]; 7]) -> Self {
        let dim = y_start.len();
        let mut q_coeffs = vec![0.0_f64; dim * 4];
        compute_dense_q_coeffs(dim, stages, &mut q_coeffs);
        Self {
            t_start,
            t_end,
            h,
            y_start: y_start.to_vec(),
            q_coeffs,
        }
    }

    /// Evaluates the quartic interpolant $u(t)$ for $t$ between `t_start` and `t_end` into `out`.
    pub fn evaluate_into(&self, t: f64, out: &mut [f64]) -> Result<()> {
        let dim = self.y_start.len();
        if out.len() != dim {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("len == {dim}"),
                actual: format!("len == {}", out.len()),
            });
        }
        let theta = (t - self.t_start) / self.h;
        eval_dense_q_coeffs(self.h, theta, &self.y_start, &self.q_coeffs, out);
        Ok(())
    }
}

/// Continuous piecewise-quartic trajectory enabling $O(\log N_{\mathrm{steps}})$ state queries
/// at arbitrary times (used for `t_eval` sampling and backward adjoint ODE integration).
#[derive(Debug, Clone, PartialEq)]
pub struct DenseTrajectory {
    /// Ordered accepted step segments spanning `[t0, t1]`.
    pub segments: Vec<DenseOutputSegment>,
}

impl DenseTrajectory {
    /// Evaluates the interpolated state $y(t)$ into `out` without allocating.
    pub fn eval_into(&self, t: f64, out: &mut [f64]) -> Result<()> {
        if !t.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "ode::DenseTrajectory::eval_into",
            });
        }
        let (Some(first), Some(last)) = (self.segments.first(), self.segments.last()) else {
            return Err(EpidemicError::InvalidTimeSpan { t0: t, t1: t });
        };

        let forward = first.h >= 0.0;
        let t_min = first.t_start.min(last.t_end);
        let t_max = first.t_start.max(last.t_end);
        let span = (t_max - t_min).max(1.0);
        let tol = 1e-11 * span;

        if t < t_min - tol || t > t_max + tol {
            return Err(EpidemicError::InvalidTimeSpan {
                t0: first.t_start,
                t1: last.t_end,
            });
        }
        let t_clamped = t.clamp(t_min, t_max);

        let idx = if forward {
            let pos = self.segments.partition_point(|seg| seg.t_end < t_clamped);
            pos.min(self.segments.len() - 1)
        } else {
            let pos = self.segments.partition_point(|seg| seg.t_end > t_clamped);
            pos.min(self.segments.len() - 1)
        };

        self.segments[idx].evaluate_into(t_clamped, out)
    }

    /// Evaluates the interpolated state $y(t)$ anywhere within the integrated span.
    pub fn eval(&self, t: f64) -> Result<Vec<f64>> {
        let Some(first) = self.segments.first() else {
            return Err(EpidemicError::InvalidTimeSpan { t0: t, t1: t });
        };
        let mut out = vec![0.0_f64; first.y_start.len()];
        self.eval_into(t, &mut out)?;
        Ok(out)
    }
}

/// Reusable flat piecewise-quartic dense trajectory workspace enabling zero-allocation
/// forward-adjoint ODE sweeps across iterative optimization loops.
#[derive(Debug, Clone, Default)]
pub struct FlatDenseTrajectory {
    dim: usize,
    t_starts: Vec<f64>,
    t_ends: Vec<f64>,
    hs: Vec<f64>,
    y_starts_flat: Vec<f64>,
    q_coeffs_flat: Vec<f64>,
}

impl FlatDenseTrajectory {
    /// Creates an empty reusable dense trajectory with initial segment capacity.
    pub fn with_capacity(dim: usize, segment_capacity: usize) -> Self {
        Self {
            dim,
            t_starts: Vec::with_capacity(segment_capacity),
            t_ends: Vec::with_capacity(segment_capacity),
            hs: Vec::with_capacity(segment_capacity),
            y_starts_flat: Vec::with_capacity(segment_capacity * dim),
            q_coeffs_flat: Vec::with_capacity(segment_capacity * dim * 4),
        }
    }

    /// Clears all recorded segments while retaining heap capacity for reuse.
    pub fn clear(&mut self, dim: usize) {
        self.dim = dim;
        self.t_starts.clear();
        self.t_ends.clear();
        self.hs.clear();
        self.y_starts_flat.clear();
        self.q_coeffs_flat.clear();
    }

    /// Appends a single accepted RK45 step segment into flat contiguous storage.
    #[inline]
    fn push_segment(
        &mut self,
        t_start: f64,
        t_end: f64,
        h: f64,
        y_start: &[f64],
        stages: [&[f64]; 7],
    ) {
        let dim = self.dim;
        self.t_starts.push(t_start);
        self.t_ends.push(t_end);
        self.hs.push(h);
        self.y_starts_flat.extend_from_slice(&y_start[..dim]);
        let q_off = self.q_coeffs_flat.len();
        self.q_coeffs_flat.resize(q_off + dim * 4, 0.0);
        compute_dense_q_coeffs(dim, stages, &mut self.q_coeffs_flat[q_off..q_off + dim * 4]);
    }

    /// Evaluates the interpolated state $y(t)$ into `out` in $O(\log N_{\mathrm{steps}})$ without allocating.
    pub fn eval_into(&self, t: f64, out: &mut [f64]) -> Result<()> {
        if !t.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "ode::FlatDenseTrajectory::eval_into",
            });
        }
        let n_seg = self.t_starts.len();
        if n_seg == 0 {
            return Err(EpidemicError::InvalidTimeSpan { t0: t, t1: t });
        }
        let dim = self.dim;
        if out.len() != dim {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("len == {dim}"),
                actual: format!("len == {}", out.len()),
            });
        }
        let first_t = self.t_starts[0];
        let last_t = self.t_ends[n_seg - 1];
        let forward = self.hs[0] >= 0.0;
        let t_min = first_t.min(last_t);
        let t_max = first_t.max(last_t);
        let span = (t_max - t_min).max(1.0);
        let tol = 1e-11 * span;
        if t < t_min - tol || t > t_max + tol {
            return Err(EpidemicError::InvalidTimeSpan {
                t0: first_t,
                t1: last_t,
            });
        }
        let t_clamped = t.clamp(t_min, t_max);
        let idx = if forward {
            let pos = self.t_ends.partition_point(|&te| te < t_clamped);
            pos.min(n_seg - 1)
        } else {
            let pos = self.t_ends.partition_point(|&te| te > t_clamped);
            pos.min(n_seg - 1)
        };
        let h = self.hs[idx];
        let theta = (t_clamped - self.t_starts[idx]) / h;
        let y_start = &self.y_starts_flat[idx * dim..(idx + 1) * dim];
        let q_coeffs = &self.q_coeffs_flat[idx * dim * 4..(idx + 1) * dim * 4];
        eval_dense_q_coeffs(h, theta, y_start, q_coeffs, out);
        Ok(())
    }
}

/// Diagnostic counters reported alongside an ODE integration result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OdeDiagnostics {
    /// Total right-hand-side evaluations $f(t, y)$.
    pub n_fev: usize,
    /// Number of accepted adaptive steps.
    pub n_accepted: usize,
    /// Number of rejected adaptive steps.
    pub n_rejected: usize,
}

/// Discrete solution returned by [`solve_rk45`].
#[derive(Debug, Clone, PartialEq)]
pub struct OdeSolution {
    /// Time grid (either adaptive step nodes or user-supplied `t_eval`).
    pub t: Vec<f64>,
    /// State vectors `y[k]` aligned with `t[k]`.
    pub y: Vec<Vec<f64>>,
    /// Solver work and step acceptance statistics.
    pub diagnostics: OdeDiagnostics,
    /// Optional continuous quartic interpolant across all accepted steps.
    pub dense: Option<DenseTrajectory>,
}

/// Reusable flat workspace buffers for zero-allocation adaptive Dormand-Prince RK45 integrations
/// across Monte Carlo ensembles and outer optimization iterations.
#[derive(Debug, Clone, Default)]
pub struct Rk45Workspace {
    y: Vec<f64>,
    y_tmp: Vec<f64>,
    y_new: Vec<f64>,
    eval_buf: Vec<f64>,
    k1: Vec<f64>,
    k2: Vec<f64>,
    k3: Vec<f64>,
    k4: Vec<f64>,
    k5: Vec<f64>,
    k6: Vec<f64>,
    k7: Vec<f64>,
    q_buf: Vec<f64>,
    y1_init: Vec<f64>,
    f1_init: Vec<f64>,
}

impl Rk45Workspace {
    /// Preallocates all stage, interpolation, and initial-step buffers for state dimension `dim`.
    pub fn with_capacity(dim: usize) -> Self {
        let mut ws = Self::default();
        ws.ensure_dim(dim);
        ws
    }

    fn ensure_dim(&mut self, dim: usize) {
        if self.y.len() != dim {
            self.y.resize(dim, 0.0);
            self.y_tmp.resize(dim, 0.0);
            self.y_new.resize(dim, 0.0);
            self.eval_buf.resize(dim, 0.0);
            self.k1.resize(dim, 0.0);
            self.k2.resize(dim, 0.0);
            self.k3.resize(dim, 0.0);
            self.k4.resize(dim, 0.0);
            self.k5.resize(dim, 0.0);
            self.k6.resize(dim, 0.0);
            self.k7.resize(dim, 0.0);
            self.q_buf.resize(dim * 4, 0.0);
            self.y1_init.resize(dim, 0.0);
            self.f1_init.resize(dim, 0.0);
        }
    }
}

/// Validates user-supplied `t_eval` grid lies within `[t0, t1]` and is monotone in integration direction.
fn validate_t_eval(t0: f64, t1: f64, grid: &[f64]) -> Result<()> {
    let dir = if t1 >= t0 { 1.0 } else { -1.0 };
    let t_min = t0.min(t1);
    let t_max = t0.max(t1);
    let tol = 1e-12 * (t_max - t_min).max(1.0);
    for (idx, &tk) in grid.iter().enumerate() {
        if !tk.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "ode::solve_rk45 t_eval",
            });
        }
        if tk < t_min - tol || tk > t_max + tol {
            return Err(EpidemicError::InvalidTimeSpan { t0, t1 });
        }
        if idx > 0 && (tk - grid[idx - 1]) * dir < -tol {
            return Err(EpidemicError::InvalidTimeSpan {
                t0: grid[idx - 1],
                t1: tk,
            });
        }
    }
    Ok(())
}

/// Hairer-Nørsett-Wanner (1993) initial step size estimator matching SciPy `select_initial_step`
/// using preallocated workspace slices `y1` and `f1` (zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn select_initial_step<S: OdeSystem>(
    system: &S,
    t0: f64,
    t1: f64,
    y0: &[f64],
    f0: &[f64],
    config: &Rk45Config,
    y1: &mut [f64],
    f1: &mut [f64],
    n_fev: &mut usize,
) -> Result<f64> {
    let dim = y0.len();
    let dir = if t1 >= t0 { 1.0 } else { -1.0 };
    let span = (t1 - t0).abs();

    let inv_d = 1.0 / (dim as f64);
    let mut max_r0 = 0.0_f64;
    let mut max_r1 = 0.0_f64;
    for j in 0..dim {
        let sc = config.atol_at(j) + config.rtol * y0[j].abs();
        max_r0 = max_r0.max((y0[j] / sc).abs());
        max_r1 = max_r1.max((f0[j] / sc).abs());
    }
    let d0 = if max_r0 == 0.0 {
        0.0
    } else {
        let mut s = 0.0_f64;
        for (j, &yj) in y0.iter().enumerate() {
            let sc = config.atol_at(j) + config.rtol * yj.abs();
            let r = (yj / sc) / max_r0;
            s += r * r;
        }
        max_r0 * (s * inv_d).sqrt()
    };
    let d1 = if max_r1 == 0.0 {
        0.0
    } else {
        let mut s = 0.0_f64;
        for (j, (&yj, &fj)) in y0.iter().zip(f0.iter()).enumerate() {
            let sc = config.atol_at(j) + config.rtol * yj.abs();
            let r = (fj / sc) / max_r1;
            s += r * r;
        }
        max_r1 * (s * inv_d).sqrt()
    };

    let h0 = if !d0.is_finite() || !d1.is_finite() || d0 < 1e-5 || d1 < 1e-5 {
        1e-6_f64
    } else {
        (0.01 * d0 / d1).max(1e-12)
    }
    .min(span);

    let dh0 = dir * h0;
    for j in 0..dim {
        y1[j] = y0[j] + dh0 * f0[j];
    }
    system.rhs(t0 + dh0, y1, f1)?;
    *n_fev += 1;

    if f1.iter().any(|v| !v.is_finite()) {
        return Ok((0.1 * h0)
            .max(f64::MIN_POSITIVE)
            .min(span)
            .min(config.max_step));
    }

    let mut max_r2 = 0.0_f64;
    for j in 0..dim {
        let sc = config.atol_at(j) + config.rtol * y0[j].abs();
        max_r2 = max_r2.max(((f1[j] - f0[j]) / sc).abs());
    }
    let d2 = if max_r2 == 0.0 {
        0.0
    } else {
        let mut s = 0.0_f64;
        for j in 0..dim {
            let sc = config.atol_at(j) + config.rtol * y0[j].abs();
            let r = ((f1[j] - f0[j]) / sc) / max_r2;
            s += r * r;
        }
        max_r2 * (s * inv_d).sqrt() / h0
    };

    let h1 = if d1.max(d2) <= 1e-15 {
        (1e-6_f64).max(h0 * 1e-3)
    } else {
        (0.01 / d1.max(d2)).powf(0.2)
    };

    Ok((100.0 * h0).min(h1).min(span).min(config.max_step))
}

/// 4x-unrolled Dormand-Prince stage linear combination helpers eliminating bounds checks
/// and exposing 4 independent FMA lanes for AVX2 / NEON auto-vectorization.
#[inline(always)]
fn rk45_stage2(dim: usize, h: f64, y: &[f64], k1: &[f64], out: &mut [f64]) {
    let a1 = h * DP5_A21;
    let (yc, yr) = y[..dim].as_chunks::<4>();
    let (k1c, k1r) = k1[..dim].as_chunks::<4>();
    let (oc, or) = out[..dim].as_chunks_mut::<4>();
    for ((y4, k14), o4) in yc.iter().zip(k1c.iter()).zip(oc.iter_mut()) {
        o4[0] = y4[0] + a1 * k14[0];
        o4[1] = y4[1] + a1 * k14[1];
        o4[2] = y4[2] + a1 * k14[2];
        o4[3] = y4[3] + a1 * k14[3];
    }
    for ((&yj, &k1j), oj) in yr.iter().zip(k1r.iter()).zip(or.iter_mut()) {
        *oj = yj + a1 * k1j;
    }
}

#[inline(always)]
fn rk45_stage3(dim: usize, h: f64, y: &[f64], k1: &[f64], k2: &[f64], out: &mut [f64]) {
    let a1 = h * DP5_A31;
    let a2 = h * DP5_A32;
    let (yc, yr) = y[..dim].as_chunks::<4>();
    let (k1c, k1r) = k1[..dim].as_chunks::<4>();
    let (k2c, k2r) = k2[..dim].as_chunks::<4>();
    let (oc, or) = out[..dim].as_chunks_mut::<4>();
    for (((y4, k14), k24), o4) in yc.iter().zip(k1c.iter()).zip(k2c.iter()).zip(oc.iter_mut()) {
        o4[0] = y4[0] + (a1 * k14[0] + a2 * k24[0]);
        o4[1] = y4[1] + (a1 * k14[1] + a2 * k24[1]);
        o4[2] = y4[2] + (a1 * k14[2] + a2 * k24[2]);
        o4[3] = y4[3] + (a1 * k14[3] + a2 * k24[3]);
    }
    for (((&yj, &k1j), &k2j), oj) in yr.iter().zip(k1r.iter()).zip(k2r.iter()).zip(or.iter_mut()) {
        *oj = yj + (a1 * k1j + a2 * k2j);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rk45_stage4(dim: usize, h: f64, y: &[f64], k1: &[f64], k2: &[f64], k3: &[f64], out: &mut [f64]) {
    let a1 = h * DP5_A41;
    let a2 = h * DP5_A42;
    let a3 = h * DP5_A43;
    let (yc, yr) = y[..dim].as_chunks::<4>();
    let (k1c, k1r) = k1[..dim].as_chunks::<4>();
    let (k2c, k2r) = k2[..dim].as_chunks::<4>();
    let (k3c, k3r) = k3[..dim].as_chunks::<4>();
    let (oc, or) = out[..dim].as_chunks_mut::<4>();
    for ((((y4, k14), k24), k34), o4) in yc
        .iter()
        .zip(k1c.iter())
        .zip(k2c.iter())
        .zip(k3c.iter())
        .zip(oc.iter_mut())
    {
        o4[0] = y4[0] + (a1 * k14[0] + a2 * k24[0] + a3 * k34[0]);
        o4[1] = y4[1] + (a1 * k14[1] + a2 * k24[1] + a3 * k34[1]);
        o4[2] = y4[2] + (a1 * k14[2] + a2 * k24[2] + a3 * k34[2]);
        o4[3] = y4[3] + (a1 * k14[3] + a2 * k24[3] + a3 * k34[3]);
    }
    for ((((&yj, &k1j), &k2j), &k3j), oj) in yr
        .iter()
        .zip(k1r.iter())
        .zip(k2r.iter())
        .zip(k3r.iter())
        .zip(or.iter_mut())
    {
        *oj = yj + (a1 * k1j + a2 * k2j + a3 * k3j);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rk45_stage5(
    dim: usize,
    h: f64,
    y: &[f64],
    k1: &[f64],
    k2: &[f64],
    k3: &[f64],
    k4: &[f64],
    out: &mut [f64],
) {
    let a1 = h * DP5_A51;
    let a2 = h * DP5_A52;
    let a3 = h * DP5_A53;
    let a4 = h * DP5_A54;
    let (yc, yr) = y[..dim].as_chunks::<4>();
    let (k1c, k1r) = k1[..dim].as_chunks::<4>();
    let (k2c, k2r) = k2[..dim].as_chunks::<4>();
    let (k3c, k3r) = k3[..dim].as_chunks::<4>();
    let (k4c, k4r) = k4[..dim].as_chunks::<4>();
    let (oc, or) = out[..dim].as_chunks_mut::<4>();
    for (((((y4, k14), k24), k34), k44), o4) in yc
        .iter()
        .zip(k1c.iter())
        .zip(k2c.iter())
        .zip(k3c.iter())
        .zip(k4c.iter())
        .zip(oc.iter_mut())
    {
        o4[0] = y4[0] + (a1 * k14[0] + a2 * k24[0] + a3 * k34[0] + a4 * k44[0]);
        o4[1] = y4[1] + (a1 * k14[1] + a2 * k24[1] + a3 * k34[1] + a4 * k44[1]);
        o4[2] = y4[2] + (a1 * k14[2] + a2 * k24[2] + a3 * k34[2] + a4 * k44[2]);
        o4[3] = y4[3] + (a1 * k14[3] + a2 * k24[3] + a3 * k34[3] + a4 * k44[3]);
    }
    for (((((&yj, &k1j), &k2j), &k3j), &k4j), oj) in yr
        .iter()
        .zip(k1r.iter())
        .zip(k2r.iter())
        .zip(k3r.iter())
        .zip(k4r.iter())
        .zip(or.iter_mut())
    {
        *oj = yj + (a1 * k1j + a2 * k2j + a3 * k3j + a4 * k4j);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rk45_stage6(
    dim: usize,
    h: f64,
    y: &[f64],
    k1: &[f64],
    k2: &[f64],
    k3: &[f64],
    k4: &[f64],
    k5: &[f64],
    out: &mut [f64],
) {
    let a1 = h * DP5_A61;
    let a2 = h * DP5_A62;
    let a3 = h * DP5_A63;
    let a4 = h * DP5_A64;
    let a5 = h * DP5_A65;
    let (yc, yr) = y[..dim].as_chunks::<4>();
    let (k1c, k1r) = k1[..dim].as_chunks::<4>();
    let (k2c, k2r) = k2[..dim].as_chunks::<4>();
    let (k3c, k3r) = k3[..dim].as_chunks::<4>();
    let (k4c, k4r) = k4[..dim].as_chunks::<4>();
    let (k5c, k5r) = k5[..dim].as_chunks::<4>();
    let (oc, or) = out[..dim].as_chunks_mut::<4>();
    for ((((((y4, k14), k24), k34), k44), k54), o4) in yc
        .iter()
        .zip(k1c.iter())
        .zip(k2c.iter())
        .zip(k3c.iter())
        .zip(k4c.iter())
        .zip(k5c.iter())
        .zip(oc.iter_mut())
    {
        o4[0] = y4[0] + (a1 * k14[0] + a2 * k24[0] + a3 * k34[0] + a4 * k44[0] + a5 * k54[0]);
        o4[1] = y4[1] + (a1 * k14[1] + a2 * k24[1] + a3 * k34[1] + a4 * k44[1] + a5 * k54[1]);
        o4[2] = y4[2] + (a1 * k14[2] + a2 * k24[2] + a3 * k34[2] + a4 * k44[2] + a5 * k54[2]);
        o4[3] = y4[3] + (a1 * k14[3] + a2 * k24[3] + a3 * k34[3] + a4 * k44[3] + a5 * k54[3]);
    }
    for ((((((&yj, &k1j), &k2j), &k3j), &k4j), &k5j), oj) in yr
        .iter()
        .zip(k1r.iter())
        .zip(k2r.iter())
        .zip(k3r.iter())
        .zip(k4r.iter())
        .zip(k5r.iter())
        .zip(or.iter_mut())
    {
        *oj = yj + (a1 * k1j + a2 * k2j + a3 * k3j + a4 * k4j + a5 * k5j);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rk45_propagate_5th(
    dim: usize,
    h: f64,
    y: &[f64],
    k1: &[f64],
    k3: &[f64],
    k4: &[f64],
    k5: &[f64],
    k6: &[f64],
    y_new: &mut [f64],
) {
    let b0 = h * DP5_B[0];
    let b2 = h * DP5_B[2];
    let b3 = h * DP5_B[3];
    let b4 = h * DP5_B[4];
    let b5 = h * DP5_B[5];
    let (yc, yr) = y[..dim].as_chunks::<4>();
    let (k1c, k1r) = k1[..dim].as_chunks::<4>();
    let (k3c, k3r) = k3[..dim].as_chunks::<4>();
    let (k4c, k4r) = k4[..dim].as_chunks::<4>();
    let (k5c, k5r) = k5[..dim].as_chunks::<4>();
    let (k6c, k6r) = k6[..dim].as_chunks::<4>();
    let (oc, or) = y_new[..dim].as_chunks_mut::<4>();
    for ((((((y4, k14), k34), k44), k54), k64), o4) in yc
        .iter()
        .zip(k1c.iter())
        .zip(k3c.iter())
        .zip(k4c.iter())
        .zip(k5c.iter())
        .zip(k6c.iter())
        .zip(oc.iter_mut())
    {
        o4[0] = y4[0] + (b0 * k14[0] + b2 * k34[0] + b3 * k44[0] + b4 * k54[0] + b5 * k64[0]);
        o4[1] = y4[1] + (b0 * k14[1] + b2 * k34[1] + b3 * k44[1] + b4 * k54[1] + b5 * k64[1]);
        o4[2] = y4[2] + (b0 * k14[2] + b2 * k34[2] + b3 * k44[2] + b4 * k54[2] + b5 * k64[2]);
        o4[3] = y4[3] + (b0 * k14[3] + b2 * k34[3] + b3 * k44[3] + b4 * k54[3] + b5 * k64[3]);
    }
    for ((((((&yj, &k1j), &k3j), &k4j), &k5j), &k6j), oj) in yr
        .iter()
        .zip(k1r.iter())
        .zip(k3r.iter())
        .zip(k4r.iter())
        .zip(k5r.iter())
        .zip(k6r.iter())
        .zip(or.iter_mut())
    {
        *oj = yj + (b0 * k1j + b2 * k3j + b3 * k4j + b4 * k5j + b5 * k6j);
    }
}

/// Computes the 4x-unrolled scaled RMS local error norm across `dim` state components.
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_scaled_rms_error(
    dim: usize,
    h: f64,
    config: &Rk45Config,
    y: &[f64],
    y_new: &[f64],
    k1: &[f64],
    k3: &[f64],
    k4: &[f64],
    k5: &[f64],
    k6: &[f64],
    k7: &[f64],
) -> f64 {
    let inv_dim = 1.0 / (dim as f64);
    let ew0 = h * DP5_E[0];
    let ew2 = h * DP5_E[2];
    let ew3 = h * DP5_E[3];
    let ew4 = h * DP5_E[4];
    let ew5 = h * DP5_E[5];
    let ew6 = h * DP5_E[6];
    if let Some(ref atol_vec) = config.atol_vec {
        let rtol = config.rtol;
        let mut err_sq = 0.0_f64;
        for j in 0..dim {
            let scale = atol_vec[j] + rtol * y[j].abs().max(y_new[j].abs());
            let err_j =
                ew0 * k1[j] + ew2 * k3[j] + ew3 * k4[j] + ew4 * k5[j] + ew5 * k6[j] + ew6 * k7[j];
            let ratio = err_j / scale;
            err_sq += ratio * ratio;
        }
        return (err_sq * inv_dim).sqrt();
    }

    let atol = config.atol;
    let rtol = config.rtol;
    let (yc, yr) = y[..dim].as_chunks::<4>();
    let (ync, ynr) = y_new[..dim].as_chunks::<4>();
    let (k1c, k1r) = k1[..dim].as_chunks::<4>();
    let (k3c, k3r) = k3[..dim].as_chunks::<4>();
    let (k4c, k4r) = k4[..dim].as_chunks::<4>();
    let (k5c, k5r) = k5[..dim].as_chunks::<4>();
    let (k6c, k6r) = k6[..dim].as_chunks::<4>();
    let (k7c, k7r) = k7[..dim].as_chunks::<4>();
    let mut e0 = 0.0_f64;
    let mut e1 = 0.0_f64;
    let mut e2 = 0.0_f64;
    let mut e3 = 0.0_f64;
    for (((((((y4, yn4), k14), k34), k44), k54), k64), k74) in yc
        .iter()
        .zip(ync.iter())
        .zip(k1c.iter())
        .zip(k3c.iter())
        .zip(k4c.iter())
        .zip(k5c.iter())
        .zip(k6c.iter())
        .zip(k7c.iter())
    {
        let sc0 = atol + rtol * y4[0].abs().max(yn4[0].abs());
        let sc1 = atol + rtol * y4[1].abs().max(yn4[1].abs());
        let sc2 = atol + rtol * y4[2].abs().max(yn4[2].abs());
        let sc3 = atol + rtol * y4[3].abs().max(yn4[3].abs());

        let r0 = (ew0 * k14[0]
            + ew2 * k34[0]
            + ew3 * k44[0]
            + ew4 * k54[0]
            + ew5 * k64[0]
            + ew6 * k74[0])
            / sc0;
        let r1 = (ew0 * k14[1]
            + ew2 * k34[1]
            + ew3 * k44[1]
            + ew4 * k54[1]
            + ew5 * k64[1]
            + ew6 * k74[1])
            / sc1;
        let r2 = (ew0 * k14[2]
            + ew2 * k34[2]
            + ew3 * k44[2]
            + ew4 * k54[2]
            + ew5 * k64[2]
            + ew6 * k74[2])
            / sc2;
        let r3 = (ew0 * k14[3]
            + ew2 * k34[3]
            + ew3 * k44[3]
            + ew4 * k54[3]
            + ew5 * k64[3]
            + ew6 * k74[3])
            / sc3;

        e0 += r0 * r0;
        e1 += r1 * r1;
        e2 += r2 * r2;
        e3 += r3 * r3;
    }
    let mut err_sq = (e0 + e1) + (e2 + e3);
    for (((((((&yj, &ynj), &k1j), &k3j), &k4j), &k5j), &k6j), &k7j) in yr
        .iter()
        .zip(ynr.iter())
        .zip(k1r.iter())
        .zip(k3r.iter())
        .zip(k4r.iter())
        .zip(k5r.iter())
        .zip(k6r.iter())
        .zip(k7r.iter())
    {
        let scale = atol + rtol * yj.abs().max(ynj.abs());
        let err_j = ew0 * k1j + ew2 * k3j + ew3 * k4j + ew4 * k5j + ew5 * k6j + ew6 * k7j;
        let ratio = err_j / scale;
        err_sq += ratio * ratio;
    }
    (err_sq * inv_dim).sqrt()
}

/// Integrates `system` from `t_span.0` to `t_span.1` starting at `y0` and writes ONLY the
/// terminal state $y(t_1)$ into `y_end_out`, optionally recording accepted quartic dense
/// segments into a reusable [`FlatDenseTrajectory`] with zero per-step heap allocations.
pub fn solve_rk45_terminal_with_workspace<S: OdeSystem>(
    system: &S,
    t_span: (f64, f64),
    y0: &[f64],
    config: &Rk45Config,
    workspace: &mut Rk45Workspace,
    mut dense_out: Option<&mut FlatDenseTrajectory>,
    y_end_out: &mut [f64],
) -> Result<OdeDiagnostics> {
    let dim = system.dim();
    if dim == 0 || y0.len() != dim || y_end_out.len() != dim {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("non-empty y0 and y_end_out len == {dim}"),
            actual: format!("y0={}, y_end_out={}", y0.len(), y_end_out.len()),
        });
    }
    let (t0, t1) = t_span;
    if !t0.is_finite() || !t1.is_finite() {
        return Err(EpidemicError::InvalidTimeSpan { t0, t1 });
    }
    if y0.iter().any(|v| !v.is_finite()) {
        return Err(EpidemicError::NonFiniteValue {
            context: "ode::solve_rk45_terminal_with_workspace initial state y0",
        });
    }
    config.validate(dim)?;
    if let Some(ref mut d) = dense_out {
        d.clear(dim);
    }
    if t0 == t1 {
        y_end_out.copy_from_slice(y0);
        return Ok(OdeDiagnostics::default());
    }

    workspace.ensure_dim(dim);
    let Rk45Workspace {
        y,
        y_tmp,
        y_new,
        k1,
        k2,
        k3,
        k4,
        k5,
        k6,
        k7,
        y1_init,
        f1_init,
        ..
    } = workspace;

    y.copy_from_slice(y0);
    let dir = if t1 > t0 { 1.0 } else { -1.0 };
    let mut diag = OdeDiagnostics::default();

    system.rhs(t0, y, k1)?;
    diag.n_fev += 1;
    if k1.iter().any(|v| !v.is_finite()) {
        return Err(EpidemicError::NonFiniteValue {
            context: "ode::solve_rk45_terminal_with_workspace initial rhs",
        });
    }

    let mut h_abs = match config.initial_step {
        Some(h_init) => h_init.min((t1 - t0).abs()).min(config.max_step),
        None => select_initial_step(
            system,
            t0,
            t1,
            y,
            k1,
            config,
            y1_init,
            f1_init,
            &mut diag.n_fev,
        )?,
    };

    let mut t = t0;
    let mut step_rejected_prev = false;
    let mut prev_err: Option<f64> = None;

    while (t1 - t) * dir > 0.0 {
        if diag.n_accepted + diag.n_rejected >= config.max_steps {
            return Err(EpidemicError::MaxStepsExceeded {
                max_steps: config.max_steps,
                t,
            });
        }

        let min_step = config
            .min_step
            .max(10.0 * f64::EPSILON * t.abs().max(t1.abs()))
            .max(f64::MIN_POSITIVE);

        let rem = (t1 - t).abs();
        let mut hit_end = h_abs >= rem;
        let (h, t_new) = if hit_end {
            (t1 - t, t1)
        } else {
            let h_signed = dir * h_abs;
            let tn = t + h_signed;
            if (tn - t1) * dir >= 0.0 {
                hit_end = true;
                (t1 - t, t1)
            } else {
                (h_signed, tn)
            }
        };

        if !hit_end && h.abs() < min_step {
            return Err(EpidemicError::StepSizeUnderflow { t, h });
        }

        rk45_stage2(dim, h, y, k1, y_tmp);
        system.rhs(t + DP5_C[1] * h, y_tmp, k2)?;

        rk45_stage3(dim, h, y, k1, k2, y_tmp);
        system.rhs(t + DP5_C[2] * h, y_tmp, k3)?;

        rk45_stage4(dim, h, y, k1, k2, k3, y_tmp);
        system.rhs(t + DP5_C[3] * h, y_tmp, k4)?;

        rk45_stage5(dim, h, y, k1, k2, k3, k4, y_tmp);
        system.rhs(t + DP5_C[4] * h, y_tmp, k5)?;

        rk45_stage6(dim, h, y, k1, k2, k3, k4, k5, y_tmp);
        system.rhs(t + DP5_C[5] * h, y_tmp, k6)?;

        rk45_propagate_5th(dim, h, y, k1, k3, k4, k5, k6, y_new);

        system.rhs(t_new, y_new, k7)?;
        diag.n_fev += 6;

        let finite_step = both_finite_unrolled(y_new, k7);
        let h_attempted = h.abs();
        if !finite_step {
            diag.n_rejected += 1;
            step_rejected_prev = true;
            h_abs = h_attempted * config.min_factor;
            if h_abs < min_step {
                return Err(EpidemicError::NonFiniteValue {
                    context: "ode::solve_rk45_terminal_with_workspace stage evaluation",
                });
            }
            continue;
        }

        let err = compute_scaled_rms_error(dim, h, config, y, y_new, k1, k3, k4, k5, k6, k7);
        if !err.is_finite() {
            diag.n_rejected += 1;
            step_rejected_prev = true;
            h_abs = h_attempted * config.min_factor;
            if h_abs < min_step {
                return Err(EpidemicError::NonFiniteValue {
                    context: "ode::solve_rk45_terminal_with_workspace error norm",
                });
            }
            continue;
        }

        if err <= 1.0 {
            diag.n_accepted += 1;
            if let Some(ref mut d) = dense_out {
                d.push_segment(t, t_new, h, y, [k1, k2, k3, k4, k5, k6, k7]);
            }
            t = t_new;
            std::mem::swap(y, y_new);
            std::mem::swap(k1, k7);

            let mut factor = if config.use_pi_controller {
                let e_curr = err.max(1e-16);
                let e_prev = prev_err.unwrap_or(e_curr).max(1e-16);
                (config.safety_factor * e_curr.powf(-0.14) * e_prev.powf(0.08))
                    .clamp(config.min_factor, config.max_factor)
            } else if err == 0.0 {
                config.max_factor
            } else {
                (config.safety_factor * err.powf(-0.2)).clamp(config.min_factor, config.max_factor)
            };

            if step_rejected_prev {
                factor = factor.min(1.0);
            }
            step_rejected_prev = false;
            prev_err = Some(err);
            h_abs = (h_attempted * factor).min(config.max_step);
        } else {
            diag.n_rejected += 1;
            step_rejected_prev = true;
            let factor = (config.safety_factor * err.powf(-0.2)).clamp(config.min_factor, 1.0);
            h_abs = h_attempted * factor;
            if h_abs < min_step {
                return Err(EpidemicError::StepSizeUnderflow { t, h: dir * h_abs });
            }
        }
    }

    y_end_out.copy_from_slice(&y[..dim]);
    Ok(diag)
}

/// 4x-unrolled finiteness check for two equal-length state/stage slices (`y_new`, `k7`),
/// avoiding early-exit branch mispredictions on valid steps.
#[inline(always)]
fn both_finite_unrolled(a: &[f64], b: &[f64]) -> bool {
    let n = a.len().min(b.len());
    let (ac, ar) = a[..n].as_chunks::<4>();
    let (bc, br) = b[..n].as_chunks::<4>();
    let mut ok = true;
    for (a4, b4) in ac.iter().zip(bc.iter()) {
        ok &= a4[0].is_finite()
            & a4[1].is_finite()
            & a4[2].is_finite()
            & a4[3].is_finite()
            & b4[0].is_finite()
            & b4[1].is_finite()
            & b4[2].is_finite()
            & b4[3].is_finite();
    }
    for (&av, &bv) in ar.iter().zip(br.iter()) {
        ok &= av.is_finite() & bv.is_finite();
    }
    ok
}

/// Integrates `system` over `t_span` using reusable `workspace` and invokes `on_eval(eval_idx, state)`
/// immediately as each `t_eval[eval_idx]` is reached while the interpolated state stays hot in L1d
/// cache (eliminating large `t_eval.len() * dim` trajectory buffers and heap allocations).
pub fn solve_rk45_observe_with_workspace<S, F>(
    system: &S,
    t_span: (f64, f64),
    y0: &[f64],
    t_eval: &[f64],
    config: &Rk45Config,
    workspace: &mut Rk45Workspace,
    mut on_eval: F,
) -> Result<OdeDiagnostics>
where
    S: OdeSystem,
    F: FnMut(usize, &[f64]) -> Result<()>,
{
    let dim = system.dim();
    if dim == 0 || y0.len() != dim {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("non-empty y0 len == {dim}"),
            actual: format!("len == {}", y0.len()),
        });
    }
    let (t0, t1) = t_span;
    if !t0.is_finite() || !t1.is_finite() {
        return Err(EpidemicError::InvalidTimeSpan { t0, t1 });
    }
    if y0.iter().any(|v| !v.is_finite()) {
        return Err(EpidemicError::NonFiniteValue {
            context: "ode::solve_rk45_observe_with_workspace initial state y0",
        });
    }
    config.validate(dim)?;
    validate_t_eval(t0, t1, t_eval)?;

    if t0 == t1 {
        for idx in 0..t_eval.len() {
            on_eval(idx, y0)?;
        }
        return Ok(OdeDiagnostics::default());
    }

    workspace.ensure_dim(dim);
    let Rk45Workspace {
        y,
        y_tmp,
        y_new,
        eval_buf,
        k1,
        k2,
        k3,
        k4,
        k5,
        k6,
        k7,
        q_buf,
        y1_init,
        f1_init,
    } = workspace;

    y.copy_from_slice(y0);
    let dir = if t1 > t0 { 1.0 } else { -1.0 };
    let mut diag = OdeDiagnostics::default();

    system.rhs(t0, y, k1)?;
    diag.n_fev += 1;
    if k1.iter().any(|v| !v.is_finite()) {
        return Err(EpidemicError::NonFiniteValue {
            context: "ode::solve_rk45_observe_with_workspace initial rhs",
        });
    }

    let mut h_abs = match config.initial_step {
        Some(h_init) => h_init.min((t1 - t0).abs()).min(config.max_step),
        None => select_initial_step(
            system,
            t0,
            t1,
            y,
            k1,
            config,
            y1_init,
            f1_init,
            &mut diag.n_fev,
        )?,
    };

    let mut eval_idx = 0_usize;
    while eval_idx < t_eval.len() && (t_eval[eval_idx] - t0) * dir <= 0.0 {
        on_eval(eval_idx, y)?;
        eval_idx += 1;
    }

    let mut t = t0;
    let mut step_rejected_prev = false;
    let mut prev_err: Option<f64> = None;

    while (t1 - t) * dir > 0.0 {
        if diag.n_accepted + diag.n_rejected >= config.max_steps {
            return Err(EpidemicError::MaxStepsExceeded {
                max_steps: config.max_steps,
                t,
            });
        }

        let min_step = config
            .min_step
            .max(10.0 * f64::EPSILON * t.abs().max(t1.abs()))
            .max(f64::MIN_POSITIVE);

        let rem = (t1 - t).abs();
        let mut hit_end = h_abs >= rem;
        let (h, t_new) = if hit_end {
            (t1 - t, t1)
        } else {
            let h_signed = dir * h_abs;
            let tn = t + h_signed;
            if (tn - t1) * dir >= 0.0 {
                hit_end = true;
                (t1 - t, t1)
            } else {
                (h_signed, tn)
            }
        };

        if !hit_end && h.abs() < min_step {
            return Err(EpidemicError::StepSizeUnderflow { t, h });
        }

        rk45_stage2(dim, h, y, k1, y_tmp);
        system.rhs(t + DP5_C[1] * h, y_tmp, k2)?;

        rk45_stage3(dim, h, y, k1, k2, y_tmp);
        system.rhs(t + DP5_C[2] * h, y_tmp, k3)?;

        rk45_stage4(dim, h, y, k1, k2, k3, y_tmp);
        system.rhs(t + DP5_C[3] * h, y_tmp, k4)?;

        rk45_stage5(dim, h, y, k1, k2, k3, k4, y_tmp);
        system.rhs(t + DP5_C[4] * h, y_tmp, k5)?;

        rk45_stage6(dim, h, y, k1, k2, k3, k4, k5, y_tmp);
        system.rhs(t + DP5_C[5] * h, y_tmp, k6)?;

        rk45_propagate_5th(dim, h, y, k1, k3, k4, k5, k6, y_new);

        system.rhs(t_new, y_new, k7)?;
        diag.n_fev += 6;

        let finite_step = both_finite_unrolled(y_new, k7);
        let h_attempted = h.abs();
        if !finite_step {
            diag.n_rejected += 1;
            step_rejected_prev = true;
            h_abs = h_attempted * config.min_factor;
            if h_abs < min_step {
                return Err(EpidemicError::NonFiniteValue {
                    context: "ode::solve_rk45_observe_with_workspace stage evaluation",
                });
            }
            continue;
        }

        let err = compute_scaled_rms_error(dim, h, config, y, y_new, k1, k3, k4, k5, k6, k7);

        if !err.is_finite() {
            diag.n_rejected += 1;
            step_rejected_prev = true;
            h_abs = h_attempted * config.min_factor;
            if h_abs < min_step {
                return Err(EpidemicError::NonFiniteValue {
                    context: "ode::solve_rk45_observe_with_workspace error norm",
                });
            }
            continue;
        }

        if err <= 1.0 {
            diag.n_accepted += 1;

            if eval_idx < t_eval.len() && (hit_end || (t_eval[eval_idx] - t_new) * dir <= 0.0) {
                let single_pt = eval_idx + 1 >= t_eval.len()
                    || (!hit_end && (t_eval[eval_idx + 1] - t_new) * dir > 0.0);
                if single_pt {
                    let te = t_eval[eval_idx];
                    if (te - t_new).abs() == 0.0 {
                        on_eval(eval_idx, y_new)?;
                    } else {
                        let theta = (te - t) / h;
                        eval_dense_single_theta(h, theta, y, k1, k3, k4, k5, k6, k7, eval_buf);
                        on_eval(eval_idx, eval_buf)?;
                    }
                    eval_idx += 1;
                } else {
                    let mut computed_q = false;
                    while eval_idx < t_eval.len()
                        && (hit_end || (t_eval[eval_idx] - t_new) * dir <= 0.0)
                    {
                        let te = t_eval[eval_idx];
                        if (te - t_new).abs() == 0.0 {
                            on_eval(eval_idx, y_new)?;
                        } else {
                            if !computed_q {
                                compute_dense_q_coeffs(dim, [k1, k2, k3, k4, k5, k6, k7], q_buf);
                                computed_q = true;
                            }
                            let theta = (te - t) / h;
                            eval_dense_q_coeffs(h, theta, y, q_buf, eval_buf);
                            on_eval(eval_idx, eval_buf)?;
                        }
                        eval_idx += 1;
                    }
                }
            }

            t = t_new;
            std::mem::swap(y, y_new);
            std::mem::swap(k1, k7);

            let mut factor = if config.use_pi_controller {
                let e_curr = err.max(1e-16);
                let e_prev = prev_err.unwrap_or(e_curr).max(1e-16);
                (config.safety_factor * e_curr.powf(-0.14) * e_prev.powf(0.08))
                    .clamp(config.min_factor, config.max_factor)
            } else if err == 0.0 {
                config.max_factor
            } else {
                (config.safety_factor * err.powf(-0.2)).clamp(config.min_factor, config.max_factor)
            };

            if step_rejected_prev {
                factor = factor.min(1.0);
            }
            step_rejected_prev = false;
            prev_err = Some(err);
            h_abs = (h_attempted * factor).min(config.max_step);
        } else {
            diag.n_rejected += 1;
            step_rejected_prev = true;
            let factor = (config.safety_factor * err.powf(-0.2)).clamp(config.min_factor, 1.0);
            h_abs = h_attempted * factor;
            if h_abs < min_step {
                return Err(EpidemicError::StepSizeUnderflow { t, h: dir * h_abs });
            }
        }
    }

    Ok(diag)
}

/// Integrates `system` over `t_span` and writes evaluated states at `t_eval` into a contiguous
/// flat buffer `out_y_flat` (`t_eval.len() * system.dim()`) using reusable `workspace` with
/// zero heap allocations inside the integration loop.
pub fn solve_rk45_flat_with_workspace<S: OdeSystem>(
    system: &S,
    t_span: (f64, f64),
    y0: &[f64],
    t_eval: &[f64],
    config: &Rk45Config,
    workspace: &mut Rk45Workspace,
    out_y_flat: &mut [f64],
) -> Result<OdeDiagnostics> {
    let dim = system.dim();
    let expected_flat = t_eval.len().saturating_mul(dim);
    if out_y_flat.len() != expected_flat {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("out_y_flat len == {expected_flat}"),
            actual: format!("len == {}", out_y_flat.len()),
        });
    }
    solve_rk45_observe_with_workspace(
        system,
        t_span,
        y0,
        t_eval,
        config,
        workspace,
        |idx, state| {
            out_y_flat[idx * dim..(idx + 1) * dim].copy_from_slice(state);
            Ok(())
        },
    )
}

/// Integrates `system` from `t_span.0` to `t_span.1` starting at `y0` using adaptive
/// Dormand-Prince RK45 with FSAL, quartic dense output, and caller-provided `workspace`.
pub fn solve_rk45_with_workspace<S: OdeSystem>(
    system: &S,
    t_span: (f64, f64),
    y0: &[f64],
    t_eval: Option<&[f64]>,
    config: &Rk45Config,
    store_dense: bool,
    workspace: &mut Rk45Workspace,
) -> Result<OdeSolution> {
    let dim = system.dim();
    if dim == 0 || y0.len() != dim {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("non-empty y0 len == {dim}"),
            actual: format!("len == {}", y0.len()),
        });
    }
    let (t0, t1) = t_span;
    if !t0.is_finite() || !t1.is_finite() {
        return Err(EpidemicError::InvalidTimeSpan { t0, t1 });
    }
    if y0.iter().any(|v| !v.is_finite()) {
        return Err(EpidemicError::NonFiniteValue {
            context: "ode::solve_rk45 initial state y0",
        });
    }
    config.validate(dim)?;
    if let Some(grid) = t_eval {
        validate_t_eval(t0, t1, grid)?;
    }

    // Zero-length integration span.
    if t0 == t1 {
        let out_t = match t_eval {
            Some(grid) => grid.to_vec(),
            None => vec![t0],
        };
        let out_y = vec![y0.to_vec(); out_t.len()];
        return Ok(OdeSolution {
            t: out_t,
            y: out_y,
            diagnostics: OdeDiagnostics::default(),
            dense: if store_dense {
                Some(DenseTrajectory {
                    segments: Vec::new(),
                })
            } else {
                None
            },
        });
    }

    workspace.ensure_dim(dim);
    let Rk45Workspace {
        y,
        y_tmp,
        y_new,
        k1,
        k2,
        k3,
        k4,
        k5,
        k6,
        k7,
        q_buf,
        y1_init,
        f1_init,
        ..
    } = workspace;

    let dir = if t1 > t0 { 1.0 } else { -1.0 };
    let mut diag = OdeDiagnostics::default();
    y.copy_from_slice(y0);

    system.rhs(t0, y, k1)?;
    diag.n_fev += 1;
    if k1.iter().any(|v| !v.is_finite()) {
        return Err(EpidemicError::NonFiniteValue {
            context: "ode::solve_rk45 initial rhs",
        });
    }

    let mut h_abs = match config.initial_step {
        Some(h_init) => h_init.min((t1 - t0).abs()).min(config.max_step),
        None => select_initial_step(
            system,
            t0,
            t1,
            y,
            k1,
            config,
            y1_init,
            f1_init,
            &mut diag.n_fev,
        )?,
    };

    let mut out_t = Vec::new();
    let mut out_y = Vec::new();
    let mut eval_idx = 0_usize;

    if let Some(grid) = t_eval {
        out_t.reserve(grid.len());
        out_y.reserve(grid.len());
        while eval_idx < grid.len() && (grid[eval_idx] - t0) * dir <= 0.0 {
            out_t.push(grid[eval_idx]);
            out_y.push(y.clone());
            eval_idx += 1;
        }
    } else {
        out_t.push(t0);
        out_y.push(y.clone());
    }

    let mut segments = Vec::new();
    let mut t = t0;
    let mut step_rejected_prev = false;
    let mut prev_err: Option<f64> = None;

    while (t1 - t) * dir > 0.0 {
        if diag.n_accepted + diag.n_rejected >= config.max_steps {
            return Err(EpidemicError::MaxStepsExceeded {
                max_steps: config.max_steps,
                t,
            });
        }

        let min_step = config
            .min_step
            .max(10.0 * f64::EPSILON * t.abs().max(t1.abs()))
            .max(f64::MIN_POSITIVE);

        let rem = (t1 - t).abs();
        let mut hit_end = h_abs >= rem;
        let (h, t_new) = if hit_end {
            (t1 - t, t1)
        } else {
            let h_signed = dir * h_abs;
            let tn = t + h_signed;
            if (tn - t1) * dir >= 0.0 {
                hit_end = true;
                (t1 - t, t1)
            } else {
                (h_signed, tn)
            }
        };

        if !hit_end && h.abs() < min_step {
            return Err(EpidemicError::StepSizeUnderflow { t, h });
        }

        rk45_stage2(dim, h, y, k1, y_tmp);
        system.rhs(t + DP5_C[1] * h, y_tmp, k2)?;

        rk45_stage3(dim, h, y, k1, k2, y_tmp);
        system.rhs(t + DP5_C[2] * h, y_tmp, k3)?;

        rk45_stage4(dim, h, y, k1, k2, k3, y_tmp);
        system.rhs(t + DP5_C[3] * h, y_tmp, k4)?;

        rk45_stage5(dim, h, y, k1, k2, k3, k4, y_tmp);
        system.rhs(t + DP5_C[4] * h, y_tmp, k5)?;

        rk45_stage6(dim, h, y, k1, k2, k3, k4, k5, y_tmp);
        system.rhs(t + DP5_C[5] * h, y_tmp, k6)?;

        rk45_propagate_5th(dim, h, y, k1, k3, k4, k5, k6, y_new);

        // Stage 7 (FSAL: equals k1 of the next step if accepted)
        system.rhs(t_new, y_new, k7)?;
        diag.n_fev += 6;

        let finite_step = both_finite_unrolled(y_new, k7);
        let h_attempted = h.abs();

        if !finite_step {
            diag.n_rejected += 1;
            step_rejected_prev = true;
            h_abs = h_attempted * config.min_factor;
            if h_abs < min_step {
                return Err(EpidemicError::NonFiniteValue {
                    context: "ode::solve_rk45 stage evaluation",
                });
            }
            continue;
        }

        let err = compute_scaled_rms_error(dim, h, config, y, y_new, k1, k3, k4, k5, k6, k7);

        if !err.is_finite() {
            diag.n_rejected += 1;
            step_rejected_prev = true;
            h_abs = h_attempted * config.min_factor;
            if h_abs < min_step {
                return Err(EpidemicError::NonFiniteValue {
                    context: "ode::solve_rk45 error norm",
                });
            }
            continue;
        }

        if err <= 1.0 {
            diag.n_accepted += 1;

            let need_eval = match t_eval {
                Some(grid) => {
                    eval_idx < grid.len() && (hit_end || (grid[eval_idx] - t_new) * dir <= 0.0)
                }
                None => false,
            };

            if store_dense {
                let seg =
                    DenseOutputSegment::from_stages(t, t_new, h, y, [k1, k2, k3, k4, k5, k6, k7]);
                if let Some(grid) = t_eval {
                    while eval_idx < grid.len()
                        && (hit_end || (grid[eval_idx] - t_new) * dir <= 0.0)
                    {
                        let te = grid[eval_idx];
                        out_t.push(te);
                        if (te - t_new).abs() == 0.0 {
                            out_y.push(y_new.clone());
                        } else {
                            let mut interp = vec![0.0_f64; dim];
                            seg.evaluate_into(te, &mut interp)?;
                            out_y.push(interp);
                        }
                        eval_idx += 1;
                    }
                }
                segments.push(seg);
            } else if need_eval {
                if let Some(grid) = t_eval {
                    let mut computed_q = false;
                    while eval_idx < grid.len()
                        && (hit_end || (grid[eval_idx] - t_new) * dir <= 0.0)
                    {
                        let te = grid[eval_idx];
                        out_t.push(te);
                        if (te - t_new).abs() == 0.0 {
                            out_y.push(y_new.clone());
                        } else {
                            if !computed_q {
                                compute_dense_q_coeffs(dim, [k1, k2, k3, k4, k5, k6, k7], q_buf);
                                computed_q = true;
                            }
                            let mut interp = vec![0.0_f64; dim];
                            let theta = (te - t) / h;
                            eval_dense_q_coeffs(h, theta, y, q_buf, &mut interp);
                            out_y.push(interp);
                        }
                        eval_idx += 1;
                    }
                }
            }

            if t_eval.is_none() {
                out_t.push(t_new);
                out_y.push(y_new.clone());
            }

            // Advance state using FSAL swap (zero allocations).
            t = t_new;
            std::mem::swap(y, y_new);
            std::mem::swap(k1, k7);

            // Step-size update.
            let mut factor = if config.use_pi_controller {
                let e_curr = err.max(1e-16);
                let e_prev = prev_err.unwrap_or(e_curr).max(1e-16);
                (config.safety_factor * e_curr.powf(-0.14) * e_prev.powf(0.08))
                    .clamp(config.min_factor, config.max_factor)
            } else if err == 0.0 {
                config.max_factor
            } else {
                (config.safety_factor * err.powf(-0.2)).clamp(config.min_factor, config.max_factor)
            };

            if step_rejected_prev {
                factor = factor.min(1.0);
            }
            step_rejected_prev = false;
            prev_err = Some(err);
            h_abs = (h_attempted * factor).min(config.max_step);
        } else {
            diag.n_rejected += 1;
            step_rejected_prev = true;
            let factor = (config.safety_factor * err.powf(-0.2)).clamp(config.min_factor, 1.0);
            h_abs = h_attempted * factor;
            if h_abs < min_step {
                return Err(EpidemicError::StepSizeUnderflow { t, h: dir * h_abs });
            }
        }
    }

    Ok(OdeSolution {
        t: out_t,
        y: out_y,
        diagnostics: diag,
        dense: if store_dense {
            Some(DenseTrajectory { segments })
        } else {
            None
        },
    })
}

/// Integrates `system` from `t_span.0` to `t_span.1` starting at `y0` using adaptive
/// Dormand-Prince RK45 with FSAL and quartic dense output.
///
/// If `t_eval` is `Some(grid)`, states are evaluated at those exact timestamps via the
/// Shampine (1986) quartic interpolant without constraining internal step sizes.
/// If `store_dense` is `true`, the full [`DenseTrajectory`] is retained in [`OdeSolution::dense`].
pub fn solve_rk45<S: OdeSystem>(
    system: &S,
    t_span: (f64, f64),
    y0: &[f64],
    t_eval: Option<&[f64]>,
    config: &Rk45Config,
    store_dense: bool,
) -> Result<OdeSolution> {
    let mut ws = Rk45Workspace::with_capacity(system.dim());
    solve_rk45_with_workspace(system, t_span, y0, t_eval, config, store_dense, &mut ws)
}

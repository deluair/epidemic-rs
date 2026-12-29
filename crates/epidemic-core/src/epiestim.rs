//! Cori et al. (2013, AJE) exact Bayesian Gamma posterior instantaneous reproduction number $R_t$.
//!
//! Implements:
//! - Exact discrete shifted-Gamma serial interval PMF (`EpiEstim::discr_si`, Web Appendix 11).
//! - Compensated renewal infectiousness convolution $\Lambda_t = \sum_{s \ge 1} I_{t-s} w_s$.
//! - Exact conjugate Gamma posterior $R_{t_1, t_2} \mid I \sim \mathrm{Gamma}(a_{\mathrm{post}}, b_{\mathrm{post}})$
//!   with analytical mean, SD, mode, CV, $P(R_t > 1 \mid I)$, and exact quantiles.
//! - Uncertain serial interval marginal Gamma-mixture extension (`method = "uncertain_si"`).

use crate::error::{EpidemicError, Result};
use crate::linalg::{neumaier_sum, quantile_sorted, WelfordStats};
use crate::rng::Xoshiro256PlusPlus;
use crate::special::{
    chi2_sf, gamma_cdf, gamma_pdf, gamma_quantile, gamma_sf, normal_sf, student_t_sf,
};

/// Conjugate Gamma prior on $R_t$ parameterized by shape $a_0 > 0$ and rate $b_0 > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GammaPrior {
    /// Prior shape $a_0 = (\mu_0 / \sigma_0)^2$.
    pub shape: f64,
    /// Prior rate $b_0 = \mu_0 / \sigma_0^2 = 1 / \theta_0$.
    pub rate: f64,
}

impl GammaPrior {
    /// Constructs a Gamma prior from `(mean, std)` matching Cori et al. (2013) (`mean_prior`, `std_prior`).
    pub fn from_mean_std(mean: f64, std: f64) -> Result<Self> {
        if !mean.is_finite() || mean <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "mean",
                value: mean,
                reason: "prior mean must be finite and > 0",
            });
        }
        if !std.is_finite() || std <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "std",
                value: std,
                reason: "prior std must be finite and > 0",
            });
        }
        let cv = mean / std;
        Ok(Self {
            shape: cv * cv,
            rate: mean / (std * std),
        })
    }

    /// Validates shape and rate positivity.
    pub fn validate(&self) -> Result<()> {
        if !self.shape.is_finite() || self.shape <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "shape",
                value: self.shape,
                reason: "prior shape must be finite and > 0",
            });
        }
        if !self.rate.is_finite() || self.rate <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "rate",
                value: self.rate,
                reason: "prior rate must be finite and > 0",
            });
        }
        Ok(())
    }
}

impl Default for GammaPrior {
    /// Default Cori et al. (2013) weakly informative prior: $\mu_0 = 5.0, \sigma_0 = 5.0$ ($a_0 = 1, b_0 = 0.2$).
    fn default() -> Self {
        Self {
            shape: 1.0,
            rate: 0.2,
        }
    }
}

/// Serial interval distribution specification $w_1, \dots, w_S$ (with $w_0 = 0$).
#[derive(Debug, Clone, PartialEq)]
pub enum SerialInterval {
    /// Cori et al. (2013) discrete shifted-Gamma (`discr_si`) with mean $\mu > 1$, std $\sigma > 0$,
    /// and optional truncation lag `max_lag` (`None` chooses tail mass `< 1e-12`).
    ShiftedGamma {
        /// Serial interval mean in days (must satisfy $\mu > 1.0$).
        mean: f64,
        /// Serial interval standard deviation in days ($\sigma > 0.0$).
        std: f64,
        /// Optional maximum discrete lag $S_{\max} \ge 1$.
        max_lag: Option<usize>,
    },
    /// User-supplied normalized discrete weights `w[0] = w_1, w[1] = w_2, ...` summing to 1.
    Custom(Vec<f64>),
}

/// Evaluates the exact Cori et al. (2013) Web Appendix 11 discrete probability mass at lag `k >= 1`,
/// automatically switching to survival functions $Q = 1 - F_\Gamma$ in the right tail to eliminate
/// catastrophic $1 - 1$ cancellation at large lags.
fn discr_si_lag(k: usize, shape: f64, scale: f64) -> Result<f64> {
    let rate = 1.0 / scale;
    let kf = k as f64;
    let km1 = (k - 1) as f64;
    let km2 = (k as f64) - 2.0;

    if km2 > shape * scale {
        let sf_a = |x: f64| -> Result<f64> {
            if x <= 0.0 {
                Ok(1.0)
            } else {
                gamma_sf(x, shape, rate)
            }
        };
        let sf_ap1 = |x: f64| -> Result<f64> {
            if x <= 0.0 {
                Ok(1.0)
            } else {
                gamma_sf(x, shape + 1.0, rate)
            }
        };
        // Since k + (k-2) - 2(k-1) == 0 and 2 - 1 - 1 == 0, substituting F = 1 - S negates both sums.
        let t1 = -(kf * sf_a(kf)? + km2 * sf_a(km2)? - 2.0 * km1 * sf_a(km1)?);
        let t2 = -shape * scale * (2.0 * sf_ap1(km1)? - sf_ap1(km2)? - sf_ap1(kf)?);
        return Ok((t1 + t2).max(0.0));
    }

    let cdf_a = |x: f64| -> Result<f64> {
        if x <= 0.0 {
            Ok(0.0)
        } else {
            gamma_cdf(x, shape, rate)
        }
    };
    let cdf_ap1 = |x: f64| -> Result<f64> {
        if x <= 0.0 {
            Ok(0.0)
        } else {
            gamma_cdf(x, shape + 1.0, rate)
        }
    };

    let t1 = kf * cdf_a(kf)? + km2 * cdf_a(km2)? - 2.0 * km1 * cdf_a(km1)?;
    let t2 = shape * scale * (2.0 * cdf_ap1(km1)? - cdf_ap1(km2)? - cdf_ap1(kf)?);
    Ok((t1 + t2).max(0.0))
}

/// Computes the exact Cori et al. (2013) Web Appendix 11 discrete shifted-Gamma serial interval
/// vector `[w_1, w_2, ..., w_{max_lag}]` matching `EpiEstim::discr_si(1..=max_lag, mean, std)`.
pub fn discrete_si_gamma(mean: f64, std: f64, max_lag: Option<usize>) -> Result<Vec<f64>> {
    if !mean.is_finite() || mean <= 1.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "mean",
            value: mean,
            reason: "shifted-Gamma serial interval requires mean > 1.0",
        });
    }
    if !std.is_finite() || std <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "std",
            value: std,
            reason: "serial interval std must be finite and > 0",
        });
    }
    if let Some(0) = max_lag {
        return Err(EpidemicError::InvalidParameter {
            name: "max_lag",
            value: 0.0,
            reason: "max_lag must be >= 1",
        });
    }

    let shifted_mean = mean - 1.0;
    let shape = (shifted_mean / std).powi(2);
    let scale = (std * std) / shifted_mean;

    let mut weights = Vec::new();
    match max_lag {
        Some(s_max) => {
            weights.reserve(s_max);
            for k in 1..=s_max {
                weights.push(discr_si_lag(k, shape, scale)?);
            }
            let total = neumaier_sum(&weights);
            if total <= 0.0 || !total.is_finite() {
                return Err(EpidemicError::InvalidDistribution {
                    context: "epiestim::discrete_si_gamma",
                    reason: "truncated serial interval has zero total probability mass",
                });
            }
            for w in &mut weights {
                *w /= total;
            }
        }
        None => {
            const MAX_AUTO_LAG: usize = 5_000;
            let mut cum = 0.0_f64;
            for k in 1..=MAX_AUTO_LAG {
                let wk = discr_si_lag(k, shape, scale)?;
                weights.push(wk);
                cum += wk;
                if (k as f64) > mean + 3.0 * std && (1.0 - cum) < 1e-12 && wk < 1e-14 {
                    break;
                }
            }
            let total = neumaier_sum(&weights);
            if total <= 0.0 || !total.is_finite() {
                return Err(EpidemicError::InvalidDistribution {
                    context: "epiestim::discrete_si_gamma",
                    reason: "serial interval has zero total probability mass",
                });
            }
            for w in &mut weights {
                *w /= total;
            }
        }
    }

    Ok(weights)
}

/// Configuration for sliding-window Cori et al. (2013) $R_t$ estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct EpiEstimConfig {
    /// Serial interval kernel specification.
    pub serial_interval: SerialInterval,
    /// Conjugate Gamma prior (default $\mu_0 = 5, \sigma_0 = 5$).
    pub prior: GammaPrior,
    /// Number of days $W \ge 1$ in each sliding estimation window `[t_end - W + 1, t_end]` (default `7`).
    pub window_size: usize,
    /// Posterior CV threshold above which `low_incidence_warning` is flagged (Cori et al. default `0.3`).
    pub max_cv_warning: f64,
}

impl Default for EpiEstimConfig {
    fn default() -> Self {
        Self {
            serial_interval: SerialInterval::ShiftedGamma {
                mean: 4.7,
                std: 2.9,
                max_lag: None,
            },
            prior: GammaPrior::default(),
            window_size: 7,
            max_cv_warning: 0.3,
        }
    }
}

/// Posterior $R_t$ summary for a single sliding window `[t_start, t_end]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtEstimatePoint {
    /// 0-based inclusive start day index $t_1 \ge 1$.
    pub t_start: usize,
    /// 0-based inclusive end day index $t_2 = t_1 + W - 1$.
    pub t_end: usize,
    /// Window incidence sum $\sum_{u=t_1}^{t_2} I_u$.
    pub window_incidence: f64,
    /// Window total infectiousness sum $\sum_{u=t_1}^{t_2} \Lambda_u$.
    pub window_infectiousness: f64,
    /// Exact posterior Gamma shape $a_{\mathrm{post}} = a_0 + \sum I_u$.
    pub posterior_shape: f64,
    /// Exact posterior Gamma rate $b_{\mathrm{post}} = b_0 + \sum \Lambda_u$.
    pub posterior_rate: f64,
    /// Posterior mean $\mathbb{E}[R_t \mid I]$.
    pub mean: f64,
    /// Posterior standard deviation $\mathrm{SD}(R_t \mid I)$.
    pub sd: f64,
    /// Posterior mode $\max(a_{\mathrm{post}} - 1, 0) / b_{\mathrm{post}}$.
    pub mode: f64,
    /// Posterior coefficient of variation $\mathrm{SD} / \mathrm{mean}$.
    pub cv: f64,
    /// Exact 2.5% credible interval lower bound.
    pub q025: f64,
    /// Exact 5% quantile.
    pub q05: f64,
    /// Exact 25% quantile.
    pub q25: f64,
    /// Exact posterior median (50% quantile).
    pub median: f64,
    /// Exact 75% quantile.
    pub q75: f64,
    /// Exact 95% quantile.
    pub q95: f64,
    /// Exact 97.5% credible interval upper bound.
    pub q975: f64,
    /// Exact posterior probability of epidemic expansion $P(R_t > 1 \mid I)$.
    pub prob_gt_one: f64,
    /// `true` if $\mathrm{CV} > \text{max\_cv\_warning}$ or $\sum \Lambda_u = 0$.
    pub low_incidence_warning: bool,
}

/// Complete $R_t$ estimation output aligned to an input daily incidence series.
#[derive(Debug, Clone, PartialEq)]
pub struct RtSeries {
    /// Serial interval PMF $[w_1, \dots, w_S]$ used for estimation.
    pub serial_interval_weights: Vec<f64>,
    /// Daily total infectiousness $\Lambda_t$ for $t = 0, \dots, T-1$.
    pub total_infectiousness: Vec<f64>,
    /// Per-window exact posterior $R_t$ estimates.
    pub estimates: Vec<RtEstimatePoint>,
}

/// Validates an incidence series contains finite non-negative counts.
fn validate_incidence(incidence: &[f64]) -> Result<()> {
    if incidence.is_empty() {
        return Err(EpidemicError::InvalidParameter {
            name: "incidence",
            value: 0.0,
            reason: "incidence series must be non-empty",
        });
    }
    for &x in incidence {
        if !x.is_finite() || x < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "incidence",
                value: x,
                reason: "incidence counts must be finite and >= 0",
            });
        }
    }
    Ok(())
}

/// Validates and extracts normalized serial interval weights from [`SerialInterval`].
fn resolve_si_weights(si: &SerialInterval) -> Result<Vec<f64>> {
    match si {
        SerialInterval::ShiftedGamma { mean, std, max_lag } => {
            discrete_si_gamma(*mean, *std, *max_lag)
        }
        SerialInterval::Custom(weights) => {
            if weights.is_empty() {
                return Err(EpidemicError::InvalidDistribution {
                    context: "serial_interval",
                    reason: "custom serial interval weights must be non-empty",
                });
            }
            for &w in weights {
                if !w.is_finite() || w < 0.0 {
                    return Err(EpidemicError::InvalidDistribution {
                        context: "serial_interval",
                        reason: "serial interval weights must be finite and >= 0",
                    });
                }
            }
            let sum = neumaier_sum(weights);
            if !sum.is_finite() || sum <= 0.0 || (sum - 1.0).abs() > 1e-4 {
                return Err(EpidemicError::InvalidDistribution {
                    context: "serial_interval",
                    reason: "custom serial interval weights must sum to 1",
                });
            }
            Ok(weights.iter().map(|&w| w / sum).collect())
        }
    }
}

/// Computes daily total infectiousness $\Lambda_t = \sum_{s=1}^{\min(t, S)} I_{t-s} w_s$
/// directly into preallocated `lambda_out` (length `incidence.len()`) without heap allocation.
pub fn compute_total_infectiousness_into(
    incidence: &[f64],
    si_weights: &[f64],
    lambda_out: &mut [f64],
) -> Result<()> {
    validate_incidence(incidence)?;
    if si_weights.is_empty() {
        return Err(EpidemicError::InvalidDistribution {
            context: "serial_interval",
            reason: "serial interval weights must be non-empty",
        });
    }
    if lambda_out.len() != incidence.len() {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("lambda_out len == {}", incidence.len()),
            actual: format!("len == {}", lambda_out.len()),
        });
    }
    for &w in si_weights {
        if !w.is_finite() || w < 0.0 {
            return Err(EpidemicError::InvalidDistribution {
                context: "serial_interval",
                reason: "serial interval weights must be finite and >= 0",
            });
        }
    }

    let n = incidence.len();
    let s_len = si_weights.len();
    lambda_out[0] = 0.0;
    for t in 1..n {
        let max_s = t.min(s_len);
        // Neumaier compensated convolution sum for Lambda_t.
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for s in 1..=max_s {
            let term = incidence[t - s] * si_weights[s - 1];
            let next = sum + term;
            if sum.abs() >= term.abs() {
                comp += (sum - next) + term;
            } else {
                comp += (term - next) + sum;
            }
            sum = next;
        }
        lambda_out[t] = sum + comp;
    }
    Ok(())
}

/// Computes daily total infectiousness $\Lambda_t = \sum_{s=1}^{\min(t, S)} I_{t-s} w_s$.
pub fn compute_total_infectiousness(incidence: &[f64], si_weights: &[f64]) -> Result<Vec<f64>> {
    let mut lambda = vec![0.0_f64; incidence.len()];
    compute_total_infectiousness_into(incidence, si_weights, &mut lambda)?;
    Ok(lambda)
}

/// Estimates instantaneous reproduction numbers $R_t$ via Cori et al. (2013) exact Bayesian
/// conjugate Gamma updating across sliding windows, parallelized over `num_threads`
/// (`0` = `std::thread::available_parallelism()`).
pub fn estimate_rt_parallel(
    incidence: &[f64],
    config: &EpiEstimConfig,
    num_threads: usize,
) -> Result<RtSeries> {
    config.prior.validate()?;
    validate_incidence(incidence)?;
    if config.window_size == 0 || incidence.len() <= config.window_size {
        return Err(EpidemicError::InvalidParameter {
            name: "window_size",
            value: config.window_size as f64,
            reason: "window_size must be >= 1 and strictly less than incidence.len()",
        });
    }
    if !config.max_cv_warning.is_finite() || config.max_cv_warning <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "max_cv_warning",
            value: config.max_cv_warning,
            reason: "max_cv_warning must be finite and > 0",
        });
    }

    let si_weights = resolve_si_weights(&config.serial_interval)?;
    let total_infectiousness = compute_total_infectiousness(incidence, &si_weights)?;

    let t_len = incidence.len();
    let w = config.window_size;
    let n_windows = t_len - w;

    let zero_pt = RtEstimatePoint {
        t_start: 0,
        t_end: 0,
        window_incidence: 0.0,
        window_infectiousness: 0.0,
        posterior_shape: 0.0,
        posterior_rate: 0.0,
        mean: 0.0,
        sd: 0.0,
        mode: 0.0,
        cv: 0.0,
        q025: 0.0,
        q05: 0.0,
        q25: 0.0,
        median: 0.0,
        q75: 0.0,
        q95: 0.0,
        q975: 0.0,
        prob_gt_one: 0.0,
        low_incidence_warning: false,
    };
    let mut estimates = vec![zero_pt; n_windows];

    let hw = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let workers = if num_threads == 0 {
        if n_windows >= 32 {
            hw
        } else {
            1
        }
    } else {
        num_threads
    }
    .min(n_windows)
    .max(1);

    let chunk = n_windows.div_ceil(workers);
    let inf_ref = &total_infectiousness;
    let mut errs: Vec<Result<()>> = Vec::with_capacity(workers);

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut rem = estimates.as_mut_slice();
        let mut w_start = 0_usize;
        while w_start < n_windows {
            let len = chunk.min(n_windows - w_start);
            let (slot, next_rem) = rem.split_at_mut(len);
            rem = next_rem;
            let ws = w_start;
            w_start += len;

            handles.push(scope.spawn(move || -> Result<()> {
                for (offset, out_pt) in slot.iter_mut().enumerate() {
                    let t_start = ws + offset + 1;
                    let t_end = t_start + w - 1;
                    let win_inc = neumaier_sum(&incidence[t_start..=t_end]);
                    let win_inf = neumaier_sum(&inf_ref[t_start..=t_end]);

                    let a_post = config.prior.shape + win_inc;
                    let b_post = config.prior.rate + win_inf;

                    let mean = a_post / b_post;
                    let sd = a_post.sqrt() / b_post;
                    let mode = (a_post - 1.0).max(0.0) / b_post;
                    let cv = 1.0 / a_post.sqrt();

                    let q025 = gamma_quantile(0.025, a_post, b_post)?;
                    let q05 = gamma_quantile(0.05, a_post, b_post)?;
                    let q25 = gamma_quantile(0.25, a_post, b_post)?;
                    let median = gamma_quantile(0.50, a_post, b_post)?;
                    let q75 = gamma_quantile(0.75, a_post, b_post)?;
                    let q95 = gamma_quantile(0.95, a_post, b_post)?;
                    let q975 = gamma_quantile(0.975, a_post, b_post)?;
                    let prob_gt_one = gamma_sf(1.0, a_post, b_post)?;
                    let low_incidence_warning = cv > config.max_cv_warning || win_inf <= 0.0;

                    *out_pt = RtEstimatePoint {
                        t_start,
                        t_end,
                        window_incidence: win_inc,
                        window_infectiousness: win_inf,
                        posterior_shape: a_post,
                        posterior_rate: b_post,
                        mean,
                        sd,
                        mode,
                        cv,
                        q025,
                        q05,
                        q25,
                        median,
                        q75,
                        q95,
                        q975,
                        prob_gt_one,
                        low_incidence_warning,
                    };
                }
                Ok(())
            }));
        }

        for h in handles {
            match h.join() {
                Ok(res) => errs.push(res),
                Err(_) => errs.push(Err(EpidemicError::ConvergenceFailure {
                    algorithm: "epiestim::estimate_rt_parallel worker panicked",
                    iterations: 0,
                    residual: f64::NAN,
                })),
            }
        }
    });

    for res in errs {
        res?;
    }

    Ok(RtSeries {
        serial_interval_weights: si_weights,
        total_infectiousness,
        estimates,
    })
}

/// Estimates instantaneous reproduction numbers $R_t$ via Cori et al. (2013) exact Bayesian
/// conjugate Gamma updating across sliding windows.
pub fn estimate_rt(incidence: &[f64], config: &EpiEstimConfig) -> Result<RtSeries> {
    estimate_rt_parallel(incidence, config, 0)
}

/// Truncated-normal hyperparameter specification for uncertain serial interval $R_t$ estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UncertainSiSpec {
    /// Mean of serial interval mean $\bar{\mu}_{\mathrm{si}}$.
    pub mean_si: f64,
    /// SD of serial interval mean $s_\mu > 0$.
    pub std_mean_si: f64,
    /// Lower truncation bound on $\mu_{\mathrm{si}}$ (must exceed `1.0`).
    pub min_mean_si: f64,
    /// Upper truncation bound on $\mu_{\mathrm{si}}$.
    pub max_mean_si: f64,
    /// Mean of serial interval SD $\bar{\sigma}_{\mathrm{si}}$.
    pub std_si: f64,
    /// SD of serial interval SD $s_\sigma > 0$.
    pub std_std_si: f64,
    /// Lower truncation bound on $\sigma_{\mathrm{si}}$ (`> 0.0`).
    pub min_std_si: f64,
    /// Upper truncation bound on $\sigma_{\mathrm{si}}$.
    pub max_std_si: f64,
    /// Number of sampled serial interval pairs $M_{\mathrm{si}} \ge 1$.
    pub num_si_samples: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl UncertainSiSpec {
    fn validate(&self) -> Result<()> {
        if self.num_si_samples == 0 {
            return Err(EpidemicError::InvalidParameter {
                name: "num_si_samples",
                value: 0.0,
                reason: "num_si_samples must be >= 1",
            });
        }
        if !self.mean_si.is_finite()
            || !self.std_mean_si.is_finite()
            || self.std_mean_si <= 0.0
            || !self.min_mean_si.is_finite()
            || !self.max_mean_si.is_finite()
            || self.min_mean_si <= 1.0
            || self.min_mean_si >= self.max_mean_si
        {
            return Err(EpidemicError::InvalidParameter {
                name: "mean_si_spec",
                value: self.min_mean_si,
                reason: "requires 1.0 < min_mean_si < max_mean_si and std_mean_si > 0",
            });
        }
        if !self.std_si.is_finite()
            || !self.std_std_si.is_finite()
            || self.std_std_si <= 0.0
            || !self.min_std_si.is_finite()
            || !self.max_std_si.is_finite()
            || self.min_std_si <= 0.0
            || self.min_std_si >= self.max_std_si
        {
            return Err(EpidemicError::InvalidParameter {
                name: "std_si_spec",
                value: self.min_std_si,
                reason: "requires 0.0 < min_std_si < max_std_si and std_std_si > 0",
            });
        }
        Ok(())
    }
}

/// Deterministic safeguarded Newton/bisection inversion of the equal-weight Gamma mixture CDF
/// $F_{\mathrm{mix}}(r) = \frac{1}{M}\sum_m F_\Gamma(r; a, b_m) = p$.
fn gamma_mixture_quantile(p: f64, shape: f64, rates: &[f64]) -> Result<f64> {
    let mut b_min = f64::INFINITY;
    let mut b_max = 0.0_f64;
    for &b in rates {
        if b < b_min {
            b_min = b;
        }
        if b > b_max {
            b_max = b;
        }
    }
    if (b_max - b_min).abs() <= 1e-15 * b_max.max(1.0) {
        return gamma_quantile(p, shape, b_min);
    }

    // F_Gamma(r; a, b) increases strictly with b, so the mixture quantile lies in [q(b_max), q(b_min)].
    let mut lo = gamma_quantile(p, shape, b_max)?;
    let mut hi = gamma_quantile(p, shape, b_min)?;
    let inv_m = 1.0 / (rates.len() as f64);

    let mut r = 0.5 * (lo + hi);
    let p_scale = p.min(1.0 - p);
    for _ in 0..80 {
        let mut cdf_sum = 0.0_f64;
        let mut pdf_sum = 0.0_f64;
        for &b in rates {
            cdf_sum += gamma_cdf(r, shape, b)?;
            pdf_sum += gamma_pdf(r, shape, b)?;
        }
        let err = cdf_sum * inv_m - p;
        if err.abs() <= 1e-13 * p_scale {
            return Ok(r);
        }
        if err < 0.0 {
            lo = r;
        } else {
            hi = r;
        }
        let pdf = pdf_sum * inv_m;
        let next = if pdf > 1e-300 && pdf.is_finite() {
            let cand = r - err / pdf;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - r).abs() <= 1e-12 * next.abs().max(1e-300)
            || (hi - lo) <= 1e-12 * next.abs().max(1e-300)
        {
            return Ok(next);
        }
        r = next;
    }
    Ok(r)
}

/// Estimates $R_t$ marginalizing over serial interval uncertainty (`EpiEstim` `method = "uncertain_si"`)
/// via exact Gamma-mixture moments and deterministic mixture-CDF inversion, using contiguous flat
/// storage (`m * T`) and `std::thread::scope` multi-core parallelism (`num_threads == 0` uses all cores).
pub fn estimate_rt_uncertain_si_parallel(
    incidence: &[f64],
    spec: &UncertainSiSpec,
    prior: &GammaPrior,
    window_size: usize,
    max_cv_warning: f64,
    num_threads: usize,
) -> Result<Vec<RtEstimatePoint>> {
    prior.validate()?;
    validate_incidence(incidence)?;
    spec.validate()?;
    if window_size == 0 || incidence.len() <= window_size {
        return Err(EpidemicError::InvalidParameter {
            name: "window_size",
            value: window_size as f64,
            reason: "window_size must be >= 1 and strictly less than incidence.len()",
        });
    }
    if !max_cv_warning.is_finite() || max_cv_warning <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "max_cv_warning",
            value: max_cv_warning,
            reason: "max_cv_warning must be finite and > 0",
        });
    }

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(spec.seed);
    let m = spec.num_si_samples;
    let t_len = incidence.len();
    // Draw (mu_m, sd_m) pairs sequentially from the deterministic PRNG stream, then compute
    // shifted-Gamma SI kernels and infectiousness convolutions in parallel directly into flat storage.
    let mut si_params = Vec::with_capacity(m);
    for _ in 0..m {
        let mu_m = rng.trunc_normal(
            spec.mean_si,
            spec.std_mean_si,
            spec.min_mean_si,
            spec.max_mean_si,
        )?;
        let sd_m = rng.trunc_normal(
            spec.std_si,
            spec.std_std_si,
            spec.min_std_si,
            spec.max_std_si,
        )?;
        si_params.push((mu_m, sd_m));
    }

    let hw = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let si_workers = if num_threads == 0 {
        if m >= 16 {
            hw
        } else {
            1
        }
    } else {
        num_threads
    }
    .min(m)
    .max(1);

    let mut lambdas_flat = vec![0.0_f64; m * t_len];
    if si_workers == 1 {
        for (s_idx, &(mu_m, sd_m)) in si_params.iter().enumerate() {
            let w_m = discrete_si_gamma(mu_m, sd_m, None)?;
            compute_total_infectiousness_into(
                incidence,
                &w_m,
                &mut lambdas_flat[s_idx * t_len..(s_idx + 1) * t_len],
            )?;
        }
    } else {
        let si_chunk = m.div_ceil(si_workers);
        let mut si_errs: Vec<Result<()>> = Vec::with_capacity(si_workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(si_workers);
            let mut rem = lambdas_flat.as_mut_slice();
            let mut s_start = 0_usize;
            while s_start < m {
                let len = si_chunk.min(m - s_start);
                let (slot, next_rem) = rem.split_at_mut(len * t_len);
                rem = next_rem;
                let params_chunk = &si_params[s_start..s_start + len];
                s_start += len;

                handles.push(scope.spawn(move || -> Result<()> {
                    for (local_i, &(mu_m, sd_m)) in params_chunk.iter().enumerate() {
                        let w_m = discrete_si_gamma(mu_m, sd_m, None)?;
                        compute_total_infectiousness_into(
                            incidence,
                            &w_m,
                            &mut slot[local_i * t_len..(local_i + 1) * t_len],
                        )?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => si_errs.push(res),
                    Err(_) => si_errs.push(Err(EpidemicError::ConvergenceFailure {
                        algorithm: "epiestim::estimate_rt_uncertain_si_parallel SI worker panicked",
                        iterations: 0,
                        residual: f64::NAN,
                    })),
                }
            }
        });
        for res in si_errs {
            res?;
        }
    }

    let n_windows = t_len - window_size;
    let inv_m = 1.0 / (m as f64);
    let zero_pt = RtEstimatePoint {
        t_start: 0,
        t_end: 0,
        window_incidence: 0.0,
        window_infectiousness: 0.0,
        posterior_shape: 0.0,
        posterior_rate: 0.0,
        mean: 0.0,
        sd: 0.0,
        mode: 0.0,
        cv: 0.0,
        q025: 0.0,
        q05: 0.0,
        q25: 0.0,
        median: 0.0,
        q75: 0.0,
        q95: 0.0,
        q975: 0.0,
        prob_gt_one: 0.0,
        low_incidence_warning: false,
    };
    let mut estimates = vec![zero_pt; n_windows];

    let workers = if num_threads == 0 {
        if n_windows >= 16 {
            hw
        } else {
            1
        }
    } else {
        num_threads
    }
    .min(n_windows)
    .max(1);

    let chunk = n_windows.div_ceil(workers);
    let lam_ref = &lambdas_flat;
    let mut errs: Vec<Result<()>> = Vec::with_capacity(workers);

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut rem = estimates.as_mut_slice();
        let mut w_start = 0_usize;
        while w_start < n_windows {
            let len = chunk.min(n_windows - w_start);
            let (slot, next_rem) = rem.split_at_mut(len);
            rem = next_rem;
            let ws = w_start;
            w_start += len;

            handles.push(scope.spawn(move || -> Result<()> {
                let mut b_posts = vec![0.0_f64; m];
                let mut means = vec![0.0_f64; m];
                let mut vars = vec![0.0_f64; m];
                let mut between_terms = vec![0.0_f64; m];

                for (offset, out_pt) in slot.iter_mut().enumerate() {
                    let t_start = ws + offset + 1;
                    let t_end = t_start + window_size - 1;
                    let win_inc = neumaier_sum(&incidence[t_start..=t_end]);
                    let a_post = prior.shape + win_inc;

                    let mut win_inf_avg = 0.0_f64;
                    let mut prob_gt_one_sum = 0.0_f64;
                    for idx in 0..m {
                        let lam_row = &lam_ref[idx * t_len..(idx + 1) * t_len];
                        let win_inf = neumaier_sum(&lam_row[t_start..=t_end]);
                        win_inf_avg += win_inf;
                        let b_m = prior.rate + win_inf;
                        b_posts[idx] = b_m;
                        means[idx] = a_post / b_m;
                        vars[idx] = a_post / (b_m * b_m);
                        prob_gt_one_sum += gamma_sf(1.0, a_post, b_m)?;
                    }
                    win_inf_avg *= inv_m;

                    let mean_mix = neumaier_sum(&means) * inv_m;
                    let within_var = neumaier_sum(&vars) * inv_m;
                    for idx in 0..m {
                        let d = means[idx] - mean_mix;
                        between_terms[idx] = d * d;
                    }
                    let between_var = neumaier_sum(&between_terms) * inv_m;
                    let sd_mix = (within_var + between_var).sqrt();
                    let cv_mix = if mean_mix > 0.0 {
                        sd_mix / mean_mix
                    } else {
                        f64::INFINITY
                    };
                    let eff_rate = a_post / mean_mix;
                    let mode_eff = (a_post - 1.0).max(0.0) / eff_rate;

                    let q025 = gamma_mixture_quantile(0.025, a_post, &b_posts)?;
                    let q05 = gamma_mixture_quantile(0.05, a_post, &b_posts)?;
                    let q25 = gamma_mixture_quantile(0.25, a_post, &b_posts)?;
                    let median = gamma_mixture_quantile(0.50, a_post, &b_posts)?;
                    let q75 = gamma_mixture_quantile(0.75, a_post, &b_posts)?;
                    let q95 = gamma_mixture_quantile(0.95, a_post, &b_posts)?;
                    let q975 = gamma_mixture_quantile(0.975, a_post, &b_posts)?;
                    let prob_gt_one = prob_gt_one_sum * inv_m;
                    let low_incidence_warning = cv_mix > max_cv_warning || win_inf_avg <= 0.0;

                    *out_pt = RtEstimatePoint {
                        t_start,
                        t_end,
                        window_incidence: win_inc,
                        window_infectiousness: win_inf_avg,
                        posterior_shape: a_post,
                        posterior_rate: eff_rate,
                        mean: mean_mix,
                        sd: sd_mix,
                        mode: mode_eff,
                        cv: cv_mix,
                        q025,
                        q05,
                        q25,
                        median,
                        q75,
                        q95,
                        q975,
                        prob_gt_one,
                        low_incidence_warning,
                    };
                }
                Ok(())
            }));
        }

        for h in handles {
            match h.join() {
                Ok(res) => errs.push(res),
                Err(_) => errs.push(Err(EpidemicError::ConvergenceFailure {
                    algorithm: "epiestim::estimate_rt_uncertain_si_parallel worker panicked",
                    iterations: 0,
                    residual: f64::NAN,
                })),
            }
        }
    });

    for res in errs {
        res?;
    }

    Ok(estimates)
}

/// Estimates $R_t$ marginalizing over serial interval uncertainty (`EpiEstim` `method = "uncertain_si"`)
/// via exact Gamma-mixture moments and deterministic mixture-CDF inversion.
pub fn estimate_rt_uncertain_si(
    incidence: &[f64],
    spec: &UncertainSiSpec,
    prior: &GammaPrior,
    window_size: usize,
    max_cv_warning: f64,
) -> Result<Vec<RtEstimatePoint>> {
    estimate_rt_uncertain_si_parallel(incidence, spec, prior, window_size, max_cv_warning, 0)
}

/// Frequentist / Quasi-Poisson Maximum Likelihood (QMLE) renewal $R_t$ inference with
/// analytic Fisher, Huber-White HC1 sandwich, cluster-robust, and bootstrap standard errors,
/// exact $t/z$ hypothesis tests ($H_0: R = 1$), and overdispersion diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct RenewalQmleResult {
    /// Inclusive window start index $t_1 \ge 1$.
    pub t_start: usize,
    /// Inclusive window end index $t_2$.
    pub t_end: usize,
    /// Number of daily observations $N = t_2 - t_1 + 1$.
    pub n_obs: usize,
    /// Point estimate $\hat{R} = \sum I_t / \sum \Lambda_t$.
    pub r_hat: f64,
    /// Exact Poisson Fisher-information analytic standard error $\sqrt{\sum I_t} / \sum \Lambda_t$.
    pub se_analytic: f64,
    /// Quasi-Poisson overdispersion-scaled standard error $\sqrt{\hat{\phi}} \cdot \mathrm{SE}_{\mathrm{analytic}}$.
    pub se_quasi_poisson: f64,
    /// Huber-White HC1 heteroskedasticity-robust sandwich standard error ($\frac{N}{N-1}$ small-sample correction).
    pub se_sandwich_hc1: f64,
    /// Cluster-robust sandwich standard error ($\frac{G}{G-1}$ finite-cluster correction), when `cluster_ids` supplied.
    pub se_cluster: Option<f64>,
    /// Number of distinct clusters $G$, when `cluster_ids` supplied.
    pub n_clusters: Option<usize>,
    /// Nonparametric pairs (or cluster) bootstrap standard error (`DOF = B - 1`).
    pub se_bootstrap: Option<f64>,
    /// Nonparametric bootstrap 95% confidence interval `(q025, q975)`.
    pub bootstrap_ci95: Option<(f64, f64)>,
    /// Analytic Wald $z$-statistic for $H_0: R = 1$.
    pub z_stat_analytic: f64,
    /// Two-sided normal p-value for $H_0: R = 1$ using `se_analytic`.
    pub p_value_analytic: f64,
    /// Robust sandwich $t$-statistic for $H_0: R = 1$ (`df = N - 1`).
    pub t_stat_sandwich: f64,
    /// Two-sided Student-$t$ (`df = N - 1`) p-value for $H_0: R = 1$ using `se_sandwich_hc1`.
    pub p_value_sandwich: f64,
    /// Cluster-robust $t$-statistic and Student-$t$ (`df = G - 1`) p-value for $H_0: R = 1$.
    pub p_value_cluster: Option<f64>,
    /// Pearson goodness-of-fit $\chi^2 = \sum (I_t - \hat{R}\Lambda_t)^2 / (\hat{R}\Lambda_t)$.
    pub pearson_chi2: f64,
    /// Estimated dispersion parameter $\hat{\phi} = \chi^2 / (N_{\mathrm{pos}} - 1)$ (`1.0` under equidispersed Poisson).
    pub dispersion_phi: f64,
    /// Upper-tail $\chi^2$ p-value testing Poisson equidispersion against superspreading overdispersion.
    pub overdispersion_p_value: f64,
    /// Residual Poisson deviance $D = 2 \sum [I_t \ln(I_t / \hat{\mu}_t) - (I_t - \hat{\mu}_t)]$.
    pub poisson_deviance: f64,
}

/// Estimates renewal reproduction number $\hat{R}$ over `window = (t_start, t_end)` via Poisson QMLE
/// with analytic, HC1 sandwich, optional cluster-robust, and optional multi-core bootstrap inference
/// (`num_threads == 0` uses `available_parallelism`).
pub fn estimate_renewal_qmle_parallel(
    incidence: &[f64],
    si_weights: &[f64],
    window: (usize, usize),
    cluster_ids: Option<&[usize]>,
    num_bootstrap: usize,
    seed: u64,
    num_threads: usize,
) -> Result<RenewalQmleResult> {
    let lambda = compute_total_infectiousness(incidence, si_weights)?;
    let (t_start, t_end) = window;
    if t_start == 0 || t_end < t_start + 1 || t_end >= incidence.len() {
        return Err(EpidemicError::InvalidTimeSpan {
            t0: t_start as f64,
            t1: t_end as f64,
        });
    }
    let n_obs = t_end - t_start + 1;
    if let Some(cids) = cluster_ids {
        if cids.len() != n_obs {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("cluster_ids len == {n_obs}"),
                actual: format!("len == {}", cids.len()),
            });
        }
    }

    let inc_slice = &incidence[t_start..=t_end];
    let lam_slice = &lambda[t_start..=t_end];
    let sum_i = neumaier_sum(inc_slice);
    let sum_lam = neumaier_sum(lam_slice);
    if sum_lam <= 0.0 || !sum_lam.is_finite() {
        return Err(EpidemicError::InvalidParameter {
            name: "window_infectiousness",
            value: sum_lam,
            reason: "QMLE renewal estimation requires positive total infectiousness in window",
        });
    }

    let r_hat = sum_i / sum_lam;
    let se_analytic = sum_i.sqrt() / sum_lam;

    let neumaier_acc = |sum: &mut f64, comp: &mut f64, x: f64| {
        let t = *sum + x;
        if sum.abs() >= x.abs() {
            *comp += (*sum - t) + x;
        } else {
            *comp += (x - t) + *sum;
        }
        *sum = t;
    };

    let mut meat_s = 0.0_f64;
    let mut meat_c = 0.0_f64;
    let mut pearson_s = 0.0_f64;
    let mut pearson_c = 0.0_f64;
    let mut dev_s = 0.0_f64;
    let mut dev_c = 0.0_f64;
    let mut n_pos = 0_usize;

    for k in 0..n_obs {
        let y_k = inc_slice[k];
        let mu_k = r_hat * lam_slice[k];
        let u_k = y_k - mu_k;
        let u2 = u_k * u_k;
        neumaier_acc(&mut meat_s, &mut meat_c, u2);
        if mu_k > 0.0 {
            n_pos += 1;
            neumaier_acc(&mut pearson_s, &mut pearson_c, u2 / mu_k);
            let dev_k = if y_k > 0.0 {
                2.0 * (y_k * (y_k / mu_k).ln() - (y_k - mu_k))
            } else {
                2.0 * mu_k
            };
            neumaier_acc(&mut dev_s, &mut dev_c, dev_k.max(0.0));
        }
    }

    let meat_hc = meat_s + meat_c;
    let dof_hc = (n_obs as f64) / ((n_obs - 1) as f64);
    let se_sandwich_hc1 = (dof_hc * meat_hc).sqrt() / sum_lam;

    let pearson_chi2 = pearson_s + pearson_c;
    let (dispersion_phi, overdispersion_p_value) = if n_pos >= 2 {
        let df = (n_pos - 1) as f64;
        (pearson_chi2 / df, chi2_sf(pearson_chi2, df)?)
    } else {
        (1.0, 1.0)
    };
    let se_quasi_poisson = dispersion_phi.max(0.0).sqrt() * se_analytic;
    let poisson_deviance = dev_s + dev_c;

    // Cluster-robust sandwich SE with exact G / (G - 1) small-sample correction.
    let (se_cluster, n_clusters, p_value_cluster) = if let Some(cids) = cluster_ids {
        let mut unique_ids: Vec<usize> = cids.to_vec();
        unique_ids.sort_unstable();
        unique_ids.dedup();
        let g = unique_ids.len();
        if g < 2 {
            return Err(EpidemicError::InvalidParameter {
                name: "cluster_ids",
                value: g as f64,
                reason: "cluster-robust SE requires at least 2 distinct clusters",
            });
        }
        let mut cluster_sums = vec![0.0_f64; g];
        for (obs_idx, &cid) in cids.iter().enumerate() {
            if let Ok(pos) = unique_ids.binary_search(&cid) {
                let u_k = inc_slice[obs_idx] - r_hat * lam_slice[obs_idx];
                cluster_sums[pos] += u_k;
            }
        }
        let mut csq_s = 0.0_f64;
        let mut csq_c = 0.0_f64;
        for &s in &cluster_sums {
            neumaier_acc(&mut csq_s, &mut csq_c, s * s);
        }
        let g_f = g as f64;
        let se_c = ((g_f / (g_f - 1.0)) * (csq_s + csq_c)).sqrt() / sum_lam;
        let p_c = if se_c > 0.0 {
            let t_c = ((r_hat - 1.0) / se_c).abs();
            (2.0 * student_t_sf(t_c, g_f - 1.0)?).clamp(0.0, 1.0)
        } else {
            if (r_hat - 1.0).abs() == 0.0 {
                1.0
            } else {
                0.0
            }
        };
        (Some(se_c), Some(g), Some(p_c))
    } else {
        (None, None, None)
    };

    // Optional nonparametric pairs (or block-cluster) bootstrap with flat contiguous buffers
    // and deterministic multi-core `std::thread::scope` stream seeding.
    let (se_bootstrap, bootstrap_ci95) = if num_bootstrap >= 2 {
        let mut raw_draws = vec![f64::NAN; num_bootstrap];
        let hw = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let workers = if num_threads == 0 {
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
        let chunk = num_bootstrap.div_ceil(workers);

        if let Some(cids) = cluster_ids {
            let mut unique_ids: Vec<usize> = cids.to_vec();
            unique_ids.sort_unstable();
            unique_ids.dedup();
            let g = unique_ids.len();
            // Precompute per-cluster (sum_inc, sum_lam) in flat contiguous vectors (O(G) per draw, zero Vec<Vec>).
            let mut c_inc_sums = vec![0.0_f64; g];
            let mut c_lam_sums = vec![0.0_f64; g];
            for (obs_idx, &cid) in cids.iter().enumerate() {
                if let Ok(pos) = unique_ids.binary_search(&cid) {
                    c_inc_sums[pos] += inc_slice[obs_idx];
                    c_lam_sums[pos] += lam_slice[obs_idx];
                }
            }
            let c_inc_ref = &c_inc_sums;
            let c_lam_ref = &c_lam_sums;

            std::thread::scope(|scope| {
                let mut rem = raw_draws.as_mut_slice();
                let mut b_start = 0_usize;
                while b_start < num_bootstrap {
                    let len = chunk.min(num_bootstrap - b_start);
                    let (slot, next_rem) = rem.split_at_mut(len);
                    rem = next_rem;
                    let bs = b_start;
                    b_start += len;

                    scope.spawn(move || {
                        for (offset, out) in slot.iter_mut().enumerate() {
                            let mut rng =
                                Xoshiro256PlusPlus::from_stream(seed, (bs + offset) as u64);
                            let mut bi_sum = 0.0_f64;
                            let mut bl_sum = 0.0_f64;
                            for _ in 0..g {
                                let c_pick = rng.next_usize(g).unwrap_or(0);
                                bi_sum += c_inc_ref[c_pick];
                                bl_sum += c_lam_ref[c_pick];
                            }
                            if bl_sum > 0.0 {
                                *out = bi_sum / bl_sum;
                            }
                        }
                    });
                }
            });
        } else {
            std::thread::scope(|scope| {
                let mut rem = raw_draws.as_mut_slice();
                let mut b_start = 0_usize;
                while b_start < num_bootstrap {
                    let len = chunk.min(num_bootstrap - b_start);
                    let (slot, next_rem) = rem.split_at_mut(len);
                    rem = next_rem;
                    let bs = b_start;
                    b_start += len;

                    scope.spawn(move || {
                        for (offset, out) in slot.iter_mut().enumerate() {
                            let mut rng =
                                Xoshiro256PlusPlus::from_stream(seed, (bs + offset) as u64);
                            let mut bi_sum = 0.0_f64;
                            let mut bl_sum = 0.0_f64;
                            for _ in 0..n_obs {
                                let pick = rng.next_usize(n_obs).unwrap_or(0);
                                bi_sum += inc_slice[pick];
                                bl_sum += lam_slice[pick];
                            }
                            if bl_sum > 0.0 {
                                *out = bi_sum / bl_sum;
                            }
                        }
                    });
                }
            });
        }

        let mut b_stats = WelfordStats::new();
        let mut b_draws = Vec::with_capacity(num_bootstrap);
        for &val in &raw_draws {
            if val.is_finite() {
                b_stats.push(val)?;
                b_draws.push(val);
            }
        }

        if b_draws.len() >= 2 {
            b_draws.sort_by(f64::total_cmp);
            let ci = (
                quantile_sorted(&b_draws, 0.025)?,
                quantile_sorted(&b_draws, 0.975)?,
            );
            (b_stats.sample_std(), Some(ci))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let (z_stat_analytic, p_value_analytic) = if se_analytic > 0.0 {
        let z = (r_hat - 1.0) / se_analytic;
        (z, (2.0 * normal_sf(z.abs())?).clamp(0.0, 1.0))
    } else {
        (0.0, if (r_hat - 1.0).abs() == 0.0 { 1.0 } else { 0.0 })
    };

    let (t_stat_sandwich, p_value_sandwich) = if se_sandwich_hc1 > 0.0 {
        let t = (r_hat - 1.0) / se_sandwich_hc1;
        let p = (2.0 * student_t_sf(t.abs(), (n_obs - 1) as f64)?).clamp(0.0, 1.0);
        (t, p)
    } else {
        (0.0, if (r_hat - 1.0).abs() == 0.0 { 1.0 } else { 0.0 })
    };

    Ok(RenewalQmleResult {
        t_start,
        t_end,
        n_obs,
        r_hat,
        se_analytic,
        se_quasi_poisson,
        se_sandwich_hc1,
        se_cluster,
        n_clusters,
        se_bootstrap,
        bootstrap_ci95,
        z_stat_analytic,
        p_value_analytic,
        t_stat_sandwich,
        p_value_sandwich,
        p_value_cluster,
        pearson_chi2,
        dispersion_phi,
        overdispersion_p_value,
        poisson_deviance,
    })
}

/// Estimates renewal reproduction number $\hat{R}$ over `window = (t_start, t_end)` via Poisson QMLE
/// with analytic, HC1 sandwich, optional cluster-robust, and optional bootstrap inference.
pub fn estimate_renewal_qmle(
    incidence: &[f64],
    si_weights: &[f64],
    window: (usize, usize),
    cluster_ids: Option<&[usize]>,
    num_bootstrap: usize,
    seed: u64,
) -> Result<RenewalQmleResult> {
    estimate_renewal_qmle_parallel(
        incidence,
        si_weights,
        window,
        cluster_ids,
        num_bootstrap,
        seed,
        0,
    )
}

/// Hypothesis test results comparing reproduction numbers across two epidemic regimes
/// ($H_0: R_{\mathrm{pre}} = R_{\mathrm{post}}$, e.g. pre- vs post-NPI or vaccine rollout).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtRegimeChangeTest {
    /// Pre-intervention QMLE reproduction number $\hat{R}_{\mathrm{pre}}$.
    pub r_pre: f64,
    /// Post-intervention QMLE reproduction number $\hat{R}_{\mathrm{post}}$.
    pub r_post: f64,
    /// Estimated difference $\Delta \hat{R} = \hat{R}_{\mathrm{post}} - \hat{R}_{\mathrm{pre}}$.
    pub delta_r: f64,
    /// Relative transmission ratio $\hat{R}_{\mathrm{post}} / \hat{R}_{\mathrm{pre}}$.
    pub ratio_r: f64,
    /// Robust HC1 sandwich standard error of $\Delta \hat{R}$.
    pub se_delta_sandwich: f64,
    /// Robust sandwich Wald $z$-statistic $\Delta \hat{R} / \mathrm{SE}_{\mathrm{sandwich}}$.
    pub wald_z_sandwich: f64,
    /// Two-sided robust sandwich Wald p-value.
    pub p_value_wald_sandwich: f64,
    /// Exact Poisson likelihood-ratio statistic ($\chi^2_1$ under $H_0$).
    pub lr_chi2_stat: f64,
    /// Exact Poisson likelihood-ratio p-value.
    pub p_value_lrt: f64,
    /// Exact Monte Carlo permutation two-sided p-value (Phipson-Smyth finite-sample unbiased).
    pub p_value_permutation: f64,
}

/// Tests for a structural shift in instantaneous reproduction number $R_t$ between two
/// disjoint windows `pre_window` and `post_window` using Poisson LRT, HC1 sandwich Wald,
/// and exact multi-core Monte Carlo permutation inference (`num_threads == 0` uses all cores).
pub fn test_rt_regime_change_parallel(
    incidence: &[f64],
    si_weights: &[f64],
    pre_window: (usize, usize),
    post_window: (usize, usize),
    num_permutations: usize,
    seed: u64,
    num_threads: usize,
) -> Result<RtRegimeChangeTest> {
    if pre_window.1 >= post_window.0 && post_window.1 >= pre_window.0 {
        return Err(EpidemicError::InvalidTimeSpan {
            t0: pre_window.1 as f64,
            t1: post_window.0 as f64,
        });
    }
    if num_permutations == 0 {
        return Err(EpidemicError::InvalidParameter {
            name: "num_permutations",
            value: 0.0,
            reason: "num_permutations must be >= 1",
        });
    }

    let pre = estimate_renewal_qmle(incidence, si_weights, pre_window, None, 0, seed)?;
    let post = estimate_renewal_qmle(incidence, si_weights, post_window, None, 0, seed)?;
    let lambda = compute_total_infectiousness(incidence, si_weights)?;

    let i_pre = neumaier_sum(&incidence[pre_window.0..=pre_window.1]);
    let l_pre = neumaier_sum(&lambda[pre_window.0..=pre_window.1]);
    let i_post = neumaier_sum(&incidence[post_window.0..=post_window.1]);
    let l_post = neumaier_sum(&lambda[post_window.0..=post_window.1]);

    let r_pool = (i_pre + i_post) / (l_pre + l_post);
    let delta_r = post.r_hat - pre.r_hat;
    let ratio_r = if pre.r_hat > 0.0 {
        post.r_hat / pre.r_hat
    } else {
        f64::INFINITY
    };

    let se_delta_sandwich = (pre.se_sandwich_hc1.powi(2) + post.se_sandwich_hc1.powi(2)).sqrt();
    let (wald_z_sandwich, p_value_wald_sandwich) = if se_delta_sandwich > 0.0 {
        let z = delta_r / se_delta_sandwich;
        (z, (2.0 * normal_sf(z.abs())?).clamp(0.0, 1.0))
    } else {
        (0.0, if delta_r.abs() == 0.0 { 1.0 } else { 0.0 })
    };

    let mut lr = 0.0_f64;
    if i_pre > 0.0 && r_pool > 0.0 {
        lr += 2.0 * i_pre * (pre.r_hat / r_pool).ln();
    }
    if i_post > 0.0 && r_pool > 0.0 {
        lr += 2.0 * i_post * (post.r_hat / r_pool).ln();
    }
    let lr_chi2_stat = lr.max(0.0);
    let p_value_lrt = chi2_sf(lr_chi2_stat, 1.0)?;

    // Multi-core Monte Carlo permutation test on daily pairs (I_t, Lambda_t) across pooled pre + post.
    let mut base_pairs: Vec<(f64, f64)> = Vec::with_capacity(pre.n_obs + post.n_obs);
    for t in pre_window.0..=pre_window.1 {
        base_pairs.push((incidence[t], lambda[t]));
    }
    for t in post_window.0..=post_window.1 {
        base_pairs.push((incidence[t], lambda[t]));
    }
    let n_pre = pre.n_obs;
    let obs_abs_diff = delta_r.abs();

    let hw = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let workers = if num_threads == 0 {
        if num_permutations >= 128 {
            hw
        } else {
            1
        }
    } else {
        num_threads
    }
    .min(num_permutations)
    .max(1);
    let chunk = num_permutations.div_ceil(workers);
    let base_ref = &base_pairs;
    let mut partial_counts: Vec<(usize, usize)> = vec![(0, 0); workers];

    std::thread::scope(|scope| {
        let mut p_start = 0_usize;
        for out_cnt in partial_counts.iter_mut() {
            if p_start >= num_permutations {
                break;
            }
            let len = chunk.min(num_permutations - p_start);
            let ps = p_start;
            p_start += len;

            scope.spawn(move || {
                let mut pairs_buf = base_ref.clone();
                let mut loc_exceed = 0_usize;
                let mut loc_valid = 0_usize;
                let sum_pairs = |slice: &[(f64, f64)]| -> (f64, f64) {
                    let (chunks, rem) = slice.as_chunks::<4>();
                    let mut y0 = 0.0_f64;
                    let mut y1 = 0.0_f64;
                    let mut l0 = 0.0_f64;
                    let mut l1 = 0.0_f64;
                    for c in chunks {
                        y0 += c[0].0 + c[1].0;
                        y1 += c[2].0 + c[3].0;
                        l0 += c[0].1 + c[1].1;
                        l1 += c[2].1 + c[3].1;
                    }
                    let mut sy = y0 + y1;
                    let mut sl = l0 + l1;
                    for &(yi, li) in rem {
                        sy += yi;
                        sl += li;
                    }
                    (sy, sl)
                };
                for offset in 0..len {
                    pairs_buf.copy_from_slice(base_ref);
                    let mut rng = Xoshiro256PlusPlus::from_stream(seed, (ps + offset) as u64);
                    rng.shuffle(&mut pairs_buf);

                    let (ip1, lp1) = sum_pairs(&pairs_buf[..n_pre]);
                    let (ip2, lp2) = sum_pairs(&pairs_buf[n_pre..]);
                    if lp1 > 0.0 && lp2 > 0.0 {
                        loc_valid += 1;
                        let diff_b = (ip2 / lp2 - ip1 / lp1).abs();
                        if diff_b + 1e-15 >= obs_abs_diff {
                            loc_exceed += 1;
                        }
                    }
                }
                *out_cnt = (loc_exceed, loc_valid);
            });
        }
    });

    let mut exceed = 0_usize;
    let mut valid_perms = 0_usize;
    for (ex, va) in partial_counts {
        exceed += ex;
        valid_perms += va;
    }
    let p_value_permutation = ((exceed + 1) as f64) / ((valid_perms + 1) as f64);

    Ok(RtRegimeChangeTest {
        r_pre: pre.r_hat,
        r_post: post.r_hat,
        delta_r,
        ratio_r,
        se_delta_sandwich,
        wald_z_sandwich,
        p_value_wald_sandwich,
        lr_chi2_stat,
        p_value_lrt,
        p_value_permutation,
    })
}

/// Tests for a structural shift in instantaneous reproduction number $R_t$ between two
/// disjoint windows `pre_window` and `post_window` using Poisson LRT, HC1 sandwich Wald,
/// and exact Monte Carlo permutation inference.
pub fn test_rt_regime_change(
    incidence: &[f64],
    si_weights: &[f64],
    pre_window: (usize, usize),
    post_window: (usize, usize),
    num_permutations: usize,
    seed: u64,
) -> Result<RtRegimeChangeTest> {
    test_rt_regime_change_parallel(
        incidence,
        si_weights,
        pre_window,
        post_window,
        num_permutations,
        seed,
        0,
    )
}

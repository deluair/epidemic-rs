//! Pure-Rust special mathematical functions and statistical distributions at IEEE-754 `f64` precision.
//!
//! Implements Lanczos/Stirling log-gamma, cancellation-free Poisson-Gamma deviance prefixes,
//! regularized lower/upper incomplete gamma ($P(a, x)$, $Q(a, x)$), exact Gamma CDF/survival/quantile
//! functions (supporting exact Cori et al. 2013 EpiEstim credible intervals from tiny to national-scale
//! incidence), error functions, standard normal CDF/probit, chi-squared, regularized incomplete Beta
//! ($I_x(a, b)$), Beta CDF/quantile, Student's $t$ CDF/quantile, Snedecor's $F$ CDF/quantile, and
//! exact Poisson log-PMF/CDF/survival functions.

#![allow(clippy::excessive_precision)]

use std::f64::consts::{FRAC_2_SQRT_PI, PI, SQRT_2};

use crate::error::{EpidemicError, Result};

const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_741_780_329_736_405_62;

/// Godfrey's 9-term Lanczos approximation coefficients ($g = 7$).
const LANCZOS_G: f64 = 7.0;
const LANCZOS_C: [f64; 9] = [
    0.999_999_999_999_809_932_276_847_004_734_78,
    676.520_368_121_885_098_567_009_190_444_019,
    -1_259.139_216_722_402_870_471_560_787_552_83,
    771.323_428_777_653_078_848_652_825_889_4,
    -176.615_029_162_140_599_065_845_513_54,
    12.507_343_278_686_904_814_458_936_853,
    -0.138_571_095_265_720_116_895_547_07,
    9.984_369_578_019_570_859_563e-6,
    1.505_632_735_149_311_558_34e-7,
];

/// Positive 16-point Gauss-Legendre abscissae on `[0, 1]` (symmetric pairs `±x_i`).
const GL16_X: [f64; 8] = [
    0.095_012_509_837_637_440_185,
    0.281_603_550_779_258_913_230,
    0.458_016_777_657_227_386_342,
    0.617_876_244_402_643_748_447,
    0.755_404_408_355_003_033_895,
    0.865_631_202_387_831_743_880,
    0.944_575_023_073_232_576_078,
    0.989_400_934_991_649_932_596,
];

/// Weights for the 16-point Gauss-Legendre rule on `[-1, 1]`.
const GL16_W: [f64; 8] = [
    0.189_450_610_455_068_496_285,
    0.182_603_415_044_923_588_867,
    0.169_156_519_395_002_538_189,
    0.149_595_988_816_576_732_081,
    0.124_628_971_255_533_872_052,
    0.095_158_511_682_492_784_810,
    0.062_253_523_938_647_892_863,
    0.027_152_459_411_754_094_852,
];

/// Exact 8-term Bernoulli asymptotic Stirling remainder
/// $\Delta(a) = \ln\Gamma(a) - [(a - \tfrac{1}{2})\ln a - a + \tfrac{1}{2}\ln(2\pi)]$ for $a \ge 15$.
///
/// At $a \ge 15$, truncation error is $< 2 \times 10^{-21} \ll \varepsilon_{\mathrm{mach}}$.
#[inline]
fn stirling_error_large(a: f64) -> f64 {
    const C1: f64 = 1.0 / 12.0;
    const C2: f64 = -1.0 / 360.0;
    const C3: f64 = 1.0 / 1260.0;
    const C4: f64 = -1.0 / 1680.0;
    const C5: f64 = 1.0 / 1188.0;
    const C6: f64 = -691.0 / 360_360.0;
    const C7: f64 = 1.0 / 156.0;
    const C8: f64 = -3617.0 / 122_400.0;

    let inv_a = 1.0 / a;
    let inv_a2 = inv_a * inv_a;
    let poly = ((((((C8 * inv_a2 + C7) * inv_a2 + C6) * inv_a2 + C5) * inv_a2 + C4) * inv_a2 + C3)
        * inv_a2
        + C2)
        * inv_a2
        + C1;
    poly * inv_a
}

/// Computes $\ln \Gamma(x)$ for $x > 0$ using the 9-term Lanczos approximation ($x < 15$,
/// with Euler reflection for $x < 0.5$) and the 8-term Bernoulli-Stirling series ($x \ge 15$),
/// accurate to $< 2 \times 10^{-15}$ relative error across $(0, \infty)$.
pub fn ln_gamma(x: f64) -> Result<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "x",
            value: x,
            reason: "ln_gamma requires finite x > 0",
        });
    }
    Ok(ln_gamma_unchecked(x))
}

/// Internal unchecked $\ln \Gamma(x)$ for validated finite $x > 0$.
#[inline]
pub(crate) fn ln_gamma_unchecked(x: f64) -> f64 {
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    if x < 0.5 {
        let sin_pi_x = (PI * x).sin();
        return (PI / sin_pi_x).ln() - ln_gamma_unchecked(1.0 - x);
    }
    if x >= 15.0 {
        return (x - 0.5) * x.ln() - x + LN_SQRT_2PI + stirling_error_large(x);
    }
    let z = x - 1.0;
    let mut sum = LANCZOS_C[0];
    for (i, &c) in LANCZOS_C.iter().enumerate().skip(1) {
        sum += c / (z + (i as f64));
    }
    let t = z + LANCZOS_G + 0.5;
    LN_SQRT_2PI + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Cancellation-free evaluation of $-x + a \ln(x) - \ln\Gamma(a)$ for $a > 0, x > 0$.
///
/// Eliminates catastrophic cancellation when $a$ and $x$ are large ($a \in [15, 10^{12}]$)
/// by expressing the log-ratio via Binet's Stirling remainder and the exact Taylor series
/// for the Poisson-Gamma deviance $D(a, x) = (x - a) - a \ln(1 + (x - a)/a)$.
#[inline]
fn gamma_log_prefix(a: f64, x: f64) -> f64 {
    if a < 15.0 {
        return -x + a * x.ln() - ln_gamma_unchecked(a);
    }
    let diff = x - a;
    let u = diff / a;
    let deviance = if u.abs() <= 0.25 {
        // diff - a * ln(1 + u) = diff * u * sum_{k=0}^infty (-u)^k / (k + 2)
        let mut term = 1.0_f64;
        let mut acc = 0.5_f64;
        for k in 1..=36 {
            term *= -u;
            let add = term / ((k + 2) as f64);
            acc += add;
            if add.abs() <= 1e-17 * acc.abs() {
                break;
            }
        }
        diff * u * acc
    } else {
        diff - a * (x / a).ln()
    };
    0.5 * a.ln() - LN_SQRT_2PI - stirling_error_large(a) - deviance
}

/// Cancellation-free log-density of $\mathrm{Gamma}(a, 1)$ at $x > 0$:
/// $(a - 1)\ln(x) - x - \ln\Gamma(a)$.
#[inline]
fn gamma_unit_log_pdf(a: f64, x: f64) -> f64 {
    if a == 1.0 {
        -x
    } else {
        gamma_log_prefix(a, x) - x.ln()
    }
}

/// Computes $\ln(n!)$ via `ln_gamma((n + 1) as f64)`.
pub fn log_factorial(n: u64) -> Result<f64> {
    ln_gamma((n as f64) + 1.0)
}

/// Internal unchecked cancellation-free $\ln B(a, b) = \ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a + b)$.
#[inline]
fn ln_beta_unchecked(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if hi >= 15.0 {
        let ab = hi + lo;
        if lo >= 15.0 {
            (hi - 0.5) * (-lo / ab).ln_1p() + (lo - 0.5) * (lo / ab).ln() - 0.5 * ab.ln()
                + LN_SQRT_2PI
                + stirling_error_large(hi)
                + stirling_error_large(lo)
                - stirling_error_large(ab)
        } else {
            ln_gamma_unchecked(lo) + (hi - 0.5) * (-lo / ab).ln_1p() - lo * ab.ln()
                + lo
                + stirling_error_large(hi)
                - stirling_error_large(ab)
        }
    } else {
        ln_gamma_unchecked(hi) + ln_gamma_unchecked(lo) - ln_gamma_unchecked(hi + lo)
    }
}

/// Computes $\ln B(a, b) = \ln \Gamma(a) + \ln \Gamma(b) - \ln \Gamma(a + b)$ for $a, b > 0$.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "a",
            value: a,
            reason: "ln_beta requires finite a > 0",
        });
    }
    if !b.is_finite() || b <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "b",
            value: b,
            reason: "ln_beta requires finite b > 0",
        });
    }
    Ok(ln_beta_unchecked(a, b))
}

/// Series expansion for $P(a, x)$ when $x < a + 1$.
fn gamma_p_series(a: f64, x: f64) -> Result<f64> {
    const MAX_ITER: usize = 10_000;
    const EPS: f64 = 1e-16;
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    for _ in 0..MAX_ITER {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() <= sum.abs() * EPS {
            let log_val = gamma_log_prefix(a, x) + sum.ln();
            return Ok(log_val.exp().clamp(0.0, 1.0));
        }
    }
    Err(EpidemicError::ConvergenceFailure {
        algorithm: "special::gamma_p_series",
        iterations: MAX_ITER,
        residual: term.abs() / sum.abs().max(f64::MIN_POSITIVE),
    })
}

/// Modified Lentz continued fraction for $Q(a, x)$ when $x \ge a + 1$.
fn gamma_q_cf(a: f64, x: f64) -> Result<f64> {
    const MAX_ITER: usize = 10_000;
    const EPS: f64 = 1e-16;
    const FPMIN: f64 = 1e-300;

    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    let mut last_del = 0.0_f64;

    for i in 1..=MAX_ITER {
        let i_f = i as f64;
        let an = -i_f * (i_f - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        last_del = (del - 1.0).abs();
        if last_del <= EPS {
            let log_val = gamma_log_prefix(a, x) + h.ln();
            return Ok(log_val.exp().clamp(0.0, 1.0));
        }
    }
    Err(EpidemicError::ConvergenceFailure {
        algorithm: "special::gamma_q_cf",
        iterations: MAX_ITER,
        residual: last_del,
    })
}

/// Log-shifted 4-panel 16-point composite Gauss-Legendre quadrature for $P(a, x)$ when
/// $a > 200$ and $0 < x \le a - 1$. Shifting by $\ln f_a(x)$ eliminates both underflow and
/// large-$a$ cancellation across the entire left half-line down to $10^{-308}$.
fn gamma_p_left_large_a(a: f64, x: f64) -> f64 {
    let a1 = a - 1.0;
    let lp_ref = gamma_unit_log_pdf(a, x);
    let slope = ((a1 - x) / x).max(0.0);
    let curv = a1 / (x * x);
    // Cancellation-free Citardauq half-width where f_a(x - delta) / f_a(x) <= exp(-50) < 2e-22.
    let delta = 100.0 / (slope + (slope * slope + 100.0 * curv).sqrt());
    let lo = (x - delta).max(0.0);
    if x <= lo {
        return 0.0;
    }

    const PANELS: usize = 4;
    let panel_w = (x - lo) / (PANELS as f64);
    let mut total = 0.0_f64;
    let mut comp = 0.0_f64;
    for p in 0..PANELS {
        let a_p = lo + (p as f64) * panel_w;
        let b_p = a_p + panel_w;
        let mid = 0.5 * (a_p + b_p);
        let half = 0.5 * (b_p - a_p);
        let mut s = 0.0_f64;
        for i in 0..8 {
            let dx = half * GL16_X[i];
            let t_left = mid - dx;
            let t_right = mid + dx;
            let f_left = if t_left > 0.0 {
                let d_lp = gamma_unit_log_pdf(a, t_left) - lp_ref;
                if d_lp > -745.0 {
                    d_lp.exp()
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let f_right = if t_right > 0.0 {
                let d_lp = gamma_unit_log_pdf(a, t_right) - lp_ref;
                if d_lp > -745.0 {
                    d_lp.exp()
                } else {
                    0.0
                }
            } else {
                0.0
            };
            s += GL16_W[i] * (f_left + f_right);
        }
        let term = half * s;
        let next = total + term;
        if total.abs() >= term.abs() {
            comp += (total - next) + term;
        } else {
            comp += (term - next) + total;
        }
        total = next;
    }
    let integral = total + comp;
    if integral <= 0.0 || !integral.is_finite() {
        return 0.0;
    }
    (lp_ref + integral.ln()).exp().clamp(0.0, 1.0)
}

/// Log-shifted 4-panel 16-point composite Gauss-Legendre quadrature for $Q(a, x)$ when
/// $a > 200$ and $a - 1 < x < a + 6\sqrt{a}$.
fn gamma_q_right_large_a(a: f64, x: f64) -> f64 {
    let sigma = a.sqrt();
    let lp_ref = gamma_unit_log_pdf(a, x);
    let hi = x + 14.0 * sigma;

    const PANELS: usize = 4;
    let panel_w = (hi - x) / (PANELS as f64);
    let mut total = 0.0_f64;
    let mut comp = 0.0_f64;
    for p in 0..PANELS {
        let a_p = x + (p as f64) * panel_w;
        let b_p = a_p + panel_w;
        let mid = 0.5 * (a_p + b_p);
        let half = 0.5 * (b_p - a_p);
        let mut s = 0.0_f64;
        for i in 0..8 {
            let dx = half * GL16_X[i];
            let d_left = gamma_unit_log_pdf(a, mid - dx) - lp_ref;
            let d_right = gamma_unit_log_pdf(a, mid + dx) - lp_ref;
            let f_left = if d_left > -745.0 { d_left.exp() } else { 0.0 };
            let f_right = if d_right > -745.0 { d_right.exp() } else { 0.0 };
            s += GL16_W[i] * (f_left + f_right);
        }
        let term = half * s;
        let next = total + term;
        if total.abs() >= term.abs() {
            comp += (total - next) + term;
        } else {
            comp += (term - next) + total;
        }
        total = next;
    }
    let integral = total + comp;
    if integral <= 0.0 || !integral.is_finite() {
        return 0.0;
    }
    (lp_ref + integral.ln()).exp().clamp(0.0, 1.0)
}

/// Exact Temme (1979) uniform asymptotic polynomial coefficients $c_k(\eta)$ for $k = 0 \dots 5$,
/// verified in exact rational arithmetic (pole cancellation $c'_{k-1}(0) + \gamma_k = 0$),
/// achieving $< 10^{-16}$ error for all $a \ge 200$ and $|\eta| \le 0.35$.
const TEMME_C0: [f64; 15] = [
    -3.333_333_333_333_333_15e-01,
    8.333_333_333_333_332_87e-02,
    -1.481_481_481_481_481_54e-02,
    1.157_407_407_407_407_34e-03,
    3.527_336_860_670_194_24e-04,
    -1.787_551_440_329_217_98e-04,
    3.919_263_178_522_437_67e-05,
    -2.185_448_510_679_991_98e-06,
    -1.854_062_210_715_159_97e-06,
    8.296_711_340_953_086_52e-07,
    -1.766_595_273_682_607_82e-07,
    6.707_853_543_401_498_41e-09,
    1.026_180_978_424_030_86e-08,
    -4.382_036_018_453_352_94e-09,
    9.147_699_582_236_790_21e-10,
];
const TEMME_C1: [f64; 13] = [
    -1.851_851_851_851_851_92e-03,
    -3.472_222_222_222_222_03e-03,
    2.645_502_645_502_645_36e-03,
    -9.902_263_374_485_596_30e-04,
    2.057_613_168_724_279_79e-04,
    -4.018_775_720_164_608_97e-07,
    -1.809_855_033_448_997_67e-05,
    7.649_160_916_081_109_82e-06,
    -1.612_090_089_456_344_65e-06,
    4.647_127_802_807_434_02e-09,
    1.378_633_446_915_720_92e-07,
    -5.752_545_603_517_704_71e-08,
    1.195_162_859_977_814_77e-08,
];
const TEMME_C2: [f64; 11] = [
    4.133_597_883_597_883_37e-03,
    -2.681_327_160_493_827_27e-03,
    7.716_049_382_716_048_95e-04,
    2.009_387_860_082_304_70e-06,
    -1.073_665_322_636_515_99e-04,
    5.292_344_882_912_012_50e-05,
    -1.276_063_518_861_872_84e-05,
    3.423_578_734_096_137_81e-08,
    1.372_195_730_906_293_42e-06,
    -6.298_992_138_380_054_82e-07,
    1.428_061_420_606_424_25e-07,
];
const TEMME_C3: [f64; 9] = [
    6.494_341_563_786_007_73e-04,
    2.294_720_936_213_991_68e-04,
    -4.691_894_943_952_557_02e-04,
    2.677_206_320_628_388_54e-04,
    -7.561_801_671_883_976_62e-05,
    -2.396_505_113_867_296_80e-07,
    1.108_265_411_534_730_25e-05,
    -5.674_952_826_991_596_55e-06,
    1.423_090_073_243_588_33e-06,
];
const TEMME_C4: [f64; 7] = [
    -8.618_882_909_167_117_26e-04,
    7.840_392_217_200_666_15e-04,
    -2.990_724_803_031_901_77e-04,
    -1.463_845_257_884_341_81e-06,
    6.641_498_215_465_121_89e-05,
    -3.968_365_047_179_434_71e-05,
    1.137_572_697_067_841_87e-05,
];
const TEMME_C5: [f64; 4] = [
    -3.367_985_533_663_581_31e-04,
    -6.972_813_758_365_857_11e-05,
    2.772_753_244_959_391_83e-04,
    -1.993_257_051_618_884_69e-04,
];

#[inline(always)]
fn horner_slice(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0_f64;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Evaluates $P(a, x)$ (when `lower == true`) or $Q(a, x)$ (when `lower == false`) via
/// Temme's (1979) uniform asymptotic expansion when $a > 200$ and $|\eta| \le 0.35$.
/// Returns `None` if $|\eta| > 0.35$ (caller falls back to exact series/CF/quadrature).
#[inline]
fn gamma_temme_large_a(a: f64, x: f64, lower: bool) -> Option<f64> {
    let mu = (x - a) / a;
    let half_eta2 = if mu.abs() <= 0.25 {
        let mut term = 1.0_f64;
        let mut acc = 0.5_f64;
        for k in 1..=36 {
            term *= -mu;
            let add = term / ((k + 2) as f64);
            acc += add;
            if add.abs() <= 1e-17 * acc.abs() {
                break;
            }
        }
        (mu * mu * acc).max(0.0)
    } else {
        (mu - (x / a).ln()).max(0.0)
    };
    let eta_abs = (2.0 * half_eta2).sqrt();
    if eta_abs > 0.35 {
        // Extreme tail check: exp(-a * half_eta2) underflows below f64::MIN_POSITIVE.
        if a * half_eta2 > 750.0 {
            return Some(if mu < 0.0 {
                if lower {
                    0.0
                } else {
                    1.0
                }
            } else if lower {
                1.0
            } else {
                0.0
            });
        }
        return None;
    }
    let eta = if mu < 0.0 { -eta_abs } else { eta_abs };
    let inv_a = 1.0 / a;
    let c0 = horner_slice(&TEMME_C0, eta);
    let c1 = horner_slice(&TEMME_C1, eta);
    let c2 = horner_slice(&TEMME_C2, eta);
    let c3 = horner_slice(&TEMME_C3, eta);
    let c4 = horner_slice(&TEMME_C4, eta);
    let c5 = horner_slice(&TEMME_C5, eta);
    let s_val = ((((c5 * inv_a + c4) * inv_a + c3) * inv_a + c2) * inv_a + c1) * inv_a + c0;

    let arg = eta * (0.5 * a).sqrt();
    let r_a = (-a * half_eta2).exp() / (2.0 * PI * a).sqrt() * s_val;
    let val = if lower {
        0.5 * erfc_unchecked(-arg) - r_a
    } else {
        0.5 * erfc_unchecked(arg) + r_a
    };
    Some(val.clamp(0.0, 1.0))
}

/// Regularized lower incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)} \int_0^x t^{a-1} e^{-t}\,dt$.
pub fn gamma_p(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "a",
            value: a,
            reason: "gamma_p requires finite shape a > 0",
        });
    }
    if !x.is_finite() || x < 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "x",
            value: x,
            reason: "gamma_p requires finite x >= 0",
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if a > 200.0 {
        if let Some(val) = gamma_temme_large_a(a, x, true) {
            return Ok(val);
        }
        if x <= a - 1.0 {
            return Ok(gamma_p_left_large_a(a, x));
        }
        if x < a + 6.0 * a.sqrt() {
            return Ok((1.0 - gamma_q_right_large_a(a, x)).clamp(0.0, 1.0));
        }
        return Ok((1.0 - gamma_q_cf(a, x)?).clamp(0.0, 1.0));
    }
    if x < a + 1.0 {
        gamma_p_series(a, x)
    } else {
        Ok((1.0 - gamma_q_cf(a, x)?).clamp(0.0, 1.0))
    }
}

/// Regularized upper incomplete gamma function $Q(a, x) = 1 - P(a, x)$.
pub fn gamma_q(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "a",
            value: a,
            reason: "gamma_q requires finite shape a > 0",
        });
    }
    if !x.is_finite() || x < 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "x",
            value: x,
            reason: "gamma_q requires finite x >= 0",
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    if a > 200.0 {
        if let Some(val) = gamma_temme_large_a(a, x, false) {
            return Ok(val);
        }
        if x <= a - 1.0 {
            return Ok((1.0 - gamma_p_left_large_a(a, x)).clamp(0.0, 1.0));
        }
        if x < a + 6.0 * a.sqrt() {
            return Ok(gamma_q_right_large_a(a, x));
        }
        return gamma_q_cf(a, x);
    }
    if x < a + 1.0 {
        Ok((1.0 - gamma_p_series(a, x)?).clamp(0.0, 1.0))
    } else {
        gamma_q_cf(a, x)
    }
}

/// Cumulative distribution function of $\mathrm{Gamma}(\mathrm{shape}, \mathrm{rate})$ at `x`.
///
/// Returns `0.0` for `x <= 0.0`.
pub fn gamma_cdf(x: f64, shape: f64, rate: f64) -> Result<f64> {
    if !shape.is_finite() || shape <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "shape",
            value: shape,
            reason: "Gamma shape must be finite and > 0",
        });
    }
    if !rate.is_finite() || rate <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "rate",
            value: rate,
            reason: "Gamma rate must be finite and > 0",
        });
    }
    if !x.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::gamma_cdf",
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    gamma_p(shape, rate * x)
}

/// Survival function $P(X > x)$ of $\mathrm{Gamma}(\mathrm{shape}, \mathrm{rate})$.
pub fn gamma_sf(x: f64, shape: f64, rate: f64) -> Result<f64> {
    if !shape.is_finite() || shape <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "shape",
            value: shape,
            reason: "Gamma shape must be finite and > 0",
        });
    }
    if !rate.is_finite() || rate <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "rate",
            value: rate,
            reason: "Gamma rate must be finite and > 0",
        });
    }
    if !x.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::gamma_sf",
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    gamma_q(shape, rate * x)
}

/// Probability density function of $\mathrm{Gamma}(\mathrm{shape}, \mathrm{rate})$ at `x`.
pub fn gamma_pdf(x: f64, shape: f64, rate: f64) -> Result<f64> {
    if !shape.is_finite() || shape <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "shape",
            value: shape,
            reason: "Gamma shape must be finite and > 0",
        });
    }
    if !rate.is_finite() || rate <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "rate",
            value: rate,
            reason: "Gamma rate must be finite and > 0",
        });
    }
    if !x.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::gamma_pdf",
        });
    }
    if x <= 0.0 {
        return Ok(if x == 0.0 && (shape - 1.0).abs() == 0.0 {
            rate
        } else {
            0.0
        });
    }
    let z = rate * x;
    Ok(rate * gamma_unit_log_pdf(shape, z).exp())
}

/// Exact inverse CDF (quantile function) of $\mathrm{Gamma}(\mathrm{shape}, \mathrm{rate})$
/// at probability `p` in `[0, 1)`, computed via scale-aware Wilson-Hilferty / power-law
/// initialization and bracketed Halley-Newton-bisection refinement to `< 1e-13` relative accuracy.
pub fn gamma_quantile(p: f64, shape: f64, rate: f64) -> Result<f64> {
    if !p.is_finite() || !(0.0..1.0).contains(&p) {
        return Err(EpidemicError::InvalidParameter {
            name: "p",
            value: p,
            reason: "gamma_quantile requires finite p in [0, 1)",
        });
    }
    if !shape.is_finite() || shape <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "shape",
            value: shape,
            reason: "Gamma shape must be finite and > 0",
        });
    }
    if !rate.is_finite() || rate <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "rate",
            value: rate,
            reason: "Gamma rate must be finite and > 0",
        });
    }
    if p == 0.0 {
        return Ok(0.0);
    }

    let a = shape;
    let q_target = 1.0 - p;
    if a == 1.0 {
        return Ok(-(-p).ln_1p() / rate);
    }

    let use_upper = p > 0.5;
    let eval_diff = |z: f64| -> Result<f64> {
        if use_upper {
            Ok(q_target - gamma_q(a, z)?)
        } else {
            Ok(gamma_p(a, z)? - p)
        }
    };

    // Initial approximation z0 for Gamma(a, 1).
    let z_norm = normal_quantile(p)?;
    let mut z0 = if a > 1.0 {
        let inv_9a = 1.0 / (9.0 * a);
        let t = 1.0 - inv_9a + z_norm * inv_9a.sqrt();
        if t > 0.05 {
            a * t * t * t
        } else {
            let lga = ln_gamma_unchecked(a);
            ((p.ln() + a.ln() + lga) / a).exp().max(1e-300)
        }
    } else if p < 0.8 {
        let lga = ln_gamma_unchecked(a);
        ((p.ln() + a.ln() + lga) / a).exp().max(1e-300)
    } else {
        let t = -q_target.ln();
        (t + a * (t + 1.0).ln()).max(1e-12)
    };
    if !z0.is_finite() || z0 <= 0.0 {
        z0 = a.max(1e-6);
    }

    let p_scale = p.min(q_target);
    let f0 = eval_diff(z0)?;
    if f0.abs() <= 1e-15 * p_scale {
        return Ok(z0 / rate);
    }

    // Fast Halley polish directly from Wilson-Hilferty z0 for a >= 10: typically converges
    // to < 1e-15 in 2 evaluations without needing the full outward bracket scan.
    let mut lo = 0.0_f64;
    let mut hi = f64::INFINITY;
    let mut z_start = None;
    if a >= 10.0 {
        let mut z_cur = z0;
        let mut f_cur = f0;
        for _ in 0..3 {
            let pdf_cur = gamma_unit_log_pdf(a, z_cur).exp();
            if !(pdf_cur > 1e-300 && pdf_cur.is_finite()) {
                break;
            }
            let r = f_cur / pdf_cur;
            let h_corr = 0.5 * r * ((a - 1.0) / z_cur - 1.0);
            let step = if h_corr.abs() <= 0.5 {
                r / (1.0 - h_corr)
            } else {
                r
            };
            let z_next = z_cur - step;
            if !z_next.is_finite() || z_next <= 0.0 {
                break;
            }
            let f_next = eval_diff(z_next)?;
            if f_next.abs() <= 1e-15 * p_scale
                || (f_next.abs() <= 1e-12 * p_scale
                    && (z_next - z_cur).abs() <= 1e-14 * z_next.abs().max(1e-300))
            {
                return Ok(z_next / rate);
            }
            if (f_cur < 0.0) != (f_next < 0.0) {
                if f_cur < 0.0 {
                    lo = z_cur;
                    hi = z_next;
                } else {
                    lo = z_next;
                    hi = z_cur;
                }
                z_start = Some(0.5 * (lo + hi));
                break;
            }
            z_cur = z_next;
            f_cur = f_next;
        }
    }

    // Scale-aware bracket search stepping in units of sigma = sqrt(a) around z0 (fallback).
    let mut z = if let Some(zs) = z_start {
        zs
    } else {
        let sigma_step = if a >= 1.0 {
            (0.25 * a.sqrt()).max(1e-6)
        } else {
            (0.25 * z0).max(1e-12)
        };

        if f0 < 0.0 {
            lo = z0;
            let mut step = sigma_step;
            for _ in 0..200 {
                let cand = lo + step;
                if eval_diff(cand)? >= 0.0 {
                    hi = cand;
                    break;
                }
                lo = cand;
                step *= 2.0;
            }
            if !hi.is_finite() {
                return Err(EpidemicError::ConvergenceFailure {
                    algorithm: "special::gamma_quantile (upper bracket)",
                    iterations: 200,
                    residual: f0.abs(),
                });
            }
        } else {
            hi = z0;
            let mut step = sigma_step;
            for _ in 0..200 {
                let cand = if hi > 2.0 * step {
                    hi - step
                } else {
                    0.25 * hi
                };
                if cand <= 0.0 {
                    lo = 0.0;
                    break;
                }
                if eval_diff(cand)? <= 0.0 {
                    lo = cand;
                    break;
                }
                hi = cand;
                step *= 2.0;
            }
        }

        // Start inside (lo, hi) using a damped Newton step from z0 if valid, else midpoint.
        let pdf0 = gamma_unit_log_pdf(a, z0).exp();
        if pdf0 > 1e-300 && pdf0.is_finite() {
            let cand = z0 - f0 / pdf0;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        }
    };

    let mut prev_err_abs = f64::INFINITY;
    for _ in 0..120 {
        let err = eval_diff(z)?;
        let err_abs = err.abs();
        if err_abs <= 1e-15 * p_scale {
            break;
        }
        if err < 0.0 {
            lo = z;
        } else {
            hi = z;
        }

        let rel_bracket = (hi - lo) / z.abs().max(1e-300);
        if rel_bracket <= 1e-14 {
            z = 0.5 * (lo + hi);
            break;
        }

        let pdf = gamma_unit_log_pdf(a, z).exp();
        let allow_newton = err_abs <= 0.5 * prev_err_abs || err_abs <= 1e-12 * p_scale;
        let next_z = if pdf > 1e-300 && pdf.is_finite() && allow_newton {
            let r = err / pdf;
            let h_corr = 0.5 * r * ((a - 1.0) / z - 1.0);
            let step = if h_corr.abs() <= 0.5 {
                r / (1.0 - h_corr)
            } else {
                r
            };
            let cand = z - step;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };

        prev_err_abs = err_abs;
        let rel_step = (next_z - z).abs() / next_z.abs().max(1e-300);
        z = next_z;
        if err_abs <= 1e-12 * p_scale && rel_step <= 1e-14 {
            break;
        }
    }

    Ok(z / rate)
}

/// Complementary error function $\mathrm{erfc}(x) = \frac{2}{\sqrt{\pi}} \int_x^\infty e^{-t^2}\,dt$
/// using Cody's (1969) rational Chebyshev approximation to IEEE-754 double precision.
pub fn erfc(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::erfc",
        });
    }
    Ok(erfc_unchecked(x))
}

/// Error function $\mathrm{erf}(x) = 1 - \mathrm{erfc}(x)$.
pub fn erf(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::erf",
        });
    }
    Ok(1.0 - erfc_unchecked(x))
}

/// Cody (1969) rational Chebyshev evaluation of $\mathrm{erfc}(x)$ accurate to $< 10^{-15}$.
#[inline]
pub(crate) fn erfc_unchecked(x: f64) -> f64 {
    let ax = x.abs();

    if ax < 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_60e00,
            1.138_641_541_510_501_56e02,
            3.774_852_376_853_020_21e02,
            3.209_377_589_138_469_47e03,
            1.857_777_061_846_031_53e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_09e01,
            2.440_246_379_344_441_73e02,
            1.282_616_526_077_372_28e03,
            2.844_236_833_439_170_62e03,
        ];
        let ysq = x * x;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_x = x * (xnum + A[3]) / (xden + B[3]);
        return 1.0 - erf_x;
    }

    if ax <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_700_89e-1,
            8.883_149_794_388_375_94e00,
            6.611_919_063_714_162_95e01,
            2.986_351_381_974_001_31e02,
            8.819_522_212_417_690_90e02,
            1.712_047_612_634_070_58e03,
            2.051_078_377_826_071_47e03,
            1.230_339_354_797_997_25e03,
            2.153_115_354_744_038_46e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_47e01,
            1.176_939_508_913_124_99e02,
            5.371_811_018_620_098_58e02,
            1.621_389_574_566_690_19e03,
            3.290_799_235_733_459_63e03,
            4.362_619_090_143_247_16e03,
            3.439_367_674_143_721_64e03,
            1.230_339_354_803_749_42e03,
        ];
        let mut xnum = C[8] * ax;
        let mut xden = ax;
        for i in 0..7 {
            xnum = (xnum + C[i]) * ax;
            xden = (xden + D[i]) * ax;
        }
        let res = (xnum + C[7]) / (xden + D[7]);
        let xsq = (ax * 16.0).trunc() / 16.0;
        let del = (ax - xsq) * (ax + xsq);
        let erfc_pos = (-xsq * xsq).exp() * (-del).exp() * res;
        return if x < 0.0 { 2.0 - erfc_pos } else { erfc_pos };
    }

    if ax >= 27.3 {
        return if x < 0.0 { 2.0 } else { 0.0 };
    }

    const P: [f64; 6] = [
        3.053_266_349_612_323_44e-1,
        3.603_448_999_498_044_39e-1,
        1.257_817_261_112_292_46e-1,
        1.608_378_514_874_227_66e-2,
        6.587_491_615_298_378_03e-4,
        1.631_538_713_730_209_78e-2,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822_42e00,
        1.872_952_849_923_460_47e00,
        5.279_051_029_514_284_12e-1,
        6.051_834_131_244_131_91e-2,
        2.335_204_976_268_691_85e-3,
    ];
    let ysq = 1.0 / (ax * ax);
    let mut xnum = P[5] * ysq;
    let mut xden = ysq;
    for i in 0..4 {
        xnum = (xnum + P[i]) * ysq;
        xden = (xden + Q[i]) * ysq;
    }
    let res = ysq * (xnum + P[4]) / (xden + Q[4]);
    let res = (0.5 * FRAC_2_SQRT_PI - res) / ax;
    let xsq = (ax * 16.0).trunc() / 16.0;
    let del = (ax - xsq) * (ax + xsq);
    let erfc_pos = (-xsq * xsq).exp() * (-del).exp() * res;
    if x < 0.0 {
        2.0 - erfc_pos
    } else {
        erfc_pos
    }
}

/// Standard normal cumulative distribution function $\Phi(x)$.
pub fn normal_cdf(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::normal_cdf",
        });
    }
    Ok(0.5 * erfc_unchecked(-x / SQRT_2))
}

/// Standard normal survival function $1 - \Phi(x) = \Phi(-x)$.
pub fn normal_sf(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::normal_sf",
        });
    }
    Ok(0.5 * erfc_unchecked(x / SQRT_2))
}

/// Standard normal inverse CDF (probit) $\Phi^{-1}(p)$ for `p` in `(0, 1)`,
/// computed via Acklam's rational approximation followed by 1 Halley refinement step.
pub fn normal_quantile(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "p",
            value: p,
            reason: "normal_quantile requires finite p in (0, 1)",
        });
    }

    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_690e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Single Halley polishing step using tail-appropriate erfc for extreme tails.
    let err = if x >= 0.0 {
        (1.0 - p) - 0.5 * erfc_unchecked(x / SQRT_2)
    } else {
        0.5 * erfc_unchecked(-x / SQRT_2) - p
    };
    let pdf = (-0.5 * x * x).exp() / (2.0 * PI).sqrt();
    if pdf > 1e-300 {
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    Ok(x)
}

/// Chi-squared cumulative distribution function $F_{\chi^2}(x; \mathrm{df})$ via `gamma_p(df/2, x/2)`.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "df",
            value: df,
            reason: "chi2_cdf requires finite df > 0",
        });
    }
    if !x.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::chi2_cdf",
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    gamma_p(0.5 * df, 0.5 * x)
}

/// Chi-squared survival function (upper-tail p-value) $P(\chi^2_{\mathrm{df}} > x)$ via `gamma_q(df/2, x/2)`.
pub fn chi2_sf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "df",
            value: df,
            reason: "chi2_sf requires finite df > 0",
        });
    }
    if !x.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::chi2_sf",
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    gamma_q(0.5 * df, 0.5 * x)
}

/// Chi-squared inverse CDF (quantile) at probability `p` in `[0, 1)`.
pub fn chi2_quantile(p: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "df",
            value: df,
            reason: "chi2_quantile requires finite df > 0",
        });
    }
    gamma_quantile(p, 0.5 * df, 0.5)
}

/// Modified Lentz continued fraction for $I_x(a, b)$ when $x < (a + 1)/(a + b + 2)$ (DLMF 8.17.22),
/// accepting exact `one_minus_x = 1 - x` to eliminate cancellation in $1 - \frac{a+b}{a+1} x$ when $x \approx 1$.
fn beta_cf(a: f64, b: f64, x: f64, one_minus_x: f64) -> Result<f64> {
    const MAX_ITER: usize = 4_000;
    const EPS: f64 = 1e-16;
    const FPMIN: f64 = 1e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = if one_minus_x < 0.5 {
        ((1.0 - b) + qab * one_minus_x) / qap
    } else {
        1.0 - qab * x / qap
    };
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    let mut last_err = 0.0_f64;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        // Even step d_{2m}
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step d_{2m + 1}
        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        last_err = (del - 1.0).abs();
        if last_err <= EPS {
            return Ok(h);
        }
    }

    Err(EpidemicError::ConvergenceFailure {
        algorithm: "special::beta_cf",
        iterations: MAX_ITER,
        residual: last_err,
    })
}

/// Internal regularized incomplete beta accepting both `x` and its exact complement
/// `one_minus_x = 1 - x` to prevent catastrophic cancellation when `x` is close to `1`.
fn beta_inc_with_complement(a: f64, b: f64, x: f64, one_minus_x: f64) -> Result<f64> {
    if x <= 0.0 {
        return Ok(0.0);
    }
    if one_minus_x <= 0.0 || x >= 1.0 {
        return Ok(1.0);
    }
    let lnb = ln_beta_unchecked(a, b);
    let ln_x = if one_minus_x < 0.5 {
        (-one_minus_x).ln_1p()
    } else {
        x.ln()
    };
    let ln_omx = if x < 0.5 {
        (-x).ln_1p()
    } else {
        one_minus_x.ln()
    };
    let log_bt = a * ln_x + b * ln_omx - lnb;
    let bt = log_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * beta_cf(a, b, x, one_minus_x)? / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * beta_cf(b, a, one_minus_x, x)? / b).clamp(0.0, 1.0))
    }
}

/// Regularized incomplete beta function $I_x(a, b) = \frac{1}{B(a, b)} \int_0^x t^{a-1} (1-t)^{b-1}\,dt$
/// for $a > 0, b > 0, x \in [0, 1]$.
pub fn beta_inc(a: f64, b: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "a",
            value: a,
            reason: "beta_inc requires finite a > 0",
        });
    }
    if !b.is_finite() || b <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "b",
            value: b,
            reason: "beta_inc requires finite b > 0",
        });
    }
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(EpidemicError::InvalidParameter {
            name: "x",
            value: x,
            reason: "beta_inc requires finite x in [0, 1]",
        });
    }
    beta_inc_with_complement(a, b, x, 1.0 - x)
}

/// Cumulative distribution function of $\mathrm{Beta}(a, b)$ at `x`.
pub fn beta_cdf(x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::beta_cdf",
        });
    }
    if x <= 0.0 {
        return if a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0 {
            Ok(0.0)
        } else {
            beta_inc(a, b, 0.0)
        };
    }
    if x >= 1.0 {
        return if a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0 {
            Ok(1.0)
        } else {
            beta_inc(a, b, 1.0)
        };
    }
    beta_inc(a, b, x)
}

/// Exact inverse CDF (quantile) of $\mathrm{Beta}(a, b)$ for $p \in [0, 1]$ via bracketed
/// Halley-bisection refinement to `< 1e-13` accuracy.
pub fn beta_quantile(p: f64, a: f64, b: f64) -> Result<f64> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(EpidemicError::InvalidParameter {
            name: "p",
            value: p,
            reason: "beta_quantile requires finite p in [0, 1]",
        });
    }
    if !a.is_finite() || a <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "a",
            value: a,
            reason: "beta_quantile requires finite a > 0",
        });
    }
    if !b.is_finite() || b <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "b",
            value: b,
            reason: "beta_quantile requires finite b > 0",
        });
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    if p == 1.0 {
        return Ok(1.0);
    }
    if a == 1.0 && b == 1.0 {
        return Ok(p);
    }

    let lnb = ln_beta_unchecked(a, b);
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let use_upper = p > 0.5;
    let q_target = 1.0 - p;

    // Moment / normal initial guess clamped strictly inside (0, 1).
    let mean = a / (a + b);
    let var = (a * b) / ((a + b) * (a + b) * (a + b + 1.0));
    let z = normal_quantile(p)?;
    let mut x = (mean + z * var.sqrt()).clamp(1e-12, 1.0 - 1e-12);
    let p_scale = p.min(q_target);
    let mut prev_err_abs = f64::INFINITY;

    for _ in 0..120 {
        // Evaluate I_x(a, b) - p directly in the upper tail via I_{1-x}(b, a) to avoid 1 - 1 cancellation.
        let err = if use_upper {
            q_target - beta_inc_with_complement(b, a, 1.0 - x, x)?
        } else {
            beta_inc_with_complement(a, b, x, 1.0 - x)? - p
        };
        let err_abs = err.abs();
        if err_abs <= 1e-15 * p_scale {
            break;
        }
        if err < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if (hi - lo) <= 1e-14 * x.max(1e-300) {
            x = 0.5 * (lo + hi);
            break;
        }

        let log_pdf = (a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - lnb;
        let pdf = log_pdf.exp();
        let allow_newton = err_abs <= 0.5 * prev_err_abs || err_abs <= 1e-12 * p_scale;
        let next_x = if pdf > 1e-300 && pdf.is_finite() && allow_newton {
            let r = err / pdf;
            let dlog_pdf = (a - 1.0) / x - (b - 1.0) / (1.0 - x);
            let h_corr = 0.5 * r * dlog_pdf;
            let step = if h_corr.abs() <= 0.5 {
                r / (1.0 - h_corr)
            } else {
                r
            };
            let cand = x - step;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };

        prev_err_abs = err_abs;
        let rel_step = (next_x - x).abs() / next_x.max(1e-300);
        x = next_x;
        if err_abs <= 1e-12 * p_scale && rel_step <= 1e-14 {
            break;
        }
    }
    Ok(x)
}

/// Exact 4-term Hill (1970, Algorithm 396) Cornish-Fisher expansion of $t_p(\nu)$ in $1/\nu$
/// around $z = \Phi^{-1}(p)$, accurate to $< 10^{-14}$ relative error for all $\nu \ge 10^5$.
#[inline]
fn hill_t_from_z(z: f64, df: f64) -> f64 {
    let inv = 1.0 / df;
    let z2 = z * z;
    let g1 = (z2 + 1.0) * z * 0.25;
    let g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0;
    let g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0;
    let g4 = ((((79.0 * z2 + 776.0) * z2 + 1482.0) * z2 - 1920.0) * z2 - 945.0) * z / 92_160.0;
    z + inv * (g1 + inv * (g2 + inv * (g3 + inv * g4)))
}

/// Exact large-df upper-tail probability $P(T_{\mathrm{df}} > |t|)$ via Newton inversion of the
/// 4-term Hill (1970) Cornish-Fisher polynomial, eliminating `beta_cf` cancellation for $\nu \ge 10^5$.
#[inline]
fn student_t_upper_tail_large_df(t_abs: f64, df: f64) -> f64 {
    let inv = 1.0 / df;
    let mut z = (df * ((t_abs * t_abs) * inv).ln_1p()).sqrt();
    for _ in 0..6 {
        let z2 = z * z;
        let f = hill_t_from_z(z, df) - t_abs;
        let dg1 = (3.0 * z2 + 1.0) * 0.25;
        let dg2 = ((25.0 * z2 + 48.0) * z2 + 3.0) / 96.0;
        let dg3 = (((21.0 * z2 + 95.0) * z2 + 51.0) * z2 - 15.0) / 384.0;
        let dg4 = ((((711.0 * z2 + 5432.0) * z2 + 7410.0) * z2 - 5760.0) * z2 - 945.0) / 92_160.0;
        let df_dz = 1.0 + inv * (dg1 + inv * (dg2 + inv * (dg3 + inv * dg4)));
        let dz = f / df_dz;
        z -= dz;
        if dz.abs() <= 1e-15 * z.abs().max(1.0) {
            break;
        }
    }
    0.5 * erfc_unchecked(z / SQRT_2)
}

/// Student's $t$ cumulative distribution function $F_t(t; \mathrm{df})$ for `df > 0`.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "df",
            value: df,
            reason: "student_t_cdf requires finite df > 0",
        });
    }
    if !t.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::student_t_cdf",
        });
    }
    if t == 0.0 {
        return Ok(0.5);
    }
    let t_abs = t.abs();
    if df >= 1e5 && t_abs <= 38.0 {
        let tail = student_t_upper_tail_large_df(t_abs, df);
        return Ok(if t > 0.0 {
            (1.0 - tail).clamp(0.0, 1.0)
        } else {
            tail.clamp(0.0, 1.0)
        });
    }
    let u = t_abs / df.sqrt();
    let (z, omz) = if u > 1e150 {
        (0.0, 1.0)
    } else if u > 1.0 {
        let inv_u2 = 1.0 / (u * u);
        let d = 1.0 + inv_u2;
        (inv_u2 / d, 1.0 / d)
    } else {
        let u2 = u * u;
        let d = 1.0 + u2;
        (1.0 / d, u2 / d)
    };
    let ib = beta_inc_with_complement(0.5 * df, 0.5, z, omz)?;
    if t > 0.0 {
        Ok((1.0 - 0.5 * ib).clamp(0.0, 1.0))
    } else {
        Ok((0.5 * ib).clamp(0.0, 1.0))
    }
}

/// Cancellation-free Student's $t$ survival function $P(T_{\mathrm{df}} > t) = 1 - F_t(t; \mathrm{df})$
/// for `df > 0`, preserving full relative accuracy in extreme upper tails ($|t| \gg 10$).
pub fn student_t_sf(t: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "df",
            value: df,
            reason: "student_t_sf requires finite df > 0",
        });
    }
    if !t.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::student_t_sf",
        });
    }
    if t == 0.0 {
        return Ok(0.5);
    }
    let t_abs = t.abs();
    if df >= 1e5 && t_abs <= 38.0 {
        let tail = student_t_upper_tail_large_df(t_abs, df);
        return Ok(if t > 0.0 {
            tail.clamp(0.0, 1.0)
        } else {
            (1.0 - tail).clamp(0.0, 1.0)
        });
    }
    let u = t_abs / df.sqrt();
    let (z, omz) = if u > 1e150 {
        (0.0, 1.0)
    } else if u > 1.0 {
        let inv_u2 = 1.0 / (u * u);
        let d = 1.0 + inv_u2;
        (inv_u2 / d, 1.0 / d)
    } else {
        let u2 = u * u;
        let d = 1.0 + u2;
        (1.0 / d, u2 / d)
    };
    let ib = beta_inc_with_complement(0.5 * df, 0.5, z, omz)?;
    if t > 0.0 {
        Ok((0.5 * ib).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - 0.5 * ib).clamp(0.0, 1.0))
    }
}

/// Student's $t$ inverse CDF (quantile) at probability `p` in `(0, 1)` for `df > 0`.
pub fn student_t_quantile(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "p",
            value: p,
            reason: "student_t_quantile requires finite p in (0, 1)",
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "df",
            value: df,
            reason: "student_t_quantile requires finite df > 0",
        });
    }
    if (p - 0.5).abs() == 0.0 {
        return Ok(0.0);
    }
    if df >= 1e5 {
        let z = normal_quantile(p)?;
        return Ok(hill_t_from_z(z, df));
    }
    let tail_q = if p > 0.5 { 2.0 * (1.0 - p) } else { 2.0 * p };
    let mag = if df >= 100.0 && tail_q > 1e-6 {
        // Avoid catastrophic cancellation in (1 - z) when df >> t^2 by inverting the
        // complementary Beta(1/2, df/2) CDF directly for w = t^2 / (df + t^2).
        let mid_q = (2.0 * p - 1.0).abs();
        let w = beta_quantile(mid_q, 0.5, 0.5 * df)?;
        (df * w / (1.0 - w).max(f64::MIN_POSITIVE)).sqrt()
    } else {
        let z = beta_quantile(tail_q, 0.5 * df, 0.5)?;
        (df * (1.0 - z) / z.max(f64::MIN_POSITIVE)).sqrt()
    };
    Ok(if p > 0.5 { mag } else { -mag })
}

/// Snedecor's $F$ cumulative distribution function $F_F(x; d_1, d_2)$ for $d_1, d_2 > 0$.
pub fn f_cdf(x: f64, d1: f64, d2: f64) -> Result<f64> {
    if !d1.is_finite() || d1 <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "d1",
            value: d1,
            reason: "f_cdf requires finite d1 > 0",
        });
    }
    if !d2.is_finite() || d2 <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "d2",
            value: d2,
            reason: "f_cdf requires finite d2 > 0",
        });
    }
    if !x.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "special::f_cdf",
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let ratio = (d1 / d2) * x;
    let (w, omw) = if !ratio.is_finite() || ratio > 1e300 {
        (1.0, 0.0)
    } else if ratio > 1.0 {
        let inv = 1.0 / ratio;
        let denom = 1.0 + inv;
        (1.0 / denom, inv / denom)
    } else {
        let denom = 1.0 + ratio;
        (ratio / denom, 1.0 / denom)
    };
    beta_inc_with_complement(0.5 * d1, 0.5 * d2, w, omw)
}

/// Snedecor's $F$ inverse CDF (quantile) at probability `p` in `[0, 1)` for $d_1, d_2 > 0$.
pub fn f_quantile(p: f64, d1: f64, d2: f64) -> Result<f64> {
    if !p.is_finite() || !(0.0..1.0).contains(&p) {
        return Err(EpidemicError::InvalidParameter {
            name: "p",
            value: p,
            reason: "f_quantile requires finite p in [0, 1)",
        });
    }
    if !d1.is_finite() || d1 <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "d1",
            value: d1,
            reason: "f_quantile requires finite d1 > 0",
        });
    }
    if !d2.is_finite() || d2 <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "d2",
            value: d2,
            reason: "f_quantile requires finite d2 > 0",
        });
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    let w = beta_quantile(p, 0.5 * d1, 0.5 * d2)?;
    Ok((d2 * w) / (d1 * (1.0 - w).max(f64::MIN_POSITIVE)))
}

/// Internal unchecked cancellation-free Poisson log-PMF for finite `k >= 0`, `lambda > 0`.
#[inline]
pub(crate) fn poisson_log_pmf_f64(k: f64, lambda: f64) -> f64 {
    if k == 0.0 {
        -lambda
    } else {
        gamma_log_prefix(k, lambda) - k.ln()
    }
}

/// Exact Poisson log-PMF $\ln P(X = k \mid \lambda) = k \ln \lambda - \lambda - \ln(k!)$.
pub fn poisson_log_pmf(k: u64, lambda: f64) -> Result<f64> {
    if !lambda.is_finite() || lambda < 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "lambda",
            value: lambda,
            reason: "poisson_log_pmf requires finite lambda >= 0",
        });
    }
    if lambda == 0.0 {
        return Ok(if k == 0 { 0.0 } else { f64::NEG_INFINITY });
    }
    Ok(poisson_log_pmf_f64(k as f64, lambda))
}

/// Exact Poisson cumulative distribution function $P(X \le k \mid \lambda) = Q(k + 1, \lambda)$.
pub fn poisson_cdf(k: u64, lambda: f64) -> Result<f64> {
    if !lambda.is_finite() || lambda < 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "lambda",
            value: lambda,
            reason: "poisson_cdf requires finite lambda >= 0",
        });
    }
    if lambda == 0.0 {
        return Ok(1.0);
    }
    gamma_q((k as f64) + 1.0, lambda)
}

/// Exact Poisson survival function $P(X > k \mid \lambda) = P(k + 1, \lambda)$.
pub fn poisson_sf(k: u64, lambda: f64) -> Result<f64> {
    if !lambda.is_finite() || lambda < 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "lambda",
            value: lambda,
            reason: "poisson_sf requires finite lambda >= 0",
        });
    }
    if lambda == 0.0 {
        return Ok(0.0);
    }
    gamma_p((k as f64) + 1.0, lambda)
}

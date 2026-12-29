//! Deterministic zero-dependency pseudo-random number generators and variate samplers.
//!
//! Designed for thread-count-invariant parallel Monte Carlo ensembles, bootstrap inference,
//! and permutation tests via [`SplitMix64`] stream seeding, [`Xoshiro256PlusPlus`], and
//! [`Xoshiro256StarStar`] (Blackman & Vigna, 2021).

use std::f64::consts::PI;

use crate::error::{EpidemicError, Result};
use crate::special::{normal_cdf, normal_quantile, poisson_log_pmf_f64};

/// SplitMix64 generator used to expand 64-bit seeds into independent PRNG states.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes a `SplitMix64` stream from a 64-bit seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next 64-bit pseudo-random word.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Xoshiro256++ 256-bit PRNG (period $2^{256} - 1$) with exact stream jumping and exact
/// continuous/discrete epidemiological variate samplers.
#[derive(Debug, Clone)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Seeds a generator deterministically from `seed` via [`SplitMix64`].
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Derives an independent stream for parallel trajectory `stream_id` from `master_seed`.
    pub fn from_stream(master_seed: u64, stream_id: u64) -> Self {
        let mixed = master_seed ^ stream_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut sm = SplitMix64::new(mixed);
        let _ = sm.next_u64();
        Self::seed_from_u64(sm.next_u64() ^ stream_id.rotate_left(17))
    }

    /// Returns the next 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Advances the generator state by $2^{128}$ steps for guaranteed non-overlapping streams.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];
        let mut s0 = 0_u64;
        let mut s1 = 0_u64;
        let mut s2 = 0_u64;
        let mut s3 = 0_u64;
        for &word in &JUMP {
            for b in 0..64 {
                if (word & (1_u64 << b)) != 0 {
                    s0 ^= self.s[0];
                    s1 ^= self.s[1];
                    s2 ^= self.s[2];
                    s3 ^= self.s[3];
                }
                let _ = self.next_u64();
            }
        }
        self.s = [s0, s1, s2, s3];
        self.spare_normal = None;
    }

    /// Returns a 53-bit uniform `f64` in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Returns a strictly open uniform `f64` in `(0.0, 1.0)`.
    #[inline]
    fn next_open_f64(&mut self) -> f64 {
        loop {
            let u = self.next_f64();
            if u > 0.0 && u < 1.0 {
                return u;
            }
        }
    }

    /// Samples uniformly from `[low, high)`.
    pub fn uniform(&mut self, low: f64, high: f64) -> Result<f64> {
        if !low.is_finite() || !high.is_finite() || low >= high {
            return Err(EpidemicError::InvalidParameter {
                name: "low/high",
                value: high - low,
                reason: "uniform requires finite low < high",
            });
        }
        Ok(low + (high - low) * self.next_f64())
    }

    /// Samples a standard normal $\mathcal{N}(0, 1)$ variate via Marsaglia's polar method.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        loop {
            let u1 = 2.0 * self.next_f64() - 1.0;
            let u2 = 2.0 * self.next_f64() - 1.0;
            let s = u1 * u1 + u2 * u2;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(u2 * factor);
                return u1 * factor;
            }
        }
    }

    /// Samples from $\mathcal{N}(\mathrm{mean}, \mathrm{std}^2)$.
    pub fn normal(&mut self, mean: f64, std: f64) -> Result<f64> {
        if !mean.is_finite() || !std.is_finite() || std < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "std",
                value: std,
                reason: "normal requires finite mean and std >= 0",
            });
        }
        Ok(mean + std * self.standard_normal())
    }

    /// Samples from $\mathrm{LogNormal}(\mu, \sigma^2)$ where $\ln X \sim \mathcal{N}(\mu, \sigma^2)$.
    pub fn log_normal(&mut self, mu: f64, sigma: f64) -> Result<f64> {
        Ok(self.normal(mu, sigma)?.exp())
    }

    /// Samples a unit-rate $\mathrm{Gamma}(\alpha, 1)$ variate via Marsaglia & Tsang (2000).
    fn gamma_unit(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let g = self.gamma_unit(shape + 1.0);
            let u = self.next_open_f64();
            return g * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.standard_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.next_open_f64();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return d * v3;
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v3 + v3.ln()) {
                return d * v3;
            }
        }
    }

    /// Samples from $\mathrm{Gamma}(\mathrm{shape}, \mathrm{rate})$ using Marsaglia & Tsang (2000).
    pub fn gamma(&mut self, shape: f64, rate: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 || !rate.is_finite() || rate <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "shape/rate",
                value: shape,
                reason: "gamma requires finite shape > 0 and rate > 0",
            });
        }
        Ok(self.gamma_unit(shape) / rate)
    }

    /// Samples from $\mathrm{Beta}(\alpha, \beta)$ via ratio of independent Gamma variates.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "alpha/beta",
                value: alpha,
                reason: "beta requires finite alpha > 0 and beta > 0",
            });
        }
        loop {
            let x = self.gamma_unit(alpha);
            let y = self.gamma_unit(beta);
            let sum = x + y;
            if sum > 0.0 && sum.is_finite() {
                return Ok(x / sum);
            }
        }
    }

    /// Samples from $\mathrm{Dirichlet}(\alpha)$ via normalized independent Gamma variates.
    pub fn dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(EpidemicError::InvalidParameter {
                name: "alphas",
                value: 0.0,
                reason: "dirichlet requires at least one concentration parameter",
            });
        }
        for &a in alphas {
            if !a.is_finite() || a <= 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name: "alphas",
                    value: a,
                    reason: "all dirichlet concentrations must be finite and > 0",
                });
            }
        }
        loop {
            let mut draws = Vec::with_capacity(alphas.len());
            let mut sum = 0.0_f64;
            for &a in alphas {
                let g = self.gamma_unit(a);
                draws.push(g);
                sum += g;
            }
            if sum > 0.0 && sum.is_finite() {
                for v in &mut draws {
                    *v /= sum;
                }
                return Ok(draws);
            }
        }
    }

    /// Samples from Student's $t$-distribution with `df` degrees of freedom.
    pub fn student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "df",
                value: df,
                reason: "student_t requires finite df > 0",
            });
        }
        let z = self.standard_normal();
        let chi2 = 2.0 * self.gamma_unit(0.5 * df);
        Ok(z / (chi2 / df).sqrt())
    }

    /// Samples from $\mathrm{Poisson}(\lambda)$ via Knuth's method ($\lambda < 30$) and
    /// Atkinson's exact PA rejection algorithm ($\lambda \ge 30$).
    pub fn poisson(&mut self, lambda: f64) -> Result<u64> {
        if !lambda.is_finite() || lambda < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "lambda",
                value: lambda,
                reason: "poisson requires finite lambda >= 0",
            });
        }
        if lambda == 0.0 {
            return Ok(0);
        }
        if lambda < 30.0 {
            let limit = (-lambda).exp();
            let mut k = 0_u64;
            let mut p = 1.0_f64;
            loop {
                k += 1;
                p *= self.next_f64();
                if p <= limit {
                    return Ok(k - 1);
                }
            }
        }

        // Atkinson (1979) Algorithm PA for large lambda, with cancellation-free log-PMF
        // and overflow-safe logistic log-density.
        let c = 0.767 - 3.36 / lambda;
        let beta = PI / (3.0 * lambda).sqrt();
        let alpha = beta * lambda;
        let ln_c_div_beta = c.ln() - beta.ln();

        loop {
            let u = self.next_open_f64();
            let x = (alpha - ((1.0 - u) / u).ln()) / beta;
            let n_f = (x + 0.5).floor();
            if n_f < 0.0 || !n_f.is_finite() {
                continue;
            }
            let v = self.next_open_f64();
            let y = alpha - beta * x;
            // ln(exp(y) / (1 + exp(y))^2) = -|y| - 2 * ln(1 + exp(-|y|)), overflow-safe for all y.
            let ay = y.abs();
            let lhs = v.ln() - ay - 2.0 * (-ay).exp().ln_1p();
            let rhs = ln_c_div_beta + poisson_log_pmf_f64(n_f, lambda);
            if lhs <= rhs {
                return Ok(n_f as u64);
            }
        }
    }

    /// Robert (1995) exact rejection sampler for two-sided right-tail $\mathcal{TN}(0, 1; [a, b])$
    /// with $a > 0$, using Uniform$(a, b)$ on narrow intervals and exact truncated-exponential
    /// proposals on wider intervals so acceptance rate stays $\ge 37\%$ even for tiny $b - a$.
    fn sample_right_tail_trunc_normal(&mut self, a: f64, b: f64) -> f64 {
        let width = b - a;
        let alpha = 0.5 * (a + (a * a + 4.0).sqrt());
        if width * alpha <= 1.0 {
            // Narrow interval: uniform proposal on [a, b] with exact acceptance exp(-0.5*(z^2 - a^2)).
            loop {
                let z = a + width * self.next_f64();
                let rho = (-0.5 * (z - a) * (z + a)).exp();
                if self.next_f64() <= rho {
                    return z;
                }
            }
        }
        // Wider interval: exact truncated exponential on [a, b] with rate alpha (never exceeds b).
        let one_minus_tail = -(-alpha * width).exp_m1();
        loop {
            let u = self.next_open_f64();
            let z = a - (-u * one_minus_tail).ln_1p() / alpha;
            let rho = (-0.5 * (z - alpha) * (z - alpha)).exp();
            if self.next_f64() <= rho {
                return z.clamp(a, b);
            }
        }
    }

    /// Samples from a truncated normal distribution on `[lower, upper]` via inverse-CDF transform
    /// (with Robert's exponential rejection fallback in extreme tails).
    pub fn trunc_normal(&mut self, mean: f64, std: f64, lower: f64, upper: f64) -> Result<f64> {
        if !mean.is_finite()
            || !std.is_finite()
            || std <= 0.0
            || !lower.is_finite()
            || !upper.is_finite()
            || lower >= upper
        {
            return Err(EpidemicError::InvalidParameter {
                name: "trunc_normal",
                value: upper - lower,
                reason: "requires finite std > 0 and lower < upper",
            });
        }
        let a = (lower - mean) / std;
        let b = (upper - mean) / std;

        let z = if a >= 4.0 {
            self.sample_right_tail_trunc_normal(a, b)
        } else if b <= -4.0 {
            -self.sample_right_tail_trunc_normal(-b, -a)
        } else {
            let pa = normal_cdf(a)?;
            let pb = normal_cdf(b)?;
            let width = pb - pa;
            if width > 1e-12 {
                let u = (pa + width * self.next_open_f64()).clamp(1e-15, 1.0 - 1e-15);
                normal_quantile(u)?
            } else if a > 0.0 {
                self.sample_right_tail_trunc_normal(a, b)
            } else if b < 0.0 {
                -self.sample_right_tail_trunc_normal(-b, -a)
            } else {
                0.5 * (a + b)
            }
        };

        Ok((mean + std * z).clamp(lower, upper))
    }

    /// Samples a standard normal $\mathcal{N}(0, 1)$ variate via the exact Box-Muller transform.
    pub fn box_muller_normal(&mut self) -> f64 {
        let u1 = self.next_open_f64();
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    /// Samples an unbiased integer in `[0, bound)` using rejection sampling to eliminate modulo bias.
    pub fn next_usize(&mut self, bound: usize) -> Result<usize> {
        if bound == 0 {
            return Err(EpidemicError::InvalidParameter {
                name: "bound",
                value: 0.0,
                reason: "next_usize requires bound >= 1",
            });
        }
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Ok((r % b) as usize);
            }
        }
    }

    /// In-place unbiased Fisher-Yates shuffle for permutation tests.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            if let Ok(j) = self.next_usize(i + 1) {
                slice.swap(i, j);
            }
        }
    }

    /// Draws `n` bootstrap indices with replacement from `0..n`.
    pub fn bootstrap_indices(&mut self, n: usize) -> Result<Vec<usize>> {
        if n == 0 {
            return Err(EpidemicError::InvalidParameter {
                name: "n",
                value: 0.0,
                reason: "bootstrap_indices requires n >= 1",
            });
        }
        let mut idx = Vec::with_capacity(n);
        for _ in 0..n {
            idx.push(self.next_usize(n)?);
        }
        Ok(idx)
    }
}

/// Xoshiro256** (`Xoshiro256StarStar`, Blackman & Vigna, 2021) all-purpose 256-bit PRNG
/// (period $2^{256} - 1$) with exact $2^{128}$ jump and full continuous/discrete samplers.
#[derive(Debug, Clone)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256StarStar {
    /// Seeds a generator deterministically from `seed` via [`SplitMix64`].
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Derives an independent stream for parallel trajectory `stream_id` from `master_seed`.
    pub fn from_stream(master_seed: u64, stream_id: u64) -> Self {
        let mixed = master_seed ^ stream_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut sm = SplitMix64::new(mixed);
        let _ = sm.next_u64();
        Self::seed_from_u64(sm.next_u64() ^ stream_id.rotate_left(17))
    }

    /// Returns the next 64-bit unsigned integer using the `**` scrambler `rotl(s1 * 5, 7) * 9`.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Advances the generator state by $2^{128}$ steps for guaranteed non-overlapping streams.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];
        let mut s0 = 0_u64;
        let mut s1 = 0_u64;
        let mut s2 = 0_u64;
        let mut s3 = 0_u64;
        for &word in &JUMP {
            for b in 0..64 {
                if (word & (1_u64 << b)) != 0 {
                    s0 ^= self.s[0];
                    s1 ^= self.s[1];
                    s2 ^= self.s[2];
                    s3 ^= self.s[3];
                }
                let _ = self.next_u64();
            }
        }
        self.s = [s0, s1, s2, s3];
        self.spare_normal = None;
    }

    /// Returns a 53-bit uniform `f64` in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    #[inline]
    fn next_open_f64(&mut self) -> f64 {
        loop {
            let u = self.next_f64();
            if u > 0.0 && u < 1.0 {
                return u;
            }
        }
    }

    /// Samples a standard normal $\mathcal{N}(0, 1)$ variate via Marsaglia's polar method.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        loop {
            let u1 = 2.0 * self.next_f64() - 1.0;
            let u2 = 2.0 * self.next_f64() - 1.0;
            let s = u1 * u1 + u2 * u2;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(u2 * factor);
                return u1 * factor;
            }
        }
    }

    /// Samples a standard normal $\mathcal{N}(0, 1)$ variate via the Box-Muller transform.
    pub fn box_muller_normal(&mut self) -> f64 {
        let u1 = self.next_open_f64();
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    /// Samples from $\mathcal{N}(\mathrm{mean}, \mathrm{std}^2)$.
    pub fn normal(&mut self, mean: f64, std: f64) -> Result<f64> {
        if !mean.is_finite() || !std.is_finite() || std < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "std",
                value: std,
                reason: "normal requires finite mean and std >= 0",
            });
        }
        Ok(mean + std * self.standard_normal())
    }

    fn gamma_unit(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let g = self.gamma_unit(shape + 1.0);
            let u = self.next_open_f64();
            return g * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.standard_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.next_open_f64();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return d * v3;
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v3 + v3.ln()) {
                return d * v3;
            }
        }
    }

    /// Samples from $\mathrm{Gamma}(\mathrm{shape}, \mathrm{rate})$ using Marsaglia & Tsang (2000).
    pub fn gamma(&mut self, shape: f64, rate: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 || !rate.is_finite() || rate <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "shape/rate",
                value: shape,
                reason: "gamma requires finite shape > 0 and rate > 0",
            });
        }
        Ok(self.gamma_unit(shape) / rate)
    }

    /// Samples from $\mathrm{Beta}(\alpha, \beta)$ via ratio of independent Gamma variates.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "alpha/beta",
                value: alpha,
                reason: "beta requires finite alpha > 0 and beta > 0",
            });
        }
        loop {
            let x = self.gamma_unit(alpha);
            let y = self.gamma_unit(beta);
            let sum = x + y;
            if sum > 0.0 && sum.is_finite() {
                return Ok(x / sum);
            }
        }
    }

    /// Samples from $\mathrm{Dirichlet}(\alpha)$ via normalized independent Gamma variates.
    pub fn dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(EpidemicError::InvalidParameter {
                name: "alphas",
                value: 0.0,
                reason: "dirichlet requires at least one concentration parameter",
            });
        }
        for &a in alphas {
            if !a.is_finite() || a <= 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name: "alphas",
                    value: a,
                    reason: "all dirichlet concentrations must be finite and > 0",
                });
            }
        }
        loop {
            let mut draws = Vec::with_capacity(alphas.len());
            let mut sum = 0.0_f64;
            for &a in alphas {
                let g = self.gamma_unit(a);
                draws.push(g);
                sum += g;
            }
            if sum > 0.0 && sum.is_finite() {
                for v in &mut draws {
                    *v /= sum;
                }
                return Ok(draws);
            }
        }
    }

    /// Samples from Student's $t$-distribution with `df` degrees of freedom.
    pub fn student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "df",
                value: df,
                reason: "student_t requires finite df > 0",
            });
        }
        let z = self.standard_normal();
        let chi2 = 2.0 * self.gamma_unit(0.5 * df);
        Ok(z / (chi2 / df).sqrt())
    }

    /// Samples an unbiased integer in `[0, bound)`.
    pub fn next_usize(&mut self, bound: usize) -> Result<usize> {
        if bound == 0 {
            return Err(EpidemicError::InvalidParameter {
                name: "bound",
                value: 0.0,
                reason: "next_usize requires bound >= 1",
            });
        }
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Ok((r % b) as usize);
            }
        }
    }

    /// In-place unbiased Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            if let Ok(j) = self.next_usize(i + 1) {
                slice.swap(i, j);
            }
        }
    }
}

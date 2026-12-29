//! Exact Next-Generation Matrix (NGM) $\mathcal{R}_0$, $R_{\mathrm{eff}}(t)$, Perron eigenvectors,
//! and Caswell sensitivities (Diekmann, Heesterbeek & Roberts, 2010; van den Driessche & Watmough, 2002).

use crate::compartmental::AgeSeirvParams;
use crate::error::{EpidemicError, Result};
use crate::linalg::{
    dominant_eigenvector, dot_unrolled, neumaier_dot, neumaier_sum, real_eigenvalues, Complex64,
    LuDecomposition, Matrix,
};

/// Complete spectral and sensitivity characterization of a Next-Generation Matrix $K = F V^{-1}$.
#[derive(Debug, Clone, PartialEq)]
pub struct NgmResult {
    /// Spectral radius $\mathcal{R}_0 = \rho(K) = \max_k |\lambda_k(K)|$.
    pub spectral_radius: f64,
    /// Constructed Next-Generation Matrix $K$.
    pub ngm: Matrix,
    /// Complete complex eigenvalue spectrum $\{\lambda_k(K)\}$ computed via Francis double-shift QR.
    pub eigenvalues: Vec<Complex64>,
    /// Normalized dominant right Perron eigenvector ($K v = \rho v$, $\|v\|_1 = 1$), when $\rho > 0$ is simple.
    pub right_eigenvector: Option<Vec<f64>>,
    /// Dominant left Perron eigenvector ($K^T w = \rho w$, normalized so $w^T v = 1$), when $\rho > 0$ is simple.
    pub left_eigenvector: Option<Vec<f64>>,
    /// Caswell sensitivity matrix $\partial \rho / \partial K_{a,b} = w_a v_b / (w^T v)$.
    pub sensitivity: Option<Matrix>,
    /// Caswell elasticity matrix $E_{a,b} = (K_{a,b} / \rho) (\partial \rho / \partial K_{a,b})$ summing to 1.
    pub elasticity: Option<Matrix>,
}

/// Computes spectral radius, simple Perron eigenvectors, and Caswell sensitivity/elasticity for $K$.
fn analyze_ngm_matrix(k: Matrix) -> Result<NgmResult> {
    let n = k.rows();
    let eigenvalues = real_eigenvalues(&k)?;
    let spectral_radius = eigenvalues
        .iter()
        .map(|ev| ev.norm())
        .fold(0.0_f64, f64::max);

    if spectral_radius <= 1e-14 {
        return Ok(NgmResult {
            spectral_radius: 0.0,
            ngm: k,
            eigenvalues,
            right_eigenvector: None,
            left_eigenvector: None,
            sensitivity: None,
            elasticity: None,
        });
    }

    // Verify simplicity of the dominant real Perron eigenvalue.
    let mut dominant_real_count = 0_usize;
    let mut dominant_mod_count = 0_usize;
    let mut real_dominant = spectral_radius;
    for &ev in &eigenvalues {
        if (ev.norm() - spectral_radius).abs() <= 1e-7 * spectral_radius {
            dominant_mod_count += 1;
            if ev.im.abs() <= 1e-8 * spectral_radius && ev.re > 0.0 {
                dominant_real_count += 1;
                real_dominant = ev.re;
            }
        }
    }

    if dominant_mod_count != 1 || dominant_real_count != 1 {
        return Ok(NgmResult {
            spectral_radius,
            ngm: k,
            eigenvalues,
            right_eigenvector: None,
            left_eigenvector: None,
            sensitivity: None,
            elasticity: None,
        });
    }

    let kt = k.transpose();
    let right_res = dominant_eigenvector(&k, real_dominant, 200, 1e-14);
    let left_res = dominant_eigenvector(&kt, real_dominant, 200, 1e-14);

    let (Ok(mut v), Ok(mut w)) = (right_res, left_res) else {
        return Ok(NgmResult {
            spectral_radius: real_dominant,
            ngm: k,
            eigenvalues,
            right_eigenvector: None,
            left_eigenvector: None,
            sensitivity: None,
            elasticity: None,
        });
    };

    // Enforce nonnegative Perron sign orientation.
    if neumaier_sum(&v) < 0.0 {
        for x in &mut v {
            *x = -*x;
        }
    }
    let v_norm1: f64 = v.iter().map(|x| x.abs()).sum();
    if v_norm1 > 0.0 {
        for x in &mut v {
            *x /= v_norm1;
        }
    }

    let mut dot_wv: f64 = w.iter().zip(v.iter()).map(|(&wi, &vi)| wi * vi).sum();
    if dot_wv < 0.0 {
        for x in &mut w {
            *x = -*x;
        }
        dot_wv = -dot_wv;
    }
    if dot_wv.abs() <= 1e-15 {
        return Ok(NgmResult {
            spectral_radius: real_dominant,
            ngm: k,
            eigenvalues,
            right_eigenvector: Some(v),
            left_eigenvector: None,
            sensitivity: None,
            elasticity: None,
        });
    }
    for x in &mut w {
        *x /= dot_wv;
    }

    // Polish dominant eigenvalue via two-sided Rayleigh quotient w^T K v / (w^T v = 1),
    // cancelling first-order eigenvector and QR deflation perturbations to < 1 ULP.
    let kv = k.matvec(&v)?;
    let rho_rayleigh = neumaier_dot(&w, &kv);
    if rho_rayleigh.is_finite()
        && rho_rayleigh > 0.0
        && (rho_rayleigh - real_dominant).abs() <= 1e-7 * real_dominant
    {
        real_dominant = rho_rayleigh;
    }

    let k_data = k.as_slice();
    let mut sens_data = vec![0.0_f64; n * n];
    let mut elas_data = vec![0.0_f64; n * n];
    for a in 0..n {
        for b in 0..n {
            let s_ab = w[a] * v[b];
            sens_data[a * n + b] = s_ab;
            elas_data[a * n + b] = (k_data[a * n + b] / real_dominant) * s_ab;
        }
    }
    let sensitivity = Matrix::from_vec(n, n, sens_data)?;
    let elasticity = Matrix::from_vec(n, n, elas_data)?;

    Ok(NgmResult {
        spectral_radius: real_dominant,
        ngm: k,
        eigenvalues,
        right_eigenvector: Some(v),
        left_eigenvector: Some(w),
        sensitivity: Some(sensitivity),
        elasticity: Some(elasticity),
    })
}

/// Computes the exact general Next-Generation Matrix $K_L = F V^{-1}$ and its spectral radius
/// $\rho(K_L)$ from transmission matrix `f` ($F \ge 0$) and transition matrix `v` ($V = -\Sigma$).
pub fn compute_ngm(f: &Matrix, v: &Matrix) -> Result<NgmResult> {
    if !f.is_square() || !v.is_square() || f.shape() != v.shape() || f.rows() == 0 {
        return Err(EpidemicError::DimensionMismatch {
            expected: "matching non-empty square matrices F and V".to_string(),
            actual: format!("F={}x{}, V={}x{}", f.rows(), f.cols(), v.rows(), v.cols()),
        });
    }
    let n = f.rows();
    let lu_v = LuDecomposition::factorize(v)?;
    // Solve V^T K^T = F^T row-by-row to compute K = F V^{-1} accurately without explicit V^{-1}.
    let f_data = f.as_slice();
    let mut k_data = vec![0.0_f64; n * n];
    let mut work = vec![0.0_f64; n];
    for i in 0..n {
        let f_row = &f_data[i * n..(i + 1) * n];
        lu_v.solve_transpose_into(f_row, &mut k_data[i * n..(i + 1) * n], &mut work)?;
    }
    let k = Matrix::from_vec(n, n, k_data)?;
    analyze_ngm_matrix(k)
}

/// Constructs the exact reduced $A \times A$ small-domain Next-Generation Matrix $K_S$
/// for [`AgeSeirvParams`] evaluated at `(susceptible, vaccinated)` and computes its spectral radius,
/// Perron eigenvectors, and Caswell sensitivities/elasticities.
pub fn age_seirv_ngm(
    params: &AgeSeirvParams,
    susceptible: &[f64],
    vaccinated: &[f64],
) -> Result<NgmResult> {
    params.validate()?;
    let n = params.num_groups();
    if susceptible.len() != n || vaccinated.len() != n {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("len == {n}"),
            actual: format!("S={}, V={}", susceptible.len(), vaccinated.len()),
        });
    }
    for (&s, &v) in susceptible.iter().zip(vaccinated.iter()) {
        if !s.is_finite() || s < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "susceptible",
                value: s,
                reason: "susceptible counts must be finite and >= 0",
            });
        }
        if !v.is_finite() || v < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "vaccinated",
                value: v,
                reason: "vaccinated counts must be finite and >= 0",
            });
        }
    }

    let eff_v = (1.0 - params.vaccine_efficacy.ve_susceptibility)
        * (1.0 - params.vaccine_efficacy.ve_infectiousness);
    let q = params.transmissibility;
    let c_data = params.contact_matrix.as_slice();
    let mut k_data = vec![0.0_f64; n * n];

    for a in 0..n {
        let eff_s_a = susceptible[a] + eff_v * vaccinated[a];
        let pref_a = eff_s_a * q * params.susceptibility[a];
        for b in 0..n {
            k_data[a * n + b] =
                pref_a * c_data[a * n + b] / (params.population[b] * params.gamma[b]);
        }
    }

    let k_s = Matrix::from_vec(n, n, k_data)?;
    analyze_ngm_matrix(k_s)
}

/// Constructs the full $4A \times 4A$ large-domain $(F, V)$ pair for [`AgeSeirvParams`]
/// at `(susceptible, vaccinated)` for cross-checking $\rho(K_L) = \rho(K_S)$.
pub fn age_seirv_large_domain_fv(
    params: &AgeSeirvParams,
    susceptible: &[f64],
    vaccinated: &[f64],
) -> Result<(Matrix, Matrix)> {
    params.validate()?;
    let n = params.num_groups();
    if susceptible.len() != n || vaccinated.len() != n {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("len == {n}"),
            actual: format!("S={}, V={}", susceptible.len(), vaccinated.len()),
        });
    }
    for (&s, &v) in susceptible.iter().zip(vaccinated.iter()) {
        if !s.is_finite() || s < 0.0 || !v.is_finite() || v < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "susceptible/vaccinated",
                value: s.min(v),
                reason: "compartment counts must be finite and >= 0",
            });
        }
    }

    // Infected ordering: [E (0..n), E_v (n..2n), I (2n..3n), I_v (3n..4n)]
    let dim = 4 * n;
    let mut f_data = vec![0.0_f64; dim * dim];
    let mut v_data = vec![0.0_f64; dim * dim];

    let one_minus_ves = 1.0 - params.vaccine_efficacy.ve_susceptibility;
    let one_minus_vei = 1.0 - params.vaccine_efficacy.ve_infectiousness;
    let q = params.transmissibility;
    let c_data = params.contact_matrix.as_slice();

    for a in 0..n {
        let s_a = susceptible[a];
        let v_a = vaccinated[a];
        let u_a = params.susceptibility[a];
        for b in 0..n {
            let m_ab = q * u_a * c_data[a * n + b] / params.population[b];
            // Block (E, I) and (E, I_v)
            f_data[a * dim + (2 * n + b)] = s_a * m_ab;
            f_data[a * dim + (3 * n + b)] = one_minus_vei * s_a * m_ab;
            // Block (E_v, I) and (E_v, I_v)
            f_data[(n + a) * dim + (2 * n + b)] = one_minus_ves * v_a * m_ab;
            f_data[(n + a) * dim + (3 * n + b)] = one_minus_ves * one_minus_vei * v_a * m_ab;
        }
        // V blocks: diag(sigma), diag(sigma), -diag(sigma) + diag(gamma)
        let sig = params.sigma[a];
        let gam = params.gamma[a];
        v_data[a * dim + a] = sig;
        v_data[(n + a) * dim + (n + a)] = sig;
        v_data[(2 * n + a) * dim + a] = -sig;
        v_data[(2 * n + a) * dim + (2 * n + a)] = gam;
        v_data[(3 * n + a) * dim + (n + a)] = -sig;
        v_data[(3 * n + a) * dim + (3 * n + a)] = gam;
    }

    Ok((
        Matrix::from_vec(dim, dim, f_data)?,
        Matrix::from_vec(dim, dim, v_data)?,
    ))
}

/// Computes the exact basic reproduction number $\mathcal{R}_0 = \rho(K_S(N, 0))$ at the fully
/// susceptible disease-free equilibrium.
pub fn age_seirv_r0(params: &AgeSeirvParams) -> Result<NgmResult> {
    let zeros = vec![0.0; params.num_groups()];
    age_seirv_ngm(params, &params.population, &zeros)
}

/// Calibrates baseline transmissibility $q^*$ so that $\mathcal{R}_0(q^*) = \text{target\_r0}$ exactly.
pub fn calibrate_q_for_r0(params: &AgeSeirvParams, target_r0: f64) -> Result<f64> {
    params.validate()?;
    if !target_r0.is_finite() || target_r0 <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "target_r0",
            value: target_r0,
            reason: "target_r0 must be finite and > 0",
        });
    }
    let mut unit_params = params.clone();
    unit_params.transmissibility = 1.0;
    let r0_unit = age_seirv_r0(&unit_params)?.spectral_radius;
    if r0_unit <= 0.0 || !r0_unit.is_finite() {
        return Err(EpidemicError::SingularMatrix {
            context: "ngm::calibrate_q_for_r0 (unit-q spectral radius is zero)",
        });
    }
    Ok(target_r0 / r0_unit)
}

/// Computes the exact gradient $\partial R_{\mathrm{eff}} / \partial v_a$ of post-vaccination
/// spectral radius $\rho(K_S(S^0 - v, V^0 + v))$ with respect to age-specific vaccine doses $v_a$.
pub fn reff_vaccine_gradient(
    params: &AgeSeirvParams,
    susceptible_base: &[f64],
    vaccinated_base: &[f64],
    doses: &[f64],
) -> Result<(f64, Vec<f64>)> {
    params.validate()?;
    let n = params.num_groups();
    if susceptible_base.len() != n || vaccinated_base.len() != n || doses.len() != n {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("len == {n}"),
            actual: format!(
                "S={}, V={}, doses={}",
                susceptible_base.len(),
                vaccinated_base.len(),
                doses.len()
            ),
        });
    }

    let mut s_eff = Vec::with_capacity(n);
    let mut v_eff = Vec::with_capacity(n);
    for a in 0..n {
        let s_a = susceptible_base[a] - doses[a];
        let v_a = vaccinated_base[a] + doses[a];
        if !s_a.is_finite() || !v_a.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "ngm::reff_vaccine_gradient",
            });
        }
        if s_a < -1e-9 * susceptible_base[a].max(1.0) || v_a < -1e-9 * vaccinated_base[a].max(1.0) {
            return Err(EpidemicError::InvalidParameter {
                name: "doses",
                value: doses[a],
                reason: "doses exceed susceptible pool or produce negative compartment",
            });
        }
        s_eff.push(s_a.max(0.0));
        v_eff.push(v_a.max(0.0));
    }

    let ngm = age_seirv_ngm(params, &s_eff, &v_eff)?;
    if ngm.spectral_radius == 0.0 {
        return Ok((0.0, vec![0.0; n]));
    }
    let (Some(v_eig), Some(w_eig)) = (ngm.right_eigenvector, ngm.left_eigenvector) else {
        return Err(EpidemicError::ConvergenceFailure {
            algorithm: "ngm::reff_vaccine_gradient (non-simple dominant eigenvalue)",
            iterations: 0,
            residual: f64::NAN,
        });
    };

    let ve_comb = 1.0
        - (1.0 - params.vaccine_efficacy.ve_susceptibility)
            * (1.0 - params.vaccine_efficacy.ve_infectiousness);
    let q = params.transmissibility;
    let c_data = params.contact_matrix.as_slice();

    let mut scaled_v = vec![0.0_f64; n];
    for b in 0..n {
        scaled_v[b] = v_eig[b] / (params.population[b] * params.gamma[b]);
    }
    let mut grad = vec![0.0_f64; n];
    for a in 0..n {
        let row = &c_data[a * n..(a + 1) * n];
        let row_sum = q * params.susceptibility[a] * dot_unrolled(row, &scaled_v);
        grad[a] = -ve_comb * w_eig[a] * row_sum;
    }

    Ok((ngm.spectral_radius, grad))
}

/// Computes the classic homogeneous herd-immunity threshold $1 - 1/\mathcal{R}_0$ (clamped to `[0, 1)`).
pub fn herd_immunity_threshold(r0: f64) -> Result<f64> {
    if !r0.is_finite() || r0 < 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "r0",
            value: r0,
            reason: "r0 must be finite and >= 0",
        });
    }
    if r0 <= 1.0 {
        Ok(0.0)
    } else {
        Ok(1.0 - 1.0 / r0)
    }
}

/// Analytic Caswell delta-method and Monte Carlo uncertainty quantification for NGM $\mathcal{R}_0$.
#[derive(Debug, Clone, PartialEq)]
pub struct NgmUncertaintyResult {
    /// Baseline point estimate $\mathcal{R}_0 = \rho(K_S)$.
    pub r0_point: f64,
    /// First-order Caswell delta-method analytic standard error.
    pub analytic_se: f64,
    /// Monte Carlo sample standard error across `num_samples` draws.
    pub monte_carlo_se: f64,
    /// Monte Carlo 2.5% lower confidence/credible bound.
    pub ci95_lower: f64,
    /// Monte Carlo 97.5% upper confidence/credible bound.
    pub ci95_upper: f64,
    /// Wald $z$-statistic testing $H_0: \mathcal{R}_0 = 1$ using `analytic_se`.
    pub wald_z_gt_one: f64,
    /// Two-sided p-value for $H_0: \mathcal{R}_0 = 1$.
    pub p_value_eq_one: f64,
}

/// Propagates parameter uncertainty `(q_rel_sd, gamma_rel_sd, contact_entry_rel_sd)` through the
/// Next-Generation Matrix via exact Caswell sensitivity derivatives (analytic delta method) and
/// independent log-normal Monte Carlo resampling across `num_threads` (`0` = `available_parallelism`).
pub fn estimate_ngm_r0_uncertainty_parallel(
    params: &AgeSeirvParams,
    q_rel_sd: f64,
    gamma_rel_sd: f64,
    contact_entry_rel_sd: f64,
    num_samples: usize,
    seed: u64,
    num_threads: usize,
) -> Result<NgmUncertaintyResult> {
    params.validate()?;
    for (name, val) in [
        ("q_rel_sd", q_rel_sd),
        ("gamma_rel_sd", gamma_rel_sd),
        ("contact_entry_rel_sd", contact_entry_rel_sd),
    ] {
        if !val.is_finite() || val < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name,
                value: val,
                reason: "relative SD must be finite and >= 0",
            });
        }
    }
    if num_samples < 2 {
        return Err(EpidemicError::InvalidParameter {
            name: "num_samples",
            value: num_samples as f64,
            reason: "num_samples must be >= 2",
        });
    }

    let base = age_seirv_r0(params)?;
    let r0 = base.spectral_radius;
    let n = params.num_groups();

    // Analytic first-order delta-method variance:
    // K_{a,b} = q * N_a * u_a * C_{a,b} / (N_b * gamma_b).
    // - dR0 / d(ln q) = R0
    // - dR0 / d(ln gamma_b) = -sum_a K_{a,b} * S_{a,b} = -R0 * sum_a E_{a,b}
    // - dR0 / d(ln C_{a,b}) = K_{a,b} * S_{a,b} = R0 * E_{a,b}
    let analytic_var = if let Some(ref elas) = base.elasticity {
        let e_data = elas.as_slice();
        let mut var_gamma = 0.0_f64;
        for b in 0..n {
            let mut col_elas = 0.0_f64;
            for a in 0..n {
                col_elas += e_data[a * n + b];
            }
            let d_ln_gb = -r0 * col_elas;
            var_gamma += (d_ln_gb * gamma_rel_sd).powi(2);
        }
        let var_contact =
            (r0 * contact_entry_rel_sd).powi(2) * crate::linalg::sum_sq_unrolled(e_data);
        let var_q = (r0 * q_rel_sd).powi(2);
        var_q + var_gamma + var_contact
    } else {
        0.0
    };
    let analytic_se = analytic_var.sqrt();

    let hw = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let workers = if num_threads == 0 {
        if num_samples >= 128 {
            hw
        } else {
            1
        }
    } else {
        num_threads
    }
    .min(num_samples)
    .max(1);

    let mut draws = vec![0.0_f64; num_samples];
    let chunk = num_samples.div_ceil(workers);
    let base_c = params.contact_matrix.as_slice();
    let mu_q = -0.5 * q_rel_sd * q_rel_sd;
    let mu_g = -0.5 * gamma_rel_sd * gamma_rel_sd;
    let mu_c = -0.5 * contact_entry_rel_sd * contact_entry_rel_sd;

    let mut thread_errs: Vec<Result<()>> = Vec::with_capacity(workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut rem = draws.as_mut_slice();
        let mut s_start = 0_usize;
        while s_start < num_samples {
            let len = chunk.min(num_samples - s_start);
            let (slot, next_rem) = rem.split_at_mut(len);
            rem = next_rem;
            let ss = s_start;
            s_start += len;

            handles.push(scope.spawn(move || -> Result<()> {
                let mut inv_col = vec![0.0_f64; n];
                let mut k_buf = vec![0.0_f64; n * n];
                let mut hess_work = vec![0.0_f64; 2 * n];
                for (offset, out_rho) in slot.iter_mut().enumerate() {
                    let mut rng =
                        crate::rng::Xoshiro256PlusPlus::from_stream(seed, (ss + offset) as u64);
                    let q_draw = if q_rel_sd > 0.0 {
                        params.transmissibility * rng.log_normal(mu_q, q_rel_sd)?
                    } else {
                        params.transmissibility
                    };
                    for b in 0..n {
                        let g_b = if gamma_rel_sd > 0.0 {
                            params.gamma[b] * rng.log_normal(mu_g, gamma_rel_sd)?
                        } else {
                            params.gamma[b]
                        };
                        inv_col[b] = 1.0 / (params.population[b] * g_b);
                    }
                    for a in 0..n {
                        let pref_a = params.population[a] * q_draw * params.susceptibility[a];
                        let k_row = &mut k_buf[a * n..(a + 1) * n];
                        let c_row = &base_c[a * n..(a + 1) * n];
                        if contact_entry_rel_sd > 0.0 {
                            for b in 0..n {
                                let cab = c_row[b] * rng.log_normal(mu_c, contact_entry_rel_sd)?;
                                k_row[b] = pref_a * cab * inv_col[b];
                            }
                        } else {
                            for b in 0..n {
                                k_row[b] = pref_a * c_row[b] * inv_col[b];
                            }
                        }
                    }
                    *out_rho =
                        crate::linalg::spectral_radius_in_place(&mut k_buf, n, &mut hess_work)?;
                }
                Ok(())
            }));
        }

        for h in handles {
            match h.join() {
                Ok(res) => thread_errs.push(res),
                Err(_) => thread_errs.push(Err(EpidemicError::ConvergenceFailure {
                    algorithm: "ngm::estimate_ngm_r0_uncertainty_parallel worker panicked",
                    iterations: 0,
                    residual: f64::NAN,
                })),
            }
        }
    });

    for res in thread_errs {
        res?;
    }

    let mut stats = crate::linalg::WelfordStats::new();
    for &r_draw in &draws {
        stats.push(r_draw)?;
    }
    draws.sort_by(f64::total_cmp);

    let mc_se = stats.sample_std().unwrap_or(0.0);
    let ci95_lower = crate::linalg::quantile_sorted(&draws, 0.025)?;
    let ci95_upper = crate::linalg::quantile_sorted(&draws, 0.975)?;

    let se_ref = if analytic_se > 0.0 {
        analytic_se
    } else {
        mc_se
    };
    let (wald_z, p_val) = if se_ref > 0.0 {
        let z = (r0 - 1.0) / se_ref;
        let p = (2.0 * crate::special::normal_sf(z.abs())?).clamp(0.0, 1.0);
        (z, p)
    } else {
        (0.0, if (r0 - 1.0).abs() == 0.0 { 1.0 } else { 0.0 })
    };

    Ok(NgmUncertaintyResult {
        r0_point: r0,
        analytic_se,
        monte_carlo_se: mc_se,
        ci95_lower,
        ci95_upper,
        wald_z_gt_one: wald_z,
        p_value_eq_one: p_val,
    })
}

/// Propagates parameter uncertainty `(q_rel_sd, gamma_rel_sd, contact_entry_rel_sd)` through the
/// Next-Generation Matrix via exact Caswell sensitivity derivatives (analytic delta method) and
/// independent log-normal Monte Carlo resampling.
pub fn estimate_ngm_r0_uncertainty(
    params: &AgeSeirvParams,
    q_rel_sd: f64,
    gamma_rel_sd: f64,
    contact_entry_rel_sd: f64,
    num_samples: usize,
    seed: u64,
) -> Result<NgmUncertaintyResult> {
    estimate_ngm_r0_uncertainty_parallel(
        params,
        q_rel_sd,
        gamma_rel_sd,
        contact_entry_rel_sd,
        num_samples,
        seed,
        0,
    )
}

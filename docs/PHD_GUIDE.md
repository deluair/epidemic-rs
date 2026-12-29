# PhD Econometrics & Structural Modeling Guide (`epidemic-rs`)

A practitioner's guide to identification, estimation, finite-sample inference, diagnostic verification, and cross-language migration using `epidemic-rs` (crate `epidemic-core`, CLI binary `epidemic`).

Every equation below matches the exact IEEE-754 `f64` implementation in `crates/epidemic-core/src/` and the full mathematical derivation in [`MATH_SPEC.md`](MATH_SPEC.md). Every empirical and Monte Carlo number in Sections 4 and 6 was reproduced directly by:

```bash
cargo run --release --example phd_replication
```

---

## 1. Reproducibility & Numerical Guarantees

`epidemic-rs` is built for archival PhD replication packages:

- **Zero external dependencies:** `crates/epidemic-core/Cargo.toml` has an empty `[dependencies]` table; `epidemic-cli` depends solely on `epidemic-core`. No BLAS, LAPACK, OpenMP, Python, or R runtime is required to build or execute.
- **Safe, strict `f64` arithmetic:** `#![deny(unsafe_code)]`, zero `unwrap()`/`expect()` calls in library code, Neumaier compensated summation for long convolutions/reductions, Welford single-pass variance with exact $n - 1$ DOF correction, and Hyndman–Fan Type 7 quantiles.
- **Thread-count-invariant determinism:** Parallel ensembles, bootstraps, and permutation tests seed each draw independently via `SplitMix64` $\to$ `Xoshiro256PlusPlus::from_stream(master_seed, draw_id)` inside `std::thread::scope`, guaranteeing bit-for-bit identical output regardless of core count.
- **Local-only verification:** Zero `.github/workflows/` files. Run `bash scripts/verify.sh` to enforce formatting, `clippy -D warnings`, and the full release test suite.

---

## 2. Exact Equations & Implemented Estimators

### 2.1 Renewal Equation, Cori et al. (2013) Bayesian $R_t$, and Frequentist QMLE

Module: `epidemic_core::epiestim`.

Given daily incidence $I_0, \dots, I_{T-1} \ge 0$ and a discrete shifted-Gamma serial interval PMF $w = (w_1, \dots, w_S)$ ($\sum_{s=1}^S w_s = 1$, $w_0 = 0$; Cori et al., 2013, Web Appendix 11), daily total infectiousness is:

$$\Lambda_t = \sum_{s=1}^{\min(t, S)} I_{t-s} \, w_s, \qquad (\Lambda_0 = 0).$$

Over a window $[t_1, t_2]$ of length $W = t_2 - t_1 + 1$ ($t_1 \ge 1$):

1. **Exact Conjugate Bayesian Gamma Posterior (`estimate_rt_parallel`):**
   Assuming $I_u \mid I_{0..u-1}, R \sim \operatorname{Poisson}(R \Lambda_u)$ and prior $R \sim \operatorname{Gamma}(a_0, \text{rate} = b_0)$ (default $\mu_0 = 5.0, \sigma_0 = 5.0 \implies a_0 = 1.0, b_0 = 0.2$):
   $$R \mid I_{0..t_2} \sim \operatorname{Gamma}(a_{\mathrm{post}}, \text{rate} = b_{\mathrm{post}}), \qquad a_{\mathrm{post}} = a_0 + \sum_{u=t_1}^{t_2} I_u, \quad b_{\mathrm{post}} = b_0 + \sum_{u=t_1}^{t_2} \Lambda_u.$$
   Exact posterior moments and tail probability:
   $$\mathbb{E}[R \mid I] = \frac{a_{\mathrm{post}}}{b_{\mathrm{post}}}, \quad \operatorname{SD}(R \mid I) = \frac{\sqrt{a_{\mathrm{post}}}}{b_{\mathrm{post}}}, \quad \operatorname{CV} = \frac{1}{\sqrt{a_{\mathrm{post}}}}, \quad P(R > 1 \mid I) = Q(a_{\mathrm{post}}, b_{\mathrm{post}}).$$
   Equal-tailed credible intervals invert $P(a_{\mathrm{post}}, b_{\mathrm{post}} r) = p$ via safeguarded Halley iteration (`special::gamma_quantile`).

2. **Uncertain Serial Interval Mixture (`estimate_rt_uncertain_si_parallel`):**
   Draws $M_{\mathrm{si}}$ pairs $(\mu_{\mathrm{si}}^{(m)}, \sigma_{\mathrm{si}}^{(m)})$ from truncated normal hyperpriors and forms the equally weighted Gamma mixture $\frac{1}{M_{\mathrm{si}}}\sum_{m=1}^{M_{\mathrm{si}}} \operatorname{Gamma}(a_{\mathrm{post}}, b_{\mathrm{post}}^{(m)})$, computing exact total-variance moments and deterministic mixture-CDF quantiles.

3. **Poisson QMLE with Robust & Cluster Variance Estimators (`estimate_renewal_qmle_parallel`):**
   The canonical Poisson quasi-log-likelihood score $\sum_{u=t_1}^{t_2} (I_u - R \Lambda_u) = 0$ yields the exact ratio estimator:
   $$\hat{R} = \frac{\sum_{u=t_1}^{t_2} I_u}{\sum_{u=t_1}^{t_2} \Lambda_u}, \qquad u_t = I_t - \hat{R} \Lambda_t.$$
   Four standard errors are reported simultaneously:
   $$\begin{aligned}
   \mathrm{SE}_{\mathrm{analytic}} &= \frac{\sqrt{\sum I_t}}{\sum \Lambda_t}, &
   \mathrm{SE}_{\mathrm{QP}} &= \sqrt{\hat{\phi}} \, \mathrm{SE}_{\mathrm{analytic}}, \qquad \hat{\phi} = \frac{1}{N_{\mathrm{pos}} - 1} \sum_{\hat{\mu}_t > 0} \frac{u_t^2}{\hat{R}\Lambda_t}, \\
   \mathrm{SE}_{\mathrm{HC1}} &= \frac{\sqrt{\frac{N}{N-1} \sum_{t=t_1}^{t_2} u_t^2}}{\sum \Lambda_t}, &
   \mathrm{SE}_{\mathrm{cluster}} &= \frac{\sqrt{\frac{G}{G-1} \sum_{g=1}^{G} \left(\sum_{t \in g} u_t\right)^2}}{\sum \Lambda_t}.
   \end{aligned}$$
   Optional nonparametric pairs (or cluster-block) bootstrap computes `se_bootstrap` and `bootstrap_ci95`.

4. **Structural Regime-Change Tests (`test_rt_regime_change_parallel`):**
   Tests $H_0: R_{\mathrm{pre}} = R_{\mathrm{post}}$ across disjoint windows with $\Delta\hat{R} = \hat{R}_{\mathrm{post}} - \hat{R}_{\mathrm{pre}}$:
   - **Poisson LRT ($\chi^2_1$):** $\mathrm{LR} = 2\left[I_{\mathrm{pre}} \ln(\hat{R}_{\mathrm{pre}}/\hat{R}_{\mathrm{pool}}) + I_{\mathrm{post}} \ln(\hat{R}_{\mathrm{post}}/\hat{R}_{\mathrm{pool}})\right]$.
   - **Robust HC1 Wald:** $z_{\mathrm{HC1}} = \Delta\hat{R} / \sqrt{\mathrm{SE}_{\mathrm{HC1,pre}}^2 + \mathrm{SE}_{\mathrm{HC1,post}}^2}$.
   - **Monte Carlo Pair Permutation:** Shuffles $(I_t, \Lambda_t)$ across pooled windows with Phipson–Smyth correction $p = (\text{exceed} + 1)/(\text{valid} + 1)$. See Section 4.2 for a critical exponential-growth caveat.

---

### 2.2 Early Exponential Growth Rate & Wallinga–Lipsitch $\mathcal{R}_0$

Module: `epidemic_core::compartmental::estimate_exponential_growth_rate_parallel`.

Fits the centered log-linear regression on strictly positive early incidence ($I_t > 0$):
$$\ln(I_t) = \alpha + r t + \varepsilon_t, \qquad \text{doubling time } T_d = \frac{\ln 2}{\hat{r}}.$$
Returns homoskedastic OLS (`df = n - 2`), White HC1 (`n / (n - 2)`), optional cluster-robust, and pairs-bootstrap SEs, $R^2$, adjusted $R^2$, and the Durbin–Watson statistic $\mathrm{DW} = \frac{\sum_{k=2}^n (\hat{e}_k - \hat{e}_{k-1})^2}{\sum_{k=1}^n \hat{e}_k^2}$. When SEIR transition rates $(\sigma, \gamma)$ are supplied, reports the exact Wallinga–Lipsitch mapping and delta-method HC1 standard error:
$$\hat{\mathcal{R}}_0^{\mathrm{WL}} = \left(1 + \frac{\hat{r}}{\sigma}\right)\left(1 + \frac{\hat{r}}{\gamma}\right).$$

---

### 2.3 Age-Stratified POLYMOD SEIR-V & Exact NGM Spectral Analysis

Modules: `epidemic_core::compartmental`, `epidemic_core::ngm`.

For $A$ age strata (canonical $A = 16$: `0-4`, ..., `75+`), the $8A$-dimensional ODE tracks $(S_a, V_a, E_a, E_a^V, I_a, I_a^V, R_a, D_a)$ integrated via Dormand–Prince RK45 with Shampine quartic dense output. Survey contact matrices $C^{\mathrm{raw}}$ are reciprocity-adjusted via Arregui et al. (2018):
$$C_{a,b} = \frac{N_a C_{a,b}^{\mathrm{raw}} + N_b C_{b,a}^{\mathrm{raw}}}{2 N_a}.$$
By Sylvester's nonzero eigenvalue theorem (Diekmann, Heesterbeek & Roberts, 2010), the nonzero spectrum of the $4A \times 4A$ large-domain NGM $K_L = F V^{-1}$ equals that of the $A \times A$ small-domain NGM:
$$(K_S)_{a,b} = \left[S_a^* + (1 - \mathrm{ve}_S)(1 - \mathrm{ve}_I) V_a^*\right] \frac{q \, u_a \, C_{a,b}}{\tilde{N}_b \, \gamma_b}, \qquad \mathcal{R}_0 = \rho(K_S(N, 0)).$$
Shifted inverse iteration gives right/left Perron eigenvectors ($K_S v = \rho v$, $K_S^T w = \rho w$, $\|v\|_1 = 1$, $w^T v = 1$), exact Caswell sensitivities $\partial \mathcal{R}_0 / \partial (K_S)_{a,b} = w_a v_b$, elasticities $E_{a,b} = ((K_S)_{a,b}/\mathcal{R}_0) w_a v_b$ ($\sum_{a,b} E_{a,b} = 1$), and exact transmissibility calibration $q^* = \mathcal{R}_0^{\mathrm{target}} / \rho(K_S|_{q=1})$. `estimate_ngm_r0_uncertainty_parallel` compares first-order Caswell delta-method SEs against log-normal Monte Carlo resampling.

---

### 2.4 Eichenbaum, Rebelo & Trabandt (2021, *RFS*) Epi-Macro Equilibrium

Module: `epidemic_core::ert_macro`.

In discrete weekly time $t = 0, \dots, H-1$, households ($j \in \{s, i, r\}$) maximize $\sum_{t=0}^{\infty} \beta^t [\bar{u} + \ln(c_t^j) - \frac{\theta}{2}(n_t^j)^2]$ subject to $(1+\mu_t) c_t^j = A \phi^j n_t^j + \Gamma_t$ ($\phi^s = \phi^r = 1$, $\phi^i = \phi$), with balanced-budget rebate $\Gamma_t = \mu_t (S_t C_t^s + I_t C_t^i + R_t C_t^r)/(S_t + I_t + R_t)$. Susceptibles internalize their own infection probability:
$$\tau_t = \pi_1 c_t^s (I_t C_t^i) + \pi_2 n_t^s (I_t N_t^i) + \pi_3 I_t,$$
while ignoring the externality imposed on other susceptibles (and any healthcare-congestion mortality term $\pi_d(I_t) = \pi_{d0} + \kappa I_t^2$). The strictly concave susceptible labor FOC is solved in closed form via a cancellation-free quadratic (Citardauq form). Equilibrium is computed by forward–backward Bellman shooting accelerated by Type-II Anderson acceleration (`tol = 1e-12`). Welfare is reported as $W_0 = S_0 U_0^s + I_0 U_0^i + R_0 U_0^r$ and permanent consumption-equivalent change:
$$\lambda_{\mathrm{CE}} = \exp\!\big((1 - \beta)(W_0 - U_{ss}^r)\big) - 1.$$
Simple infection-proportional containment sets $\mu_t = \alpha_{\mathrm{tax}} I_t^{\mathrm{LF}}$ and maximizes $W_0(\alpha_{\mathrm{tax}})$ via parallel grid search plus golden-section refinement (`optimize_ert_proportional_containment_parallel`).

---

### 2.5 Optimal Age-Targeted Vaccine Allocation

Module: `epidemic_core::vaccine_opt`.

Minimizes $J(v)$ over the capped simplex $\mathcal{C} = \{v \in \mathbb{R}^A : 0 \le v_a \le u_a,\; \sum_{a=0}^{A-1} v_a \le B\}$ for five objectives (`MinimizeDeaths`, `MinimizeYll`, `MinimizeInfections`, `MinimizeReff`, `MinimizeEconomicLoss`). Dynamic ODE gradients are computed in **one** backward adjoint integration $\dot{\psi} = -(\partial f/\partial y)^T \psi$ over the forward Shampine dense-output trajectory:
$$\frac{\partial J}{\partial v_a} = \psi_{V_a}(0) - \psi_{S_a}(0).$$
Multi-start (`Uniform`, `OldestFirst`, `HighestContactFirst`) Barzilai–Borwein projected gradient descent with Armijo backtracking uses exact $O(A \log A)$ piecewise-linear capped-simplex projection (`project_capped_simplex`) and checks the KKT stationarity residual $\|\Pi_{\mathcal{C}}(v - \nabla J(v)) - v\|_\infty$.

---

## 3. Identification Assumptions

| Module / Estimator | Key Identifying Assumptions | Observable Implication / Test | Failure Mode & Remedy |
| --- | --- | --- | --- |
| **Renewal $R_t$ (Bayesian & QMLE)** | (1) Known, time-invariant serial interval $w_s$; (2) constant reporting fraction $\rho_t = \rho$ across $[t-S, t]$; (3) closed population (no unmodeled imported cases); (4) piecewise-constant $R_t$ inside window $W$; (5) for analytic/Bayesian CIs, conditional Poisson equidispersion $\operatorname{Var}(I_t \mid \mathcal{F}_{t-1}) = R_t \Lambda_t$. | Test equidispersion via `dispersion_phi` & `overdispersion_p_value`. Compare fixed-SI vs `uncertain_si` interval widths. Check `low_incidence_warning` (`CV > 0.3`). | Superspreading ($\phi > 1$) collapses analytic/Bayesian coverage (Section 4.1) $\to$ use Quasi-Poisson or HC1 SEs. Changing test capacity biases $\hat{R}_t$ toward test-growth rate $\to$ use hospitalizations/deaths or adjust by positivity. |
| **Regime-Change Tests (`test_rt_regime_change`)** | (1) Sharp, known break between disjoint `pre_window` and `post_window`; (2) no anticipatory behavior or contemporaneous confounder shifting transmission; (3) constant SI across regimes; (4) for LRT, equidispersion ($\phi = 1$); (5) for pair permutation, approximate stationarity in $\Lambda_t$ scale across windows. | Inspect `dispersion_phi` in both windows separately and inspect the trajectory of $\Lambda_t$. | Under $\phi > 1$, LRT rejects far too often (Section 4.2). Under rapid exponential growth, unstudentized pair permutation over-rejects severely (Section 4.2) $\to$ rely on **HC1 Wald** (`p_value_wald_sandwich`). |
| **Exponential Growth & Wallinga–Lipsitch** | (1) Log-linear growth regime with negligible susceptible depletion ($S_t / N \approx 1$); (2) known mean latent/infectious rates $(\sigma, \gamma)$; (3) i.i.d. errors for OLS SEs. | High $R^2$ over the window, linear residual plot, Durbin–Watson near `2.0`. | Smooth ODE waves induce severe positive autocorrelation (`DW << 2`, e.g. `0.172` in `scale.csv`) $\to$ use HC1 / cluster / block-bootstrap SEs and shorten or center the window on the true exponential phase. |
| **NGM & POLYMOD SEIR-V** | (1) Homogeneous mixing *within* each age stratum; (2) survey contact matrix reflects current-period behavior and satisfies physical reciprocity $N_a C_{a,b} = N_b C_{b,a}$; (3) leaky vaccine mechanism $(\mathrm{ve}_S, \mathrm{ve}_I, \mathrm{ve}_D)$ constant over horizon; (4) well-mixed initial disease-free state. | Small- vs large-domain identity $|\rho(K_S) - \rho(K_L)| < 10^{-12}$; Caswell elasticity sum $= 1.0$; mass conservation drift $\Delta_{\mathrm{cons}} \approx 10^{-15}$. | Behavioral adaptation breaks fixed-$C$ counterfactuals $\to$ combine with ERT behavioral equilibrium or time-varying contact scaling. |
| **ERT (2021) Epi-Macro** | (1) Rational expectations over aggregate epidemic path $(I_t, C_t^i, N_t^i)$; (2) representative household per health state; (3) competitive linear labor market ($w_t = A$); (4) transmission shares $(s_c, s_n, s_o)$ identified from external contact/mobility studies; (5) balanced-budget lump-sum rebate of $\mu_t$. | Maximum Euler/FOC/budget residual `< 1e-12`; resource feasibility $C_t = Y_t$; convergence of forward–backward shooting. | Misspecified $\pi_1, \pi_2$ shares or mortality congestion $\kappa$ materially change optimal tax slope $\alpha^*$ $\to$ report sensitivity grids over $(\kappa, s_c, s_n, \mathrm{CFR})$. |
| **Vaccine Optimization** | (1) Fixed transmission parameters & contact matrix over horizon $T$; (2) instantaneous day-0 shift $S_a(0) - v_a, V_a(0) + v_a$ (or specified piecewise rollout); (3) planner's welfare weights ($1$, $e_a$, or $\mathrm{VSL}_a$) reflect normative objective. | KKT residual $\|\Pi_{\mathcal{C}}(v - \nabla J(v)) - v\|_\infty \le 10^{-7}$; verify adjoint gradient against central finite differences. | Non-convexity of nonlinear ODE objectives $\to$ keep `multi_start: true` (`Uniform`, `OldestFirst`, `HighestContactFirst`). Check whether the optimal policy is a corner solution (e.g., `Oldest-First` when IFR gradient dominates YLL weights). |

---

## 4. Common Pitfalls & Verified Remedies

Every pitfall below is backed by the live Monte Carlo and empirical runs of `examples/phd_replication.rs` (Section 6).

### 4.1 Ignoring Overdispersion (Superspreading) in Renewal $R_t$ Inference
**Pitfall:** Reporting Cori et al. (2013) Bayesian 95% credible intervals or analytic Poisson Wald CIs without checking `dispersion_phi`.  
**Monte Carlo Evidence (Table 1, $R_{\mathrm{true}} = 1.35$, $M = 1{,}000$):** Under equidispersed Poisson data ($\phi = 1.0$), every estimator achieves ~94–96% coverage. Under moderate Gamma-Poisson superspreading ($\phi = 3.0$), **analytic Poisson coverage collapses to `0.719–0.730` and Cori Bayesian 95% CrI coverage collapses to `0.722–0.730`**—missing the true $R_t$ more than one-quarter of the time even at $W = 120$ days!  
**Remedy:** Always inspect `qmle.dispersion_phi` and `qmle.overdispersion_p_value`. When $\hat{\phi} > 1$ is rejected against $1$, report **Quasi-Poisson (`0.922–0.944`)** or **HC1 Sandwich (`0.911–0.933`)** intervals (both use Student-$t_{W-1}$ critical values).

### 4.2 Unverified Regime-Change Test Choice: LRT Size Distortion & Exponential-Growth Permutation Inflation
**Pitfall:** Treating Poisson LRT (`p_value_lrt`) or raw pair-permutation (`p_value_permutation`) as universally exact under all epidemic phases.  
**Monte Carlo Evidence (Table 2, $\Delta R = 0.00$, $R_{\mathrm{pre}} = R_{\mathrm{post}} = 1.40$, $\alpha = 0.05$, $M = 400$):**
- **Poisson LRT** is accurate under $\phi = 1.0$ (`0.033–0.055`), but under $\phi = 3.0$ its empirical Type-I error explodes to **`0.242` ($W=14$), `0.315` ($W=30$), and `0.263` ($W=60$)**—a 5–6× false-positive rate!
- **Unstudentized pair permutation** (as implemented in `test_rt_regime_change_parallel`, which shuffles raw $(I_t, \Lambda_t)$ pairs) suffers **severe Type-I inflation during rapid exponential growth** even under pure Poisson data: `0.100` ($W=14$), `0.220` ($W=30$), and **`0.670` ($W=60$)** at $\phi = 1.0$ (`0.070`, `0.302`, `0.708` at $\phi = 3.0$). Why? Because $\Lambda_t$ grows exponentially, `pre` has tiny infectiousness (high variance of $\hat{R}_{\mathrm{pre}}$) while `post` has massive infectiousness (tiny variance of $\hat{R}_{\mathrm{post}}$). Shuffling mixes large late pairs into *both* permuted halves, shrinking the permuted null variance exponentially relative to the true sampling variance of $\hat{R}_{\mathrm{post}} - \hat{R}_{\mathrm{pre}}$.
- **HC1 Sandwich Wald** stays remarkably well-calibrated across both regimes: **`0.052–0.060`** ($\phi = 1.0$) and **`0.062–0.090`** ($\phi = 3.0$).

**Remedy:** For regime-change hypothesis tests during growing or declining phases, **lead with `p_value_wald_sandwich`**, report `dispersion_phi` for both windows, and reserve unstudentized pair permutation for near-stationary endemic windows ($R_t \approx 1$).

### 4.3 Serial Interval Misspecification & False Precision
**Pitfall:** Reporting fixed-SI Cori 95% credible intervals as total uncertainty when $(\mu_{\mathrm{si}}, \sigma_{\mathrm{si}})$ are estimated from small contact-tracing samples.  
**Empirical Evidence (Part 2C, `scale.csv`):** At the Wave-1 peak window (`2020-06-17`), fixed-SI `estimate_rt_parallel` gives width `0.0156` (`[1.0648, 1.0804]`), while `estimate_rt_uncertain_si_parallel` ($s_\mu = 0.5, s_\sigma = 0.4$) yields width **`0.0385`** (`[1.0537, 1.0922]`)—**2.47× wider**.  
**Remedy:** Always report an `uncertain_si` sensitivity row alongside fixed-SI estimates.

### 4.4 Residual Autocorrelation in Early Growth Regressions
**Pitfall:** Using OLS SEs on log-linear incidence regressions when cases come from a smooth epidemic wave or show weekly reporting cycles.  
**Empirical Evidence (Part 2C, `scale.csv`, days 3–37):** `DW = 0.172` (extreme positive serial correlation); `SE_HC1 = 0.00263` and `SE_boot = 0.00266` are both **17% larger** than `SE_OLS = 0.00225`.  
**Remedy:** Pass day-of-week or weekly block `cluster_ids` when weekly reporting periodicity is present, and always report `durbin_watson`, `se_sandwich_hc1`, and `se_bootstrap`.

### 4.5 Skipping Reciprocity Symmetrization or Forgetting `--demographics`
**Pitfall:** Passing raw asymmetric POLYMOD survey matrices directly into `AgeSeirvParams`, or running `epidemic parity` / `epidemic bench` without `--demographics`.  
**Remedy:** Always apply `polymod_reciprocity_adjust(&raw_c, &pop)?` so $N_a C_{a,b} = N_b C_{b,a}$. In CLI commands, pass `--demographics benchmarks/data/demographics_cdc_16.csv` for exact cross-engine parity against Python/R/Stata (otherwise the CLI uses built-in US ACS 16-age shares).

### 4.6 Unchecked Convergence & Optimization Grid Bounds
**Pitfall:** Publishing ERT policy optima or vaccine allocations without checking `max_euler_residual`, `kkt_residual`, or whether `alpha*` hit the search ceiling `max_slope`.  
**Empirical Evidence (Part 2B):** Under $\kappa = 0$, the proportional tax optimum is an interior solution (`alpha* = 12.259`, peak $\mu_t = 77.86\%$, Euler residual `8.51e-15`). Under severe congestion ($\kappa = 0.90$), raising `max_slope` from `8.0` to `25.0` still binds at the upper bound (`alpha* = 25.000`, peak $\mu_t = 135.28\%$), signaling that even steeper suppression or a non-linear containment schedule is welfare-improving.  
**Remedy:** Always print `alpha*` alongside `max_slope` and inspect `max_euler_residual < 1e-12` and `kkt_residual <= 1e-7`.

---

## 5. Diagnostic Interpretation Guide

| Diagnostic Field | Module | Healthy Benchmark | Action if Violated |
| --- | --- | --- | --- |
| `dispersion_phi` ($\hat{\phi}$) | `epiestim` | $\approx 1.0$ (`overdispersion_p_value > 0.05`) | If $\hat{\phi} > 1.5$ and $p < 0.05$, switch to `se_quasi_poisson` / `se_sandwich_hc1`; distrust analytic Poisson CIs, Bayesian CrIs, and LRT. |
| `cv` & `low_incidence_warning` | `epiestim` | `cv <= 0.30`, warning `false` | Widen estimation window `window_size` (e.g., 7 $\to$ 14 d) or flag early/late sparse periods as low-information. |
| `durbin_watson` ($\mathrm{DW}$) | `compartmental` | $1.5 \le \mathrm{DW} \le 2.5$ | If $\mathrm{DW} < 1.0$, report HC1/cluster/block-bootstrap SEs; verify the sample covers strictly the exponential phase. |
| `|rho(K_S) - rho(K_L)|` | `ngm` | $< 10^{-12}$ | Non-zero gap indicates invalid transition matrix $V$ or mismatched susceptibility/population vectors. |
| `sum(elasticity)` | `ngm` | $1.000000000000$ | Exact Euler homogeneity theorem check on Caswell elasticities; deviation $> 10^{-10}$ implies non-simple dominant eigenvalue or numerical issue. |
| `max_conservation_drift` | `compartmental` | $< 10^{-12}$ | Tighten `Rk45Config::{rtol, atol}` (e.g., `1e-9, 1e-11`); check for stiff hazards. |
| `max_euler_residual` | `ert_macro` | $< 10^{-12}$ | Increase `max_iter` or lower `damping` (e.g., `0.3`) in `ErtSolverConfig`; verify parameter positivity. |
| `consumption_equivalent_loss` | `ert_macro` | Negative during epidemic | Compare differences $\exp((1-\beta)(W_{\mathrm{policy}} - W_{\mathrm{LF}})) - 1$ for policy welfare gains in % permanent consumption. |
| `kkt_residual` | `vaccine_opt` | $\le 10^{-7}$ (optimal), $> 0$ (suboptimal heuristic) | If `optimal.kkt_residual` is large, increase `max_iter`, tighten ODE tolerances, and verify `multi_start: true`. |
| `p_value_wald_sandwich` vs `p_value_lrt` vs `p_value_permutation` | `epiestim` | Agree closely when $\hat{\phi} \approx 1$ and $\Lambda_t$ is stationary | Prefer `p_value_wald_sandwich` whenever $\hat{\phi} \ne 1$ or $\Lambda_t$ trends exponentially. |

---

## 6. Worked Replication Walkthrough & Verified Results

Run the full self-contained study (Part 1 Monte Carlo + Part 2 CDC-anchored policy analysis + 3 ready-to-compile LaTeX `booktabs`/`threeparttable` tables):

```bash
cargo run --release --example phd_replication
```

Measured runtime on 16 threads: **3.60 s total** (`Part 1`: `3.05 s`, `Part 2`: `0.55 s`).

### 6.1 Table 1 Summary — Finite-Sample Coverage & RMSE ($R_{\mathrm{true}} = 1.35$, $M = 1{,}000$)

| $\phi$ | $W$ | QMLE Bias | QMLE RMSE | $\overline{\hat{\phi}}$ | Analytic 95% | Quasi-P 95% | HC1 95% | Bayes RMSE | Bayes 95% CrI |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | 14 | -0.0087 | 0.0673 | 1.00 | 0.949 | 0.949 | 0.947 | 0.0668 | 0.947 |
| 1.0 | 30 | -0.0023 | 0.0338 | 1.01 | 0.944 | 0.939 | 0.939 | 0.0337 | 0.948 |
| 1.0 | 60 | -0.0005 | 0.0110 | 1.00 | 0.956 | 0.960 | 0.948 | 0.0110 | 0.955 |
| 1.0 | 120 | -0.0001 | 0.0014 | 1.00 | 0.961 | 0.959 | 0.952 | 0.0014 | 0.961 |
| 3.0 | 14 | -0.0205 | 0.1300 | 3.05 | **0.726** | 0.925 | 0.926 | 0.1287 | **0.725** |
| 3.0 | 30 | -0.0139 | 0.0717 | 3.00 | **0.721** | 0.944 | 0.932 | 0.0710 | **0.726** |
| 3.0 | 60 | -0.0072 | 0.0617 | 2.96 | **0.719** | 0.922 | 0.911 | 0.0569 | **0.722** |
| 3.0 | 120 | -0.0001 | 0.0031 | 2.99 | **0.730** | 0.943 | 0.933 | 0.0031 | **0.730** |

### 6.2 Table 2 Highlights — Empirical Size ($\Delta R = 0$) & Power ($\Delta R = -0.20$, $\alpha = 0.05$, $M = 400$)

| $\phi$ | $W$ | Size: LRT ($\Delta R=0$) | Size: HC1 Wald | Size: Perm | Power: LRT ($\Delta R=-0.20$) | Power: HC1 Wald | Power: Perm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | 14 | 0.055 | 0.060 | 0.100 | 0.728 | 0.710 | 0.710 |
| 1.0 | 30 | 0.033 | 0.060 | 0.220 | 1.000 | 0.998 | 1.000 |
| 1.0 | 60 | 0.037 | 0.052 | **0.670** | 1.000 | 1.000 | 1.000 |
| 3.0 | 14 | **0.242** | 0.062 | 0.070 | 0.610 | 0.297 | 0.338 |
| 3.0 | 30 | **0.315** | 0.090 | **0.302** | 0.920 | 0.815 | 0.870 |
| 3.0 | 60 | **0.263** | 0.070 | **0.708** | 1.000 | 0.998 | 1.000 |

### 6.3 Part 2A — CDC-Anchored 16-Age-Group POLYMOD SEIR-V & Vaccine Optimization

Source: `benchmarks/data/demographics_cdc_16.csv` ($N = 1{,}000{,}000$, $\mathcal{R}_0 = 2.50$, 25% dose budget, 85% uptake cap, $\mathrm{VE} = (0.80, 0.50, 0.90)$, $T = 365$ d).

- **NGM Identity:** $16 \times 16$ small-domain vs $64 \times 64$ large-domain $|\rho(K_S) - \rho(K_L)| = 4.44 \times 10^{-16}$; Caswell elasticity sum $= 1.000000000000$.
- **NGM Uncertainty (500 draws, `q=0.05, gamma=0.03, C=0.05`):** $\mathrm{SE}_{\mathrm{analytic}} = 0.1280$, $\mathrm{SE}_{\mathrm{MC}} = 0.1283$, 95% CI `[2.2569, 2.7745]`, $z(H_0: \mathcal{R}_0 = 1) = 11.72$.

| Objective / Strategy | Deaths | YLL | Infections | $R_{\mathrm{eff}}(v)$ | KKT Res. | Deaths Saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No Vaccine | 5,948.0 | 85,164.2 | 807,665 | 2.4998 | `4.89e-2` | 0.0% |
| Uniform (pro-rata) | 3,281.0 | 49,066.0 | 577,767 | 1.9372 | `2.26e-2` | 44.8% |
| Oldest-First | 993.2 | 21,942.2 | 661,854 | 2.4085 | `1.46e-11` | 83.3% |
| Highest-Contact | 4,404.3 | 61,992.7 | 525,750 | 1.7361 | `2.09e-2` | 26.0% |
| **Adjoint-Optimal (`MinimizeDeaths`)** | **993.2** | 21,942.2 | 661,854 | 2.4085 | `0.00e0` | **83.3%** |
| **Adjoint-Optimal (`MinimizeYll`)** | **993.2** | **21,942.2** | 661,854 | 2.4085 | `0.00e0` | **83.3%** |
| **Adjoint-Optimal (`MinimizeInfections`)** | 4,290.7 | 60,065.5 | **519,327** | **1.6863** | `2.27e-8` | 27.9% |

*Economic takeaway:* Because the empirical respiratory IFR gradient spans four orders of magnitude (`0.00002` to `0.1150`) while remaining life expectancy spans `< 10×` (`76.5` to `8.2` yr), both `MinimizeDeaths` and `MinimizeYll` coincide with `Oldest-First` (`75+`, `70-74`, `60-64`, `55-59` at 85%). By contrast, `MinimizeInfections` reallocates doses to high-contact working-age/teen strata (`40-44` at 85%, `35-39` at 85%, `15-19` at 61%, `45-49` at 53%), beating `Highest-Contact` on both infections (`-6,423`) and deaths (`-113.7`).

### 6.4 Part 2B — ERT (2021, *RFS*) Weekly Epi-Macro Equilibrium ($H = 250$ weeks)

| Scenario | Peak $I_t$ (%) | Final Deaths (%) | Trough $\hat{C}_t$ (%) | $W_0$ | $\lambda_{\mathrm{CE}}$ (%) | $\alpha^*$ | Peak $\mu_t$ (%) | Euler Res. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-behavior SIR ($\kappa=0$) | 7.253 | 0.3073 | -1.60 | 8279.466 | -1.9608 | — | — | `0.00e0` |
| Laissez-faire ($\kappa=0$) | 6.351 | 0.2887 | -11.94 | 8280.726 | -1.8638 | — | — | `2.71e-15` |
| Optimal tax ($\kappa=0$) | 3.881 | 0.2470 | -30.27 | 8282.607 | -1.7189 | 12.259 | 77.86 | `8.51e-15` |
| Congestion LF ($\kappa=0.90$) | 5.411 | 0.4710 | -23.66 | 8265.320 | -3.0431 | — | — | `2.46e-15` |
| Congestion opt. tax ($\kappa=0.90$) | 2.792 | 0.2766 | -39.15 | 8278.300 | -2.0504 | 25.000\* | 135.28 | `2.69e-14` |

\* Bound at `max_slope = 25.0`. Optimal proportional containment gains **`+0.1477%` CE** over laissez-faire at $\kappa = 0$ and **`+1.0238%` CE** at $\kappa = 0.90$ (cutting congestion deaths from `0.4710%` to `0.2766%`, a **41.3%** reduction).

### 6.5 Part 2C — Surveillance & NPI Regime-Change (`benchmarks/data/scale.csv`, $T = 500$ d)

- **Early growth `[3..=37]` (`2020-03-04` to `2020-04-07`):** $\hat{r} = 0.09042\,\mathrm{day}^{-1}$ (`SE_OLS = 0.00225`, `SE_HC1 = 0.00263`, `SE_boot = 0.00266`), $R^2 = 0.9799$, `DW = 0.172`, doubling time `7.67` d, Wallinga–Lipsitch $\hat{\mathcal{R}}_0 = 2.371$ (`SE_HC1 = 0.048`).
- **Peak window `[102..=108]` (`2020-06-17`):** fixed-SI $R_t = 1.0726$ `[1.0648, 1.0804]` (width `0.0156`); uncertain-SI $R_t = 1.0739$ `[1.0537, 1.0922]` (width `0.0385`).
- **Final window `[493..=499]` (`2021-07-13`):** fixed-SI $R_t = 0.9313$ `[0.9157, 0.9471]` (width `0.0313`); uncertain-SI $R_t = 0.9304$ `[0.9097, 0.9528]` (width `0.0431`).
- **Regime change (`[8..=37]` vs `[123..=152]`):** $\hat{R}_{\mathrm{pre}} = 1.3859$ ($\hat{\phi} = 6.82$, $p_{\mathrm{disp}} = 4.659 \times 10^{-27}$) vs $\hat{R}_{\mathrm{post}} = 0.8634$ ($\hat{\phi} = 5.31$, $p_{\mathrm{disp}} = 5.593 \times 10^{-19}$); $\Delta\hat{R} = -0.5225$ (ratio `0.623`), `SE_HC1 = 0.0270`, $z_{\mathrm{HC1}} = -19.36$ ($p = 1.658 \times 10^{-83}$), LRT $\chi^2_1 = 3637.29$, $p_{\mathrm{perm}} = 0.0010$. Notice $\hat{\phi} > 5$ in both windows—another live illustration of why HC1 Wald is mandatory over naive Poisson LRT.

---

## 7. Migrating Existing Stata, R, and Python Replication Code

Build the compiled pure-Rust binary once:

```bash
cargo build --release
```

All three wrappers (`wrappers/stata/epidemic.ado`, `wrappers/r/epidemic.R`, `wrappers/python/epidemic_py.py`) auto-discover `target/release/epidemic` (or `$EPIDEMIC_BIN` / `$CARGO_TARGET_DIR/release/epidemic` / `PATH`), require zero extra Rust crates or SSC/CRAN/PyPI packages, and preserve deterministic JSON parity.

### 7.1 Crosswalk Table

| Legacy Call | `epidemic-rs` Wrapper / CLI Equivalent | Speedup vs Baseline (same host, `benchmarks/results.json`) |
| --- | --- | --- |
| Python: `scipy.integrate.solve_ivp(..., "RK45")` × 5,000 SEIR-V draws | `epidemic_py.seirv(..., trajectories=5000)` or `epidemic bench` | **19.61×** (`m4`, 10 threads) |
| Python: custom NumPy ERT forward–backward shooting | `epidemic_py.ert(horizon=250, tax=0.20)` | **60.81×** (`m4`, 10 threads) |
| R: `deSolve::ode()` ensemble loop (5,000 draws) | `epidemic_seirv(..., trajectories=5000)` | **31.11×** (`m5`, 10 threads) |
| R: `EpiEstim::estimate_R()` | `epidemic_estimate(data = cases)` or `epidemic_epiestim(...)` | 0.23× on tiny 500d (see README honest note) |
| R: custom ERT fixed-point loop | `epidemic_ert(horizon = 250L)` | **81.89×** (`m5`, 10 threads) |
| Stata: Mata `rk4()` ensemble loop (5,000 draws) | `epidemic, subcommand(seirv) trajectories(5000)` | **36.66×** (`mm4`, 10 threads) |
| Stata: custom Mata ERT loop | `epidemic, subcommand(ert) horizon(250) tax(0.20)` | **65.50×** (`mm4`, 10 threads) |

### 7.2 Stata Migration (`wrappers/stata/epidemic.ado`)

**Before (legacy Stata/Mata):** Manual `rk4()` / shooting loops, no automatic HC1/overdispersion check, 44.3 s for 5,000 × 365 d SEIR-V (`mm4`).

**After (drop-in pure-Rust backend, stores results in both `e()` and `r()`):**

```stata
adopath + "wrappers/stata"

* 1. Daily incidence series -> Cori EpiEstim Rt + Poisson QMLE + growth rate
epidemic cases, subcommand(estimate) threads(0)
display "Last Rt = " e(epi_last_rt_mean) " | QMLE R = " e(qmle_r_hat) " | phi = " r(qmle_dispersion_phi)

* 2. ERT (2021) 250-week equilibrium with 20% containment tax
epidemic, subcommand(ert) horizon(250) tax(0.20)
display "Peak I = " e(peak_infected) " | Trough C% = " e(trough_consumption_pct) " | Euler = " e(max_euler_residual)

* 3. Exact 16-age-group NGM R0 + right Perron eigenvector
epidemic, subcommand(ngm) r0(2.5)
matrix list e(right_perron_eigenvector)

* 4. Optimal vaccine allocation from active demographics dataset
epidemic age_group population ifr, subcommand(vaccine-opt) objective(deaths) supplyfrac(0.25)
```

### 7.3 R Migration (`wrappers/r/epidemic.R`)

**Before (legacy R):** `deSolve::ode()` + `EpiEstim::estimate_R()` + custom shooting loop, 27.4 s on `m5`.

**After (zero required CRAN packages; uses `data.table::fwrite()` and `jsonlite` when installed, else base R):**

```r
source("wrappers/r/epidemic.R")

ngm <- epidemic_ngm(r0 = 2.5)
ngm$eigenvector_df                                     # tidy data.frame(age_index, weight)

est <- epidemic_estimate(data = read.csv("benchmarks/data/scale.csv"), threads = 0L)
est$epiestim$last_rt_mean
est$qmle$dispersion_phi

ert <- epidemic_ert(horizon = 250L, tax = 0.20)
as.data.frame(ert)                                     # tidy data.frame(section, metric, value)

vac <- epidemic_vaccine_opt(
  demographics = "benchmarks/data/demographics_cdc_16.csv",
  objective = "deaths",
  supply_frac = 0.25
)
```

### 7.4 Python Migration (`wrappers/python/epidemic_py.py`)

**Before (legacy Python):** `scipy.integrate.solve_ivp` + NumPy loops, 16.9 s on `m4` (674 MB RSS).

**After (Python stdlib + NumPy only, returns native `np.ndarray` vectors and columnar dicts):**

```python
import sys
sys.path.insert(0, "wrappers/python")
import numpy as np
import epidemic_py as ep

ngm = ep.ngm(r0=2.5)                                   # ngm["right_perron_eigenvector"] -> (16,) ndarray
est = ep.estimate("benchmarks/data/scale.csv", threads=0)
ert = ep.ert(horizon=250, kappa=0.90)                  # ERT with healthcare congestion
vac = ep.vaccine_opt(
    demographics="benchmarks/data/demographics_cdc_16.csv",
    objective="infections",
    supply_frac=0.25,
)
```

### 7.5 Direct CLI & Rust Library API

For archival replication scripts or custom Monte Carlo designs (like [`examples/phd_replication.rs`](../examples/phd_replication.rs)), invoke the CLI directly or depend on `epidemic-core`:

```bash
# Always pass --demographics for exact cross-engine parity
./target/release/epidemic parity \
  --input benchmarks/data/parity.csv \
  --demographics benchmarks/data/demographics_cdc_16.csv \
  --output out/parity.json

./target/release/epidemic bench \
  --input benchmarks/data/scale.csv \
  --demographics benchmarks/data/demographics_cdc_16.csv \
  --runs 3 --threads 0 \
  --output out/bench.json
```

---

## 8. References

- **Cori, A., Ferguson, N. M., Fraser, C., & Cauchemez, S. (2013).** A New Framework and Software to Estimate Time-Varying Reproduction Numbers During Epidemics. *American Journal of Epidemiology*, 178(9), 1505–1512.
- **Eichenbaum, M. S., Rebelo, S., & Trabandt, M. (2021).** The Macroeconomics of Epidemics. *The Review of Financial Studies*, 34(11), 5149–5187.
- **Diekmann, O., Heesterbeek, J. A. P., & Roberts, M. G. (2010).** The construction of next-generation matrices for compartmental epidemic models. *Journal of the Royal Society Interface*, 7(47), 873–885.
- **Arregui, S., et al. (2018).** Projecting social contact matrices to different demographic structures. *PLoS Computational Biology*, 14(12), e1006638.
- **Mossong, J., et al. (2008).** Social contacts and mixing patterns relevant to the spread of infectious diseases. *PLoS Medicine*, 5(3), e74.
- **Caswell, H. (2001).** *Matrix Population Models* (2nd ed.). Sinauer Associates.
- **Phipson, B., & Smyth, G. K. (2010).** Permutation p-values should never be zero: calculating exact p-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology*, 9(1), Article 39.
- **Wallinga, J., & Lipsitch, M. (2007).** How generation intervals shape the relationship between growth rates and reproductive numbers. *Proceedings of the Royal Society B*, 274(1609), 599–604.

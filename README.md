# epidemic-rs

**Epidemiological-Economic Modeling: Adaptive RK45 Age-Stratified SEIR-V, Epi-Macro Equilibrium & Cori $R_t$ in Pure Base Rust**

`epidemic-rs` is a zero-dependency Rust library (`epidemic-core`) and command-line tool (`epidemic-cli`, binary `epidemic`) for quantitative infectious-disease modeling and macroeconomic-epidemiological equilibrium analysis. Every numerical kernel—Dormand–Prince RK45 with Shampine quartic dense output, Householder Hessenberg + Francis implicit double-shift QR eigensolver, exact Lanczos/Lentz/Halley incomplete-gamma inversion, Type-II Anderson-accelerated Bellman shooting, continuous adjoint ODE gradients, capped-simplex projection, deterministic parallel PRNGs, and CSV/JSON I/O—is implemented strictly in safe Rust `std` with `#![deny(unsafe_code)]`, zero `unwrap()`/`expect()` calls in library code, and strict IEEE-754 `f64` arithmetic.

---

## Why Pure Base Rust Matters

Coupled epidemiological-economic workflows stall on two bottlenecks in empirical research stacks:

1. **Compute bottleneck:** Evaluating 5,000 parameter-uncertainty trajectories of a 16-age-group SEIR-V model (128 coupled ODE states over 365 days), calibrating exact Next-Generation Matrix (NGM) spectral radii, solving forward–backward dynamic general-equilibrium paths, and running adjoint-based optimal vaccine allocation takes tens of seconds per sweep in Python/SciPy, R, or Stata/Mata.
2. **Reproducibility & toolchain bottleneck:** Research codebases pinned to C/Fortran/BLAS/OpenMP/LAPACK wrappers break across OS updates, compilers, and container generations.

`epidemic-rs` eliminates both:

- **Zero external dependencies:** `crates/epidemic-core/Cargo.toml` has an empty `[dependencies]` section. `crates/epidemic-cli/Cargo.toml` depends solely on `epidemic-core`.
- **Single self-contained binary:** Builds from source via `cargo build --release` with no network access, no system BLAS/LAPACK, and no Python/R runtime.
- **Bit-for-bit parallel determinism:** Multi-core ensembles use `std::thread::scope` with independent `(seed, draw_index)` streams (`SplitMix64` → `Xoshiro256PlusPlus`), yielding identical IEEE-754 `f64` outputs across thread counts and architectures (verified bit-exact at `10` and `18` threads across four hosts in `benchmarks/results.json`).
- **Local-only verification:** Zero `.github/workflows/` files; all checks run locally via `bash scripts/verify.sh`.

### Workspace Layout

| Path | Description |
| --- | --- |
| `crates/epidemic-core/` | Pure `std` library (`[dependencies]` empty, `#![deny(unsafe_code)]`, `missing_docs` warned): `ode`, `compartmental`, `ngm`, `epiestim`, `ert_macro`, `vaccine_opt`, `linalg`, `special`, `rng`, `io`, `error` |
| `crates/epidemic-cli/` | Zero-external-dependency CLI binary (`epidemic`) depending only on `epidemic-core` |
| `wrappers/` | Zero-extra-crate foreign-language wrappers calling the compiled `epidemic` binary from Python (`wrappers/python/epidemic_py.py`), R (`wrappers/r/epidemic.R`), and Stata (`wrappers/stata/epidemic.ado`) |
| `docs/MATH_SPEC.md` | Full mathematical derivations, Butcher tableau, rational coefficients, adjoint ODE, and complexity table |
| `docs/DATA_PROVENANCE.md` | Agency provenance, row counts, and anchor moments for real CDC NCHS USALEEP & CDC PLACES/ACS datasets |
| `benchmarks/` | Cross-engine benchmark drivers (`bench_python.py`, `bench_r.R`, `bench_stata.do`, `compare_parity.py`, `generate_data.py`) and live-measured `results.json` |
| `scripts/verify.sh` | Local 4-stage CI gate (zero workflows, `cargo fmt`, `cargo clippy -D warnings`, `cargo test --release`) |

---

## Live Measured Benchmarks

All timings below come exclusively from [`benchmarks/results.json`](benchmarks/results.json) (recorded `2026-12-29T10:00:23Z`).

**Scale workload (`benchmarks/data/scale.csv`):**
- **16-age-group POLYMOD SEIR-V ensemble:** 365 days × **5,000** parameter-uncertainty trajectories (128 ODE states per trajectory)
- **Cori et al. (2013) EpiEstim $R_t$:** **500** daily incidence observations (493 sliding 7-day windows)
- **ERT (2021) Epi-Macro equilibrium:** **250** weekly periods (forward–backward Anderson shooting to tolerance `1e-12`)

### Fleet Measurements (`benchmarks/results.json`)

| Engine Key | Engine / Host | Threads | Runs | Cold (ms) | Median Total (ms) | Min / Max (ms) | SEIR-V 5k×365d (ms) | SEIR-V (traj/s) | EpiEstim 500d (ms) | ERT 250w (ms) | Peak RSS (MB) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `rust_ms5` | Rust `0.1.0` (`ms5`) | 18 | 3 | 330.77 | **328.60** | 326.96 / 382.46 | 325.11 | 15,379.3 | 3.34 | 0.178 | — |
| `rust_m4` | Rust `0.1.0` (`m4`) | 10 | 3 | 968.03 | **872.30** | 870.22 / 874.09 | 862.54 | 5,796.8 | 9.55 | 0.225 | — |
| `rust_m5` | Rust `0.1.0` (`m5`) | 10 | 3 | 944.65 | **889.20** | 888.32 / 890.85 | 880.27 | 5,680.1 | 8.72 | 0.195 | — |
| `rust_mm4` | Rust `0.1.0` (`mm4`) | 10 | 3 | 1,276.87 | **1,222.97** | 1,218.14 / 1,226.99 | 1,206.90 | 4,142.8 | 17.54 | 0.183 | — |
| `python_m4` | Python NumPy/SciPy (`m4`) | — | 3 | — | 16,937.09 | 16,897.26 / 16,993.07 | 16,916.13 | 295.6 | 7.13 | 13.659 | 674.31 |
| `r_m5` | R 4.6.2 (2026-10-29) (`m5`) | — | 1 | — | 27,406.00 | 27,406.00 / 27,406.00 | 27,388.00 | 182.6 | 2.00 | 16.000 | — |
| `stata_mm4` | StataNow 19.5 SE (`mm4`) | — | 1\* | — | 44,269.00 | 44,269.00 / 44,269.00 | 44,241.00 | 113.0 | 16.00 | 12.000 | — |
| `python_b3` | Python NumPy/SciPy (`b3`) | — | 3 | — | 46,633.30 | 43,401.60 / 47,043.07 | 46,591.72 | 107.3 | 17.04 | 24.758 | 661.43 |

\* `stata_mm4` scale repetitions were capped at `1` of `3` warm runs (full 5,000 trajectories × 365d + 500d EpiEstim + 250w ERT completed) to stay within the 60 s Stata SE timeout, as recorded in `benchmarks/results.json` (`engines.stata_mm4.scale_note`).

**Missing/null entries disclosed honestly:** In `benchmarks/results.json`, `engines.rust_b3` and `engines.rust_parity` are `null`, and top-level `cross_arch`, `parity`, and `speedups` objects are empty (`{}`). No `b3` Rust speedup is claimed or extrapolated; every speedup below is a strictly same-host ratio computed directly from the measured medians above.

### Same-Host Stage Speedups (Rust vs Baseline)

| Host & Comparison | Total Speedup | SEIR-V 5k×365d | EpiEstim 500d | ERT 250w |
| --- | ---: | ---: | ---: | ---: |
| `m4`: Rust (10t) vs Python NumPy/SciPy | **19.42×** | **19.61×** | 0.75× | **60.81×** |
| `m5`: Rust (10t) vs R 4.6.2 | **30.82×** | **31.11×** | 0.23× | **81.89×** |
| `mm4`: Rust (10t) vs StataNow 19.5 SE | **36.20×** | **36.66×** | 0.91× | **65.50×** |

---

## Mathematical Formulation & Implemented Estimators

Full derivations, exact rational Butcher/Shampine coefficients, and algorithmic complexities are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Adaptive Dormand–Prince RK45 & Compartmental Models

We solve $\dot{y} = f(t, y)$ on $[t_0, t_1]$ (forward or backward) using the exact 7-stage First-Same-As-Last (FSAL) Dormand–Prince $5(4)$ tableau (Dormand & Prince, 1980) with Hairer–Nørsett–Wanner initial step selection, scaled RMS error norm

$$\text{err} = \sqrt{\frac{1}{d}\sum_{j=0}^{d-1}\left(\frac{h \sum_{i=1}^{7} e_i k_{i,j}}{\mathrm{atol}_j + \mathrm{rtol}\cdot\max(|y_{n,j}|, |y_{n+1,j}|)}\right)^2} \le 1,$$

optional Gustaffson PI step-size control, and Shampine (1986) $C^1$-continuous quartic dense output $u(t_n + \theta h) = y_n + h(\theta Q_{\cdot,0} + \theta^2 Q_{\cdot,1} + \theta^3 Q_{\cdot,2} + \theta^4 Q_{\cdot,3})$ for arbitrary `t_eval` grids and backward adjoint interpolation.

- **Homogeneous SIR ($d = 3$) and SEIR ($d = 4$):** Includes exact analytical final-size Newton–Raphson check $S_\infty = S_0 \exp(-\frac{\mathcal{R}_0}{N}(S_0 + I_0 - S_\infty))$ and exact SEIR characteristic exponential growth rate $r = \frac{-(\sigma+\gamma)+\sqrt{(\sigma-\gamma)^2 + 4\sigma\gamma\mathcal{R}_0}}{2}$.
- **Age-stratified POLYMOD SEIR-V ($d = 8A$, canonical $A = 16$):** Tracks $(S_a, V_a, E_a, E_a^V, I_a, I_a^V, R_a, D_a)$ per stratum with Arregui et al. (2018) contact-matrix reciprocity symmetrization $C_{a,b} = \frac{N_a C_{a,b}^{\mathrm{raw}} + N_b C_{b,a}^{\mathrm{raw}}}{2 N_a}$, leaky vaccine efficacy triplet $(\mathrm{ve}_S, \mathrm{ve}_I, \mathrm{ve}_D)$, optional waning $(\omega_V, \omega_R)$, piecewise-constant vaccination schedules $\phi_a(t)$, and force of infection

$$\lambda_a(t) = q \, u_a \sum_{b=0}^{A-1} C_{a,b} \, \frac{I_b(t) + (1 - \mathrm{ve}_I) I_b^V(t)}{\tilde{N}_b(t)}.$$

Mass conservation $\sum_c c_a(t) = N_a$ holds identically in every stratum. Ensemble summaries use Welford online moments (exact $n - 1$ DOF correction), Neumaier compensated summation, and Hyndman–Fan Type 7 quantiles.

### 2. Exact Next-Generation Matrix (NGM) $\mathcal{R}_0$ & Caswell Sensitivities

Following Diekmann, Heesterbeek & Roberts (2010, *JRSI*), the linearized infected subsystem $\dot{x} = (F - V)x$ defines the large-domain NGM $K_L = F V^{-1}$ (inverted via partial-pivoting LU) and, by Sylvester's nonzero eigenvalue theorem, the exact $A \times A$ small-domain NGM for age-stratified SEIR-V:

$$(K_S)_{a,b} = \left[S_a^* + (1 - \mathrm{ve}_S)(1 - \mathrm{ve}_I) V_a^*\right] \frac{q \, u_a \, C_{a,b}}{\tilde{N}_b \, \gamma_b}, \qquad \mathcal{R}_0 = \rho(K_S(N, 0)).$$

The full complex spectrum is computed via Householder Hessenberg reduction and Francis implicit double-shift QR iteration. Right and left Perron eigenvectors ($K_S v = \rho v$, $K_S^T w = \rho w$, $\|v\|_1 = 1$, $w^T v = 1$) come from shifted inverse iteration, yielding exact Caswell (2001) sensitivities $\partial \mathcal{R}_0 / \partial (K_S)_{a,b} = w_a v_b / (w^T v)$, elasticities summing to $1$, exact $q$-calibration $q^* = \mathcal{R}_0^{\mathrm{target}} / \rho(K_S|_{q=1})$, and post-vaccination gradients $\partial R_{\mathrm{eff}} / \partial v_a$.

### 3. Cori et al. (2013, *AJE*, EpiEstim) Exact Bayesian Gamma Posterior $R_t$

Given daily incidence $I_0, \dots, I_{T-1}$ and discrete shifted-Gamma serial interval weights $w_1, \dots, w_S$ (Cori et al., 2013, Web Appendix 11, using survival-function switching in the right tail to eliminate catastrophic cancellation), total infectiousness is $\Lambda_t = \sum_{s=1}^{\min(t, S)} I_{t-s} w_s$. Under a Poisson renewal likelihood and conjugate prior $R_{t_1, t_2} \sim \operatorname{Gamma}(a_0, \text{rate} = b_0)$ (default $\mu_0 = 5, \sigma_0 = 5 \implies a_0 = 1, b_0 = 0.2$):

$$R_{t_1, t_2} \mid I_{0..t_2} \sim \operatorname{Gamma}\!\left(a_0 + \sum_{u=t_1}^{t_2} I_u,\; \text{rate} = b_0 + \sum_{u=t_1}^{t_2} \Lambda_u\right).$$

Exact posterior mean, SD, mode, CV, $P(R_t > 1 \mid I) = Q(a_{\mathrm{post}}, b_{\mathrm{post}})$, and quantiles $\{0.025, 0.05, 0.25, 0.50, 0.75, 0.95, 0.975\}$ are evaluated via Lanczos $\ln\Gamma$, series/Lentz incomplete gamma, and bracketed Halley inversion. Also implements the `uncertain_si` Gamma-mixture extension, Poisson renewal QMLE (analytic, quasi-Poisson, and HC1 sandwich standard errors), and regime-change hypothesis tests.

### 4. Eichenbaum, Rebelo & Trabandt (2021, *RFS*) Epi-Macro Equilibrium

Households maximize discounted weekly utility $\sum_{t=0}^{\infty} \beta^t [\bar{u} + \ln(c_t^j) - \frac{\theta}{2}(n_t^j)^2]$ subject to $(1 + \mu_t) c_t^j = A \phi^j n_t^j + \Gamma_t$ ($j \in \{s, i, r\}$). Susceptibles face endogenous infection probability

$$\tau_t = \pi_1 c_t^s (I_t C_t^i) + \pi_2 n_t^s (I_t N_t^i) + \pi_3 I_t,$$

generating a strictly concave labor FOC solved in closed form via a cancellation-free quadratic (Citardauq form). Supports healthcare-congestion convex mortality $\pi_d(I_t) = \pi_{d0} + \kappa I_t^2$, optional vaccine arrival hazard $\delta_v$, and revenue-rebated containment consumption taxes $\mu_t$. The full $H$-week decentralized equilibrium is solved via forward–backward Bellman shooting accelerated by safeguarded Type-II Anderson acceleration (default memory `m = 6`, tolerance `1e-12`), reporting peak infection, final deaths, trough consumption % deviation, welfare $W_0$, consumption-equivalent loss $\lambda_{\mathrm{CE}}$, and maximum Euler residual.

### 5. Optimal Age-Targeted Vaccine Allocation

Solves $\min_{v \in \mathcal{C}} J(v)$ over the capped simplex $\mathcal{C} = \{v \in \mathbb{R}^A : 0 \le v_a \le u_a,\; \sum_a v_a \le B\}$ for five objectives: Deaths, Years of Life Lost (YLL), Total Infections, post-vaccination $R_{\mathrm{eff}}$, and monetized economic loss. ODE gradients are computed in a single backward adjoint integration over the forward Shampine dense-output trajectory ($\partial J / \partial v_a = \psi_{V_a}(0) - \psi_{S_a}(0)$). Optimization uses multi-start (`Uniform`, `OldestFirst`, `HighestContactFirst`) Barzilai–Borwein projected gradient descent with Armijo backtracking, exact $O(A \log A)$ piecewise-linear capped-simplex Euclidean projection, and KKT stationarity residuals $\|\Pi_{\mathcal{C}}(v - \nabla J(v)) - v\|_\infty$.

### Empirical Data Provenance

Empirical anchors are documented in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) and loaded in streaming $O(1)$ memory by `epidemic_core::io::summarize_cdc_empirical_files`:

- **CDC NCHS USALEEP (2010–2015):** 20,000 census tracts across 14 states (mean $e_0 = 78.775585$ yr, unbiased SD $= 3.969596$ yr, SE $= 0.028069$ yr), anchoring bracket remaining life expectancy for YLL weighting.
- **CDC PLACES / U.S. Census ACS 5-Year (2017–2021):** 20,000 rows across 29 states (2,208 `AGE65` tracts, population-weighted `65+` share $= 0.16237277$; 2,360 valid `CROWD` tracts, weighted mean $= 3.659555\%$).
- Note: `us_age_pop_epidemic.csv` referenced in the initial spec template was not present on the benchmark host; `cdc_usaleep_real.csv` and `cdc_places_acs_real.csv` supply the real federal anchors.

### References

- **Cori, A., Ferguson, N. M., Fraser, C., & Cauchemez, S. (2013).** A New Framework and Software to Estimate Time-Varying Reproduction Numbers During Epidemics. *American Journal of Epidemiology*, 178(9), 1505–1512. https://doi.org/10.1093/aje/kwt133
- **Eichenbaum, M. S., Rebelo, S., & Trabandt, M. (2021).** The Macroeconomics of Epidemics. *The Review of Financial Studies*, 34(11), 5149–5187. https://doi.org/10.1093/rfs/hhab040
- **Diekmann, O., Heesterbeek, J. A. P., & Roberts, M. G. (2010).** The construction of next-generation matrices for compartmental epidemic models. *Journal of the Royal Society Interface*, 7(47), 873–885. https://doi.org/10.1098/rsif.2009.0386
- Dormand, J. R., & Prince, P. J. (1980). *J. Comput. Appl. Math.*, 6(1), 19–26.
- Shampine, L. F. (1986). *Math. Comput.*, 46(173), 135–150.
- Hairer, E., Nørsett, S. P., & Wanner, G. (1993). *Solving Ordinary Differential Equations I* (2nd ed.). Springer.
- Mossong, J., et al. (2008). *PLoS Medicine*, 5(3), e74.
- Arregui, S., et al. (2018). *PLoS Comput. Biol.*, 14(12), e1006638.
- Caswell, H. (2001). *Matrix Population Models* (2nd ed.). Sinauer Associates.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
# Binary path: target/release/epidemic (or $CARGO_TARGET_DIR/release/epidemic)
```

### CLI Workflows

```bash
# Self-contained showcase across all 5 pillars
./target/release/epidemic demo

# Run estimation on a CSV incidence series, demographics table, or CDC USALEEP/PLACES file
./target/release/epidemic estimate \
  --input benchmarks/data/scale.csv \
  --output out/estimate.json \
  --threads 0

# Emit full 6-pillar deterministic parity JSON (pass --demographics for exact CDC-anchored SEIR-V parity)
./target/release/epidemic parity \
  --input benchmarks/data/parity.csv \
  --demographics benchmarks/data/demographics_cdc_16.csv \
  --output out/parity.json

# Cold + warm end-to-end scale benchmark (5,000 SEIR-V + 500d EpiEstim + 250w ERT)
./target/release/epidemic bench \
  --input benchmarks/data/scale.csv \
  --demographics benchmarks/data/demographics_cdc_16.csv \
  --runs 3 --threads 0 \
  --output out/bench.json
```

Fine-grained model subcommands are also exposed: `sir`, `seir`, `seirv`, `ngm`, `epiestim`, `ert`, `vaccine-opt`, and `info`.

### Rust Library API Example

```rust
use epidemic_core::compartmental::{
    polymod_baseline_contact_matrix_16, polymod_reciprocity_adjust, AgeSeirvParams,
    ContactScaling, VaccinationSchedule, VaccineEfficacy,
};
use epidemic_core::epiestim::{estimate_rt, EpiEstimConfig};
use epidemic_core::ert_macro::{solve_ert_equilibrium, ErtParams, ErtSolverConfig};
use epidemic_core::ngm::{age_seirv_r0, calibrate_q_for_r0};
use epidemic_core::Result;

fn main() -> Result<()> {
    // 1. 16-age-group POLYMOD NGM R0 calibration
    let pop = vec![62_500.0; 16];
    let raw_c = polymod_baseline_contact_matrix_16()?;
    let contact_matrix = polymod_reciprocity_adjust(&raw_c, &pop)?;
    let mut params = AgeSeirvParams {
        population: pop,
        contact_matrix,
        transmissibility: 1.0,
        susceptibility: vec![1.0; 16],
        sigma: vec![1.0 / 5.0; 16],
        gamma: vec![1.0 / 7.0; 16],
        ifr: vec![0.001; 16],
        vaccine_efficacy: VaccineEfficacy {
            ve_susceptibility: 0.80,
            ve_infectiousness: 0.50,
            ve_mortality: 0.90,
        },
        waning_vaccine: 0.0,
        waning_recovered: 0.0,
        vaccination: VaccinationSchedule::None,
        contact_scaling: ContactScaling::FixedPopulation,
    };
    params.transmissibility = calibrate_q_for_r0(&params, 2.5)?;
    let ngm = age_seirv_r0(&params)?;
    println!("NGM R0 = {:.12}", ngm.spectral_radius);

    // 2. Cori et al. (2013) exact Bayesian Gamma posterior Rt
    let incidence = vec![10.0, 12.0, 15.0, 18.0, 22.0, 27.0, 33.0, 40.0, 48.0, 56.0];
    let rt = estimate_rt(&incidence, &EpiEstimConfig::default())?;
    if let Some(last) = rt.estimates.last() {
        println!("Last Rt = {:.4} [95% CrI: {:.4}, {:.4}]", last.mean, last.q025, last.q975);
    }

    // 3. ERT (2021) 250-week Epi-Macro behavioral equilibrium
    let ert = solve_ert_equilibrium(&ErtParams::ert_2021_baseline(250), &ErtSolverConfig::default())?;
    println!(
        "ERT Peak I = {:.4}%, Trough C = {:.2}%, Euler res = {:.2e}",
        ert.peak_infected * 100.0,
        ert.trough_consumption_pct,
        ert.max_euler_residual
    );
    Ok(())
}
```

### Python, R & Stata Wrappers (Zero Extra Crates)

Researchers can call the compiled pure-Rust `epidemic` binary directly from Python, R, or Stata without installing PyO3, extendr, or Stata plugins. Each wrapper auto-discovers `target/release/epidemic` (or `$EPIDEMIC_BIN` / `$CARGO_TARGET_DIR/release/epidemic` / `PATH`), marshals in-memory arrays/tables to temporary CSVs, and parses the CLI's deterministic JSON back into native structures.

#### Python (`wrappers/python/epidemic_py.py`)

Uses only the Python standard library + NumPy, returning `np.ndarray` vectors and columnar `dict[str, np.ndarray]` trajectories:

```python
import sys
sys.path.insert(0, "wrappers/python")
import numpy as np
import epidemic_py as ep

ngm = ep.ngm(r0=2.5)                                  # ngm["right_perron_eigenvector"] -> 16-elem np.ndarray
cases = np.round(25.0 * np.exp(0.055 * np.arange(60)))
est = ep.estimate(cases, threads=2)                   # EpiEstim Rt + Renewal QMLE + early growth rate
ert = ep.ert(horizon=250)                             # ERT (2021) 250-week behavioral equilibrium
vac = ep.vaccine_opt(objective="deaths", supply_frac=0.25)
```

Run the standalone example or doctests directly:

```bash
python3 wrappers/python/epidemic_py.py
python3 wrappers/python/epidemic_py.py --doctest
```

#### R (`wrappers/r/epidemic.R`)

Marshals R vectors, `data.frame`s, and contact matrices via `data.table::fwrite()` (with automatic `utils::write.csv()` fallback) and returns tidy R lists and `data.frame`s (zero required external R packages; uses `jsonlite` if installed, otherwise an included base-R RFC 8259 parser):

```r
source("wrappers/r/epidemic.R")

ngm <- epidemic_ngm(r0 = 2.5)
ngm$eigenvector_df                                    # tidy data.frame(age_index, weight)

cases <- round(25 * exp(0.055 * 0:59))
est <- epidemic_estimate(data = cases, threads = 2L)
ert <- epidemic_ert(horizon = 250L)
as.data.frame(ert)                                    # tidy data.frame(section, metric, value)
```

#### Stata (`wrappers/stata/epidemic.ado`)

Exports active dataset variables to a temporary CSV, calls `epidemic` via `shell`, parses JSON in built-in Mata (zero SSC packages), and stores double-precision scalars and vectors in both `e()` and `r()`:

```stata
adopath + "wrappers/stata"

* Daily incidence variable in memory -> EpiEstim Rt + Renewal QMLE
epidemic cases, subcommand(estimate) threads(2)
display e(epi_last_rt_mean) " | " e(qmle_r_hat) " | " r(epi_last_rt_mean)

* Parameter-only ERT (2021) equilibrium and NGM Perron eigenvector
epidemic, subcommand(ert) horizon(250) tax(0.20)
display e(peak_infected) " | " e(trough_consumption_pct) " | " e(max_euler_residual)

epidemic, subcommand(ngm) r0(2.5)
matrix list e(right_perron_eigenvector)
```

---

## Numerical Parity & Verification

Target parity tolerance is **`1e-8`** across ODE trajectories, NGM $\mathcal{R}_0$, EpiEstim $R_t$ posterior mean/quantiles, ERT equilibrium paths, and vaccine optimization.

### Cross-Engine Scale Parity (`benchmarks/results.json`)

| Metric | Rust vs Rust (`ms5`/`m4`/`m5`/`mm4`) | vs Python (`m4`) | vs Python (`b3`) | vs R 4.6.2 (`m5`) | vs StataNow 19.5 SE (`mm4`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ngm_r0` (abs diff) | `0.000e+00` | `3.109e-15` | `0.000e+00` | `1.332e-15` | `8.882e-16` |
| `epiestim_last_rt_mean` (500d, abs diff) | `0.000e+00` | `1.232e-14` | `1.232e-14` | `1.232e-14` | `1.232e-14` |
| `ert_peak_infected` (abs diff) | `0.000e+00` | `1.527e-16` | `1.874e-15` | `9.021e-16` | `8.743e-16` |
| `ert_final_deaths` (abs diff) | `0.000e+00` | `2.168e-18` | `2.559e-17` | `1.084e-17` | `9.107e-18` |
| `ert_trough_consumption_pct` (abs diff) | `0.000e+00` | `1.226e-13` | `2.792e-12` | `5.311e-13` | `1.254e-12` |
| `ert_welfare_w0` (~`8280.73`, abs diff) | `0.000e+00` | `9.095e-12` | `0.000e+00` | `3.638e-12` | `1.819e-12` |

- **ERT max Euler residuals:** `2.715e-15` (Rust), `2.666e-15` (`python_b3`), `2.123e-15` (`python_m4`), `1.635e-15` (`r_m5`), `2.633e-15` (`stata_mm4`).
- **Cross-oracle consistency in `benchmarks/results.json`:** Across the 6-pillar parity oracles (`sir_rk45`, `seir_rk45`, `polymod_seirv_ngm`, `epiestim`, `ert_macro_250w`, `vaccine_opt`), all **1,674** common scalar checks agree across `python_b3`, `python_m4`, `r_m5`, and `stata_mm4` within `max_rel_diff <= 3.390e-13` and `max_abs_diff <= 6.685e-11`.
- **Monte Carlo ensemble means note:** On the 5,000-trajectory SEIR-V benchmark in `benchmarks/results.json`, mean final attack rate is `0.7986` in Rust vs `0.8030–0.8041` in Python/R/Stata (`0.8033` Python, `0.8030` R, `0.8041` Stata). Two reasons explain the gap: (1) the fleet `bench` run invoked Rust without `--demographics` (using built-in US ACS 16-age shares), whereas Python/R/Stata read `benchmarks/data/demographics_cdc_16.csv`; and (2) independent PRNG streams (`Xoshiro256++` vs NumPy `PCG64`, R Mersenne-Twister, Stata Kiss64).
- **Reproducing full 6-pillar Rust parity locally:** Because `engines.rust_parity` is `null` in `benchmarks/results.json`, run the local parity comparator directly:

```bash
python3 benchmarks/compare_parity.py --runs 3
```

### Local Verification Gate

`scripts/verify.sh` enforces four checks with zero GitHub Actions:

1. Zero files under `.github/workflows/`.
2. `cargo fmt --all -- --check`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo test --workspace --release` — **54 tests passing** (`8` CLI integration tests, `12` core verification tests, `34` analytical / finite-difference / invariance / Monte Carlo integration tests).

```bash
bash scripts/verify.sh
```

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most:** Large adaptive-ODE Monte Carlo ensembles (**19.61×–36.66×** faster on 5,000×365d 16-group SEIR-V; **15,379.3 traj/s** on 18-thread `ms5`) and tightly coupled dynamic equilibrium shooting loops (**60.81×–81.89×** faster on 250-week ERT equilibrium, `0.178–0.225 ms` vs `12–25 ms`).
- **Where Rust is slower (honest trade-off):** On the tiny 500-day EpiEstim stage (493 windows), Rust takes `3.34–17.54 ms` vs `2.00 ms` in R (`m5`) and `7.13 ms` in Python (`m4`). `estimate_rt_parallel` spawns `std::thread::scope` workers for only 493 windows and performs 7 safeguarded-Halley `gamma_quantile` inversions per window using exact series/continued-fraction incomplete gamma evaluations (which iterate longer when cumulative 7-day incidence shapes reach tens of thousands), whereas R's C `qgamma` and SciPy's Cython `gammaincinv` exploit specialized large-shape asymptotic approximations.
- **Single-core vs multi-core scaling:** SEIR-V ensembles scale smoothly with physical cores (`1,222.97 ms` on `mm4` 10t → `872.30–889.20 ms` on `m4`/`m5` 10t → `328.60 ms` on `ms5` 18t) with exact bit-for-bit reproducibility regardless of thread count. Small single-trajectory ODEs, `16×16`/`64×64` NGM solves, and 250-week ERT equilibria execute serially in `< 1 ms`.
- **ODE stiffness:** Dormand–Prince RK45 is an explicit solver suited to non-stiff and moderately stiff compartmental ODEs. Extreme stiffness (e.g., transition hazards $\gg 10^3\,\mathrm{day}^{-1}$) shrinks the adaptive step size and cleanly returns `EpidemicError::StepSizeUnderflow` or `MaxStepsExceeded` rather than silently producing inaccurate trajectories. Implicit solvers (Radau/BDF) are not implemented.
- **CLI demographics default:** `epidemic bench` and `epidemic parity` default to built-in US ACS 16-age shares unless `--demographics <csv>` is supplied. Pass `--demographics benchmarks/data/demographics_cdc_16.csv` for exact cross-engine parity on POLYMOD SEIR-V and vaccine optimization.
- **Non-convex vaccine optimization:** Multi-start Barzilai–Borwein PGD (`Uniform`, `OldestFirst`, `HighestContactFirst`) verifies local KKT stationarity residuals (`< 1e-11` in tests/oracles), not a global branch-and-bound certificate.
- **No external BLAS/LAPACK or SIMD intrinsics:** Pure base Rust keeps builds archival and dependency-free, at the cost of trailing tuned BLAS/LAPACK on dense matrix problems much larger than $A \sim 100$.

---

## License

MIT — see [`LICENSE`](LICENSE).

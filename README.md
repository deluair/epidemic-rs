# epidemic-rs

**Epidemiological-Economic Modeling: Adaptive RK45 Age-Stratified SEIR-V, Epi-Macro Equilibrium & Cori $R_t$ in Pure Base Rust**

`epidemic-rs` is a zero-dependency Rust library (`epidemic-core`) and command-line binary (`epidemic-cli`, executable `epidemic`) for infectious-disease dynamics and epidemiological-macroeconomic equilibrium analysis. Every numerical kernel—Dormand–Prince RK45 with Shampine quartic dense output, Householder Hessenberg + Francis implicit double-shift QR eigensolver, Lanczos/Lentz/Halley incomplete-gamma inversion, Type-II Anderson-accelerated Bellman shooting, continuous adjoint ODE gradients, $O(A \log A)$ capped-simplex projection, deterministic parallel PRNGs, and RFC-4180/RFC-8259 CSV/JSON I/O—is implemented in safe Rust `std` with `#![deny(unsafe_code)]`, zero `unwrap()`/`expect()` calls in library code, and strict IEEE-754 `f64` arithmetic.

---

## Why Pure Base Rust Matters

Quantitative epidemiological-economic pipelines fail in practice along two axes:

1. **Computational bottleneck:** Simulating 5,000 parameter-uncertainty trajectories of a 16-age-group SEIR-V model (128 coupled ODEs over 365 days), calibrating Next-Generation Matrix (NGM) spectral radii, solving forward–backward decentralized general-equilibrium paths, and computing adjoint-based optimal vaccine allocations takes 21–45 seconds per sweep in Python/SciPy, R, or Stata/Mata.
2. **Toolchain & replication fragility:** Empirical stacks pinned to external BLAS/LAPACK/OpenMP/Fortran wrappers break silently across OS upgrades, conda environments, and container rebuilds.

`epidemic-rs` removes both bottlenecks:

- **Zero external dependencies:** [`crates/epidemic-core/Cargo.toml`](crates/epidemic-core/Cargo.toml) has an empty `[dependencies]` table (`std` only, using `std::thread::scope` for multi-core parallelism). [`crates/epidemic-cli/Cargo.toml`](crates/epidemic-cli/Cargo.toml) depends solely on `epidemic-core`—no `clap`, `serde`, `rand`, or `rayon`.
- **Single archival binary:** Compiles offline with `cargo build --release` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`) without C/Fortran compilers, BLAS/LAPACK, or Python/R runtimes.
- **Bit-for-bit parallel determinism:** Each trajectory receives an independent `(seed, draw_index)` stream (`SplitMix64` → `Xoshiro256PlusPlus`), yielding identical IEEE-754 `f64` results across `10` and `18` threads on all four measured hosts in [`benchmarks/results.json`](benchmarks/results.json).
- **100% local verification:** Zero `.github/workflows/` files; every check runs locally via [`scripts/verify.sh`](scripts/verify.sh).

### Workspace Layout

| Path | Description |
| --- | --- |
| [`crates/epidemic-core/`](crates/epidemic-core/) | Pure `std` library (`[dependencies]` empty, `#![deny(unsafe_code)]`, `#![warn(missing_docs)]`): `ode`, `compartmental`, `ngm`, `epiestim`, `ert_macro`, `vaccine_opt`, `linalg`, `special`, `rng`, `io`, `error` |
| [`crates/epidemic-cli/`](crates/epidemic-cli/) | Zero-external-dependency CLI binary (`epidemic`) depending only on `epidemic-core` |
| [`wrappers/`](wrappers/) | Zero-extra-crate wrappers invoking the compiled `epidemic` binary from Python ([`epidemic_py.py`](wrappers/python/epidemic_py.py)), R ([`epidemic.R`](wrappers/r/epidemic.R)), and Stata ([`epidemic.ado`](wrappers/stata/epidemic.ado)) |
| [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md) | Complete mathematical derivations, Dormand–Prince & Shampine rational coefficients, adjoint ODE, and complexity bounds |
| [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) | Agency provenance, tract counts, and moments for real CDC NCHS USALEEP & CDC PLACES/ACS empirical anchors |
| [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md) | Graduate-level methodological guide and replication walkthrough ([`examples/phd_replication.rs`](examples/phd_replication.rs)) |
| [`benchmarks/`](benchmarks/) | Cross-engine drivers (`bench_python.py`, `bench_r.R`, `bench_stata.do`, `compare_parity.py`, `generate_data.py`), [`results.json`](benchmarks/results.json), and [`parity_summary.json`](benchmarks/parity_summary.json) |
| [`scripts/verify.sh`](scripts/verify.sh) | Local 4-gate CI script (zero workflows, `cargo fmt`, `cargo clippy -D warnings`, `cargo test --release`) |

---

## Live Measured Benchmarks

All timings and estimates in this section are taken **exclusively** from [`benchmarks/results.json`](benchmarks/results.json) (recorded `2026-12-29T17:19:45Z`, `primary_host = "b3"`). No numbers are extrapolated, interpolated, or synthesized.

**Scale workload (`benchmarks/data/scale.csv`):**
- **16-age-group POLYMOD SEIR-V ensemble:** 365 days × **5,000** parameter-uncertainty trajectories (128 ODE compartments per trajectory)
- **Cori et al. (2013) EpiEstim $R_t$:** **500** daily incidence observations (493 sliding 7-day windows)
- **ERT (2021) Epi-Macro equilibrium:** **250** weekly periods (forward–backward Type-II Anderson shooting to `tol = 1e-12`)

### Fleet Scale Measurements (`benchmarks/results.json`)

| Engine Key | Engine / Host | Threads | Runs | Cold (ms) | Median Total (ms) | Min / Max (ms) | SEIR-V 5k×365d (ms) | SEIR-V (traj/s) | EpiEstim 500d (ms) | ERT 250w (ms) | Peak RSS (MB) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `rust_ms5` | Rust `0.1.0` (`ms5`) | 18 | 3 | 208.28 | **224.44** | 218.57 / 260.75 | 223.74 | 22,346.9 | 0.461 | 0.168 | — |
| `rust_m5` | Rust `0.1.0` (`m5`) | 10 | 3 | 479.31 | **557.03** | 484.76 / 591.31 | 556.17 | 8,990.1 | 0.753 | 0.186 | — |
| `rust_m4` | Rust `0.1.0` (`m4`) | 10 | 3 | 585.18 | **569.21** | 553.70 / 579.43 | 568.10 | 8,801.3 | 0.862 | 0.206 | — |
| `rust_mm4` | Rust `0.1.0` (`mm4`) | 10 | 3 | 690.16 | **668.85** | 639.37 / 670.75 | 667.45 | 7,491.2 | 1.191 | 0.188 | — |
| `python_m4` | Python NumPy/SciPy (`m4`) | — | 3 | — | 21,018.36 | 17,528.20 / 21,502.79 | 20,983.54 | 238.3 | 7.271 | 13.647 | 700.86 |
| `r_m5` | R `4.6.2 (2026-10-29)` (`m5`) | — | 1 | — | 24,645.00 | 24,645.00 / 24,645.00 | 24,628.00 | 203.0 | 2.000 | 15.000 | — |
| `stata_mm4` | StataNow `19.5 SE` (`mm4`) | — | 1\* | — | 45,032.00 | 45,032.00 / 45,032.00 | 45,002.00 | 111.1 | 18.000 | 12.000 | — |
| `rust_b3` | Rust `0.1.0` (`b3`) | — | — | — | `null` | — | — | — | — | — | — |
| `python_b3` | Python NumPy/SciPy (`b3`) | — | — | — | `null` | — | — | — | — | — | — |

\* `stata_mm4` scale repetitions were capped at `1` of `3` warm runs (full 5,000 trajectories × 365d + 500d EpiEstim + 250w ERT completed) to stay within the 60 s Stata SE timeout, as recorded in `engines.stata_mm4.scale_note`.

**Skipped / failed entries disclosed honestly:** In [`benchmarks/results.json`](benchmarks/results.json), `diagnostics.primary_rc` is `124` (timeout on primary host `b3`), leaving `engines.rust_b3`, `engines.rust_parity`, and `engines.python_b3` as `null`, and top-level `cross_arch`, `parity`, and `speedups` as `{}`. All other fleet exit codes succeeded (`r_rc = 0`, `stata_rc = 0`, `m4_rc = 0`, `ms5_rc = 0`).

### Same-Host Speedups & Multi-Core Scaling (`benchmarks/results.json`)

| Host & Comparison | Total Speedup | SEIR-V 5k×365d | EpiEstim 500d | ERT 250w |
| --- | ---: | ---: | ---: | ---: |
| `m4`: Rust (10t) vs Python NumPy/SciPy | **36.93×** | **36.94×** | **8.43×** | **66.18×** |
| `m5`: Rust (10t) vs R 4.6.2 | **44.24×** | **44.28×** | **2.66×** | **80.45×** |
| `mm4`: Rust (10t) vs StataNow 19.5 SE | **67.33×** | **67.42×** | **15.11×** | **63.93×** |

Within-host multi-core Rust scaling (`threads_scaling` in `benchmarks/results.json`, 1 thread vs $N$ threads on the full scale workload):
- `ms5` (1t `2,515.01 ms` → 18t `224.44 ms`): **`11.21×`** (`11.2057×`)
- `m4` (1t `2,774.43 ms` → 10t `569.21 ms`): **`4.87×`** (`4.8742×`)
- `m5` (1t `2,467.64 ms` → 10t `557.03 ms`): **`4.43×`** (`4.4300×`)
- `mm4` (1t `2,745.22 ms` → 10t `668.85 ms`): **`4.10×`** (`4.1044×`)

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, exact rational Butcher/Shampine coefficients, and algorithmic complexities are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Adaptive Dormand–Prince RK45 & Compartmental Models

Initial value problems $\dot{y} = f(t, y)$ on $[t_0, t_1]$ (forward or backward) are integrated using the 7-stage First-Same-As-Last (FSAL) Dormand–Prince $5(4)$ method (Dormand & Prince, 1980) with Hairer–Nørsett–Wanner initial step selection, scaled RMS error norm

$$\text{err} = \sqrt{\frac{1}{d}\sum_{j=0}^{d-1}\left(\frac{h \sum_{i=1}^{7} e_i k_{i,j}}{\mathrm{atol}_j + \mathrm{rtol}\cdot\max(|y_{n,j}|, |y_{n+1,j}|)}\right)^2} \le 1,$$

optional Gustaffson PI step control, and Shampine (1986) $C^1$-continuous quartic dense output $u(t_n + \theta h) = y_n + h(\theta Q_{\cdot,0} + \theta^2 Q_{\cdot,1} + \theta^3 Q_{\cdot,2} + \theta^4 Q_{\cdot,3})$ for `t_eval` grids and backward adjoint interpolation.

- **Homogeneous SIR ($d = 3$) & SEIR ($d = 4$):** Verified against the analytical SIR final-size relation $S_\infty = S_0 \exp(-\frac{\mathcal{R}_0}{N}(S_0 + I_0 - S_\infty))$ and the exact SEIR exponential growth rate $r = \frac{-(\sigma+\gamma)+\sqrt{(\sigma-\gamma)^2 + 4\sigma\gamma\mathcal{R}_0}}{2}$.
- **Age-stratified POLYMOD SEIR-V ($d = 8A$, canonical $A = 16$):** Tracks $(S_a, V_a, E_a, E_a^V, I_a, I_a^V, R_a, D_a)$ with Arregui et al. (2018) contact-matrix reciprocity symmetrization $C_{a,b} = \frac{N_a C_{a,b}^{\mathrm{raw}} + N_b C_{b,a}^{\mathrm{raw}}}{2 N_a}$, leaky vaccine efficacy $(\mathrm{ve}_S, \mathrm{ve}_I, \mathrm{ve}_D)$, optional waning $(\omega_V, \omega_R)$, vaccination schedule $\phi_a(t)$, and force of infection

$$\lambda_a(t) = q \, u_a \sum_{b=0}^{A-1} C_{a,b} \, \frac{I_b(t) + (1 - \mathrm{ve}_I) I_b^V(t)}{\tilde{N}_b(t)}.$$

Stratum mass $\sum_c c_a(t) = N_a$ is conserved identically. Ensemble statistics use Welford online moments (exact $n - 1$ DOF correction), Neumaier compensated summation, and Hyndman–Fan Type 7 quantiles.

### 2. Exact Next-Generation Matrix (NGM) $\mathcal{R}_0$ & Caswell Sensitivities

Following Diekmann, Heesterbeek & Roberts (2010, *JRSI*), the linearized infected subsystem $\dot{x} = (F - V)x$ defines the large-domain NGM $K_L = F V^{-1}$ (solved via partial-pivoting LU) and, by Sylvester's nonzero eigenvalue theorem, the exact $A \times A$ small-domain NGM:

$$(K_S)_{a,b} = \left[S_a^* + (1 - \mathrm{ve}_S)(1 - \mathrm{ve}_I) V_a^*\right] \frac{q \, u_a \, C_{a,b}}{\tilde{N}_b \, \gamma_b}, \qquad \mathcal{R}_0 = \rho(K_S(N, 0)).$$

Eigenvalues are computed via Householder Hessenberg reduction and Francis implicit double-shift QR iteration. Shifted inverse iteration yields right and left Perron eigenvectors ($K_S v = \rho v$, $K_S^T w = \rho w$, $\|v\|_1 = 1$, $w^T v = 1$), exact Caswell (2001) sensitivities $\partial \mathcal{R}_0 / \partial (K_S)_{a,b} = w_a v_b / (w^T v)$, elasticities summing to $1$, exact $q$-calibration $q^* = \mathcal{R}_0^{\mathrm{target}} / \rho(K_S|_{q=1})$, and post-vaccination gradients $\partial R_{\mathrm{eff}} / \partial v_a$.

### 3. Cori et al. (2013, *AJE*, EpiEstim) Exact Bayesian Gamma Posterior $R_t$

Given daily incidence $I_0, \dots, I_{T-1}$ and discrete shifted-Gamma serial interval weights $w_1, \dots, w_S$ (Cori et al., 2013, Web Appendix 11, using survival-function switching in the right tail to avoid cancellation), total infectiousness is $\Lambda_t = \sum_{s=1}^{\min(t, S)} I_{t-s} w_s$. Under a Poisson renewal likelihood and conjugate prior $R_{t_1, t_2} \sim \operatorname{Gamma}(a_0, \text{rate} = b_0)$ (default $\mu_0 = 5, \sigma_0 = 5 \implies a_0 = 1, b_0 = 0.2$):

$$R_{t_1, t_2} \mid I_{0..t_2} \sim \operatorname{Gamma}\!\left(a_0 + \sum_{u=t_1}^{t_2} I_u,\; \text{rate} = b_0 + \sum_{u=t_1}^{t_2} \Lambda_u\right).$$

Posterior mean, SD, mode, CV, $P(R_t > 1 \mid I) = Q(a_{\mathrm{post}}, b_{\mathrm{post}})$, and quantiles $\{0.025, 0.05, 0.25, 0.50, 0.75, 0.95, 0.975\}$ use Lanczos $\ln\Gamma$, series/Lentz incomplete gamma, and safeguarded-Halley quantile inversion. Also includes the `uncertain_si` Gamma-mixture extension, Poisson renewal QMLE (analytic, quasi-Poisson, and HC1 sandwich SEs), and regime-change tests.

### 4. Eichenbaum, Rebelo & Trabandt (2021, *RFS*) Epi-Macro Equilibrium

Agents maximize $\sum_{t=0}^{\infty} \beta^t [\bar{u} + \ln(c_t^j) - \frac{\theta}{2}(n_t^j)^2]$ subject to $(1 + \mu_t) c_t^j = A \phi^j n_t^j + \Gamma_t$ ($j \in \{s, i, r\}$). Susceptibles face endogenous infection probability

$$\tau_t = \pi_1 c_t^s (I_t C_t^i) + \pi_2 n_t^s (I_t N_t^i) + \pi_3 I_t,$$

producing a strictly concave labor FOC solved analytically via the cancellation-free Citardauq quadratic formula. Supports convex healthcare-congestion mortality $\pi_d(I_t) = \pi_{d0} + \kappa I_t^2$, vaccine arrival hazard $\delta_v$, and revenue-rebated containment taxes $\mu_t$. The $H$-week decentralized equilibrium is solved by forward–backward Bellman shooting accelerated with safeguarded Type-II Anderson acceleration (`m = 6`, `tol = 1e-12`).

### 5. Optimal Age-Targeted Vaccine Allocation

Solves $\min_{v \in \mathcal{C}} J(v)$ over the capped simplex $\mathcal{C} = \{v \in \mathbb{R}^A : 0 \le v_a \le u_a,\; \sum_a v_a \le B\}$ across five objectives: Deaths, Years of Life Lost (YLL), Total Infections, post-vaccination $R_{\mathrm{eff}}$, and monetized economic loss. ODE objective gradients are evaluated in one backward adjoint pass over the forward Shampine dense-output trajectory ($\partial J / \partial v_a = \psi_{V_a}(0) - \psi_{S_a}(0)$). Optimization runs multi-start (`Uniform`, `OldestFirst`, `HighestContactFirst`) Barzilai–Borwein projected gradient descent with Armijo backtracking, exact $O(A \log A)$ capped-simplex Euclidean projection, and KKT stationarity verification.

### Empirical Data Provenance

Public empirical anchors are documented in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) and streamed in $O(1)$ memory by `epidemic_core::io::summarize_cdc_empirical_files`:

- **CDC NCHS USALEEP (2010–2015):** `cdc_usaleep_real.csv` — 20,000 census tracts across 14 states (mean $e_0 = 78.775585$ yr, unbiased SD $= 3.969596$ yr, SE $= 0.028069$ yr).
- **CDC PLACES / U.S. Census ACS 5-Year (2017–2021):** `cdc_places_acs_real.csv` — 20,000 rows across 29 states (2,208 `AGE65` tracts, population-weighted `65+` share $= 0.16237277$; 2,360 valid `CROWD` tracts, weighted mean $= 3.659555\%$).
- Note: `us_age_pop_epidemic.csv` referenced in the initial brief template was not present in `$REAL_DATA_DIR` on this host; the real CDC USALEEP and PLACES/ACS datasets supply the empirical anchors.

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

### CLI Commands

```bash
# Self-contained showcase across all core estimators
./target/release/epidemic demo

# Run estimation on an incidence CSV, age-demographics CSV, or CDC USALEEP/PLACES file
./target/release/epidemic estimate \
  --input benchmarks/data/scale.csv \
  --output out/estimate.json \
  --threads 0

# Emit 6-pillar deterministic parity JSON (pass --demographics for CDC-anchored SEIR-V parity)
./target/release/epidemic parity \
  --input benchmarks/data/parity.csv \
  --demographics benchmarks/data/demographics_cdc_16.csv \
  --output out/parity.json

# Cold + warm scale benchmark (5,000 SEIR-V trajectories x 365d + 500d EpiEstim + 250w ERT)
./target/release/epidemic bench \
  --input benchmarks/data/scale.csv \
  --demographics benchmarks/data/demographics_cdc_16.csv \
  --runs 3 --threads 0 \
  --output out/bench.json
```

Fine-grained subcommands are also available: `sir`, `seir`, `seirv`, `ngm`, `epiestim`, `ert`, `vaccine-opt`, and `info`.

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

Wrappers in [`wrappers/`](wrappers/) call the compiled `epidemic` binary without PyO3, extendr, or compiled Stata plugins:

- **Python ([`wrappers/python/epidemic_py.py`](wrappers/python/epidemic_py.py)):** Stdlib + NumPy (`ep.ngm(r0=2.5)`, `ep.estimate(cases, threads=2)`, `ep.ert(horizon=250)`, `ep.vaccine_opt(...)`).
- **R ([`wrappers/r/epidemic.R`](wrappers/r/epidemic.R)):** Base R + optional `data.table`/`jsonlite` (`epidemic_ngm(r0 = 2.5)`, `epidemic_estimate(data = cases)`, `epidemic_ert(horizon = 250L)`).
- **Stata ([`wrappers/stata/epidemic.ado`](wrappers/stata/epidemic.ado)):** Exports dataset variables to CSV and parses JSON in built-in Mata (`epidemic cases, subcommand(estimate) threads(2)`, `epidemic, subcommand(ert) horizon(250)`).

---

## Numerical Parity & Verification

Target parity tolerance is **`1e-8`** across ODE trajectories, NGM $\mathcal{R}_0$, EpiEstim $R_t$ posterior mean/quantiles, ERT equilibrium paths, and vaccine optimization.

### Cross-Engine Scale Parity (`benchmarks/results.json`)

| Metric | Rust vs Rust (`ms5`/`m5`/`m4`/`mm4`) | vs Python (`m4`) | vs R 4.6.2 (`m5`) | vs StataNow 19.5 SE (`mm4`) |
| --- | ---: | ---: | ---: | ---: |
| `ngm_r0` (`2.5`, abs diff) | `0.000e+00` | `2.665e-15` | `8.882e-16` | `1.332e-15` |
| `epiestim_last_rt_mean` (500d, abs diff) | `0.000e+00` | `1.232e-14` | `1.232e-14` | `1.232e-14` |
| `ert_peak_infected` (abs diff) | `0.000e+00` | `1.804e-16` | `5.690e-16` | `5.412e-16` |
| `ert_final_deaths` (abs diff) | `0.000e+00` | `6.939e-18` | `6.072e-18` | `4.337e-18` |
| `ert_trough_consumption_pct` (abs diff) | `0.000e+00` | `3.251e-13` | `7.336e-13` | `1.457e-12` |
| `ert_welfare_w0` (~`8280.73`, abs diff) | `0.000e+00` | `5.457e-12` | `0.000e+00` | `1.819e-12` |

- **ERT max Euler residuals (`benchmarks/results.json`):** `9.506e-16` (Rust across all 4 hosts), `2.123e-15` (`python_m4`), `1.635e-15` (`r_m5`), `2.633e-15` (`stata_mm4`).
- **Cross-oracle parity across Python (`m4`), R (`m5`), and StataNow (`mm4`) in `benchmarks/results.json`:** Across the 6-pillar parity payloads (`sir_rk45`, `seir_rk45`, `polymod_seirv_ngm`, `epiestim`, `ert_macro_250w`, `vaccine_opt`), all **1,684** common scalar metrics agree within `max_abs_diff = 2.634e-09` (`sir_rk45.checkpoints[4].I`, relative difference `2.38e-14`), and all `vaccine_opt` KKT stationarity residuals are `< 3e-11`.
- **Monte Carlo ensemble means note:** On the 5,000-trajectory SEIR-V benchmark in `benchmarks/results.json`, mean final attack rate is `0.798602` in Rust vs `0.803278` (`python_m4`), `0.803026` (`r_m5`), and `0.804072` (`stata_mm4`). Two factors explain the difference: (1) the fleet `bench` run invoked Rust without `--demographics` (defaulting to built-in US ACS 16-age shares), whereas Python, R, and Stata loaded `benchmarks/data/demographics_cdc_16.csv`; and (2) independent PRNG streams (`Xoshiro256++` vs NumPy `PCG64`, R Mersenne-Twister, Stata Kiss64).
- **Local 6-pillar Rust-vs-Python parity suite ([`benchmarks/parity_summary.json`](benchmarks/parity_summary.json)):** Because `engines.rust_parity` is `null` in `benchmarks/results.json`, [`benchmarks/compare_parity.py`](benchmarks/compare_parity.py) provides the direct Rust-vs-Python parity check: **1,346 / 1,346** checks pass within `1e-8` (`sir_rk45` 24/24, `seir_rk45` 4/4, `polymod_seirv_ngm` 75/75, `epiestim` 1,172/1,172, `ert_macro_250w` 65/65, `vaccine_opt` 6/6; worst effective error `6.439e-14`; `vaccine_opt_doses_max_rel_diff = 0.0`). Re-run locally with:

```bash
python3 benchmarks/compare_parity.py --runs 3
```

### Local Verification Gate

[`scripts/verify.sh`](scripts/verify.sh) runs four strictly local checks with zero GitHub Actions:

1. Zero files under `.github/workflows/`.
2. `cargo fmt --all -- --check`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo test --workspace --release` (**55 tests**: `8` CLI integration tests, `13` core verification tests, `34` analytical / finite-difference / invariance / Monte Carlo integration tests).

```bash
bash scripts/verify.sh
```

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most:** Multi-trajectory adaptive ODE ensembles (**36.94×–67.42×** faster on 5,000 × 365d 16-group POLYMOD SEIR-V; **22,346.9 traj/s** on 18-thread `ms5`) and tightly coupled dynamic equilibrium shooting loops (**63.93×–80.45×** faster on 250-week ERT equilibrium, `0.168–0.206 ms` vs `12–15 ms`). On the 500-day EpiEstim stage, Rust also outperforms every baseline (`0.461–1.191 ms` vs `2.000 ms` in R, `7.271 ms` in Python, `18.000 ms` in StataNow).
- **Single-core vs multi-core scaling:** Parallelism scales smoothly across physical cores on the 5,000-trajectory SEIR-V ensemble (`4.10×` on `mm4` 10t, `4.43×` on `m5` 10t, `4.87×` on `m4` 10t, `11.21×` on `ms5` 18t) with bit-identical results regardless of thread count. Single-trajectory ODEs, `16×16`/`64×64` NGM eigensolves, and 250-week ERT equilibria execute serially in `< 1 ms`.
- **Primary-host timeout in `results.json`:** `benchmarks/results.json` records `primary_rc = 124` on host `b3`, leaving `rust_b3`, `rust_parity`, and `python_b3` as `null`. All cross-engine speedups above are strictly same-host ratios (`m4`, `m5`, `mm4`) where both Rust and the baseline completed cleanly (`rc = 0`).
- **ODE stiffness:** Dormand–Prince RK45 is an explicit solver suited to non-stiff and moderately stiff compartmental ODEs. Extreme stiffness ($\gg 10^3\,\mathrm{day}^{-1}$) shrinks the step size and returns `EpidemicError::StepSizeUnderflow` or `MaxStepsExceeded` cleanly instead of silently integrating inaccurately; implicit solvers (Radau/BDF) are not implemented.
- **CLI demographics default:** `epidemic bench` and `epidemic parity` default to built-in US ACS 16-age shares unless `--demographics <csv>` is passed. Supply `--demographics benchmarks/data/demographics_cdc_16.csv` for exact cross-engine parity on POLYMOD SEIR-V and vaccine optimization.
- **Non-convex vaccine optimization:** Multi-start Barzilai–Borwein PGD (`Uniform`, `OldestFirst`, `HighestContactFirst`) verifies local KKT stationarity residuals (`< 1e-11` in parity checks), not a global branch-and-bound certificate.
- **No external BLAS/LAPACK or SIMD intrinsics:** Pure base Rust keeps builds archival and dependency-free, while trailing tuned vendor BLAS/LAPACK on dense matrix problems much larger than $A \sim 100$.

---

## License

MIT — see [`LICENSE`](LICENSE).

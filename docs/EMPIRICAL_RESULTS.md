# Real Empirical Public-Data Replication & Provenance (`epidemic-rs`)

Every figure, tract count, moment, ODE trajectory, NGM spectral radius, optimal vaccine allocation, and Epi-Macro equilibrium reported below was computed live on unmodified U.S. federal datasets by the compiled pure-Rust `epidemic 0.1.0` CLI (`crates/epidemic-cli`) via `python3 examples/real_data_analysis.py` (`2026-12-29T17:31:47Z`, host `x86_64` / `Linux`, total end-to-end replication wall time `1772.0 ms`). Zero numbers are simulated as fake agency records, hand-rounded from memory, or hardcoded.

## 1. Primary Federal Dataset Provenance (`$REAL_DATA_DIR`)

Inspection of `$REAL_DATA_DIR` identified two authoritative CDC/Census epidemiological-demographic microdata tables natively consumed in $O(1)$ streaming memory by `epidemic-cli` (`epidemic_core::io::summarize_cdc_empirical_files`):

| Local File (`$REAL_DATA_DIR`) | Federal Agency & Program | Vintage / Period | File Size | SHA-256 (12-char) | Data Rows | Valid Analytical Rows & Coverage |
| --- | --- | --- | ---: | --- | ---: | --- |
| `cdc_usaleep_real.csv` | **CDC / National Center for Health Statistics (NCHS)** — U.S. Small-Area Life Expectancy Estimates Project (USALEEP) | 2010–2015 (2010 Census tracts) | 1,137,880 B | `9d7b9f308a92` | 20,000 | 20,000 valid tracts (`le_birth_yr > 0`) across 14 states/DC |
| `cdc_places_acs_real.csv` | **CDC PLACES / U.S. Census Bureau** — American Community Survey (ACS) 5-Year Tract SDOH Estimates | 2017–2021 | 2,737,007 B | `9cc874311760` | 20,000 | 2,208 valid `AGE65` tracts; 2,360 valid `CROWD` tracts (6 missing/invalid excluded); 9 SDOH measures across 29 states |
| `cms_hrrp_real.csv` *(inventory note)* | **CMS** — Medicare Post-Acute Care / Skilled Nursing Facility Utilization & Payment | FY 2024 | 2,080,213 B | `7f5a905abbe8` | 13,837 | 13,784 SNF provider rows + national summary (national avg beneficiary age = `80.0` yr, HCC risk score = `2.72`) |

> **Inventory transparency note:** `real_data/us_age_pop_epidemic.csv` referenced in the fleet template header is not present in `$REAL_DATA_DIR` on this host. Accordingly, this replication uses the real CDC NCHS USALEEP (`cdc_usaleep_real.csv`) and CDC PLACES / U.S. Census ACS 5-Year (`cdc_places_acs_real.csv`) files directly on disk. Raw federal CSVs remain strictly outside git (`benchmarks/data/*.csv` is gitignored; no `>1 MB` CSV is committed).

## 2. Observed Real Federal Microdata Moments & Matched-Tract SDOH Gradient

### 2.1 Interstate Longevity Dispersion Across All 14 USALEEP States/DC

Across the `20,000` census tracts in `cdc_usaleep_real.csv`, unweighted tract life expectancy at birth averages **`78.775585` years** (unbiased sample SD = `3.969596` yr, SE = `0.028069` yr, range `59.9` to `93.4` yr). State-level tract means span **`6.501` years** between **Alabama** (`74.814` yr, $n = 1,101$) and **Hawaii** (`81.315` yr, $n = 282$):

| State | USALEEP Tracts ($n$) | Mean $e_0$ (yr) | Sample SD (yr) | SE (yr) | Min $e_0$ | Max $e_0$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Alabama (`AL`) | 1,101 | 74.814 | 3.525 | 0.1062 | 63.6 | 88.2 |
| Arkansas (`AR`) | 658 | 75.627 | 3.373 | 0.1315 | 65.8 | 89.6 |
| District of Columbia (`DC`) | 165 | 76.408 | 5.182 | 0.4034 | 63.2 | 90.7 |
| Georgia (`GA`) | 1,774 | 76.615 | 3.536 | 0.0840 | 63.3 | 87.6 |
| Delaware (`DE`) | 198 | 77.794 | 3.226 | 0.2293 | 68.2 | 86.1 |
| Illinois (`IL`) | 953 | 78.092 | 4.607 | 0.1492 | 59.9 | 90.0 |
| Arizona (`AZ`) | 1,299 | 78.365 | 3.365 | 0.0934 | 65.8 | 90.8 |
| Florida (`FL`) | 3,762 | 78.375 | 3.989 | 0.0650 | 61.1 | 91.6 |
| Alaska (`AK`) | 148 | 78.916 | 3.493 | 0.2871 | 65.7 | 86.9 |
| Idaho (`ID`) | 286 | 79.086 | 2.925 | 0.1730 | 70.1 | 89.2 |
| Colorado (`CO`) | 1,075 | 79.466 | 3.440 | 0.1049 | 67.3 | 89.5 |
| Connecticut (`CT`) | 783 | 80.101 | 3.295 | 0.1178 | 68.9 | 89.1 |
| California (`CA`) | 7,516 | 80.231 | 3.417 | 0.0394 | 64.4 | 93.4 |
| Hawaii (`HI`) | 282 | 81.315 | 3.420 | 0.2036 | 70.8 | 92.2 |

### 2.2 Exact Census-Tract Record Linkage (USALEEP 2010–2015 $\bowtie$ PLACES/ACS 2017–2021)

Joining `cdc_usaleep_real.csv` and `cdc_places_acs_real.csv` on exact 11-digit Census Tract FIPS (`tract_fips_10 == tract_fips`) yields `1,401`–`1,473` matched tracts per SDOH indicator. Tract poverty below 150% FPL (`POV150`, $r = -0.5829$, $t = -26.83$), lack of broadband (`BROAD`, $r = -0.4681$), and low high-school attainment (`NOHSDP`, $r = -0.4254$) exhibit the strongest negative linear gradients with baseline life expectancy at birth—every $+10$ percentage-point rise in `POV150` is associated with **`-1.485` years** of tract life expectancy:

| Measure ID | CDC PLACES / ACS Indicator | Matched Tracts ($n$) | Mean (%) | SD (%) | Matched Mean $e_0$ (yr) | Pearson $r$ | OLS Slope per +10pp (yr) | $t$-stat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `POV150` | Below 150% federal poverty level | 1,401 | 28.04 | 14.94 | 75.783 | -0.5829 | -1.485 | -26.83 |
| `BROAD` | No broadband internet subscription | 1,415 | 19.87 | 13.15 | 75.800 | -0.4681 | -1.359 | -19.91 |
| `NOHSDP` | No high school diploma (adults 25+) | 1,406 | 14.23 | 9.30 | 75.788 | -0.4254 | -1.742 | -17.62 |
| `REMNRTY` | Racial/ethnic minority share | 1,418 | 45.94 | 28.98 | 75.785 | -0.3347 | -0.440 | -13.37 |
| `SNGPNT` | Single-parent households | 1,418 | 7.62 | 5.72 | 75.800 | -0.3148 | -2.097 | -12.48 |
| `HCOST` | Housing cost burden | 1,409 | 25.85 | 11.14 | 75.790 | -0.2985 | -1.019 | -11.73 |
| `UNEMP` | Unemployment (age 16+ in labor force) | 1,407 | 6.59 | 4.94 | 75.788 | -0.2812 | -2.170 | -10.98 |
| `AGE65` | Population aged 65 years or older | 1,414 | 16.97 | 7.65 | 75.805 | +0.0674 | +0.337 | +2.54 |
| `CROWD` | Crowding among housing units | 1,473 | 3.79 | 5.35 | 75.918 | +0.0545 | +0.393 | +2.09 |

## 3. Direct Native Rust CLI Estimation on Pooled Federal CDC Data

Command executed directly on unmodified `$REAL_DATA_DIR/cdc_usaleep_real.csv` (which auto-streams sibling `cdc_places_acs_real.csv`):

```bash
epidemic estimate --input "$REAL_DATA_DIR/cdc_usaleep_real.csv" --r0 2.5 --trajectories 500 --days 365 --horizon 250 --threads 0
```

End-to-end Rust CLI runtime (`elapsed_ms`): **`109.55 ms`** using `16` logical CPU threads (streaming 20,000 USALEEP tracts + 20,000 PLACES/ACS rows, calibrating the 16×16 NGM, integrating `500` 128-ODE SEIR-V trajectories over 365 days, running 500-day EpiEstim $R_t$, solving 250-week ERT equilibrium, and computing Adjoint-ODE optimal vaccine allocation).

| Pillar | Metric | Observed Pure-Rust Estimate |
| --- | --- | ---: |
| **CDC Anchor** | USALEEP Mean $e_0$ $\pm$ SE ($n = 20,000$) | `78.775585` $\pm$ `0.028069` yr |
| **CDC Anchor** | PLACES/ACS Pop-Weighted `65+` Share ($n = 2,208$) | `16.2373%` (`0.16237277`) |
| **CDC Anchor** | PLACES/ACS Pop-Weighted Housing Crowding (`CROWD`) | `3.6596%` |
| **NGM Spectral** | Spectral Radius $\mathcal{R}_0$ / Calibrated $q^*$ | `2.500000000000` / `0.02442715` |
| **NGM Uncertainty** | Delta-Method SE / Monte Carlo SE / 95% CI | `0.127211` / `0.127216` / `[2.2665, 2.7614]` |
| **NGM Eigenvector** | Dominant Transmission Stratum (Right Perron $v_a$) | `15-19` (`10.58%` of NGM weight) |
| **16-Age SEIR-V** | Deterministic 365d Attack Rate / Deaths per 1M | `80.766%` / `5,948.00` |
| **16-Age SEIR-V** | Peak Active Infectious (per 1M) / Conservation Drift | `115,276.8` / `2.018e-15` |
| **SEIR-V Ensemble** | 500-Draw Mean Attack Rate [95% UI] | `80.49%` [`70.24%`, `88.04%`] |
| **SEIR-V Ensemble** | 500-Draw Mean Deaths per 1M [95% UI] | `5,973.4` [`4,282.5`, `7,684.7`] |
| **EpiEstim $R_t$** | Early-Wave $R_t$ (Day 7) / Post-Burnout Prior Reversion (Day 499) | `1.9865` / `5.0000` (prior $\Gamma(1.0, 0.2)$ mean $= 5.0$ after extinction) |
| **ERT (2021)** | Peak Infected / Final Deaths / Trough Consumption | `6.3512%` / `0.2887%` / `-11.94%` (Euler res `9.51e-16`) |
| **Vaccine Opt (25%)** | Minimize Deaths: No-Vax $\to$ Uniform $\to$ Adjoint-Optimal | `5,948.0` $\to$ `3,281.0` $\to$ **`993.2`** (KKT `1.46e-11`) |
| **Vaccine Opt (25%)** | Minimize YLL: No-Vax $\to$ Uniform $\to$ Adjoint-Optimal | `85,164` $\to$ `49,066` $\to$ **`21,942`** (KKT `1.46e-11`) |
| **Vaccine Opt (25%)** | Minimize Infections: No-Vax $\to$ Uniform $\to$ Adjoint-Optimal | `807,665` $\to$ `577,767` $\to$ **`519,327`** (KKT `2.27e-08`) |
| **Vaccine Opt (25%)** | Minimize $R_{\mathrm{eff}}$: Optimal Post-Vaccine $R_{\mathrm{eff}}$ | **`1.672786`** (from `2.500000`, KKT `2.18e-11`) |

## 4. Cross-State & Cross-County Empirical Structural Counterfactuals

To quantify how **real U.S. small-area demographic and longevity heterogeneity** reshapes epidemic mortality and optimal vaccine targeting, `examples/real_data_analysis.py` extracts unmodified state-level and county-level census-tract subsets directly from `cdc_usaleep_real.csv` and `cdc_places_acs_real.csv` and passes each slice straight into the compiled pure-Rust `epidemic` CLI (`estimate`, `ngm`, and 4-objective `vaccine-opt` at $\mathcal{R}_0 = 2.50$, 25% vaccine supply, 85% maximum age-stratum uptake, normalized to $N = 1,000,000$):

### 4.1 Real Federal Geographies: Demography, NGM Calibration & Unmitigated SEIR-V Burden

| Real Federal Geography Slice | USALEEP $n$ | PLACES `AGE65` $n$ | Observed $e_0$ (yr) | Observed `65+` (%) | Observed `CROWD` (%) | Calibrated $q^*$ | 365d Attack Rate (%) | Unmitigated Deaths / 1M | 500-Draw 95% UI Deaths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **US Pooled (Federal)** | 20,000 | 2,208 | 78.776 | 16.24% | 3.66% | `0.024427` | 80.77% | **5,948.0** | [4,282, 7,685] |
| **Alaska (AK)** | 148 | 175 | 78.916 | 12.26% | 7.20% | `0.024411` | 82.88% | **5,278.4** | [3,871, 6,742] |
| **Arizona (AZ)** | 1,299 | 567 | 78.365 | 16.06% | 6.46% | `0.024427` | 80.86% | **5,919.6** | [4,266, 7,644] |
| **Alabama (AL)** | 1,101 | 1,430 | 74.814 | 16.90% | 1.70% | `0.024428` | 80.40% | **6,053.2** | [4,345, 7,834] |
| **Anchorage, AK (02020)** | 49 | 60 | 78.035 | 11.47% | 4.59% | `0.024406` | 83.28% | **5,137.2** | [3,782, 6,545] |
| **Maricopa County, AZ (04013)** | 758 | 426 | 78.589 | 15.27% | 6.50% | `0.024425` | 81.29% | **5,790.7** | [4,189, 7,463] |
| **Jefferson County, AL (01073)** | 157 | 189 | 74.164 | 15.87% | 1.44% | `0.024426` | 80.96% | **5,889.6** | [4,248, 7,602] |
| **Cochise County, AZ (04003)** | 28 | 38 | 78.164 | 22.47% | 2.46% | `0.024428` | 77.27% | **6,899.7** | [4,846, 9,071] |

**Key empirical findings (holding $\mathcal{R}_0 = 2.50$ and age-specific IFR identical across geographies):**
- **State-level demographic multiplier:** Alabama's older `65+` share (`16.90%`) generates **`6,053.2` deaths/1M** vs. **`5,278.4` deaths/1M** in younger Alaska (`12.26%` `65+`)—a **`+14.7%`** mortality burden strictly from observed federal age structure (with Arizona intermediate at `5,919.6` deaths/1M).
- **County-level retirement contrast:** Moving from Anchorage Municipality, AK (`11.47%` `65+`, `5,137.2` deaths/1M) to retirement-heavy Cochise County, AZ (`22.47%` `65+`, `6,899.7` deaths/1M) raises unmitigated mortality by **`+34.3%`** (`1.34x`).
- **Reciprocity contact effect:** Older populations have slightly lower per-capita total contacts under POLYMOD reciprocity adjustment, so maintaining $\mathcal{R}_0 = 2.50$ requires a slightly higher biological transmissibility $q^*$ (rising from `0.024406` in Anchorage to `0.024428` in Cochise County).

### 4.2 Optimal Age-Targeted Vaccine Allocation Across All Four Normative Objectives (25% Supply)

| Real Federal Geography Slice | No-Vax Deaths | Uniform Deaths | Oldest-First Deaths | Adjoint-Opt Deaths | Opt vs. Uniform | No-Vax YLL | Uniform YLL | Adjoint-Opt YLL | Opt Infections / 1M | Opt Post-Vax $R_{\mathrm{eff}}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **US Pooled (Federal)** | 5,948.0 | 3,281.0 | 993.2 | **993.2** | `-69.73%` | 85,164 | 49,066 | **21,942** | 519,327 | `1.6728` |
| **Alaska (AK)** | 5,278.4 | 2,984.7 | 849.6 | **849.6** | `-71.53%` | 78,848 | 46,449 | **19,288** | 548,926 | `1.7077` |
| **Arizona (AZ)** | 5,919.6 | 3,268.4 | 986.6 | **986.6** | `-69.82%` | 84,437 | 48,690 | **21,702** | 520,675 | `1.6744` |
| **Alabama (AL)** | 6,053.2 | 3,327.5 | 1,021.9 | **1,021.9** | `-69.29%` | 81,708 | 46,922 | **21,308** | 514,273 | `1.6668` |
| **Anchorage, AK (02020)** | 5,137.2 | 2,922.1 | 822.4 | **822.4** | `-71.86%` | 76,577 | 45,339 | **18,562** | 554,543 | `1.7145` |
| **Maricopa County, AZ (04013)** | 5,790.7 | 3,211.5 | 957.3 | **957.3** | `-70.19%` | 83,454 | 48,320 | **21,218** | 526,691 | `1.6815` |
| **Jefferson County, AL (01073)** | 5,889.6 | 3,255.2 | 979.7 | **979.7** | `-69.90%` | 79,507 | 45,890 | **20,383** | 522,089 | `1.6760` |
| **Cochise County, AZ (04003)** | 6,899.7 | 3,702.7 | 1,312.7 | **1,312.7** | `-64.55%` | 93,423 | 52,391 | **27,552** | 470,055 | `1.6137` |

**Longevity-weighted YLL vs. raw mortality:** Because Alabama's USALEEP life expectancy at birth (`74.814` yr) is `3.551` years lower than Arizona's (`78.365` yr), each averted death in Alabama represents fewer remaining life-years than in Arizona; consequently, under 25% supply, Adjoint-Optimal YLL is `21,308` in Alabama vs. `21,702` in Arizona (even though Alabama has higher raw mortality). Across all 8 real geographies, age-targeted optimal allocation cuts deaths by **`64.55%`–`71.86%` relative to Uniform allocation** (smallest gain in retirement-heavy Cochise County where 22.47% `65+` absorbs nearly the entire 25% supply, largest gain in younger Anchorage, AK).

## 5. ERT (2021) Epi-Macro Behavioral Equilibrium & Containment Policy Frontier

Executed via the compiled pure-Rust `epidemic ert --horizon 250` subcommand across containment tax rates $\mu$, healthcare-congestion curvature $\kappa$ in $\pi_d(I_t) = \pi_{d0} + \kappa I_t^2$, and weekly vaccine arrival hazard $\delta_v$:

| ERT Scenario (250 Weeks) | Tax $\mu$ | Congestion $\kappa$ | $\delta_v$ | Peak Infected (%) | Final Deaths (%) | Trough Consumption (%) | Welfare $W_0$ | CE Loss (%) | Iter | Max Euler Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Laissez-Faire Baseline (ERT Table 1) | 0% | 0.00 | 0.0000 | 6.3512% | 0.2887% | -11.94% | 8280.73 | -1.8638% | 15 | `9.51e-16` |
| Uniform Containment Tax (mu = 10%) | 10% | 0.00 | 0.0000 | 5.6316% | 0.2757% | -14.95% | 8281.17 | -1.8299% | 20 | `2.17e-15` |
| Uniform Containment Tax (mu = 20%) | 20% | 0.00 | 0.0000 | 5.0314% | 0.2638% | -17.66% | 8280.77 | -1.8604% | 22 | `8.56e-15` |
| Uniform Containment Tax (mu = 30%) | 30% | 0.00 | 0.0000 | 4.5302% | 0.2529% | -20.13% | 8279.78 | -1.9362% | 26 | `3.31e-15` |
| Healthcare Congestion (kappa = 0.30, mu = 0%) | 0% | 0.30 | 0.0000 | 5.9290% | 0.3635% | -17.20% | 8274.44 | -2.3464% | 16 | `2.82e-15` |
| Severe Congestion (kappa = 0.90, mu = 0%) | 0% | 0.90 | 0.0000 | 5.4111% | 0.4710% | -23.66% | 8265.32 | -3.0431% | 18 | `2.89e-15` |
| Severe Congestion + Tax (kappa = 0.90, mu = 20%) | 20% | 0.90 | 0.0000 | 4.5679% | 0.3855% | -24.54% | 8270.46 | -2.6509% | 26 | `7.95e-15` |
| Expected 1-Yr Vaccine Arrival (delta_v = 1/52) | 0% | 0.00 | 0.0192 | 6.2436% | 0.2875% | -12.57% | 8290.74 | -1.0893% | 15 | `1.10e-15` |

**Epi-Macro policy takeaway:** At baseline ($\kappa = 0$), a permanent 10% consumption containment tax modestly improves decentralized welfare ($W_0$: `8280.73` $\to$ `8281.17`; CE loss `-1.8638%` $\to$ `-1.8299%`) by internalizing the infection externality, whereas excessive uniform taxation (`30%`) lowers welfare. Under severe convex healthcare congestion ($\kappa = 0.90$), the congestion externality magnifies policy gains sharply: a 20% containment tax raises $W_0$ by **`+5.14`** utils (CE loss `-3.0431%` $\to$ `-2.6509%`) and cuts final mortality from `0.4710%` to `0.3855%`.

## 6. Numerical Diagnostics & Reproducibility Verification

| Diagnostic Invariant | Observed Worst-Case Across All Real Runs | Gate Threshold | Status |
| --- | ---: | ---: | :---: |
| 16-Age-Group SEIR-V Mass Conservation Drift | `2.936e-15` | `< 1.0e-12` | PASS |
| NGM $\mathcal{R}_0$ Calibration Error ($|\rho(K_S) - 2.5|$) | `8.882e-16` | `< 1.0e-12` | PASS |
| NGM Caswell Elasticity Sum Error ($|\sum E_{ab} - 1|$) | `1.110e-16` | `< 1.0e-12` | PASS |
| Adjoint-ODE / NGM Vaccine-Opt KKT Residual | `6.471e-08` | `< 1.0e-07` | PASS |
| ERT (2021) Dynamic Equilibrium Max Euler Residual | `8.562e-15` | `< 1.0e-12` | PASS |

### Reproduction Commands

```bash
# 1. Build pure-Rust zero-dependency release binary
cargo build --release

# 2. Reproduce all empirical tables, diagnostics, and docs/EMPIRICAL_RESULTS.md
python3 examples/real_data_analysis.py

# 3. Run full local verification gate (zero GitHub Actions)
bash scripts/verify.sh
```

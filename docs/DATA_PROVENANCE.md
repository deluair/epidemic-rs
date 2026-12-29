# Data Provenance (`epidemic-rs`)

Every empirical anchor used in `epidemic-rs` comes from public U.S. federal datasets stored locally in `$REAL_DATA_DIR` (gitignored and never committed above 2 MB).

## 1. Real Federal Datasets Used (`$REAL_DATA_DIR`)

| Local File | Agency & Program | Period / Vintage | Rows on Disk | Valid Rows Used | Key Columns & Verified Moments |
| --- | --- | --- | ---: | ---: | --- |
| `cdc_usaleep_real.csv` | CDC NCHS U.S. Small-Area Life Expectancy Estimates Project (USALEEP) | 2010–2015 (2010 tracts) | 20,000 | 20,000 (`le_birth_yr > 0`) | 14 states; mean $e_0 = 78.775585$ yr, unbiased sample SD $= 3.969596$ yr, SE $= 0.028069$ yr |
| `cdc_places_acs_real.csv` | CDC PLACES / U.S. Census ACS 5-Year Tract Estimates | 2017–2021 | 20,000 | 2,208 `AGE65`; 2,360 `CROWD` | 29 states; population-weighted `AGE65` share $= 0.16237277$ (16.24%); population-weighted `CROWD` $= 3.659555\%$ (6 `CROWD` rows excluded as missing/invalid) |

Note on `us_age_pop_epidemic.csv`: referenced in the initial brief template, but not present in `$REAL_DATA_DIR` on this host. `cdc_usaleep_real.csv` and `cdc_places_acs_real.csv` are the two CDC/ACS epidemiological-demographic CSVs available locally and are loaded directly in streaming O(1) memory by `epidemic_core::io::summarize_cdc_empirical_files`.

## 2. Deterministic Benchmark & Parity Datasets (`benchmarks/data/`, gitignored)

Generated deterministically by `benchmarks/generate_data.py` (fixed seed = `42`) using the verified CDC empirical anchors above:

1. `benchmarks/data/demographics_cdc_16.csv` (16 rows, `age_group,population,susceptibility,ifr,remaining_life_expectancy`):
   - Matches `epidemic_core::io::AgeDemographics` schema identically.
   - Population (`1,000,000` normalized cohort) follows the ACS 16-bracket shape rescaled so strata `65-69`, `70-74`, `75+` sum exactly to the real CDC PLACES/ACS population-weighted `65+` share (`0.16237277`).
   - Remaining life expectancy per 5-year bracket is rescaled so bracket `0-4` aligns to real USALEEP mean `e_0 - 2.25` yr.
   - Age-stratified IFR uses the respiratory-pathogen gradient from O'Driscoll et al. / CDC (`0.00002` to `0.1150`).
   - Paired with the canonical 16-age-group POLYMOD all-contacts matrix (Mossong et al., 2008; Prem et al., 2017) with Arregui et al. (2018) demographic reciprocity symmetrization.
2. `benchmarks/data/parity.csv` (150 rows, `date,cases`, `2020-03-01` to `2020-07-28`):
   - First 150 days of the deterministic multi-wave Poisson incidence series simulated from the CDC-anchored 16-age-group POLYMOD SEIR-V ODE (`solve_ivp`, RK45, `rtol=1e-10, atol=1e-12`) with seasonal forcing and waning immunity.
3. `benchmarks/data/scale.csv` (500 rows, `date,cases`, `2020-03-01` to `2021-07-13`):
   - Full 500-day multi-wave daily incidence series used for the benchmark workload (`16-age-group POLYMOD SEIR-V: 365d x 5,000 trajectories` + `500d EpiEstim R_t` + `250w ERT Epi-Macro`).

## 3. Literature Baselines (No Mock Production Claims)

- Mossong et al. (2008, *PLoS Medicine*): POLYMOD 16-age-group contact matrix structure.
- Cori et al. (2013, *American Journal of Epidemiology*): shifted-Gamma serial interval (`mean = 4.7`, `std = 2.9`) and conjugate Gamma prior (`mean = 5.0`, `std = 5.0`, `a0 = 1.0`, `b0 = 0.2`).
- Eichenbaum, Rebelo & Trabandt (2021, *Review of Financial Studies*, Table 1): weekly discount factor `0.96^(1/52)`, `theta = 1/28^2`, `A = 39.835`, `phi = 0.8`, illness duration 18 days, CFR `0.005`, transmission shares `(1/6, 1/6, 2/3)`.
- Diekmann, Heesterbeek & Roberts (2010, *JRSI*): Next-Generation Matrix spectral radius construction.

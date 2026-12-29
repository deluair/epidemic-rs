//! Zero-dependency production command-line interface for `epidemic-rs`.
//!
//! Parses subcommands and flags strictly with `std::env::args` (zero external crates).
//! Supports high-level production workflows (`estimate`, `parity`, `bench`, `demo`) alongside
//! fine-grained model subcommands (`sir`, `seir`, `seirv`, `ngm`, `epiestim`, `ert`, `vaccine-opt`, `info`).

#![deny(unsafe_code)]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use epidemic_core::compartmental::{
    estimate_exponential_growth_rate_parallel, polymod_baseline_contact_matrix_16,
    polymod_reciprocity_adjust, run_seirv_ensemble, sir_final_size, AgeSeirvModel, AgeSeirvParams,
    ContactScaling, SeirModel, SeirParams, SeirvCompartment, SirModel, SirParams, UncertaintySpec,
    VaccinationSchedule, VaccineEfficacy, POLYMOD_AGE_LABELS_16, SEIRV_COMPARTMENTS_PER_AGE,
};
use epidemic_core::epiestim::{
    discrete_si_gamma, estimate_renewal_qmle_parallel, estimate_rt_parallel, EpiEstimConfig,
    GammaPrior, SerialInterval,
};
use epidemic_core::ert_macro::{
    simulate_ert_fixed_behavior, solve_ert_containment, solve_ert_equilibrium, ErtParams,
    ErtSolverConfig,
};
use epidemic_core::io::{
    anchor_16_age_demographics, read_contact_matrix_csv, read_csv_file,
    summarize_cdc_empirical_files, AgeDemographics, CdcEmpiricalSummary, CsvTable, IncidenceSeries,
    JsonValue, StreamingCsvReader,
};
use epidemic_core::linalg::{neumaier_sum, quantile_sorted, WelfordStats};
use epidemic_core::ngm::{
    age_seirv_large_domain_fv, age_seirv_r0, calibrate_q_for_r0, compute_ngm,
    estimate_ngm_r0_uncertainty_parallel, reff_vaccine_gradient,
};
use epidemic_core::ode::{solve_rk45, Rk45Config};
use epidemic_core::vaccine_opt::{
    compare_allocation_strategies_parallel, optimize_vaccine_allocation_parallel,
    AllocationConstraints, AllocationObjective, VaccineOptimizerConfig,
};
use epidemic_core::{EpidemicError, Result};

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default US 16-age-group population shares (US Census ACS 5-year profile, summing to 1.0).
const US_AGE_SHARES_16: [f64; 16] = [
    0.0568, 0.0604, 0.0631, 0.0642, 0.0655, 0.0682, 0.0695, 0.0668, 0.0628, 0.0604, 0.0627, 0.0642,
    0.0638, 0.0558, 0.0462, 0.0696,
];

/// Default age-stratified IFR anchored to O'Driscoll / CDC respiratory-pathogen age gradient.
const DEFAULT_IFR_16: [f64; 16] = [
    0.00003, 0.00002, 0.00002, 0.00004, 0.00008, 0.00015, 0.00030, 0.00055, 0.0010, 0.0018, 0.0035,
    0.0065, 0.0125, 0.0240, 0.0480, 0.1150,
];

/// Default remaining life expectancy (years) per 5-year bracket anchored to CDC NCHS USALEEP.
const DEFAULT_LE_16: [f64; 16] = [
    76.5, 71.7, 66.8, 61.9, 57.1, 52.3, 47.6, 42.9, 38.3, 33.7, 29.2, 24.9, 20.8, 16.9, 13.3, 8.2,
];

fn print_usage() {
    println!(
        "\
epidemic {VERSION} — Pure-Rust Epidemiological-Economic Modeling CLI

USAGE:
    epidemic <COMMAND> [OPTIONS]

PRODUCTION COMMANDS:
    estimate     Run epidemiological-economic estimation on CSV data (JSON + elapsed_ms)
    parity       Run exact numerical parity suite on CSV or canonical inputs (JSON output)
    bench        Run cold + warm end-to-end benchmark (5,000 SEIR-V + 500d EpiEstim + 250w ERT)
    demo         Run self-contained synthetic showcase and print formatted summary

MODEL SUBCOMMANDS:
    sir          Simulate homogeneous SIR trajectory (Dormand-Prince RK45)
    seir         Simulate homogeneous SEIR trajectory (Dormand-Prince RK45)
    seirv        Run 16-age-group POLYMOD SEIR-V simulation or uncertainty ensemble
    ngm          Compute exact Next-Generation Matrix (NGM) R0 & Caswell sensitivities
    epiestim     Estimate Cori et al. (2013) Bayesian Gamma posterior Rt time series
    ert          Solve Eichenbaum-Rebelo-Trabandt (2021) Epi-Macro equilibrium
    vaccine-opt  Optimize age-targeted vaccine allocation (adjoint ODE / NGM PGD)
    info         Print compiled model defaults and 16-group POLYMOD age strata

COMMON OPTIONS:
    --input <csv>       Input CSV file (incidence series, age demographics, or CDC USALEEP/PLACES)
    --output <json>     Write deterministic JSON output to file (also printed to stdout)
    --threads <N>       Worker thread count (0 = all available logical cores)
    --runs <K>          Number of warm benchmark runs (default: 3)
    -h, --help          Print help information
    -V, --version       Print version information"
    );
}

fn print_info() {
    let rk = Rk45Config::default();
    let epi = EpiEstimConfig::default();
    let ert = ErtParams::ert_2021_baseline(250);
    let cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    println!("epidemic-rs v{VERSION} (pure Rust std, zero external dependencies)");
    println!("Available CPU threads: {cores}");
    println!("RK45 defaults: rtol={:.1e}, atol={:.1e}", rk.rtol, rk.atol);
    println!(
        "EpiEstim defaults: window_size={}, prior_shape={:.3}, prior_rate={:.3}",
        epi.window_size, epi.prior.shape, epi.prior.rate
    );
    println!(
        "ERT (2021) baseline (H={}w): n_ss={:.2} hr/wk, c_ss=${:.2}/wk, beta={:.6}",
        ert.horizon,
        ert.steady_state_hours(),
        ert.steady_state_consumption(),
        ert.beta
    );
    println!(
        "POLYMOD 16 age strata: {}",
        POLYMOD_AGE_LABELS_16.join(", ")
    );
}

/// Zero-dependency CLI key-value parser supporting `--key val`, `--key=val`, and `--flag`.
fn parse_flags(args: &[String]) -> Result<HashMap<String, String>> {
    let mut map = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if let Some(rest) = arg.strip_prefix("--") {
            if let Some((k, v)) = rest.split_once('=') {
                map.insert(k.to_string(), v.to_string());
                i += 1;
            } else if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                map.insert(rest.to_string(), args[i + 1].clone());
                i += 2;
            } else {
                map.insert(rest.to_string(), "true".to_string());
                i += 1;
            }
        } else {
            return Err(EpidemicError::ParseError {
                line: 0,
                message: format!("unexpected positional argument `{arg}`"),
            });
        }
    }
    Ok(map)
}

fn get_f64(flags: &HashMap<String, String>, key: &str, default: f64) -> Result<f64> {
    match flags.get(key) {
        None => Ok(default),
        Some(raw) => raw.parse::<f64>().map_err(|e| EpidemicError::ParseError {
            line: 0,
            message: format!("invalid float for --{key} (`{raw}`): {e}"),
        }),
    }
}

fn get_usize(flags: &HashMap<String, String>, key: &str, default: usize) -> Result<usize> {
    match flags.get(key) {
        None => Ok(default),
        Some(raw) => raw.parse::<usize>().map_err(|e| EpidemicError::ParseError {
            line: 0,
            message: format!("invalid integer for --{key} (`{raw}`): {e}"),
        }),
    }
}

fn get_u64(flags: &HashMap<String, String>, key: &str, default: u64) -> Result<u64> {
    match flags.get(key) {
        None => Ok(default),
        Some(raw) => raw.parse::<u64>().map_err(|e| EpidemicError::ParseError {
            line: 0,
            message: format!("invalid integer for --{key} (`{raw}`): {e}"),
        }),
    }
}

fn resolve_threads(requested: usize) -> usize {
    if requested == 0 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    } else {
        requested
    }
}

/// Writes deterministic pretty JSON to `--output <path>` if provided, and prints to stdout.
fn emit_json(flags: &HashMap<String, String>, json: &JsonValue) -> Result<()> {
    let text = json.to_json_string(true)?;
    if let Some(out_path) = flags.get("output") {
        let p = Path::new(out_path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(p, format!("{text}\n"))?;
    }
    println!("{text}");
    Ok(())
}

/// Detected CSV schema for automatic dispatch in `estimate`, `parity`, and `bench`.
enum LoadedInput {
    /// Daily case incidence series `(dates, cases, row_count)`.
    Incidence {
        cases: Vec<f64>,
        rows: usize,
        cases_col: String,
    },
    /// Age-stratified demographics table (e.g. 16-group US Census / VAERS / CDC profile).
    AgeDemographics { demo: AgeDemographics, rows: usize },
    /// Real empirical CDC NCHS USALEEP and/or CDC PLACES/ACS census-tract dataset.
    CdcEmpirical {
        summary: CdcEmpiricalSummary,
        demo: AgeDemographics,
        rows: usize,
        source_kind: &'static str,
    },
}

/// Streams a single CDC USALEEP CSV (`le_birth_yr`) to compute real census-tract life expectancy moments.
fn summarize_usaleep_only(path: &Path) -> Result<(CdcEmpiricalSummary, usize)> {
    let stream = StreamingCsvReader::open(path)?;
    let i_le = stream
        .column_index("le_birth_yr")
        .ok_or_else(|| EpidemicError::ParseError {
            line: 1,
            message: "USALEEP CSV missing `le_birth_yr` column".to_string(),
        })?;
    let mut stats = WelfordStats::new();
    let mut total_rows = 0_usize;
    for rec_res in stream {
        let rec = rec_res?;
        total_rows += 1;
        let raw = rec[i_le].trim();
        if let Ok(val) = raw.parse::<f64>() {
            if val.is_finite() && val > 0.0 {
                stats.push(val)?;
            }
        }
    }
    if stats.count() < 2 {
        return Err(EpidemicError::ParseError {
            line: 2,
            message: "USALEEP CSV had fewer than 2 valid `le_birth_yr` rows".to_string(),
        });
    }
    let mean_le = stats.mean().unwrap_or(78.5);
    let sd_le = stats.sample_std().unwrap_or(0.0);
    let se_le = sd_le / (stats.count() as f64).sqrt();
    let default_age65: f64 = US_AGE_SHARES_16[13..].iter().sum();
    Ok((
        CdcEmpiricalSummary {
            usaleep_tract_count: stats.count(),
            mean_life_expectancy_birth: mean_le,
            sd_life_expectancy_birth: sd_le,
            se_mean_life_expectancy: se_le,
            places_age65_tract_count: 0,
            pop_weighted_age65_share: default_age65,
            pop_weighted_crowding_pct: 0.0,
        },
        total_rows,
    ))
}

/// Streams a single CDC PLACES/ACS CSV (`measure_id`, `data_value`, `total_population`).
fn summarize_places_only(path: &Path) -> Result<(CdcEmpiricalSummary, usize)> {
    let stream = StreamingCsvReader::open(path)?;
    let i_mid = stream
        .column_index("measure_id")
        .ok_or_else(|| EpidemicError::ParseError {
            line: 1,
            message: "CDC PLACES CSV missing `measure_id` column".to_string(),
        })?;
    let i_val = stream
        .column_index("data_value")
        .ok_or_else(|| EpidemicError::ParseError {
            line: 1,
            message: "CDC PLACES CSV missing `data_value` column".to_string(),
        })?;
    let i_pop =
        stream
            .column_index("total_population")
            .ok_or_else(|| EpidemicError::ParseError {
                line: 1,
                message: "CDC PLACES CSV missing `total_population` column".to_string(),
            })?;

    let mut total_rows = 0_usize;
    let mut age65_count = 0_usize;
    let mut age65_num = 0.0_f64;
    let mut age65_den = 0.0_f64;
    let mut crowd_num = 0.0_f64;
    let mut crowd_den = 0.0_f64;

    for rec_res in stream {
        let rec = rec_res?;
        total_rows += 1;
        let mid = rec[i_mid].trim();
        if mid != "AGE65" && mid != "CROWD" {
            continue;
        }
        let (Ok(dv), Ok(pop)) = (
            rec[i_val].trim().parse::<f64>(),
            rec[i_pop].trim().parse::<f64>(),
        ) else {
            continue;
        };
        if !dv.is_finite() || !pop.is_finite() || dv < 0.0 || pop <= 0.0 {
            continue;
        }
        if mid == "AGE65" {
            age65_count += 1;
            age65_num += (dv / 100.0) * pop;
            age65_den += pop;
        } else {
            crowd_num += dv * pop;
            crowd_den += pop;
        }
    }
    if age65_count == 0 || age65_den <= 0.0 {
        return Err(EpidemicError::ParseError {
            line: 2,
            message: "CDC PLACES CSV contained no valid `AGE65` rows".to_string(),
        });
    }
    Ok((
        CdcEmpiricalSummary {
            usaleep_tract_count: 0,
            mean_life_expectancy_birth: 78.75,
            sd_life_expectancy_birth: 0.0,
            se_mean_life_expectancy: 0.0,
            places_age65_tract_count: age65_count,
            pop_weighted_age65_share: (age65_num / age65_den).clamp(0.01, 0.99),
            pop_weighted_crowding_pct: if crowd_den > 0.0 {
                crowd_num / crowd_den
            } else {
                0.0
            },
        },
        total_rows,
    ))
}

/// Auto-detects and loads an input CSV file (incidence series, age demographics, or real CDC USALEEP/PLACES).
fn load_auto_csv(
    path: &Path,
    total_pop: f64,
    flags: &HashMap<String, String>,
) -> Result<LoadedInput> {
    let probe = StreamingCsvReader::open(path)?;
    let headers: Vec<String> = probe.headers().to_vec();
    drop(probe);

    let has = |name: &str| headers.iter().any(|h| h.eq_ignore_ascii_case(name));
    let find_ci = |candidates: &[&str]| -> Option<String> {
        for cand in candidates {
            if let Some(h) = headers.iter().find(|h| h.eq_ignore_ascii_case(cand)) {
                return Some(h.clone());
            }
        }
        None
    };

    // 1. Real CDC USALEEP or CDC PLACES/ACS CSVs (streamed in O(1) memory).
    if has("le_birth_yr") {
        let sibling_places = path.parent().map(|d| d.join("cdc_places_acs_real.csv"));
        if let Some(places_path) = sibling_places.filter(|p| p.exists()) {
            let summary = summarize_cdc_empirical_files(path, &places_path)?;
            let demo = anchor_16_age_demographics(&summary, total_pop)?;
            return Ok(LoadedInput::CdcEmpirical {
                summary,
                demo,
                rows: summary.usaleep_tract_count,
                source_kind: "cdc_usaleep+places_acs",
            });
        }
        let (summary, rows) = summarize_usaleep_only(path)?;
        let demo = anchor_16_age_demographics(&summary, total_pop)?;
        return Ok(LoadedInput::CdcEmpirical {
            summary,
            demo,
            rows,
            source_kind: "cdc_usaleep",
        });
    }
    if has("measure_id") && has("data_value") && has("total_population") {
        let sibling_usaleep = path.parent().map(|d| d.join("cdc_usaleep_real.csv"));
        if let Some(usa_path) = sibling_usaleep.filter(|p| p.exists()) {
            let summary = summarize_cdc_empirical_files(&usa_path, path)?;
            let demo = anchor_16_age_demographics(&summary, total_pop)?;
            return Ok(LoadedInput::CdcEmpirical {
                summary,
                demo,
                rows: summary.places_age65_tract_count,
                source_kind: "cdc_places_acs+usaleep",
            });
        }
        let (summary, rows) = summarize_places_only(path)?;
        let demo = anchor_16_age_demographics(&summary, total_pop)?;
        return Ok(LoadedInput::CdcEmpirical {
            summary,
            demo,
            rows,
            source_kind: "cdc_places_acs",
        });
    }

    // 2. Age demographics table.
    let table = read_csv_file(path)?;
    if has("age_group") && has("population") && has("ifr") {
        let demo = if has("susceptibility") && has("remaining_life_expectancy") {
            AgeDemographics::from_csv_table(&table)?
        } else {
            parse_flexible_demographics(&table)?
        };
        let rows = demo.num_groups();
        return Ok(LoadedInput::AgeDemographics { demo, rows });
    }

    // 3. Daily incidence time series.
    let explicit_cases = flags.get("cases-col").cloned();
    let cases_col = explicit_cases
        .or_else(|| {
            find_ci(&[
                "cases",
                "incidence",
                "new_cases",
                "daily_cases",
                "I",
                "count",
            ])
        })
        .or_else(|| {
            if headers.len() >= 2 {
                Some(headers[1].clone())
            } else {
                headers.first().cloned()
            }
        })
        .ok_or_else(|| EpidemicError::ParseError {
            line: 1,
            message: "could not identify numeric incidence column in CSV".to_string(),
        })?;
    let cases = table.column_f64(&cases_col)?;
    let rows = cases.len();
    Ok(LoadedInput::Incidence {
        cases,
        rows,
        cases_col,
    })
}

/// Parses an age-demographics CSV where `susceptibility` or `remaining_life_expectancy` may be omitted.
fn parse_flexible_demographics(table: &CsvTable) -> Result<AgeDemographics> {
    let ages = table.column_strings("age_group")?;
    let pops = table.column_f64("population")?;
    let ifrs = table.column_f64("ifr")?;
    let n = ages.len();
    let susc = match table.column_f64("susceptibility") {
        Ok(v) => v,
        Err(_) => vec![1.0; n],
    };
    let les = match table.column_f64("remaining_life_expectancy") {
        Ok(v) => v,
        Err(_) => (0..n)
            .map(|i| {
                if n == 16 {
                    DEFAULT_LE_16[i]
                } else {
                    (78.0 - 4.5 * (i as f64)).max(5.0)
                }
            })
            .collect(),
    };
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        rows.push(epidemic_core::io::AgeDemographicsRow {
            age_group: ages[i].clone(),
            population: pops[i],
            susceptibility: susc[i],
            ifr: ifrs[i],
            remaining_life_expectancy: les[i],
        });
    }
    Ok(AgeDemographics { rows })
}

/// Builds a 16-age-group (or demographic-CSV-backed) POLYMOD SEIR-V setup from an `AgeDemographics`.
fn build_seirv_from_demographics(
    demo: &AgeDemographics,
    flags: &HashMap<String, String>,
) -> Result<(AgeSeirvParams, Vec<f64>, Vec<f64>)> {
    let population: Vec<f64> = demo.rows.iter().map(|r| r.population).collect();
    let susceptibility: Vec<f64> = demo.rows.iter().map(|r| r.susceptibility).collect();
    let ifr: Vec<f64> = demo.rows.iter().map(|r| r.ifr).collect();
    let life_exp: Vec<f64> = demo
        .rows
        .iter()
        .map(|r| r.remaining_life_expectancy)
        .collect();
    let n = population.len();

    let raw_contact = if let Some(path) = flags.get("contacts") {
        read_contact_matrix_csv(Path::new(path))?
    } else if n == 16 {
        polymod_baseline_contact_matrix_16()?
    } else {
        return Err(EpidemicError::DimensionMismatch {
            expected:
                "16 age groups for built-in POLYMOD contact matrix (or pass --contacts <csv>)"
                    .to_string(),
            actual: format!("{n} age groups"),
        });
    };
    let contact_matrix = polymod_reciprocity_adjust(&raw_contact, &population)?;

    let sigma_val = get_f64(flags, "sigma", 1.0 / 5.0)?;
    let gamma_val = get_f64(flags, "gamma", 1.0 / 7.0)?;
    let target_r0 = get_f64(flags, "r0", 2.5)?;
    let ve_s = get_f64(flags, "ve-s", 0.80)?;
    let ve_i = get_f64(flags, "ve-i", 0.50)?;
    let ve_d = get_f64(flags, "ve-d", 0.90)?;

    let mut params = AgeSeirvParams {
        population: population.clone(),
        contact_matrix,
        transmissibility: 1.0,
        susceptibility,
        sigma: vec![sigma_val; n],
        gamma: vec![gamma_val; n],
        ifr,
        vaccine_efficacy: VaccineEfficacy {
            ve_susceptibility: ve_s,
            ve_infectiousness: ve_i,
            ve_mortality: ve_d,
        },
        waning_vaccine: get_f64(flags, "waning-v", 0.0)?,
        waning_recovered: get_f64(flags, "waning-r", 0.0)?,
        vaccination: VaccinationSchedule::None,
        contact_scaling: ContactScaling::FixedPopulation,
    };
    params.transmissibility = calibrate_q_for_r0(&params, target_r0)?;

    let init_inf_frac = get_f64(flags, "init-infected-frac", 1e-4)?;
    if !init_inf_frac.is_finite() || !(0.0..=1.0).contains(&init_inf_frac) {
        return Err(EpidemicError::InvalidParameter {
            name: "init-infected-frac",
            value: init_inf_frac,
            reason: "init-infected-frac must lie in [0, 1]",
        });
    }
    let mut y0 = vec![0.0_f64; n * SEIRV_COMPARTMENTS_PER_AGE];
    for a in 0..n {
        let i0 = population[a] * init_inf_frac;
        let s0 = population[a] - i0;
        y0[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)] = s0;
        y0[AgeSeirvModel::state_index(a, SeirvCompartment::Infectious)] = i0;
    }

    Ok((params, y0, life_exp))
}

/// Builds a default or CSV-backed 16-age-group POLYMOD SEIR-V parameterization and initial state.
fn build_seirv_setup(
    flags: &HashMap<String, String>,
) -> Result<(AgeSeirvParams, Vec<f64>, Vec<f64>)> {
    if let Some(path) = flags.get("demographics") {
        let demo = AgeDemographics::from_csv_file(Path::new(path))?;
        return build_seirv_from_demographics(&demo, flags);
    }
    let total_pop = get_f64(flags, "population", 1_000_000.0)?;
    let mut rows = Vec::with_capacity(16);
    for a in 0..16 {
        rows.push(epidemic_core::io::AgeDemographicsRow {
            age_group: POLYMOD_AGE_LABELS_16[a].to_string(),
            population: US_AGE_SHARES_16[a] * total_pop,
            susceptibility: 1.0,
            ifr: DEFAULT_IFR_16[a],
            remaining_life_expectancy: DEFAULT_LE_16[a],
        });
    }
    build_seirv_from_demographics(&AgeDemographics { rows }, flags)
}

/// Generates a deterministic multi-day incidence curve from the 16-age-group POLYMOD SEIR-V model
/// (used for EpiEstim benchmarks/parity when the input CSV provides demographics rather than daily cases).
fn simulate_anchored_incidence_series(
    params: &AgeSeirvParams,
    y0: &[f64],
    days: usize,
) -> Result<Vec<f64>> {
    let model = AgeSeirvModel::new(params.clone())?;
    let t_eval: Vec<f64> = (0..=days).map(|d| d as f64).collect();
    let sol = solve_rk45(
        &model,
        (0.0, days as f64),
        y0,
        Some(&t_eval),
        &Rk45Config::default(),
        false,
    )?;
    let mut inc = Vec::with_capacity(days);
    for state in sol.y.iter().take(days) {
        let rate = model.instantaneous_incidence(state)?;
        inc.push(rate.max(0.0));
    }
    Ok(inc)
}

struct SeirvSingleSummary {
    final_attack_rate: f64,
    final_deaths: f64,
    peak_infectious: f64,
    max_conservation_drift: f64,
    n_fev: usize,
    checkpoints: Vec<(usize, f64, f64, f64)>,
}

fn summarize_seirv_single(
    params: &AgeSeirvParams,
    y0: &[f64],
    days: usize,
) -> Result<SeirvSingleSummary> {
    let model = AgeSeirvModel::new(params.clone())?;
    let t_eval: Vec<f64> = (0..=days).map(|d| d as f64).collect();
    let sol = solve_rk45(
        &model,
        (0.0, days as f64),
        y0,
        Some(&t_eval),
        &Rk45Config::default(),
        false,
    )?;
    let drift = model.max_conservation_drift(&sol)?;
    let n = params.num_groups();
    let total_pop = neumaier_sum(&params.population);

    let mut peak_inf = 0.0_f64;
    let mut checkpoints = Vec::new();
    let cp_days = [0_usize, 30, 60, 90, 180, days];

    for (k, state) in sol.y.iter().enumerate() {
        let mut inf_k = 0.0_f64;
        let mut deaths_k = 0.0_f64;
        let mut uninf_k = 0.0_f64;
        for a in 0..n {
            let base = a * SEIRV_COMPARTMENTS_PER_AGE;
            uninf_k += state[base] + state[base + 1];
            inf_k += state[base + 4] + state[base + 5];
            deaths_k += state[base + 7];
        }
        if inf_k > peak_inf {
            peak_inf = inf_k;
        }
        if cp_days.contains(&k) {
            let ar_k = ((total_pop - uninf_k) / total_pop).clamp(0.0, 1.0);
            checkpoints.push((k, inf_k, deaths_k, ar_k));
        }
    }

    let last = sol.y.last().map_or(y0, Vec::as_slice);
    let mut final_deaths = 0.0_f64;
    let mut final_uninf = 0.0_f64;
    for a in 0..n {
        let base = a * SEIRV_COMPARTMENTS_PER_AGE;
        final_uninf += last[base] + last[base + 1];
        final_deaths += last[base + 7];
    }
    let final_ar = ((total_pop - final_uninf) / total_pop).clamp(0.0, 1.0);
    Ok(SeirvSingleSummary {
        final_attack_rate: final_ar,
        final_deaths,
        peak_infectious: peak_inf,
        max_conservation_drift: drift,
        n_fev: sol.diagnostics.n_fev,
        checkpoints,
    })
}

/// Production subcommand: `estimate --input <csv> [--output <json>] [--threads N]`.
fn cmd_estimate(flags: &HashMap<String, String>) -> Result<()> {
    let t_start = Instant::now();
    let threads_arg = get_usize(flags, "threads", 0)?;
    let threads_used = resolve_threads(threads_arg);
    let total_pop = get_f64(flags, "population", 1_000_000.0)?;
    let mean_si = get_f64(flags, "mean-si", 4.7)?;
    let std_si = get_f64(flags, "std-si", 2.9)?;
    let window_size = get_usize(flags, "window", 7)?;
    let ert_horizon = get_usize(flags, "horizon", 250)?;
    let seirv_days = get_usize(flags, "days", 365)?;
    let trajectories = get_usize(flags, "trajectories", 200)?;

    let epi_cfg = EpiEstimConfig {
        serial_interval: SerialInterval::ShiftedGamma {
            mean: mean_si,
            std: std_si,
            max_lag: None,
        },
        prior: GammaPrior::default(),
        window_size,
        max_cv_warning: 0.3,
    };

    let mut entries: Vec<(String, JsonValue)> = vec![
        (
            "command".to_string(),
            JsonValue::String("estimate".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        (
            "threads".to_string(),
            JsonValue::Number(threads_used as f64),
        ),
    ];

    if let Some(input_path) = flags.get("input") {
        let loaded = load_auto_csv(Path::new(input_path), total_pop, flags)?;
        entries.push((
            "input_path".to_string(),
            JsonValue::String(input_path.clone()),
        ));

        match loaded {
            LoadedInput::Incidence {
                cases,
                rows,
                cases_col,
            } => {
                entries.push((
                    "schema".to_string(),
                    JsonValue::String("incidence_series".to_string()),
                ));
                entries.push(("input_rows".to_string(), JsonValue::Number(rows as f64)));
                entries.push(("cases_column".to_string(), JsonValue::String(cases_col)));

                let rt = estimate_rt_parallel(&cases, &epi_cfg, threads_used)?;
                let first = rt.estimates.first().copied();
                let last = rt.estimates.last().copied();
                let mut peak_rt = 0.0_f64;
                let mut peak_day = 0_usize;
                for pt in &rt.estimates {
                    if pt.mean > peak_rt {
                        peak_rt = pt.mean;
                        peak_day = pt.t_end;
                    }
                }

                let q_end = cases.len().saturating_sub(1);
                let q_start = if q_end >= 28 {
                    q_end - 27
                } else {
                    1.min(q_end.saturating_sub(1))
                };
                let qmle = if q_end > q_start {
                    let n_win = q_end - q_start + 1;
                    let weekly_clusters: Vec<usize> = (0..n_win).map(|k| k / 7).collect();
                    let clusters_opt = if n_win >= 14 {
                        Some(weekly_clusters.as_slice())
                    } else {
                        None
                    };
                    estimate_renewal_qmle_parallel(
                        &cases,
                        &rt.serial_interval_weights,
                        (q_start, q_end),
                        clusters_opt,
                        400,
                        42,
                        threads_used,
                    )
                    .ok()
                } else {
                    None
                };

                // Exponential growth rate over earliest positive contiguous window (up to 30 days).
                let mut pos_t = Vec::new();
                let mut pos_c = Vec::new();
                for (day, &c) in cases.iter().enumerate() {
                    if c > 0.0 {
                        pos_t.push(day as f64);
                        pos_c.push(c);
                        if pos_t.len() >= 30 {
                            break;
                        }
                    }
                }
                let growth_opt = if pos_t.len() >= 5 {
                    estimate_exponential_growth_rate_parallel(
                        &pos_t,
                        &pos_c,
                        None,
                        Some((1.0 / 5.0, 1.0 / 7.0)),
                        200,
                        42,
                        threads_used,
                    )
                    .ok()
                } else {
                    None
                };

                entries.push((
                    "epiestim".to_string(),
                    JsonValue::Object(vec![
                        ("n_days".to_string(), JsonValue::Number(cases.len() as f64)),
                        (
                            "n_windows".to_string(),
                            JsonValue::Number(rt.estimates.len() as f64),
                        ),
                        (
                            "si_support_days".to_string(),
                            JsonValue::Number(rt.serial_interval_weights.len() as f64),
                        ),
                        ("peak_rt_mean".to_string(), JsonValue::Number(peak_rt)),
                        (
                            "peak_rt_day".to_string(),
                            JsonValue::Number(peak_day as f64),
                        ),
                        (
                            "first_rt_mean".to_string(),
                            first.map_or(JsonValue::Null, |p| JsonValue::Number(p.mean)),
                        ),
                        (
                            "first_rt_q025".to_string(),
                            first.map_or(JsonValue::Null, |p| JsonValue::Number(p.q025)),
                        ),
                        (
                            "first_rt_q975".to_string(),
                            first.map_or(JsonValue::Null, |p| JsonValue::Number(p.q975)),
                        ),
                        (
                            "last_rt_mean".to_string(),
                            last.map_or(JsonValue::Null, |p| JsonValue::Number(p.mean)),
                        ),
                        (
                            "last_rt_sd".to_string(),
                            last.map_or(JsonValue::Null, |p| JsonValue::Number(p.sd)),
                        ),
                        (
                            "last_rt_q025".to_string(),
                            last.map_or(JsonValue::Null, |p| JsonValue::Number(p.q025)),
                        ),
                        (
                            "last_rt_median".to_string(),
                            last.map_or(JsonValue::Null, |p| JsonValue::Number(p.median)),
                        ),
                        (
                            "last_rt_q975".to_string(),
                            last.map_or(JsonValue::Null, |p| JsonValue::Number(p.q975)),
                        ),
                        (
                            "last_prob_gt_one".to_string(),
                            last.map_or(JsonValue::Null, |p| JsonValue::Number(p.prob_gt_one)),
                        ),
                    ]),
                ));

                if let Some(q) = qmle {
                    entries.push((
                        "renewal_qmle".to_string(),
                        JsonValue::Object(vec![
                            (
                                "window_start".to_string(),
                                JsonValue::Number(q.t_start as f64),
                            ),
                            ("window_end".to_string(), JsonValue::Number(q.t_end as f64)),
                            ("r_hat".to_string(), JsonValue::Number(q.r_hat)),
                            ("se_analytic".to_string(), JsonValue::Number(q.se_analytic)),
                            (
                                "se_quasi_poisson".to_string(),
                                JsonValue::Number(q.se_quasi_poisson),
                            ),
                            (
                                "se_sandwich_hc1".to_string(),
                                JsonValue::Number(q.se_sandwich_hc1),
                            ),
                            (
                                "se_cluster".to_string(),
                                q.se_cluster.map_or(JsonValue::Null, JsonValue::Number),
                            ),
                            (
                                "se_bootstrap".to_string(),
                                q.se_bootstrap.map_or(JsonValue::Null, JsonValue::Number),
                            ),
                            (
                                "dispersion_phi".to_string(),
                                JsonValue::Number(q.dispersion_phi),
                            ),
                            (
                                "p_value_sandwich".to_string(),
                                JsonValue::Number(q.p_value_sandwich),
                            ),
                            (
                                "poisson_deviance".to_string(),
                                JsonValue::Number(q.poisson_deviance),
                            ),
                        ]),
                    ));
                }

                if let Some(gr) = growth_opt {
                    entries.push((
                        "early_growth_rate".to_string(),
                        JsonValue::Object(vec![
                            ("n_obs".to_string(), JsonValue::Number(gr.n_obs as f64)),
                            ("growth_rate".to_string(), JsonValue::Number(gr.growth_rate)),
                            ("se_ols".to_string(), JsonValue::Number(gr.se_ols)),
                            (
                                "se_sandwich_hc1".to_string(),
                                JsonValue::Number(gr.se_sandwich_hc1),
                            ),
                            (
                                "se_bootstrap".to_string(),
                                gr.se_bootstrap.map_or(JsonValue::Null, JsonValue::Number),
                            ),
                            ("r_squared".to_string(), JsonValue::Number(gr.r_squared)),
                            (
                                "durbin_watson".to_string(),
                                JsonValue::Number(gr.durbin_watson),
                            ),
                            (
                                "implied_seir_r0".to_string(),
                                gr.implied_seir_r0
                                    .map_or(JsonValue::Null, |(r, _)| JsonValue::Number(r)),
                            ),
                        ]),
                    ));
                }
            }
            LoadedInput::AgeDemographics { demo, rows } => {
                entries.push((
                    "schema".to_string(),
                    JsonValue::String("age_demographics".to_string()),
                ));
                entries.push(("input_rows".to_string(), JsonValue::Number(rows as f64)));
                let (params, y0, life_exp) = build_seirv_from_demographics(&demo, flags)?;
                append_full_epi_macro_estimates(
                    &mut entries,
                    &params,
                    &y0,
                    &life_exp,
                    seirv_days,
                    trajectories,
                    ert_horizon,
                    &epi_cfg,
                    threads_used,
                )?;
            }
            LoadedInput::CdcEmpirical {
                summary,
                demo,
                rows,
                source_kind,
            } => {
                entries.push((
                    "schema".to_string(),
                    JsonValue::String(source_kind.to_string()),
                ));
                entries.push(("input_rows".to_string(), JsonValue::Number(rows as f64)));
                entries.push((
                    "cdc_empirical_anchor".to_string(),
                    JsonValue::Object(vec![
                        (
                            "usaleep_tract_count".to_string(),
                            JsonValue::Number(summary.usaleep_tract_count as f64),
                        ),
                        (
                            "mean_life_expectancy_birth".to_string(),
                            JsonValue::Number(summary.mean_life_expectancy_birth),
                        ),
                        (
                            "sd_life_expectancy_birth".to_string(),
                            JsonValue::Number(summary.sd_life_expectancy_birth),
                        ),
                        (
                            "se_mean_life_expectancy".to_string(),
                            JsonValue::Number(summary.se_mean_life_expectancy),
                        ),
                        (
                            "places_age65_tract_count".to_string(),
                            JsonValue::Number(summary.places_age65_tract_count as f64),
                        ),
                        (
                            "pop_weighted_age65_share".to_string(),
                            JsonValue::Number(summary.pop_weighted_age65_share),
                        ),
                        (
                            "pop_weighted_crowding_pct".to_string(),
                            JsonValue::Number(summary.pop_weighted_crowding_pct),
                        ),
                    ]),
                ));
                let (params, y0, life_exp) = build_seirv_from_demographics(&demo, flags)?;
                append_full_epi_macro_estimates(
                    &mut entries,
                    &params,
                    &y0,
                    &life_exp,
                    seirv_days,
                    trajectories,
                    ert_horizon,
                    &epi_cfg,
                    threads_used,
                )?;
            }
        }
    } else {
        entries.push((
            "schema".to_string(),
            JsonValue::String("canonical_us_16_polymod".to_string()),
        ));
        let (params, y0, life_exp) = build_seirv_setup(flags)?;
        append_full_epi_macro_estimates(
            &mut entries,
            &params,
            &y0,
            &life_exp,
            seirv_days,
            trajectories,
            ert_horizon,
            &epi_cfg,
            threads_used,
        )?;
    }

    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1_000.0;
    entries.push(("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)));
    emit_json(flags, &JsonValue::Object(entries))
}

#[allow(clippy::too_many_arguments)]
fn append_full_epi_macro_estimates(
    entries: &mut Vec<(String, JsonValue)>,
    params: &AgeSeirvParams,
    y0: &[f64],
    life_exp: &[f64],
    seirv_days: usize,
    trajectories: usize,
    ert_horizon: usize,
    epi_cfg: &EpiEstimConfig,
    threads_used: usize,
) -> Result<()> {
    let ngm = age_seirv_r0(params)?;
    let ngm_unc =
        estimate_ngm_r0_uncertainty_parallel(params, 0.05, 0.03, 0.02, 1_000, 42, threads_used)?;
    let single = summarize_seirv_single(params, y0, seirv_days)?;
    let final_ar = single.final_attack_rate;
    let final_deaths = single.final_deaths;
    let peak_inf = single.peak_infectious;
    let drift = single.max_conservation_drift;
    let n_fev = single.n_fev;

    entries.push((
        "ngm".to_string(),
        JsonValue::Object(vec![
            (
                "spectral_radius_r0".to_string(),
                JsonValue::Number(ngm.spectral_radius),
            ),
            (
                "calibrated_transmissibility_q".to_string(),
                JsonValue::Number(params.transmissibility),
            ),
            (
                "analytic_se".to_string(),
                JsonValue::Number(ngm_unc.analytic_se),
            ),
            (
                "monte_carlo_se".to_string(),
                JsonValue::Number(ngm_unc.monte_carlo_se),
            ),
            (
                "ci95_lower".to_string(),
                JsonValue::Number(ngm_unc.ci95_lower),
            ),
            (
                "ci95_upper".to_string(),
                JsonValue::Number(ngm_unc.ci95_upper),
            ),
            (
                "wald_z_gt_one".to_string(),
                JsonValue::Number(ngm_unc.wald_z_gt_one),
            ),
        ]),
    ));

    let t_eval: Vec<f64> = (0..=seirv_days).map(|d| d as f64).collect();
    let unc_spec = UncertaintySpec {
        num_trajectories: trajectories.max(1),
        seed: 42,
        num_threads: threads_used,
        transmissibility_log_sd: 0.10,
        sigma_log_sd: 0.05,
        gamma_log_sd: 0.05,
        ifr_log_sd: 0.10,
        ve_s_sd: 0.05,
    };
    let ens = run_seirv_ensemble(params, y0, &t_eval, &unc_spec, &Rk45Config::default())?;

    entries.push((
        "seirv_16".to_string(),
        JsonValue::Object(vec![
            (
                "age_groups".to_string(),
                JsonValue::Number(params.num_groups() as f64),
            ),
            ("days".to_string(), JsonValue::Number(seirv_days as f64)),
            ("final_attack_rate".to_string(), JsonValue::Number(final_ar)),
            ("final_deaths".to_string(), JsonValue::Number(final_deaths)),
            ("peak_infectious".to_string(), JsonValue::Number(peak_inf)),
            (
                "max_conservation_drift".to_string(),
                JsonValue::Number(drift),
            ),
            ("single_n_fev".to_string(), JsonValue::Number(n_fev as f64)),
            (
                "ensemble_trajectories".to_string(),
                JsonValue::Number(trajectories.max(1) as f64),
            ),
            (
                "ensemble_attack_rate_mean".to_string(),
                JsonValue::Number(ens.final_attack_rate.mean),
            ),
            (
                "ensemble_attack_rate_q025".to_string(),
                JsonValue::Number(ens.final_attack_rate.q025),
            ),
            (
                "ensemble_attack_rate_q975".to_string(),
                JsonValue::Number(ens.final_attack_rate.q975),
            ),
            (
                "ensemble_deaths_mean".to_string(),
                JsonValue::Number(ens.final_deaths.mean),
            ),
            (
                "ensemble_deaths_q025".to_string(),
                JsonValue::Number(ens.final_deaths.q025),
            ),
            (
                "ensemble_deaths_q975".to_string(),
                JsonValue::Number(ens.final_deaths.q975),
            ),
            (
                "ensemble_total_fev".to_string(),
                JsonValue::Number(ens.total_fev as f64),
            ),
        ]),
    ));

    // EpiEstim on anchored 500-day incidence series.
    let inc_500 = simulate_anchored_incidence_series(params, y0, 500)?;
    let rt = estimate_rt_parallel(&inc_500, epi_cfg, threads_used)?;
    let first_rt = rt.estimates.first().copied();
    let last_rt = rt.estimates.last().copied();
    entries.push((
        "epiestim".to_string(),
        JsonValue::Object(vec![
            (
                "n_days".to_string(),
                JsonValue::Number(inc_500.len() as f64),
            ),
            (
                "n_windows".to_string(),
                JsonValue::Number(rt.estimates.len() as f64),
            ),
            (
                "first_rt_mean".to_string(),
                first_rt.map_or(JsonValue::Null, |p| JsonValue::Number(p.mean)),
            ),
            (
                "last_rt_mean".to_string(),
                last_rt.map_or(JsonValue::Null, |p| JsonValue::Number(p.mean)),
            ),
            (
                "last_rt_q025".to_string(),
                last_rt.map_or(JsonValue::Null, |p| JsonValue::Number(p.q025)),
            ),
            (
                "last_rt_q975".to_string(),
                last_rt.map_or(JsonValue::Null, |p| JsonValue::Number(p.q975)),
            ),
        ]),
    ));

    // ERT (2021) Epi-Macro equilibrium.
    let ert_params = ErtParams::ert_2021_baseline(ert_horizon);
    let ert_eq = solve_ert_equilibrium(&ert_params, &ErtSolverConfig::default())?;
    entries.push((
        "ert_macro".to_string(),
        JsonValue::Object(vec![
            (
                "horizon_weeks".to_string(),
                JsonValue::Number(ert_horizon as f64),
            ),
            (
                "peak_infected".to_string(),
                JsonValue::Number(ert_eq.peak_infected),
            ),
            (
                "final_deaths".to_string(),
                JsonValue::Number(ert_eq.final_deaths),
            ),
            (
                "trough_consumption_pct".to_string(),
                JsonValue::Number(ert_eq.trough_consumption_pct),
            ),
            (
                "welfare_w0".to_string(),
                JsonValue::Number(ert_eq.welfare_w0),
            ),
            (
                "consumption_equivalent_loss".to_string(),
                JsonValue::Number(ert_eq.consumption_equivalent_loss),
            ),
            (
                "iterations".to_string(),
                JsonValue::Number(ert_eq.iterations as f64),
            ),
            (
                "max_euler_residual".to_string(),
                JsonValue::Number(ert_eq.max_euler_residual),
            ),
        ]),
    ));

    // Optimal age-targeted vaccine allocation (25% supply, YLL + Deaths).
    let n = params.num_groups();
    let total_pop = neumaier_sum(&params.population);
    let upper_bounds: Vec<f64> = (0..n)
        .map(|a| 0.85 * y0[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)])
        .collect();
    let constraints = AllocationConstraints {
        total_budget: 0.25 * total_pop,
        upper_bounds,
    };
    let cmp = compare_allocation_strategies_parallel(
        params,
        y0,
        &AllocationObjective::MinimizeDeaths {
            horizon: seirv_days as f64,
        },
        &constraints,
        &VaccineOptimizerConfig::default(),
        &Rk45Config::default(),
        threads_used,
    )?;
    let _ = life_exp;
    entries.push((
        "vaccine_opt_deaths".to_string(),
        JsonValue::Object(vec![
            (
                "no_vaccine".to_string(),
                JsonValue::Number(cmp.no_vaccine.objective_value),
            ),
            (
                "uniform".to_string(),
                JsonValue::Number(cmp.uniform.objective_value),
            ),
            (
                "oldest_first".to_string(),
                JsonValue::Number(cmp.oldest_first.objective_value),
            ),
            (
                "highest_contact_first".to_string(),
                JsonValue::Number(cmp.highest_contact_first.objective_value),
            ),
            (
                "optimal".to_string(),
                JsonValue::Number(cmp.optimal.objective_value),
            ),
            (
                "optimal_kkt_residual".to_string(),
                JsonValue::Number(cmp.optimal.kkt_residual),
            ),
            (
                "optimal_post_vaccine_reff".to_string(),
                JsonValue::Number(cmp.optimal.post_vaccine_reff),
            ),
        ]),
    ));

    Ok(())
}

/// Production subcommand: `parity --input <csv> [--output <json>] [--threads N]`.
/// Runs exact parity checks across all 5 core pillars and writes machine-readable JSON.
fn cmd_parity(flags: &HashMap<String, String>) -> Result<()> {
    let t_start = Instant::now();
    let threads_used = resolve_threads(get_usize(flags, "threads", 0)?);
    let total_pop = get_f64(flags, "population", 1_000_000.0)?;
    let rk_tight = Rk45Config {
        rtol: 1e-10,
        atol: 1e-12,
        ..Rk45Config::default()
    };

    // Determine optional CSV overrides (incidence series vs age demographics vs real CDC).
    let mut input_incidence: Option<Vec<f64>> = None;
    let mut custom_demo: Option<AgeDemographics> = None;
    let mut input_schema = "canonical_built_in".to_string();

    if let Some(input_path) = flags.get("input") {
        match load_auto_csv(Path::new(input_path), total_pop, flags)? {
            LoadedInput::Incidence { cases, .. } => {
                input_incidence = Some(cases);
                input_schema = "incidence_series".to_string();
            }
            LoadedInput::AgeDemographics { demo, .. } => {
                custom_demo = Some(demo);
                input_schema = "age_demographics".to_string();
            }
            LoadedInput::CdcEmpirical {
                demo, source_kind, ..
            } => {
                custom_demo = Some(demo);
                input_schema = source_kind.to_string();
            }
        }
    }

    // 1. SIR & SEIR Dormand-Prince RK45 parity
    let sir_p = SirParams {
        beta: 0.35,
        gamma: 0.14,
        population: 1_000_000.0,
    };
    let sir_y0 = [999_900.0, 100.0, 0.0];
    let sir_cp: [f64; 7] = [0.0, 10.0, 20.0, 30.0, 60.0, 90.0, 180.0];
    let sir_sol = solve_rk45(
        &SirModel { params: sir_p },
        (0.0, 180.0),
        &sir_y0,
        Some(&sir_cp),
        &rk_tight,
        false,
    )?;
    let (s_inf, r_inf) = sir_final_size(&sir_p, sir_y0[0], sir_y0[1], sir_y0[2])?;
    let sir_t_json: Vec<JsonValue> = sir_sol
        .t
        .iter()
        .zip(sir_sol.y.iter())
        .map(|(&t, y)| {
            JsonValue::Object(vec![
                ("t".to_string(), JsonValue::Number(t)),
                ("S".to_string(), JsonValue::Number(y[0])),
                ("I".to_string(), JsonValue::Number(y[1])),
                ("R".to_string(), JsonValue::Number(y[2])),
            ])
        })
        .collect();

    let seir_p = SeirParams {
        beta: 0.42,
        sigma: 0.20,
        gamma: 0.14,
        population: 1_000_000.0,
    };
    let seir_y0 = [999_900.0, 50.0, 50.0, 0.0];
    let seir_sol = solve_rk45(
        &SeirModel { params: seir_p },
        (0.0, 180.0),
        &seir_y0,
        Some(&sir_cp),
        &rk_tight,
        false,
    )?;
    let seir_last = seir_sol.y.last().map_or(&seir_y0[..], Vec::as_slice);

    // 2. 16-Age-Group POLYMOD SEIR-V + Exact NGM parity (16x16 small vs 64x64 large domain)
    let (seirv_params, seirv_y0, life_exp) = match custom_demo {
        Some(ref d) => build_seirv_from_demographics(d, flags)?,
        None => build_seirv_setup(flags)?,
    };
    let n_groups = seirv_params.num_groups();
    let ngm_small = age_seirv_r0(&seirv_params)?;
    let zeros = vec![0.0_f64; n_groups];
    let (f_large, v_large) =
        age_seirv_large_domain_fv(&seirv_params, &seirv_params.population, &zeros)?;
    let ngm_large = compute_ngm(&f_large, &v_large)?;
    let elas_sum = ngm_small
        .elasticity
        .as_ref()
        .map(|m| neumaier_sum(m.as_slice()))
        .unwrap_or(0.0);
    let test_doses: Vec<f64> = seirv_params.population.iter().map(|&p| 0.1 * p).collect();
    let (reff_10pct, reff_grad_10pct) =
        reff_vaccine_gradient(&seirv_params, &seirv_params.population, &zeros, &test_doses)?;
    let ngm_unc = estimate_ngm_r0_uncertainty_parallel(
        &seirv_params,
        0.04,
        0.03,
        0.02,
        1_000,
        12345,
        threads_used,
    )?;

    let single_365 = summarize_seirv_single(&seirv_params, &seirv_y0, 365)?;
    let seirv_ar = single_365.final_attack_rate;
    let seirv_deaths = single_365.final_deaths;
    let seirv_peak_i = single_365.peak_infectious;
    let seirv_drift = single_365.max_conservation_drift;
    let seirv_fev = single_365.n_fev;
    let seirv_cps = single_365.checkpoints;
    let seirv_cp_json: Vec<JsonValue> = seirv_cps
        .into_iter()
        .map(|(day, inf, deaths, ar)| {
            JsonValue::Object(vec![
                ("day".to_string(), JsonValue::Number(day as f64)),
                ("infectious".to_string(), JsonValue::Number(inf)),
                ("cumulative_deaths".to_string(), JsonValue::Number(deaths)),
                ("attack_rate".to_string(), JsonValue::Number(ar)),
            ])
        })
        .collect();

    // 3. Cori et al. (2013) EpiEstim Rt parity
    let epi_cases = match input_incidence {
        Some(c) => c,
        None => simulate_anchored_incidence_series(&seirv_params, &seirv_y0, 150)?,
    };
    let mean_si = get_f64(flags, "mean-si", 4.7)?;
    let std_si = get_f64(flags, "std-si", 2.9)?;
    let window_size = get_usize(flags, "window", 7)?;
    let epi_cfg = EpiEstimConfig {
        serial_interval: SerialInterval::ShiftedGamma {
            mean: mean_si,
            std: std_si,
            max_lag: None,
        },
        prior: GammaPrior::default(),
        window_size,
        max_cv_warning: 0.3,
    };
    let rt_res = estimate_rt_parallel(&epi_cases, &epi_cfg, threads_used)?;
    let si_mean: f64 = rt_res
        .serial_interval_weights
        .iter()
        .enumerate()
        .map(|(i, &w)| ((i + 1) as f64) * w)
        .sum();
    let rt_windows_json: Vec<JsonValue> = rt_res
        .estimates
        .iter()
        .map(|pt| {
            JsonValue::Object(vec![
                ("t_start".to_string(), JsonValue::Number(pt.t_start as f64)),
                ("t_end".to_string(), JsonValue::Number(pt.t_end as f64)),
                (
                    "posterior_shape".to_string(),
                    JsonValue::Number(pt.posterior_shape),
                ),
                (
                    "posterior_rate".to_string(),
                    JsonValue::Number(pt.posterior_rate),
                ),
                ("mean".to_string(), JsonValue::Number(pt.mean)),
                ("sd".to_string(), JsonValue::Number(pt.sd)),
                ("q025".to_string(), JsonValue::Number(pt.q025)),
                ("median".to_string(), JsonValue::Number(pt.median)),
                ("q975".to_string(), JsonValue::Number(pt.q975)),
                ("prob_gt_one".to_string(), JsonValue::Number(pt.prob_gt_one)),
            ])
        })
        .collect();

    let q_end = epi_cases.len().saturating_sub(1);
    let q_start = if q_end >= 28 {
        q_end - 27
    } else {
        1.min(q_end.saturating_sub(1))
    };
    let qmle_json = if q_end > q_start {
        let q = estimate_renewal_qmle_parallel(
            &epi_cases,
            &rt_res.serial_interval_weights,
            (q_start, q_end),
            None,
            0,
            42,
            threads_used,
        )?;
        JsonValue::Object(vec![
            ("t_start".to_string(), JsonValue::Number(q.t_start as f64)),
            ("t_end".to_string(), JsonValue::Number(q.t_end as f64)),
            ("r_hat".to_string(), JsonValue::Number(q.r_hat)),
            ("se_analytic".to_string(), JsonValue::Number(q.se_analytic)),
            (
                "se_quasi_poisson".to_string(),
                JsonValue::Number(q.se_quasi_poisson),
            ),
            (
                "se_sandwich_hc1".to_string(),
                JsonValue::Number(q.se_sandwich_hc1),
            ),
            (
                "dispersion_phi".to_string(),
                JsonValue::Number(q.dispersion_phi),
            ),
            (
                "poisson_deviance".to_string(),
                JsonValue::Number(q.poisson_deviance),
            ),
        ])
    } else {
        JsonValue::Null
    };

    // 4. ERT (2021) Epi-Macro equilibrium parity (250 weeks: laissez-faire + fixed + 20% containment)
    let ert_p = ErtParams::ert_2021_baseline(250);
    let ert_cfg = ErtSolverConfig::default();
    let ert_lf = solve_ert_equilibrium(&ert_p, &ert_cfg)?;
    let ert_fixed = simulate_ert_fixed_behavior(&ert_p)?;
    let mut mu_tax = vec![0.0_f64; 250];
    for m in &mut mu_tax[5..40] {
        *m = 0.20;
    }
    let ert_tax = solve_ert_containment(&ert_p, &mu_tax, &ert_cfg)?;
    let ert_cp_weeks = [0_usize, 10, 20, 30, 50, 100, 249];
    let ert_cp_json: Vec<JsonValue> = ert_cp_weeks
        .iter()
        .map(|&t| {
            JsonValue::Object(vec![
                ("week".to_string(), JsonValue::Number(t as f64)),
                ("S".to_string(), JsonValue::Number(ert_lf.s[t])),
                ("I".to_string(), JsonValue::Number(ert_lf.i[t])),
                ("R".to_string(), JsonValue::Number(ert_lf.r[t])),
                ("D".to_string(), JsonValue::Number(ert_lf.d[t])),
                ("c_s".to_string(), JsonValue::Number(ert_lf.c_s[t])),
                ("n_s".to_string(), JsonValue::Number(ert_lf.n_s[t])),
                ("u_s".to_string(), JsonValue::Number(ert_lf.u_s[t])),
                (
                    "agg_consumption".to_string(),
                    JsonValue::Number(ert_lf.agg_consumption[t]),
                ),
            ])
        })
        .collect();

    // 5. Optimal age-targeted vaccine allocation parity (MinimizeDeaths + MinimizeReff)
    let pop_tot = neumaier_sum(&seirv_params.population);
    let upper_bounds: Vec<f64> = (0..n_groups)
        .map(|a| 0.85 * seirv_y0[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)])
        .collect();
    let constraints = AllocationConstraints {
        total_budget: 0.25 * pop_tot,
        upper_bounds,
    };
    let opt_cfg = VaccineOptimizerConfig::default();
    let vac_cmp = compare_allocation_strategies_parallel(
        &seirv_params,
        &seirv_y0,
        &AllocationObjective::MinimizeDeaths { horizon: 365.0 },
        &constraints,
        &opt_cfg,
        &Rk45Config::default(),
        threads_used,
    )?;
    let vac_reff = optimize_vaccine_allocation_parallel(
        &seirv_params,
        &seirv_y0,
        &AllocationObjective::MinimizeReff,
        &constraints,
        &opt_cfg,
        &Rk45Config::default(),
        threads_used,
    )?;
    let _ = life_exp;

    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1_000.0;

    let json = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("parity".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        ("input_schema".to_string(), JsonValue::String(input_schema)),
        (
            "threads".to_string(),
            JsonValue::Number(threads_used as f64),
        ),
        (
            "sir_rk45".to_string(),
            JsonValue::Object(vec![
                ("r0".to_string(), JsonValue::Number(sir_p.r0())),
                ("analytical_s_inf".to_string(), JsonValue::Number(s_inf)),
                ("analytical_r_inf".to_string(), JsonValue::Number(r_inf)),
                (
                    "n_fev".to_string(),
                    JsonValue::Number(sir_sol.diagnostics.n_fev as f64),
                ),
                ("checkpoints".to_string(), JsonValue::Array(sir_t_json)),
            ]),
        ),
        (
            "seir_rk45".to_string(),
            JsonValue::Object(vec![
                ("r0".to_string(), JsonValue::Number(seir_p.r0())),
                (
                    "exact_growth_rate".to_string(),
                    JsonValue::Number(seir_p.growth_rate()),
                ),
                ("final_s".to_string(), JsonValue::Number(seir_last[0])),
                ("final_r".to_string(), JsonValue::Number(seir_last[3])),
                (
                    "n_fev".to_string(),
                    JsonValue::Number(seir_sol.diagnostics.n_fev as f64),
                ),
            ]),
        ),
        (
            "polymod_seirv_ngm".to_string(),
            JsonValue::Object(vec![
                ("age_groups".to_string(), JsonValue::Number(n_groups as f64)),
                (
                    "r0_small_domain".to_string(),
                    JsonValue::Number(ngm_small.spectral_radius),
                ),
                (
                    "r0_large_domain".to_string(),
                    JsonValue::Number(ngm_large.spectral_radius),
                ),
                (
                    "r0_domain_abs_diff".to_string(),
                    JsonValue::Number(
                        (ngm_small.spectral_radius - ngm_large.spectral_radius).abs(),
                    ),
                ),
                (
                    "calibrated_q".to_string(),
                    JsonValue::Number(seirv_params.transmissibility),
                ),
                ("elasticity_sum".to_string(), JsonValue::Number(elas_sum)),
                (
                    "right_perron_eigenvector".to_string(),
                    JsonValue::Array(
                        ngm_small
                            .right_eigenvector
                            .unwrap_or_default()
                            .into_iter()
                            .map(JsonValue::Number)
                            .collect(),
                    ),
                ),
                (
                    "left_perron_eigenvector".to_string(),
                    JsonValue::Array(
                        ngm_small
                            .left_eigenvector
                            .unwrap_or_default()
                            .into_iter()
                            .map(JsonValue::Number)
                            .collect(),
                    ),
                ),
                (
                    "ngm_analytic_se".to_string(),
                    JsonValue::Number(ngm_unc.analytic_se),
                ),
                (
                    "ngm_mc_se".to_string(),
                    JsonValue::Number(ngm_unc.monte_carlo_se),
                ),
                (
                    "reff_at_10pct_doses".to_string(),
                    JsonValue::Number(reff_10pct),
                ),
                (
                    "reff_gradient_at_10pct_doses".to_string(),
                    JsonValue::Array(reff_grad_10pct.into_iter().map(JsonValue::Number).collect()),
                ),
                ("final_attack_rate".to_string(), JsonValue::Number(seirv_ar)),
                ("final_deaths".to_string(), JsonValue::Number(seirv_deaths)),
                (
                    "peak_infectious".to_string(),
                    JsonValue::Number(seirv_peak_i),
                ),
                (
                    "max_conservation_drift".to_string(),
                    JsonValue::Number(seirv_drift),
                ),
                ("n_fev".to_string(), JsonValue::Number(seirv_fev as f64)),
                ("checkpoints".to_string(), JsonValue::Array(seirv_cp_json)),
            ]),
        ),
        (
            "epiestim".to_string(),
            JsonValue::Object(vec![
                (
                    "n_days".to_string(),
                    JsonValue::Number(epi_cases.len() as f64),
                ),
                (
                    "n_windows".to_string(),
                    JsonValue::Number(rt_res.estimates.len() as f64),
                ),
                (
                    "si_weights_sum".to_string(),
                    JsonValue::Number(neumaier_sum(&rt_res.serial_interval_weights)),
                ),
                ("si_weights_mean".to_string(), JsonValue::Number(si_mean)),
                (
                    "si_weights_first_20".to_string(),
                    JsonValue::Array(
                        rt_res
                            .serial_interval_weights
                            .iter()
                            .take(20)
                            .copied()
                            .map(JsonValue::Number)
                            .collect(),
                    ),
                ),
                ("windows".to_string(), JsonValue::Array(rt_windows_json)),
                ("renewal_qmle".to_string(), qmle_json),
            ]),
        ),
        (
            "ert_macro_250w".to_string(),
            JsonValue::Object(vec![
                (
                    "peak_infected".to_string(),
                    JsonValue::Number(ert_lf.peak_infected),
                ),
                (
                    "final_deaths".to_string(),
                    JsonValue::Number(ert_lf.final_deaths),
                ),
                (
                    "trough_consumption_pct".to_string(),
                    JsonValue::Number(ert_lf.trough_consumption_pct),
                ),
                (
                    "welfare_w0".to_string(),
                    JsonValue::Number(ert_lf.welfare_w0),
                ),
                (
                    "consumption_equivalent_loss".to_string(),
                    JsonValue::Number(ert_lf.consumption_equivalent_loss),
                ),
                (
                    "iterations".to_string(),
                    JsonValue::Number(ert_lf.iterations as f64),
                ),
                (
                    "max_euler_residual".to_string(),
                    JsonValue::Number(ert_lf.max_euler_residual),
                ),
                (
                    "fixed_behavior_peak_infected".to_string(),
                    JsonValue::Number(ert_fixed.peak_infected),
                ),
                (
                    "fixed_behavior_final_deaths".to_string(),
                    JsonValue::Number(ert_fixed.final_deaths),
                ),
                (
                    "tax20_peak_infected".to_string(),
                    JsonValue::Number(ert_tax.peak_infected),
                ),
                (
                    "tax20_final_deaths".to_string(),
                    JsonValue::Number(ert_tax.final_deaths),
                ),
                (
                    "tax20_max_euler_residual".to_string(),
                    JsonValue::Number(ert_tax.max_euler_residual),
                ),
                ("checkpoints".to_string(), JsonValue::Array(ert_cp_json)),
            ]),
        ),
        (
            "vaccine_opt".to_string(),
            JsonValue::Object(vec![
                (
                    "deaths_no_vaccine".to_string(),
                    JsonValue::Number(vac_cmp.no_vaccine.objective_value),
                ),
                (
                    "deaths_uniform".to_string(),
                    JsonValue::Number(vac_cmp.uniform.objective_value),
                ),
                (
                    "deaths_oldest_first".to_string(),
                    JsonValue::Number(vac_cmp.oldest_first.objective_value),
                ),
                (
                    "deaths_highest_contact".to_string(),
                    JsonValue::Number(vac_cmp.highest_contact_first.objective_value),
                ),
                (
                    "deaths_optimal".to_string(),
                    JsonValue::Number(vac_cmp.optimal.objective_value),
                ),
                (
                    "deaths_optimal_kkt_residual".to_string(),
                    JsonValue::Number(vac_cmp.optimal.kkt_residual),
                ),
                (
                    "deaths_optimal_doses".to_string(),
                    JsonValue::Array(
                        vac_cmp
                            .optimal
                            .doses
                            .into_iter()
                            .map(JsonValue::Number)
                            .collect(),
                    ),
                ),
                (
                    "minimize_reff_optimal".to_string(),
                    JsonValue::Number(vac_reff.post_vaccine_reff),
                ),
                (
                    "minimize_reff_kkt_residual".to_string(),
                    JsonValue::Number(vac_reff.kkt_residual),
                ),
            ]),
        ),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
    ]);

    emit_json(flags, &json)
}

/// Computes median of a non-empty slice of timings (ms) using Hyndman-Fan Type 7.
fn median_ms(samples: &[f64]) -> Result<f64> {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    quantile_sorted(&sorted, 0.5)
}

/// Production subcommand: `bench --input <csv> --runs 3 --threads <N> --output <json>`.
/// Executes 1 cold run + `runs` warm runs of the full benchmark workload:
/// - 16-age-group POLYMOD SEIR-V (365 days x 5,000 parameter-uncertainty trajectories)
/// - 500-day Cori et al. (2013) EpiEstim Rt
/// - 250-week ERT (2021) Epi-Macro equilibrium
fn cmd_bench(flags: &HashMap<String, String>) -> Result<()> {
    let runs = get_usize(flags, "runs", 3)?.max(1);
    let threads_used = resolve_threads(get_usize(flags, "threads", 0)?);
    let trajectories = get_usize(flags, "trajectories", 5_000)?;
    let days = get_usize(flags, "days", 365)?;
    let epiestim_days = get_usize(flags, "epiestim-days", 500)?;
    let ert_horizon = get_usize(flags, "ert-horizon", 250)?;
    let total_pop = get_f64(flags, "population", 1_000_000.0)?;

    let mut input_incidence: Option<Vec<f64>> = None;
    let mut custom_demo: Option<AgeDemographics> = None;
    let mut input_schema = "canonical_us_16_polymod".to_string();

    if let Some(input_path) = flags.get("input") {
        match load_auto_csv(Path::new(input_path), total_pop, flags)? {
            LoadedInput::Incidence { cases, .. } => {
                input_incidence = Some(cases);
                input_schema = "incidence_series".to_string();
            }
            LoadedInput::AgeDemographics { demo, .. } => {
                custom_demo = Some(demo);
                input_schema = "age_demographics".to_string();
            }
            LoadedInput::CdcEmpirical {
                demo, source_kind, ..
            } => {
                custom_demo = Some(demo);
                input_schema = source_kind.to_string();
            }
        }
    }

    let (params, y0, _) = match custom_demo {
        Some(ref d) => build_seirv_from_demographics(d, flags)?,
        None => build_seirv_setup(flags)?,
    };

    let cases_500 = match input_incidence {
        Some(c) => c,
        None => simulate_anchored_incidence_series(&params, &y0, epiestim_days)?,
    };

    let t_eval: Vec<f64> = (0..=days).map(|d| d as f64).collect();
    let seed = get_u64(flags, "seed", 2026)?;
    let ode_cfg = Rk45Config::default();
    let epi_cfg = EpiEstimConfig::default();
    let ert_params = ErtParams::ert_2021_baseline(ert_horizon);
    let ert_cfg = ErtSolverConfig::default();

    struct BenchRunResult {
        total_ms: f64,
        seirv_ms: f64,
        epiestim_ms: f64,
        ert_ms: f64,
        ngm_r0: f64,
        ar_mean: f64,
        ar_q025: f64,
        ar_q975: f64,
        deaths_mean: f64,
        total_fev: usize,
        epi_windows: usize,
        epi_last_rt: f64,
        ert_peak_i: f64,
        ert_final_d: f64,
        ert_trough_c_pct: f64,
        ert_welfare_w0: f64,
        ert_euler_res: f64,
    }

    let run_once = |n_threads: usize| -> Result<BenchRunResult> {
        let unc = UncertaintySpec {
            num_trajectories: trajectories,
            seed,
            num_threads: n_threads,
            transmissibility_log_sd: 0.10,
            sigma_log_sd: 0.05,
            gamma_log_sd: 0.05,
            ifr_log_sd: 0.10,
            ve_s_sd: 0.05,
        };
        let t_all = Instant::now();

        let t0 = Instant::now();
        let ngm_r0 = age_seirv_r0(&params)?.spectral_radius;
        let ens = run_seirv_ensemble(&params, &y0, &t_eval, &unc, &ode_cfg)?;
        let seirv_ms = t0.elapsed().as_secs_f64() * 1_000.0;

        let t1 = Instant::now();
        let rt = estimate_rt_parallel(&cases_500, &epi_cfg, n_threads)?;
        let epiestim_ms = t1.elapsed().as_secs_f64() * 1_000.0;

        let t2 = Instant::now();
        let ert = solve_ert_equilibrium(&ert_params, &ert_cfg)?;
        let ert_ms = t2.elapsed().as_secs_f64() * 1_000.0;

        let total_ms = t_all.elapsed().as_secs_f64() * 1_000.0;
        let epi_last_rt = rt.estimates.last().map_or(0.0, |p| p.mean);

        Ok(BenchRunResult {
            total_ms,
            seirv_ms,
            epiestim_ms,
            ert_ms,
            ngm_r0,
            ar_mean: ens.final_attack_rate.mean,
            ar_q025: ens.final_attack_rate.q025,
            ar_q975: ens.final_attack_rate.q975,
            deaths_mean: ens.final_deaths.mean,
            total_fev: ens.total_fev,
            epi_windows: rt.estimates.len(),
            epi_last_rt,
            ert_peak_i: ert.peak_infected,
            ert_final_d: ert.final_deaths,
            ert_trough_c_pct: ert.trough_consumption_pct,
            ert_welfare_w0: ert.welfare_w0,
            ert_euler_res: ert.max_euler_residual,
        })
    };

    // 1 cold run followed by `runs` warm runs at `threads_used`.
    let cold = run_once(threads_used)?;
    let mut warm_totals = Vec::with_capacity(runs);
    let mut warm_seirv = Vec::with_capacity(runs);
    let mut warm_epi = Vec::with_capacity(runs);
    let mut warm_ert = Vec::with_capacity(runs);
    let mut last_res = cold;
    let cold_ms = last_res.total_ms;
    let cold_seirv_ms = last_res.seirv_ms;
    let cold_epi_ms = last_res.epiestim_ms;
    let cold_ert_ms = last_res.ert_ms;

    for _ in 0..runs {
        let r = run_once(threads_used)?;
        warm_totals.push(r.total_ms);
        warm_seirv.push(r.seirv_ms);
        warm_epi.push(r.epiestim_ms);
        warm_ert.push(r.ert_ms);
        last_res = r;
    }

    let med_total = median_ms(&warm_totals)?;
    let min_total = warm_totals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_total = warm_totals.iter().copied().fold(0.0_f64, f64::max);
    let med_seirv = median_ms(&warm_seirv)?;
    let med_epi = median_ms(&warm_epi)?;
    let med_ert = median_ms(&warm_ert)?;
    let traj_per_sec = if med_seirv > 0.0 {
        (trajectories as f64) / (med_seirv / 1_000.0)
    } else {
        0.0
    };

    // Measure 1 vs N thread scaling on the exact same workload (skip duplicate pass when N == 1).
    let (threads_1_ms, threads_1_seirv_ms) = if threads_used == 1 {
        (med_total, med_seirv)
    } else {
        let single = run_once(1)?;
        (single.total_ms, single.seirv_ms)
    };
    let scaling_speedup = if med_total > 0.0 {
        threads_1_ms / med_total
    } else {
        0.0
    };

    let json = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("bench".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        ("input_schema".to_string(), JsonValue::String(input_schema)),
        (
            "threads".to_string(),
            JsonValue::Number(threads_used as f64),
        ),
        ("warm_runs".to_string(), JsonValue::Number(runs as f64)),
        (
            "workload".to_string(),
            JsonValue::Object(vec![
                (
                    "seirv_age_groups".to_string(),
                    JsonValue::Number(params.num_groups() as f64),
                ),
                ("seirv_days".to_string(), JsonValue::Number(days as f64)),
                (
                    "seirv_trajectories".to_string(),
                    JsonValue::Number(trajectories as f64),
                ),
                (
                    "epiestim_days".to_string(),
                    JsonValue::Number(cases_500.len() as f64),
                ),
                (
                    "ert_horizon_weeks".to_string(),
                    JsonValue::Number(ert_horizon as f64),
                ),
            ]),
        ),
        ("cold_ms".to_string(), JsonValue::Number(cold_ms)),
        ("median_ms".to_string(), JsonValue::Number(med_total)),
        ("scale_ms_median".to_string(), JsonValue::Number(med_total)),
        ("min_ms".to_string(), JsonValue::Number(min_total)),
        ("max_ms".to_string(), JsonValue::Number(max_total)),
        (
            "threads_scaling".to_string(),
            JsonValue::Object(vec![
                ("threads_1".to_string(), JsonValue::Number(1.0)),
                (
                    "threads_n".to_string(),
                    JsonValue::Number(threads_used as f64),
                ),
                ("threads_1_ms".to_string(), JsonValue::Number(threads_1_ms)),
                ("threads_n_ms".to_string(), JsonValue::Number(med_total)),
                (
                    "threads_1_seirv_ms".to_string(),
                    JsonValue::Number(threads_1_seirv_ms),
                ),
                (
                    "threads_n_seirv_ms".to_string(),
                    JsonValue::Number(med_seirv),
                ),
                ("speedup_x".to_string(), JsonValue::Number(scaling_speedup)),
            ]),
        ),
        (
            "warm_runs_ms".to_string(),
            JsonValue::Array(warm_totals.into_iter().map(JsonValue::Number).collect()),
        ),
        (
            "stage_timings_ms".to_string(),
            JsonValue::Object(vec![
                (
                    "cold_seirv_ms".to_string(),
                    JsonValue::Number(cold_seirv_ms),
                ),
                (
                    "cold_epiestim_ms".to_string(),
                    JsonValue::Number(cold_epi_ms),
                ),
                ("cold_ert_ms".to_string(), JsonValue::Number(cold_ert_ms)),
                (
                    "seirv_ensemble_median_ms".to_string(),
                    JsonValue::Number(med_seirv),
                ),
                ("epiestim_median_ms".to_string(), JsonValue::Number(med_epi)),
                (
                    "ert_macro_median_ms".to_string(),
                    JsonValue::Number(med_ert),
                ),
                (
                    "seirv_trajectories_per_sec".to_string(),
                    JsonValue::Number(traj_per_sec),
                ),
            ]),
        ),
        (
            "estimates".to_string(),
            JsonValue::Object(vec![
                ("ngm_r0".to_string(), JsonValue::Number(last_res.ngm_r0)),
                (
                    "seirv_final_attack_rate_mean".to_string(),
                    JsonValue::Number(last_res.ar_mean),
                ),
                (
                    "seirv_final_attack_rate_q025".to_string(),
                    JsonValue::Number(last_res.ar_q025),
                ),
                (
                    "seirv_final_attack_rate_q975".to_string(),
                    JsonValue::Number(last_res.ar_q975),
                ),
                (
                    "seirv_final_deaths_mean".to_string(),
                    JsonValue::Number(last_res.deaths_mean),
                ),
                (
                    "seirv_total_fev".to_string(),
                    JsonValue::Number(last_res.total_fev as f64),
                ),
                (
                    "epiestim_n_windows".to_string(),
                    JsonValue::Number(last_res.epi_windows as f64),
                ),
                (
                    "epiestim_last_rt_mean".to_string(),
                    JsonValue::Number(last_res.epi_last_rt),
                ),
                (
                    "ert_peak_infected".to_string(),
                    JsonValue::Number(last_res.ert_peak_i),
                ),
                (
                    "ert_final_deaths".to_string(),
                    JsonValue::Number(last_res.ert_final_d),
                ),
                (
                    "ert_trough_consumption_pct".to_string(),
                    JsonValue::Number(last_res.ert_trough_c_pct),
                ),
                (
                    "ert_welfare_w0".to_string(),
                    JsonValue::Number(last_res.ert_welfare_w0),
                ),
                (
                    "ert_max_euler_residual".to_string(),
                    JsonValue::Number(last_res.ert_euler_res),
                ),
            ]),
        ),
    ]);

    emit_json(flags, &json)
}

/// Production subcommand: `demo [--threads N] [--trajectories 200]`.
/// Runs a self-contained synthetic showcase across all 5 core methods and prints a formatted summary.
fn cmd_demo(flags: &HashMap<String, String>) -> Result<()> {
    let t_total = Instant::now();
    let threads = resolve_threads(get_usize(flags, "threads", 0)?);
    let trajectories = get_usize(flags, "trajectories", 200)?;

    println!("========================================================================");
    println!("  epidemic-rs v{VERSION} — Pure Base Rust Epidemiological-Economic Suite");
    println!("  Threads: {threads} | Zero External Dependencies | Strict IEEE-754 f64");
    println!("========================================================================");

    // 1. SIR / SEIR RK45
    let t0 = Instant::now();
    let sir_p = SirParams {
        beta: 0.35,
        gamma: 0.14,
        population: 1_000_000.0,
    };
    let sir_sol = solve_rk45(
        &SirModel { params: sir_p },
        (0.0, 180.0),
        &[999_900.0, 100.0, 0.0],
        None,
        &Rk45Config::default(),
        false,
    )?;
    let (s_inf, r_inf) = sir_final_size(&sir_p, 999_900.0, 100.0, 0.0)?;
    let sir_last = sir_sol.y.last().map_or(&[0.0, 0.0, 0.0][..], Vec::as_slice);
    let sir_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    println!("\n[1/5] Homogeneous SIR RK45 (180d, N = 1,000,000) [{sir_ms:.2} ms]");
    println!(
        "      R0 = {:.4} | Final R = {:>10.2} (Analytical = {:>10.2}, S_inf = {:.2}) | n_fev = {}",
        sir_p.r0(),
        sir_last[2],
        r_inf,
        s_inf,
        sir_sol.diagnostics.n_fev
    );

    // 2. 16-Age-Group POLYMOD SEIR-V + NGM + Multi-Core Ensemble
    let t1 = Instant::now();
    let (params, y0, _) = build_seirv_setup(flags)?;
    let ngm = age_seirv_r0(&params)?;
    let ngm_unc =
        estimate_ngm_r0_uncertainty_parallel(&params, 0.05, 0.03, 0.02, 500, 42, threads)?;
    let t_eval: Vec<f64> = (0..=365).map(|d| d as f64).collect();
    let ens = run_seirv_ensemble(
        &params,
        &y0,
        &t_eval,
        &UncertaintySpec {
            num_trajectories: trajectories,
            seed: 42,
            num_threads: threads,
            transmissibility_log_sd: 0.10,
            sigma_log_sd: 0.05,
            gamma_log_sd: 0.05,
            ifr_log_sd: 0.10,
            ve_s_sd: 0.05,
        },
        &Rk45Config::default(),
    )?;
    let seirv_ms = t1.elapsed().as_secs_f64() * 1_000.0;
    println!(
        "\n[2/5] 16-Age-Group POLYMOD SEIR-V + NGM ({trajectories} trajectories x 365d) [{seirv_ms:.2} ms]"
    );
    println!(
        "      NGM R0 = {:.6} (Delta SE = {:.4}, MC SE = {:.4}, 95% CI [{:.3}, {:.3}])",
        ngm.spectral_radius,
        ngm_unc.analytic_se,
        ngm_unc.monte_carlo_se,
        ngm_unc.ci95_lower,
        ngm_unc.ci95_upper
    );
    println!(
        "      Attack Rate = {:.2}% [95% UI: {:.2}% - {:.2}%] | Deaths = {:.0} [95% UI: {:.0} - {:.0}]",
        100.0 * ens.final_attack_rate.mean,
        100.0 * ens.final_attack_rate.q025,
        100.0 * ens.final_attack_rate.q975,
        ens.final_deaths.mean,
        ens.final_deaths.q025,
        ens.final_deaths.q975
    );

    // 3. Cori et al. (2013) EpiEstim Rt + Poisson QMLE
    let t2 = Instant::now();
    let inc = simulate_anchored_incidence_series(&params, &y0, 200)?;
    let epi_cfg = EpiEstimConfig::default();
    let rt = estimate_rt_parallel(&inc, &epi_cfg, threads)?;
    let si = discrete_si_gamma(4.7, 2.9, None)?;
    let qmle = estimate_renewal_qmle_parallel(&inc, &si, (20, 48), None, 300, 42, threads)?;
    let epi_ms = t2.elapsed().as_secs_f64() * 1_000.0;
    println!("\n[3/5] Cori et al. (2013) EpiEstim Bayesian Rt (200d) [{epi_ms:.2} ms]");
    if let (Some(first), Some(last)) = (rt.estimates.first(), rt.estimates.last()) {
        println!(
            "      Early Rt (day {:>3}) = {:.3} [95% CrI: {:.3}, {:.3}] | Late Rt (day {:>3}) = {:.3} [95% CrI: {:.3}, {:.3}]",
            first.t_end, first.mean, first.q025, first.q975, last.t_end, last.mean, last.q025, last.q975
        );
    }
    println!(
        "      QMLE (days 20..48): R_hat = {:.4} | SE_analytic = {:.4} | SE_HC1 = {:.4} | SE_boot = {:.4}",
        qmle.r_hat,
        qmle.se_analytic,
        qmle.se_sandwich_hc1,
        qmle.se_bootstrap.unwrap_or(0.0)
    );

    // 4. ERT (2021) Epi-Macro Behavioral Equilibrium vs Fixed Behavior
    let t3 = Instant::now();
    let ert_p = ErtParams::ert_2021_baseline(250);
    let ert_lf = solve_ert_equilibrium(&ert_p, &ErtSolverConfig::default())?;
    let ert_fixed = simulate_ert_fixed_behavior(&ert_p)?;
    let ert_ms = t3.elapsed().as_secs_f64() * 1_000.0;
    println!("\n[4/5] ERT (2021) Epi-Macro Equilibrium (250 weeks) [{ert_ms:.2} ms]");
    println!(
        "      Behavioral Eq:   Peak I = {:5.2}% | Final Deaths = {:5.3}% | Trough C = {:+6.2}% | Euler Res = {:.2e}",
        100.0 * ert_lf.peak_infected,
        100.0 * ert_lf.final_deaths,
        ert_lf.trough_consumption_pct,
        ert_lf.max_euler_residual
    );
    println!(
        "      Fixed Behavior:  Peak I = {:5.2}% | Final Deaths = {:5.3}% | Trough C = {:+6.2}% | CE Loss   = {:+6.3}%",
        100.0 * ert_fixed.peak_infected,
        100.0 * ert_fixed.final_deaths,
        ert_fixed.trough_consumption_pct,
        100.0 * ert_lf.consumption_equivalent_loss
    );

    // 5. Adjoint-ODE Optimal Age-Targeted Vaccine Allocation
    let t4 = Instant::now();
    let total_pop = neumaier_sum(&params.population);
    let upper_bounds: Vec<f64> = (0..params.num_groups())
        .map(|a| 0.85 * y0[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)])
        .collect();
    let cmp = compare_allocation_strategies_parallel(
        &params,
        &y0,
        &AllocationObjective::MinimizeDeaths { horizon: 365.0 },
        &AllocationConstraints {
            total_budget: 0.25 * total_pop,
            upper_bounds,
        },
        &VaccineOptimizerConfig::default(),
        &Rk45Config::default(),
        threads,
    )?;
    let vac_ms = t4.elapsed().as_secs_f64() * 1_000.0;
    println!(
        "\n[5/5] Optimal Age-Targeted Vaccine Allocation (25% supply, Min Deaths) [{vac_ms:.2} ms]"
    );
    println!(
        "      No Vaccine: {:>8.1} | Uniform: {:>8.1} | Oldest-First: {:>8.1} | Optimal: {:>8.1} (KKT = {:.2e})",
        cmp.no_vaccine.objective_value,
        cmp.uniform.objective_value,
        cmp.oldest_first.objective_value,
        cmp.optimal.objective_value,
        cmp.optimal.kkt_residual
    );

    let total_ms = t_total.elapsed().as_secs_f64() * 1_000.0;
    println!("\n------------------------------------------------------------------------");
    println!("  Total Demo Runtime: {total_ms:.2} ms (all results live-computed)");
    println!("------------------------------------------------------------------------");
    Ok(())
}

fn cmd_sir(flags: &HashMap<String, String>) -> Result<()> {
    let beta = get_f64(flags, "beta", 0.35)?;
    let gamma = get_f64(flags, "gamma", 0.14)?;
    let pop = get_f64(flags, "population", 1_000_000.0)?;
    let i0 = get_f64(flags, "i0", 100.0)?;
    let days = get_usize(flags, "days", 180)?;

    let params = SirParams {
        beta,
        gamma,
        population: pop,
    };
    params.validate()?;
    if !i0.is_finite() || i0 < 0.0 || i0 > pop {
        return Err(EpidemicError::InvalidParameter {
            name: "i0",
            value: i0,
            reason: "i0 must be finite and in [0, population]",
        });
    }
    let model = SirModel { params };
    let y0 = [pop - i0, i0, 0.0];
    let t_eval: Vec<f64> = (0..=days).map(|d| d as f64).collect();
    let sol = solve_rk45(
        &model,
        (0.0, days as f64),
        &y0,
        Some(&t_eval),
        &Rk45Config::default(),
        false,
    )?;
    let (s_inf, r_inf) = sir_final_size(&params, y0[0], y0[1], y0[2])?;
    let peak_i = sol.y.iter().map(|v| v[1]).fold(0.0_f64, f64::max);
    let last = sol.y.last().map_or(&y0[..], Vec::as_slice);

    let json = JsonValue::Object(vec![
        ("model".to_string(), JsonValue::String("SIR".to_string())),
        ("r0".to_string(), JsonValue::Number(params.r0())),
        ("days".to_string(), JsonValue::Number(days as f64)),
        ("peak_infectious".to_string(), JsonValue::Number(peak_i)),
        ("final_s".to_string(), JsonValue::Number(last[0])),
        ("final_i".to_string(), JsonValue::Number(last[1])),
        ("final_r".to_string(), JsonValue::Number(last[2])),
        ("analytical_s_inf".to_string(), JsonValue::Number(s_inf)),
        ("analytical_r_inf".to_string(), JsonValue::Number(r_inf)),
        (
            "n_fev".to_string(),
            JsonValue::Number(sol.diagnostics.n_fev as f64),
        ),
    ]);
    emit_json(flags, &json)
}

fn cmd_seir(flags: &HashMap<String, String>) -> Result<()> {
    let beta = get_f64(flags, "beta", 0.35)?;
    let sigma = get_f64(flags, "sigma", 0.2)?;
    let gamma = get_f64(flags, "gamma", 0.14)?;
    let pop = get_f64(flags, "population", 1_000_000.0)?;
    let i0 = get_f64(flags, "i0", 100.0)?;
    let days = get_usize(flags, "days", 240)?;

    let params = SeirParams {
        beta,
        sigma,
        gamma,
        population: pop,
    };
    params.validate()?;
    if !i0.is_finite() || i0 < 0.0 || i0 > pop {
        return Err(EpidemicError::InvalidParameter {
            name: "i0",
            value: i0,
            reason: "i0 must be finite and in [0, population]",
        });
    }
    let model = SeirModel { params };
    let y0 = [pop - i0, 0.0, i0, 0.0];
    let t_eval: Vec<f64> = (0..=days).map(|d| d as f64).collect();
    let sol = solve_rk45(
        &model,
        (0.0, days as f64),
        &y0,
        Some(&t_eval),
        &Rk45Config::default(),
        false,
    )?;
    let peak_i = sol.y.iter().map(|v| v[2]).fold(0.0_f64, f64::max);
    let last = sol.y.last().map_or(&y0[..], Vec::as_slice);

    let json = JsonValue::Object(vec![
        ("model".to_string(), JsonValue::String("SEIR".to_string())),
        ("r0".to_string(), JsonValue::Number(params.r0())),
        (
            "exponential_growth_rate".to_string(),
            JsonValue::Number(params.growth_rate()),
        ),
        ("peak_infectious".to_string(), JsonValue::Number(peak_i)),
        ("final_s".to_string(), JsonValue::Number(last[0])),
        ("final_r".to_string(), JsonValue::Number(last[3])),
        (
            "n_fev".to_string(),
            JsonValue::Number(sol.diagnostics.n_fev as f64),
        ),
    ]);
    emit_json(flags, &json)
}

fn cmd_seirv(flags: &HashMap<String, String>) -> Result<()> {
    let (params, y0, _) = build_seirv_setup(flags)?;
    let days = get_usize(flags, "days", 365)?;
    let trajectories = get_usize(flags, "trajectories", 1)?;
    let t_eval: Vec<f64> = (0..=days).map(|d| d as f64).collect();
    let cfg = Rk45Config::default();

    if trajectories <= 1 {
        let model = AgeSeirvModel::new(params.clone())?;
        let sol = solve_rk45(&model, (0.0, days as f64), &y0, Some(&t_eval), &cfg, false)?;
        let drift = model.max_conservation_drift(&sol)?;
        let n = params.num_groups();
        let total_pop = neumaier_sum(&params.population);
        let last = sol.y.last().map_or(&y0[..], Vec::as_slice);
        let mut deaths = 0.0_f64;
        let mut uninf = 0.0_f64;
        for a in 0..n {
            let base = a * SEIRV_COMPARTMENTS_PER_AGE;
            uninf += last[base] + last[base + 1];
            deaths += last[base + 7];
        }
        let r0 = age_seirv_r0(&params)?.spectral_radius;
        let json = JsonValue::Object(vec![
            (
                "model".to_string(),
                JsonValue::String("POLYMOD-SEIRV".to_string()),
            ),
            ("age_groups".to_string(), JsonValue::Number(n as f64)),
            ("r0".to_string(), JsonValue::Number(r0)),
            (
                "final_attack_rate".to_string(),
                JsonValue::Number((total_pop - uninf) / total_pop),
            ),
            ("final_deaths".to_string(), JsonValue::Number(deaths)),
            (
                "max_conservation_drift".to_string(),
                JsonValue::Number(drift),
            ),
            (
                "n_fev".to_string(),
                JsonValue::Number(sol.diagnostics.n_fev as f64),
            ),
        ]);
        emit_json(flags, &json)
    } else {
        let unc = UncertaintySpec {
            num_trajectories: trajectories,
            seed: get_u64(flags, "seed", 42)?,
            num_threads: get_usize(flags, "threads", 0)?,
            transmissibility_log_sd: get_f64(flags, "q-log-sd", 0.10)?,
            sigma_log_sd: get_f64(flags, "sigma-log-sd", 0.05)?,
            gamma_log_sd: get_f64(flags, "gamma-log-sd", 0.05)?,
            ifr_log_sd: get_f64(flags, "ifr-log-sd", 0.10)?,
            ve_s_sd: get_f64(flags, "ve-s-sd", 0.05)?,
        };
        let summary = run_seirv_ensemble(&params, &y0, &t_eval, &unc, &cfg)?;
        let json = JsonValue::Object(vec![
            (
                "model".to_string(),
                JsonValue::String("POLYMOD-SEIRV-Ensemble".to_string()),
            ),
            (
                "trajectories".to_string(),
                JsonValue::Number(trajectories as f64),
            ),
            (
                "final_attack_rate_mean".to_string(),
                JsonValue::Number(summary.final_attack_rate.mean),
            ),
            (
                "final_attack_rate_q025".to_string(),
                JsonValue::Number(summary.final_attack_rate.q025),
            ),
            (
                "final_attack_rate_q975".to_string(),
                JsonValue::Number(summary.final_attack_rate.q975),
            ),
            (
                "final_deaths_mean".to_string(),
                JsonValue::Number(summary.final_deaths.mean),
            ),
            (
                "final_deaths_q025".to_string(),
                JsonValue::Number(summary.final_deaths.q025),
            ),
            (
                "final_deaths_q975".to_string(),
                JsonValue::Number(summary.final_deaths.q975),
            ),
            (
                "total_fev".to_string(),
                JsonValue::Number(summary.total_fev as f64),
            ),
        ]);
        emit_json(flags, &json)
    }
}

fn cmd_ngm(flags: &HashMap<String, String>) -> Result<()> {
    let (params, _, _) = build_seirv_setup(flags)?;
    let res = age_seirv_r0(&params)?;
    let right = res
        .right_eigenvector
        .unwrap_or_default()
        .into_iter()
        .map(JsonValue::Number)
        .collect();
    let elas_sum = res
        .elasticity
        .as_ref()
        .map(|m| neumaier_sum(m.as_slice()))
        .unwrap_or(0.0);

    let json = JsonValue::Object(vec![
        (
            "spectral_radius_r0".to_string(),
            JsonValue::Number(res.spectral_radius),
        ),
        (
            "calibrated_transmissibility_q".to_string(),
            JsonValue::Number(params.transmissibility),
        ),
        ("elasticity_sum".to_string(), JsonValue::Number(elas_sum)),
        (
            "right_perron_eigenvector".to_string(),
            JsonValue::Array(right),
        ),
    ]);
    emit_json(flags, &json)
}

fn cmd_epiestim(flags: &HashMap<String, String>) -> Result<()> {
    let threads = get_usize(flags, "threads", 0)?;
    let cases: Vec<f64> = if let Some(path) = flags.get("input") {
        let date_col = flags.get("date-col").map_or("date", String::as_str);
        let cases_col = flags.get("cases-col").map_or("cases", String::as_str);
        IncidenceSeries::from_csv_file(Path::new(path), date_col, cases_col)?.cases
    } else {
        let params = SirParams {
            beta: 0.32,
            gamma: 0.14,
            population: 1_000_000.0,
        };
        let model = SirModel { params };
        let days = get_usize(flags, "days", 120)?;
        let t_eval: Vec<f64> = (0..=days).map(|d| d as f64).collect();
        let sol = solve_rk45(
            &model,
            (0.0, days as f64),
            &[999_900.0, 100.0, 0.0],
            Some(&t_eval),
            &Rk45Config::default(),
            false,
        )?;
        let mut inc = vec![100.0];
        for k in 1..sol.y.len() {
            inc.push((sol.y[k - 1][0] - sol.y[k][0]).max(0.0));
        }
        inc
    };

    let mean_si = get_f64(flags, "mean-si", 4.7)?;
    let std_si = get_f64(flags, "std-si", 2.9)?;
    let window_size = get_usize(flags, "window", 7)?;
    let prior_mean = get_f64(flags, "prior-mean", 5.0)?;
    let prior_std = get_f64(flags, "prior-std", 5.0)?;

    let cfg = EpiEstimConfig {
        serial_interval: SerialInterval::ShiftedGamma {
            mean: mean_si,
            std: std_si,
            max_lag: None,
        },
        prior: GammaPrior::from_mean_std(prior_mean, prior_std)?,
        window_size,
        max_cv_warning: 0.3,
    };

    let res = estimate_rt_parallel(&cases, &cfg, threads)?;
    let first = res.estimates.first().copied();
    let last = res.estimates.last().copied();
    let json = JsonValue::Object(vec![
        ("n_days".to_string(), JsonValue::Number(cases.len() as f64)),
        (
            "n_windows".to_string(),
            JsonValue::Number(res.estimates.len() as f64),
        ),
        (
            "si_support_days".to_string(),
            JsonValue::Number(res.serial_interval_weights.len() as f64),
        ),
        (
            "first_rt_mean".to_string(),
            first.map_or(JsonValue::Null, |p| JsonValue::Number(p.mean)),
        ),
        (
            "first_rt_q025".to_string(),
            first.map_or(JsonValue::Null, |p| JsonValue::Number(p.q025)),
        ),
        (
            "first_rt_q975".to_string(),
            first.map_or(JsonValue::Null, |p| JsonValue::Number(p.q975)),
        ),
        (
            "last_rt_mean".to_string(),
            last.map_or(JsonValue::Null, |p| JsonValue::Number(p.mean)),
        ),
        (
            "last_rt_q025".to_string(),
            last.map_or(JsonValue::Null, |p| JsonValue::Number(p.q025)),
        ),
        (
            "last_rt_q975".to_string(),
            last.map_or(JsonValue::Null, |p| JsonValue::Number(p.q975)),
        ),
    ]);
    emit_json(flags, &json)
}

fn cmd_ert(flags: &HashMap<String, String>) -> Result<()> {
    let horizon = get_usize(flags, "horizon", 250)?;
    let mut params = ErtParams::ert_2021_baseline(horizon);
    params.kappa = get_f64(flags, "kappa", params.kappa)?;
    params.vaccine_arrival_prob = get_f64(flags, "delta-v", params.vaccine_arrival_prob)?;
    let tax = get_f64(flags, "tax", 0.0)?;

    let cfg = ErtSolverConfig::default();
    let eq = if tax > 0.0 {
        let mu = vec![tax; horizon];
        solve_ert_containment(&params, &mu, &cfg)?
    } else {
        solve_ert_equilibrium(&params, &cfg)?
    };

    let json = JsonValue::Object(vec![
        (
            "horizon_weeks".to_string(),
            JsonValue::Number(horizon as f64),
        ),
        (
            "peak_infected".to_string(),
            JsonValue::Number(eq.peak_infected),
        ),
        (
            "final_deaths".to_string(),
            JsonValue::Number(eq.final_deaths),
        ),
        (
            "trough_consumption_pct".to_string(),
            JsonValue::Number(eq.trough_consumption_pct),
        ),
        ("welfare_w0".to_string(), JsonValue::Number(eq.welfare_w0)),
        (
            "consumption_equivalent_loss".to_string(),
            JsonValue::Number(eq.consumption_equivalent_loss),
        ),
        (
            "iterations".to_string(),
            JsonValue::Number(eq.iterations as f64),
        ),
        (
            "max_euler_residual".to_string(),
            JsonValue::Number(eq.max_euler_residual),
        ),
    ]);
    emit_json(flags, &json)
}

fn cmd_vaccine_opt(flags: &HashMap<String, String>) -> Result<()> {
    let (params, y0, life_exp) = build_seirv_setup(flags)?;
    let n = params.num_groups();
    let total_pop = neumaier_sum(&params.population);
    let supply_frac = get_f64(flags, "supply-frac", 0.25)?;
    let max_uptake = get_f64(flags, "max-uptake", 0.85)?;
    let horizon = get_f64(flags, "horizon", 365.0)?;
    let threads = get_usize(flags, "threads", 0)?;
    let obj_name = flags.get("objective").map_or("deaths", String::as_str);

    let objective = match obj_name {
        "deaths" => AllocationObjective::MinimizeDeaths { horizon },
        "yll" => AllocationObjective::MinimizeYll {
            horizon,
            life_expectancy: life_exp,
        },
        "infections" => AllocationObjective::MinimizeInfections { horizon },
        "reff" => AllocationObjective::MinimizeReff,
        other => {
            return Err(EpidemicError::ParseError {
                line: 0,
                message: format!(
                    "unknown objective `{other}`; expected deaths|yll|infections|reff"
                ),
            });
        }
    };

    let upper_bounds: Vec<f64> = (0..n)
        .map(|a| max_uptake * y0[AgeSeirvModel::state_index(a, SeirvCompartment::Susceptible)])
        .collect();
    let constraints = AllocationConstraints {
        total_budget: supply_frac * total_pop,
        upper_bounds,
    };

    let cmp = compare_allocation_strategies_parallel(
        &params,
        &y0,
        &objective,
        &constraints,
        &VaccineOptimizerConfig::default(),
        &Rk45Config::default(),
        threads,
    )?;

    let json = JsonValue::Object(vec![
        (
            "objective".to_string(),
            JsonValue::String(obj_name.to_string()),
        ),
        (
            "supply_fraction".to_string(),
            JsonValue::Number(supply_frac),
        ),
        (
            "no_vaccine_objective".to_string(),
            JsonValue::Number(cmp.no_vaccine.objective_value),
        ),
        (
            "uniform_objective".to_string(),
            JsonValue::Number(cmp.uniform.objective_value),
        ),
        (
            "oldest_first_objective".to_string(),
            JsonValue::Number(cmp.oldest_first.objective_value),
        ),
        (
            "highest_contact_objective".to_string(),
            JsonValue::Number(cmp.highest_contact_first.objective_value),
        ),
        (
            "optimal_objective".to_string(),
            JsonValue::Number(cmp.optimal.objective_value),
        ),
        (
            "optimal_kkt_residual".to_string(),
            JsonValue::Number(cmp.optimal.kkt_residual),
        ),
        (
            "optimal_post_vaccine_reff".to_string(),
            JsonValue::Number(cmp.optimal.post_vaccine_reff),
        ),
    ]);
    emit_json(flags, &json)
}

fn dispatch(args: &[String]) -> Result<()> {
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };
    let rest = &args[1..];
    match cmd {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("epidemic {VERSION}");
            Ok(())
        }
        "info" => {
            print_info();
            Ok(())
        }
        "estimate" => cmd_estimate(&parse_flags(rest)?),
        "parity" => cmd_parity(&parse_flags(rest)?),
        "bench" => cmd_bench(&parse_flags(rest)?),
        "demo" => cmd_demo(&parse_flags(rest)?),
        "sir" => cmd_sir(&parse_flags(rest)?),
        "seir" => cmd_seir(&parse_flags(rest)?),
        "seirv" => cmd_seirv(&parse_flags(rest)?),
        "ngm" => cmd_ngm(&parse_flags(rest)?),
        "epiestim" => cmd_epiestim(&parse_flags(rest)?),
        "ert" => cmd_ert(&parse_flags(rest)?),
        "vaccine-opt" => cmd_vaccine_opt(&parse_flags(rest)?),
        other => Err(EpidemicError::ParseError {
            line: 0,
            message: format!("unknown command `{other}`; run `epidemic --help`"),
        }),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

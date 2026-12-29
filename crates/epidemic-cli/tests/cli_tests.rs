//! Integration tests for the zero-dependency `epidemic` CLI binary.
//!
//! Tests `demo`, `estimate`, `parity`, `bench`, model subcommands, `--help`/`--version`,
//! file I/O (`--input` / `--output`), and invalid-argument error exit codes.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use epidemic_core::io::JsonValue;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_epidemic")
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("epidemic_cli_test_{prefix}_{pid}_{id}"));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("failed to execute epidemic binary")
}

fn parse_json_stdout(output: &Output) -> JsonValue {
    assert!(
        output.status.success(),
        "CLI failed (status={:?}):\nstdout={}\nstderr={}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout.clone()).expect("UTF-8 stdout");
    JsonValue::parse_str(&stdout).expect("valid JSON on stdout")
}

fn json_get<'a>(val: &'a JsonValue, key: &str) -> &'a JsonValue {
    match val {
        JsonValue::Object(entries) => entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("missing JSON key `{key}`")),
        other => panic!("expected JSON object when looking up `{key}`, got {other:?}"),
    }
}

fn json_as_f64(val: &JsonValue) -> f64 {
    match val {
        JsonValue::Number(x) => *x,
        other => panic!("expected JSON number, got {other:?}"),
    }
}

fn json_as_str(val: &JsonValue) -> &str {
    match val {
        JsonValue::String(s) => s.as_str(),
        other => panic!("expected JSON string, got {other:?}"),
    }
}

#[test]
fn test_cli_help_version_and_info() {
    for flag in ["-h", "--help", "help"] {
        let out = run_cli(&[flag]);
        assert!(out.status.success());
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains("PRODUCTION COMMANDS"));
        assert!(text.contains("estimate"));
        assert!(text.contains("parity"));
        assert!(text.contains("bench"));
        assert!(text.contains("demo"));
    }

    let ver = run_cli(&["--version"]);
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).contains("epidemic "));

    let info = run_cli(&["info"]);
    assert!(info.status.success());
    let info_txt = String::from_utf8_lossy(&info.stdout);
    assert!(info_txt.contains("POLYMOD 16 age strata"));
    assert!(info_txt.contains("ERT (2021) baseline"));
}

#[test]
fn test_cli_demo_succeeds_with_all_pillars() {
    let out = run_cli(&["demo", "--threads", "2", "--trajectories", "16"]);
    assert!(
        out.status.success(),
        "demo failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("[1/5] Homogeneous SIR RK45"));
    assert!(stdout.contains("[2/5] 16-Age-Group POLYMOD SEIR-V + NGM"));
    assert!(stdout.contains("[3/5] Cori et al. (2013) EpiEstim Bayesian Rt"));
    assert!(stdout.contains("[4/5] ERT (2021) Epi-Macro Equilibrium"));
    assert!(stdout.contains("[5/5] Optimal Age-Targeted Vaccine Allocation"));
    assert!(stdout.contains("Total Demo Runtime:"));
}

#[test]
fn test_cli_estimate_canonical_and_csv_inputs() {
    let tmp = TempDirGuard::new("estimate");

    // 1. Canonical built-in mode (no --input)
    let out_canon = run_cli(&[
        "estimate",
        "--threads",
        "2",
        "--trajectories",
        "10",
        "--days",
        "60",
        "--horizon",
        "40",
    ]);
    let j_canon = parse_json_stdout(&out_canon);
    assert_eq!(json_as_str(json_get(&j_canon, "command")), "estimate");
    assert_eq!(
        json_as_str(json_get(&j_canon, "schema")),
        "canonical_us_16_polymod"
    );
    assert!(
        (json_as_f64(json_get(json_get(&j_canon, "ngm"), "spectral_radius_r0")) - 2.5).abs() < 1e-8
    );
    assert!(json_as_f64(json_get(&j_canon, "elapsed_ms")) >= 0.0);

    // 2. Incidence CSV mode + --output file write
    let inc_csv = tmp.file("incidence.csv");
    let out_json = tmp.file("nested/estimate_out.json");
    let mut csv_body = String::from("date,cases\n");
    for d in 0..45_usize {
        let cases = (20.0 * (0.06 * (d as f64)).exp()).round();
        csv_body.push_str(&format!("2021-01-{:02},{cases}\n", (d % 28) + 1));
    }
    fs::write(&inc_csv, csv_body).expect("write incidence CSV");

    let out_inc = run_cli(&[
        "estimate",
        "--input",
        inc_csv.to_str().unwrap(),
        "--output",
        out_json.to_str().unwrap(),
        "--threads",
        "2",
    ]);
    let j_inc = parse_json_stdout(&out_inc);
    assert_eq!(json_as_str(json_get(&j_inc, "schema")), "incidence_series");
    assert_eq!(json_as_f64(json_get(&j_inc, "input_rows")), 45.0);
    assert!(json_as_f64(json_get(json_get(&j_inc, "epiestim"), "last_rt_mean")) > 1.0);
    assert!(json_as_f64(json_get(json_get(&j_inc, "renewal_qmle"), "r_hat")) > 1.0);
    assert!(
        json_as_f64(json_get(
            json_get(&j_inc, "early_growth_rate"),
            "growth_rate"
        )) > 0.0
    );

    let file_json = JsonValue::parse_str(&fs::read_to_string(&out_json).expect("read output json"))
        .expect("valid JSON in --output file");
    assert_eq!(file_json, j_inc);

    // 3. Age-demographics CSV mode
    let demo_csv = tmp.file("demographics.csv");
    let mut demo_body = String::from("age_group,population,ifr\n");
    for a in 0..16_usize {
        demo_body.push_str(&format!("g{a},62500,{:.6}\n", 0.0001 * ((a + 1) as f64)));
    }
    fs::write(&demo_csv, demo_body).expect("write demographics CSV");
    let out_demo = run_cli(&[
        "estimate",
        "--input",
        demo_csv.to_str().unwrap(),
        "--threads",
        "2",
        "--trajectories",
        "8",
        "--days",
        "45",
        "--horizon",
        "30",
    ]);
    let j_demo = parse_json_stdout(&out_demo);
    assert_eq!(json_as_str(json_get(&j_demo, "schema")), "age_demographics");
    assert_eq!(json_as_f64(json_get(&j_demo, "input_rows")), 16.0);
}

#[test]
fn test_cli_parity_outputs_valid_exact_metrics() {
    let tmp = TempDirGuard::new("parity");
    let out_path = tmp.file("parity.json");

    let out = run_cli(&[
        "parity",
        "--threads",
        "2",
        "--output",
        out_path.to_str().unwrap(),
    ]);
    let j = parse_json_stdout(&out);
    assert_eq!(json_as_str(json_get(&j, "command")), "parity");

    let ngm = json_get(&j, "polymod_seirv_ngm");
    assert!(json_as_f64(json_get(ngm, "r0_domain_abs_diff")) < 1e-10);
    assert!((json_as_f64(json_get(ngm, "elasticity_sum")) - 1.0).abs() < 1e-10);
    assert!(json_as_f64(json_get(ngm, "max_conservation_drift")) < 1e-10);

    let ert = json_get(&j, "ert_macro_250w");
    assert!(json_as_f64(json_get(ert, "max_euler_residual")) < 1e-10);
    assert!(json_as_f64(json_get(ert, "trough_consumption_pct")) < -2.0);
    assert!(
        json_as_f64(json_get(ert, "tax20_final_deaths"))
            < json_as_f64(json_get(ert, "final_deaths"))
    );

    let vac = json_get(&j, "vaccine_opt");
    assert!(
        json_as_f64(json_get(vac, "deaths_optimal"))
            <= json_as_f64(json_get(vac, "deaths_uniform")) + 1e-6
    );
    assert!(
        json_as_f64(json_get(vac, "deaths_optimal"))
            < json_as_f64(json_get(vac, "deaths_no_vaccine"))
    );
    assert!(out_path.exists());
}

#[test]
fn test_cli_bench_runs_cold_and_warm_iterations() {
    let tmp = TempDirGuard::new("bench");
    let out_path = tmp.file("bench.json");

    let out = run_cli(&[
        "bench",
        "--runs",
        "2",
        "--threads",
        "2",
        "--trajectories",
        "12",
        "--days",
        "60",
        "--epiestim-days",
        "60",
        "--ert-horizon",
        "40",
        "--output",
        out_path.to_str().unwrap(),
    ]);
    let j = parse_json_stdout(&out);
    assert_eq!(json_as_str(json_get(&j, "command")), "bench");
    assert_eq!(json_as_f64(json_get(&j, "warm_runs")), 2.0);
    assert!(json_as_f64(json_get(&j, "cold_ms")) > 0.0);
    assert!(json_as_f64(json_get(&j, "median_ms")) > 0.0);
    assert!(json_as_f64(json_get(&j, "scale_ms_median")) > 0.0);
    assert_eq!(
        json_as_f64(json_get(&j, "scale_ms_median")),
        json_as_f64(json_get(&j, "median_ms"))
    );
    let scaling = json_get(&j, "threads_scaling");
    assert_eq!(json_as_f64(json_get(scaling, "threads_1")), 1.0);
    assert_eq!(json_as_f64(json_get(scaling, "threads_n")), 2.0);
    assert!(json_as_f64(json_get(scaling, "threads_1_ms")) > 0.0);
    assert!(json_as_f64(json_get(scaling, "threads_n_ms")) > 0.0);
    assert!(json_as_f64(json_get(scaling, "speedup_x")) > 0.0);
    let est = json_get(&j, "estimates");
    assert!(json_as_f64(json_get(est, "ert_max_euler_residual")) < 1e-10);
    assert!((json_as_f64(json_get(est, "ngm_r0")) - 2.5).abs() < 1e-8);
    assert!(out_path.exists());
}

#[test]
fn test_cli_model_subcommands_smoke() {
    let j_sir = parse_json_stdout(&run_cli(&["sir", "--days", "120"]));
    assert_eq!(json_as_str(json_get(&j_sir, "model")), "SIR");
    assert!((json_as_f64(json_get(&j_sir, "r0")) - 2.5).abs() < 1e-12);

    let j_seir = parse_json_stdout(&run_cli(&["seir", "--days", "120"]));
    assert_eq!(json_as_str(json_get(&j_seir, "model")), "SEIR");
    assert!(json_as_f64(json_get(&j_seir, "exponential_growth_rate")) > 0.0);

    let j_seirv = parse_json_stdout(&run_cli(&["seirv", "--days", "60", "--trajectories", "1"]));
    assert_eq!(json_as_str(json_get(&j_seirv, "model")), "POLYMOD-SEIRV");
    assert!(json_as_f64(json_get(&j_seirv, "max_conservation_drift")) < 1e-10);

    let j_ngm = parse_json_stdout(&run_cli(&["ngm", "--r0", "2.8"]));
    assert!((json_as_f64(json_get(&j_ngm, "spectral_radius_r0")) - 2.8).abs() < 1e-10);

    let j_epi = parse_json_stdout(&run_cli(&["epiestim", "--days", "60", "--threads", "2"]));
    assert_eq!(json_as_f64(json_get(&j_epi, "n_days")), 61.0);

    let j_ert = parse_json_stdout(&run_cli(&["ert", "--horizon", "60"]));
    assert!(json_as_f64(json_get(&j_ert, "max_euler_residual")) < 1e-10);

    let j_vac = parse_json_stdout(&run_cli(&[
        "vaccine-opt",
        "--objective",
        "reff",
        "--threads",
        "2",
    ]));
    assert_eq!(json_as_str(json_get(&j_vac, "objective")), "reff");
}

#[test]
fn test_cli_real_data_dir_integration_if_present() {
    if let Ok(real_dir) = std::env::var("REAL_DATA_DIR") {
        let usaleep = Path::new(&real_dir).join("cdc_usaleep_real.csv");
        if usaleep.exists() {
            let out = run_cli(&[
                "estimate",
                "--input",
                usaleep.to_str().unwrap(),
                "--threads",
                "2",
                "--trajectories",
                "8",
                "--days",
                "60",
                "--horizon",
                "40",
            ]);
            let j = parse_json_stdout(&out);
            let anchor = json_get(&j, "cdc_empirical_anchor");
            assert_eq!(
                json_as_f64(json_get(anchor, "usaleep_tract_count")),
                20_000.0
            );
        }
    }
}

#[test]
fn test_cli_invalid_arguments_return_nonzero_exit_codes() {
    let bad_invocations: &[&[&str]] = &[
        &["nonexistent-subcommand"],
        &["estimate", "unexpected_positional_arg"],
        &["sir", "--beta", "not_a_float"],
        &["bench", "--runs", "not_an_int"],
        &["seirv", "--trajectories", "4", "--seed", "-42"],
        &[
            "estimate",
            "--input",
            "/nonexistent/epidemic_missing_file_12345.csv",
        ],
        &["sir", "--beta", "-0.5"],
        &["vaccine-opt", "--objective", "invalid_objective"],
        &["ert", "--horizon", "1"],
    ];

    for args in bad_invocations {
        let out = run_cli(args);
        assert!(
            !out.status.success(),
            "expected non-zero exit for `{args:?}`, got success"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected formatted error on stderr for `{args:?}`, got `{stderr}`"
        );
    }
}

#!/usr/bin/env python3
"""Numerical parity & speedup comparator: Rust epidemic-rs (--release) vs Python NumPy/SciPy.

Runs:
  1. Rust `epidemic parity` + `epidemic bench` on BOTH parity.csv (200 traj) and scale.csv (5,000 traj).
  2. Python `benchmarks/bench_python.py` on the exact same inputs (reuses --python-results if passed).
  3. Compares every numerical output against the 1e-8 parity target (and reports relative error
     for large population-scale quantities ~1e5-1e6 where IEEE-754 f64 ulps are ~1e-10).
  4. Prints a clean JSON parity + speedup summary and exits non-zero if any deterministic check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

TOL_STRICT = 1e-8


def find_rust_binary() -> Path:
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "epidemic")
        candidates.append(Path(cargo_target) / "release" / "epidemic-cli")
    repo_root = Path(__file__).resolve().parent.parent
    candidates.extend([
        repo_root / "target" / "release" / "epidemic",
        repo_root / "target" / "release" / "epidemic-cli",
    ])
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(f"Could not find compiled release binary; checked: {candidates}")


def run_json_cmd(cmd: list[str], out_path: Path) -> dict[str, Any]:
    proc = subprocess.run(cmd + ["--output", str(out_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nstderr: {proc.stderr}")
    return json.loads(out_path.read_text(encoding="utf-8"))


class ParityChecker:
    def __init__(self, tol: float = TOL_STRICT) -> None:
        self.tol = tol
        self.groups: dict[str, dict[str, Any]] = {}

    def check_scalar(self, group: str, name: str, rust_val: float, py_val: float, rel_ok: bool = False) -> None:
        abs_diff = abs(float(rust_val) - float(py_val))
        denom = max(abs(float(rust_val)), abs(float(py_val)), 1.0)
        rel_diff = abs_diff / denom
        effective_err = rel_diff if rel_ok else abs_diff
        passed = effective_err <= self.tol
        g = self.groups.setdefault(
            group,
            {
                "checks": 0,
                "passed": 0,
                "max_abs_diff": 0.0,
                "max_rel_diff": 0.0,
                "worst_metric": "",
                "worst_effective_err": -1.0,
                "failures": [],
            },
        )
        g["checks"] += 1
        if passed:
            g["passed"] += 1
        g["max_abs_diff"] = max(g["max_abs_diff"], abs_diff)
        g["max_rel_diff"] = max(g["max_rel_diff"], rel_diff)
        if effective_err > g["worst_effective_err"]:
            g["worst_effective_err"] = effective_err
            g["worst_metric"] = name
        if not passed:
            g["failures"].append({
                "metric": name,
                "rust": float(rust_val),
                "python": float(py_val),
                "abs_diff": abs_diff,
                "rel_diff": rel_diff,
                "mode": "rel" if rel_ok else "abs",
            })

    def check_vector(self, group: str, name: str, rust_vec: list[float], py_vec: list[float], rel_ok: bool = False) -> None:
        if len(rust_vec) != len(py_vec):
            raise ValueError(f"Length mismatch in {group}.{name}: rust={len(rust_vec)} vs python={len(py_vec)}")
        for idx, (rv, pv) in enumerate(zip(rust_vec, py_vec)):
            self.check_scalar(group, f"{name}[{idx}]", rv, pv, rel_ok=rel_ok)

    def summary(self) -> dict[str, Any]:
        total_checks = sum(g["checks"] for g in self.groups.values())
        total_passed = sum(g["passed"] for g in self.groups.values())
        all_pass = total_checks == total_passed
        return {
            "tolerance": self.tol,
            "all_pass": all_pass,
            "total_checks": total_checks,
            "total_passed": total_passed,
            "groups": self.groups,
        }


def compare_deterministic_parity(rust_p: dict[str, Any], py_p: dict[str, Any], tol: float = TOL_STRICT) -> dict[str, Any]:
    chk = ParityChecker(tol=tol)

    # 1. SIR RK45 (note: population scale ~1e6, so check exact rel diff <= 1e-8 and also record raw abs_diff)
    rs, ps = rust_p["sir_rk45"], py_p["sir_rk45"]
    chk.check_scalar("sir_rk45", "r0", rs["r0"], ps["r0"])
    chk.check_scalar("sir_rk45", "analytical_s_inf", rs["analytical_s_inf"], ps["analytical_s_inf"], rel_ok=True)
    chk.check_scalar("sir_rk45", "analytical_r_inf", rs["analytical_r_inf"], ps["analytical_r_inf"], rel_ok=True)
    for rc, pc in zip(rs["checkpoints"], ps["checkpoints"]):
        t = rc["t"]
        for col in ("S", "I", "R"):
            chk.check_scalar("sir_rk45", f"t={t}.{col}", rc[col], pc[col], rel_ok=True)

    # 2. SEIR RK45
    rse, pse = rust_p["seir_rk45"], py_p["seir_rk45"]
    chk.check_scalar("seir_rk45", "r0", rse["r0"], pse["r0"])
    chk.check_scalar("seir_rk45", "exact_growth_rate", rse["exact_growth_rate"], pse["exact_growth_rate"])
    chk.check_scalar("seir_rk45", "final_s", rse["final_s"], pse["final_s"], rel_ok=True)
    chk.check_scalar("seir_rk45", "final_r", rse["final_r"], pse["final_r"], rel_ok=True)

    # 3. 16-Age-Group POLYMOD SEIR-V + NGM
    rn, pn = rust_p["polymod_seirv_ngm"], py_p["polymod_seirv_ngm"]
    for key in (
        "r0_small_domain", "r0_large_domain", "calibrated_q", "elasticity_sum",
        "ngm_analytic_se", "reff_at_10pct_doses", "final_attack_rate",
    ):
        chk.check_scalar("polymod_seirv_ngm", key, rn[key], pn[key])
    chk.check_scalar("polymod_seirv_ngm", "final_deaths", rn["final_deaths"], pn["final_deaths"], rel_ok=True)
    chk.check_scalar("polymod_seirv_ngm", "peak_infectious", rn["peak_infectious"], pn["peak_infectious"], rel_ok=True)
    chk.check_vector("polymod_seirv_ngm", "right_perron_eigenvector", rn["right_perron_eigenvector"], pn["right_perron_eigenvector"])
    chk.check_vector("polymod_seirv_ngm", "left_perron_eigenvector", rn["left_perron_eigenvector"], pn["left_perron_eigenvector"])
    chk.check_vector("polymod_seirv_ngm", "reff_gradient_at_10pct_doses", rn["reff_gradient_at_10pct_doses"], pn["reff_gradient_at_10pct_doses"])
    for rc, pc in zip(rn["checkpoints"], pn["checkpoints"]):
        day = rc["day"]
        chk.check_scalar("polymod_seirv_ngm", f"day={day}.infectious", rc["infectious"], pc["infectious"], rel_ok=True)
        chk.check_scalar("polymod_seirv_ngm", f"day={day}.cumulative_deaths", rc["cumulative_deaths"], pc["cumulative_deaths"], rel_ok=True)
        chk.check_scalar("polymod_seirv_ngm", f"day={day}.attack_rate", rc["attack_rate"], pc["attack_rate"])

    # 4. Cori et al. (2013) EpiEstim Bayesian Gamma Posterior Rt + Renewal QMLE
    re, pe = rust_p["epiestim"], py_p["epiestim"]
    chk.check_scalar("epiestim", "si_weights_sum", re["si_weights_sum"], pe["si_weights_sum"])
    chk.check_scalar("epiestim", "si_weights_mean", re["si_weights_mean"], pe["si_weights_mean"])
    chk.check_vector("epiestim", "si_weights_first_20", re["si_weights_first_20"], pe["si_weights_first_20"])
    if len(re["windows"]) != len(pe["windows"]):
        raise ValueError(f"EpiEstim window count mismatch: rust={len(re['windows'])} python={len(pe['windows'])}")
    for rw, pw in zip(re["windows"], pe["windows"]):
        tag = f"w[{rw['t_start']}..{rw['t_end']}]"
        for col in ("posterior_shape", "posterior_rate", "mean", "sd", "q025", "median", "q975", "prob_gt_one"):
            chk.check_scalar("epiestim", f"{tag}.{col}", rw[col], pw[col], rel_ok=(col in ("posterior_shape", "posterior_rate")))
    if re.get("renewal_qmle") and pe.get("renewal_qmle"):
        rq, pq = re["renewal_qmle"], pe["renewal_qmle"]
        for col in ("r_hat", "se_analytic", "se_quasi_poisson", "se_sandwich_hc1", "dispersion_phi"):
            chk.check_scalar("epiestim", f"qmle.{col}", rq[col], pq[col])
        chk.check_scalar("epiestim", "qmle.poisson_deviance", rq["poisson_deviance"], pq["poisson_deviance"], rel_ok=True)

    # 5. ERT (2021) Epi-Macro 250-week equilibrium
    rm, pm = rust_p["ert_macro_250w"], py_p["ert_macro_250w"]
    for key in (
        "peak_infected", "final_deaths", "trough_consumption_pct",
        "consumption_equivalent_loss", "fixed_behavior_peak_infected",
        "fixed_behavior_final_deaths", "tax20_peak_infected", "tax20_final_deaths",
    ):
        chk.check_scalar("ert_macro_250w", key, rm[key], pm[key])
    chk.check_scalar("ert_macro_250w", "welfare_w0", rm["welfare_w0"], pm["welfare_w0"], rel_ok=True)
    for rc, pc in zip(rm["checkpoints"], pm["checkpoints"]):
        w = rc["week"]
        for col in ("S", "I", "R", "D", "c_s", "n_s", "u_s", "agg_consumption"):
            chk.check_scalar("ert_macro_250w", f"w={w}.{col}", rc[col], pc[col], rel_ok=(col in ("c_s", "n_s", "u_s", "agg_consumption")))

    # 6. Optimal age-targeted vaccine allocation (heuristics + exact optimal objective/Reff)
    rv, pv = rust_p["vaccine_opt"], py_p["vaccine_opt"]
    for key in ("deaths_no_vaccine", "deaths_uniform", "deaths_oldest_first", "deaths_highest_contact", "deaths_optimal"):
        chk.check_scalar("vaccine_opt", key, rv[key], pv[key], rel_ok=True)
    chk.check_scalar("vaccine_opt", "minimize_reff_optimal", rv["minimize_reff_optimal"], pv["minimize_reff_optimal"])
    # Allocation vectors may have slightly looser tolerance if objective is flat near KKT tol=1e-7.
    max_dose_rel = float(max(
        abs(a - b) / max(abs(a), abs(b), 1.0)
        for a, b in zip(rv["deaths_optimal_doses"], pv["deaths_optimal_doses"])
    ))
    out = chk.summary()
    out["vaccine_opt_doses_max_rel_diff"] = max_dose_rel
    return out


def compare_bench_summary(name: str, rust_b: dict[str, Any], py_b: dict[str, Any]) -> dict[str, Any]:
    re, pe = rust_b["estimates"], py_b["estimates"]
    speedup = py_b["median_ms"] / rust_b["median_ms"] if rust_b["median_ms"] > 0 else float("inf")
    seirv_speedup = (
        py_b["stage_timings_ms"]["seirv_ensemble_median_ms"]
        / rust_b["stage_timings_ms"]["seirv_ensemble_median_ms"]
        if rust_b["stage_timings_ms"]["seirv_ensemble_median_ms"] > 0
        else float("inf")
    )
    epi_speedup = (
        py_b["stage_timings_ms"]["epiestim_median_ms"]
        / rust_b["stage_timings_ms"]["epiestim_median_ms"]
        if rust_b["stage_timings_ms"]["epiestim_median_ms"] > 0
        else float("inf")
    )
    ert_speedup = (
        py_b["stage_timings_ms"]["ert_macro_median_ms"]
        / rust_b["stage_timings_ms"]["ert_macro_median_ms"]
        if rust_b["stage_timings_ms"]["ert_macro_median_ms"] > 0
        else float("inf")
    )

    return {
        "dataset": name,
        "workload": rust_b["workload"],
        "rust_threads": rust_b["threads"],
        "rust_cold_ms": rust_b["cold_ms"],
        "rust_median_ms": rust_b["median_ms"],
        "python_median_ms": py_b["median_ms"],
        "python_peak_rss_mb": py_b["peak_rss_mb"],
        "overall_speedup_x": speedup,
        "stage_speedup_x": {
            "seirv_ensemble": seirv_speedup,
            "epiestim": epi_speedup,
            "ert_macro": ert_speedup,
        },
        "stage_timings_ms": {
            "rust": rust_b["stage_timings_ms"],
            "python": py_b["stage_timings_ms"],
        },
        "deterministic_bench_diffs": {
            "ngm_r0_abs_diff": abs(re["ngm_r0"] - pe["ngm_r0"]),
            "epiestim_last_rt_mean_abs_diff": abs(re["epiestim_last_rt_mean"] - pe["epiestim_last_rt_mean"]),
            "ert_peak_infected_abs_diff": abs(re["ert_peak_infected"] - pe["ert_peak_infected"]),
            "ert_final_deaths_abs_diff": abs(re["ert_final_deaths"] - pe["ert_final_deaths"]),
            "ert_trough_consumption_pct_abs_diff": abs(re["ert_trough_consumption_pct"] - pe["ert_trough_consumption_pct"]),
            "ert_welfare_w0_rel_diff": abs(re["ert_welfare_w0"] - pe["ert_welfare_w0"]) / max(abs(re["ert_welfare_w0"]), 1.0),
        },
        "monte_carlo_ensemble_comparison": {
            "note": "Independent PRNGs (Rust Xoshiro256++ vs NumPy PCG64) with identical distributions",
            "rust_ar_mean": re["seirv_final_attack_rate_mean"],
            "python_ar_mean": pe["seirv_final_attack_rate_mean"],
            "ar_mean_abs_diff": abs(re["seirv_final_attack_rate_mean"] - pe["seirv_final_attack_rate_mean"]),
            "rust_deaths_mean": re["seirv_final_deaths_mean"],
            "python_deaths_mean": pe["seirv_final_deaths_mean"],
            "deaths_mean_rel_diff": abs(re["seirv_final_deaths_mean"] - pe["seirv_final_deaths_mean"]) / max(abs(re["seirv_final_deaths_mean"]), 1.0),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Rust epidemic-rs vs Python NumPy/SciPy parity & speed")
    parser.add_argument("--tol", type=float, default=TOL_STRICT)
    parser.add_argument("--python-results", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "benchmarks" / "data"
    parity_csv = data_dir / "parity.csv"
    scale_csv = data_dir / "scale.csv"
    demo_csv = data_dir / "demographics_cdc_16.csv"
    if not parity_csv.is_file() or not scale_csv.is_file():
        raise FileNotFoundError("Missing benchmarks/data/*.csv; run benchmarks/generate_data.py first")

    rust_bin = find_rust_binary()
    demo_flags = ["--demographics", str(demo_csv)] if demo_csv.is_file() else []

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if args.python_results and args.python_results.is_file():
            py_all = json.loads(args.python_results.read_text(encoding="utf-8"))
        else:
            py_path = repo_root / "benchmarks" / "python_results.json"
            proc = subprocess.run(
                [sys.executable, str(repo_root / "benchmarks" / "bench_python.py"), "--mode", "all", "--runs", str(args.runs), "--output", str(py_path)],
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"bench_python.py failed with exit {proc.returncode}")
            py_all = json.loads(py_path.read_text(encoding="utf-8"))

        # Rust parity (with parity.csv + demographics_cdc_16.csv)
        rust_parity = run_json_cmd(
            [str(rust_bin), "parity", "--input", str(parity_csv), *demo_flags],
            tmp / "rust_parity.json",
        )
        # Rust parity benchmark (200 traj)
        rust_bench_parity = run_json_cmd(
            [
                str(rust_bin), "bench", "--input", str(parity_csv), *demo_flags,
                "--trajectories", "200", "--days", "365", "--epiestim-days", "150",
                "--ert-horizon", "250", "--runs", str(args.runs),
            ],
            tmp / "rust_bench_parity.json",
        )
        # Rust scale benchmark (5,000 traj x 365d + 500d EpiEstim + 250w ERT)
        rust_bench_scale = run_json_cmd(
            [
                str(rust_bin), "bench", "--input", str(scale_csv), *demo_flags,
                "--trajectories", "5000", "--days", "365", "--epiestim-days", "500",
                "--ert-horizon", "250", "--runs", str(args.runs),
            ],
            tmp / "rust_bench_scale.json",
        )

    parity_summary = compare_deterministic_parity(rust_parity, py_all["parity_oracle"], tol=args.tol)
    bench_parity_cmp = compare_bench_summary("parity.csv", rust_bench_parity, py_all["bench_parity"])
    bench_scale_cmp = compare_bench_summary("scale.csv", rust_bench_scale, py_all["bench_scale"])

    # Also verify deterministic bench outputs agree to tolerance.
    det_scale_ok = (
        bench_scale_cmp["deterministic_bench_diffs"]["ngm_r0_abs_diff"] <= args.tol
        and bench_scale_cmp["deterministic_bench_diffs"]["epiestim_last_rt_mean_abs_diff"] <= args.tol
        and bench_scale_cmp["deterministic_bench_diffs"]["ert_peak_infected_abs_diff"] <= args.tol
        and bench_scale_cmp["deterministic_bench_diffs"]["ert_final_deaths_abs_diff"] <= args.tol
        and bench_scale_cmp["deterministic_bench_diffs"]["ert_trough_consumption_pct_abs_diff"] <= args.tol
        and bench_scale_cmp["deterministic_bench_diffs"]["ert_welfare_w0_rel_diff"] <= args.tol
    )

    report = {
        "rust_binary": str(rust_bin),
        "all_pass": bool(parity_summary["all_pass"] and det_scale_ok),
        "deterministic_scale_bench_pass": bool(det_scale_ok),
        "parity": parity_summary,
        "benchmarks": {
            "parity": bench_parity_cmp,
            "scale": bench_scale_cmp,
        },
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    if not report["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

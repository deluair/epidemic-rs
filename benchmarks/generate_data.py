#!/usr/bin/env python3
"""Deterministic benchmark & parity data generator for epidemic-rs.

Reads real empirical US census-tract datasets from $REAL_DATA_DIR:
  - cdc_usaleep_real.csv (CDC NCHS USALEEP 2010-2015 tract life expectancy)
  - cdc_places_acs_real.csv (CDC PLACES / ACS 2017-2021 tract AGE65 & CROWD shares)

Deterministically (fixed seed = 42) writes into benchmarks/data/:
  1. demographics_cdc_16.csv  16-age-group (0-4..75+) demographic profile anchored
                              to the real CDC USALEEP + PLACES/ACS moments.
                              Matches epidemic_core::io::AgeDemographics schema 100%.
  2. parity.csv               150-day multi-wave daily incidence series (date,cases)
                              simulated from the CDC-anchored 16-age-group POLYMOD
                              SEIR-V model with seasonal forcing & waning immunity.
                              Matches epidemic_core::io::IncidenceSeries schema 100%.
  3. scale.csv                500-day multi-wave daily incidence series (date,cases)
                              for full benchmark scale (5,000 SEIR-V trajectories x 365d
                              + 500d EpiEstim + 250w ERT Epi-Macro).
"""

from __future__ import annotations

import csv
import datetime as dt
import os
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

SEED = 42
TOTAL_POPULATION = 1_000_000.0
TARGET_R0 = 2.5

AGE_LABELS_16 = [
    "0-4", "5-9", "10-14", "15-19", "20-24", "25-29", "30-34", "35-39",
    "40-44", "45-49", "50-54", "55-59", "60-64", "65-69", "70-74", "75+",
]

# US Census ACS 5-year 16-bracket shape (under-65 sum = 0.8284, 65+ sum = 0.1716).
BASE_SHARES_16 = np.array([
    0.0568, 0.0604, 0.0631, 0.0642, 0.0655, 0.0682, 0.0695, 0.0668,
    0.0628, 0.0604, 0.0627, 0.0642, 0.0638, 0.0558, 0.0462, 0.0696,
], dtype=np.float64)

# Respiratory-pathogen IFR age gradient (O'Driscoll et al. / CDC).
BASE_IFR_16 = np.array([
    0.00003, 0.00002, 0.00002, 0.00004, 0.00008, 0.00015, 0.00030, 0.00055,
    0.0010, 0.0018, 0.0035, 0.0065, 0.0125, 0.0240, 0.0480, 0.1150,
], dtype=np.float64)

# Remaining life expectancy (years) per 5-year bracket (CDC NCHS baseline).
BASE_LE_16 = np.array([
    76.5, 71.7, 66.8, 61.9, 57.1, 52.3, 47.6, 42.9,
    38.3, 33.7, 29.2, 24.9, 20.8, 16.9, 13.3, 8.2,
], dtype=np.float64)

# Canonical 16-age-group POLYMOD baseline all-contacts matrix (Mossong et al. 2008; Prem et al. 2017).
POLYMOD_RAW_16 = np.array([
    [2.35, 1.05, 0.45, 0.28, 0.42, 0.92, 1.38, 1.15, 0.72, 0.45, 0.36, 0.32, 0.28, 0.21, 0.14, 0.10],
    [0.95, 5.10, 1.42, 0.42, 0.34, 0.56, 1.18, 1.48, 1.12, 0.62, 0.38, 0.31, 0.26, 0.20, 0.14, 0.09],
    [0.38, 1.35, 6.85, 1.55, 0.48, 0.41, 0.68, 1.16, 1.36, 0.95, 0.52, 0.34, 0.25, 0.18, 0.12, 0.08],
    [0.24, 0.39, 1.48, 7.20, 1.82, 0.78, 0.66, 0.85, 1.18, 1.15, 0.74, 0.42, 0.26, 0.17, 0.11, 0.07],
    [0.38, 0.32, 0.46, 1.75, 4.10, 1.85, 1.15, 0.94, 0.96, 1.05, 0.92, 0.58, 0.32, 0.19, 0.12, 0.08],
    [0.84, 0.52, 0.39, 0.75, 1.82, 3.25, 1.78, 1.24, 1.05, 0.96, 0.88, 0.65, 0.38, 0.22, 0.13, 0.09],
    [1.26, 1.10, 0.65, 0.64, 1.14, 1.76, 2.95, 1.72, 1.28, 1.04, 0.84, 0.64, 0.44, 0.28, 0.16, 0.10],
    [1.04, 1.38, 1.12, 0.82, 0.92, 1.22, 1.70, 2.82, 1.68, 1.22, 0.92, 0.66, 0.46, 0.32, 0.19, 0.12],
    [0.65, 1.05, 1.30, 1.14, 0.95, 1.04, 1.26, 1.66, 2.65, 1.58, 1.12, 0.78, 0.48, 0.34, 0.22, 0.15],
    [0.41, 0.58, 0.92, 1.12, 1.04, 0.95, 1.02, 1.20, 1.56, 2.42, 1.48, 0.98, 0.58, 0.36, 0.24, 0.18],
    [0.33, 0.36, 0.50, 0.72, 0.91, 0.87, 0.83, 0.91, 1.10, 1.46, 2.25, 1.35, 0.78, 0.45, 0.28, 0.21],
    [0.30, 0.29, 0.33, 0.41, 0.57, 0.64, 0.63, 0.65, 0.77, 0.97, 1.34, 1.98, 1.12, 0.62, 0.35, 0.25],
    [0.26, 0.25, 0.24, 0.26, 0.32, 0.38, 0.44, 0.46, 0.48, 0.58, 0.78, 1.12, 1.75, 0.95, 0.52, 0.34],
    [0.20, 0.19, 0.18, 0.17, 0.19, 0.22, 0.28, 0.32, 0.34, 0.36, 0.45, 0.62, 0.95, 1.52, 0.84, 0.48],
    [0.14, 0.14, 0.12, 0.11, 0.12, 0.13, 0.16, 0.19, 0.22, 0.24, 0.28, 0.35, 0.52, 0.84, 1.28, 0.72],
    [0.10, 0.09, 0.08, 0.07, 0.08, 0.09, 0.10, 0.12, 0.15, 0.18, 0.21, 0.25, 0.34, 0.48, 0.72, 1.35],
], dtype=np.float64)


def load_real_cdc_anchors(real_data_dir: Path) -> dict[str, float]:
    """Stream real CDC USALEEP & CDC PLACES/ACS CSVs for demographic anchoring."""
    usaleep_path = real_data_dir / "cdc_usaleep_real.csv"
    places_path = real_data_dir / "cdc_places_acs_real.csv"
    if not usaleep_path.is_file():
        raise FileNotFoundError(f"Missing real CDC USALEEP file: {usaleep_path}")
    if not places_path.is_file():
        raise FileNotFoundError(f"Missing real CDC PLACES/ACS file: {places_path}")

    le_vals: list[float] = []
    with usaleep_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw = (row.get("le_birth_yr") or "").strip()
            if not raw:
                continue
            try:
                val = float(raw)
            except ValueError:
                continue
            if np.isfinite(val) and val > 0.0:
                le_vals.append(val)
    if len(le_vals) < 2:
        raise ValueError("USALEEP CSV contained fewer than 2 valid le_birth_yr rows")
    le_arr = np.asarray(le_vals, dtype=np.float64)

    age65_count = 0
    age65_num = 0.0
    age65_den = 0.0
    crowd_count = 0
    crowd_num = 0.0
    crowd_den = 0.0
    with places_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            mid = (row.get("measure_id") or "").strip()
            if mid not in ("AGE65", "CROWD"):
                continue
            try:
                dv = float((row.get("data_value") or "").strip())
                pop = float((row.get("total_population") or "").strip())
            except ValueError:
                continue
            if not (np.isfinite(dv) and np.isfinite(pop) and dv >= 0.0 and pop > 0.0):
                continue
            if mid == "AGE65":
                age65_count += 1
                age65_num += (dv / 100.0) * pop
                age65_den += pop
            else:
                crowd_count += 1
                crowd_num += dv * pop
                crowd_den += pop

    if age65_count == 0 or age65_den <= 0.0:
        raise ValueError("CDC PLACES CSV contained no valid AGE65 rows")

    return {
        "usaleep_tract_count": float(le_arr.size),
        "mean_life_expectancy_birth": float(le_arr.mean()),
        "sd_life_expectancy_birth": float(le_arr.std(ddof=1)),
        "places_age65_tract_count": float(age65_count),
        "pop_weighted_age65_share": float(np.clip(age65_num / age65_den, 0.01, 0.99)),
        "places_crowd_tract_count": float(crowd_count),
        "pop_weighted_crowding_pct": float(crowd_num / crowd_den) if crowd_den > 0.0 else 0.0,
    }


def build_cdc_anchored_demographics(anchors: dict[str, float]) -> dict[str, np.ndarray]:
    """Match epidemic_core::io::anchor_16_age_demographics exactly."""
    base_under65 = float(BASE_SHARES_16[:13].sum())
    base_65plus = float(BASE_SHARES_16[13:].sum())
    target_65 = float(np.clip(anchors["pop_weighted_age65_share"], 0.02, 0.60))
    target_u65 = 1.0 - target_65
    le_scale = max((anchors["mean_life_expectancy_birth"] - 2.25) / BASE_LE_16[0], 0.5)

    shares = np.empty(16, dtype=np.float64)
    shares[:13] = BASE_SHARES_16[:13] * (target_u65 / base_under65)
    shares[13:] = BASE_SHARES_16[13:] * (target_65 / base_65plus)

    return {
        "population": shares * TOTAL_POPULATION,
        "susceptibility": np.ones(16, dtype=np.float64),
        "ifr": BASE_IFR_16.copy(),
        "remaining_life_expectancy": BASE_LE_16 * le_scale,
    }


def reciprocity_adjust(raw_c: np.ndarray, pop: np.ndarray) -> np.ndarray:
    return (pop[:, None] * raw_c + pop[None, :] * raw_c.T) / (2.0 * pop[:, None])


def calibrate_q(
    pop: np.ndarray,
    contact: np.ndarray,
    susc: np.ndarray,
    gamma: np.ndarray,
    target_r0: float,
) -> float:
    k_unit = (pop[:, None] * susc[:, None] * contact) / (pop[None, :] * gamma[None, :])
    rho_unit = float(np.max(np.abs(np.linalg.eigvals(k_unit))))
    return target_r0 / rho_unit


def simulate_multiwave_incidence(
    demo: dict[str, np.ndarray],
    days: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate a realistic multi-wave 16-age-group SEIR-V incidence curve (date,cases).

    Uses mild seasonal forcing + piecewise NPI waves + waning recovered immunity so
    daily case counts remain strictly positive and R_t moves realistically across all days.
    """
    pop = demo["population"]
    susc = demo["susceptibility"]
    ifr = demo["ifr"]
    n = pop.size
    c_mat = reciprocity_adjust(POLYMOD_RAW_16, pop)
    sigma = np.full(n, 1.0 / 5.0, dtype=np.float64)
    gamma = np.full(n, 1.0 / 7.0, dtype=np.float64)
    q_base = calibrate_q(pop, c_mat, susc, gamma, TARGET_R0)
    ve_s, ve_i, ve_d = 0.80, 0.50, 0.90
    omega_v = 1.0 / 240.0
    omega_r = 1.0 / 160.0

    def transmissibility_mult(t: float) -> float:
        # Smooth multi-wave modulation capturing NPIs, seasonal winter surge, and reopening.
        seasonal = 1.0 + 0.18 * np.cos(2.0 * np.pi * (t - 20.0) / 365.0)
        npi = (
            1.0
            - 0.42 * (1.0 / (1.0 + np.exp(-0.22 * (t - 28.0))))
            + 0.28 * (1.0 / (1.0 + np.exp(-0.18 * (t - 95.0))))
            - 0.22 * (1.0 / (1.0 + np.exp(-0.20 * (t - 185.0))))
            + 0.34 * (1.0 / (1.0 + np.exp(-0.18 * (t - 265.0))))
            - 0.18 * (1.0 / (1.0 + np.exp(-0.15 * (t - 355.0))))
            + 0.14 * (1.0 / (1.0 + np.exp(-0.15 * (t - 425.0))))
        )
        return float(max(0.45, seasonal * npi))

    def vacc_rate(t: float) -> float:
        return 0.0020 if 120.0 <= t < 360.0 else 0.0

    y0 = np.zeros((n, 8), dtype=np.float64)
    i0 = pop * 2.5e-4
    y0[:, 0] = pop - i0
    y0[:, 4] = i0

    def rhs(t: float, y_flat: np.ndarray) -> np.ndarray:
        yb = y_flat.reshape(n, 8)
        s, v, e, ev, i, iv, r, _d = yb.T
        eff_i = (i + (1.0 - ve_i) * iv) / pop
        lam = (q_base * transmissibility_mult(t)) * susc * (c_mat @ eff_i)
        phi = vacc_rate(t)
        inf_s = lam * s
        inf_v = (1.0 - ve_s) * lam * v
        vacc = phi * s
        wane_v = omega_v * v
        wane_r = omega_r * r
        prog_e = sigma * e
        prog_ev = sigma * ev
        rem_i = gamma * i
        rem_iv = gamma * iv
        ifr_v = (1.0 - ve_d) * ifr
        out = np.empty_like(yb)
        out[:, 0] = -inf_s - vacc + wane_v + wane_r
        out[:, 1] = vacc - inf_v - wane_v
        out[:, 2] = inf_s - prog_e
        out[:, 3] = inf_v - prog_ev
        out[:, 4] = prog_e - rem_i
        out[:, 5] = prog_ev - rem_iv
        out[:, 6] = (1.0 - ifr) * rem_i + (1.0 - ifr_v) * rem_iv - wane_r
        out[:, 7] = ifr * rem_i + ifr_v * rem_iv
        return out.ravel()

    t_eval = np.arange(days, dtype=np.float64)
    sol = solve_ivp(
        rhs,
        (0.0, float(days - 1)),
        y0.ravel(),
        method="RK45",
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-12,
    )
    if not sol.success:
        raise RuntimeError(f"ODE generation failed: {sol.message}")

    expected = np.empty(days, dtype=np.float64)
    for k in range(days):
        yb = sol.y[:, k].reshape(n, 8)
        s, v, _e, _ev, i, iv, _r, _d = yb.T
        eff_i = (i + (1.0 - ve_i) * iv) / pop
        lam = (q_base * transmissibility_mult(float(k))) * susc * (c_mat @ eff_i)
        expected[k] = float(np.sum(lam * (s + (1.0 - ve_s) * v)))

    # Deterministic Poisson observation counts (strictly non-negative integers).
    observed = rng.poisson(np.maximum(expected, 1.0)).astype(np.int64)
    return np.maximum(observed, 1)


def write_demographics_csv(path: Path, demo: dict[str, np.ndarray]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "age_group", "population", "susceptibility", "ifr", "remaining_life_expectancy"
        ])
        for a, label in enumerate(AGE_LABELS_16):
            writer.writerow([
                label,
                f"{demo['population'][a]:.6f}",
                f"{demo['susceptibility'][a]:.6f}",
                f"{demo['ifr'][a]:.8f}",
                f"{demo['remaining_life_expectancy'][a]:.6f}",
            ])


def write_incidence_csv(path: Path, cases: np.ndarray, start_date: dt.date) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "cases"])
        for day, count in enumerate(cases):
            writer.writerow([(start_date + dt.timedelta(days=day)).isoformat(), int(count)])


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "benchmarks" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    real_data_env = os.environ.get("REAL_DATA_DIR")
    if not real_data_env:
        raise OSError("REAL_DATA_DIR environment variable is not set")
    real_data_dir = Path(real_data_env)

    anchors = load_real_cdc_anchors(real_data_dir)
    demo = build_cdc_anchored_demographics(anchors)

    # Fixed seed = 42 for deterministic dataset generation.
    rng = np.random.default_rng(SEED)
    cases_scale = simulate_multiwave_incidence(demo, days=500, rng=rng)
    cases_parity = cases_scale[:150].copy()

    start_date = dt.date(2020, 3, 1)
    demo_path = out_dir / "demographics_cdc_16.csv"
    parity_path = out_dir / "parity.csv"
    scale_path = out_dir / "scale.csv"

    write_demographics_csv(demo_path, demo)
    write_incidence_csv(parity_path, cases_parity, start_date)
    write_incidence_csv(scale_path, cases_scale, start_date)

    print(f"Seed: {SEED}")
    print(
        f"Real CDC anchors: USALEEP n={int(anchors['usaleep_tract_count'])} "
        f"(mean e0={anchors['mean_life_expectancy_birth']:.6f} yr, "
        f"sd={anchors['sd_life_expectancy_birth']:.6f} yr); "
        f"PLACES AGE65 n={int(anchors['places_age65_tract_count'])} "
        f"(pop-wtd 65+ share={anchors['pop_weighted_age65_share']:.8f}); "
        f"CROWD n={int(anchors['places_crowd_tract_count'])} "
        f"(pop-wtd={anchors['pop_weighted_crowding_pct']:.6f}%)"
    )
    print(f"Wrote {demo_path} (16 age groups, {demo_path.stat().st_size} bytes)")
    print(
        f"Wrote {parity_path} ({len(cases_parity)} days, "
        f"cases min={cases_parity.min()} max={cases_parity.max()}, "
        f"{parity_path.stat().st_size} bytes)"
    )
    print(
        f"Wrote {scale_path} ({len(cases_scale)} days, "
        f"cases min={cases_scale.min()} max={cases_scale.max()}, "
        f"{scale_path.stat().st_size} bytes)"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Independent vectorized NumPy/SciPy reference oracle & benchmark for epidemic-rs.

Implements from first principles (matching docs/MATH_SPEC.md):
  1. Dormand-Prince RK45 adaptive ODE solver (scipy.integrate.solve_ivp, method="RK45")
     for SIR, SEIR, and 16-age-group POLYMOD SEIR-V models (plus chunked batched
     vectorized 5,000-trajectory uncertainty ensembles).
  2. Exact Next-Generation Matrix (NGM) spectral radius (16x16 small-domain and
     64x64 large-domain F V^{-1}), Perron eigenvectors, Caswell elasticities,
     delta-method analytic SE, and post-vaccination R_eff gradient.
  3. Cori et al. (2013, EpiEstim) exact discrete shifted-Gamma serial interval,
     vectorized renewal infectiousness convolution, conjugate Gamma posterior R_t
     mean/SD/quantiles/P(R_t > 1), and Poisson QMLE with HC1 sandwich SE.
  4. Eichenbaum-Rebelo-Trabandt (2021, RFS) Epi-Macro weekly equilibrium via
     forward-backward shooting with Type-II Anderson acceleration (laissez-faire,
     fixed behavior, and 20% containment consumption tax).
  5. Optimal age-targeted vaccine allocation via exact continuous backward adjoint
     ODE (using solve_ivp dense output) + O(A log A) capped-simplex projection +
     multi-start Barzilai-Borwein spectral projected gradient descent.

Supports:
  - --mode all (default): runs full parity suite on parity.csv AND timing benchmarks
    on both parity.csv (200 traj) and scale.csv (5,000 traj x 365d + 500d EpiEstim
    + 250w ERT, median of 3 runs), writing benchmarks/python_results.json.
  - --mode parity --parity-input <csv> [--demographics <csv>] --output <json>
  - --mode bench --input <csv> [--demographics <csv>] --trajectories N --runs K --output <json>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.stats import gamma as sp_gamma

# Default US Census ACS 16-age-group population shares (summing to 1.0).
US_AGE_SHARES_16 = np.array([
    0.0568, 0.0604, 0.0631, 0.0642, 0.0655, 0.0682, 0.0695, 0.0668,
    0.0628, 0.0604, 0.0627, 0.0642, 0.0638, 0.0558, 0.0462, 0.0696,
], dtype=np.float64)

DEFAULT_IFR_16 = np.array([
    0.00003, 0.00002, 0.00002, 0.00004, 0.00008, 0.00015, 0.00030, 0.00055,
    0.0010, 0.0018, 0.0035, 0.0065, 0.0125, 0.0240, 0.0480, 0.1150,
], dtype=np.float64)

DEFAULT_LE_16 = np.array([
    76.5, 71.7, 66.8, 61.9, 57.1, 52.3, 47.6, 42.9,
    38.3, 33.7, 29.2, 24.9, 20.8, 16.9, 13.3, 8.2,
], dtype=np.float64)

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


def peak_rss_mb() -> float:
    """Return process peak RSS in MiB (platform-aware ru_maxrss units)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def load_incidence_csv(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header in {path}")
        case_col = None
        for cand in ("cases", "incidence", "new_cases", "daily_cases", "I", "count"):
            for fn in reader.fieldnames:
                if fn.lower() == cand.lower():
                    case_col = fn
                    break
            if case_col is not None:
                break
        if case_col is None:
            case_col = reader.fieldnames[1] if len(reader.fieldnames) >= 2 else reader.fieldnames[0]
        vals = [float(row[case_col]) for row in reader]
    return np.asarray(vals, dtype=np.float64)


def load_demographics_csv(path: Path | None, total_pop: float = 1_000_000.0) -> dict[str, np.ndarray]:
    if path is None:
        return {
            "population": US_AGE_SHARES_16 * total_pop,
            "susceptibility": np.ones(16, dtype=np.float64),
            "ifr": DEFAULT_IFR_16.copy(),
            "life_exp": DEFAULT_LE_16.copy(),
        }
    pops, suscs, ifrs, les = [], [], [], []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pops.append(float(row["population"]))
            suscs.append(float(row.get("susceptibility", 1.0)))
            ifrs.append(float(row["ifr"]))
            les.append(float(row.get("remaining_life_expectancy", 0.0)))
    return {
        "population": np.asarray(pops, dtype=np.float64),
        "susceptibility": np.asarray(suscs, dtype=np.float64),
        "ifr": np.asarray(ifrs, dtype=np.float64),
        "life_exp": np.asarray(les, dtype=np.float64),
    }


def load_auto_input(path: Path | None, total_pop: float = 1_000_000.0) -> tuple[str, np.ndarray | None, dict[str, np.ndarray]]:
    """Mirror epidemic CLI auto-detection for incidence_series vs age_demographics."""
    if path is None:
        return "canonical_built_in", None, load_demographics_csv(None, total_pop)
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        headers = [h.strip().lower() for h in next(reader)]
    if "age_group" in headers and "population" in headers and "ifr" in headers:
        return "age_demographics", None, load_demographics_csv(path, total_pop)
    return "incidence_series", load_incidence_csv(path), load_demographics_csv(None, total_pop)


# ---------------------------------------------------------------------------
# 1. Compartmental Models & Dormand-Prince RK45
# ---------------------------------------------------------------------------

def reciprocity_adjust(raw_c: np.ndarray, pop: np.ndarray) -> np.ndarray:
    return (pop[:, None] * raw_c + pop[None, :] * raw_c.T) / (2.0 * pop[:, None])


def build_seirv_params(
    demo: dict[str, np.ndarray],
    target_r0: float = 2.5,
    sigma_val: float = 1.0 / 5.0,
    gamma_val: float = 1.0 / 7.0,
    ve_s: float = 0.80,
    ve_i: float = 0.50,
    ve_d: float = 0.90,
    init_inf_frac: float = 1e-4,
) -> tuple[dict[str, Any], np.ndarray]:
    pop = demo["population"]
    susc = demo["susceptibility"]
    ifr = demo["ifr"]
    n = pop.size
    c_mat = reciprocity_adjust(POLYMOD_RAW_16, pop)
    sigma = np.full(n, sigma_val, dtype=np.float64)
    gamma = np.full(n, gamma_val, dtype=np.float64)
    k_unit = (pop[:, None] * susc[:, None] * c_mat) / (pop[None, :] * gamma[None, :])
    rho_unit = float(np.max(np.abs(np.linalg.eigvals(k_unit))))
    q = target_r0 / rho_unit

    y0 = np.zeros((n, 8), dtype=np.float64)
    i0 = pop * init_inf_frac
    y0[:, 0] = pop - i0
    y0[:, 4] = i0

    params = {
        "n": n,
        "population": pop,
        "contact_matrix": c_mat,
        "q": q,
        "susceptibility": susc,
        "sigma": sigma,
        "gamma": gamma,
        "ifr": ifr,
        "ve_s": ve_s,
        "ve_i": ve_i,
        "ve_d": ve_d,
        "life_exp": demo["life_exp"],
    }
    return params, y0.ravel()


def run_sir_rk45() -> dict[str, Any]:
    beta, gamma, pop = 0.35, 0.14, 1_000_000.0
    r0 = beta / gamma
    y0 = np.array([999_900.0, 100.0, 0.0], dtype=np.float64)
    t_eval = np.array([0.0, 10.0, 20.0, 30.0, 60.0, 90.0, 180.0], dtype=np.float64)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        s, i, _r = y
        inf = beta * s * i / pop
        rec = gamma * i
        return np.array([-inf, inf - rec, rec], dtype=np.float64)

    sol = solve_ivp(rhs, (0.0, 180.0), y0, method="RK45", t_eval=t_eval, rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(f"SIR solve_ivp failed: {sol.message}")

    k = r0 / pop
    active0 = y0[0] + y0[1]
    s_inf = float(brentq(lambda s: s - y0[0] * math.exp(-k * (active0 - s)), 1e-12, y0[0], xtol=1e-14, rtol=1e-14))
    r_inf = pop - s_inf

    checkpoints = [
        {"t": float(t_eval[j]), "S": float(sol.y[0, j]), "I": float(sol.y[1, j]), "R": float(sol.y[2, j])}
        for j in range(t_eval.size)
    ]
    return {
        "r0": r0,
        "analytical_s_inf": s_inf,
        "analytical_r_inf": r_inf,
        "n_fev": int(sol.nfev),
        "checkpoints": checkpoints,
    }


def run_seir_rk45() -> dict[str, Any]:
    beta, sigma, gamma, pop = 0.42, 0.20, 0.14, 1_000_000.0
    r0 = beta / gamma
    growth_rate = 0.5 * (-(sigma + gamma) + math.sqrt((sigma - gamma) ** 2 + 4.0 * sigma * gamma * r0))
    y0 = np.array([999_900.0, 50.0, 50.0, 0.0], dtype=np.float64)
    t_eval = np.array([0.0, 10.0, 20.0, 30.0, 60.0, 90.0, 180.0], dtype=np.float64)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        s, e, i, _r = y
        inf = beta * s * i / pop
        prog = sigma * e
        rec = gamma * i
        return np.array([-inf, inf - prog, prog - rec, rec], dtype=np.float64)

    sol = solve_ivp(rhs, (0.0, 180.0), y0, method="RK45", t_eval=t_eval, rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(f"SEIR solve_ivp failed: {sol.message}")

    return {
        "r0": r0,
        "exact_growth_rate": growth_rate,
        "final_s": float(sol.y[0, -1]),
        "final_r": float(sol.y[3, -1]),
        "n_fev": int(sol.nfev),
    }


# ---------------------------------------------------------------------------
# 2. Exact NGM, Perron Eigenvectors, Caswell Sensitivities & SEIR-V ODE
# ---------------------------------------------------------------------------

def ngm_small_domain(
    params: dict[str, Any],
    susceptible: np.ndarray,
    vaccinated: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    eff_v = (1.0 - params["ve_s"]) * (1.0 - params["ve_i"])
    eff_s = susceptible + eff_v * vaccinated
    k_s = (
        (eff_s * params["q"] * params["susceptibility"])[:, None]
        * params["contact_matrix"]
        / (params["population"] * params["gamma"])[None, :]
    )
    vals_r, vecs_r = np.linalg.eig(k_s)
    idx_r = int(np.argmax(np.abs(vals_r)))
    v = np.real(vecs_r[:, idx_r]).astype(np.float64)
    if np.sum(v) < 0.0:
        v = -v
    v /= np.sum(np.abs(v))

    vals_l, vecs_l = np.linalg.eig(k_s.T)
    idx_l = int(np.argmax(np.abs(vals_l)))
    w = np.real(vecs_l[:, idx_l]).astype(np.float64)
    dot_wv = float(np.dot(w, v))
    if dot_wv < 0.0:
        w = -w
        dot_wv = -dot_wv
    w /= dot_wv

    rho_rayleigh = float(w @ (k_s @ v))
    elas = (k_s / rho_rayleigh) * np.outer(w, v)
    return rho_rayleigh, k_s, v, w, elas


def ngm_large_domain_r0(params: dict[str, Any]) -> float:
    n = params["n"]
    dim = 4 * n
    f_mat = np.zeros((dim, dim), dtype=np.float64)
    v_mat = np.zeros((dim, dim), dtype=np.float64)
    s_a = params["population"]
    one_m_vei = 1.0 - params["ve_i"]
    m_mat = (params["q"] * params["susceptibility"])[:, None] * params["contact_matrix"] / params["population"][None, :]
    f_mat[0:n, 2 * n:3 * n] = s_a[:, None] * m_mat
    f_mat[0:n, 3 * n:4 * n] = one_m_vei * (s_a[:, None] * m_mat)
    idx = np.arange(n)
    v_mat[idx, idx] = params["sigma"]
    v_mat[n + idx, n + idx] = params["sigma"]
    v_mat[2 * n + idx, idx] = -params["sigma"]
    v_mat[2 * n + idx, 2 * n + idx] = params["gamma"]
    v_mat[3 * n + idx, n + idx] = -params["sigma"]
    v_mat[3 * n + idx, 3 * n + idx] = params["gamma"]
    k_l = np.linalg.solve(v_mat.T, f_mat.T).T
    return float(np.max(np.abs(np.linalg.eigvals(k_l))))


def reff_and_gradient(
    params: dict[str, Any],
    s_base: np.ndarray,
    v_base: np.ndarray,
    doses: np.ndarray,
) -> tuple[float, np.ndarray]:
    s_eff = np.maximum(s_base - doses, 0.0)
    v_eff = np.maximum(v_base + doses, 0.0)
    rho, _k_s, v_eig, w_eig, _elas = ngm_small_domain(params, s_eff, v_eff)
    ve_comb = 1.0 - (1.0 - params["ve_s"]) * (1.0 - params["ve_i"])
    scaled_v = v_eig / (params["population"] * params["gamma"])
    row_sum = params["q"] * params["susceptibility"] * (params["contact_matrix"] @ scaled_v)
    grad = -ve_comb * w_eig * row_sum
    return rho, grad


def seirv_single_rhs_factory(params: dict[str, Any]):
    n = params["n"]
    pop = params["population"]
    c_mat = params["contact_matrix"]
    q_susc = params["q"] * params["susceptibility"]
    sigma = params["sigma"]
    gamma = params["gamma"]
    ifr = params["ifr"]
    one_m_ves = 1.0 - params["ve_s"]
    one_m_vei = 1.0 - params["ve_i"]
    ifr_v = (1.0 - params["ve_d"]) * ifr

    def rhs(_t: float, y_flat: np.ndarray) -> np.ndarray:
        yb = y_flat.reshape(n, 8)
        s = yb[:, 0]
        v = yb[:, 1]
        e = yb[:, 2]
        ev = yb[:, 3]
        i = yb[:, 4]
        iv = yb[:, 5]
        eff_i = (i + one_m_vei * iv) / pop
        lam = q_susc * (c_mat @ eff_i)
        inf_s = lam * s
        inf_v = one_m_ves * lam * v
        prog_e = sigma * e
        prog_ev = sigma * ev
        rem_i = gamma * i
        rem_iv = gamma * iv
        out = np.empty_like(yb)
        out[:, 0] = -inf_s
        out[:, 1] = -inf_v
        out[:, 2] = inf_s - prog_e
        out[:, 3] = inf_v - prog_ev
        out[:, 4] = prog_e - rem_i
        out[:, 5] = prog_ev - rem_iv
        out[:, 6] = (1.0 - ifr) * rem_i + (1.0 - ifr_v) * rem_iv
        out[:, 7] = ifr * rem_i + ifr_v * rem_iv
        return out.ravel()

    return rhs


def run_seirv_single(params: dict[str, Any], y0: np.ndarray, days: int) -> tuple[dict[str, Any], np.ndarray]:
    n = params["n"]
    pop = params["population"]
    total_pop = float(np.sum(pop))
    rhs = seirv_single_rhs_factory(params)
    t_eval = np.arange(days + 1, dtype=np.float64)
    sol = solve_ivp(rhs, (0.0, float(days)), y0, method="RK45", t_eval=t_eval, rtol=1e-9, atol=1e-11)
    if not sol.success:
        raise RuntimeError(f"SEIR-V single trajectory failed: {sol.message}")

    ys = sol.y.T.reshape(days + 1, n, 8)
    mass = ys.sum(axis=2)
    max_drift = float(np.max(np.abs(mass - pop[None, :]) / pop[None, :]))

    inf_series = (ys[:, :, 4] + ys[:, :, 5]).sum(axis=1)
    deaths_series = ys[:, :, 7].sum(axis=1)
    uninf_series = (ys[:, :, 0] + ys[:, :, 1]).sum(axis=1)
    ar_series = np.clip((total_pop - uninf_series) / total_pop, 0.0, 1.0)

    cp_days = [0, 30, 60, 90, 180, days]
    checkpoints = [
        {
            "day": int(d),
            "infectious": float(inf_series[d]),
            "cumulative_deaths": float(deaths_series[d]),
            "attack_rate": float(ar_series[d]),
        }
        for d in cp_days
    ]

    # Daily instantaneous incidence for anchored EpiEstim if needed.
    one_m_ves = 1.0 - params["ve_s"]
    one_m_vei = 1.0 - params["ve_i"]
    eff_i = (ys[:days, :, 4] + one_m_vei * ys[:days, :, 5]) / pop[None, :]
    lam = (params["q"] * params["susceptibility"])[None, :] * (eff_i @ params["contact_matrix"].T)
    inc = np.maximum(np.sum(lam * (ys[:days, :, 0] + one_m_ves * ys[:days, :, 1]), axis=1), 0.0)

    summary = {
        "final_attack_rate": float(ar_series[-1]),
        "final_deaths": float(deaths_series[-1]),
        "peak_infectious": float(np.max(inf_series)),
        "max_conservation_drift": max_drift,
        "n_fev": int(sol.nfev),
        "checkpoints": checkpoints,
    }
    return summary, inc


def batched_reff_power_iter(
    c_col_scaled: np.ndarray,
    row_scale: np.ndarray,
    pop: np.ndarray,
    gamma: np.ndarray,
    c_mat: np.ndarray,
) -> np.ndarray:
    """Vectorized warm-started Perron spectral radius across (B, nt, n) with eigvals fallback."""
    b_size, nt, n = row_scale.shape
    v = np.full((b_size, n), 1.0 / n, dtype=np.float64)
    reff = np.empty((b_size, nt), dtype=np.float64)
    ct = c_col_scaled.transpose(0, 2, 1)  # (B, n, n)

    for k in range(nt):
        rs = row_scale[:, k, :]  # (B, n)
        converged = np.zeros(b_size, dtype=bool)
        rho = np.zeros(b_size, dtype=np.float64)
        for _ in range(48):
            active = ~converged
            if not np.any(active):
                break
            va = v[active]
            wa = rs[active] * np.einsum("bi,bij->bj", va, ct[active])
            norm1 = np.sum(np.abs(wa), axis=1)
            zero_mask = norm1 == 0.0
            safe_norm = np.where(zero_mask, 1.0, norm1)
            max_res = np.max(np.abs(wa - safe_norm[:, None] * va), axis=1)
            ok = zero_mask | (max_res <= 1e-11 * np.maximum(safe_norm, 1.0))
            active_idx = np.flatnonzero(active)
            rho[active_idx] = np.where(zero_mask, 0.0, norm1)
            v[active_idx] = np.where(zero_mask[:, None], va, wa / safe_norm[:, None])
            converged[active_idx[ok]] = True
        if not np.all(converged):
            for bi in np.flatnonzero(~converged):
                k_s = rs[bi, :, None] * c_col_scaled[bi]
                rho[bi] = float(np.max(np.abs(np.linalg.eigvals(k_s))))
        reff[:, k] = rho
    return reff


def run_seirv_ensemble_chunked(
    params: dict[str, Any],
    y0_single: np.ndarray,
    days: int,
    trajectories: int,
    seed: int = 2026,
    batch_size: int = 250,
) -> dict[str, Any]:
    """Fair vectorized NumPy + SciPy solve_ivp(RK45) ensemble across M trajectories."""
    rng = np.random.default_rng(seed)
    n = params["n"]
    pop = params["population"]
    total_pop = float(np.sum(pop))
    c_mat = params["contact_matrix"]
    susc = params["susceptibility"]
    q_base = params["q"]
    sigma_base = params["sigma"]
    gamma_base = params["gamma"]
    ifr_base = params["ifr"]
    ve_s_base = params["ve_s"]
    one_m_vei = 1.0 - params["ve_i"]
    one_m_ved = 1.0 - params["ve_d"]
    nt = days + 1
    t_eval = np.arange(nt, dtype=np.float64)

    # Match Rust UncertaintySpec defaults (log_normal(mu=0.0, sd)).
    q_all = q_base * rng.lognormal(0.0, 0.10, trajectories)
    sig_mult_all = rng.lognormal(0.0, 0.05, trajectories)
    gam_mult_all = rng.lognormal(0.0, 0.05, trajectories)
    ifr_mult_all = rng.lognormal(0.0, 0.10, trajectories)
    ve_s_all = np.clip(ve_s_base + rng.normal(0.0, 0.05, trajectories), 0.0, 1.0)

    final_ar = np.empty(trajectories, dtype=np.float64)
    final_deaths = np.empty(trajectories, dtype=np.float64)
    inc_all = np.empty((trajectories, nt), dtype=np.float64)
    inf_all = np.empty((trajectories, nt), dtype=np.float64)
    deaths_all = np.empty((trajectories, nt), dtype=np.float64)
    reff_all = np.empty((trajectories, nt), dtype=np.float64)
    total_fev = 0

    for start in range(0, trajectories, batch_size):
        end = min(start + batch_size, trajectories)
        bs = end - start
        q_b = q_all[start:end]
        sig_b = sig_mult_all[start:end, None] * sigma_base[None, :]
        gam_b = gam_mult_all[start:end, None] * gamma_base[None, :]
        ifr_b = np.clip(ifr_mult_all[start:end, None] * ifr_base[None, :], 0.0, 1.0)
        ifr_v_b = one_m_ved * ifr_b
        one_m_ves_b = 1.0 - ve_s_all[start:end]
        q_susc_b = q_b[:, None] * susc[None, :]

        y0_b = np.broadcast_to(y0_single.reshape(1, n, 8), (bs, n, 8)).copy().ravel()

        def rhs(
            _t: float,
            y_flat: np.ndarray,
            _bs: int = bs,
            _q_susc_b: np.ndarray = q_susc_b,
            _one_m_ves_b: np.ndarray = one_m_ves_b,
            _sig_b: np.ndarray = sig_b,
            _gam_b: np.ndarray = gam_b,
            _ifr_b: np.ndarray = ifr_b,
            _ifr_v_b: np.ndarray = ifr_v_b,
        ) -> np.ndarray:
            yb = y_flat.reshape(_bs, n, 8)
            s = yb[:, :, 0]
            v = yb[:, :, 1]
            e = yb[:, :, 2]
            ev = yb[:, :, 3]
            i = yb[:, :, 4]
            iv = yb[:, :, 5]
            eff_i = (i + one_m_vei * iv) / pop[None, :]
            lam = _q_susc_b * (eff_i @ c_mat.T)
            inf_s = lam * s
            inf_v = (_one_m_ves_b[:, None] * lam) * v
            prog_e = _sig_b * e
            prog_ev = _sig_b * ev
            rem_i = _gam_b * i
            rem_iv = _gam_b * iv
            out = np.empty_like(yb)
            out[:, :, 0] = -inf_s
            out[:, :, 1] = -inf_v
            out[:, :, 2] = inf_s - prog_e
            out[:, :, 3] = inf_v - prog_ev
            out[:, :, 4] = prog_e - rem_i
            out[:, :, 5] = prog_ev - rem_iv
            out[:, :, 6] = (1.0 - _ifr_b) * rem_i + (1.0 - _ifr_v_b) * rem_iv
            out[:, :, 7] = _ifr_b * rem_i + _ifr_v_b * rem_iv
            return out.ravel()

        sol = solve_ivp(rhs, (0.0, float(days)), y0_b, method="RK45", t_eval=t_eval, rtol=1e-9, atol=1e-11)
        if not sol.success:
            raise RuntimeError(f"SEIR-V batched solve_ivp failed: {sol.message}")
        total_fev += int(sol.nfev) * bs

        # Reshape to (bs, nt, n, 8)
        yb = sol.y.reshape(bs, n, 8, nt).transpose(0, 3, 1, 2)
        s_arr = yb[:, :, :, 0]
        v_arr = yb[:, :, :, 1]
        i_arr = yb[:, :, :, 4]
        iv_arr = yb[:, :, :, 5]
        d_arr = yb[:, :, :, 7]

        eff_i = (i_arr + one_m_vei * iv_arr) / pop[None, None, :]
        lam = q_susc_b[:, None, :] * (eff_i @ c_mat.T)
        inc_all[start:end] = np.sum(lam * (s_arr + one_m_ves_b[:, None, None] * v_arr), axis=2)
        inf_all[start:end] = np.sum(i_arr + iv_arr, axis=2)
        deaths_all[start:end] = np.sum(d_arr, axis=2)

        final_uninf = np.sum(s_arr[:, -1, :] + v_arr[:, -1, :], axis=1)
        final_ar[start:end] = np.clip((total_pop - final_uninf) / total_pop, 0.0, 1.0)
        final_deaths[start:end] = deaths_all[start:end, -1]

        eff_v_b = one_m_ves_b * one_m_vei
        row_scale = (s_arr + eff_v_b[:, None, None] * v_arr) * q_susc_b[:, None, :]
        c_col_scaled = c_mat[None, :, :] / (pop[None, None, :] * gam_b[:, None, :])
        reff_all[start:end] = batched_reff_power_iter(c_col_scaled, row_scale, pop, gam_b, c_mat)

    q7 = [0.025, 0.05, 0.25, 0.50, 0.75, 0.95, 0.975]
    qs = np.quantile(final_ar, q7, method="linear")
    _ = (float(np.std(final_ar, ddof=1)), float(np.std(final_deaths, ddof=1)))
    _ = np.quantile(final_deaths, q7, method="linear")
    for arr in (inc_all, inf_all, deaths_all, reff_all):
        _ = (np.mean(arr, axis=0), np.std(arr, axis=0, ddof=1), np.quantile(arr, q7, axis=0, method="linear"))

    return {
        "final_attack_rate_mean": float(np.mean(final_ar)),
        "final_attack_rate_q025": float(qs[0]),
        "final_attack_rate_q975": float(qs[6]),
        "final_deaths_mean": float(np.mean(final_deaths)),
        "total_fev": int(total_fev),
    }


# ---------------------------------------------------------------------------
# 3. Cori et al. (2013, EpiEstim) Exact Bayesian Gamma Posterior Rt
# ---------------------------------------------------------------------------

def discrete_si_gamma(mean_si: float = 4.7, std_si: float = 2.9, max_lag: int | None = None) -> np.ndarray:
    shifted = mean_si - 1.0
    shape = (shifted / std_si) ** 2
    scale = (std_si ** 2) / shifted

    def cdf_a(x: float) -> float:
        return 0.0 if x <= 0.0 else float(sp_gamma.cdf(x, a=shape, scale=scale))

    def cdf_ap1(x: float) -> float:
        return 0.0 if x <= 0.0 else float(sp_gamma.cdf(x, a=shape + 1.0, scale=scale))

    def sf_a(x: float) -> float:
        return 1.0 if x <= 0.0 else float(sp_gamma.sf(x, a=shape, scale=scale))

    def sf_ap1(x: float) -> float:
        return 1.0 if x <= 0.0 else float(sp_gamma.sf(x, a=shape + 1.0, scale=scale))

    def lag_mass(k: int) -> float:
        if k - 2 > shape * scale:
            # Cancellation-free right-tail identity substituting F = 1 - S.
            t1 = -(k * sf_a(k) + (k - 2) * sf_a(k - 2) - 2 * (k - 1) * sf_a(k - 1))
            t2 = -shape * scale * (2.0 * sf_ap1(k - 1) - sf_ap1(k - 2) - sf_ap1(k))
            return max(0.0, t1 + t2)
        t1 = k * cdf_a(k) + (k - 2) * cdf_a(k - 2) - 2 * (k - 1) * cdf_a(k - 1)
        t2 = shape * scale * (2.0 * cdf_ap1(k - 1) - cdf_ap1(k - 2) - cdf_ap1(k))
        return max(0.0, t1 + t2)

    weights: list[float] = []
    if max_lag is not None:
        weights = [lag_mass(k) for k in range(1, max_lag + 1)]
    else:
        cum = 0.0
        for k in range(1, 5001):
            wk = lag_mass(k)
            weights.append(wk)
            cum += wk
            if k > mean_si + 3.0 * std_si and (1.0 - cum) < 1e-12 and wk < 1e-14:
                break
    arr = np.asarray(weights, dtype=np.float64)
    return arr / float(np.sum(arr))


def run_epiestim(
    cases: np.ndarray,
    mean_si: float = 4.7,
    std_si: float = 2.9,
    window_size: int = 7,
    prior_shape: float = 1.0,
    prior_rate: float = 0.2,
    include_full_windows: bool = True,
) -> dict[str, Any]:
    si = discrete_si_gamma(mean_si, std_si)
    t_len = cases.size
    lam = np.zeros(t_len, dtype=np.float64)
    lam[1:] = np.convolve(cases[:-1], si, mode="full")[: t_len - 1]

    # Vectorized sliding-window sums over t_start = 1 .. t_len - window_size.
    cs_i = np.concatenate(([0.0], np.cumsum(cases)))
    cs_l = np.concatenate(([0.0], np.cumsum(lam)))
    t_starts = np.arange(1, t_len - window_size + 1)
    t_ends = t_starts + window_size - 1
    win_inc = cs_i[t_ends + 1] - cs_i[t_starts]
    win_inf = cs_l[t_ends + 1] - cs_l[t_starts]

    a_post = prior_shape + win_inc
    b_post = prior_rate + win_inf
    mean = a_post / b_post
    sd = np.sqrt(a_post) / b_post
    scales = 1.0 / b_post
    q025 = sp_gamma.ppf(0.025, a=a_post, scale=scales)
    _q05 = sp_gamma.ppf(0.05, a=a_post, scale=scales)
    _q25 = sp_gamma.ppf(0.25, a=a_post, scale=scales)
    median = sp_gamma.ppf(0.50, a=a_post, scale=scales)
    _q75 = sp_gamma.ppf(0.75, a=a_post, scale=scales)
    _q95 = sp_gamma.ppf(0.95, a=a_post, scale=scales)
    q975 = sp_gamma.ppf(0.975, a=a_post, scale=scales)
    prob_gt_one = sp_gamma.sf(1.0, a=a_post, scale=scales)

    out: dict[str, Any] = {
        "n_days": int(t_len),
        "n_windows": int(t_starts.size),
        "si_weights_sum": float(np.sum(si)),
        "si_weights_mean": float(np.dot(np.arange(1, si.size + 1), si)),
        "si_weights_first_20": [float(x) for x in si[:20]],
        "last_rt_mean": float(mean[-1]),
    }

    if include_full_windows:
        out["windows"] = [
            {
                "t_start": int(t_starts[k]),
                "t_end": int(t_ends[k]),
                "posterior_shape": float(a_post[k]),
                "posterior_rate": float(b_post[k]),
                "mean": float(mean[k]),
                "sd": float(sd[k]),
                "q025": float(q025[k]),
                "median": float(median[k]),
                "q975": float(q975[k]),
                "prob_gt_one": float(prob_gt_one[k]),
            }
            for k in range(t_starts.size)
        ]

        q_end = t_len - 1
        q_start = q_end - 27 if q_end >= 28 else min(1, max(0, q_end - 1))
        if q_end > q_start:
            y = cases[q_start: q_end + 1]
            l_w = lam[q_start: q_end + 1]
            n_obs = y.size
            sum_i = float(np.sum(y))
            sum_l = float(np.sum(l_w))
            r_hat = sum_i / sum_l
            mu = r_hat * l_w
            u = y - mu
            se_analytic = math.sqrt(sum_i) / sum_l
            se_hc1 = math.sqrt((n_obs / (n_obs - 1.0)) * float(np.sum(u * u))) / sum_l
            pos = mu > 0.0
            n_pos = int(np.sum(pos))
            chi2 = float(np.sum((u[pos] ** 2) / mu[pos]))
            phi = chi2 / (n_pos - 1.0) if n_pos >= 2 else 1.0
            se_qp = math.sqrt(max(phi, 0.0)) * se_analytic
            yp = y[pos]
            mup = mu[pos]
            dev = float(np.sum(np.where(yp > 0.0, 2.0 * (yp * np.log(yp / np.maximum(mup, 1e-300)) - (yp - mup)), 2.0 * mup)))
            out["renewal_qmle"] = {
                "t_start": int(q_start),
                "t_end": int(q_end),
                "r_hat": r_hat,
                "se_analytic": se_analytic,
                "se_quasi_poisson": se_qp,
                "se_sandwich_hc1": se_hc1,
                "dispersion_phi": phi,
                "poisson_deviance": dev,
            }
        else:
            out["renewal_qmle"] = None

    return out


# ---------------------------------------------------------------------------
# 4. ERT (2021) Epi-Macro Equilibrium (Anderson Acceleration)
# ---------------------------------------------------------------------------

def ert_2021_baseline_params(horizon: int = 250) -> dict[str, float]:
    beta = 0.96 ** (1.0 / 52.0)
    theta = 1.0 / (28.0 ** 2)
    a = 39.835
    phi = 0.8
    exit_rate = 7.0 / 18.0
    cfr = 0.005
    pi_d0 = cfr * exit_rate
    pi_r = (1.0 - cfr) * exit_rate
    n_ss = 28.0
    c_s_ss = a * n_ss
    c_i_ss = phi * c_s_ss
    r0_sir = -math.log(1.0 - 0.60) / 0.60
    beta_tot = r0_sir * (pi_r + pi_d0)
    return {
        "beta": beta,
        "theta": theta,
        "a": a,
        "phi": phi,
        "u_bar": 0.0,
        "pi1": (beta_tot / 6.0) / (c_s_ss * c_i_ss),
        "pi2": (beta_tot / 6.0) / (n_ss * n_ss),
        "pi3": (2.0 / 3.0) * beta_tot,
        "pi_r": pi_r,
        "pi_d0": pi_d0,
        "kappa": 0.0,
        "delta_v": 0.0,
        "i0": 0.001,
        "horizon": float(horizon),
    }


def solve_static_labor(a_eff: np.ndarray | float, theta: float, gam: np.ndarray) -> np.ndarray:
    b = theta * gam
    disc = np.sqrt(b * b + 4.0 * theta * (a_eff ** 2))
    return 2.0 * a_eff / (b + disc)


def solve_susceptible_labor_scalar(a: float, theta: float, gam: float, m_t: float) -> float:
    if gam > 0.0 and m_t * gam >= a:
        return 0.0
    b = m_t * a + theta * gam
    diff = m_t * a - theta * gam
    disc = math.sqrt(diff * diff + 4.0 * theta * a * a)
    if b <= 0.0:
        return max(0.0, (-b + disc) / (2.0 * theta * a))
    return max(0.0, 2.0 * (a - m_t * gam) / (b + disc))


def ert_forward_backward(
    p: dict[str, float],
    mu: np.ndarray,
    n_s_in: np.ndarray,
    gamma_in: np.ndarray,
) -> dict[str, Any]:
    h = int(p["horizon"])
    a, phi, theta, beta = p["a"], p["phi"], p["theta"], p["beta"]
    pi1, pi2, pi3, pi_r, pi_d0, kappa, delta_v = (
        p["pi1"], p["pi2"], p["pi3"], p["pi_r"], p["pi_d0"], p["kappa"], p["delta_v"]
    )
    gam = np.maximum(gamma_in, 0.0)
    one_p_mu = 1.0 + mu

    n_r = solve_static_labor(a, theta, gam)
    c_r = (a * n_r + gam) / one_p_mu
    n_i = solve_static_labor(phi * a, theta, gam)
    c_i = (phi * a * n_i + gam) / one_p_mu
    n_s = np.maximum(n_s_in, 0.0)
    c_s = (a * n_s + gam) / one_p_mu

    s = np.empty(h + 1, dtype=np.float64)
    i = np.empty(h + 1, dtype=np.float64)
    r = np.empty(h + 1, dtype=np.float64)
    d = np.empty(h + 1, dtype=np.float64)
    s[0], i[0], r[0], d[0] = 1.0 - p["i0"], p["i0"], 0.0, 0.0
    tau = np.empty(h, dtype=np.float64)
    gamma_out = np.empty(h, dtype=np.float64)

    for t in range(h):
        st, it, rt = s[t], i[t], r[t]
        tau_t = min(max(pi1 * c_s[t] * (it * c_i[t]) + pi2 * n_s[t] * (it * n_i[t]) + pi3 * it, 0.0), 1.0)
        t_new = st * tau_t
        pi_d_t = min(pi_d0 + kappa * it * it, 1.0 - pi_r)
        tau[t] = tau_t
        s[t + 1] = max(st - t_new, 0.0)
        i[t + 1] = max(it + t_new - (pi_r + pi_d_t) * it, 0.0)
        r[t + 1] = rt + pi_r * it
        d[t + 1] = d[t] + pi_d_t * it
        living = st + it + rt
        gamma_out[t] = (mu[t] * (st * c_s[t] + it * c_i[t] + rt * c_r[t]) / living) if living > 0.0 else 0.0

    n_ss = 1.0 / math.sqrt(theta)
    c_ss = a * n_ss
    u_r_ss = (p["u_bar"] + math.log(c_ss) - 0.5 * theta * n_ss * n_ss) / (1.0 - beta)
    u_i_ss = (
        p["u_bar"] + math.log(phi * c_ss) - 0.5 * theta * n_ss * n_ss + beta * pi_r * u_r_ss
    ) / (1.0 - beta * (1.0 - pi_r - pi_d0))

    u_r = np.empty(h + 1, dtype=np.float64)
    u_i = np.empty(h + 1, dtype=np.float64)
    u_s = np.empty(h + 1, dtype=np.float64)
    u_r[h], u_i[h], u_s[h] = u_r_ss, u_i_ss, u_r_ss
    n_s_out = np.empty(h, dtype=np.float64)
    m_marg = np.empty(h, dtype=np.float64)

    flow_r = p["u_bar"] + np.log(c_r) - 0.5 * theta * n_r * n_r
    flow_i = p["u_bar"] + np.log(c_i) - 0.5 * theta * n_i * n_i

    for t in range(h - 1, -1, -1):
        it = i[t]
        pi_d_t = min(pi_d0 + kappa * it * it, 1.0 - pi_r)
        u_r[t] = flow_r[t] + beta * u_r[t + 1]
        u_i[t] = flow_i[t] + beta * ((1.0 - pi_r - pi_d_t) * u_i[t + 1] + pi_r * u_r[t + 1])
        u_uninf_next = (1.0 - delta_v) * u_s[t + 1] + delta_v * u_r[t + 1]
        delta_next = beta * (u_uninf_next - u_i[t + 1])
        m_t = delta_next * (pi1 * (a / one_p_mu[t]) * (it * c_i[t]) + pi2 * (it * n_i[t]))
        m_marg[t] = m_t
        ns_opt = solve_susceptible_labor_scalar(a, theta, float(gam[t]), m_t)
        cs_opt = (a * ns_opt + gam[t]) / one_p_mu[t]
        tau_opt = min(max(pi1 * cs_opt * (it * c_i[t]) + pi2 * ns_opt * (it * n_i[t]) + pi3 * it, 0.0), 1.0)
        flow_s = p["u_bar"] + math.log(cs_opt) - 0.5 * theta * ns_opt * ns_opt
        u_s[t] = flow_s + beta * ((1.0 - tau_opt) * u_uninf_next + tau_opt * u_i[t + 1])
        n_s_out[t] = ns_opt

    return {
        "s": s, "i": i, "r": r, "d": d, "tau": tau,
        "c_s": c_s, "n_s": n_s, "c_i": c_i, "n_i": n_i, "c_r": c_r, "n_r": n_r,
        "u_s": u_s, "u_i": u_i, "u_r": u_r,
        "n_s_out": n_s_out, "gamma_out": gamma_out, "m_marg": m_marg,
        "u_r_ss": u_r_ss, "c_ss": c_ss, "n_ss": n_ss,
    }


def solve_ert(p: dict[str, float], mu: np.ndarray, tol: float = 1e-12, max_iter: int = 2000, damping: float = 0.5, m_cap: int = 6) -> dict[str, Any]:
    h = int(p["horizon"])
    a, theta = p["a"], p["theta"]
    has_tax = bool(np.any(mu > 0.0))
    dim = 2 * h if has_tax else h
    z = np.zeros(dim, dtype=np.float64)
    n0 = 1.0 / np.sqrt(theta * (1.0 + mu))
    z[:h] = n0
    if has_tax:
        z[h:] = mu * a * n0

    c_scale = max(a / math.sqrt(theta), 1.0)
    zero_g = np.zeros(h, dtype=np.float64)

    def eval_op(z_vec: np.ndarray) -> tuple[dict[str, Any], np.ndarray, float]:
        n_in = z_vec[:h]
        g_in = z_vec[h:] if has_tax else zero_g
        sw = ert_forward_backward(p, mu, n_in, g_in)
        f = np.empty(dim, dtype=np.float64)
        f[:h] = sw["n_s_out"] - n_in
        res = float(np.max(np.abs(f[:h])))
        if has_tax:
            f[h:] = sw["gamma_out"] - g_in
            res = max(res, float(np.max(np.abs(f[h:]))) / c_scale)
        return sw, f, res

    sw, f_curr, res_inf = eval_op(z)
    dz_hist: list[np.ndarray] = []
    df_hist: list[np.ndarray] = []
    iters = 0

    while res_inf > tol and iters < max_iter:
        iters += 1
        accepted = False
        if m_cap > 0 and dz_hist:
            m = len(dz_hist)
            dF = np.stack(df_hist, axis=1)
            dZ = np.stack(dz_hist, axis=1)
            gram = dF.T @ dF
            reg = 1e-14 * max(float(np.trace(gram)) / m, 1e-30)
            gram[np.diag_indices(m)] += reg
            rhs = dF.T @ f_curr
            try:
                gam_aa = np.linalg.solve(gram, rhs)
                if np.all(np.isfinite(gam_aa)):
                    cand_z = np.maximum(z + damping * f_curr - (dZ + damping * dF) @ gam_aa, 0.0)
                    cand_sw, cand_f, cand_res = eval_op(cand_z)
                    if math.isfinite(cand_res) and cand_res <= 10.0 * max(res_inf, tol):
                        dz_hist.append(cand_z - z)
                        df_hist.append(cand_f - f_curr)
                        if len(dz_hist) > m_cap:
                            dz_hist.pop(0)
                            df_hist.pop(0)
                        z, sw, f_curr, res_inf = cand_z, cand_sw, cand_f, cand_res
                        accepted = True
            except np.linalg.LinAlgError:
                pass
        if not accepted:
            cand_z = np.maximum(z + damping * f_curr, 0.0)
            cand_sw, cand_f, cand_res = eval_op(cand_z)
            if m_cap > 0:
                dz_hist.append(cand_z - z)
                df_hist.append(cand_f - f_curr)
                if len(dz_hist) > m_cap:
                    dz_hist.pop(0)
                    df_hist.pop(0)
            z, sw, f_curr, res_inf = cand_z, cand_sw, cand_f, cand_res

    if res_inf > tol:
        raise RuntimeError(f"solve_ert failed to converge after {iters} iterations (residual={res_inf:.3e})")

    s, i, r, d = sw["s"][:h], sw["i"][:h], sw["r"][:h], sw["d"]
    agg_c = s * sw["c_s"] + i * sw["c_i"] + r * sw["c_r"]
    c_pct_dev = 100.0 * (agg_c - sw["c_ss"]) / sw["c_ss"]
    w0 = float(sw["s"][0] * sw["u_s"][0] + sw["i"][0] * sw["u_i"][0] + sw["r"][0] * sw["u_r"][0])
    ce_loss = math.exp((1.0 - p["beta"]) * (w0 - sw["u_r_ss"])) - 1.0

    # Independent Euler/FOC/budget residual verification
    gam = z[h:] if has_tax else zero_g
    corner_s = (sw["n_s"] == 0.0) & (gam > 0.0) & (sw["m_marg"] * gam >= a)
    foc_s = np.where(corner_s, 0.0, np.abs(a / (a * sw["n_s"] + gam) - theta * sw["n_s"] - sw["m_marg"]))
    foc_r = np.abs(a / (a * sw["n_r"] + gam) - theta * sw["n_r"])
    phi_a = p["phi"] * a
    foc_i = np.abs(phi_a / (phi_a * sw["n_i"] + gam) - theta * sw["n_i"])
    bud_res = np.abs(gam - sw["gamma_out"]) / c_scale
    mass_res = np.abs(sw["s"] + sw["i"] + sw["r"] + sw["d"] - 1.0)
    max_euler_res = float(max(np.max(foc_s), np.max(foc_r), np.max(foc_i), np.max(bud_res), np.max(mass_res)))

    return {
        "sw": sw,
        "agg_consumption": agg_c,
        "peak_infected": float(np.max(sw["i"])),
        "final_deaths": float(d[h]),
        "trough_consumption_pct": float(np.min(c_pct_dev)),
        "welfare_w0": w0,
        "consumption_equivalent_loss": ce_loss,
        "iterations": iters,
        "max_euler_residual": max_euler_res,
    }


def simulate_ert_fixed(p: dict[str, float]) -> dict[str, float]:
    h = int(p["horizon"])
    n_ss = 1.0 / math.sqrt(p["theta"])
    zero = np.zeros(h, dtype=np.float64)
    sw = ert_forward_backward(p, zero, np.full(h, n_ss), zero)
    return {
        "peak_infected": float(np.max(sw["i"])),
        "final_deaths": float(sw["d"][h]),
    }


def run_ert_parity(horizon: int = 250) -> dict[str, Any]:
    p = ert_2021_baseline_params(horizon)
    lf = solve_ert(p, np.zeros(horizon, dtype=np.float64))
    fixed = simulate_ert_fixed(p)
    mu_tax = np.zeros(horizon, dtype=np.float64)
    mu_tax[5:40] = 0.20
    tax = solve_ert(p, mu_tax)

    cp_weeks = [0, 10, 20, 30, 50, 100, horizon - 1]
    sw = lf["sw"]
    checkpoints = [
        {
            "week": int(t),
            "S": float(sw["s"][t]),
            "I": float(sw["i"][t]),
            "R": float(sw["r"][t]),
            "D": float(sw["d"][t]),
            "c_s": float(sw["c_s"][t]),
            "n_s": float(sw["n_s"][t]),
            "u_s": float(sw["u_s"][t]),
            "agg_consumption": float(lf["agg_consumption"][t]),
        }
        for t in cp_weeks
    ]
    return {
        "peak_infected": lf["peak_infected"],
        "final_deaths": lf["final_deaths"],
        "trough_consumption_pct": lf["trough_consumption_pct"],
        "welfare_w0": lf["welfare_w0"],
        "consumption_equivalent_loss": lf["consumption_equivalent_loss"],
        "iterations": lf["iterations"],
        "max_euler_residual": lf["max_euler_residual"],
        "fixed_behavior_peak_infected": fixed["peak_infected"],
        "fixed_behavior_final_deaths": fixed["final_deaths"],
        "tax20_peak_infected": tax["peak_infected"],
        "tax20_final_deaths": tax["final_deaths"],
        "tax20_max_euler_residual": tax["max_euler_residual"],
        "checkpoints": checkpoints,
    }


# ---------------------------------------------------------------------------
# 5. Optimal Age-Targeted Vaccine Allocation (Adjoint ODE + Capped Simplex PGD)
# ---------------------------------------------------------------------------

def project_capped_simplex(y: np.ndarray, upper: np.ndarray, budget: float) -> np.ndarray:
    x0 = np.clip(y, 0.0, upper)
    if float(np.sum(x0)) <= budget:
        return x0
    breakpoints = np.sort(np.concatenate([y, y - upper]))[::-1]
    for k in range(breakpoints.size - 1):
        nu_hi = float(breakpoints[k])
        nu_lo = float(breakpoints[k + 1])
        mid = 0.5 * (nu_hi + nu_lo)
        g_hi = float(np.sum(np.clip(y - nu_hi, 0.0, upper)))
        g_lo = float(np.sum(np.clip(y - nu_lo, 0.0, upper)))
        if g_hi <= budget <= g_lo:
            free = int(np.sum((y - mid > 0.0) & (y - mid < upper)))
            if free > 0:
                nu_star = nu_hi - (budget - g_hi) / free
                return np.clip(y - nu_star, 0.0, upper)
    return np.clip(y - float(breakpoints[-1]), 0.0, upper)


def heuristic_allocation(name: str, params: dict[str, Any], upper: np.ndarray, budget: float) -> np.ndarray:
    n = upper.size
    if name == "no_vaccine":
        return np.zeros(n, dtype=np.float64)
    if name == "uniform":
        total_u = float(np.sum(upper))
        return upper.copy() if total_u <= budget else upper * (budget / total_u)
    if name == "oldest_first":
        order = list(range(n - 1, -1, -1))
    elif name == "highest_contact":
        row_sums = params["contact_matrix"].sum(axis=1)
        order = list(np.argsort(-row_sums, kind="mergesort"))
    else:
        raise ValueError(name)
    doses = np.zeros(n, dtype=np.float64)
    rem = budget
    for a in order:
        give = min(float(upper[a]), rem)
        doses[a] = give
        rem -= give
        if rem <= 0.0:
            break
    return doses


def eval_deaths_and_adjoint(
    params: dict[str, Any],
    y0_base: np.ndarray,
    doses: np.ndarray,
    horizon: float = 365.0,
) -> tuple[float, np.ndarray]:
    n = params["n"]
    pop = params["population"]
    c_mat = params["contact_matrix"]
    q_susc = params["q"] * params["susceptibility"]
    m_mat = q_susc[:, None] * c_mat / pop[None, :]
    sigma = params["sigma"]
    gamma = params["gamma"]
    ifr = params["ifr"]
    one_m_ves = 1.0 - params["ve_s"]
    one_m_vei = 1.0 - params["ve_i"]
    ifr_v = (1.0 - params["ve_d"]) * ifr

    y0 = y0_base.copy().reshape(n, 8)
    y0[:, 0] -= doses
    y0[:, 1] += doses
    y0_flat = y0.ravel()

    rhs_fwd = seirv_single_rhs_factory(params)
    sol_fwd = solve_ivp(rhs_fwd, (0.0, horizon), y0_flat, method="RK45", rtol=1e-9, atol=1e-11, dense_output=True)
    if not sol_fwd.success:
        raise RuntimeError(f"Forward ODE failed in vaccine_opt: {sol_fwd.message}")
    y_end = sol_fwd.y[:, -1].reshape(n, 8)
    obj = float(np.sum(y_end[:, 7]))

    psi_end = np.zeros((n, 8), dtype=np.float64)
    psi_end[:, 7] = 1.0

    def rhs_adj(t: float, psi_flat: np.ndarray) -> np.ndarray:
        yt = sol_fwd.sol(t).reshape(n, 8)
        ps = psi_flat.reshape(n, 8)
        s, v, _e, _ev, i, iv = yt[:, 0], yt[:, 1], yt[:, 2], yt[:, 3], yt[:, 4], yt[:, 5]
        eff_i = (i + one_m_vei * iv) / pop
        lam = q_susc * (c_mat @ eff_i)
        g = (ps[:, 2] - ps[:, 0]) * s + one_m_ves * (ps[:, 3] - ps[:, 1]) * v
        mt_g = m_mat.T @ g
        out = np.zeros_like(ps)
        out[:, 0] = lam * (ps[:, 0] - ps[:, 2])
        out[:, 1] = one_m_ves * lam * (ps[:, 1] - ps[:, 3])
        out[:, 2] = sigma * (ps[:, 2] - ps[:, 4])
        out[:, 3] = sigma * (ps[:, 3] - ps[:, 5])
        out[:, 4] = gamma * (ps[:, 4] - (1.0 - ifr) * ps[:, 6] - ifr * ps[:, 7]) - mt_g
        out[:, 5] = gamma * (ps[:, 5] - (1.0 - ifr_v) * ps[:, 6] - ifr_v * ps[:, 7]) - one_m_vei * mt_g
        return out.ravel()

    sol_adj = solve_ivp(rhs_adj, (horizon, 0.0), psi_end.ravel(), method="RK45", rtol=1e-9, atol=1e-11)
    if not sol_adj.success:
        raise RuntimeError(f"Adjoint ODE failed in vaccine_opt: {sol_adj.message}")
    psi0 = sol_adj.y[:, -1].reshape(n, 8)
    grad = psi0[:, 1] - psi0[:, 0]
    return obj, grad


def scaled_kkt_residual(v: np.ndarray, grad: np.ndarray, upper: np.ndarray, budget: float) -> float:
    g_inf = float(np.max(np.abs(grad)))
    if g_inf <= 1e-30:
        return 0.0
    b_scale = max(budget, 1.0)
    step = b_scale / g_inf
    return float(np.max(np.abs(project_capped_simplex(v - step * grad, upper, budget) - v))) / b_scale


def optimize_pgd(
    eval_fn,
    params: dict[str, Any],
    upper: np.ndarray,
    budget: float,
    kkt_tol: float = 1e-7,
    max_iter: int = 200,
) -> tuple[float, np.ndarray, float]:
    best_obj = float("inf")
    best_v = np.zeros_like(upper)
    best_kkt = float("inf")
    starts = ["uniform", "oldest_first", "highest_contact"]
    b_scale = max(budget, 1.0)
    for name in starts:
        v = heuristic_allocation(name, params, upper, budget)
        obj, grad = eval_fn(v)
        g_norm = float(np.max(np.abs(grad)))
        if g_norm <= 1e-30:
            if obj < best_obj:
                best_obj, best_v, best_kkt = obj, v, 0.0
            continue
        base_scale = b_scale / g_norm
        alpha_min = 1e-12 * base_scale
        alpha_max = 1e6 * base_scale
        alpha = 0.25 * base_scale
        for _ in range(max_iter):
            if scaled_kkt_residual(v, grad, upper, budget) <= kkt_tol:
                break
            alpha_trial = float(np.clip(alpha, alpha_min, alpha_max))
            accepted = False
            for _bt in range(30):
                v_trial = project_capped_simplex(v - alpha_trial * grad, upper, budget)
                dv = v_trial - v
                if float(np.max(np.abs(dv))) <= 1e-13 * b_scale:
                    break
                obj_trial, grad_trial = eval_fn(v_trial)
                if obj_trial <= obj + 1e-4 * float(np.dot(grad, dv)):
                    dg = grad_trial - grad
                    denom = float(np.dot(dv, dg))
                    if denom > 1e-30 * max(float(np.dot(dv, dv)), 1.0):
                        alpha = float(np.clip(float(np.dot(dv, dv)) / denom, alpha_min, alpha_max))
                    else:
                        alpha = float(np.clip(alpha_trial * 1.5, alpha_min, alpha_max))
                    obj_rel = abs(obj - obj_trial) / max(abs(obj), 1.0)
                    v, obj, grad = v_trial, obj_trial, grad_trial
                    accepted = True
                    if obj_rel <= 1e-13 and scaled_kkt_residual(v, grad, upper, budget) <= kkt_tol:
                        break
                    break
                alpha_trial *= 0.5
            if not accepted:
                break
        kkt_final = float(np.max(np.abs(project_capped_simplex(v - grad, upper, budget) - v)))
        if obj < best_obj:
            best_obj, best_v, best_kkt = obj, v, kkt_final
    return best_obj, best_v, best_kkt


def run_vaccine_opt_parity(params: dict[str, Any], y0: np.ndarray) -> dict[str, Any]:
    pop = params["population"]
    s0 = y0.reshape(params["n"], 8)[:, 0]
    v0 = y0.reshape(params["n"], 8)[:, 1]
    upper = 0.85 * s0
    budget = 0.25 * float(np.sum(pop))

    eval_deaths = lambda d: eval_deaths_and_adjoint(params, y0, d, 365.0)
    d_none, _ = eval_deaths(heuristic_allocation("no_vaccine", params, upper, budget))
    d_unif, _ = eval_deaths(heuristic_allocation("uniform", params, upper, budget))
    d_old, _ = eval_deaths(heuristic_allocation("oldest_first", params, upper, budget))
    d_hc, _ = eval_deaths(heuristic_allocation("highest_contact", params, upper, budget))
    d_opt, v_opt, kkt_d = optimize_pgd(eval_deaths, params, upper, budget)

    eval_reff = lambda d: reff_and_gradient(params, s0, v0, d)
    r_opt, _v_ropt, kkt_r = optimize_pgd(eval_reff, params, upper, budget)

    return {
        "deaths_no_vaccine": d_none,
        "deaths_uniform": d_unif,
        "deaths_oldest_first": d_old,
        "deaths_highest_contact": d_hc,
        "deaths_optimal": d_opt,
        "deaths_optimal_kkt_residual": kkt_d,
        "deaths_optimal_doses": [float(x) for x in v_opt],
        "minimize_reff_optimal": r_opt,
        "minimize_reff_kkt_residual": kkt_r,
    }


# ---------------------------------------------------------------------------
# Entrypoints: parity & bench
# ---------------------------------------------------------------------------

def run_parity_suite(input_path: Path | None, demo_path: Path | None) -> dict[str, Any]:
    t0 = time.perf_counter()
    schema, cases, demo = load_auto_input(input_path)
    if demo_path is not None:
        demo = load_demographics_csv(demo_path)

    sir = run_sir_rk45()
    seir = run_seir_rk45()
    params, y0 = build_seirv_params(demo)
    zeros = np.zeros(params["n"], dtype=np.float64)
    r0_s, _ks, v_eig, w_eig, elas = ngm_small_domain(params, params["population"], zeros)
    r0_l = ngm_large_domain_r0(params)

    # Analytic Caswell delta-method SE (q_rel_sd=0.04, gamma_rel_sd=0.03, contact_entry_rel_sd=0.02)
    col_elas = elas.sum(axis=0)
    var_gamma = float(np.sum((-r0_s * col_elas * 0.03) ** 2))
    var_contact = ((r0_s * 0.02) ** 2) * float(np.sum(elas * elas))
    var_q = (r0_s * 0.04) ** 2
    analytic_se = math.sqrt(var_q + var_gamma + var_contact)

    test_doses = 0.1 * params["population"]
    reff_10, reff_grad_10 = reff_and_gradient(params, params["population"], zeros, test_doses)
    seirv_single, inc_150 = run_seirv_single(params, y0, 365)

    epi_cases = cases if cases is not None else inc_150[:150]
    epiestim = run_epiestim(epi_cases, include_full_windows=True)
    ert = run_ert_parity(horizon=250)
    vac = run_vaccine_opt_parity(params, y0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "engine": "python_numpy_scipy",
        "input_schema": schema,
        "elapsed_ms": elapsed_ms,
        "peak_rss_mb": peak_rss_mb(),
        "sir_rk45": sir,
        "seir_rk45": seir,
        "polymod_seirv_ngm": {
            "age_groups": int(params["n"]),
            "r0_small_domain": r0_s,
            "r0_large_domain": r0_l,
            "r0_domain_abs_diff": abs(r0_s - r0_l),
            "calibrated_q": float(params["q"]),
            "elasticity_sum": float(np.sum(elas)),
            "right_perron_eigenvector": [float(x) for x in v_eig],
            "left_perron_eigenvector": [float(x) for x in w_eig],
            "ngm_analytic_se": analytic_se,
            "reff_at_10pct_doses": reff_10,
            "reff_gradient_at_10pct_doses": [float(x) for x in reff_grad_10],
            **seirv_single,
        },
        "epiestim": epiestim,
        "ert_macro_250w": ert,
        "vaccine_opt": vac,
    }


def run_benchmark(
    input_path: Path | None,
    demo_path: Path | None,
    trajectories: int,
    days: int = 365,
    epiestim_days: int = 500,
    ert_horizon: int = 250,
    runs: int = 3,
    batch_size: int = 250,
) -> dict[str, Any]:
    schema, cases, demo = load_auto_input(input_path)
    if demo_path is not None:
        demo = load_demographics_csv(demo_path)
    params, y0 = build_seirv_params(demo)
    if cases is None:
        _s, inc_gen = run_seirv_single(params, y0, epiestim_days)
        cases = inc_gen

    ert_p = ert_2021_baseline_params(ert_horizon)
    zero_mu = np.zeros(ert_horizon, dtype=np.float64)
    zeros = np.zeros(params["n"], dtype=np.float64)

    def run_once() -> dict[str, Any]:
        t_all = time.perf_counter()

        t0 = time.perf_counter()
        ngm_r0, *_ = ngm_small_domain(params, params["population"], zeros)
        ens = run_seirv_ensemble_chunked(
            params, y0, days=days, trajectories=trajectories, seed=2026, batch_size=batch_size
        )
        seirv_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        rt = run_epiestim(cases, include_full_windows=False)
        epi_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        ert = solve_ert(ert_p, zero_mu)
        ert_ms = (time.perf_counter() - t2) * 1000.0

        total_ms = (time.perf_counter() - t_all) * 1000.0
        return {
            "total_ms": total_ms,
            "seirv_ms": seirv_ms,
            "epiestim_ms": epi_ms,
            "ert_ms": ert_ms,
            "ngm_r0": ngm_r0,
            "ens": ens,
            "rt": rt,
            "ert": ert,
        }

    # For scale (5,000 trajectories), take median of `runs` runs (with tiny 1-batch warmup
    # excluded so BLAS/SciPy imports and caches are warm without paying an extra full 25s cold pass).
    warm_results = []
    if trajectories >= 2000:
        _ = run_seirv_ensemble_chunked(params, y0, days=days, trajectories=20, seed=2026, batch_size=20)
        _ = run_epiestim(cases, include_full_windows=False)
        _ = solve_ert(ert_p, zero_mu)
        cold_ms = None
    else:
        cold = run_once()
        cold_ms = cold["total_ms"]

    for _ in range(runs):
        warm_results.append(run_once())

    totals = [r["total_ms"] for r in warm_results]
    seirv_times = [r["seirv_ms"] for r in warm_results]
    epi_times = [r["epiestim_ms"] for r in warm_results]
    ert_times = [r["ert_ms"] for r in warm_results]
    last = warm_results[-1]
    med_total = float(np.median(totals))
    med_seirv = float(np.median(seirv_times))
    med_epi = float(np.median(epi_times))
    med_ert = float(np.median(ert_times))

    return {
        "engine": "python_numpy_scipy",
        "input_schema": schema,
        "runs": runs,
        "batch_size": batch_size,
        "workload": {
            "seirv_age_groups": int(params["n"]),
            "seirv_days": days,
            "seirv_trajectories": trajectories,
            "epiestim_days": int(cases.size),
            "ert_horizon_weeks": ert_horizon,
        },
        "cold_ms": cold_ms,
        "median_ms": med_total,
        "scale_ms_median": med_total,
        "min_ms": float(np.min(totals)),
        "max_ms": float(np.max(totals)),
        "runs_ms": totals,
        "peak_rss_mb": peak_rss_mb(),
        "stage_timings_ms": {
            "seirv_ensemble_median_ms": med_seirv,
            "epiestim_median_ms": med_epi,
            "ert_macro_median_ms": med_ert,
            "seirv_trajectories_per_sec": (trajectories / (med_seirv / 1000.0)) if med_seirv > 0 else 0.0,
        },
        "estimates": {
            "ngm_r0": last["ngm_r0"],
            "seirv_final_attack_rate_mean": last["ens"]["final_attack_rate_mean"],
            "seirv_final_attack_rate_q025": last["ens"]["final_attack_rate_q025"],
            "seirv_final_attack_rate_q975": last["ens"]["final_attack_rate_q975"],
            "seirv_final_deaths_mean": last["ens"]["final_deaths_mean"],
            "seirv_total_fev": last["ens"]["total_fev"],
            "epiestim_n_windows": last["rt"]["n_windows"],
            "epiestim_last_rt_mean": last["rt"]["last_rt_mean"],
            "ert_peak_infected": last["ert"]["peak_infected"],
            "ert_final_deaths": last["ert"]["final_deaths"],
            "ert_trough_consumption_pct": last["ert"]["trough_consumption_pct"],
            "ert_welfare_w0": last["ert"]["welfare_w0"],
            "ert_max_euler_residual": last["ert"]["max_euler_residual"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python oracle & benchmark for epidemic-rs")
    parser.add_argument("--mode", choices=["all", "parity", "bench"], default="all")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--demographics", type=Path, default=None)
    parser.add_argument("--trajectories", type=int, default=5000)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "benchmarks" / "data"
    out_path = args.output or (repo_root / "benchmarks" / "python_results.json")

    if args.mode == "parity":
        result = run_parity_suite(args.input, args.demographics)
    elif args.mode == "bench":
        result = run_benchmark(
            args.input,
            args.demographics,
            trajectories=args.trajectories,
            days=args.days,
            runs=args.runs,
            batch_size=args.batch_size,
        )
    else:
        parity_csv = data_dir / "parity.csv"
        scale_csv = data_dir / "scale.csv"
        demo_csv = data_dir / "demographics_cdc_16.csv"
        if not parity_csv.is_file() or not scale_csv.is_file():
            raise FileNotFoundError("Missing benchmarks/data/parity.csv or scale.csv; run generate_data.py first")
        demo_opt = demo_csv if demo_csv.is_file() else None
        parity_out = run_parity_suite(parity_csv, demo_opt)
        bench_parity = run_benchmark(
            parity_csv,
            demo_opt,
            trajectories=200,
            days=365,
            epiestim_days=150,
            ert_horizon=250,
            runs=3,
            batch_size=200,
        )
        bench_scale = run_benchmark(
            scale_csv,
            demo_opt,
            trajectories=5000,
            days=365,
            epiestim_days=500,
            ert_horizon=250,
            runs=args.runs,
            batch_size=args.batch_size,
        )
        result = {
            "engine": "python_numpy_scipy",
            "scale_ms_median": float(bench_scale["median_ms"]),
            "parity_oracle": parity_out,
            "bench_parity": bench_parity,
            "bench_scale": bench_scale,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    if args.mode == "all":
        print(
            f"  parity_oracle: {result['parity_oracle']['elapsed_ms']:.2f} ms | "
            f"bench_parity (200 traj): {result['bench_parity']['median_ms']:.2f} ms | "
            f"bench_scale (5000 traj): {result['bench_scale']['median_ms']:.2f} ms | "
            f"peak_rss: {result['bench_scale']['peak_rss_mb']:.1f} MB"
        )
    else:
        print(f"  elapsed/median_ms: {result.get('median_ms', result.get('elapsed_ms')):.2f} ms | peak_rss: {result['peak_rss_mb']:.1f} MB")


if __name__ == "__main__":
    main()

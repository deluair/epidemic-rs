"""Zero-extra-crate Python wrapper for the compiled pure-Rust ``epidemic`` CLI.

Wraps the ``epidemic-cli`` binary (compiled executable ``epidemic``) with
automatic CSV/JSON marshaling and NumPy ``ndarray`` return types, using only
the Python standard library and NumPy.

Quickstart
----------
Build the Rust binary once from the repository root::

    cargo build --release

Then call any epidemiological-economic estimator directly from Python:

>>> import numpy as np
>>> import epidemic_py as ep
>>> ngm = ep.ngm(r0=2.5)
>>> round(ngm["spectral_radius_r0"], 10)
2.5
>>> isinstance(ngm["right_perron_eigenvector"], np.ndarray)
True
>>> ngm["right_perron_eigenvector"].shape
(16,)
>>> round(float(ngm["right_perron_eigenvector"].sum()), 10)
1.0
>>> ert = ep.ert(horizon=60)
>>> ert["horizon_weeks"] == 60.0 and ert["max_euler_residual"] < 1e-10
True
>>> cases = np.round(20.0 * np.exp(0.06 * np.arange(45)))
>>> est = ep.estimate(cases, threads=2)
>>> est["schema"]
'incidence_series'
>>> est["epiestim"]["last_rt_mean"] > 1.0
True
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "EpidemicCLIError",
    "EpidemicEngine",
    "bench",
    "epiestim",
    "ert",
    "estimate",
    "find_epidemic_binary",
    "info",
    "ngm",
    "parity",
    "seir",
    "seirv",
    "sir",
    "vaccine_opt",
]

PathLike = str | os.PathLike[str]
ArrayLike = np.ndarray | Sequence[float]
TableLike = PathLike | Mapping[str, Any] | Sequence[Mapping[str, Any]] | Any


class EpidemicCLIError(RuntimeError):
    """Raised when the underlying ``epidemic`` Rust CLI exits with an error."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        cmd: Sequence[str],
        stderr: str = "",
        stdout: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.cmd = list(cmd)
        self.stderr = stderr
        self.stdout = stdout


def _candidate_binary_names() -> tuple[str, ...]:
    if os.name == "nt":
        return ("epidemic.exe", "epidemic-cli.exe", "epidemic", "epidemic-cli")
    return ("epidemic", "epidemic-cli")


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_epidemic_binary(binary: PathLike | None = None) -> Path:
    """Locate the compiled ``epidemic`` binary from ``epidemic-cli``.

    Search order:
    1. Explicit ``binary`` argument.
    2. ``EPIDEMIC_BIN`` environment variable.
    3. Repository ``target/release`` and ``target/debug`` directories.
    4. ``$CARGO_TARGET_DIR/release`` and ``$CARGO_TARGET_DIR/debug``.
    5. ``PATH`` lookup for ``epidemic`` or ``epidemic-cli``.
    """
    if binary is not None:
        p = Path(binary).expanduser().resolve()
        if _is_executable_file(p):
            return p
        raise FileNotFoundError(f"Specified epidemic binary is not executable: {p}")

    env_bin = os.environ.get("EPIDEMIC_BIN")
    if env_bin:
        p = Path(env_bin).expanduser().resolve()
        if _is_executable_file(p):
            return p
        raise FileNotFoundError(f"EPIDEMIC_BIN does not point to an executable: {p}")

    names = _candidate_binary_names()
    repo_root = Path(__file__).resolve().parents[2]
    search_dirs: list[Path] = [
        repo_root / "target" / "release",
        repo_root / "target" / "debug",
        Path.cwd() / "target" / "release",
        Path.cwd() / "target" / "debug",
    ]
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        ct = Path(cargo_target).expanduser()
        search_dirs.extend([ct / "release", ct / "debug"])

    for directory in search_dirs:
        for name in names:
            cand = directory / name
            if _is_executable_file(cand):
                return cand.resolve()

    for name in ("epidemic", "epidemic-cli"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "Could not locate compiled `epidemic` binary. Build it with "
        "`cargo build --release` or set the EPIDEMIC_BIN environment variable."
    )


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _convert_json_value(value: Any) -> Any:
    """Convert parsed JSON into Python dicts/scalars with NumPy array leaves.

    - Homogeneous numeric arrays become 1D ``np.ndarray`` (``dtype=np.float64``).
    - Lists of uniform scalar-valued objects (e.g., ``epiestim.windows``,
      ``sir_rk45.checkpoints``, ``ert_macro_250w.checkpoints``) become
      columnar ``dict[str, np.ndarray]`` mappings for vectorized analysis.
    """
    if isinstance(value, dict):
        return {k: _convert_json_value(v) for k, v in value.items()}

    if isinstance(value, list):
        if not value:
            return np.empty(0, dtype=np.float64)

        if all(_is_number(item) for item in value):
            return np.asarray(value, dtype=np.float64)

        if all(isinstance(item, dict) for item in value):
            first_keys = tuple(value[0].keys())
            if first_keys and all(tuple(item.keys()) == first_keys for item in value):
                columnar: dict[str, Any] = {}
                all_scalar_cols = True
                for key in first_keys:
                    col = [item[key] for item in value]
                    if all(_is_number(x) or x is None for x in col):
                        columnar[key] = np.asarray(
                            [np.nan if x is None else float(x) for x in col],
                            dtype=np.float64,
                        )
                    elif all(isinstance(x, str) or x is None for x in col):
                        columnar[key] = np.asarray(
                            ["" if x is None else x for x in col],
                            dtype=object,
                        )
                    else:
                        all_scalar_cols = False
                        break
                if all_scalar_cols:
                    return columnar

        return [_convert_json_value(item) for item in value]

    return value


def _write_incidence_csv(
    cases: ArrayLike,
    dest: Path,
    dates: Sequence[str] | None = None,
    date_col: str = "date",
    cases_col: str = "cases",
) -> Path:
    arr = np.asarray(cases, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Incidence `cases` must be a non-empty 1D numeric array.")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("Incidence `cases` must contain finite non-negative values.")

    if dates is None:
        base = _dt.date(2020, 1, 1)
        date_vals = [(base + _dt.timedelta(days=i)).isoformat() for i in range(arr.size)]
    else:
        date_vals = [str(d) for d in dates]
        if len(date_vals) != arr.size:
            raise ValueError(
                f"Length mismatch: got {len(date_vals)} dates for {arr.size} case counts."
            )

    with dest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([date_col, cases_col])
        for d, c in zip(date_vals, arr):
            writer.writerow([d, f"{float(c):.17g}"])
    return dest


def _write_table_csv(table: TableLike, dest: Path) -> Path:
    """Marshal a path, DataFrame-like object, column dict, or list of row dicts to CSV."""
    if isinstance(table, (str, os.PathLike)):
        p = Path(table)
        if not p.is_file():
            raise FileNotFoundError(f"Input CSV file not found: {p}")
        return p

    # Duck-typed pandas/polars DataFrame support without importing either package.
    if hasattr(table, "to_csv") and callable(table.to_csv):
        try:
            table.to_csv(dest, index=False)
        except TypeError:
            table.to_csv(dest)
        return dest
    if hasattr(table, "write_csv") and callable(table.write_csv):
        table.write_csv(dest)
        return dest

    if isinstance(table, Mapping):
        cols = list(table.keys())
        if not cols:
            raise ValueError("Table mapping must have at least one column.")
        col_lists = [list(np.asarray(table[c]).tolist()) for c in cols]
        n_rows = len(col_lists[0])
        if any(len(cl) != n_rows for cl in col_lists):
            raise ValueError("All columns in table mapping must have equal length.")
        with dest.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(cols)
            for row_idx in range(n_rows):
                writer.writerow(
                    [
                        f"{float(v):.17g}" if _is_number(v) else str(v)
                        for v in (col_lists[c_idx][row_idx] for c_idx in range(len(cols)))
                    ]
                )
        return dest

    if (
        isinstance(table, Sequence)
        and not isinstance(table, (str, bytes))
        and len(table) > 0
        and isinstance(table[0], Mapping)
    ):
        cols = list(table[0].keys())
        with dest.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(cols)
            for row in table:
                writer.writerow(
                    [
                        f"{float(row[c]):.17g}" if _is_number(row[c]) else str(row[c])
                        for c in cols
                    ]
                )
        return dest

    raise TypeError(
        "Expected a CSV file path, 1D incidence array, DataFrame, column dict, "
        "or sequence of row dicts."
    )


def _write_contact_matrix_csv(contacts: PathLike | np.ndarray | Sequence[Sequence[float]], dest: Path) -> Path:
    if isinstance(contacts, (str, os.PathLike)):
        p = Path(contacts)
        if not p.is_file():
            raise FileNotFoundError(f"Contact matrix CSV file not found: {p}")
        return p

    mat = np.asarray(contacts, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
        raise ValueError(f"Contact matrix must be a non-empty square 2D array; got shape {mat.shape}.")
    if not np.all(np.isfinite(mat)) or np.any(mat < 0.0):
        raise ValueError("Contact matrix entries must be finite and non-negative.")

    with dest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        for row in mat:
            writer.writerow([f"{float(x):.17g}" for x in row])
    return dest


def _marshal_data_arg(
    data: TableLike | ArrayLike,
    dest: Path,
    *,
    dates: Sequence[str] | None = None,
    date_col: str = "date",
    cases_col: str = "cases",
) -> Path:
    if isinstance(data, (str, os.PathLike)):
        p = Path(data)
        if not p.is_file():
            raise FileNotFoundError(f"Input CSV file not found: {p}")
        return p
    if isinstance(data, Mapping) or hasattr(data, "to_csv") or hasattr(data, "write_csv"):
        return _write_table_csv(data, dest)
    if isinstance(data, Sequence) and len(data) > 0 and isinstance(data[0], Mapping):
        return _write_table_csv(data, dest)
    return _write_incidence_csv(data, dest, dates=dates, date_col=date_col, cases_col=cases_col)


def _format_flag_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.17g}"
    return str(value)


class EpidemicEngine:
    """High-level Python interface to the compiled pure-Rust ``epidemic`` CLI.

    Parameters
    ----------
    binary:
        Optional explicit path to the compiled ``epidemic`` executable.
        Defaults to automatic discovery via :func:`find_epidemic_binary`.
    threads:
        Default worker thread count passed to parallel subcommands
        (``0`` lets Rust use all logical CPU cores).
    """

    def __init__(self, binary: PathLike | None = None, threads: int = 0) -> None:
        self.binary: Path = find_epidemic_binary(binary)
        self.threads: int = int(threads)

    def _effective_threads(self, threads: int | None) -> int:
        return self.threads if threads is None else int(threads)

    def run(
        self,
        subcommand: str,
        flags: Mapping[str, Any] | None = None,
        *,
        parse_json: bool = True,
        convert_numpy: bool = True,
    ) -> Any:
        """Execute an arbitrary ``epidemic`` CLI subcommand and return parsed output."""
        cmd: list[str] = [str(self.binary), subcommand]
        with tempfile.TemporaryDirectory(prefix="epidemic_py_") as tmp_dir:
            out_path = Path(tmp_dir) / "output.json"
            flag_map = dict(flags) if flags is not None else {}
            use_output_file = parse_json and "output" not in flag_map
            if use_output_file:
                flag_map["output"] = str(out_path)

            for key, val in flag_map.items():
                if val is None:
                    continue
                cli_key = key if key.startswith("--") else f"--{key.replace('_', '-')}"
                cmd.extend([cli_key, _format_flag_value(val)])

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                err_msg = proc.stderr.strip() or proc.stdout.strip() or "unknown CLI error"
                raise EpidemicCLIError(
                    f"`epidemic {subcommand}` failed (exit {proc.returncode}): {err_msg}",
                    returncode=proc.returncode,
                    cmd=cmd,
                    stderr=proc.stderr,
                    stdout=proc.stdout,
                )

            if not parse_json:
                return proc.stdout

            json_text = (
                out_path.read_text(encoding="utf-8")
                if use_output_file and out_path.is_file()
                else proc.stdout
            )
            parsed = json.loads(json_text)
            return _convert_json_value(parsed) if convert_numpy else parsed

    def info(self) -> str:
        """Return compiled defaults and POLYMOD 16-age-group metadata."""
        return str(self.run("info", parse_json=False))

    def estimate(
        self,
        data: TableLike | ArrayLike | None = None,
        *,
        dates: Sequence[str] | None = None,
        cases_col: str | None = None,
        demographics: TableLike | None = None,
        contacts: PathLike | np.ndarray | Sequence[Sequence[float]] | None = None,
        r0: float | None = None,
        population: float | None = None,
        mean_si: float | None = None,
        std_si: float | None = None,
        window: int | None = None,
        horizon: int | None = None,
        days: int | None = None,
        trajectories: int | None = None,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end epidemiological-economic estimation via ``epidemic estimate``.

        ``data`` may be a 1D NumPy array / sequence of daily case counts, a
        demographics table (dict/DataFrame/list of dicts), a path to a CSV
        (incidence, age demographics, or CDC USALEEP/PLACES), or ``None`` for
        canonical built-in 16-group US POLYMOD estimation.
        """
        with tempfile.TemporaryDirectory(prefix="epidemic_py_in_") as tmp_dir:
            tmp = Path(tmp_dir)
            flags: dict[str, Any] = {
                "threads": self._effective_threads(threads),
                "cases-col": cases_col,
                "r0": r0,
                "population": population,
                "mean-si": mean_si,
                "std-si": std_si,
                "window": window,
                "horizon": horizon,
                "days": days,
                "trajectories": trajectories,
            }
            if data is not None:
                flags["input"] = str(
                    _marshal_data_arg(
                        data,
                        tmp / "input.csv",
                        dates=dates,
                        cases_col=cases_col or "cases",
                    )
                )
            if demographics is not None:
                flags["demographics"] = str(
                    _write_table_csv(demographics, tmp / "demographics.csv")
                )
            if contacts is not None:
                flags["contacts"] = str(
                    _write_contact_matrix_csv(contacts, tmp / "contacts.csv")
                )
            return self.run("estimate", flags)

    def sir(
        self,
        *,
        beta: float = 0.35,
        gamma: float = 0.14,
        population: float = 1_000_000.0,
        i0: float = 100.0,
        days: int = 180,
    ) -> dict[str, Any]:
        """Simulate homogeneous SIR trajectory with adaptive Dormand-Prince RK45."""
        return self.run(
            "sir",
            {
                "beta": beta,
                "gamma": gamma,
                "population": population,
                "i0": i0,
                "days": days,
            },
        )

    def seir(
        self,
        *,
        beta: float = 0.35,
        sigma: float = 0.20,
        gamma: float = 0.14,
        population: float = 1_000_000.0,
        i0: float = 100.0,
        days: int = 240,
    ) -> dict[str, Any]:
        """Simulate homogeneous SEIR trajectory with adaptive Dormand-Prince RK45."""
        return self.run(
            "seir",
            {
                "beta": beta,
                "sigma": sigma,
                "gamma": gamma,
                "population": population,
                "i0": i0,
                "days": days,
            },
        )

    def seirv(
        self,
        *,
        demographics: TableLike | None = None,
        contacts: PathLike | np.ndarray | Sequence[Sequence[float]] | None = None,
        population: float | None = None,
        r0: float = 2.5,
        sigma: float | None = None,
        gamma: float | None = None,
        ve_s: float | None = None,
        ve_i: float | None = None,
        ve_d: float | None = None,
        waning_v: float | None = None,
        waning_r: float | None = None,
        init_infected_frac: float | None = None,
        days: int = 365,
        trajectories: int = 1,
        seed: int | None = None,
        threads: int | None = None,
        q_log_sd: float | None = None,
        sigma_log_sd: float | None = None,
        gamma_log_sd: float | None = None,
        ifr_log_sd: float | None = None,
        ve_s_sd: float | None = None,
    ) -> dict[str, Any]:
        """Run age-stratified POLYMOD SEIR-V single simulation or uncertainty ensemble."""
        with tempfile.TemporaryDirectory(prefix="epidemic_py_seirv_") as tmp_dir:
            tmp = Path(tmp_dir)
            flags: dict[str, Any] = {
                "population": population,
                "r0": r0,
                "sigma": sigma,
                "gamma": gamma,
                "ve-s": ve_s,
                "ve-i": ve_i,
                "ve-d": ve_d,
                "waning-v": waning_v,
                "waning-r": waning_r,
                "init-infected-frac": init_infected_frac,
                "days": days,
                "trajectories": trajectories,
                "seed": seed,
                "threads": self._effective_threads(threads) if trajectories > 1 else None,
                "q-log-sd": q_log_sd,
                "sigma-log-sd": sigma_log_sd,
                "gamma-log-sd": gamma_log_sd,
                "ifr-log-sd": ifr_log_sd,
                "ve-s-sd": ve_s_sd,
            }
            if demographics is not None:
                flags["demographics"] = str(
                    _write_table_csv(demographics, tmp / "demographics.csv")
                )
            if contacts is not None:
                flags["contacts"] = str(
                    _write_contact_matrix_csv(contacts, tmp / "contacts.csv")
                )
            return self.run("seirv", flags)

    def ngm(
        self,
        *,
        demographics: TableLike | None = None,
        contacts: PathLike | np.ndarray | Sequence[Sequence[float]] | None = None,
        population: float | None = None,
        r0: float = 2.5,
        sigma: float | None = None,
        gamma: float | None = None,
        ve_s: float | None = None,
        ve_i: float | None = None,
        ve_d: float | None = None,
    ) -> dict[str, Any]:
        """Compute exact Next-Generation Matrix R0 and right Perron eigenvector (``np.ndarray``)."""
        with tempfile.TemporaryDirectory(prefix="epidemic_py_ngm_") as tmp_dir:
            tmp = Path(tmp_dir)
            flags: dict[str, Any] = {
                "population": population,
                "r0": r0,
                "sigma": sigma,
                "gamma": gamma,
                "ve-s": ve_s,
                "ve-i": ve_i,
                "ve-d": ve_d,
            }
            if demographics is not None:
                flags["demographics"] = str(
                    _write_table_csv(demographics, tmp / "demographics.csv")
                )
            if contacts is not None:
                flags["contacts"] = str(
                    _write_contact_matrix_csv(contacts, tmp / "contacts.csv")
                )
            return self.run("ngm", flags)

    def epiestim(
        self,
        cases: TableLike | ArrayLike | None = None,
        *,
        dates: Sequence[str] | None = None,
        date_col: str = "date",
        cases_col: str = "cases",
        days: int | None = None,
        mean_si: float = 4.7,
        std_si: float = 2.9,
        window: int = 7,
        prior_mean: float = 5.0,
        prior_std: float = 5.0,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """Estimate Cori et al. (2013) Bayesian Gamma posterior Rt from daily incidence."""
        with tempfile.TemporaryDirectory(prefix="epidemic_py_epi_") as tmp_dir:
            tmp = Path(tmp_dir)
            flags: dict[str, Any] = {
                "date-col": date_col if cases is not None else None,
                "cases-col": cases_col if cases is not None else None,
                "days": days,
                "mean-si": mean_si,
                "std-si": std_si,
                "window": window,
                "prior-mean": prior_mean,
                "prior-std": prior_std,
                "threads": self._effective_threads(threads),
            }
            if cases is not None:
                flags["input"] = str(
                    _marshal_data_arg(
                        cases,
                        tmp / "incidence.csv",
                        dates=dates,
                        date_col=date_col,
                        cases_col=cases_col,
                    )
                )
            return self.run("epiestim", flags)

    def ert(
        self,
        *,
        horizon: int = 250,
        kappa: float | None = None,
        delta_v: float | None = None,
        tax: float | None = None,
    ) -> dict[str, Any]:
        """Solve Eichenbaum, Rebelo & Trabandt (2021) Epi-Macro equilibrium."""
        return self.run(
            "ert",
            {
                "horizon": horizon,
                "kappa": kappa,
                "delta-v": delta_v,
                "tax": tax,
            },
        )

    def vaccine_opt(
        self,
        *,
        objective: str = "deaths",
        demographics: TableLike | None = None,
        contacts: PathLike | np.ndarray | Sequence[Sequence[float]] | None = None,
        population: float | None = None,
        r0: float = 2.5,
        supply_frac: float = 0.25,
        max_uptake: float = 0.85,
        horizon: float = 365.0,
        ve_s: float | None = None,
        ve_i: float | None = None,
        ve_d: float | None = None,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """Optimize age-targeted vaccine allocation (``deaths|yll|infections|reff``)."""
        with tempfile.TemporaryDirectory(prefix="epidemic_py_vac_") as tmp_dir:
            tmp = Path(tmp_dir)
            flags: dict[str, Any] = {
                "objective": objective,
                "population": population,
                "r0": r0,
                "supply-frac": supply_frac,
                "max-uptake": max_uptake,
                "horizon": horizon,
                "ve-s": ve_s,
                "ve-i": ve_i,
                "ve-d": ve_d,
                "threads": self._effective_threads(threads),
            }
            if demographics is not None:
                flags["demographics"] = str(
                    _write_table_csv(demographics, tmp / "demographics.csv")
                )
            if contacts is not None:
                flags["contacts"] = str(
                    _write_contact_matrix_csv(contacts, tmp / "contacts.csv")
                )
            return self.run("vaccine-opt", flags)

    def parity(
        self,
        data: TableLike | ArrayLike | None = None,
        *,
        dates: Sequence[str] | None = None,
        demographics: TableLike | None = None,
        contacts: PathLike | np.ndarray | Sequence[Sequence[float]] | None = None,
        r0: float | None = None,
        mean_si: float | None = None,
        std_si: float | None = None,
        window: int | None = None,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """Run full 6-pillar parity suite returning NumPy arrays for all trajectories and vectors."""
        with tempfile.TemporaryDirectory(prefix="epidemic_py_parity_") as tmp_dir:
            tmp = Path(tmp_dir)
            flags: dict[str, Any] = {
                "r0": r0,
                "mean-si": mean_si,
                "std-si": std_si,
                "window": window,
                "threads": self._effective_threads(threads),
            }
            if data is not None:
                flags["input"] = str(_marshal_data_arg(data, tmp / "input.csv", dates=dates))
            if demographics is not None:
                flags["demographics"] = str(
                    _write_table_csv(demographics, tmp / "demographics.csv")
                )
            if contacts is not None:
                flags["contacts"] = str(
                    _write_contact_matrix_csv(contacts, tmp / "contacts.csv")
                )
            return self.run("parity", flags)

    def bench(
        self,
        data: TableLike | ArrayLike | None = None,
        *,
        demographics: TableLike | None = None,
        contacts: PathLike | np.ndarray | Sequence[Sequence[float]] | None = None,
        runs: int = 3,
        trajectories: int = 5_000,
        days: int = 365,
        epiestim_days: int = 500,
        ert_horizon: int = 250,
        seed: int | None = None,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """Run cold + warm scale benchmark via ``epidemic bench``."""
        with tempfile.TemporaryDirectory(prefix="epidemic_py_bench_") as tmp_dir:
            tmp = Path(tmp_dir)
            flags: dict[str, Any] = {
                "runs": runs,
                "trajectories": trajectories,
                "days": days,
                "epiestim-days": epiestim_days,
                "ert-horizon": ert_horizon,
                "seed": seed,
                "threads": self._effective_threads(threads),
            }
            if data is not None:
                flags["input"] = str(_marshal_data_arg(data, tmp / "input.csv"))
            if demographics is not None:
                flags["demographics"] = str(
                    _write_table_csv(demographics, tmp / "demographics.csv")
                )
            if contacts is not None:
                flags["contacts"] = str(
                    _write_contact_matrix_csv(contacts, tmp / "contacts.csv")
                )
            return self.run("bench", flags)


def _engine(binary: PathLike | None = None) -> EpidemicEngine:
    return EpidemicEngine(binary=binary)


def info(*, binary: PathLike | None = None) -> str:
    """Return compiled defaults and POLYMOD 16-age-group metadata."""
    return _engine(binary).info()


def estimate(
    data: TableLike | ArrayLike | None = None,
    *,
    binary: PathLike | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Module-level wrapper for :meth:`EpidemicEngine.estimate`."""
    return _engine(binary).estimate(data, **kwargs)


def sir(*, binary: PathLike | None = None, **kwargs: Any) -> dict[str, Any]:
    """Module-level wrapper for :meth:`EpidemicEngine.sir`."""
    return _engine(binary).sir(**kwargs)


def seir(*, binary: PathLike | None = None, **kwargs: Any) -> dict[str, Any]:
    """Module-level wrapper for :meth:`EpidemicEngine.seir`."""
    return _engine(binary).seir(**kwargs)


def seirv(*, binary: PathLike | None = None, **kwargs: Any) -> dict[str, Any]:
    """Module-level wrapper for :meth:`EpidemicEngine.seirv`."""
    return _engine(binary).seirv(**kwargs)


def ngm(*, binary: PathLike | None = None, **kwargs: Any) -> dict[str, Any]:
    """Module-level wrapper for :meth:`EpidemicEngine.ngm`."""
    return _engine(binary).ngm(**kwargs)


def epiestim(
    cases: TableLike | ArrayLike | None = None,
    *,
    binary: PathLike | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Module-level wrapper for :meth:`EpidemicEngine.epiestim`."""
    return _engine(binary).epiestim(cases, **kwargs)


def ert(*, binary: PathLike | None = None, **kwargs: Any) -> dict[str, Any]:
    """Module-level wrapper for :meth:`EpidemicEngine.ert`."""
    return _engine(binary).ert(**kwargs)


def vaccine_opt(*, binary: PathLike | None = None, **kwargs: Any) -> dict[str, Any]:
    """Module-level wrapper for :meth:`EpidemicEngine.vaccine_opt`."""
    return _engine(binary).vaccine_opt(**kwargs)


def parity(
    data: TableLike | ArrayLike | None = None,
    *,
    binary: PathLike | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Module-level wrapper for :meth:`EpidemicEngine.parity`."""
    return _engine(binary).parity(data, **kwargs)


def bench(
    data: TableLike | ArrayLike | None = None,
    *,
    binary: PathLike | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Module-level wrapper for :meth:`EpidemicEngine.bench`."""
    return _engine(binary).bench(data, **kwargs)


def _run_example() -> None:
    """Runnable end-to-end showcase for PhD researchers."""
    engine = EpidemicEngine(threads=2)
    print(f"Using binary: {engine.binary}")

    # 1. Exact Next-Generation Matrix R0 and 16-group Perron eigenvector (np.ndarray)
    ngm_res = engine.ngm(r0=2.5)
    v = ngm_res["right_perron_eigenvector"]
    print(
        f"NGM R0 = {ngm_res['spectral_radius_r0']:.6f} | "
        f"q = {ngm_res['calibrated_transmissibility_q']:.6f} | "
        f"Perron shape={v.shape}, max_age_idx={int(np.argmax(v))}"
    )

    # 2. Cori et al. (2013) EpiEstim + QMLE directly from a NumPy daily-cases vector
    daily_cases = np.round(25.0 * np.exp(0.055 * np.arange(60)))
    est = engine.estimate(daily_cases)
    print(
        f"EpiEstim last Rt = {est['epiestim']['last_rt_mean']:.4f} "
        f"[95% CrI: {est['epiestim']['last_rt_q025']:.4f}, "
        f"{est['epiestim']['last_rt_q975']:.4f}] | "
        f"QMLE R_hat = {est['renewal_qmle']['r_hat']:.4f} "
        f"(HC1 SE = {est['renewal_qmle']['se_sandwich_hc1']:.4f})"
    )

    # 3. ERT (2021) 250-week Epi-Macro behavioral equilibrium
    ert_res = engine.ert(horizon=250)
    print(
        f"ERT (250w): Peak I = {100.0 * ert_res['peak_infected']:.3f}% | "
        f"Trough C = {ert_res['trough_consumption_pct']:.2f}% | "
        f"Euler res = {ert_res['max_euler_residual']:.2e}"
    )

    # 4. Optimal age-targeted vaccine allocation (25% supply, minimize deaths)
    vac_res = engine.vaccine_opt(objective="deaths", supply_frac=0.25)
    print(
        f"Vaccine Opt (Deaths): No-Vac = {vac_res['no_vaccine_objective']:.1f} | "
        f"Uniform = {vac_res['uniform_objective']:.1f} | "
        f"Optimal = {vac_res['optimal_objective']:.1f} "
        f"(KKT = {vac_res['optimal_kkt_residual']:.2e})"
    )


if __name__ == "__main__":
    import doctest
    import sys

    if "--doctest" in sys.argv:
        failures, attempted = doctest.testmod(verbose=True)
        sys.exit(1 if failures else 0)
    _run_example()

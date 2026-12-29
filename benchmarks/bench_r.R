#!/usr/bin/env Rscript
# Independent R 4.6.2 reference oracle & benchmark for epidemic-rs.
#
# Zero external package installations required; uses only base, stats, utils,
# and data.table::fread() (with automatic utils::read.csv() fallback).
#
# Implements from first principles (matching docs/MATH_SPEC.md and
# benchmarks/bench_python.py to strict IEEE-754 f64 parity):
#   1. Dormand-Prince RK45 (DOPRI5) adaptive ODE solver with Hairer-Norsett-
#      Wanner initial step selection, I-controller step-size control, and exact
#      Shampine (1986) C1 quartic dense output (forward and backward spans).
#   2. SIR, SEIR, and 16-age-group POLYMOD contact-matrix SEIR-V models (single
#      trajectory and chunked column-major vectorized uncertainty ensemble).
#   3. Exact Next-Generation Matrix (NGM) spectral radius (16x16 small-domain
#      and 64x64 large-domain F V^{-1}), Perron eigenvectors, Caswell
#      elasticities, delta-method analytic SE, and post-vaccination Reff grad.
#   4. Cori et al. (2013, EpiEstim) exact discrete shifted-Gamma serial
#      interval, renewal infectiousness convolution, conjugate Gamma posterior
#      R_t mean/SD/quantiles/P(R_t > 1), and renewal Poisson QMLE (HC1 SE).
#   5. Eichenbaum-Rebelo-Trabandt (2021, RFS) Epi-Macro weekly equilibrium via
#      forward-backward shooting with Type-II Anderson acceleration.
#   6. Optimal age-targeted vaccine allocation via exact continuous backward
#      adjoint ODE + O(A log A) capped-simplex projection + multi-start
#      Barzilai-Borwein spectral projected gradient descent.
#
# Writes benchmarks/r_results.json with top-level keys:
#   engine, r_version, parity_metrics, parity_ms, scale_ms_median,
#   scale_runs_ms, scale_n (plus scale_workload, scale_stage_timings_ms,
#   scale_estimates, and epiestim_scale_n).

options(scipen = 0L, digits = 17L)

# ---------------------------------------------------------------------------
# Constants matching docs/MATH_SPEC.md & benchmarks/bench_python.py
# ---------------------------------------------------------------------------

US_AGE_SHARES_16 <- c(
  0.0568, 0.0604, 0.0631, 0.0642, 0.0655, 0.0682, 0.0695, 0.0668,
  0.0628, 0.0604, 0.0627, 0.0642, 0.0638, 0.0558, 0.0462, 0.0696
)

DEFAULT_IFR_16 <- c(
  0.00003, 0.00002, 0.00002, 0.00004, 0.00008, 0.00015, 0.00030, 0.00055,
  0.0010, 0.0018, 0.0035, 0.0065, 0.0125, 0.0240, 0.0480, 0.1150
)

DEFAULT_LE_16 <- c(
  76.5, 71.7, 66.8, 61.9, 57.1, 52.3, 47.6, 42.9,
  38.3, 33.7, 29.2, 24.9, 20.8, 16.9, 13.3, 8.2
)

POLYMOD_RAW_16 <- matrix(c(
  2.35, 1.05, 0.45, 0.28, 0.42, 0.92, 1.38, 1.15, 0.72, 0.45, 0.36, 0.32, 0.28, 0.21, 0.14, 0.10,
  0.95, 5.10, 1.42, 0.42, 0.34, 0.56, 1.18, 1.48, 1.12, 0.62, 0.38, 0.31, 0.26, 0.20, 0.14, 0.09,
  0.38, 1.35, 6.85, 1.55, 0.48, 0.41, 0.68, 1.16, 1.36, 0.95, 0.52, 0.34, 0.25, 0.18, 0.12, 0.08,
  0.24, 0.39, 1.48, 7.20, 1.82, 0.78, 0.66, 0.85, 1.18, 1.15, 0.74, 0.42, 0.26, 0.17, 0.11, 0.07,
  0.38, 0.32, 0.46, 1.75, 4.10, 1.85, 1.15, 0.94, 0.96, 1.05, 0.92, 0.58, 0.32, 0.19, 0.12, 0.08,
  0.84, 0.52, 0.39, 0.75, 1.82, 3.25, 1.78, 1.24, 1.05, 0.96, 0.88, 0.65, 0.38, 0.22, 0.13, 0.09,
  1.26, 1.10, 0.65, 0.64, 1.14, 1.76, 2.95, 1.72, 1.28, 1.04, 0.84, 0.64, 0.44, 0.28, 0.16, 0.10,
  1.04, 1.38, 1.12, 0.82, 0.92, 1.22, 1.70, 2.82, 1.68, 1.22, 0.92, 0.66, 0.46, 0.32, 0.19, 0.12,
  0.65, 1.05, 1.30, 1.14, 0.95, 1.04, 1.26, 1.66, 2.65, 1.58, 1.12, 0.78, 0.48, 0.34, 0.22, 0.15,
  0.41, 0.58, 0.92, 1.12, 1.04, 0.95, 1.02, 1.20, 1.56, 2.42, 1.48, 0.98, 0.58, 0.36, 0.24, 0.18,
  0.33, 0.36, 0.50, 0.72, 0.91, 0.87, 0.83, 0.91, 1.10, 1.46, 2.25, 1.35, 0.78, 0.45, 0.28, 0.21,
  0.30, 0.29, 0.33, 0.41, 0.57, 0.64, 0.63, 0.65, 0.77, 0.97, 1.34, 1.98, 1.12, 0.62, 0.35, 0.25,
  0.26, 0.25, 0.24, 0.26, 0.32, 0.38, 0.44, 0.46, 0.48, 0.58, 0.78, 1.12, 1.75, 0.95, 0.52, 0.34,
  0.20, 0.19, 0.18, 0.17, 0.19, 0.22, 0.28, 0.32, 0.34, 0.36, 0.45, 0.62, 0.95, 1.52, 0.84, 0.48,
  0.14, 0.14, 0.12, 0.11, 0.12, 0.13, 0.16, 0.19, 0.22, 0.24, 0.28, 0.35, 0.52, 0.84, 1.28, 0.72,
  0.10, 0.09, 0.08, 0.07, 0.08, 0.09, 0.10, 0.12, 0.15, 0.18, 0.21, 0.25, 0.34, 0.48, 0.72, 1.35
), nrow = 16L, ncol = 16L, byrow = TRUE)

# ---------------------------------------------------------------------------
# Path resolution, CSV reading & minimal base-R JSON serializer
# ---------------------------------------------------------------------------

resolve_repo_root <- function() {
  if (dir.exists(file.path(".", "benchmarks", "data"))) {
    return(normalizePath(".", winslash = "/", mustWork = TRUE))
  }
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_flag <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_flag) > 0L) {
    script_path <- sub("^--file=", "", file_flag[1L])
    script_dir <- dirname(normalizePath(script_path, winslash = "/", mustWork = TRUE))
    if (dir.exists(file.path(script_dir, "data"))) {
      return(normalizePath(file.path(script_dir, ".."), winslash = "/", mustWork = TRUE))
    }
  }
  if (dir.exists(file.path("..", "benchmarks", "data"))) {
    return(normalizePath("..", winslash = "/", mustWork = TRUE))
  }
  stop("Could not locate benchmarks/data directory relative to repo root.")
}

read_csv_fast <- function(path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fread(path, data.table = FALSE, showProgress = FALSE)
  } else {
    utils::read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  }
}

load_incidence_csv <- function(path) {
  df <- read_csv_fast(path)
  nms <- names(df)
  if (length(nms) == 0L) stop(paste("Empty CSV header in", path))
  candidates <- c("cases", "incidence", "new_cases", "daily_cases", "I", "count")
  case_col <- NULL
  for (cand in candidates) {
    hit <- which(tolower(nms) == tolower(cand))
    if (length(hit) > 0L) {
      case_col <- nms[hit[1L]]
      break
    }
  }
  if (is.null(case_col)) {
    case_col <- if (length(nms) >= 2L) nms[2L] else nms[1L]
  }
  as.numeric(df[[case_col]])
}

load_demographics_csv <- function(path = NULL, total_pop = 1000000.0) {
  if (is.null(path) || !file.exists(path)) {
    return(list(
      population = US_AGE_SHARES_16 * total_pop,
      susceptibility = rep(1.0, 16L),
      ifr = DEFAULT_IFR_16,
      life_exp = DEFAULT_LE_16
    ))
  }
  df <- read_csv_fast(path)
  nms <- names(df)
  susc <- if ("susceptibility" %in% nms) as.numeric(df[["susceptibility"]]) else rep(1.0, nrow(df))
  le <- if ("remaining_life_expectancy" %in% nms) as.numeric(df[["remaining_life_expectancy"]]) else numeric(nrow(df))
  list(
    population = as.numeric(df[["population"]]),
    susceptibility = susc,
    ifr = as.numeric(df[["ifr"]]),
    life_exp = le
  )
}

json_escape <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_scalar_num <- function(x) {
  if (length(x) != 1L || is.na(x) || !is.finite(x)) return("null")
  if (is.integer(x)) return(sprintf("%d", x))
  sprintf("%.17g", as.numeric(x))
}

to_json <- function(x, indent = 0L) {
  if (is.null(x)) return("null")
  if (is.logical(x)) {
    if (length(x) == 1L) {
      if (is.na(x)) return("null")
      return(if (x) "true" else "false")
    }
    vals <- ifelse(is.na(x), "null", ifelse(x, "true", "false"))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.character(x)) {
    if (length(x) == 1L) {
      if (is.na(x)) return("null")
      return(json_escape(x))
    }
    vals <- vapply(x, function(s) if (is.na(s)) "null" else json_escape(s), character(1L))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.integer(x)) {
    if (length(x) == 1L) return(if (is.na(x)) "null" else sprintf("%d", x))
    vals <- ifelse(is.na(x), "null", sprintf("%d", x))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.numeric(x)) {
    if (length(x) == 1L) return(json_scalar_num(x))
    vals <- ifelse(is.na(x) | !is.finite(x), "null", sprintf("%.17g", as.numeric(x)))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.list(x)) {
    n <- length(x)
    if (n == 0L) {
      return(if (is.null(names(x))) "[]" else "{}")
    }
    pad_in <- strrep("  ", indent + 1L)
    pad_out <- strrep("  ", indent)
    nms <- names(x)
    if (!is.null(nms)) {
      parts <- vapply(seq_len(n), function(k) {
        paste0(pad_in, json_escape(nms[k]), ": ", to_json(x[[k]], indent + 1L))
      }, character(1L))
      return(paste0("{\n", paste(parts, collapse = ",\n"), "\n", pad_out, "}"))
    } else {
      parts <- vapply(seq_len(n), function(k) {
        paste0(pad_in, to_json(x[[k]], indent + 1L))
      }, character(1L))
      return(paste0("[\n", paste(parts, collapse = ",\n"), "\n", pad_out, "]"))
    }
  }
  stop(paste("Unsupported JSON type:", paste(class(x), collapse = ",")))
}

# ---------------------------------------------------------------------------
# 1. Exact Dormand-Prince RK45 (DOPRI5) with Shampine (1986) Dense Output
# ---------------------------------------------------------------------------

DP_C2 <- 1.0 / 5.0
DP_C3 <- 3.0 / 10.0
DP_C4 <- 4.0 / 5.0
DP_C5 <- 8.0 / 9.0

DP_A21 <- 1.0 / 5.0
DP_A31 <- 3.0 / 40.0
DP_A32 <- 9.0 / 40.0
DP_A41 <- 44.0 / 45.0
DP_A42 <- -56.0 / 15.0
DP_A43 <- 32.0 / 9.0
DP_A51 <- 19372.0 / 6561.0
DP_A52 <- -25360.0 / 2187.0
DP_A53 <- 64448.0 / 6561.0
DP_A54 <- -212.0 / 729.0
DP_A61 <- 9017.0 / 3168.0
DP_A62 <- -355.0 / 33.0
DP_A63 <- 46732.0 / 5247.0
DP_A64 <- 49.0 / 176.0
DP_A65 <- -5103.0 / 18656.0

DP_B1 <- 35.0 / 384.0
DP_B3 <- 500.0 / 1113.0
DP_B4 <- 125.0 / 192.0
DP_B5 <- -2187.0 / 6784.0
DP_B6 <- 11.0 / 84.0

DP_E1 <- 71.0 / 57600.0
DP_E3 <- -71.0 / 16695.0
DP_E4 <- 71.0 / 1920.0
DP_E5 <- -17253.0 / 339200.0
DP_E6 <- 22.0 / 525.0
DP_E7 <- -1.0 / 40.0

# Shampine (1986) C1 quartic dense output matrix P (rows 1,3,4,5,6,7; row 2 = 0)
DP_P12 <- -8048581381.0 / 2820520608.0
DP_P13 <- 8663915743.0 / 2820520608.0
DP_P14 <- -12715105075.0 / 11282082432.0

DP_P32 <- 131558114200.0 / 32700410799.0
DP_P33 <- -68118460800.0 / 10900136933.0
DP_P34 <- 87487479700.0 / 32700410799.0

DP_P42 <- -1754552775.0 / 470086768.0
DP_P43 <- 14199869525.0 / 1410260304.0
DP_P44 <- -10690763975.0 / 1880347072.0

DP_P52 <- 127303824393.0 / 49829197408.0
DP_P53 <- -318862633887.0 / 49829197408.0
DP_P54 <- 701980252875.0 / 199316789632.0

DP_P62 <- -282668133.0 / 205662961.0
DP_P63 <- 2019193451.0 / 616988883.0
DP_P64 <- -1453857185.0 / 822651844.0

DP_P72 <- 40617522.0 / 29380423.0
DP_P73 <- -110615467.0 / 29380423.0
DP_P74 <- 69997945.0 / 29380423.0

dopri5_solve <- function(
  rhs,
  t0,
  t1,
  y0,
  t_eval = NULL,
  rtol = 1e-9,
  atol = 1e-11,
  max_steps = 100000L,
  dense_output = FALSE
) {
  d <- length(y0)
  eps <- .Machine$double.eps
  if (t0 == t1) {
    return(list(
      t = t0,
      y = matrix(y0, nrow = d, ncol = 1L),
      n_fev = 0L,
      sol = NULL
    ))
  }

  direction <- if (t1 >= t0) 1.0 else -1.0
  t_span <- abs(t1 - t0)
  t_curr <- t0
  y_curr <- as.numeric(y0)
  k1 <- rhs(t_curr, y_curr)
  n_fev <- 1L

  # Hairer-Norsett-Wanner initial step size
  sc <- atol + rtol * abs(y_curr)
  d0 <- sqrt(sum((y_curr / sc)^2) / d)
  d1 <- sqrt(sum((k1 / sc)^2) / d)
  if (d0 < 1e-5 || d1 < 1e-5) {
    h0 <- 1e-6
  } else {
    h0 <- 0.01 * (d0 / d1)
  }
  h0 <- min(h0, t_span)
  y1_init <- y_curr + direction * h0 * k1
  f1_init <- rhs(t_curr + direction * h0, y1_init)
  n_fev <- n_fev + 1L
  d2 <- sqrt(sum(((f1_init - k1) / sc)^2) / d) / h0
  max_d12 <- max(d1, d2)
  if (max_d12 <= 1e-15) {
    h1 <- max(1e-6, h0 * 1e-3)
  } else {
    h1 <- (0.01 / max_d12)^0.2
  }
  h_abs <- min(100.0 * h0, h1, t_span)

  has_teval <- !is.null(t_eval)
  if (has_teval) {
    nt <- length(t_eval)
    y_eval <- matrix(0.0, nrow = d, ncol = nt)
    eval_idx <- 1L
    if (t_eval[1L] == t0) {
      y_eval[, 1L] <- y_curr
      eval_idx <- 2L
    }
  } else {
    y_eval <- NULL
    eval_idx <- 1L
    nt <- 0L
  }

  # Optional dense-output segment storage (used by backward adjoint ODE)
  if (dense_output) {
    seg_cap <- 512L
    seg_t0 <- numeric(seg_cap)
    seg_h <- numeric(seg_cap)
    seg_y0 <- vector("list", seg_cap)
    seg_q1 <- vector("list", seg_cap)
    seg_q2 <- vector("list", seg_cap)
    seg_q3 <- vector("list", seg_cap)
    seg_q4 <- vector("list", seg_cap)
    seg_n <- 0L
  }

  safety <- 0.9
  fac_min <- 0.2
  fac_max <- 10.0
  step_rejected <- FALSE
  steps <- 0L

  while (direction * (t1 - t_curr) > 0.0) {
    steps <- steps + 1L
    if (steps > max_steps) stop("DOPRI5 exceeded max_steps.")

    min_step <- 10.0 * eps * max(abs(t_curr), abs(t1))
    if (h_abs < min_step) {
      stop("DOPRI5 step size underflow.")
    }

    rem <- direction * (t1 - t_curr)
    if (h_abs >= rem) {
      h_abs <- rem
      t_next <- t1
    } else {
      t_next <- t_curr + direction * h_abs
    }
    h <- direction * h_abs

    k2 <- rhs(t_curr + DP_C2 * h, y_curr + h * (DP_A21 * k1))
    k3 <- rhs(t_curr + DP_C3 * h, y_curr + h * (DP_A31 * k1 + DP_A32 * k2))
    k4 <- rhs(t_curr + DP_C4 * h, y_curr + h * (DP_A41 * k1 + DP_A42 * k2 + DP_A43 * k3))
    k5 <- rhs(t_curr + DP_C5 * h, y_curr + h * (DP_A51 * k1 + DP_A52 * k2 + DP_A53 * k3 + DP_A54 * k4))
    k6 <- rhs(t_curr + h, y_curr + h * (DP_A61 * k1 + DP_A62 * k2 + DP_A63 * k3 + DP_A64 * k4 + DP_A65 * k5))
    y_new <- y_curr + h * (DP_B1 * k1 + DP_B3 * k3 + DP_B4 * k4 + DP_B5 * k5 + DP_B6 * k6)
    k7 <- rhs(t_next, y_new)
    n_fev <- n_fev + 6L

    if (all(is.finite(y_new)) && all(is.finite(k7))) {
      scale <- atol + rtol * pmax.int(abs(y_curr), abs(y_new))
      err_vec <- h * (DP_E1 * k1 + DP_E3 * k3 + DP_E4 * k4 + DP_E5 * k5 + DP_E6 * k6 + DP_E7 * k7)
      err <- sqrt(sum((err_vec / scale)^2) / d)
    } else {
      err <- Inf
    }

    if (err <= 1.0) {
      # Determine whether we need Shampine quartic coefficients on this step
      need_eval <- has_teval && (eval_idx <= nt) && (direction * (t_eval[eval_idx] - t_next) <= 0.0)
      if (need_eval || dense_output) {
        q2 <- DP_P12 * k1 + DP_P32 * k3 + DP_P42 * k4 + DP_P52 * k5 + DP_P62 * k6 + DP_P72 * k7
        q3 <- DP_P13 * k1 + DP_P33 * k3 + DP_P43 * k4 + DP_P53 * k5 + DP_P63 * k6 + DP_P73 * k7
        q4 <- DP_P14 * k1 + DP_P34 * k3 + DP_P44 * k4 + DP_P54 * k5 + DP_P64 * k6 + DP_P74 * k7

        if (need_eval) {
          while (eval_idx <= nt && direction * (t_eval[eval_idx] - t_next) <= 0.0) {
            tq <- t_eval[eval_idx]
            if (tq == t_next) {
              y_eval[, eval_idx] <- y_new
            } else {
              th <- (tq - t_curr) / h
              y_eval[, eval_idx] <- y_curr + h * th * (k1 + th * (q2 + th * (q3 + th * q4)))
            }
            eval_idx <- eval_idx + 1L
          }
        }

        if (dense_output) {
          seg_n <- seg_n + 1L
          if (seg_n > seg_cap) {
            seg_cap <- seg_cap * 2L
            length(seg_t0) <- seg_cap
            length(seg_h) <- seg_cap
            length(seg_y0) <- seg_cap
            length(seg_q1) <- seg_cap
            length(seg_q2) <- seg_cap
            length(seg_q3) <- seg_cap
            length(seg_q4) <- seg_cap
          }
          seg_t0[seg_n] <- t_curr
          seg_h[seg_n] <- h
          seg_y0[[seg_n]] <- y_curr
          seg_q1[[seg_n]] <- k1
          seg_q2[[seg_n]] <- q2
          seg_q3[[seg_n]] <- q3
          seg_q4[[seg_n]] <- q4
        }
      }

      if (err == 0.0) {
        fac <- fac_max
      } else {
        fac <- min(fac_max, max(fac_min, safety * (err^(-0.2))))
      }
      if (step_rejected) {
        fac <- min(1.0, fac)
      }
      h_abs <- h_abs * fac
      step_rejected <- FALSE
      t_curr <- t_next
      y_curr <- y_new
      k1 <- k7
    } else {
      fac <- max(fac_min, safety * (err^(-0.2)))
      h_abs <- h_abs * min(1.0, fac)
      step_rejected <- TRUE
    }
  }

  # Build callable dense-output interpolant (supports forward-built trajectories)
  sol_fn <- NULL
  if (dense_output) {
    seg_t0 <- seg_t0[seq_len(seg_n)]
    seg_h <- seg_h[seq_len(seg_n)]
    seg_y0 <- seg_y0[seq_len(seg_n)]
    seg_q1 <- seg_q1[seq_len(seg_n)]
    seg_q2 <- seg_q2[seq_len(seg_n)]
    seg_q3 <- seg_q3[seq_len(seg_n)]
    seg_q4 <- seg_q4[seq_len(seg_n)]
    seg_t1 <- seg_t0 + seg_h
    if (direction > 0.0) {
      breaks <- c(seg_t0[1L], seg_t1)
      sol_fn <- function(t_q) {
        idx <- findInterval(t_q, breaks, rightmost.closed = TRUE)
        if (idx < 1L) idx <- 1L
        if (idx > seg_n) idx <- seg_n
        th <- (t_q - seg_t0[idx]) / seg_h[idx]
        if (th < 0.0) th <- 0.0
        if (th > 1.0) th <- 1.0
        seg_y0[[idx]] + seg_h[idx] * th * (
          seg_q1[[idx]] + th * (seg_q2[[idx]] + th * (seg_q3[[idx]] + th * seg_q4[[idx]]))
        )
      }
    } else {
      # Reverse segment order for increasing findInterval breakpoints
      rev_idx <- seq.int(seg_n, 1L, by = -1L)
      rt0 <- seg_t0[rev_idx]
      rt1 <- seg_t1[rev_idx]
      rh <- seg_h[rev_idx]
      ry0 <- seg_y0[rev_idx]
      rq1 <- seg_q1[rev_idx]
      rq2 <- seg_q2[rev_idx]
      rq3 <- seg_q3[rev_idx]
      rq4 <- seg_q4[rev_idx]
      breaks <- c(rt1[1L], rt0)
      sol_fn <- function(t_q) {
        idx <- findInterval(t_q, breaks, rightmost.closed = TRUE)
        if (idx < 1L) idx <- 1L
        if (idx > seg_n) idx <- seg_n
        th <- (t_q - rt0[idx]) / rh[idx]
        if (th < 0.0) th <- 0.0
        if (th > 1.0) th <- 1.0
        ry0[[idx]] + rh[idx] * th * (
          rq1[[idx]] + th * (rq2[[idx]] + th * (rq3[[idx]] + th * rq4[[idx]]))
        )
      }
    }
  }

  if (has_teval) {
    list(t = t_eval, y = y_eval, y_end = y_curr, n_fev = n_fev, sol = sol_fn)
  } else {
    list(t = c(t0, t1), y = cbind(y0, y_curr), y_end = y_curr, n_fev = n_fev, sol = sol_fn)
  }
}

# ---------------------------------------------------------------------------
# 2. Compartmental Models: SIR, SEIR & 16-Age-Group POLYMOD SEIR-V + NGM
# ---------------------------------------------------------------------------

reciprocity_adjust <- function(raw_c, pop) {
  (raw_c * pop + t(raw_c * pop)) / (2.0 * pop)
}

build_seirv_params <- function(
  demo,
  target_r0 = 2.5,
  sigma_val = 1.0 / 5.0,
  gamma_val = 1.0 / 7.0,
  ve_s = 0.80,
  ve_i = 0.50,
  ve_d = 0.90,
  init_inf_frac = 1e-4
) {
  pop <- demo$population
  susc <- demo$susceptibility
  ifr <- demo$ifr
  n <- length(pop)
  c_mat <- reciprocity_adjust(POLYMOD_RAW_16, pop)
  sigma <- rep(sigma_val, n)
  gamma <- rep(gamma_val, n)
  k_unit <- (pop * susc) * sweep(c_mat, 2L, pop * gamma, "/")
  rho_unit <- max(Mod(eigen(k_unit, only.values = TRUE)$values))
  q <- target_r0 / rho_unit

  # Column-major n x 8 layout: S, V, E, EV, I, IV, R, D
  y0 <- matrix(0.0, nrow = n, ncol = 8L)
  i0 <- pop * init_inf_frac
  y0[, 1L] <- pop - i0
  y0[, 5L] <- i0

  params <- list(
    n = n,
    population = pop,
    contact_matrix = c_mat,
    q = q,
    susceptibility = susc,
    sigma = sigma,
    gamma = gamma,
    ifr = ifr,
    ve_s = ve_s,
    ve_i = ve_i,
    ve_d = ve_d,
    life_exp = demo$life_exp
  )
  list(params = params, y0 = as.numeric(y0))
}

run_sir_rk45 <- function() {
  beta <- 0.35
  gamma <- 0.14
  pop <- 1000000.0
  r0 <- beta / gamma
  y0 <- c(999900.0, 100.0, 0.0)
  t_eval <- c(0.0, 10.0, 20.0, 30.0, 60.0, 90.0, 180.0)

  rhs <- function(t_val, y) {
    inf <- beta * y[1L] * y[2L] / pop
    rec <- gamma * y[2L]
    c(-inf, inf - rec, rec)
  }

  sol <- dopri5_solve(rhs, 0.0, 180.0, y0, t_eval = t_eval, rtol = 1e-10, atol = 1e-12)
  k <- r0 / pop
  active0 <- y0[1L] + y0[2L]
  s_inf <- stats::uniroot(
    function(s) s - y0[1L] * exp(-k * (active0 - s)),
    interval = c(1e-12, y0[1L]),
    tol = 1e-14
  )$root
  r_inf <- pop - s_inf

  checkpoints <- lapply(seq_along(t_eval), function(j) {
    list(t = t_eval[j], S = sol$y[1L, j], I = sol$y[2L, j], R = sol$y[3L, j])
  })

  list(
    r0 = r0,
    analytical_s_inf = s_inf,
    analytical_r_inf = r_inf,
    n_fev = as.integer(sol$n_fev),
    checkpoints = checkpoints
  )
}

run_seir_rk45 <- function() {
  beta <- 0.42
  sigma <- 0.20
  gamma <- 0.14
  pop <- 1000000.0
  r0 <- beta / gamma
  growth_rate <- 0.5 * (-(sigma + gamma) + sqrt((sigma - gamma)^2 + 4.0 * sigma * gamma * r0))
  y0 <- c(999900.0, 50.0, 50.0, 0.0)
  t_eval <- c(0.0, 10.0, 20.0, 30.0, 60.0, 90.0, 180.0)

  rhs <- function(t_val, y) {
    inf <- beta * y[1L] * y[3L] / pop
    prog <- sigma * y[2L]
    rec <- gamma * y[3L]
    c(-inf, inf - prog, prog - rec, rec)
  }

  sol <- dopri5_solve(rhs, 0.0, 180.0, y0, t_eval = t_eval, rtol = 1e-10, atol = 1e-12)
  nt <- length(t_eval)
  list(
    r0 = r0,
    exact_growth_rate = growth_rate,
    final_s = sol$y[1L, nt],
    final_r = sol$y[4L, nt],
    n_fev = as.integer(sol$n_fev)
  )
}

ngm_small_domain <- function(params, susceptible, vaccinated) {
  eff_v <- (1.0 - params$ve_s) * (1.0 - params$ve_i)
  eff_s <- susceptible + eff_v * vaccinated
  k_s <- (eff_s * params$q * params$susceptibility) *
    sweep(params$contact_matrix, 2L, params$population * params$gamma, "/")

  eig_r <- eigen(k_s, symmetric = FALSE)
  idx_r <- which.max(Mod(eig_r$values))
  v <- Re(eig_r$vectors[, idx_r])
  if (sum(v) < 0.0) v <- -v
  v <- v / sum(abs(v))

  eig_l <- eigen(t(k_s), symmetric = FALSE)
  idx_l <- which.max(Mod(eig_l$values))
  w <- Re(eig_l$vectors[, idx_l])
  dot_wv <- sum(w * v)
  if (dot_wv < 0.0) {
    w <- -w
    dot_wv <- -dot_wv
  }
  w <- w / dot_wv

  rho_rayleigh <- sum(w * as.numeric(k_s %*% v))
  elas <- (k_s / rho_rayleigh) * outer(w, v)
  list(rho = rho_rayleigh, k_s = k_s, v = v, w = w, elas = elas)
}

ngm_large_domain_r0 <- function(params) {
  n <- params$n
  dim_l <- 4L * n
  f_mat <- matrix(0.0, nrow = dim_l, ncol = dim_l)
  v_mat <- matrix(0.0, nrow = dim_l, ncol = dim_l)
  s_a <- params$population
  one_m_vei <- 1.0 - params$ve_i
  m_mat <- (params$q * params$susceptibility) *
    sweep(params$contact_matrix, 2L, params$population, "/")
  block <- s_a * m_mat
  f_mat[1L:n, (2L * n + 1L):(3L * n)] <- block
  f_mat[1L:n, (3L * n + 1L):(4L * n)] <- one_m_vei * block

  idx <- seq_len(n)
  v_mat[cbind(idx, idx)] <- params$sigma
  v_mat[cbind(n + idx, n + idx)] <- params$sigma
  v_mat[cbind(2L * n + idx, idx)] <- -params$sigma
  v_mat[cbind(2L * n + idx, 2L * n + idx)] <- params$gamma
  v_mat[cbind(3L * n + idx, n + idx)] <- -params$sigma
  v_mat[cbind(3L * n + idx, 3L * n + idx)] <- params$gamma

  k_l <- t(solve(t(v_mat), t(f_mat)))
  max(Mod(eigen(k_l, only.values = TRUE)$values))
}

reff_and_gradient <- function(params, s_base, v_base, doses) {
  s_eff <- pmax(s_base - doses, 0.0)
  v_eff <- pmax(v_base + doses, 0.0)
  ngm <- ngm_small_domain(params, s_eff, v_eff)
  ve_comb <- 1.0 - (1.0 - params$ve_s) * (1.0 - params$ve_i)
  scaled_v <- ngm$v / (params$population * params$gamma)
  row_sum <- params$q * params$susceptibility * as.numeric(params$contact_matrix %*% scaled_v)
  grad <- -ve_comb * ngm$w * row_sum
  list(obj = ngm$rho, grad = grad)
}

seirv_single_rhs_factory <- function(params) {
  n <- params$n
  inv_pop <- 1.0 / params$population
  c_mat <- params$contact_matrix
  q_susc <- params$q * params$susceptibility
  sigma <- params$sigma
  gamma <- params$gamma
  ifr <- params$ifr
  one_m_ifr <- 1.0 - ifr
  one_m_ves <- 1.0 - params$ve_s
  one_m_vei <- 1.0 - params$ve_i
  ifr_v <- (1.0 - params$ve_d) * ifr
  one_m_ifrv <- 1.0 - ifr_v

  idx_s <- 1L:n
  idx_v <- (n + 1L):(2L * n)
  idx_e <- (2L * n + 1L):(3L * n)
  idx_ev <- (3L * n + 1L):(4L * n)
  idx_i <- (4L * n + 1L):(5L * n)
  idx_iv <- (5L * n + 1L):(6L * n)

  function(t_val, y_flat) {
    s <- y_flat[idx_s]
    v <- y_flat[idx_v]
    e <- y_flat[idx_e]
    ev <- y_flat[idx_ev]
    i <- y_flat[idx_i]
    iv <- y_flat[idx_iv]

    eff_i <- (i + one_m_vei * iv) * inv_pop
    lam <- q_susc * as.numeric(c_mat %*% eff_i)
    inf_s <- lam * s
    inf_v <- one_m_ves * lam * v
    prog_e <- sigma * e
    prog_ev <- sigma * ev
    rem_i <- gamma * i
    rem_iv <- gamma * iv
    c(
      -inf_s,
      -inf_v,
      inf_s - prog_e,
      inf_v - prog_ev,
      prog_e - rem_i,
      prog_ev - rem_iv,
      one_m_ifr * rem_i + one_m_ifrv * rem_iv,
      ifr * rem_i + ifr_v * rem_iv
    )
  }
}

run_seirv_single <- function(params, y0, days) {
  n <- params$n
  pop <- params$population
  total_pop <- sum(pop)
  rhs <- seirv_single_rhs_factory(params)
  t_eval <- as.numeric(0L:days)
  sol <- dopri5_solve(rhs, 0.0, as.numeric(days), y0, t_eval = t_eval, rtol = 1e-9, atol = 1e-11)

  nt <- days + 1L
  max_drift <- 0.0
  inf_series <- numeric(nt)
  deaths_series <- numeric(nt)
  ar_series <- numeric(nt)
  inc_series <- numeric(days)
  inv_pop <- 1.0 / pop
  q_susc <- params$q * params$susceptibility
  c_mat <- params$contact_matrix
  one_m_ves <- 1.0 - params$ve_s
  one_m_vei <- 1.0 - params$ve_i

  for (k in seq_len(nt)) {
    yk <- matrix(sol$y[, k], nrow = n, ncol = 8L)
    mass <- rowSums(yk)
    drift <- max(abs(mass - pop) / pop)
    if (drift > max_drift) max_drift <- drift
    inf_series[k] <- sum(yk[, 5L] + yk[, 6L])
    deaths_series[k] <- sum(yk[, 8L])
    uninf <- sum(yk[, 1L] + yk[, 2L])
    ar_series[k] <- min(max((total_pop - uninf) / total_pop, 0.0), 1.0)
    if (k <= days) {
      eff_i <- (yk[, 5L] + one_m_vei * yk[, 6L]) * inv_pop
      lam <- q_susc * as.numeric(c_mat %*% eff_i)
      inc_series[k] <- max(sum(lam * (yk[, 1L] + one_m_ves * yk[, 2L])), 0.0)
    }
  }

  cp_days <- c(0L, 30L, 60L, 90L, 180L, as.integer(days))
  checkpoints <- lapply(cp_days, function(d) {
    idx <- d + 1L
    list(
      day = as.integer(d),
      infectious = inf_series[idx],
      cumulative_deaths = deaths_series[idx],
      attack_rate = ar_series[idx]
    )
  })

  list(
    summary = list(
      final_attack_rate = ar_series[nt],
      final_deaths = deaths_series[nt],
      peak_infectious = max(inf_series),
      max_conservation_drift = max_drift,
      n_fev = as.integer(sol$n_fev),
      checkpoints = checkpoints
    ),
    incidence = inc_series
  )
}

# Column-major batched power iteration exploiting scalar per-trajectory gamma multiplier
# (K_S[m] v = row_scale[m] * (C_base %*% v) where C_base = C / (pop * gamma_base)).
batched_reff_step <- function(c_base, row_scale, v_state) {
  n <- nrow(v_state)
  bs <- ncol(v_state)
  converged <- rep(FALSE, bs)
  rho <- numeric(bs)
  for (iter in seq_len(48L)) {
    active_idx <- which(!converged)
    if (length(active_idx) == 0L) break
    va <- v_state[, active_idx, drop = FALSE]
    wa <- row_scale[, active_idx, drop = FALSE] * (c_base %*% va)
    norm1 <- colSums(abs(wa))
    zero_mask <- (norm1 == 0.0)
    safe_norm <- ifelse(zero_mask, 1.0, norm1)
    diff_mat <- abs(wa - va * rep(safe_norm, each = n))
    max_res <- diff_mat[1L, ]
    for (ri in 2L:n) {
      max_res <- pmax.int(max_res, diff_mat[ri, ])
    }
    ok <- zero_mask | (max_res <= 1e-11 * pmax.int(safe_norm, 1.0))
    rho[active_idx] <- ifelse(zero_mask, 0.0, norm1)
    wa_norm <- wa * rep(1.0 / safe_norm, each = n)
    keep_idx <- active_idx[!zero_mask]
    if (length(keep_idx) > 0L) {
      v_state[, keep_idx] <- wa_norm[, !zero_mask, drop = FALSE]
    }
    converged[active_idx[ok]] <- TRUE
  }
  if (!all(converged)) {
    for (bi in which(!converged)) {
      k_s <- row_scale[, bi] * c_base
      rho[bi] <- max(Mod(eigen(k_s, only.values = TRUE)$values))
    }
  }
  list(rho = rho, v = v_state)
}

run_seirv_ensemble_chunked <- function(
  params,
  y0_single,
  days,
  trajectories,
  seed = 2026L,
  batch_size = 500L
) {
  set.seed(as.integer(seed))
  n <- params$n
  pop <- params$population
  inv_pop <- 1.0 / pop
  total_pop <- sum(pop)
  c_mat <- params$contact_matrix
  susc <- params$susceptibility
  q_base <- params$q
  sigma_base <- params$sigma
  gamma_base <- params$gamma
  ifr_base <- params$ifr
  ve_s_base <- params$ve_s
  one_m_vei <- 1.0 - params$ve_i
  one_m_ved <- 1.0 - params$ve_d
  nt <- days + 1L
  t_eval <- as.numeric(0L:days)
  c_base <- sweep(c_mat, 2L, pop * gamma_base, "/")

  # Match Rust/Python UncertaintySpec log-normal / normal distributions
  q_all <- q_base * stats::rlnorm(trajectories, 0.0, 0.10)
  sig_mult_all <- stats::rlnorm(trajectories, 0.0, 0.05)
  gam_mult_all <- stats::rlnorm(trajectories, 0.0, 0.05)
  ifr_mult_all <- stats::rlnorm(trajectories, 0.0, 0.10)
  ve_s_all <- pmin(pmax(ve_s_base + stats::rnorm(trajectories, 0.0, 0.05), 0.0), 1.0)

  final_ar <- numeric(trajectories)
  final_deaths <- numeric(trajectories)
  inc_all <- matrix(0.0, nrow = trajectories, ncol = nt)
  inf_all <- matrix(0.0, nrow = trajectories, ncol = nt)
  deaths_all <- matrix(0.0, nrow = trajectories, ncol = nt)
  reff_all <- matrix(0.0, nrow = trajectories, ncol = nt)
  total_fev <- 0

  y0_mat <- matrix(y0_single, nrow = n, ncol = 8L)

  starts <- seq.int(1L, trajectories, by = batch_size)
  for (start in starts) {
    end <- min(start + batch_size - 1L, trajectories)
    bs <- end - start + 1L
    m <- n * bs
    b_idx <- start:end

    q_b <- q_all[b_idx]
    sig_m_b <- sig_mult_all[b_idx]
    gam_m_b <- gam_mult_all[b_idx]
    ifr_m_b <- ifr_mult_all[b_idx]
    one_m_ves_b <- 1.0 - ve_s_all[b_idx]

    q_susc_mat <- outer(susc, q_b)
    sig_mat <- outer(sigma_base, sig_m_b)
    gam_mat <- outer(gamma_base, gam_m_b)
    ifr_mat <- pmin(pmax(outer(ifr_base, ifr_m_b), 0.0), 1.0)
    ifr_v_mat <- one_m_ved * ifr_mat
    one_m_ifr_mat <- 1.0 - ifr_mat
    one_m_ifrv_mat <- 1.0 - ifr_v_mat
    one_m_ves_mat <- matrix(rep(one_m_ves_b, each = n), nrow = n, ncol = bs)
    eff_v_mat <- one_m_ves_mat * one_m_vei
    row_mult_mat <- q_susc_mat * rep(1.0 / gam_m_b, each = n)
    one_m_ves_vec <- as.numeric(one_m_ves_mat)
    sig_vec <- as.numeric(sig_mat)
    gam_vec <- as.numeric(gam_mat)
    ifr_vec <- as.numeric(ifr_mat)
    ifrv_vec <- as.numeric(ifr_v_mat)
    one_m_ifr_vec <- as.numeric(one_m_ifr_mat)
    one_m_ifrv_vec <- as.numeric(one_m_ifrv_mat)

    idx_s <- 1L:m
    idx_v <- (m + 1L):(2L * m)
    idx_e <- (2L * m + 1L):(3L * m)
    idx_ev <- (3L * m + 1L):(4L * m)
    idx_i <- (4L * m + 1L):(5L * m)
    idx_iv <- (5L * m + 1L):(6L * m)
    idx_d <- (7L * m + 1L):(8L * m)

    # Pack initial condition as (n x bs x 8) flattened -> 8 contiguous n x bs blocks
    y0_b <- numeric(8L * m)
    for (c_i in seq_len(8L)) {
      y0_b[((c_i - 1L) * m + 1L):(c_i * m)] <- rep(y0_mat[, c_i], bs)
    }

    rhs_b <- function(t_val, y_flat) {
      s <- y_flat[idx_s]
      v <- y_flat[idx_v]
      e <- y_flat[idx_e]
      ev <- y_flat[idx_ev]
      i <- y_flat[idx_i]
      iv <- y_flat[idx_iv]

      eff_i <- (i + one_m_vei * iv) * inv_pop
      dim(eff_i) <- c(n, bs)
      lam <- as.numeric(q_susc_mat * (c_mat %*% eff_i))
      inf_s <- lam * s
      inf_v <- one_m_ves_vec * lam * v
      prog_e <- sig_vec * e
      prog_ev <- sig_vec * ev
      rem_i <- gam_vec * i
      rem_iv <- gam_vec * iv
      c(
        -inf_s,
        -inf_v,
        inf_s - prog_e,
        inf_v - prog_ev,
        prog_e - rem_i,
        prog_ev - rem_iv,
        one_m_ifr_vec * rem_i + one_m_ifrv_vec * rem_iv,
        ifr_vec * rem_i + ifrv_vec * rem_iv
      )
    }

    sol <- dopri5_solve(rhs_b, 0.0, as.numeric(days), y0_b, t_eval = t_eval, rtol = 1e-9, atol = 1e-11)
    total_fev <- total_fev + as.numeric(sol$n_fev) * bs

    v_pow <- matrix(1.0 / n, nrow = n, ncol = bs)
    for (k in seq_len(nt)) {
      yk <- sol$y[, k]
      s_k <- yk[idx_s]
      v_k <- yk[idx_v]
      i_k <- yk[idx_i]
      iv_k <- yk[idx_iv]
      d_k <- yk[idx_d]
      dim(s_k) <- c(n, bs)
      dim(v_k) <- c(n, bs)
      dim(i_k) <- c(n, bs)
      dim(iv_k) <- c(n, bs)
      dim(d_k) <- c(n, bs)

      eff_i_k <- (i_k + one_m_vei * iv_k) * inv_pop
      lam_k <- q_susc_mat * (c_mat %*% eff_i_k)
      inc_all[b_idx, k] <- colSums(lam_k * (s_k + one_m_ves_mat * v_k))
      inf_all[b_idx, k] <- colSums(i_k + iv_k)
      deaths_all[b_idx, k] <- colSums(d_k)

      row_scale <- (s_k + eff_v_mat * v_k) * row_mult_mat
      pow_out <- batched_reff_step(c_base, row_scale, v_pow)
      v_pow <- pow_out$v
      reff_all[b_idx, k] <- pow_out$rho

      if (k == nt) {
        final_uninf <- colSums(s_k + v_k)
        final_ar[b_idx] <- pmin(pmax((total_pop - final_uninf) / total_pop, 0.0), 1.0)
        final_deaths[b_idx] <- deaths_all[b_idx, nt]
      }
    }
  }

  q7 <- c(0.025, 0.05, 0.25, 0.50, 0.75, 0.95, 0.975)
  qs <- stats::quantile(final_ar, probs = q7, type = 7, names = FALSE)
  invisible(stats::sd(final_ar))
  invisible(stats::sd(final_deaths))
  invisible(stats::quantile(final_deaths, probs = q7, type = 7, names = FALSE))
  for (mat_x in list(inc_all, inf_all, deaths_all, reff_all)) {
    invisible(colMeans(mat_x))
    invisible(apply(mat_x, 2L, stats::sd))
    invisible(apply(mat_x, 2L, stats::quantile, probs = q7, type = 7, names = FALSE))
  }

  list(
    final_attack_rate_mean = mean(final_ar),
    final_attack_rate_q025 = qs[1L],
    final_attack_rate_q975 = qs[7L],
    final_deaths_mean = mean(final_deaths),
    total_fev = as.numeric(total_fev)
  )
}

# ---------------------------------------------------------------------------
# 3. Cori et al. (2013, EpiEstim) Exact Bayesian Gamma Posterior Rt
# ---------------------------------------------------------------------------

discrete_si_gamma <- function(mean_si = 4.7, std_si = 2.9, max_lag = NULL) {
  shifted <- mean_si - 1.0
  shape <- (shifted / std_si)^2
  scale <- (std_si^2) / shifted

  cdf_a <- function(x) if (x <= 0.0) 0.0 else stats::pgamma(x, shape = shape, scale = scale)
  cdf_ap1 <- function(x) if (x <= 0.0) 0.0 else stats::pgamma(x, shape = shape + 1.0, scale = scale)
  sf_a <- function(x) if (x <= 0.0) 1.0 else stats::pgamma(x, shape = shape, scale = scale, lower.tail = FALSE)
  sf_ap1 <- function(x) if (x <= 0.0) 1.0 else stats::pgamma(x, shape = shape + 1.0, scale = scale, lower.tail = FALSE)
  lag_mass <- function(k) {
    if (k - 2.0 > shape * scale) {
      t1 <- -(k * sf_a(k) + (k - 2.0) * sf_a(k - 2.0) - 2.0 * (k - 1.0) * sf_a(k - 1.0))
      t2 <- -shape * scale * (2.0 * sf_ap1(k - 1.0) - sf_ap1(k - 2.0) - sf_ap1(k))
      return(max(0.0, t1 + t2))
    }
    t1 <- k * cdf_a(k) + (k - 2.0) * cdf_a(k - 2.0) - 2.0 * (k - 1.0) * cdf_a(k - 1.0)
    t2 <- shape * scale * (2.0 * cdf_ap1(k - 1.0) - cdf_ap1(k - 2.0) - cdf_ap1(k))
    max(0.0, t1 + t2)
  }

  if (!is.null(max_lag)) {
    weights <- vapply(seq_len(max_lag), lag_mass, numeric(1L))
  } else {
    weights <- numeric(0L)
    cum <- 0.0
    for (k in seq_len(5000L)) {
      wk <- lag_mass(k)
      weights <- c(weights, wk)
      cum <- cum + wk
      if (k > mean_si + 3.0 * std_si && (1.0 - cum) < 1e-12 && wk < 1e-14) {
        break
      }
    }
  }
  weights / sum(weights)
}

run_epiestim <- function(
  cases,
  mean_si = 4.7,
  std_si = 2.9,
  window_size = 7L,
  prior_shape = 1.0,
  prior_rate = 0.2,
  include_full_windows = TRUE
) {
  si <- discrete_si_gamma(mean_si, std_si)
  t_len <- length(cases)
  lam <- numeric(t_len)
  s_len <- length(si)
  # Exact linear convolution without FFT rounding noise
  for (s in seq_len(s_len)) {
    if (s >= t_len) break
    idx <- (s + 1L):t_len
    lam[idx] <- lam[idx] + cases[idx - s] * si[s]
  }

  cs_i <- c(0.0, cumsum(cases))
  cs_l <- c(0.0, cumsum(lam))
  # 0-based t_start = 1 .. t_len - window_size (matching Python/Rust output keys)
  t_starts <- seq.int(1L, t_len - window_size)
  t_ends <- t_starts + window_size - 1L
  win_inc <- cs_i[t_ends + 2L] - cs_i[t_starts + 1L]
  win_inf <- cs_l[t_ends + 2L] - cs_l[t_starts + 1L]

  a_post <- prior_shape + win_inc
  b_post <- prior_rate + win_inf
  rt_mean <- a_post / b_post
  rt_sd <- sqrt(a_post) / b_post
  q025 <- stats::qgamma(0.025, shape = a_post, rate = b_post)
  q05 <- stats::qgamma(0.05, shape = a_post, rate = b_post)
  q25 <- stats::qgamma(0.25, shape = a_post, rate = b_post)
  rt_med <- stats::qgamma(0.50, shape = a_post, rate = b_post)
  q75 <- stats::qgamma(0.75, shape = a_post, rate = b_post)
  q95 <- stats::qgamma(0.95, shape = a_post, rate = b_post)
  q975 <- stats::qgamma(0.975, shape = a_post, rate = b_post)
  prob_gt_one <- stats::pgamma(1.0, shape = a_post, rate = b_post, lower.tail = FALSE)
  invisible(q05 + q25 + q75 + q95)

  out <- list(
    n_days = as.integer(t_len),
    n_windows = as.integer(length(t_starts)),
    si_weights_sum = sum(si),
    si_weights_mean = sum(seq_along(si) * si),
    si_weights_first_20 = as.numeric(si[seq_len(min(20L, length(si)))]),
    last_rt_mean = rt_mean[length(rt_mean)]
  )

  if (include_full_windows) {
    out$windows <- lapply(seq_along(t_starts), function(k) {
      list(
        t_start = as.integer(t_starts[k]),
        t_end = as.integer(t_ends[k]),
        posterior_shape = a_post[k],
        posterior_rate = b_post[k],
        mean = rt_mean[k],
        sd = rt_sd[k],
        q025 = q025[k],
        median = rt_med[k],
        q975 = q975[k],
        prob_gt_one = prob_gt_one[k]
      )
    })

    q_end <- t_len - 1L
    q_start <- if (q_end >= 28L) q_end - 27L else min(1L, max(0L, q_end - 1L))
    if (q_end > q_start) {
      y <- cases[(q_start + 1L):(q_end + 1L)]
      l_w <- lam[(q_start + 1L):(q_end + 1L)]
      n_obs <- length(y)
      sum_i <- sum(y)
      sum_l <- sum(l_w)
      r_hat <- sum_i / sum_l
      mu <- r_hat * l_w
      u <- y - mu
      se_analytic <- sqrt(sum_i) / sum_l
      se_hc1 <- sqrt((n_obs / (n_obs - 1.0)) * sum(u * u)) / sum_l
      pos <- mu > 0.0
      n_pos <- sum(pos)
      chi2 <- sum((u[pos]^2) / mu[pos])
      phi <- if (n_pos >= 2L) chi2 / (n_pos - 1.0) else 1.0
      se_qp <- sqrt(max(phi, 0.0)) * se_analytic
      yp <- y[pos]
      mup <- mu[pos]
      dev <- sum(ifelse(yp > 0.0, 2.0 * (yp * log(yp / pmax(mup, 1e-300)) - (yp - mup)), 2.0 * mup))
      out$renewal_qmle <- list(
        t_start = as.integer(q_start),
        t_end = as.integer(q_end),
        r_hat = r_hat,
        se_analytic = se_analytic,
        se_quasi_poisson = se_qp,
        se_sandwich_hc1 = se_hc1,
        dispersion_phi = phi,
        poisson_deviance = dev
      )
    } else {
      out$renewal_qmle <- NULL
    }
  }

  out
}

# ---------------------------------------------------------------------------
# 4. Eichenbaum-Rebelo-Trabandt (2021) Epi-Macro Equilibrium
# ---------------------------------------------------------------------------

ert_2021_baseline_params <- function(horizon = 250L) {
  beta <- 0.96^(1.0 / 52.0)
  theta <- 1.0 / (28.0^2)
  a <- 39.835
  phi <- 0.8
  exit_rate <- 7.0 / 18.0
  cfr <- 0.005
  pi_d0 <- cfr * exit_rate
  pi_r <- (1.0 - cfr) * exit_rate
  n_ss <- 28.0
  c_s_ss <- a * n_ss
  c_i_ss <- phi * c_s_ss
  r0_sir <- -log(1.0 - 0.60) / 0.60
  beta_tot <- r0_sir * (pi_r + pi_d0)
  list(
    beta = beta,
    theta = theta,
    a = a,
    phi = phi,
    u_bar = 0.0,
    pi1 = (beta_tot / 6.0) / (c_s_ss * c_i_ss),
    pi2 = (beta_tot / 6.0) / (n_ss * n_ss),
    pi3 = (2.0 / 3.0) * beta_tot,
    pi_r = pi_r,
    pi_d0 = pi_d0,
    kappa = 0.0,
    delta_v = 0.0,
    i0 = 0.001,
    horizon = as.integer(horizon)
  )
}

solve_static_labor <- function(a_eff, theta, gam) {
  b <- theta * gam
  disc <- sqrt(b * b + 4.0 * theta * (a_eff^2))
  2.0 * a_eff / (b + disc)
}

solve_susceptible_labor_scalar <- function(a, theta, gam, m_t) {
  if (gam > 0.0 && m_t * gam >= a) return(0.0)
  b <- m_t * a + theta * gam
  diff_v <- m_t * a - theta * gam
  disc <- sqrt(diff_v * diff_v + 4.0 * theta * a * a)
  if (b <= 0.0) {
    max(0.0, (-b + disc) / (2.0 * theta * a))
  } else {
    max(0.0, 2.0 * (a - m_t * gam) / (b + disc))
  }
}

ert_forward_backward <- function(p, mu, n_s_in, gamma_in) {
  h <- p$horizon
  a <- p$a
  phi <- p$phi
  theta <- p$theta
  beta <- p$beta
  pi1 <- p$pi1
  pi2 <- p$pi2
  pi3 <- p$pi3
  pi_r <- p$pi_r
  pi_d0 <- p$pi_d0
  kappa <- p$kappa
  delta_v <- p$delta_v
  gam <- pmax(gamma_in, 0.0)
  one_p_mu <- 1.0 + mu

  n_r <- solve_static_labor(a, theta, gam)
  c_r <- (a * n_r + gam) / one_p_mu
  n_i <- solve_static_labor(phi * a, theta, gam)
  c_i <- (phi * a * n_i + gam) / one_p_mu
  n_s <- pmax(n_s_in, 0.0)
  c_s <- (a * n_s + gam) / one_p_mu

  s <- numeric(h + 1L)
  i <- numeric(h + 1L)
  r <- numeric(h + 1L)
  d <- numeric(h + 1L)
  s[1L] <- 1.0 - p$i0
  i[1L] <- p$i0
  tau <- numeric(h)
  gamma_out <- numeric(h)

  for (t in seq_len(h)) {
    st <- s[t]
    it <- i[t]
    rt <- r[t]
    tau_t <- min(max(pi1 * c_s[t] * (it * c_i[t]) + pi2 * n_s[t] * (it * n_i[t]) + pi3 * it, 0.0), 1.0)
    t_new <- st * tau_t
    pi_d_t <- min(pi_d0 + kappa * it * it, 1.0 - pi_r)
    tau[t] <- tau_t
    s[t + 1L] <- max(st - t_new, 0.0)
    i[t + 1L] <- max(it + t_new - (pi_r + pi_d_t) * it, 0.0)
    r[t + 1L] <- rt + pi_r * it
    d[t + 1L] <- d[t] + pi_d_t * it
    living <- st + it + rt
    gamma_out[t] <- if (living > 0.0) mu[t] * (st * c_s[t] + it * c_i[t] + rt * c_r[t]) / living else 0.0
  }

  n_ss <- 1.0 / sqrt(theta)
  c_ss <- a * n_ss
  u_r_ss <- (p$u_bar + log(c_ss) - 0.5 * theta * n_ss * n_ss) / (1.0 - beta)
  u_i_ss <- (
    p$u_bar + log(phi * c_ss) - 0.5 * theta * n_ss * n_ss + beta * pi_r * u_r_ss
  ) / (1.0 - beta * (1.0 - pi_r - pi_d0))

  u_r <- numeric(h + 1L)
  u_i <- numeric(h + 1L)
  u_s <- numeric(h + 1L)
  u_r[h + 1L] <- u_r_ss
  u_i[h + 1L] <- u_i_ss
  u_s[h + 1L] <- u_r_ss
  n_s_out <- numeric(h)
  m_marg <- numeric(h)

  flow_r <- p$u_bar + log(c_r) - 0.5 * theta * n_r * n_r
  flow_i <- p$u_bar + log(c_i) - 0.5 * theta * n_i * n_i

  for (t in seq.int(h, 1L, by = -1L)) {
    it <- i[t]
    pi_d_t <- min(pi_d0 + kappa * it * it, 1.0 - pi_r)
    u_r[t] <- flow_r[t] + beta * u_r[t + 1L]
    u_i[t] <- flow_i[t] + beta * ((1.0 - pi_r - pi_d_t) * u_i[t + 1L] + pi_r * u_r[t + 1L])
    u_uninf_next <- (1.0 - delta_v) * u_s[t + 1L] + delta_v * u_r[t + 1L]
    delta_next <- beta * (u_uninf_next - u_i[t + 1L])
    m_t <- delta_next * (pi1 * (a / one_p_mu[t]) * (it * c_i[t]) + pi2 * (it * n_i[t]))
    m_marg[t] <- m_t
    ns_opt <- solve_susceptible_labor_scalar(a, theta, gam[t], m_t)
    cs_opt <- (a * ns_opt + gam[t]) / one_p_mu[t]
    tau_opt <- min(max(pi1 * cs_opt * (it * c_i[t]) + pi2 * ns_opt * (it * n_i[t]) + pi3 * it, 0.0), 1.0)
    flow_s <- p$u_bar + log(cs_opt) - 0.5 * theta * ns_opt * ns_opt
    u_s[t] <- flow_s + beta * ((1.0 - tau_opt) * u_uninf_next + tau_opt * u_i[t + 1L])
    n_s_out[t] <- ns_opt
  }

  list(
    s = s, i = i, r = r, d = d, tau = tau,
    c_s = c_s, n_s = n_s, c_i = c_i, n_i = n_i, c_r = c_r, n_r = n_r,
    u_s = u_s, u_i = u_i, u_r = u_r,
    n_s_out = n_s_out, gamma_out = gamma_out, m_marg = m_marg,
    u_r_ss = u_r_ss, c_ss = c_ss, n_ss = n_ss
  )
}

solve_ert <- function(p, mu, tol = 1e-12, max_iter = 2000L, damping = 0.5, m_cap = 6L) {
  h <- p$horizon
  a <- p$a
  theta <- p$theta
  has_tax <- any(mu > 0.0)
  dim_z <- if (has_tax) 2L * h else h
  z <- numeric(dim_z)
  n0 <- 1.0 / sqrt(theta * (1.0 + mu))
  z[1L:h] <- n0
  if (has_tax) z[(h + 1L):(2L * h)] <- mu * a * n0

  c_scale <- max(a / sqrt(theta), 1.0)
  zero_g <- numeric(h)

  eval_op <- function(z_vec) {
    n_in <- z_vec[1L:h]
    g_in <- if (has_tax) z_vec[(h + 1L):(2L * h)] else zero_g
    sw <- ert_forward_backward(p, mu, n_in, g_in)
    f <- numeric(dim_z)
    f[1L:h] <- sw$n_s_out - n_in
    res <- max(abs(f[1L:h]))
    if (has_tax) {
      f[(h + 1L):(2L * h)] <- sw$gamma_out - g_in
      res <- max(res, max(abs(f[(h + 1L):(2L * h)])) / c_scale)
    }
    list(sw = sw, f = f, res = res)
  }

  cur <- eval_op(z)
  sw <- cur$sw
  f_curr <- cur$f
  res_inf <- cur$res

  dz_hist <- list()
  df_hist <- list()
  iters <- 0L

  while (res_inf > tol && iters < max_iter) {
    iters <- iters + 1L
    accepted <- FALSE
    if (m_cap > 0L && length(dz_hist) > 0L) {
      m <- length(dz_hist)
      dF <- do.call(cbind, df_hist)
      dZ <- do.call(cbind, dz_hist)
      gram <- crossprod(dF)
      reg <- 1e-14 * max(sum(diag(gram)) / m, 1e-30)
      diag(gram) <- diag(gram) + reg
      rhs_aa <- as.numeric(crossprod(dF, f_curr))
      gam_aa <- tryCatch(solve(gram, rhs_aa), error = function(e) NULL)
      if (!is.null(gam_aa) && all(is.finite(gam_aa))) {
        cand_z <- pmax(z + damping * f_curr - as.numeric((dZ + damping * dF) %*% gam_aa), 0.0)
        cand <- eval_op(cand_z)
        if (is.finite(cand$res) && cand$res <= 10.0 * max(res_inf, tol)) {
          dz_hist[[m + 1L]] <- cand_z - z
          df_hist[[m + 1L]] <- cand$f - f_curr
          if (length(dz_hist) > m_cap) {
            dz_hist <- dz_hist[-1L]
            df_hist <- df_hist[-1L]
          }
          z <- cand_z
          sw <- cand$sw
          f_curr <- cand$f
          res_inf <- cand$res
          accepted <- TRUE
        }
      }
    }
    if (!accepted) {
      cand_z <- pmax(z + damping * f_curr, 0.0)
      cand <- eval_op(cand_z)
      if (m_cap > 0L) {
        dz_hist[[length(dz_hist) + 1L]] <- cand_z - z
        df_hist[[length(df_hist) + 1L]] <- cand$f - f_curr
        if (length(dz_hist) > m_cap) {
          dz_hist <- dz_hist[-1L]
          df_hist <- df_hist[-1L]
        }
      }
      z <- cand_z
      sw <- cand$sw
      f_curr <- cand$f
      res_inf <- cand$res
    }
  }

  if (res_inf > tol) {
    stop(sprintf("solve_ert failed to converge after %d iterations (residual=%.3e)", iters, res_inf))
  }

  s_h <- sw$s[1L:h]
  i_h <- sw$i[1L:h]
  r_h <- sw$r[1L:h]
  agg_c <- s_h * sw$c_s + i_h * sw$c_i + r_h * sw$c_r
  c_pct_dev <- 100.0 * (agg_c - sw$c_ss) / sw$c_ss
  w0 <- sw$s[1L] * sw$u_s[1L] + sw$i[1L] * sw$u_i[1L] + sw$r[1L] * sw$u_r[1L]
  ce_loss <- exp((1.0 - p$beta) * (w0 - sw$u_r_ss)) - 1.0

  gam <- if (has_tax) z[(h + 1L):(2L * h)] else zero_g
  corner_s <- (sw$n_s == 0.0) & (gam > 0.0) & (sw$m_marg * gam >= a)
  foc_s <- ifelse(corner_s, 0.0, abs(a / (a * sw$n_s + gam) - theta * sw$n_s - sw$m_marg))
  foc_r <- abs(a / (a * sw$n_r + gam) - theta * sw$n_r)
  phi_a <- p$phi * a
  foc_i <- abs(phi_a / (phi_a * sw$n_i + gam) - theta * sw$n_i)
  bud_res <- abs(gam - sw$gamma_out) / c_scale
  mass_res <- abs(sw$s + sw$i + sw$r + sw$d - 1.0)
  max_euler_res <- max(max(foc_s), max(foc_r), max(foc_i), max(bud_res), max(mass_res))

  list(
    sw = sw,
    agg_consumption = agg_c,
    peak_infected = max(sw$i),
    final_deaths = sw$d[h + 1L],
    trough_consumption_pct = min(c_pct_dev),
    welfare_w0 = w0,
    consumption_equivalent_loss = ce_loss,
    iterations = as.integer(iters),
    max_euler_residual = max_euler_res
  )
}

simulate_ert_fixed <- function(p) {
  h <- p$horizon
  n_ss <- 1.0 / sqrt(p$theta)
  zero <- numeric(h)
  sw <- ert_forward_backward(p, zero, rep(n_ss, h), zero)
  list(peak_infected = max(sw$i), final_deaths = sw$d[h + 1L])
}

run_ert_parity <- function(horizon = 250L) {
  p <- ert_2021_baseline_params(horizon)
  lf <- solve_ert(p, numeric(horizon))
  fixed <- simulate_ert_fixed(p)
  mu_tax <- numeric(horizon)
  mu_tax[6L:40L] <- 0.20
  tax <- solve_ert(p, mu_tax)

  cp_weeks <- c(0L, 10L, 20L, 30L, 50L, 100L, horizon - 1L)
  sw <- lf$sw
  checkpoints <- lapply(cp_weeks, function(w) {
    idx <- w + 1L
    list(
      week = as.integer(w),
      S = sw$s[idx],
      I = sw$i[idx],
      R = sw$r[idx],
      D = sw$d[idx],
      c_s = sw$c_s[idx],
      n_s = sw$n_s[idx],
      u_s = sw$u_s[idx],
      agg_consumption = lf$agg_consumption[idx]
    )
  })

  list(
    peak_infected = lf$peak_infected,
    final_deaths = lf$final_deaths,
    trough_consumption_pct = lf$trough_consumption_pct,
    welfare_w0 = lf$welfare_w0,
    consumption_equivalent_loss = lf$consumption_equivalent_loss,
    iterations = as.integer(lf$iterations),
    max_euler_residual = lf$max_euler_residual,
    fixed_behavior_peak_infected = fixed$peak_infected,
    fixed_behavior_final_deaths = fixed$final_deaths,
    tax20_peak_infected = tax$peak_infected,
    tax20_final_deaths = tax$final_deaths,
    tax20_max_euler_residual = tax$max_euler_residual,
    checkpoints = checkpoints
  )
}

# ---------------------------------------------------------------------------
# 5. Optimal Age-Targeted Vaccine Allocation (Adjoint ODE + Capped Simplex PGD)
# ---------------------------------------------------------------------------

project_capped_simplex <- function(y, upper, budget) {
  x0 <- pmin(pmax(y, 0.0), upper)
  if (sum(x0) <= budget) return(x0)
  breakpoints <- sort(c(y, y - upper), decreasing = TRUE)
  nb <- length(breakpoints)
  for (k in seq_len(nb - 1L)) {
    nu_hi <- breakpoints[k]
    nu_lo <- breakpoints[k + 1L]
    mid <- 0.5 * (nu_hi + nu_lo)
    g_hi <- sum(pmin(pmax(y - nu_hi, 0.0), upper))
    g_lo <- sum(pmin(pmax(y - nu_lo, 0.0), upper))
    if (g_hi <= budget && budget <= g_lo) {
      free <- sum((y - mid > 0.0) & (y - mid < upper))
      if (free > 0L) {
        nu_star <- nu_hi - (budget - g_hi) / free
        return(pmin(pmax(y - nu_star, 0.0), upper))
      }
    }
  }
  pmin(pmax(y - breakpoints[nb], 0.0), upper)
}

heuristic_allocation <- function(name, params, upper, budget) {
  n <- length(upper)
  if (name == "no_vaccine") return(numeric(n))
  if (name == "uniform") {
    total_u <- sum(upper)
    if (total_u <= budget) return(upper)
    return(upper * (budget / total_u))
  }
  if (name == "oldest_first") {
    ord <- seq.int(n, 1L, by = -1L)
  } else if (name == "highest_contact") {
    row_sums <- rowSums(params$contact_matrix)
    ord <- order(-row_sums)
  } else {
    stop(paste("Unknown heuristic:", name))
  }
  doses <- numeric(n)
  rem <- budget
  for (a in ord) {
    give <- min(upper[a], rem)
    doses[a] <- give
    rem <- rem - give
    if (rem <= 0.0) break
  }
  doses
}

eval_deaths_and_adjoint <- function(params, y0_base, doses, horizon = 365.0) {
  n <- params$n
  inv_pop <- 1.0 / params$population
  c_mat <- params$contact_matrix
  q_susc <- params$q * params$susceptibility
  m_mat <- q_susc * sweep(c_mat, 2L, params$population, "/")
  m_mat_t <- t(m_mat)
  sigma <- params$sigma
  gamma <- params$gamma
  ifr <- params$ifr
  one_m_ifr <- 1.0 - ifr
  one_m_ves <- 1.0 - params$ve_s
  one_m_vei <- 1.0 - params$ve_i
  ifr_v <- (1.0 - params$ve_d) * ifr
  one_m_ifrv <- 1.0 - ifr_v

  idx_s <- 1L:n
  idx_v <- (n + 1L):(2L * n)
  idx_e <- (2L * n + 1L):(3L * n)
  idx_ev <- (3L * n + 1L):(4L * n)
  idx_i <- (4L * n + 1L):(5L * n)
  idx_iv <- (5L * n + 1L):(6L * n)
  idx_r <- (6L * n + 1L):(7L * n)
  idx_d <- (7L * n + 1L):(8L * n)

  y0 <- y0_base
  y0[idx_s] <- y0[idx_s] - doses
  y0[idx_v] <- y0[idx_v] + doses

  rhs_fwd <- seirv_single_rhs_factory(params)
  sol_fwd <- dopri5_solve(rhs_fwd, 0.0, horizon, y0, rtol = 1e-9, atol = 1e-11, dense_output = TRUE)
  obj <- sum(sol_fwd$y_end[idx_d])

  psi_end <- numeric(8L * n)
  psi_end[idx_d] <- 1.0
  fwd_sol_fn <- sol_fwd$sol
  zeros_n <- numeric(n)

  rhs_adj <- function(t_q, ps) {
    yt <- fwd_sol_fn(t_q)
    s <- yt[idx_s]
    v <- yt[idx_v]
    i <- yt[idx_i]
    iv <- yt[idx_iv]

    ps_s <- ps[idx_s]
    ps_v <- ps[idx_v]
    ps_e <- ps[idx_e]
    ps_ev <- ps[idx_ev]
    ps_i <- ps[idx_i]
    ps_iv <- ps[idx_iv]
    ps_r <- ps[idx_r]
    ps_d <- ps[idx_d]

    eff_i <- (i + one_m_vei * iv) * inv_pop
    lam <- q_susc * as.numeric(c_mat %*% eff_i)
    g <- (ps_e - ps_s) * s + one_m_ves * (ps_ev - ps_v) * v
    mt_g <- as.numeric(m_mat_t %*% g)

    c(
      lam * (ps_s - ps_e),
      one_m_ves * lam * (ps_v - ps_ev),
      sigma * (ps_e - ps_i),
      sigma * (ps_ev - ps_iv),
      gamma * (ps_i - one_m_ifr * ps_r - ifr * ps_d) - mt_g,
      gamma * (ps_iv - one_m_ifrv * ps_r - ifr_v * ps_d) - one_m_vei * mt_g,
      zeros_n,
      zeros_n
    )
  }

  sol_adj <- dopri5_solve(rhs_adj, horizon, 0.0, psi_end, rtol = 1e-9, atol = 1e-11)
  psi0 <- sol_adj$y_end
  grad <- psi0[idx_v] - psi0[idx_s]
  list(obj = obj, grad = grad)
}

scaled_kkt_residual <- function(v, grad, upper, budget) {
  g_inf <- max(abs(grad))
  if (g_inf <= 1e-30) return(0.0)
  b_scale <- max(budget, 1.0)
  step <- b_scale / g_inf
  max(abs(project_capped_simplex(v - step * grad, upper, budget) - v)) / b_scale
}

optimize_pgd <- function(eval_fn, params, upper, budget, kkt_tol = 1e-7, max_iter = 200L) {
  best_obj <- Inf
  best_v <- numeric(length(upper))
  best_kkt <- Inf
  starts <- c("uniform", "oldest_first", "highest_contact")
  b_scale <- max(budget, 1.0)

  for (name in starts) {
    v <- heuristic_allocation(name, params, upper, budget)
    ev <- eval_fn(v)
    obj <- ev$obj
    grad <- ev$grad
    g_norm <- max(abs(grad))
    if (g_norm <= 1e-30) {
      if (obj < best_obj) {
        best_obj <- obj
        best_v <- v
        best_kkt <- 0.0
      }
      next
    }
    base_scale <- b_scale / g_norm
    alpha_min <- 1e-12 * base_scale
    alpha_max <- 1e6 * base_scale
    alpha <- 0.25 * base_scale

    for (iter in seq_len(max_iter)) {
      if (scaled_kkt_residual(v, grad, upper, budget) <= kkt_tol) break
      alpha_trial <- min(max(alpha, alpha_min), alpha_max)
      accepted <- FALSE
      for (bt in seq_len(30L)) {
        v_trial <- project_capped_simplex(v - alpha_trial * grad, upper, budget)
        dv <- v_trial - v
        if (max(abs(dv)) <= 1e-13 * b_scale) break
        ev_trial <- eval_fn(v_trial)
        obj_trial <- ev_trial$obj
        grad_trial <- ev_trial$grad
        if (obj_trial <= obj + 1e-4 * sum(grad * dv)) {
          dg <- grad_trial - grad
          denom <- sum(dv * dg)
          dv2 <- sum(dv * dv)
          if (denom > 1e-30 * max(dv2, 1.0)) {
            alpha <- min(max(dv2 / denom, alpha_min), alpha_max)
          } else {
            alpha <- min(max(alpha_trial * 1.5, alpha_min), alpha_max)
          }
          obj_rel <- abs(obj - obj_trial) / max(abs(obj), 1.0)
          v <- v_trial
          obj <- obj_trial
          grad <- grad_trial
          accepted <- TRUE
          if (obj_rel <= 1e-13 && scaled_kkt_residual(v, grad, upper, budget) <= kkt_tol) break
          break
        }
        alpha_trial <- alpha_trial * 0.5
      }
      if (!accepted) break
    }
    kkt_final <- max(abs(project_capped_simplex(v - grad, upper, budget) - v))
    if (obj < best_obj) {
      best_obj <- obj
      best_v <- v
      best_kkt <- kkt_final
    }
  }
  list(obj = best_obj, v = best_v, kkt = best_kkt)
}

run_vaccine_opt_parity <- function(params, y0) {
  n <- params$n
  pop <- params$population
  s0 <- y0[1L:n]
  v0 <- y0[(n + 1L):(2L * n)]
  upper <- 0.85 * s0
  budget <- 0.25 * sum(pop)

  eval_deaths <- function(doses) eval_deaths_and_adjoint(params, y0, doses, 365.0)
  d_none <- eval_deaths(heuristic_allocation("no_vaccine", params, upper, budget))$obj
  d_unif <- eval_deaths(heuristic_allocation("uniform", params, upper, budget))$obj
  d_old <- eval_deaths(heuristic_allocation("oldest_first", params, upper, budget))$obj
  d_hc <- eval_deaths(heuristic_allocation("highest_contact", params, upper, budget))$obj
  opt_d <- optimize_pgd(eval_deaths, params, upper, budget)

  eval_reff <- function(doses) reff_and_gradient(params, s0, v0, doses)
  opt_r <- optimize_pgd(eval_reff, params, upper, budget)

  list(
    deaths_no_vaccine = d_none,
    deaths_uniform = d_unif,
    deaths_oldest_first = d_old,
    deaths_highest_contact = d_hc,
    deaths_optimal = opt_d$obj,
    deaths_optimal_kkt_residual = opt_d$kkt,
    deaths_optimal_doses = as.numeric(opt_d$v),
    minimize_reff_optimal = opt_r$obj,
    minimize_reff_kkt_residual = opt_r$kkt
  )
}

# ---------------------------------------------------------------------------
# Entrypoint: parity suite (parity.csv) + timed benchmark (scale.csv)
# ---------------------------------------------------------------------------

main <- function() {
  t_script_start <- proc.time()[["elapsed"]]
  repo_root <- resolve_repo_root()
  data_dir <- file.path(repo_root, "benchmarks", "data")
  parity_csv <- file.path(data_dir, "parity.csv")
  scale_csv <- file.path(data_dir, "scale.csv")
  demo_csv <- file.path(data_dir, "demographics_cdc_16.csv")
  out_path <- file.path(repo_root, "benchmarks", "r_results.json")

  if (!file.exists(parity_csv)) stop(paste("Missing:", parity_csv))
  if (!file.exists(scale_csv)) stop(paste("Missing:", scale_csv))

  parity_cases <- load_incidence_csv(parity_csv)
  scale_cases <- load_incidence_csv(scale_csv)
  demo <- load_demographics_csv(if (file.exists(demo_csv)) demo_csv else NULL)

  # --- Parity run on parity.csv ---
  t_p0 <- proc.time()[["elapsed"]]
  sir <- run_sir_rk45()
  seir <- run_seir_rk45()
  built <- build_seirv_params(demo)
  params <- built$params
  y0 <- built$y0
  zeros_n <- numeric(params$n)

  ngm0 <- ngm_small_domain(params, params$population, zeros_n)
  r0_s <- ngm0$rho
  r0_l <- ngm_large_domain_r0(params)
  col_elas <- colSums(ngm0$elas)
  var_gamma <- sum((-r0_s * col_elas * 0.03)^2)
  var_contact <- ((r0_s * 0.02)^2) * sum(ngm0$elas * ngm0$elas)
  var_q <- (r0_s * 0.04)^2
  analytic_se <- sqrt(var_q + var_gamma + var_contact)

  test_doses <- 0.1 * params$population
  reff10 <- reff_and_gradient(params, params$population, zeros_n, test_doses)
  seirv_single <- run_seirv_single(params, y0, 365L)

  epiestim_parity <- run_epiestim(parity_cases, include_full_windows = TRUE)
  ert_parity <- run_ert_parity(horizon = 250L)
  vac_parity <- run_vaccine_opt_parity(params, y0)
  parity_ms <- (proc.time()[["elapsed"]] - t_p0) * 1000.0

  polymod_metrics <- c(
    list(
      age_groups = as.integer(params$n),
      r0_small_domain = r0_s,
      r0_large_domain = r0_l,
      r0_domain_abs_diff = abs(r0_s - r0_l),
      calibrated_q = params$q,
      elasticity_sum = sum(ngm0$elas),
      right_perron_eigenvector = as.numeric(ngm0$v),
      left_perron_eigenvector = as.numeric(ngm0$w),
      ngm_analytic_se = analytic_se,
      reff_at_10pct_doses = reff10$obj,
      reff_gradient_at_10pct_doses = as.numeric(reff10$grad)
    ),
    seirv_single$summary
  )

  parity_metrics <- list(
    sir_rk45 = sir,
    seir_rk45 = seir,
    polymod_seirv_ngm = polymod_metrics,
    epiestim = epiestim_parity,
    ert_macro_250w = ert_parity,
    vaccine_opt = vac_parity
  )

  # --- Timed benchmark on scale.csv (5,000 traj x 365d + 500d EpiEstim + 250w ERT) ---
  scale_n <- 5000L
  ert_p <- ert_2021_baseline_params(250L)
  zero_mu <- numeric(250L)

  run_scale_once <- function() {
    t_all <- proc.time()[["elapsed"]]

    t0 <- proc.time()[["elapsed"]]
    ngm_r0 <- ngm_small_domain(params, params$population, zeros_n)$rho
    ens <- run_seirv_ensemble_chunked(
      params, y0, days = 365L, trajectories = scale_n, seed = 2026L, batch_size = 500L
    )
    seirv_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

    t1 <- proc.time()[["elapsed"]]
    rt <- run_epiestim(scale_cases, include_full_windows = FALSE)
    epi_ms <- (proc.time()[["elapsed"]] - t1) * 1000.0

    t2 <- proc.time()[["elapsed"]]
    ert <- solve_ert(ert_p, zero_mu)
    ert_ms <- (proc.time()[["elapsed"]] - t2) * 1000.0

    total_ms <- (proc.time()[["elapsed"]] - t_all) * 1000.0
    list(
      total_ms = total_ms,
      seirv_ms = seirv_ms,
      epi_ms = epi_ms,
      ert_ms = ert_ms,
      ngm_r0 = ngm_r0,
      ens = ens,
      rt = rt,
      ert = ert
    )
  }

  # Adaptive cap: up to 3 runs; stop after 1 if >15s/run, and keep total runtime <60s
  scale_runs_ms <- numeric(0L)
  seirv_times_ms <- numeric(0L)
  epi_times_ms <- numeric(0L)
  ert_times_ms <- numeric(0L)
  last_run <- NULL

  for (r_idx in seq_len(3L)) {
    res <- run_scale_once()
    scale_runs_ms <- c(scale_runs_ms, res$total_ms)
    seirv_times_ms <- c(seirv_times_ms, res$seirv_ms)
    epi_times_ms <- c(epi_times_ms, res$epi_ms)
    ert_times_ms <- c(ert_times_ms, res$ert_ms)
    last_run <- res
    elapsed_total_s <- proc.time()[["elapsed"]] - t_script_start
    if (r_idx == 1L && res$total_ms > 15000.0) break
    if (elapsed_total_s + (max(scale_runs_ms) / 1000.0) > 55.0) break
  }

  scale_ms_median <- stats::median(scale_runs_ms)
  med_seirv <- stats::median(seirv_times_ms)
  med_epi <- stats::median(epi_times_ms)
  med_ert <- stats::median(ert_times_ms)

  output <- list(
    engine = "R",
    r_version = R.version.string,
    parity_metrics = parity_metrics,
    parity_ms = parity_ms,
    scale_ms_median = scale_ms_median,
    scale_runs_ms = as.list(as.numeric(scale_runs_ms)),
    scale_n = as.integer(scale_n),
    epiestim_scale_n = as.integer(length(scale_cases)),
    scale_workload = list(
      seirv_age_groups = as.integer(params$n),
      seirv_days = 365L,
      seirv_trajectories = as.integer(scale_n),
      epiestim_days = as.integer(length(scale_cases)),
      ert_horizon_weeks = 250L
    ),
    scale_stage_timings_ms = list(
      seirv_ensemble_median_ms = med_seirv,
      epiestim_median_ms = med_epi,
      ert_macro_median_ms = med_ert,
      seirv_trajectories_per_sec = if (med_seirv > 0.0) scale_n / (med_seirv / 1000.0) else 0.0
    ),
    scale_estimates = list(
      ngm_r0 = last_run$ngm_r0,
      seirv_final_attack_rate_mean = last_run$ens$final_attack_rate_mean,
      seirv_final_attack_rate_q025 = last_run$ens$final_attack_rate_q025,
      seirv_final_attack_rate_q975 = last_run$ens$final_attack_rate_q975,
      seirv_final_deaths_mean = last_run$ens$final_deaths_mean,
      seirv_total_fev = last_run$ens$total_fev,
      epiestim_n_windows = as.integer(last_run$rt$n_windows),
      epiestim_last_rt_mean = last_run$rt$last_rt_mean,
      ert_peak_infected = last_run$ert$peak_infected,
      ert_final_deaths = last_run$ert$final_deaths,
      ert_trough_consumption_pct = last_run$ert$trough_consumption_pct,
      ert_welfare_w0 = last_run$ert$welfare_w0,
      ert_max_euler_residual = last_run$ert$max_euler_residual
    )
  )

  json_text <- paste0(to_json(output, 0L), "\n")
  cat(json_text, file = out_path)
  cat(sprintf(
    "Wrote %s\n  r_version: %s\n  parity_ms: %.2f | scale_runs: %d | scale_ms_median: %.2f (seirv=%.2f, epi=%.2f, ert=%.2f)\n",
    out_path,
    R.version.string,
    parity_ms,
    length(scale_runs_ms),
    scale_ms_median,
    med_seirv,
    med_epi,
    med_ert
  ))
}

main()

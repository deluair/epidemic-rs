# Zero-extra-crate R wrapper for the compiled pure-Rust `epidemic` CLI.
#
# Calls the `epidemic-cli` executable (`epidemic`) using `data.table::fwrite()`
# for fast CSV marshaling (with automatic base `utils::write.csv()` fallback)
# and returns tidy R lists and data.frames. Works with zero required external
# R packages (uses `jsonlite::fromJSON()` if installed, otherwise an included
# base-R RFC 8259 JSON parser).
#
# Quickstart (from repository root after `cargo build --release`):
#   source("wrappers/r/epidemic.R")
#   ngm <- epidemic_ngm(r0 = 2.5)
#   est <- epidemic_estimate(data = round(25 * exp(0.055 * 0:59)), threads = 2L)
#   ert <- epidemic_ert(horizon = 250L)
#   as.data.frame(ert)

# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------

.epidemic_script_dir <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_flag <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_flag) > 0L) {
    p <- sub("^--file=", "", file_flag[1L])
    if (file.exists(p)) {
      return(dirname(normalizePath(p, winslash = "/", mustWork = TRUE)))
    }
  }
  for (i in rev(seq_len(sys.nframe()))) {
    ofile <- tryCatch(sys.frame(i)$ofile, error = function(e) NULL)
    if (!is.null(ofile) && is.character(ofile) && nzchar(ofile) && file.exists(ofile)) {
      return(dirname(normalizePath(ofile, winslash = "/", mustWork = TRUE)))
    }
  }
  NULL
}

#' Locate the compiled `epidemic` binary built from `crates/epidemic-cli`.
#'
#' Search order: explicit `binary`, `EPIDEMIC_BIN`, repository `target/{release,debug}`,
#' `$CARGO_TARGET_DIR/{release,debug}`, and `PATH`.
epidemic_find_binary <- function(binary = NULL) {
  is_windows <- identical(.Platform$OS.type, "windows")
  names <- if (is_windows) {
    c("epidemic.exe", "epidemic-cli.exe", "epidemic", "epidemic-cli")
  } else {
    c("epidemic", "epidemic-cli")
  }

  check_file <- function(p) {
    if (is.null(p) || !is.character(p) || length(p) != 1L || !nzchar(p)) {
      return(NULL)
    }
    p_exp <- path.expand(p)
    if (file.exists(p_exp) && !dir.exists(p_exp)) {
      return(normalizePath(p_exp, winslash = "/", mustWork = TRUE))
    }
    NULL
  }

  if (!is.null(binary)) {
    hit <- check_file(binary)
    if (!is.null(hit)) return(hit)
    stop(sprintf("Specified epidemic binary does not exist: %s", binary), call. = FALSE)
  }

  env_bin <- Sys.getenv("EPIDEMIC_BIN", unset = "")
  if (nzchar(env_bin)) {
    hit <- check_file(env_bin)
    if (!is.null(hit)) return(hit)
    stop(sprintf("EPIDEMIC_BIN does not point to an existing file: %s", env_bin), call. = FALSE)
  }

  search_dirs <- character(0L)
  sdir <- .epidemic_script_dir()
  if (!is.null(sdir)) {
    repo_root <- normalizePath(file.path(sdir, "..", ".."), winslash = "/", mustWork = FALSE)
    search_dirs <- c(
      search_dirs,
      file.path(repo_root, "target", "release"),
      file.path(repo_root, "target", "debug")
    )
  }
  search_dirs <- c(
    search_dirs,
    file.path(getwd(), "target", "release"),
    file.path(getwd(), "target", "debug")
  )
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    search_dirs <- c(
      search_dirs,
      file.path(cargo_target, "release"),
      file.path(cargo_target, "debug")
    )
  }

  for (d in unique(search_dirs)) {
    for (nm in names) {
      hit <- check_file(file.path(d, nm))
      if (!is.null(hit)) return(hit)
    }
  }

  for (nm in c("epidemic", "epidemic-cli")) {
    found <- Sys.which(nm)
    if (nzchar(found)) {
      return(normalizePath(unname(found), winslash = "/", mustWork = TRUE))
    }
  }

  stop(
    "Could not locate compiled `epidemic` binary. Build it with `cargo build --release` ",
    "or set the EPIDEMIC_BIN environment variable.",
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# CSV marshaling (data.table::fwrite primary, utils::write.csv fallback)
# ---------------------------------------------------------------------------

.epidemic_write_csv <- function(df, dest, col_names = TRUE) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(df, file = dest, sep = ",", col.names = col_names)
  } else {
    if (col_names) {
      utils::write.csv(df, file = dest, row.names = FALSE, quote = FALSE)
    } else {
      utils::write.table(
        df,
        file = dest,
        sep = ",",
        row.names = FALSE,
        col.names = FALSE,
        quote = FALSE
      )
    }
  }
  dest
}

.epidemic_marshal_data <- function(data, dest, dates = NULL, date_col = "date", cases_col = "cases") {
  if (is.character(data) && length(data) == 1L) {
    if (!file.exists(data)) {
      stop(sprintf("Input CSV file not found: %s", data), call. = FALSE)
    }
    return(normalizePath(data, winslash = "/", mustWork = TRUE))
  }

  if (is.data.frame(data)) {
    if (nrow(data) == 0L) stop("Input data.frame must have at least one row.", call. = FALSE)
    return(.epidemic_write_csv(data, dest, col_names = TRUE))
  }

  if (is.numeric(data)) {
    if (length(data) == 0L || any(!is.finite(data)) || any(data < 0)) {
      stop("Incidence vector must be non-empty, finite, and non-negative.", call. = FALSE)
    }
    if (is.null(dates)) {
      date_vals <- format(seq.Date(as.Date("2020-01-01"), by = "day", length.out = length(data)), "%Y-%m-%d")
    } else {
      date_vals <- as.character(dates)
      if (length(date_vals) != length(data)) {
        stop(
          sprintf("Length mismatch: %d dates for %d case counts.", length(date_vals), length(data)),
          call. = FALSE
        )
      }
    }
    df <- stats::setNames(
      data.frame(date_vals, as.numeric(data), stringsAsFactors = FALSE),
      c(date_col, cases_col)
    )
    return(.epidemic_write_csv(df, dest, col_names = TRUE))
  }

  stop("`data` must be a CSV file path, numeric incidence vector, or data.frame.", call. = FALSE)
}

.epidemic_marshal_table <- function(tbl, dest, label = "demographics") {
  if (is.character(tbl) && length(tbl) == 1L) {
    if (!file.exists(tbl)) {
      stop(sprintf("%s CSV file not found: %s", label, tbl), call. = FALSE)
    }
    return(normalizePath(tbl, winslash = "/", mustWork = TRUE))
  }
  if (is.data.frame(tbl)) {
    if (nrow(tbl) == 0L) stop(sprintf("%s data.frame is empty.", label), call. = FALSE)
    return(.epidemic_write_csv(tbl, dest, col_names = TRUE))
  }
  stop(sprintf("`%s` must be a CSV file path or data.frame.", label), call. = FALSE)
}

.epidemic_marshal_contacts <- function(contacts, dest) {
  if (is.character(contacts) && length(contacts) == 1L) {
    if (!file.exists(contacts)) {
      stop(sprintf("Contact matrix CSV file not found: %s", contacts), call. = FALSE)
    }
    return(normalizePath(contacts, winslash = "/", mustWork = TRUE))
  }
  if (is.matrix(contacts) || is.data.frame(contacts)) {
    mat <- as.matrix(contacts)
    if (!is.numeric(mat) || nrow(mat) != ncol(mat) || nrow(mat) == 0L) {
      stop("`contacts` must be a non-empty square numeric matrix.", call. = FALSE)
    }
    if (any(!is.finite(mat)) || any(mat < 0)) {
      stop("`contacts` entries must be finite and non-negative.", call. = FALSE)
    }
    return(.epidemic_write_csv(as.data.frame(mat), dest, col_names = FALSE))
  }
  stop("`contacts` must be a CSV path, numeric matrix, or data.frame.", call. = FALSE)
}

# ---------------------------------------------------------------------------
# Zero-dependency JSON parser (jsonlite primary, base-R RFC 8259 fallback)
# ---------------------------------------------------------------------------

.epidemic_parse_json_base <- function(text) {
  chars <- strsplit(text, "", fixed = TRUE)[[1L]]
  st <- new.env(parent = emptyenv())
  st$chars <- chars
  st$n <- length(chars)
  st$pos <- 1L

  skip_ws <- function() {
    while (st$pos <= st$n && st$chars[st$pos] %in% c(" ", "\t", "\r", "\n")) {
      st$pos <- st$pos + 1L
    }
  }

  parse_string <- function() {
    if (st$pos > st$n || st$chars[st$pos] != '"') {
      stop(sprintf("JSON parse error: expected '\"' at position %d", st$pos), call. = FALSE)
    }
    st$pos <- st$pos + 1L
    buf <- character(0L)
    while (st$pos <= st$n) {
      ch <- st$chars[st$pos]
      st$pos <- st$pos + 1L
      if (ch == '"') {
        return(paste0(buf, collapse = ""))
      }
      if (ch == "\\") {
        if (st$pos > st$n) stop("JSON parse error: unterminated escape", call. = FALSE)
        esc <- st$chars[st$pos]
        st$pos <- st$pos + 1L
        if (esc == '"') {
          buf <- c(buf, '"')
        } else if (esc == "\\") {
          buf <- c(buf, "\\")
        } else if (esc == "/") {
          buf <- c(buf, "/")
        } else if (esc == "b") {
          buf <- c(buf, "\b")
        } else if (esc == "f") {
          buf <- c(buf, "\f")
        } else if (esc == "n") {
          buf <- c(buf, "\n")
        } else if (esc == "r") {
          buf <- c(buf, "\r")
        } else if (esc == "t") {
          buf <- c(buf, "\t")
        } else if (esc == "u") {
          hex <- paste0(st$chars[st$pos:(st$pos + 3L)], collapse = "")
          st$pos <- st$pos + 4L
          buf <- c(buf, intToUtf8(strtoi(hex, base = 16L)))
        } else {
          buf <- c(buf, esc)
        }
      } else {
        buf <- c(buf, ch)
      }
    }
    stop("JSON parse error: unterminated string", call. = FALSE)
  }

  num_chars <- c("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "e", "E", ".", "+", "-")

  parse_number <- function() {
    start <- st$pos
    while (st$pos <= st$n && st$chars[st$pos] %in% num_chars) {
      st$pos <- st$pos + 1L
    }
    raw <- paste0(st$chars[start:(st$pos - 1L)], collapse = "")
    val <- suppressWarnings(as.numeric(raw))
    if (is.na(val)) stop(sprintf("JSON parse error: invalid number '%s'", raw), call. = FALSE)
    val
  }

  simplify_array <- function(items) {
    if (length(items) == 0L) return(numeric(0L))
    all_num <- all(vapply(items, function(x) is.numeric(x) && length(x) == 1L, logical(1L)))
    if (all_num) return(unlist(items, use.names = FALSE))
    all_chr <- all(vapply(items, function(x) is.character(x) && length(x) == 1L, logical(1L)))
    if (all_chr) return(unlist(items, use.names = FALSE))

    all_named_lists <- all(vapply(items, function(x) is.list(x) && !is.null(names(x)), logical(1L)))
    if (all_named_lists) {
      keys <- names(items[[1L]])
      same_keys <- length(keys) > 0L && all(vapply(items, function(x) identical(names(x), keys), logical(1L)))
      if (same_keys) {
        cols <- vector("list", length(keys))
        names(cols) <- keys
        ok <- TRUE
        for (k in keys) {
          vals <- lapply(items, `[[`, k)
          is_scalar_or_null <- all(vapply(vals, function(v) is.null(v) || (is.atomic(v) && length(v) == 1L), logical(1L)))
          if (!is_scalar_or_null) {
            ok <- FALSE
            break
          }
          non_null <- Filter(Negate(is.null), vals)
          if (length(non_null) == 0L) {
            cols[[k]] <- rep(NA_real_, length(vals))
          } else if (all(vapply(non_null, is.numeric, logical(1L)))) {
            cols[[k]] <- vapply(vals, function(v) if (is.null(v)) NA_real_ else as.numeric(v), numeric(1L))
          } else if (all(vapply(non_null, is.logical, logical(1L)))) {
            cols[[k]] <- vapply(vals, function(v) if (is.null(v)) NA else as.logical(v), logical(1L))
          } else {
            cols[[k]] <- vapply(vals, function(v) if (is.null(v)) NA_character_ else as.character(v), character(1L))
          }
        }
        if (ok) {
          return(as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE))
        }
      }
    }
    items
  }

  parse_value <- function() {
    skip_ws()
    if (st$pos > st$n) stop("JSON parse error: unexpected EOF", call. = FALSE)
    ch <- st$chars[st$pos]
    if (ch == '"') return(parse_string())
    if (ch == "{") {
      st$pos <- st$pos + 1L
      skip_ws()
      obj <- list()
      if (st$pos <= st$n && st$chars[st$pos] == "}") {
        st$pos <- st$pos + 1L
        return(obj)
      }
      repeat {
        skip_ws()
        key <- parse_string()
        skip_ws()
        if (st$pos > st$n || st$chars[st$pos] != ":") {
          stop(sprintf("JSON parse error: expected ':' after key '%s'", key), call. = FALSE)
        }
        st$pos <- st$pos + 1L
        val <- parse_value()
        obj[[key]] <- val
        skip_ws()
        if (st$pos > st$n) stop("JSON parse error: unterminated object", call. = FALSE)
        sep <- st$chars[st$pos]
        if (sep == "}") {
          st$pos <- st$pos + 1L
          return(obj)
        }
        if (sep != ",") {
          stop(sprintf("JSON parse error: expected ',' or '}' at %d", st$pos), call. = FALSE)
        }
        st$pos <- st$pos + 1L
      }
    }
    if (ch == "[") {
      st$pos <- st$pos + 1L
      skip_ws()
      items <- list()
      if (st$pos <= st$n && st$chars[st$pos] == "]") {
        st$pos <- st$pos + 1L
        return(numeric(0L))
      }
      idx <- 1L
      repeat {
        items[[idx]] <- parse_value()
        idx <- idx + 1L
        skip_ws()
        if (st$pos > st$n) stop("JSON parse error: unterminated array", call. = FALSE)
        sep <- st$chars[st$pos]
        if (sep == "]") {
          st$pos <- st$pos + 1L
          return(simplify_array(items))
        }
        if (sep != ",") {
          stop(sprintf("JSON parse error: expected ',' or ']' at %d", st$pos), call. = FALSE)
        }
        st$pos <- st$pos + 1L
      }
    }
    if (ch == "t") {
      st$pos <- st$pos + 4L
      return(TRUE)
    }
    if (ch == "f") {
      st$pos <- st$pos + 5L
      return(FALSE)
    }
    if (ch == "n") {
      st$pos <- st$pos + 4L
      return(NULL)
    }
    parse_number()
  }

  parse_value()
}

.epidemic_read_json <- function(path) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    jsonlite::fromJSON(path, simplifyVector = TRUE, simplifyDataFrame = TRUE)
  } else {
    text <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
    .epidemic_parse_json_base(text)
  }
}

# ---------------------------------------------------------------------------
# Tidy helpers & S3 methods
# ---------------------------------------------------------------------------

#' Flatten all numeric scalar metrics from an `epidemic` result into a tidy data.frame.
epidemic_tidy <- function(result) {
  sections <- character(0L)
  metrics <- character(0L)
  values <- numeric(0L)

  walk <- function(node, prefix) {
    if (is.data.frame(node)) return(invisible(NULL))
    if (is.list(node) && !is.null(names(node))) {
      for (nm in names(node)) {
        val <- node[[nm]]
        if (is.numeric(val) && length(val) == 1L) {
          sections <<- c(sections, if (nzchar(prefix)) prefix else "root")
          metrics <<- c(metrics, nm)
          values <<- c(values, as.numeric(val))
        } else if (is.list(val) && !is.data.frame(val)) {
          next_prefix <- if (nzchar(prefix)) paste(prefix, nm, sep = ".") else nm
          walk(val, next_prefix)
        }
      }
    }
  }

  walk(result, "")
  data.frame(
    section = sections,
    metric = metrics,
    value = values,
    stringsAsFactors = FALSE
  )
}

as.data.frame.epidemic_result <- function(x, row.names = NULL, optional = FALSE, ...) {
  epidemic_tidy(x)
}

print.epidemic_result <- function(x, ...) {
  df <- epidemic_tidy(x)
  cmd <- if (!is.null(x$command)) x$command else if (!is.null(x$model)) x$model else "epidemic"
  cat(sprintf("<epidemic_result: %s> (%d scalar metrics)\n", cmd, nrow(df)))
  if (nrow(df) > 0L) {
    print(utils::head(df, 12L), row.names = FALSE)
    if (nrow(df) > 12L) {
      cat(sprintf("... (%d more metrics; run as.data.frame(x) to view all)\n", nrow(df) - 12L))
    }
  }
  invisible(x)
}

# ---------------------------------------------------------------------------
# Core CLI invocation
# ---------------------------------------------------------------------------

.epidemic_fmt_flag <- function(v) {
  if (is.logical(v) && length(v) == 1L) return(if (isTRUE(v)) "true" else "false")
  if (is.integer(v) && length(v) == 1L) return(as.character(v))
  if (is.numeric(v) && length(v) == 1L) return(formatC(v, digits = 17L, format = "g"))
  as.character(v)[1L]
}

#' Execute any `epidemic` CLI subcommand and return a tidy R list/data.frame.
epidemic_run <- function(subcommand, flags = list(), parse_json = TRUE, binary = NULL) {
  bin <- epidemic_find_binary(binary)
  tmp_dir <- tempfile("epidemic_r_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  out_json <- file.path(tmp_dir, "output.json")
  flag_list <- flags
  use_out_file <- isTRUE(parse_json) && is.null(flag_list[["output"]])
  if (use_out_file) {
    flag_list[["output"]] <- out_json
  }

  cli_args <- c(as.character(subcommand)[1L])
  for (nm in names(flag_list)) {
    val <- flag_list[[nm]]
    if (is.null(val)) next
    cli_key <- if (startsWith(nm, "--")) nm else paste0("--", gsub("_", "-", nm, fixed = TRUE))
    cli_args <- c(cli_args, cli_key, .epidemic_fmt_flag(val))
  }

  stderr_file <- file.path(tmp_dir, "stderr.log")
  stdout_lines <- suppressWarnings(
    system2(bin, args = cli_args, stdout = TRUE, stderr = stderr_file)
  )
  status <- attr(stdout_lines, "status")
  if (!is.null(status) && status != 0L) {
    err_txt <- if (file.exists(stderr_file)) {
      paste(readLines(stderr_file, warn = FALSE), collapse = "\n")
    } else {
      ""
    }
    stop(
      sprintf(
        "`epidemic %s` failed with exit code %d: %s",
        subcommand, status, if (nzchar(err_txt)) err_txt else paste(stdout_lines, collapse = "\n")
      ),
      call. = FALSE
    )
  }

  if (!isTRUE(parse_json)) {
    return(paste(stdout_lines, collapse = "\n"))
  }

  res <- if (use_out_file && file.exists(out_json)) {
    .epidemic_read_json(out_json)
  } else {
    tmp_stdout <- file.path(tmp_dir, "stdout.json")
    writeLines(stdout_lines, tmp_stdout, useBytes = TRUE)
    .epidemic_read_json(tmp_stdout)
  }
  class(res) <- unique(c("epidemic_result", class(res)))
  res
}

# ---------------------------------------------------------------------------
# High-level econometric & epidemiological wrapper functions
# ---------------------------------------------------------------------------

#' Run end-to-end epidemiological-economic estimation (`epidemic estimate`).
#'
#' @param data Optional CSV path, numeric vector of daily cases, or data.frame
#'   (incidence series or 16-group age demographics). `NULL` runs the canonical
#'   16-age-group US POLYMOD specification.
epidemic_estimate <- function(
  data = NULL,
  dates = NULL,
  cases_col = NULL,
  demographics = NULL,
  contacts = NULL,
  r0 = NULL,
  population = NULL,
  mean_si = NULL,
  std_si = NULL,
  window = NULL,
  horizon = NULL,
  days = NULL,
  trajectories = NULL,
  threads = 0L,
  binary = NULL
) {
  tmp_dir <- tempfile("epidemic_r_in_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  flags <- list(
    threads = as.integer(threads),
    `cases-col` = cases_col,
    r0 = r0,
    population = population,
    `mean-si` = mean_si,
    `std-si` = std_si,
    window = if (!is.null(window)) as.integer(window) else NULL,
    horizon = if (!is.null(horizon)) as.integer(horizon) else NULL,
    days = if (!is.null(days)) as.integer(days) else NULL,
    trajectories = if (!is.null(trajectories)) as.integer(trajectories) else NULL
  )
  if (!is.null(data)) {
    flags$input <- .epidemic_marshal_data(
      data,
      file.path(tmp_dir, "input.csv"),
      dates = dates,
      cases_col = if (is.null(cases_col)) "cases" else cases_col
    )
  }
  if (!is.null(demographics)) {
    flags$demographics <- .epidemic_marshal_table(
      demographics,
      file.path(tmp_dir, "demographics.csv"),
      label = "demographics"
    )
  }
  if (!is.null(contacts)) {
    flags$contacts <- .epidemic_marshal_contacts(contacts, file.path(tmp_dir, "contacts.csv"))
  }

  epidemic_run("estimate", flags = flags, binary = binary)
}

#' Estimate Cori et al. (2013) Bayesian Gamma posterior Rt (`epidemic epiestim`).
epidemic_epiestim <- function(
  cases = NULL,
  dates = NULL,
  date_col = "date",
  cases_col = "cases",
  days = NULL,
  mean_si = 4.7,
  std_si = 2.9,
  window = 7L,
  prior_mean = 5.0,
  prior_std = 5.0,
  threads = 0L,
  binary = NULL
) {
  tmp_dir <- tempfile("epidemic_r_epi_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  flags <- list(
    `date-col` = if (!is.null(cases)) date_col else NULL,
    `cases-col` = if (!is.null(cases)) cases_col else NULL,
    days = if (!is.null(days)) as.integer(days) else NULL,
    `mean-si` = mean_si,
    `std-si` = std_si,
    window = as.integer(window),
    `prior-mean` = prior_mean,
    `prior-std` = prior_std,
    threads = as.integer(threads)
  )
  if (!is.null(cases)) {
    flags$input <- .epidemic_marshal_data(
      cases,
      file.path(tmp_dir, "incidence.csv"),
      dates = dates,
      date_col = date_col,
      cases_col = cases_col
    )
  }
  epidemic_run("epiestim", flags = flags, binary = binary)
}

#' Compute Next-Generation Matrix R0 and Perron eigenvector (`epidemic ngm`).
epidemic_ngm <- function(
  demographics = NULL,
  contacts = NULL,
  population = NULL,
  r0 = 2.5,
  sigma = NULL,
  gamma = NULL,
  ve_s = NULL,
  ve_i = NULL,
  ve_d = NULL,
  binary = NULL
) {
  tmp_dir <- tempfile("epidemic_r_ngm_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  flags <- list(
    population = population,
    r0 = r0,
    sigma = sigma,
    gamma = gamma,
    `ve-s` = ve_s,
    `ve-i` = ve_i,
    `ve-d` = ve_d
  )
  if (!is.null(demographics)) {
    flags$demographics <- .epidemic_marshal_table(demographics, file.path(tmp_dir, "demographics.csv"))
  }
  if (!is.null(contacts)) {
    flags$contacts <- .epidemic_marshal_contacts(contacts, file.path(tmp_dir, "contacts.csv"))
  }

  res <- epidemic_run("ngm", flags = flags, binary = binary)
  if (!is.null(res$right_perron_eigenvector)) {
    v <- as.numeric(res$right_perron_eigenvector)
    res$right_perron_eigenvector <- v
    res$eigenvector_df <- data.frame(
      age_index = seq_along(v),
      weight = v,
      stringsAsFactors = FALSE
    )
  }
  res
}

#' Simulate homogeneous SIR RK45 trajectory (`epidemic sir`).
epidemic_sir <- function(beta = 0.35, gamma = 0.14, population = 1e6, i0 = 100, days = 180L, binary = NULL) {
  epidemic_run(
    "sir",
    flags = list(beta = beta, gamma = gamma, population = population, i0 = i0, days = as.integer(days)),
    binary = binary
  )
}

#' Simulate homogeneous SEIR RK45 trajectory (`epidemic seir`).
epidemic_seir <- function(
  beta = 0.35,
  sigma = 0.20,
  gamma = 0.14,
  population = 1e6,
  i0 = 100,
  days = 240L,
  binary = NULL
) {
  epidemic_run(
    "seir",
    flags = list(
      beta = beta,
      sigma = sigma,
      gamma = gamma,
      population = population,
      i0 = i0,
      days = as.integer(days)
    ),
    binary = binary
  )
}

#' Run 16-age-group POLYMOD SEIR-V single trajectory or uncertainty ensemble (`epidemic seirv`).
epidemic_seirv <- function(
  demographics = NULL,
  contacts = NULL,
  population = NULL,
  r0 = 2.5,
  sigma = NULL,
  gamma = NULL,
  ve_s = NULL,
  ve_i = NULL,
  ve_d = NULL,
  waning_v = NULL,
  waning_r = NULL,
  init_infected_frac = NULL,
  days = 365L,
  trajectories = 1L,
  seed = NULL,
  threads = 0L,
  binary = NULL
) {
  tmp_dir <- tempfile("epidemic_r_seirv_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  flags <- list(
    population = population,
    r0 = r0,
    sigma = sigma,
    gamma = gamma,
    `ve-s` = ve_s,
    `ve-i` = ve_i,
    `ve-d` = ve_d,
    `waning-v` = waning_v,
    `waning-r` = waning_r,
    `init-infected-frac` = init_infected_frac,
    days = as.integer(days),
    trajectories = as.integer(trajectories),
    seed = if (!is.null(seed)) as.integer(seed) else NULL,
    threads = if (as.integer(trajectories) > 1L) as.integer(threads) else NULL
  )
  if (!is.null(demographics)) {
    flags$demographics <- .epidemic_marshal_table(demographics, file.path(tmp_dir, "demographics.csv"))
  }
  if (!is.null(contacts)) {
    flags$contacts <- .epidemic_marshal_contacts(contacts, file.path(tmp_dir, "contacts.csv"))
  }
  epidemic_run("seirv", flags = flags, binary = binary)
}

#' Solve Eichenbaum, Rebelo & Trabandt (2021) Epi-Macro equilibrium (`epidemic ert`).
epidemic_ert <- function(horizon = 250L, kappa = NULL, delta_v = NULL, tax = NULL, binary = NULL) {
  epidemic_run(
    "ert",
    flags = list(horizon = as.integer(horizon), kappa = kappa, `delta-v` = delta_v, tax = tax),
    binary = binary
  )
}

#' Optimize age-targeted vaccine allocation (`epidemic vaccine-opt`).
epidemic_vaccine_opt <- function(
  objective = c("deaths", "yll", "infections", "reff"),
  demographics = NULL,
  contacts = NULL,
  population = NULL,
  r0 = 2.5,
  supply_frac = 0.25,
  max_uptake = 0.85,
  horizon = 365,
  ve_s = NULL,
  ve_i = NULL,
  ve_d = NULL,
  threads = 0L,
  binary = NULL
) {
  objective <- match.arg(objective)
  tmp_dir <- tempfile("epidemic_r_vac_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  flags <- list(
    objective = objective,
    population = population,
    r0 = r0,
    `supply-frac` = supply_frac,
    `max-uptake` = max_uptake,
    horizon = horizon,
    `ve-s` = ve_s,
    `ve-i` = ve_i,
    `ve-d` = ve_d,
    threads = as.integer(threads)
  )
  if (!is.null(demographics)) {
    flags$demographics <- .epidemic_marshal_table(demographics, file.path(tmp_dir, "demographics.csv"))
  }
  if (!is.null(contacts)) {
    flags$contacts <- .epidemic_marshal_contacts(contacts, file.path(tmp_dir, "contacts.csv"))
  }
  epidemic_run("vaccine-opt", flags = flags, binary = binary)
}

#' Run full 6-pillar parity suite returning tidy data.frames for all checkpoint tables (`epidemic parity`).
epidemic_parity <- function(
  data = NULL,
  dates = NULL,
  demographics = NULL,
  contacts = NULL,
  r0 = NULL,
  mean_si = NULL,
  std_si = NULL,
  window = NULL,
  threads = 0L,
  binary = NULL
) {
  tmp_dir <- tempfile("epidemic_r_parity_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  flags <- list(
    r0 = r0,
    `mean-si` = mean_si,
    `std-si` = std_si,
    window = if (!is.null(window)) as.integer(window) else NULL,
    threads = as.integer(threads)
  )
  if (!is.null(data)) {
    flags$input <- .epidemic_marshal_data(data, file.path(tmp_dir, "input.csv"), dates = dates)
  }
  if (!is.null(demographics)) {
    flags$demographics <- .epidemic_marshal_table(demographics, file.path(tmp_dir, "demographics.csv"))
  }
  if (!is.null(contacts)) {
    flags$contacts <- .epidemic_marshal_contacts(contacts, file.path(tmp_dir, "contacts.csv"))
  }
  epidemic_run("parity", flags = flags, binary = binary)
}

# ---------------------------------------------------------------------------
# Runnable standalone example (`Rscript wrappers/r/epidemic.R`)
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  cat("Binary:", epidemic_find_binary(), "\n")

  ngm <- epidemic_ngm(r0 = 2.5)
  cat(sprintf(
    "NGM R0 = %.6f | q = %.6f | sum(v) = %.6f\n",
    ngm$spectral_radius_r0,
    ngm$calibrated_transmissibility_q,
    sum(ngm$right_perron_eigenvector)
  ))

  cases <- round(25 * exp(0.055 * seq(0, 59)))
  est <- epidemic_estimate(data = cases, threads = 2L)
  cat(sprintf(
    "EpiEstim last Rt = %.4f [%.4f, %.4f] | QMLE R_hat = %.4f (HC1 SE = %.4f)\n",
    est$epiestim$last_rt_mean,
    est$epiestim$last_rt_q025,
    est$epiestim$last_rt_q975,
    est$renewal_qmle$r_hat,
    est$renewal_qmle$se_sandwich_hc1
  ))

  ert <- epidemic_ert(horizon = 250L)
  cat("\nTidy ERT (250w) data.frame:\n")
  print(as.data.frame(ert), row.names = FALSE)
}

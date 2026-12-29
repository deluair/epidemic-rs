*! epidemic.ado -- Zero-dependency Stata wrapper for the pure-Rust `epidemic` CLI
*! Version 0.1.0 (epidemic-rs)
*!
*! Calls the compiled Rust binary (`epidemic`, crate `epidemic-cli`) via a
*! temporary CSV file and `shell`, parses the resulting deterministic JSON
*! using built-in Mata (zero SSC packages required), and stores all numeric
*! scalars, macros, and vectors into BOTH `e()` and `r()`.
*!
*! Syntax:
*!   epidemic [varlist] [if] [in] [, subcommand(string) input(string)
*!       demographics(string) contacts(string) datevar(varname)
*!       casescol(string) beta(string) sigma(string) gamma(string)
*!       population(string) i0(string) r0(string) days(string)
*!       trajectories(string) horizon(string) meansi(string) stdsi(string)
*!       window(string) priormean(string) priorstd(string) kappa(string)
*!       deltav(string) tax(string) supplyfrac(string) maxuptake(string)
*!       objective(string) seed(string) threads(integer 0) bin(string)
*!       rawjson(string) quiet]
*!
*! Examples:
*!   * 1. Cori et al. (2013) EpiEstim + Renewal QMLE on active dataset variable `cases`
*!   epidemic cases, subcommand(estimate) threads(2)
*!   display e(epi_last_rt_mean) " | " e(qmle_r_hat) " | " r(epi_last_rt_mean)
*!
*!   * 2. ERT (2021) 250-week Epi-Macro equilibrium (parameter-only)
*!   epidemic, subcommand(ert) horizon(250) tax(0.20)
*!   display e(peak_infected) " | " e(trough_consumption_pct) " | " e(max_euler_residual)
*!
*!   * 3. Exact 16-age-group POLYMOD NGM R0 + Perron eigenvector matrix
*!   epidemic, subcommand(ngm) r0(2.5)
*!   matrix list e(right_perron_eigenvector)
*!
*!   * 4. Optimal age-targeted vaccine allocation from demographics in memory
*!   epidemic age_group population ifr, subcommand(vaccine-opt) objective(deaths) supplyfrac(0.25)

program define epidemic, eclass
    version 16.0

    syntax [varlist(default=none)] [if] [in] [, ///
        SUBcommand(string) ///
        INPUT(string) ///
        DEMOgraphics(string) ///
        CONTacts(string) ///
        DATEvar(varname) ///
        CASEScol(string) ///
        BETA(string) ///
        SIGMA(string) ///
        GAMMA(string) ///
        POPulation(string) ///
        I0(string) ///
        R0(string) ///
        DAYS(string) ///
        TRAJectories(string) ///
        HORizon(string) ///
        MEANsi(string) ///
        STDsi(string) ///
        WINdow(string) ///
        PRIORmean(string) ///
        PRIORstd(string) ///
        KAPpa(string) ///
        DELtav(string) ///
        TAX(string) ///
        SUPPlyfrac(string) ///
        MAXuptake(string) ///
        OBJective(string) ///
        SEED(string) ///
        THReads(integer 0) ///
        BIN(string) ///
        RAWjson(string) ///
        QUIet ///
    ]

    * ---- 1. Validate subcommand ----
    local subcmd = strtrim(lower(`"`subcommand'"'))
    if `"`subcmd'"' == "" {
        local subcmd "estimate"
    }
    local valid_cmds "estimate epiestim ngm sir seir seirv ert vaccine-opt parity bench"
    local cmd_ok 0
    foreach c of local valid_cmds {
        if "`subcmd'" == "`c'" {
            local cmd_ok 1
        }
    }
    if !`cmd_ok' {
        display as error `"epidemic: invalid subcommand(`subcmd'). Expected one of: `valid_cmds'"'
        exit 198
    }

    * ---- 2. Validate numeric string options if supplied ----
    local num_opts "beta sigma gamma population i0 r0 days trajectories horizon meansi stdsi window priormean priorstd kappa deltav tax supplyfrac maxuptake seed"
    foreach opt of local num_opts {
        if `"``opt''"' != "" {
            capture confirm number ``opt''
            if _rc != 0 {
                display as error `"epidemic: option `opt'(``opt'') must be numeric"'
                exit 198
            }
        }
    }

    * ---- 3. Locate compiled `epidemic` binary ----
    local exe ""
    local is_win = ("`c(os)'" == "Windows")
    local ext ""
    if `is_win' {
        local ext ".exe"
    }

    if `"`bin'"' != "" {
        capture confirm file `"`bin'"'
        if _rc != 0 {
            display as error `"epidemic: specified binary not found: `bin'"'
            exit 601
        }
        local exe `"`bin'"'
    }
    else {
        local env_bin : env EPIDEMIC_BIN
        if `"`env_bin'"' != "" {
            capture confirm file `"`env_bin'"'
            if _rc != 0 {
                display as error `"epidemic: EPIDEMIC_BIN not found: `env_bin'"'
                exit 601
            }
            local exe `"`env_bin'"'
        }
    }

    if `"`exe'"' == "" {
        local cargo_target : env CARGO_TARGET_DIR
        local cands `" "target/release/epidemic`ext'" "target/release/epidemic-cli`ext'" "target/debug/epidemic`ext'" "../../target/release/epidemic`ext'" "../../target/debug/epidemic`ext'" "'
        if `"`cargo_target'"' != "" {
            local cands `"`cands' "`cargo_target'/release/epidemic`ext'" "`cargo_target'/release/epidemic-cli`ext'" "`cargo_target'/debug/epidemic`ext'" "'
        }
        foreach cand of local cands {
            if `"`exe'"' == "" {
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    local exe `"`cand'"'
                }
            }
        }
    }

    if `"`exe'"' == "" {
        local exe "epidemic`ext'"
    }

    * ---- 4. Marshal in-memory Stata variables to temporary CSV ----
    tempfile csv_in json_out err_log
    local cli_flags ""
    local n_obs = .

    if `"`varlist'"' != "" {
        if `"`input'"' != "" {
            display as error "epidemic: specify either a varlist or input(), not both"
            exit 198
        }

        marksample touse, strok
        if `"`datevar'"' != "" {
            markout `touse' `datevar', strok
        }
        quietly count if `touse'
        local n_obs = r(N)
        if `n_obs' == 0 {
            error 2000
        }

        local nvars : word count `varlist'
        if `nvars' == 1 | `nvars' == 2 {
            if !inlist("`subcmd'", "estimate", "epiestim", "parity", "bench") {
                display as error `"epidemic: incidence varlist (`nvars' var) is only valid with subcommand(estimate|epiestim|parity|bench)"'
                exit 198
            }
        }
        if `nvars' == 1 {
            confirm numeric variable `varlist'
            preserve
                quietly keep if `touse'
                tempvar __date __cases
                if `"`datevar'"' != "" {
                    capture confirm string variable `datevar'
                    if _rc == 0 {
                        quietly gen strL `__date' = `datevar'
                    }
                    else {
                        local dfmt : format `datevar'
                        if substr("`dfmt'", 1, 3) == "%td" {
                            quietly gen str10 `__date' = string(`datevar', "%tdCCYY-NN-DD")
                        }
                        else {
                            quietly gen str32 `__date' = strofreal(`datevar', "%21.17g")
                        }
                    }
                }
                else {
                    quietly gen str10 `__date' = string(td(01jan2020) + _n - 1, "%tdCCYY-NN-DD")
                }
                quietly gen double `__cases' = `varlist'
                keep `__date' `__cases'
                rename `__date' date
                rename `__cases' cases
                order date cases
                quietly export delimited date cases using `"`csv_in'"', comma replace
            restore
            local cli_flags `"`cli_flags' --input "`csv_in'""'
        }
        else if `nvars' == 2 {
            tokenize `varlist'
            confirm numeric variable `2'
            preserve
                quietly keep if `touse'
                tempvar __date __cases
                capture confirm string variable `1'
                if _rc == 0 {
                    quietly gen strL `__date' = `1'
                }
                else {
                    local dfmt : format `1'
                    if substr("`dfmt'", 1, 3) == "%td" {
                        quietly gen str10 `__date' = string(`1', "%tdCCYY-NN-DD")
                    }
                    else {
                        quietly gen str32 `__date' = strofreal(`1', "%21.17g")
                    }
                }
                quietly gen double `__cases' = `2'
                keep `__date' `__cases'
                rename `__date' date
                rename `__cases' cases
                order date cases
                quietly export delimited date cases using `"`csv_in'"', comma replace
            restore
            local cli_flags `"`cli_flags' --input "`csv_in'""'
        }
        else if `nvars' >= 3 & `nvars' <= 5 {
            if "`subcmd'" == "epiestim" {
                display as error "epidemic: subcommand(epiestim) requires 1 (cases) or 2 (date cases) variables"
                exit 198
            }
            tokenize `varlist'
            confirm numeric variable `2' `3'
            if `nvars' >= 4 confirm numeric variable `4'
            if `nvars' == 5 confirm numeric variable `5'

            preserve
                quietly keep if `touse'
                tempvar __age __pop __ifr __susc __le
                capture confirm string variable `1'
                if _rc == 0 {
                    quietly gen strL `__age' = `1'
                }
                else {
                    quietly gen str32 `__age' = strofreal(`1')
                }
                quietly gen double `__pop' = `2'
                quietly gen double `__ifr' = `3'
                if `nvars' == 3 {
                    keep `__age' `__pop' `__ifr'
                    rename `__age' age_group
                    rename `__pop' population
                    rename `__ifr' ifr
                    order age_group population ifr
                    quietly export delimited using `"`csv_in'"', comma replace
                }
                else if `nvars' == 4 {
                    quietly gen double `__susc' = `4'
                    keep `__age' `__pop' `__ifr' `__susc'
                    rename `__age' age_group
                    rename `__pop' population
                    rename `__ifr' ifr
                    rename `__susc' susceptibility
                    order age_group population ifr susceptibility
                    quietly export delimited using `"`csv_in'"', comma replace
                }
                else {
                    quietly gen double `__susc' = `4'
                    quietly gen double `__le' = `5'
                    keep `__age' `__pop' `__ifr' `__susc' `__le'
                    rename `__age' age_group
                    rename `__pop' population
                    rename `__ifr' ifr
                    rename `__susc' susceptibility
                    rename `__le' remaining_life_expectancy
                    order age_group population ifr susceptibility remaining_life_expectancy
                    quietly export delimited using `"`csv_in'"', comma replace
                }
            restore

            if inlist("`subcmd'", "ngm", "seirv", "vaccine-opt") {
                local cli_flags `"`cli_flags' --demographics "`csv_in'""'
            }
            else {
                local cli_flags `"`cli_flags' --input "`csv_in'""'
            }
        }
        else {
            display as error "epidemic: varlist must have 1 (cases), 2 (date cases), or 3-5 (age_group population ifr [susc [le]]) variables"
            exit 198
        }
    }
    else if `"`input'"' != "" {
        confirm file `"`input'"'
        local cli_flags `"`cli_flags' --input "`input'""'
    }

    if `"`demographics'"' != "" {
        confirm file `"`demographics'"'
        local cli_flags `"`cli_flags' --demographics "`demographics'""'
    }
    if `"`contacts'"' != "" {
        confirm file `"`contacts'"'
        local cli_flags `"`cli_flags' --contacts "`contacts'""'
    }

    * ---- 5. Append CLI model flags ----
    if `"`casescol'"' != ""     local cli_flags `"`cli_flags' --cases-col `casescol'"'
    if `"`beta'"' != ""         local cli_flags `"`cli_flags' --beta `beta'"'
    if `"`sigma'"' != ""        local cli_flags `"`cli_flags' --sigma `sigma'"'
    if `"`gamma'"' != ""        local cli_flags `"`cli_flags' --gamma `gamma'"'
    if `"`population'"' != ""   local cli_flags `"`cli_flags' --population `population'"'
    if `"`i0'"' != ""           local cli_flags `"`cli_flags' --i0 `i0'"'
    if `"`r0'"' != ""           local cli_flags `"`cli_flags' --r0 `r0'"'
    if `"`days'"' != ""         local cli_flags `"`cli_flags' --days `days'"'
    if `"`trajectories'"' != "" local cli_flags `"`cli_flags' --trajectories `trajectories'"'
    if `"`horizon'"' != ""      local cli_flags `"`cli_flags' --horizon `horizon'"'
    if `"`meansi'"' != ""       local cli_flags `"`cli_flags' --mean-si `meansi'"'
    if `"`stdsi'"' != ""        local cli_flags `"`cli_flags' --std-si `stdsi'"'
    if `"`window'"' != ""       local cli_flags `"`cli_flags' --window `window'"'
    if `"`priormean'"' != ""    local cli_flags `"`cli_flags' --prior-mean `priormean'"'
    if `"`priorstd'"' != ""     local cli_flags `"`cli_flags' --prior-std `priorstd'"'
    if `"`kappa'"' != ""        local cli_flags `"`cli_flags' --kappa `kappa'"'
    if `"`deltav'"' != ""       local cli_flags `"`cli_flags' --delta-v `deltav'"'
    if `"`tax'"' != ""          local cli_flags `"`cli_flags' --tax `tax'"'
    if `"`supplyfrac'"' != ""   local cli_flags `"`cli_flags' --supply-frac `supplyfrac'"'
    if `"`maxuptake'"' != ""    local cli_flags `"`cli_flags' --max-uptake `maxuptake'"'
    if `"`objective'"' != ""    local cli_flags `"`cli_flags' --objective `objective'"'
    if `"`seed'"' != ""         local cli_flags `"`cli_flags' --seed `seed'"'

    if inlist("`subcmd'", "estimate", "epiestim", "vaccine-opt", "parity", "bench") {
        local cli_flags `"`cli_flags' --threads `threads'"'
    }
    else if "`subcmd'" == "seirv" & `"`trajectories'"' != "" {
        if real("`trajectories'") > 1 {
            local cli_flags `"`cli_flags' --threads `threads'"'
        }
    }

    * ---- 6. Execute pure-Rust binary via shell ----
    if `is_win' {
        quietly shell "`exe'" `subcmd' `cli_flags' --output "`json_out'" > NUL 2> "`err_log'"
    }
    else {
        quietly shell "`exe'" `subcmd' `cli_flags' --output "`json_out'" > /dev/null 2> "`err_log'"
    }

    capture confirm file `"`json_out'"'
    if _rc != 0 {
        display as error `"epidemic: Rust CLI execution failed (`exe' `subcmd')."'
        capture confirm file `"`err_log'"'
        if _rc == 0 {
            display as error "CLI stderr:"
            type `"`err_log'"'
        }
        display as error "Hint: build with `cargo build --release` or pass bin(/path/to/epidemic)."
        exit 198
    }

    if `"`rawjson'"' != "" {
        quietly copy `"`json_out'"' `"`rawjson'"', replace
    }

    * ---- 7. Parse JSON in built-in Mata & stage double-precision scalars/vectors ----
    local _ep_ns 0
    local _ep_nm 0
    local _ep_nv 0
    local _ep_snames ""
    local _ep_mnames ""
    local _ep_vnames ""

    mata: _ep_parse_and_stage(st_local("json_out"))

    * ---- 8. Post results to e() ----
    ereturn clear
    if !missing(`n_obs') {
        ereturn scalar N = `n_obs'
    }
    if `_ep_ns' > 0 {
        forvalues i = 1/`_ep_ns' {
            local sname : word `i' of `_ep_snames'
            ereturn scalar `sname' = scalar(__ep_s_`i')
        }
    }
    if `_ep_nv' > 0 {
        forvalues i = 1/`_ep_nv' {
            local vname : word `i' of `_ep_vnames'
            tempname mtmp
            matrix `mtmp' = __ep_v_`i'
            ereturn matrix `vname' = `mtmp', copy
        }
    }
    if `_ep_nm' > 0 {
        forvalues i = 1/`_ep_nm' {
            local mname : word `i' of `_ep_mnames'
            ereturn local `mname' `"`_ep_mval_`i''"'
        }
    }
    ereturn local cmd "epidemic"
    ereturn local subcommand "`subcmd'"
    ereturn local binary `"`exe'"'

    * ---- 9. Mirror all scalars & matrices into r() via rclass helper ----
    local sopt ""
    if `_ep_ns' > 0 local sopt `"snames(`_ep_snames')"'
    local vopt ""
    if `_ep_nv' > 0 local vopt `"vnames(`_ep_vnames')"'
    _epidemic_post_r, ns(`_ep_ns') `sopt' nv(`_ep_nv') `vopt' ///
        subcmd(`subcmd') nobs(`n_obs')

    * ---- 10. Clean temporary staging objects ----
    if `_ep_ns' > 0 {
        forvalues i = 1/`_ep_ns' {
            capture scalar drop __ep_s_`i'
        }
    }
    if `_ep_nv' > 0 {
        forvalues i = 1/`_ep_nv' {
            capture matrix drop __ep_v_`i'
        }
    }

    * ---- 11. Concise summary display ----
    if "`quiet'" == "" {
        display as text _n "{hline 72}"
        display as result "epidemic-rs" as text " (`subcmd') -- pure-Rust engine"
        display as text "{hline 72}"
        local shown = min(`_ep_ns', 14)
        if `shown' > 0 {
            forvalues i = 1/`shown' {
                local sname : word `i' of `_ep_snames'
                display as text %30s "`sname'" " = " as result %16.8g e(`sname')
            }
        }
        if `_ep_ns' > `shown' {
            local more = `_ep_ns' - `shown'
            display as text "  ... (`more' additional scalars stored in e() and r(); run {cmd:ereturn list})"
        }
        if `_ep_nv' > 0 {
            display as text "  Matrices stored in e() and r(): `_ep_vnames'"
        }
        display as text "{hline 72}"
    }
end

* Private rclass helper so both e() and r() contain every returned scalar and vector.
program define _epidemic_post_r, rclass
    version 16.0
    syntax , NS(integer) [SNAMES(string) NV(integer 0) VNAMES(string) SUBCMD(string) NOBS(string)]

    if "`nobs'" != "" & "`nobs'" != "." {
        return scalar N = real("`nobs'")
    }
    if `ns' > 0 {
        forvalues i = 1/`ns' {
            local sname : word `i' of `snames'
            return scalar `sname' = scalar(__ep_s_`i')
        }
    }
    if `nv' > 0 {
        forvalues i = 1/`nv' {
            local vname : word `i' of `vnames'
            tempname rmat
            matrix `rmat' = __ep_v_`i'
            return matrix `vname' = `rmat'
        }
    }
    return local cmd "epidemic"
    return local subcommand "`subcmd'"
end

* ===========================================================================
* Private Mata RFC 8259 JSON parser (automatically private to epidemic.ado)
* ===========================================================================
mata:
mata set matastrict on

struct _ep_parser {
    string scalar src
    real scalar pos
    real scalar len
    string colvector s_names
    real colvector s_vals
    string colvector m_names
    string colvector m_vals
    string colvector v_names
}

string scalar _ep_shorten_segment(string scalar seg)
{
    if (seg == "epiestim") return("epi")
    if (seg == "renewal_qmle") return("qmle")
    if (seg == "early_growth_rate") return("gr")
    if (seg == "seirv_16") return("seirv")
    if (seg == "ert_macro" | seg == "ert_macro_250w") return("ert")
    if (seg == "vaccine_opt_deaths" | seg == "vaccine_opt") return("vac")
    if (seg == "polymod_seirv_ngm") return("ngm")
    if (seg == "cdc_empirical_anchor") return("cdc")
    if (seg == "sir_rk45") return("sir")
    if (seg == "seir_rk45") return("seir")
    if (seg == "stage_timings_ms") return("stage")
    if (seg == "estimates") return("est")
    if (seg == "workload") return("wl")
    if (seg == "calibrated_transmissibility_q") return("calibrated_q")
    if (seg == "consumption_equivalent_loss") return("ce_loss")
    if (seg == "ensemble_attack_rate_mean") return("ens_ar_mean")
    if (seg == "ensemble_attack_rate_q025") return("ens_ar_q025")
    if (seg == "ensemble_attack_rate_q975") return("ens_ar_q975")
    if (seg == "ensemble_deaths_mean") return("ens_deaths_mean")
    if (seg == "ensemble_deaths_q025") return("ens_deaths_q025")
    if (seg == "ensemble_deaths_q975") return("ens_deaths_q975")
    if (seg == "ensemble_trajectories") return("ens_trajectories")
    if (seg == "ensemble_total_fev") return("ens_total_fev")
    if (seg == "optimal_post_vaccine_reff") return("opt_post_vac_reff")
    if (seg == "highest_contact_first") return("highest_contact")
    if (seg == "seirv_final_attack_rate_mean") return("seirv_ar_mean")
    if (seg == "seirv_final_attack_rate_q025") return("seirv_ar_q025")
    if (seg == "seirv_final_attack_rate_q975") return("seirv_ar_q975")
    if (seg == "seirv_final_deaths_mean") return("seirv_deaths_mean")
    if (seg == "seirv_trajectories_per_sec") return("seirv_traj_s")
    if (seg == "seirv_ensemble_median_ms") return("seirv_med_ms")
    if (seg == "fixed_behavior_peak_infected") return("fixed_peak_i")
    if (seg == "fixed_behavior_final_deaths") return("fixed_final_d")
    if (seg == "reff_gradient_at_10pct_doses") return("reff_grad_10pct")
    return(seg)
}

string scalar _ep_stata_name(string scalar path, string colvector existing)
{
    string rowvector parts
    string scalar out, cand, ch, base
    real scalar i, c, k

    parts = tokens(path, ".")
    out = ""
    for (i = 1; i <= cols(parts); i++) {
        if (parts[i] == ".") continue
        cand = _ep_shorten_segment(parts[i])
        out = (out == "" ? cand : out + "_" + cand)
    }

    // Sanitize to Stata identifier characters [A-Za-z0-9_], max 32 chars.
    cand = ""
    for (i = 1; i <= strlen(out); i++) {
        ch = substr(out, i, 1)
        c = ascii(ch)
        if ((c >= 65 & c <= 90) | (c >= 97 & c <= 122) | (c >= 48 & c <= 57) | ch == "_") {
            cand = cand + ch
        }
        else {
            cand = cand + "_"
        }
    }
    if (cand == "" | (ascii(substr(cand, 1, 1)) >= 48 & ascii(substr(cand, 1, 1)) <= 57)) {
        cand = "v_" + cand
    }
    if (strlen(cand) > 32) {
        cand = substr(cand, 1, 32)
    }

    // Ensure uniqueness across emitted names.
    base = cand
    k = 2
    while (anyof(existing, cand)) {
        cand = substr(base, 1, 32 - strlen(strofreal(k)) - 1) + "_" + strofreal(k)
        k = k + 1
    }
    return(cand)
}

void _ep_skip_ws(struct _ep_parser scalar p)
{
    string scalar ch
    while (p.pos <= p.len) {
        ch = substr(p.src, p.pos, 1)
        if (ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            p.pos = p.pos + 1
        }
        else {
            return
        }
    }
}

string scalar _ep_parse_string(struct _ep_parser scalar p)
{
    string scalar out, ch, esc
    if (p.pos > p.len | substr(p.src, p.pos, 1) != `"""') {
        errprintf("epidemic JSON parse error: expected quote at %g\n", p.pos)
        exit(198)
    }
    p.pos = p.pos + 1
    out = ""
    while (p.pos <= p.len) {
        ch = substr(p.src, p.pos, 1)
        p.pos = p.pos + 1
        if (ch == `"""') {
            return(out)
        }
        if (ch == "\") {
            if (p.pos > p.len) {
                errprintf("epidemic JSON parse error: unterminated escape\n")
                exit(198)
            }
            esc = substr(p.src, p.pos, 1)
            p.pos = p.pos + 1
            if (esc == "n") out = out + char(10)
            else if (esc == "r") out = out + char(13)
            else if (esc == "t") out = out + char(9)
            else if (esc == "u") {
                p.pos = p.pos + 4
                out = out + "?"
            }
            else out = out + esc
        }
        else {
            out = out + ch
        }
    }
    errprintf("epidemic JSON parse error: unterminated string\n")
    exit(198)
}

real scalar _ep_parse_number(struct _ep_parser scalar p)
{
    real scalar start, val
    string scalar ch, raw
    start = p.pos
    while (p.pos <= p.len) {
        ch = substr(p.src, p.pos, 1)
        if (strpos("0123456789+-eE.", ch) > 0) {
            p.pos = p.pos + 1
        }
        else {
            break
        }
    }
    raw = substr(p.src, start, p.pos - start)
    val = strtoreal(raw)
    return(val)
}

void _ep_skip_value(struct _ep_parser scalar p)
{
    string scalar ch, sep
    _ep_skip_ws(p)
    if (p.pos > p.len) return
    ch = substr(p.src, p.pos, 1)
    if (ch == `"""') {
        (void) _ep_parse_string(p)
        return
    }
    if (ch == "{") {
        p.pos = p.pos + 1
        _ep_skip_ws(p)
        if (p.pos <= p.len & substr(p.src, p.pos, 1) == "}") {
            p.pos = p.pos + 1
            return
        }
        while (p.pos <= p.len) {
            _ep_skip_ws(p)
            (void) _ep_parse_string(p)
            _ep_skip_ws(p)
            if (substr(p.src, p.pos, 1) == ":") p.pos = p.pos + 1
            _ep_skip_value(p)
            _ep_skip_ws(p)
            sep = substr(p.src, p.pos, 1)
            p.pos = p.pos + 1
            if (sep == "}") return
        }
        return
    }
    if (ch == "[") {
        p.pos = p.pos + 1
        _ep_skip_ws(p)
        if (p.pos <= p.len & substr(p.src, p.pos, 1) == "]") {
            p.pos = p.pos + 1
            return
        }
        while (p.pos <= p.len) {
            _ep_skip_value(p)
            _ep_skip_ws(p)
            sep = substr(p.src, p.pos, 1)
            p.pos = p.pos + 1
            if (sep == "]") return
        }
        return
    }
    if (ch == "t" | ch == "n") {
        p.pos = p.pos + 4
        return
    }
    if (ch == "f") {
        p.pos = p.pos + 5
        return
    }
    (void) _ep_parse_number(p)
}

void _ep_parse_value(struct _ep_parser scalar p, string scalar path)
{
    string scalar ch, key, child_path, sep, sname, mname, vname, sval
    real scalar val, all_num, n_items
    real colvector vec

    _ep_skip_ws(p)
    if (p.pos > p.len) return
    ch = substr(p.src, p.pos, 1)

    if (ch == "{") {
        p.pos = p.pos + 1
        _ep_skip_ws(p)
        if (p.pos <= p.len & substr(p.src, p.pos, 1) == "}") {
            p.pos = p.pos + 1
            return
        }
        while (p.pos <= p.len) {
            _ep_skip_ws(p)
            key = _ep_parse_string(p)
            _ep_skip_ws(p)
            if (substr(p.src, p.pos, 1) != ":") {
                errprintf("epidemic JSON parse error: expected ':' after %s\n", key)
                exit(198)
            }
            p.pos = p.pos + 1
            child_path = (path == "" ? key : path + "." + key)
            _ep_parse_value(p, child_path)
            _ep_skip_ws(p)
            if (p.pos > p.len) break
            sep = substr(p.src, p.pos, 1)
            p.pos = p.pos + 1
            if (sep == "}") return
            if (sep != ",") {
                errprintf("epidemic JSON parse error: expected ',' or '}' at %g\n", p.pos)
                exit(198)
            }
        }
        return
    }

    if (ch == "[") {
        p.pos = p.pos + 1
        _ep_skip_ws(p)
        if (p.pos <= p.len & substr(p.src, p.pos, 1) == "]") {
            p.pos = p.pos + 1
            return
        }
        all_num = 1
        n_items = 0
        vec = J(0, 1, .)
        while (p.pos <= p.len) {
            _ep_skip_ws(p)
            ch = substr(p.src, p.pos, 1)
            if (all_num & strpos("0123456789-", ch) > 0) {
                val = _ep_parse_number(p)
                vec = vec \ val
            }
            else {
                all_num = 0
                _ep_skip_value(p)
            }
            n_items = n_items + 1
            _ep_skip_ws(p)
            if (p.pos > p.len) break
            sep = substr(p.src, p.pos, 1)
            p.pos = p.pos + 1
            if (sep == "]") break
        }
        if (all_num & rows(vec) > 0 & path != "") {
            vname = _ep_stata_name(path, p.v_names)
            p.v_names = p.v_names \ vname
            st_matrix("__ep_v_" + strofreal(rows(p.v_names)), vec)
        }
        else if (n_items > 0 & path != "") {
            sname = _ep_stata_name(path + "_n", p.s_names)
            p.s_names = p.s_names \ sname
            p.s_vals = p.s_vals \ n_items
        }
        return
    }

    if (ch == `"""') {
        sval = _ep_parse_string(p)
        if (path != "") {
            mname = _ep_stata_name(path, p.m_names)
            p.m_names = p.m_names \ mname
            p.m_vals = p.m_vals \ sval
        }
        return
    }

    if (ch == "t") {
        p.pos = p.pos + 4
        if (path != "") {
            sname = _ep_stata_name(path, p.s_names)
            p.s_names = p.s_names \ sname
            p.s_vals = p.s_vals \ 1
        }
        return
    }
    if (ch == "f") {
        p.pos = p.pos + 5
        if (path != "") {
            sname = _ep_stata_name(path, p.s_names)
            p.s_names = p.s_names \ sname
            p.s_vals = p.s_vals \ 0
        }
        return
    }
    if (ch == "n") {
        p.pos = p.pos + 4
        return
    }

    val = _ep_parse_number(p)
    if (path != "" & !missing(val)) {
        sname = _ep_stata_name(path, p.s_names)
        p.s_names = p.s_names \ sname
        p.s_vals = p.s_vals \ val
    }
}

void _ep_parse_and_stage(string scalar json_path)
{
    string colvector lines
    struct _ep_parser scalar p
    real scalar i
    string scalar snames_str, mnames_str, vnames_str

    lines = cat(json_path)
    if (rows(lines) == 0) {
        errprintf("epidemic: empty JSON output file\n")
        exit(198)
    }
    p.src = invtokens(lines', char(10))
    p.pos = 1
    p.len = strlen(p.src)
    p.s_names = J(0, 1, "")
    p.s_vals  = J(0, 1, .)
    p.m_names = J(0, 1, "")
    p.m_vals  = J(0, 1, "")
    p.v_names = J(0, 1, "")

    _ep_parse_value(p, "")

    snames_str = ""
    for (i = 1; i <= rows(p.s_names); i++) {
        st_numscalar("__ep_s_" + strofreal(i), p.s_vals[i])
        snames_str = (snames_str == "" ? p.s_names[i] : snames_str + " " + p.s_names[i])
    }

    mnames_str = ""
    for (i = 1; i <= rows(p.m_names); i++) {
        st_local("_ep_mval_" + strofreal(i), p.m_vals[i])
        mnames_str = (mnames_str == "" ? p.m_names[i] : mnames_str + " " + p.m_names[i])
    }

    vnames_str = ""
    for (i = 1; i <= rows(p.v_names); i++) {
        vnames_str = (vnames_str == "" ? p.v_names[i] : vnames_str + " " + p.v_names[i])
    }

    st_local("_ep_ns", strofreal(rows(p.s_names)))
    st_local("_ep_nm", strofreal(rows(p.m_names)))
    st_local("_ep_nv", strofreal(rows(p.v_names)))
    st_local("_ep_snames", snames_str)
    st_local("_ep_mnames", mnames_str)
    st_local("_ep_vnames", vnames_str)
}

end

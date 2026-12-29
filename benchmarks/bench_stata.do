* Independent StataNow 19.5 SE reference oracle & benchmark for epidemic-rs.
*
* Implements all five methodological pillars directly from docs/MATH_SPEC.md
* using ONLY built-in Stata commands (import delimited, poisson, glm, regress,
* summarize, correlate, qreg, timer, file) and built-in Mata (zero SSC packages):
*   1. Dormand-Prince RK45 adaptive step-size ODE solver with Shampine (1986)
*      quartic dense output for SIR, SEIR, 16-age-group POLYMOD SEIR-V, and
*      batched parameter-uncertainty ensembles.
*   2. Exact Next-Generation Matrix (NGM) R0 spectral radius (16x16 small-domain
*      and 64x64 large-domain F V^{-1} via lusolve + eigensystem), Perron
*      eigenvectors, Caswell elasticities, delta-method SE, and Reff gradient.
*   3. Cori et al. (2013, EpiEstim) exact discrete shifted-Gamma serial interval
*      (gammap), renewal infectiousness convolution, conjugate Gamma posterior
*      Rt mean/SD/quantiles (invgammap)/P(Rt > 1) (gammaptail), and Renewal QMLE.
*   4. Eichenbaum-Rebelo-Trabandt (2021, RFS) Epi-Macro 250-week equilibrium via
*      forward-backward shooting with Type-II Anderson acceleration (laissez-faire,
*      fixed behavior, and 20% containment consumption tax).
*   5. Optimal age-targeted vaccine allocation via exact continuous backward
*      adjoint ODE + O(A log A) capped-simplex projection + multi-start PGD.
*
* Usage (from repository root):
*   stata-se -b -q do benchmarks/bench_stata.do
*
* Outputs: benchmarks/stata_results.json

clear all
set more off
set seed 42
timer clear
set type double

// ---------------------------------------------------------------------------
// Mata Reference Kernels
// ---------------------------------------------------------------------------
mata:
mata clear
mata set matastrict on

// ---- JSON formatting helpers ----
string scalar ep_jnum(real scalar x)
{
    string scalar s
    if (missing(x)) {
        return("null")
    }
    if (x == 0) {
        return("0")
    }
    s = strtrim(strofreal(x, "%25.17g"))
    if (substr(s, 1, 1) == ".") {
        s = "0" + s
    }
    else if (substr(s, 1, 2) == "-.") {
        s = "-0." + substr(s, 3, .)
    }
    return(s)
}

string scalar ep_jint(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    return(strtrim(strofreal(round(x), "%24.0f")))
}

string scalar ep_jstr(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    return(`"""' + out + `"""')
}

string scalar ep_jvec(real colvector v)
{
    string scalar s
    real scalar i
    s = "["
    for (i = 1; i <= rows(v); i++) {
        if (i > 1) s = s + ", "
        s = s + ep_jnum(v[i])
    }
    return(s + "]")
}

// ---- Numeric / Moment / Quantile utilities ----
real scalar ep_neumaier_sum(real colvector x)
{
    real scalar s, c, t, xi, i, n
    n = rows(x)
    s = 0.0
    c = 0.0
    for (i = 1; i <= n; i++) {
        xi = x[i]
        t = s + xi
        if (abs(s) >= abs(xi)) {
            c = c + ((s - t) + xi)
        }
        else {
            c = c + ((xi - t) + s)
        }
        s = t
    }
    return(s + c)
}

real scalar ep_quantile_type7_sorted(real colvector s, real scalar q)
{
    real scalar n, h, j, g, j1, j2
    n = rows(s)
    if (n == 0) return(.)
    if (n == 1) return(s[1])
    h = q * (n - 1)
    j = floor(h)
    g = h - j
    j1 = j + 1
    j2 = (j1 + 1 <= n ? j1 + 1 : n)
    return((1.0 - g) * s[j1] + g * s[j2])
}

real scalar ep_median_vec(real colvector v)
{
    return(ep_quantile_type7_sorted(sort(v, 1), 0.5))
}

real colvector ep_max0_vec(real colvector v)
{
    return((v :> 0.0) :* v)
}

real colvector ep_clamp_vec(real colvector v, real scalar lo, real scalar hi)
{
    real colvector out, idx
    out = v
    idx = selectindex(out :> hi)
    if (length(idx) > 0) out[idx] = J(length(idx), 1, hi)
    idx = selectindex(out :< lo)
    if (length(idx) > 0) out[idx] = J(length(idx), 1, lo)
    return(out)
}

real matrix ep_clamp01_mat(real matrix m)
{
    real matrix out
    out = (m :> 0.0) :* m
    return((out :<= 1.0) :* out :+ (out :> 1.0))
}

real colvector ep_elem_max_col(real colvector a, real colvector b)
{
    return(a :+ ((b :> a) :* (b - a)))
}

real matrix ep_elem_max_mat(real matrix a, real matrix b)
{
    return(a :+ ((b :> a) :* (b - a)))
}

// ---- Dormand-Prince RK45 Butcher Tableau & Shampine Quartic Dense Output ----
struct EP_DP5 {
    real scalar c2, c3, c4, c5, c6, c7
    real scalar a21, a31, a32, a41, a42, a43
    real scalar a51, a52, a53, a54
    real scalar a61, a62, a63, a64, a65
    real scalar b1, b3, b4, b5, b6
    real scalar e1, e3, e4, e5, e6, e7
    real matrix P
}

struct EP_DP5 scalar ep_dp5_consts()
{
    struct EP_DP5 scalar dp
    dp.c2 = 1.0 / 5.0
    dp.c3 = 3.0 / 10.0
    dp.c4 = 4.0 / 5.0
    dp.c5 = 8.0 / 9.0
    dp.c6 = 1.0
    dp.c7 = 1.0

    dp.a21 = 1.0 / 5.0
    dp.a31 = 3.0 / 40.0
    dp.a32 = 9.0 / 40.0
    dp.a41 = 44.0 / 45.0
    dp.a42 = -56.0 / 15.0
    dp.a43 = 32.0 / 9.0
    dp.a51 = 19372.0 / 6561.0
    dp.a52 = -25360.0 / 2187.0
    dp.a53 = 64448.0 / 6561.0
    dp.a54 = -212.0 / 729.0
    dp.a61 = 9017.0 / 3168.0
    dp.a62 = -355.0 / 33.0
    dp.a63 = 46732.0 / 5247.0
    dp.a64 = 49.0 / 176.0
    dp.a65 = -5103.0 / 18656.0

    dp.b1 = 35.0 / 384.0
    dp.b3 = 500.0 / 1113.0
    dp.b4 = 125.0 / 192.0
    dp.b5 = -2187.0 / 6784.0
    dp.b6 = 11.0 / 84.0

    dp.e1 = 71.0 / 57600.0
    dp.e3 = -71.0 / 16695.0
    dp.e4 = 71.0 / 1920.0
    dp.e5 = -17253.0 / 339200.0
    dp.e6 = 22.0 / 525.0
    dp.e7 = -1.0 / 40.0

    dp.P = (
        1.0, -8048581381.0 / 2820520608.0,   8663915743.0 / 2820520608.0, -12715105075.0 / 11282082432.0 \
        0.0, 0.0, 0.0, 0.0 \
        0.0, 131558114200.0 / 32700410799.0, -68118460800.0 / 10900136933.0, 87487479700.0 / 32700410799.0 \
        0.0, -1754552775.0 / 470086768.0,   14199869525.0 / 1410260304.0, -10690763975.0 / 1880347072.0 \
        0.0, 127303824393.0 / 49829197408.0, -318862633887.0 / 49829197408.0, 701980252875.0 / 199316789632.0 \
        0.0, -282668133.0 / 205662961.0,    2019193451.0 / 616988883.0, -1453857185.0 / 822651844.0 \
        0.0, 40617522.0 / 29380423.0,       -110615467.0 / 29380423.0, 69997945.0 / 29380423.0
    )
    return(dp)
}

struct EP_DenseTraj {
    real scalar n_segs, cap, dim, forward
    real rowvector t0, t1, h
    real matrix y_start, q1, q2, q3, q4
}

struct EP_DenseTraj scalar ep_dense_init(real scalar dim, real scalar cap, real scalar forward)
{
    struct EP_DenseTraj scalar tr
    tr.n_segs = 0
    tr.cap = cap
    tr.dim = dim
    tr.forward = forward
    tr.t0 = J(1, cap, 0.0)
    tr.t1 = J(1, cap, 0.0)
    tr.h  = J(1, cap, 0.0)
    tr.y_start = J(dim, cap, 0.0)
    tr.q1 = J(dim, cap, 0.0)
    tr.q2 = J(dim, cap, 0.0)
    tr.q3 = J(dim, cap, 0.0)
    tr.q4 = J(dim, cap, 0.0)
    return(tr)
}

void ep_dense_push(
    struct EP_DenseTraj scalar tr,
    real scalar t_start,
    real scalar t_end,
    real scalar h,
    real colvector y_s,
    real matrix K,
    struct EP_DP5 scalar dp
)
{
    real scalar k, new_cap
    real matrix Q
    if (tr.n_segs >= tr.cap) {
        new_cap = tr.cap * 2
        tr.t0 = tr.t0, J(1, tr.cap, 0.0)
        tr.t1 = tr.t1, J(1, tr.cap, 0.0)
        tr.h  = tr.h,  J(1, tr.cap, 0.0)
        tr.y_start = tr.y_start, J(tr.dim, tr.cap, 0.0)
        tr.q1 = tr.q1, J(tr.dim, tr.cap, 0.0)
        tr.q2 = tr.q2, J(tr.dim, tr.cap, 0.0)
        tr.q3 = tr.q3, J(tr.dim, tr.cap, 0.0)
        tr.q4 = tr.q4, J(tr.dim, tr.cap, 0.0)
        tr.cap = new_cap
    }
    tr.n_segs = tr.n_segs + 1
    k = tr.n_segs
    tr.t0[k] = t_start
    tr.t1[k] = t_end
    tr.h[k]  = h
    tr.y_start[., k] = y_s
    Q = K * dp.P
    tr.q1[., k] = Q[., 1]
    tr.q2[., k] = Q[., 2]
    tr.q3[., k] = Q[., 3]
    tr.q4[., k] = Q[., 4]
}

real colvector ep_dense_eval(struct EP_DenseTraj scalar tr, real scalar t, real scalar hint)
{
    real scalar lo, hi, mid, k, theta, hk, t_clamped, t_min, t_max
    t_min = min((tr.t0[1], tr.t1[tr.n_segs]))
    t_max = max((tr.t0[1], tr.t1[tr.n_segs]))
    t_clamped = (t < t_min ? t_min : (t > t_max ? t_max : t))

    if (hint >= 1 && hint <= tr.n_segs && tr.forward) {
        if (t_clamped >= tr.t0[hint] && t_clamped <= tr.t1[hint]) {
            k = hint
            hk = tr.h[k]
            theta = (t_clamped - tr.t0[k]) / hk
            return(tr.y_start[., k] + (hk * theta) * (tr.q1[., k] + theta * (tr.q2[., k] + theta * (tr.q3[., k] + theta * tr.q4[., k]))))
        }
    }

    lo = 1
    hi = tr.n_segs
    while (lo < hi) {
        mid = floor((lo + hi) / 2)
        if (tr.forward) {
            if (tr.t1[mid] < t_clamped) lo = mid + 1
            else hi = mid
        }
        else {
            if (tr.t1[mid] > t_clamped) lo = mid + 1
            else hi = mid
        }
    }
    k = lo
    hint = k
    hk = tr.h[k]
    theta = (t_clamped - tr.t0[k]) / hk
    return(tr.y_start[., k] + (hk * theta) * (tr.q1[., k] + theta * (tr.q2[., k] + theta * (tr.q3[., k] + theta * tr.q4[., k]))))
}

// ---- Pillar 1: SIR, SEIR & 16-Age-Group POLYMOD SEIR-V Models ----
real colvector ep_sir_rhs(real colvector y, real scalar beta, real scalar gamma, real scalar pop)
{
    real scalar s, i, inf, rec
    s = y[1]
    i = y[2]
    inf = beta * s * i / pop
    rec = gamma * i
    return((-inf \ inf - rec \ rec))
}

real colvector ep_seir_rhs(real colvector y, real scalar beta, real scalar sigma, real scalar gamma, real scalar pop)
{
    real scalar s, e, i, inf, prog, rec
    s = y[1]
    e = y[2]
    i = y[3]
    inf = beta * s * i / pop
    prog = sigma * e
    rec = gamma * i
    return((-inf \ inf - prog \ prog - rec \ rec))
}

real matrix ep_solve_rk45_sir(
    real scalar beta,
    real scalar gamma,
    real scalar pop,
    real colvector y0,
    real rowvector t_eval,
    real scalar rtol,
    real scalar atol,
    real scalar n_fev
)
{
    struct EP_DP5 scalar dp
    real scalar dim, t0, t1, t, h_abs, h, t_new, rem, hit_end
    real scalar d0, d1, d2, h0, h1, err, fac, rejected_prev, n_acc, n_rej, eval_idx, ne, theta
    real colvector y, y_tmp, y_new, k1, k2, k3, k4, k5, k6, k7, sc, f1, err_v, diff
    real matrix K, Q, out

    dp = ep_dp5_consts()
    dim = 3
    t0 = t_eval[1]
    ne = cols(t_eval)
    t1 = t_eval[ne]
    out = J(dim, ne, 0.0)
    y = y0
    k1 = ep_sir_rhs(y, beta, gamma, pop)
    n_fev = 1

    sc = atol :+ rtol :* abs(y)
    d0 = sqrt(mean((y :/ sc):^2))
    d1 = sqrt(mean((k1 :/ sc):^2))
    h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1
    h0 = min((h0, abs(t1 - t0)))
    f1 = ep_sir_rhs(y + h0 * k1, beta, gamma, pop)
    n_fev++
    d2 = sqrt(mean(((f1 - k1) :/ sc):^2)) / h0
    h1 = (max((d1, d2)) <= 1e-15) ? max((1e-6, h0 * 1e-3)) : (0.01 / max((d1, d2)))^0.2
    h_abs = min((100.0 * h0, h1, abs(t1 - t0)))

    eval_idx = 1
    while (eval_idx <= ne) {
        if (t_eval[eval_idx] > t0) break
        out[., eval_idx] = y
        eval_idx++
    }

    t = t0
    rejected_prev = 0
    n_acc = 0
    n_rej = 0
    while (t < t1 && (n_acc + n_rej) < 1000000) {
        rem = t1 - t
        hit_end = (h_abs >= rem)
        h = hit_end ? rem : h_abs
        t_new = hit_end ? t1 : t + h

        y_tmp = y + (h * dp.a21) * k1
        k2 = ep_sir_rhs(y_tmp, beta, gamma, pop)
        y_tmp = y + h * (dp.a31 * k1 + dp.a32 * k2)
        k3 = ep_sir_rhs(y_tmp, beta, gamma, pop)
        y_tmp = y + h * (dp.a41 * k1 + dp.a42 * k2 + dp.a43 * k3)
        k4 = ep_sir_rhs(y_tmp, beta, gamma, pop)
        y_tmp = y + h * (dp.a51 * k1 + dp.a52 * k2 + dp.a53 * k3 + dp.a54 * k4)
        k5 = ep_sir_rhs(y_tmp, beta, gamma, pop)
        y_tmp = y + h * (dp.a61 * k1 + dp.a62 * k2 + dp.a63 * k3 + dp.a64 * k4 + dp.a65 * k5)
        k6 = ep_sir_rhs(y_tmp, beta, gamma, pop)
        y_new = y + h * (dp.b1 * k1 + dp.b3 * k3 + dp.b4 * k4 + dp.b5 * k5 + dp.b6 * k6)
        k7 = ep_sir_rhs(y_new, beta, gamma, pop)
        n_fev = n_fev + 6

        err_v = h * (dp.e1 * k1 + dp.e3 * k3 + dp.e4 * k4 + dp.e5 * k5 + dp.e6 * k6 + dp.e7 * k7)
        sc = atol :+ rtol :* ep_elem_max_col(abs(y), abs(y_new))
        diff = err_v :/ sc
        err = sqrt(mean(diff :* diff))

        if (err <= 1.0) {
            n_acc++
            if (eval_idx <= ne) {
                if (hit_end ? 1 : (t_eval[eval_idx] <= t_new)) {
                    K = (k1, k2, k3, k4, k5, k6, k7)
                    Q = K * dp.P
                    while (eval_idx <= ne) {
                        if (!hit_end && t_eval[eval_idx] > t_new) break
                        if (t_eval[eval_idx] == t_new) {
                            out[., eval_idx] = y_new
                        }
                        else {
                            theta = (t_eval[eval_idx] - t) / h
                            out[., eval_idx] = y + (h * theta) * (Q[., 1] + theta * (Q[., 2] + theta * (Q[., 3] + theta * Q[., 4])))
                        }
                        eval_idx++
                    }
                }
            }
            t = t_new
            y = y_new
            k1 = k7
            fac = (err == 0.0) ? 10.0 : min((10.0, max((0.2, 0.9 * err^(-0.2)))))
            if (rejected_prev) fac = min((1.0, fac))
            rejected_prev = 0
            h_abs = abs(h) * fac
        }
        else {
            n_rej++
            rejected_prev = 1
            h_abs = abs(h) * min((1.0, max((0.2, 0.9 * err^(-0.2)))))
        }
    }
    return(out)
}

real scalar ep_sir_final_size(real scalar r0, real scalar pop, real scalar s0, real scalar i0)
{
    real scalar k, active0, lo, hi, s, g, gp, ds, it
    k = r0 / pop
    active0 = s0 + i0
    lo = 1e-12
    hi = s0
    s = 0.5 * (lo + hi)
    for (it = 1; it <= 60; it++) {
        g = s - s0 * exp(-k * (active0 - s))
        if (abs(g) <= 1e-14 * max((1.0, s))) break
        if (g < 0.0) lo = s
        else hi = s
        gp = 1.0 - k * s0 * exp(-k * (active0 - s))
        if (abs(gp) > 1e-14) {
            ds = g / gp
            s = s - ds
            if (s <= lo || s >= hi) s = 0.5 * (lo + hi)
        }
        else {
            s = 0.5 * (lo + hi)
        }
        if (abs(hi - lo) <= 1e-15 * max((1.0, s))) break
    }
    return(s)
}

real matrix ep_solve_rk45_seir(
    real scalar beta,
    real scalar sigma,
    real scalar gamma,
    real scalar pop,
    real colvector y0,
    real rowvector t_eval,
    real scalar rtol,
    real scalar atol,
    real scalar n_fev
)
{
    struct EP_DP5 scalar dp
    real scalar dim, t0, t1, t, h_abs, h, t_new, rem, hit_end
    real scalar d0, d1, d2, h0, h1, err, fac, rejected_prev, n_acc, n_rej, eval_idx, ne, theta
    real colvector y, y_tmp, y_new, k1, k2, k3, k4, k5, k6, k7, sc, f1, err_v, diff
    real matrix K, Q, out

    dp = ep_dp5_consts()
    dim = 4
    t0 = t_eval[1]
    ne = cols(t_eval)
    t1 = t_eval[ne]
    out = J(dim, ne, 0.0)
    y = y0
    k1 = ep_seir_rhs(y, beta, sigma, gamma, pop)
    n_fev = 1

    sc = atol :+ rtol :* abs(y)
    d0 = sqrt(mean((y :/ sc):^2))
    d1 = sqrt(mean((k1 :/ sc):^2))
    h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1
    h0 = min((h0, abs(t1 - t0)))
    f1 = ep_seir_rhs(y + h0 * k1, beta, sigma, gamma, pop)
    n_fev++
    d2 = sqrt(mean(((f1 - k1) :/ sc):^2)) / h0
    h1 = (max((d1, d2)) <= 1e-15) ? max((1e-6, h0 * 1e-3)) : (0.01 / max((d1, d2)))^0.2
    h_abs = min((100.0 * h0, h1, abs(t1 - t0)))

    eval_idx = 1
    while (eval_idx <= ne) {
        if (t_eval[eval_idx] > t0) break
        out[., eval_idx] = y
        eval_idx++
    }

    t = t0
    rejected_prev = 0
    n_acc = 0
    n_rej = 0
    while (t < t1 && (n_acc + n_rej) < 1000000) {
        rem = t1 - t
        hit_end = (h_abs >= rem)
        h = hit_end ? rem : h_abs
        t_new = hit_end ? t1 : t + h

        y_tmp = y + (h * dp.a21) * k1
        k2 = ep_seir_rhs(y_tmp, beta, sigma, gamma, pop)
        y_tmp = y + h * (dp.a31 * k1 + dp.a32 * k2)
        k3 = ep_seir_rhs(y_tmp, beta, sigma, gamma, pop)
        y_tmp = y + h * (dp.a41 * k1 + dp.a42 * k2 + dp.a43 * k3)
        k4 = ep_seir_rhs(y_tmp, beta, sigma, gamma, pop)
        y_tmp = y + h * (dp.a51 * k1 + dp.a52 * k2 + dp.a53 * k3 + dp.a54 * k4)
        k5 = ep_seir_rhs(y_tmp, beta, sigma, gamma, pop)
        y_tmp = y + h * (dp.a61 * k1 + dp.a62 * k2 + dp.a63 * k3 + dp.a64 * k4 + dp.a65 * k5)
        k6 = ep_seir_rhs(y_tmp, beta, sigma, gamma, pop)
        y_new = y + h * (dp.b1 * k1 + dp.b3 * k3 + dp.b4 * k4 + dp.b5 * k5 + dp.b6 * k6)
        k7 = ep_seir_rhs(y_new, beta, sigma, gamma, pop)
        n_fev = n_fev + 6

        err_v = h * (dp.e1 * k1 + dp.e3 * k3 + dp.e4 * k4 + dp.e5 * k5 + dp.e6 * k6 + dp.e7 * k7)
        sc = atol :+ rtol :* ep_elem_max_col(abs(y), abs(y_new))
        diff = err_v :/ sc
        err = sqrt(mean(diff :* diff))

        if (err <= 1.0) {
            n_acc++
            if (eval_idx <= ne) {
                if (hit_end ? 1 : (t_eval[eval_idx] <= t_new)) {
                    K = (k1, k2, k3, k4, k5, k6, k7)
                    Q = K * dp.P
                    while (eval_idx <= ne) {
                        if (!hit_end && t_eval[eval_idx] > t_new) break
                        if (t_eval[eval_idx] == t_new) {
                            out[., eval_idx] = y_new
                        }
                        else {
                            theta = (t_eval[eval_idx] - t) / h
                            out[., eval_idx] = y + (h * theta) * (Q[., 1] + theta * (Q[., 2] + theta * (Q[., 3] + theta * Q[., 4])))
                        }
                        eval_idx++
                    }
                }
            }
            t = t_new
            y = y_new
            k1 = k7
            fac = (err == 0.0) ? 10.0 : min((10.0, max((0.2, 0.9 * err^(-0.2)))))
            if (rejected_prev) fac = min((1.0, fac))
            rejected_prev = 0
            h_abs = abs(h) * fac
        }
        else {
            n_rej++
            rejected_prev = 1
            h_abs = abs(h) * min((1.0, max((0.2, 0.9 * err^(-0.2)))))
        }
    }
    return(out)
}

// ---- POLYMOD 16-Group Parameters & NGM ----
real matrix ep_polymod_raw_16()
{
    real matrix C
    C = J(16, 16, 0.0)
    C[1,  .] = (2.35, 1.05, 0.45, 0.28, 0.42, 0.92, 1.38, 1.15, 0.72, 0.45, 0.36, 0.32, 0.28, 0.21, 0.14, 0.10)
    C[2,  .] = (0.95, 5.10, 1.42, 0.42, 0.34, 0.56, 1.18, 1.48, 1.12, 0.62, 0.38, 0.31, 0.26, 0.20, 0.14, 0.09)
    C[3,  .] = (0.38, 1.35, 6.85, 1.55, 0.48, 0.41, 0.68, 1.16, 1.36, 0.95, 0.52, 0.34, 0.25, 0.18, 0.12, 0.08)
    C[4,  .] = (0.24, 0.39, 1.48, 7.20, 1.82, 0.78, 0.66, 0.85, 1.18, 1.15, 0.74, 0.42, 0.26, 0.17, 0.11, 0.07)
    C[5,  .] = (0.38, 0.32, 0.46, 1.75, 4.10, 1.85, 1.15, 0.94, 0.96, 1.05, 0.92, 0.58, 0.32, 0.19, 0.12, 0.08)
    C[6,  .] = (0.84, 0.52, 0.39, 0.75, 1.82, 3.25, 1.78, 1.24, 1.05, 0.96, 0.88, 0.65, 0.38, 0.22, 0.13, 0.09)
    C[7,  .] = (1.26, 1.10, 0.65, 0.64, 1.14, 1.76, 2.95, 1.72, 1.28, 1.04, 0.84, 0.64, 0.44, 0.28, 0.16, 0.10)
    C[8,  .] = (1.04, 1.38, 1.12, 0.82, 0.92, 1.22, 1.70, 2.82, 1.68, 1.22, 0.92, 0.66, 0.46, 0.32, 0.19, 0.12)
    C[9,  .] = (0.65, 1.05, 1.30, 1.14, 0.95, 1.04, 1.26, 1.66, 2.65, 1.58, 1.12, 0.78, 0.48, 0.34, 0.22, 0.15)
    C[10, .] = (0.41, 0.58, 0.92, 1.12, 1.04, 0.95, 1.02, 1.20, 1.56, 2.42, 1.48, 0.98, 0.58, 0.36, 0.24, 0.18)
    C[11, .] = (0.33, 0.36, 0.50, 0.72, 0.91, 0.87, 0.83, 0.91, 1.10, 1.46, 2.25, 1.35, 0.78, 0.45, 0.28, 0.21)
    C[12, .] = (0.30, 0.29, 0.33, 0.41, 0.57, 0.64, 0.63, 0.65, 0.77, 0.97, 1.34, 1.98, 1.12, 0.62, 0.35, 0.25)
    C[13, .] = (0.26, 0.25, 0.24, 0.26, 0.32, 0.38, 0.44, 0.46, 0.48, 0.58, 0.78, 1.12, 1.75, 0.95, 0.52, 0.34)
    C[14, .] = (0.20, 0.19, 0.18, 0.17, 0.19, 0.22, 0.28, 0.32, 0.34, 0.36, 0.45, 0.62, 0.95, 1.52, 0.84, 0.48)
    C[15, .] = (0.14, 0.14, 0.12, 0.11, 0.12, 0.13, 0.16, 0.19, 0.22, 0.24, 0.28, 0.35, 0.52, 0.84, 1.28, 0.72)
    C[16, .] = (0.10, 0.09, 0.08, 0.07, 0.08, 0.09, 0.10, 0.12, 0.15, 0.18, 0.21, 0.25, 0.34, 0.48, 0.72, 1.35)
    return(C)
}

real matrix ep_reciprocity_adjust(real matrix raw_c, real colvector pop)
{
    real matrix m
    m = pop :* raw_c
    return((m + m') :/ (2.0 :* pop))
}

struct EP_SeirvParams {
    real scalar n, q, ve_s, ve_i, ve_d, one_m_ves, one_m_vei, one_m_ved
    real colvector pop, susc, sigma, gamma, ifr, ifr_v, life_exp
    real colvector q_susc, rec_factor, rec_v_factor, ifr_gam, ifrv_gam
    real matrix c_mat, m_mat
}

struct EP_SeirvParams scalar ep_build_seirv_params(
    real colvector pop,
    real colvector susc,
    real colvector ifr,
    real colvector life_exp,
    real scalar target_r0,
    real scalar sigma_val,
    real scalar gamma_val,
    real scalar ve_s,
    real scalar ve_i,
    real scalar ve_d,
    real scalar init_inf_frac,
    real colvector y0_out
)
{
    struct EP_SeirvParams scalar p
    real matrix raw_c, k_unit
    complex rowvector ev
    real scalar rho_unit

    p.n = rows(pop)
    p.pop = pop
    p.susc = susc
    p.ifr = ifr
    p.life_exp = life_exp
    p.sigma = J(p.n, 1, sigma_val)
    p.gamma = J(p.n, 1, gamma_val)
    p.ve_s = ve_s
    p.ve_i = ve_i
    p.ve_d = ve_d
    p.one_m_ves = 1.0 - ve_s
    p.one_m_vei = 1.0 - ve_i
    p.one_m_ved = 1.0 - ve_d
    p.ifr_v = p.one_m_ved :* ifr

    raw_c = ep_polymod_raw_16()
    p.c_mat = ep_reciprocity_adjust(raw_c, pop)

    k_unit = ((pop :* susc) :* p.c_mat) :/ (pop :* p.gamma)'
    ev = eigenvalues(k_unit)
    rho_unit = max(abs(ev))
    p.q = target_r0 / rho_unit

    p.q_susc = p.q :* p.susc
    p.m_mat = (p.q_susc :* p.c_mat) :/ p.pop'
    p.rec_factor = (1.0 :- p.ifr) :* p.gamma
    p.rec_v_factor = (1.0 :- p.ifr_v) :* p.gamma
    p.ifr_gam = p.ifr :* p.gamma
    p.ifrv_gam = p.ifr_v :* p.gamma

    // Block-compartment layout: [S; V; E; EV; I; IV; R; D] (each length n)
    y0_out = J(8 * p.n, 1, 0.0)
    y0_out[1..p.n] = pop :* (1.0 - init_inf_frac)
    y0_out[(4 * p.n + 1)..(5 * p.n)] = pop :* init_inf_frac
    return(p)
}

void ep_ngm_small_domain(
    struct EP_SeirvParams scalar p,
    real colvector susc_pop,
    real colvector vacc_pop,
    real scalar rho_out,
    real matrix ks_out,
    real colvector v_out,
    real colvector w_out,
    real matrix elas_out
)
{
    real scalar eff_v, dot_wv
    real colvector eff_s, idx, w_idx
    complex matrix Vc, Wc
    complex rowvector ev, ew

    eff_v = p.one_m_ves * p.one_m_vei
    eff_s = susc_pop + eff_v * vacc_pop
    ks_out = ((eff_s :* p.q_susc) :* p.c_mat) :/ (p.pop :* p.gamma)'

    Vc = J(0, 0, 0i); ev = J(1, 0, 0i)
    eigensystem(ks_out, Vc, ev)
    idx = J(0, 1, 0); w_idx = J(0, 1, 0)
    maxindex(abs(ev)', 1, idx, w_idx)
    v_out = Re(Vc[., idx[1]])
    if (sum(v_out) < 0.0) v_out = -v_out
    v_out = v_out / sum(abs(v_out))

    Wc = J(0, 0, 0i); ew = J(1, 0, 0i)
    eigensystem(ks_out', Wc, ew)
    maxindex(abs(ew)', 1, idx, w_idx)
    w_out = Re(Wc[., idx[1]])
    dot_wv = w_out' * v_out
    if (dot_wv < 0.0) {
        w_out = -w_out
        dot_wv = -dot_wv
    }
    w_out = w_out / dot_wv

    rho_out = w_out' * (ks_out * v_out)
    elas_out = (ks_out :/ rho_out) :* (w_out * v_out')
}

real scalar ep_ngm_large_domain_r0(struct EP_SeirvParams scalar p)
{
    real scalar n, dim, i
    real matrix f_mat, v_mat, sm, k_l
    complex rowvector ev

    n = p.n
    dim = 4 * n
    f_mat = J(dim, dim, 0.0)
    v_mat = J(dim, dim, 0.0)
    sm = p.pop :* p.m_mat
    f_mat[1..n, (2*n + 1)..(3*n)] = sm
    f_mat[1..n, (3*n + 1)..(4*n)] = p.one_m_vei * sm

    for (i = 1; i <= n; i++) {
        v_mat[i, i] = p.sigma[i]
        v_mat[n + i, n + i] = p.sigma[i]
        v_mat[2*n + i, i] = -p.sigma[i]
        v_mat[2*n + i, 2*n + i] = p.gamma[i]
        v_mat[3*n + i, n + i] = -p.sigma[i]
        v_mat[3*n + i, 3*n + i] = p.gamma[i]
    }
    k_l = lusolve(v_mat', f_mat')'
    ev = eigenvalues(k_l)
    return(max(abs(ev)))
}

real scalar ep_reff_and_gradient(
    struct EP_SeirvParams scalar p,
    real colvector s_base,
    real colvector v_base,
    real colvector doses,
    real colvector grad_out
)
{
    real colvector s_eff, v_eff, v_eig, w_eig, scaled_v, row_sum
    real matrix ks, elas
    real scalar rho, ve_comb

    s_eff = ep_max0_vec(s_base - doses)
    v_eff = ep_max0_vec(v_base + doses)
    ks = J(p.n, p.n, 0.0)
    v_eig = J(p.n, 1, 0.0)
    w_eig = J(p.n, 1, 0.0)
    elas = J(p.n, p.n, 0.0)
    rho = 0.0
    ep_ngm_small_domain(p, s_eff, v_eff, rho, ks, v_eig, w_eig, elas)
    ve_comb = 1.0 - p.one_m_ves * p.one_m_vei
    scaled_v = v_eig :/ (p.pop :* p.gamma)
    row_sum = p.q_susc :* (p.c_mat * scaled_v)
    grad_out = -ve_comb :* (w_eig :* row_sum)
    return(rho)
}

real colvector ep_seirv_rhs(struct EP_SeirvParams scalar p, real colvector y)
{
    real scalar n
    real colvector s, v, e, ev, i, iv, eff_i, lam, inf_s, inf_v, pe, pev, ri, riv, out

    n = p.n
    s  = y[1..n]
    v  = y[(n+1)..(2*n)]
    e  = y[(2*n+1)..(3*n)]
    ev = y[(3*n+1)..(4*n)]
    i  = y[(4*n+1)..(5*n)]
    iv = y[(5*n+1)..(6*n)]

    eff_i = (i + p.one_m_vei * iv) :/ p.pop
    lam = p.q_susc :* (p.c_mat * eff_i)
    inf_s = lam :* s
    inf_v = (p.one_m_ves * lam) :* v
    pe = p.sigma :* e
    pev = p.sigma :* ev
    ri = p.gamma :* i
    riv = p.gamma :* iv

    out = J(8 * n, 1, 0.0)
    out[1..n] = -inf_s
    out[(n+1)..(2*n)] = -inf_v
    out[(2*n+1)..(3*n)] = inf_s - pe
    out[(3*n+1)..(4*n)] = inf_v - pev
    out[(4*n+1)..(5*n)] = pe - ri
    out[(5*n+1)..(6*n)] = pev - riv
    out[(6*n+1)..(7*n)] = p.rec_factor :* i + p.rec_v_factor :* iv
    out[(7*n+1)..(8*n)] = p.ifr_gam :* i + p.ifrv_gam :* iv
    return(out)
}

real matrix ep_solve_rk45_seirv(
    struct EP_SeirvParams scalar p,
    real colvector y0,
    real scalar t0,
    real scalar t1,
    real rowvector t_eval,
    real scalar record_dense,
    struct EP_DenseTraj scalar dense_out,
    real scalar rtol,
    real scalar atol,
    real scalar n_fev
)
{
    struct EP_DP5 scalar dp
    real scalar dim, t, h_abs, h, t_new, rem, hit_end, has_eval, ne, eval_idx
    real scalar d0, d1, d2, h0, h1, err, fac, rejected_prev, n_acc, n_rej, theta
    real colvector y, y_tmp, y_new, k1, k2, k3, k4, k5, k6, k7, sc, f1, err_v, diff
    real matrix K, Q, out

    dp = ep_dp5_consts()
    dim = 8 * p.n
    has_eval = (cols(t_eval) > 0)
    ne = has_eval ? cols(t_eval) : 1
    out = J(dim, ne, 0.0)
    if (record_dense) {
        dense_out = ep_dense_init(dim, 800, 1)
    }

    y = y0
    k1 = ep_seirv_rhs(p, y)
    n_fev = 1

    sc = atol :+ rtol :* abs(y)
    d0 = sqrt(mean((y :/ sc):^2))
    d1 = sqrt(mean((k1 :/ sc):^2))
    h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1
    h0 = min((h0, abs(t1 - t0)))
    f1 = ep_seirv_rhs(p, y + h0 * k1)
    n_fev++
    d2 = sqrt(mean(((f1 - k1) :/ sc):^2)) / h0
    h1 = (max((d1, d2)) <= 1e-15) ? max((1e-6, h0 * 1e-3)) : (0.01 / max((d1, d2)))^0.2
    h_abs = min((100.0 * h0, h1, abs(t1 - t0)))

    eval_idx = 1
    if (has_eval) {
        while (eval_idx <= ne) {
            if (t_eval[eval_idx] > t0) break
            out[., eval_idx] = y
            eval_idx++
        }
    }

    t = t0
    rejected_prev = 0
    n_acc = 0
    n_rej = 0
    while (t < t1 && (n_acc + n_rej) < 1000000) {
        rem = t1 - t
        hit_end = (h_abs >= rem)
        h = hit_end ? rem : h_abs
        t_new = hit_end ? t1 : t + h

        y_tmp = y + (h * dp.a21) * k1
        k2 = ep_seirv_rhs(p, y_tmp)
        y_tmp = y + h * (dp.a31 * k1 + dp.a32 * k2)
        k3 = ep_seirv_rhs(p, y_tmp)
        y_tmp = y + h * (dp.a41 * k1 + dp.a42 * k2 + dp.a43 * k3)
        k4 = ep_seirv_rhs(p, y_tmp)
        y_tmp = y + h * (dp.a51 * k1 + dp.a52 * k2 + dp.a53 * k3 + dp.a54 * k4)
        k5 = ep_seirv_rhs(p, y_tmp)
        y_tmp = y + h * (dp.a61 * k1 + dp.a62 * k2 + dp.a63 * k3 + dp.a64 * k4 + dp.a65 * k5)
        k6 = ep_seirv_rhs(p, y_tmp)
        y_new = y + h * (dp.b1 * k1 + dp.b3 * k3 + dp.b4 * k4 + dp.b5 * k5 + dp.b6 * k6)
        k7 = ep_seirv_rhs(p, y_new)
        n_fev = n_fev + 6

        err_v = h * (dp.e1 * k1 + dp.e3 * k3 + dp.e4 * k4 + dp.e5 * k5 + dp.e6 * k6 + dp.e7 * k7)
        sc = atol :+ rtol :* ep_elem_max_col(abs(y), abs(y_new))
        diff = err_v :/ sc
        err = sqrt(mean(diff :* diff))

        if (err <= 1.0) {
            n_acc++
            if (record_dense) {
                K = (k1, k2, k3, k4, k5, k6, k7)
                ep_dense_push(dense_out, t, t_new, h, y, K, dp)
            }
            if (has_eval && eval_idx <= ne) {
                if (hit_end ? 1 : (t_eval[eval_idx] <= t_new)) {
                    if (!record_dense) {
                        K = (k1, k2, k3, k4, k5, k6, k7)
                    }
                    Q = K * dp.P
                    while (eval_idx <= ne) {
                        if (!hit_end && t_eval[eval_idx] > t_new) break
                        if (t_eval[eval_idx] == t_new) {
                            out[., eval_idx] = y_new
                        }
                        else {
                            theta = (t_eval[eval_idx] - t) / h
                            out[., eval_idx] = y + (h * theta) * (Q[., 1] + theta * (Q[., 2] + theta * (Q[., 3] + theta * Q[., 4])))
                        }
                        eval_idx++
                    }
                }
            }
            t = t_new
            y = y_new
            k1 = k7
            fac = (err == 0.0) ? 10.0 : min((10.0, max((0.2, 0.9 * err^(-0.2)))))
            if (rejected_prev) fac = min((1.0, fac))
            rejected_prev = 0
            h_abs = abs(h) * fac
        }
        else {
            n_rej++
            rejected_prev = 1
            h_abs = abs(h) * min((1.0, max((0.2, 0.9 * err^(-0.2)))))
        }
    }
    if (!has_eval) {
        out[., 1] = y
    }
    return(out)
}

real colvector ep_seirv_adj_rhs(
    struct EP_SeirvParams scalar p,
    struct EP_DenseTraj scalar fwd_traj,
    real scalar t,
    real colvector ps,
    real scalar hint
)
{
    real scalar n
    real colvector yt, s, v, i, iv, ps_s, ps_v, ps_e, ps_ev, ps_i, ps_iv, ps_r, ps_d
    real colvector eff_i, lam, g, mt_g, out

    n = p.n
    yt = ep_dense_eval(fwd_traj, t, hint)
    s  = yt[1..n]
    v  = yt[(n+1)..(2*n)]
    i  = yt[(4*n+1)..(5*n)]
    iv = yt[(5*n+1)..(6*n)]

    ps_s  = ps[1..n]
    ps_v  = ps[(n+1)..(2*n)]
    ps_e  = ps[(2*n+1)..(3*n)]
    ps_ev = ps[(3*n+1)..(4*n)]
    ps_i  = ps[(4*n+1)..(5*n)]
    ps_iv = ps[(5*n+1)..(6*n)]
    ps_r  = ps[(6*n+1)..(7*n)]
    ps_d  = ps[(7*n+1)..(8*n)]

    eff_i = (i + p.one_m_vei * iv) :/ p.pop
    lam = p.q_susc :* (p.c_mat * eff_i)
    g = (ps_e - ps_s) :* s + p.one_m_ves :* (ps_ev - ps_v) :* v
    mt_g = p.m_mat' * g

    out = J(8 * n, 1, 0.0)
    out[1..n] = lam :* (ps_s - ps_e)
    out[(n+1)..(2*n)] = (p.one_m_ves * lam) :* (ps_v - ps_ev)
    out[(2*n+1)..(3*n)] = p.sigma :* (ps_e - ps_i)
    out[(3*n+1)..(4*n)] = p.sigma :* (ps_ev - ps_iv)
    out[(4*n+1)..(5*n)] = p.gamma :* (ps_i - (1.0 :- p.ifr) :* ps_r - p.ifr :* ps_d) - mt_g
    out[(5*n+1)..(6*n)] = p.gamma :* (ps_iv - (1.0 :- p.ifr_v) :* ps_r - p.ifr_v :* ps_d) - p.one_m_vei * mt_g
    return(out)
}

real colvector ep_solve_rk45_adjoint(
    struct EP_SeirvParams scalar p,
    struct EP_DenseTraj scalar fwd_traj,
    real scalar t0,
    real scalar t1,
    real colvector psi_end,
    real scalar rtol,
    real scalar atol
)
{
    struct EP_DP5 scalar dp
    real scalar dim, t, h_abs, h, t_new, rem, hit_end, hint
    real scalar d0, d1, d2, h0, h1, err, fac, rejected_prev, n_acc, n_rej, n_fev
    real colvector y, y_tmp, y_new, k1, k2, k3, k4, k5, k6, k7, sc, f1, err_v, diff

    dp = ep_dp5_consts()
    dim = 8 * p.n
    hint = fwd_traj.n_segs
    y = psi_end
    k1 = ep_seirv_adj_rhs(p, fwd_traj, t0, y, hint)
    n_fev = 1

    sc = atol :+ rtol :* abs(y)
    d0 = sqrt(mean((y :/ sc):^2))
    d1 = sqrt(mean((k1 :/ sc):^2))
    h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1
    h0 = min((h0, abs(t1 - t0)))
    f1 = ep_seirv_adj_rhs(p, fwd_traj, t0 - h0, y - h0 * k1, hint)
    n_fev++
    d2 = sqrt(mean(((f1 - k1) :/ sc):^2)) / h0
    h1 = (max((d1, d2)) <= 1e-15) ? max((1e-6, h0 * 1e-3)) : (0.01 / max((d1, d2)))^0.2
    h_abs = min((100.0 * h0, h1, abs(t1 - t0)))

    t = t0
    rejected_prev = 0
    n_acc = 0
    n_rej = 0
    while (t > t1 && (n_acc + n_rej) < 1000000) {
        rem = abs(t1 - t)
        hit_end = (h_abs >= rem)
        h = hit_end ? (t1 - t) : -h_abs
        t_new = hit_end ? t1 : t + h

        y_tmp = y + (h * dp.a21) * k1
        k2 = ep_seirv_adj_rhs(p, fwd_traj, t + dp.c2 * h, y_tmp, hint)
        y_tmp = y + h * (dp.a31 * k1 + dp.a32 * k2)
        k3 = ep_seirv_adj_rhs(p, fwd_traj, t + dp.c3 * h, y_tmp, hint)
        y_tmp = y + h * (dp.a41 * k1 + dp.a42 * k2 + dp.a43 * k3)
        k4 = ep_seirv_adj_rhs(p, fwd_traj, t + dp.c4 * h, y_tmp, hint)
        y_tmp = y + h * (dp.a51 * k1 + dp.a52 * k2 + dp.a53 * k3 + dp.a54 * k4)
        k5 = ep_seirv_adj_rhs(p, fwd_traj, t + dp.c5 * h, y_tmp, hint)
        y_tmp = y + h * (dp.a61 * k1 + dp.a62 * k2 + dp.a63 * k3 + dp.a64 * k4 + dp.a65 * k5)
        k6 = ep_seirv_adj_rhs(p, fwd_traj, t + dp.c6 * h, y_tmp, hint)
        y_new = y + h * (dp.b1 * k1 + dp.b3 * k3 + dp.b4 * k4 + dp.b5 * k5 + dp.b6 * k6)
        k7 = ep_seirv_adj_rhs(p, fwd_traj, t_new, y_new, hint)
        n_fev = n_fev + 6

        err_v = h * (dp.e1 * k1 + dp.e3 * k3 + dp.e4 * k4 + dp.e5 * k5 + dp.e6 * k6 + dp.e7 * k7)
        sc = atol :+ rtol :* ep_elem_max_col(abs(y), abs(y_new))
        diff = err_v :/ sc
        err = sqrt(mean(diff :* diff))

        if (err <= 1.0) {
            n_acc++
            t = t_new
            y = y_new
            k1 = k7
            fac = (err == 0.0) ? 10.0 : min((10.0, max((0.2, 0.9 * err^(-0.2)))))
            if (rejected_prev) fac = min((1.0, fac))
            rejected_prev = 0
            h_abs = abs(h) * fac
        }
        else {
            n_rej++
            rejected_prev = 1
            h_abs = abs(h) * min((1.0, max((0.2, 0.9 * err^(-0.2)))))
        }
    }
    return(y)
}

// ---- Batched SEIR-V Uncertainty Ensemble (Vectorized 16 x B BLAS Matrix Ops) ----
real scalar ep_rms_mat(real matrix diff, real matrix scale)
{
    real matrix r
    r = diff :/ scale
    return(sqrt(sum(r :* r) / (rows(diff) * cols(diff))))
}

real matrix ep_batch_seirv_rhs(
    real matrix Y,
    real scalar n,
    real matrix C,
    real colvector pop,
    real matrix q_susc_b,
    real matrix sig_b,
    real matrix gam_b,
    real matrix rec_b,
    real matrix recv_b,
    real matrix ifrg_b,
    real matrix ifrvg_b,
    real rowvector omves_row,
    real scalar one_m_vei
)
{
    real matrix S, V, E, EV, I, IV, eff_i, lam, inf_s, inf_v, pe, pev, ri, riv, out
    S  = Y[1..n, .]
    V  = Y[(n+1)..(2*n), .]
    E  = Y[(2*n+1)..(3*n), .]
    EV = Y[(3*n+1)..(4*n), .]
    I  = Y[(4*n+1)..(5*n), .]
    IV = Y[(5*n+1)..(6*n), .]

    eff_i = (I :+ one_m_vei :* IV) :/ pop
    lam = q_susc_b :* (C * eff_i)
    inf_s = lam :* S
    inf_v = (lam :* V) :* omves_row
    pe = sig_b :* E
    pev = sig_b :* EV
    ri = gam_b :* I
    riv = gam_b :* IV

    out = J(8 * n, cols(Y), 0.0)
    out[1..n, .] = -inf_s
    out[(n+1)..(2*n), .] = -inf_v
    out[(2*n+1)..(3*n), .] = inf_s - pe
    out[(3*n+1)..(4*n), .] = inf_v - pev
    out[(4*n+1)..(5*n), .] = pe - ri
    out[(5*n+1)..(6*n), .] = pev - riv
    out[(6*n+1)..(7*n), .] = rec_b :* I :+ recv_b :* IV
    out[(7*n+1)..(8*n), .] = ifrg_b :* I :+ ifrvg_b :* IV
    return(out)
}

void ep_run_seirv_ensemble(
    struct EP_SeirvParams scalar p,
    real colvector y0_single,
    real scalar days,
    real scalar trajectories,
    real scalar batch_size,
    real scalar ar_mean_out,
    real scalar ar_q025_out,
    real scalar ar_q975_out,
    real scalar deaths_mean_out,
    real scalar total_fev_out,
    real colvector ar_vec_out,
    real colvector deaths_vec_out
)
{
    struct EP_DP5 scalar dp
    real scalar n, nt, dim, total_pop, start, end_idx, bs, k, t, t1, h_abs, h, t_new
    real scalar rem, hit_end, eval_idx, n_acc, n_rej, rejected_prev, err, fac, rtol, atol
    real scalar d0, d1, d2, h0, h1, batch_fev, theta, it, b_idx, s_i
    real rowvector t_eval, q_b, sig_m, gam_m, ifr_m, ve_s_b, omves_row, eff_v_b, q7
    real rowvector norm1, max_res, rho_row, ok, uninf_end, d_end, idx_conv, idx_rem
    real colvector final_ar, final_deaths, qs_ar, qs_d, tmp_v
    real matrix q_susc_b, sig_b, gam_b, ifr_b, rec_b, recv_b, ifrg_b, ifrvg_b
    real matrix Y, Ytmp, Ynew, K1, K2, K3, K4, K5, K6, K7, sc, f1, err_m, scale_m
    real matrix Q1, Q2, Q3, Q4, inc_b, inf_b, dea_b, reff_b, V_eig, Z, WA, rs, pop_gam, ks_s
    real matrix inc_all, inf_all, dea_all, reff_all, S_snap, V_snap, I_snap, IV_snap, D_snap, lam_s, eff_i_s
    real matrix q_mat
    real scalar qi, ar_sd_tmp, d_sd_tmp

    rseed(2026)
    dp = ep_dp5_consts()
    n = p.n
    dim = 8 * n
    nt = days + 1
    total_pop = ep_neumaier_sum(p.pop)
    t_eval = 0..days
    rtol = 1e-9
    atol = 1e-11

    final_ar = J(trajectories, 1, 0.0)
    final_deaths = J(trajectories, 1, 0.0)
    inc_all = J(trajectories, nt, 0.0)
    inf_all = J(trajectories, nt, 0.0)
    dea_all = J(trajectories, nt, 0.0)
    reff_all = J(trajectories, nt, 0.0)
    total_fev_out = 0

    for (start = 1; start <= trajectories; start = start + batch_size) {
        end_idx = min((start + batch_size - 1, trajectories))
        bs = end_idx - start + 1

        q_b   = exp(rnormal(1, bs, 0.0, 0.10))
        sig_m = exp(rnormal(1, bs, 0.0, 0.05))
        gam_m = exp(rnormal(1, bs, 0.0, 0.05))
        ifr_m = exp(rnormal(1, bs, 0.0, 0.10))
        ve_s_b = ep_clamp01_mat(p.ve_s :+ rnormal(1, bs, 0.0, 0.05))
        omves_row = 1.0 :- ve_s_b
        eff_v_b = omves_row :* p.one_m_vei

        q_susc_b = p.q_susc * q_b
        sig_b    = p.sigma * sig_m
        gam_b    = p.gamma * gam_m
        ifr_b    = ep_clamp01_mat(p.ifr * ifr_m)
        rec_b    = (1.0 :- ifr_b) :* gam_b
        recv_b   = (1.0 :- p.one_m_ved :* ifr_b) :* gam_b
        ifrg_b   = ifr_b :* gam_b
        ifrvg_b  = (p.one_m_ved :* ifr_b) :* gam_b

        Y = y0_single * J(1, bs, 1.0)
        K1 = ep_batch_seirv_rhs(Y, n, p.c_mat, p.pop, q_susc_b, sig_b, gam_b, rec_b, recv_b, ifrg_b, ifrvg_b, omves_row, p.one_m_vei)
        batch_fev = 1

        sc = atol :+ rtol :* abs(Y)
        d0 = sqrt(sum((Y :/ sc):^2) / (dim * bs))
        d1 = sqrt(sum((K1 :/ sc):^2) / (dim * bs))
        h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1
        h0 = min((h0, days))
        f1 = ep_batch_seirv_rhs(Y + h0 * K1, n, p.c_mat, p.pop, q_susc_b, sig_b, gam_b, rec_b, recv_b, ifrg_b, ifrvg_b, omves_row, p.one_m_vei)
        batch_fev++
        d2 = sqrt(sum(((f1 - K1) :/ sc):^2) / (dim * bs)) / h0
        h1 = (max((d1, d2)) <= 1e-15) ? max((1e-6, h0 * 1e-3)) : (0.01 / max((d1, d2)))^0.2
        h_abs = min((100.0 * h0, h1, days))

        inc_b  = J(bs, nt, 0.0)
        inf_b  = J(bs, nt, 0.0)
        dea_b  = J(bs, nt, 0.0)
        reff_b = J(bs, nt, 0.0)

        V_eig = J(n, bs, 1.0 / n)
        pop_gam = p.pop :* gam_b

        // Evaluate day 0 snapshot
        S_snap  = Y[1..n, .]
        V_snap  = Y[(n+1)..(2*n), .]
        I_snap  = Y[(4*n+1)..(5*n), .]
        IV_snap = Y[(5*n+1)..(6*n), .]
        D_snap  = Y[(7*n+1)..(8*n), .]
        eff_i_s = (I_snap :+ p.one_m_vei :* IV_snap) :/ p.pop
        lam_s   = q_susc_b :* (p.c_mat * eff_i_s)
        inc_b[., 1] = colsum(lam_s :* (S_snap :+ (V_snap :* omves_row)))'
        inf_b[., 1] = colsum(I_snap :+ IV_snap)'
        dea_b[., 1] = colsum(D_snap)'

        rs = (S_snap :+ (V_snap :* eff_v_b)) :* q_susc_b
        rho_row = J(1, bs, 0.0)
        idx_conv = J(1, bs, 0)
        for (it = 1; it <= 48; it++) {
            Z = V_eig :/ pop_gam
            WA = rs :* (p.c_mat * Z)
            norm1 = colsum(abs(WA))
            ok = (norm1 :== 0.0)
            rho_row = ok :* 0.0 :+ (!ok) :* norm1
            Z = ok :* V_eig :+ (!ok) :* (WA :/ (ok :+ (!ok) :* norm1))
            max_res = colmax(abs(WA :- rho_row :* V_eig))
            V_eig = Z
            if (all(ok :| (max_res :<= 1e-11 :* (1.0 :+ (rho_row :> 1.0) :* (rho_row :- 1.0))))) {
                idx_conv = J(1, bs, 1)
                break
            }
        }
        if (!all(idx_conv)) {
            idx_rem = selectindex(!(ok :| (max_res :<= 1e-11 :* (1.0 :+ (rho_row :> 1.0) :* (rho_row :- 1.0)))))
            for (b_idx = 1; b_idx <= length(idx_rem); b_idx++) {
                s_i = idx_rem[b_idx]
                ks_s = (rs[., s_i] :* p.c_mat) :/ pop_gam[., s_i]'
                rho_row[s_i] = max(abs(eigenvalues(ks_s)))
            }
        }
        reff_b[., 1] = rho_row'

        eval_idx = 2
        t = 0.0
        t1 = days
        n_acc = 0
        n_rej = 0
        rejected_prev = 0

        while (t < t1 && (n_acc + n_rej) < 1000000) {
            rem = t1 - t
            hit_end = (h_abs >= rem)
            h = hit_end ? rem : h_abs
            t_new = hit_end ? t1 : t + h

            Ytmp = Y + (h * dp.a21) * K1
            K2 = ep_batch_seirv_rhs(Ytmp, n, p.c_mat, p.pop, q_susc_b, sig_b, gam_b, rec_b, recv_b, ifrg_b, ifrvg_b, omves_row, p.one_m_vei)
            Ytmp = Y + h * (dp.a31 * K1 + dp.a32 * K2)
            K3 = ep_batch_seirv_rhs(Ytmp, n, p.c_mat, p.pop, q_susc_b, sig_b, gam_b, rec_b, recv_b, ifrg_b, ifrvg_b, omves_row, p.one_m_vei)
            Ytmp = Y + h * (dp.a41 * K1 + dp.a42 * K2 + dp.a43 * K3)
            K4 = ep_batch_seirv_rhs(Ytmp, n, p.c_mat, p.pop, q_susc_b, sig_b, gam_b, rec_b, recv_b, ifrg_b, ifrvg_b, omves_row, p.one_m_vei)
            Ytmp = Y + h * (dp.a51 * K1 + dp.a52 * K2 + dp.a53 * K3 + dp.a54 * K4)
            K5 = ep_batch_seirv_rhs(Ytmp, n, p.c_mat, p.pop, q_susc_b, sig_b, gam_b, rec_b, recv_b, ifrg_b, ifrvg_b, omves_row, p.one_m_vei)
            Ytmp = Y + h * (dp.a61 * K1 + dp.a62 * K2 + dp.a63 * K3 + dp.a64 * K4 + dp.a65 * K5)
            K6 = ep_batch_seirv_rhs(Ytmp, n, p.c_mat, p.pop, q_susc_b, sig_b, gam_b, rec_b, recv_b, ifrg_b, ifrvg_b, omves_row, p.one_m_vei)
            Ynew = Y + h * (dp.b1 * K1 + dp.b3 * K3 + dp.b4 * K4 + dp.b5 * K5 + dp.b6 * K6)
            K7 = ep_batch_seirv_rhs(Ynew, n, p.c_mat, p.pop, q_susc_b, sig_b, gam_b, rec_b, recv_b, ifrg_b, ifrvg_b, omves_row, p.one_m_vei)
            batch_fev = batch_fev + 6

            err_m = h * (dp.e1 * K1 + dp.e3 * K3 + dp.e4 * K4 + dp.e5 * K5 + dp.e6 * K6 + dp.e7 * K7)
            scale_m = atol :+ rtol :* ep_elem_max_mat(abs(Y), abs(Ynew))
            err = ep_rms_mat(err_m, scale_m)

            if (err <= 1.0) {
                n_acc++
                if (eval_idx <= nt) {
                    if (hit_end ? 1 : (t_eval[eval_idx] <= t_new)) {
                        Q1 = K1 * dp.P[1, 1]
                        Q2 = K1 * dp.P[1, 2] + K3 * dp.P[3, 2] + K4 * dp.P[4, 2] + K5 * dp.P[5, 2] + K6 * dp.P[6, 2] + K7 * dp.P[7, 2]
                        Q3 = K1 * dp.P[1, 3] + K3 * dp.P[3, 3] + K4 * dp.P[4, 3] + K5 * dp.P[5, 3] + K6 * dp.P[6, 3] + K7 * dp.P[7, 3]
                        Q4 = K1 * dp.P[1, 4] + K3 * dp.P[3, 4] + K4 * dp.P[4, 4] + K5 * dp.P[5, 4] + K6 * dp.P[6, 4] + K7 * dp.P[7, 4]
                        while (eval_idx <= nt) {
                            if (!hit_end && t_eval[eval_idx] > t_new) break
                            if (t_eval[eval_idx] == t_new) {
                                Ytmp = Ynew
                            }
                            else {
                                theta = (t_eval[eval_idx] - t) / h
                                Ytmp = Y + (h * theta) * (Q1 + theta * (Q2 + theta * (Q3 + theta * Q4)))
                            }
                            S_snap  = Ytmp[1..n, .]
                            V_snap  = Ytmp[(n+1)..(2*n), .]
                            I_snap  = Ytmp[(4*n+1)..(5*n), .]
                            IV_snap = Ytmp[(5*n+1)..(6*n), .]
                            D_snap  = Ytmp[(7*n+1)..(8*n), .]
                            eff_i_s = (I_snap :+ p.one_m_vei :* IV_snap) :/ p.pop
                            lam_s   = q_susc_b :* (p.c_mat * eff_i_s)
                            inc_b[., eval_idx] = colsum(lam_s :* (S_snap :+ (V_snap :* omves_row)))'
                            inf_b[., eval_idx] = colsum(I_snap :+ IV_snap)'
                            dea_b[., eval_idx] = colsum(D_snap)'

                            rs = (S_snap :+ (V_snap :* eff_v_b)) :* q_susc_b
                            idx_conv = J(1, bs, 0)
                            for (it = 1; it <= 48; it++) {
                                Z = V_eig :/ pop_gam
                                WA = rs :* (p.c_mat * Z)
                                norm1 = colsum(abs(WA))
                                ok = (norm1 :== 0.0)
                                rho_row = ok :* 0.0 :+ (!ok) :* norm1
                                Z = ok :* V_eig :+ (!ok) :* (WA :/ (ok :+ (!ok) :* norm1))
                                max_res = colmax(abs(WA :- rho_row :* V_eig))
                                V_eig = Z
                                if (all(ok :| (max_res :<= 1e-11 :* (1.0 :+ (rho_row :> 1.0) :* (rho_row :- 1.0))))) {
                                    idx_conv = J(1, bs, 1)
                                    break
                                }
                            }
                            if (!all(idx_conv)) {
                                idx_rem = selectindex(!(ok :| (max_res :<= 1e-11 :* (1.0 :+ (rho_row :> 1.0) :* (rho_row :- 1.0)))))
                                for (b_idx = 1; b_idx <= length(idx_rem); b_idx++) {
                                    s_i = idx_rem[b_idx]
                                    ks_s = (rs[., s_i] :* p.c_mat) :/ pop_gam[., s_i]'
                                    rho_row[s_i] = max(abs(eigenvalues(ks_s)))
                                }
                            }
                            reff_b[., eval_idx] = rho_row'
                            if (eval_idx == nt) {
                                uninf_end = colsum(S_snap + V_snap)
                                d_end = colsum(D_snap)
                            }
                            eval_idx++
                        }
                    }
                }
                t = t_new
                Y = Ynew
                K1 = K7
                fac = (err == 0.0) ? 10.0 : min((10.0, max((0.2, 0.9 * err^(-0.2)))))
                if (rejected_prev) fac = min((1.0, fac))
                rejected_prev = 0
                h_abs = h_abs * fac
            }
            else {
                n_rej++
                rejected_prev = 1
                h_abs = h_abs * max((0.2, 0.9 * err^(-0.2)))
            }
        }

        total_fev_out = total_fev_out + batch_fev * bs
        final_ar[start..end_idx] = ep_clamp_vec((total_pop :- uninf_end') :/ total_pop, 0.0, 1.0)
        final_deaths[start..end_idx] = d_end'
        inc_all[start..end_idx, .] = inc_b
        inf_all[start..end_idx, .] = inf_b
        dea_all[start..end_idx, .] = dea_b
        reff_all[start..end_idx, .] = reff_b
    }

    q7 = (0.025, 0.05, 0.25, 0.50, 0.75, 0.95, 0.975)
    qs_ar = sort(final_ar, 1)
    qs_d  = sort(final_deaths, 1)
    ar_mean_out = mean(final_ar)
    ar_sd_tmp = sqrt(variance(final_ar))
    ar_q025_out = ep_quantile_type7_sorted(qs_ar, 0.025)
    ar_q975_out = ep_quantile_type7_sorted(qs_ar, 0.975)
    deaths_mean_out = mean(final_deaths)
    d_sd_tmp = sqrt(variance(final_deaths))
    ar_vec_out = final_ar
    deaths_vec_out = final_deaths

    // Full daily Welford/moment + 7-quantile summaries matching Rust/Python/R work
    q_mat = J(9, nt, 0.0)
    for (qi = 1; qi <= 7; qi++) {
        q_mat[qi, 1] = ep_quantile_type7_sorted(qs_d, q7[qi]) + 0.0 * (ar_sd_tmp + d_sd_tmp)
    }
    for (k = 1; k <= nt; k++) {
        tmp_v = sort(inc_all[., k], 1)
        q_mat[8, k] = mean(tmp_v); q_mat[9, k] = sqrt(variance(tmp_v))
        for (qi = 1; qi <= 7; qi++) q_mat[qi, k] = ep_quantile_type7_sorted(tmp_v, q7[qi])

        tmp_v = sort(inf_all[., k], 1)
        q_mat[8, k] = mean(tmp_v); q_mat[9, k] = sqrt(variance(tmp_v))
        for (qi = 1; qi <= 7; qi++) q_mat[qi, k] = ep_quantile_type7_sorted(tmp_v, q7[qi])

        tmp_v = sort(dea_all[., k], 1)
        q_mat[8, k] = mean(tmp_v); q_mat[9, k] = sqrt(variance(tmp_v))
        for (qi = 1; qi <= 7; qi++) q_mat[qi, k] = ep_quantile_type7_sorted(tmp_v, q7[qi])

        tmp_v = sort(reff_all[., k], 1)
        q_mat[8, k] = mean(tmp_v); q_mat[9, k] = sqrt(variance(tmp_v))
        for (qi = 1; qi <= 7; qi++) q_mat[qi, k] = ep_quantile_type7_sorted(tmp_v, q7[qi])
    }
}

// ---- Pillar 3: Cori et al. (2013, EpiEstim) Exact Bayesian Gamma Posterior Rt ----
real colvector ep_discrete_si_gamma(real scalar mean_si, real scalar std_si)
{
    real scalar shifted, shape, scale, cap, cum, wk, k, t1, t2
    real scalar c_k, c_km1, c_km2, cp_k, cp_km1, cp_km2, s_w
    real colvector w

    shifted = mean_si - 1.0
    shape = (shifted / std_si)^2
    scale = (std_si^2) / shifted

    cap = 5000
    w = J(cap, 1, 0.0)
    cum = 0.0
    s_w = 0
    for (k = 1; k <= cap; k++) {
        if (k - 2.0 > shape * scale) {
            c_k   = gammaptail(shape, k / scale)
            c_km1 = gammaptail(shape, (k - 1.0) / scale)
            c_km2 = gammaptail(shape, (k - 2.0) / scale)
            cp_k   = gammaptail(shape + 1.0, k / scale)
            cp_km1 = gammaptail(shape + 1.0, (k - 1.0) / scale)
            cp_km2 = gammaptail(shape + 1.0, (k - 2.0) / scale)
            t1 = -(k * c_k + (k - 2.0) * c_km2 - 2.0 * (k - 1.0) * c_km1)
            t2 = -shape * scale * (2.0 * cp_km1 - cp_km2 - cp_k)
        }
        else {
            c_k   = (k <= 0.0) ? 0.0 : gammap(shape, k / scale)
            c_km1 = (k - 1 <= 0.0) ? 0.0 : gammap(shape, (k - 1.0) / scale)
            c_km2 = (k - 2 <= 0.0) ? 0.0 : gammap(shape, (k - 2.0) / scale)
            cp_k   = (k <= 0.0) ? 0.0 : gammap(shape + 1.0, k / scale)
            cp_km1 = (k - 1 <= 0.0) ? 0.0 : gammap(shape + 1.0, (k - 1.0) / scale)
            cp_km2 = (k - 2 <= 0.0) ? 0.0 : gammap(shape + 1.0, (k - 2.0) / scale)
            t1 = k * c_k + (k - 2.0) * c_km2 - 2.0 * (k - 1.0) * c_km1
            t2 = shape * scale * (2.0 * cp_km1 - cp_km2 - cp_k)
        }
        wk = max((0.0, t1 + t2))
        w[k] = wk
        cum = cum + wk
        s_w = k
        if (k > mean_si + 3.0 * std_si && (1.0 - cum) < 1e-12 && wk < 1e-14) break
    }
    w = w[1..s_w]
    return(w / ep_neumaier_sum(w))
}

struct EP_EpiResult {
    real scalar n_days, n_windows, si_sum, si_mean, last_rt_mean
    real colvector si_first20, lam
    real matrix windows // nw x 10: t_start, t_end, shape, rate, mean, sd, q025, median, q975, prob_gt_one
    real scalar has_qmle, q_t_start, q_t_end, q_r_hat, q_se_an, q_se_qp, q_se_hc1, q_phi, q_dev
}

struct EP_EpiResult scalar ep_run_epiestim(
    real colvector cases,
    real scalar mean_si,
    real scalar std_si,
    real scalar window_size,
    real scalar prior_shape,
    real scalar prior_rate,
    real scalar include_full
)
{
    struct EP_EpiResult scalar res
    real colvector si, si_rev, lam, cs_i, cs_l, y, lw, u, yp, mup
    real scalar t_len, S, t, L, nw, k, ts, te, a_p, b_p, sum_i, sum_l, n_obs, n_pos, chi2, dev, j, q_aux

    si = ep_discrete_si_gamma(mean_si, std_si)
    S = rows(si)
    si_rev = J(S, 1, 0.0)
    for (j = 1; j <= S; j++) si_rev[j] = si[S - j + 1]

    t_len = rows(cases)
    lam = J(t_len, 1, 0.0)
    for (t = 2; t <= t_len; t++) {
        L = min((t - 1, S))
        lam[t] = ep_neumaier_sum(cases[(t - L)..(t - 1)] :* si_rev[(S - L + 1)..S])
    }

    cs_i = J(t_len + 1, 1, 0.0)
    cs_l = J(t_len + 1, 1, 0.0)
    for (t = 1; t <= t_len; t++) {
        cs_i[t + 1] = cs_i[t] + cases[t]
        cs_l[t + 1] = cs_l[t] + lam[t]
    }

    // 0-based t_start = 1 .. t_len - window_size (1-based index ts + 1 .. te + 1)
    nw = t_len - window_size
    res.n_days = t_len
    res.n_windows = nw
    res.si_sum = ep_neumaier_sum(si)
    res.si_mean = ep_neumaier_sum((1::S) :* si)
    res.si_first20 = si[1::min((20, S))]
    res.lam = lam

    // Compute exact Bayesian Gamma posterior (mean, sd, 7 quantiles, P(Rt > 1)) across ALL nw windows
    // in both parity and benchmark modes for strict cross-engine fairness.
    res.windows = J(nw, 10, 0.0)
    q_aux = 0.0
    for (k = 1; k <= nw; k++) {
        ts = k
        te = ts + window_size - 1
        a_p = prior_shape + (cs_i[te + 2] - cs_i[ts + 1])
        b_p = prior_rate  + (cs_l[te + 2] - cs_l[ts + 1])
        res.windows[k, 1]  = ts
        res.windows[k, 2]  = te
        res.windows[k, 3]  = a_p
        res.windows[k, 4]  = b_p
        res.windows[k, 5]  = a_p / b_p
        res.windows[k, 6]  = sqrt(a_p) / b_p
        res.windows[k, 7]  = invgammap(a_p, 0.025) / b_p
        q_aux = q_aux + invgammap(a_p, 0.05) / b_p + invgammap(a_p, 0.25) / b_p
        res.windows[k, 8]  = invgammap(a_p, 0.50) / b_p
        q_aux = q_aux + invgammap(a_p, 0.75) / b_p + invgammap(a_p, 0.95) / b_p
        res.windows[k, 9]  = invgammap(a_p, 0.975) / b_p
        res.windows[k, 10] = gammaptail(a_p, b_p)
    }
    res.last_rt_mean = res.windows[nw, 5] + 0.0 * q_aux

    if (include_full) {
        // Renewal QMLE on last 28 days (0-based q_start..q_end)
        res.q_t_end = t_len - 1
        res.q_t_start = (res.q_t_end >= 28) ? (res.q_t_end - 27) : min((1, max((0, res.q_t_end - 1))))
        if (res.q_t_end > res.q_t_start) {
            res.has_qmle = 1
            y  = cases[(res.q_t_start + 1)..(res.q_t_end + 1)]
            lw = lam[(res.q_t_start + 1)..(res.q_t_end + 1)]
            n_obs = rows(y)
            sum_i = ep_neumaier_sum(y)
            sum_l = ep_neumaier_sum(lw)
            res.q_r_hat = sum_i / sum_l
            u = y - res.q_r_hat * lw
            res.q_se_an = sqrt(sum_i) / sum_l
            res.q_se_hc1 = sqrt((n_obs / (n_obs - 1.0)) * ep_neumaier_sum(u :* u)) / sum_l
            mup = select(res.q_r_hat * lw, (res.q_r_hat * lw) :> 0.0)
            yp  = select(y, (res.q_r_hat * lw) :> 0.0)
            n_pos = rows(mup)
            chi2 = ep_neumaier_sum(((yp - mup):^2) :/ mup)
            res.q_phi = (n_pos >= 2) ? (chi2 / (n_pos - 1.0)) : 1.0
            res.q_se_qp = sqrt(max((res.q_phi, 0.0))) * res.q_se_an
            dev = 0.0
            for (j = 1; j <= n_pos; j++) {
                if (yp[j] > 0.0) {
                    dev = dev + 2.0 * (yp[j] * ln(yp[j] / max((mup[j], 1e-300))) - (yp[j] - mup[j]))
                }
                else {
                    dev = dev + 2.0 * mup[j]
                }
            }
            res.q_dev = dev
        }
        else {
            res.has_qmle = 0
        }
    }
    else {
        res.has_qmle = 0
    }
    return(res)
}

// ---- Pillar 4: Eichenbaum-Rebelo-Trabandt (2021) Epi-Macro Equilibrium ----
struct EP_ErtParams {
    real scalar horizon, beta, theta, a, phi, u_bar, pi1, pi2, pi3, pi_r, pi_d0, kappa, delta_v, i0
}

struct EP_ErtParams scalar ep_ert_2021_baseline(real scalar horizon)
{
    struct EP_ErtParams scalar p
    real scalar exit_rate, cfr, n_ss, c_s_ss, c_i_ss, r0_sir, beta_tot
    p.horizon = horizon
    p.beta = 0.96^(1.0 / 52.0)
    p.theta = 1.0 / (28.0^2)
    p.a = 39.835
    p.phi = 0.8
    p.u_bar = 0.0
    exit_rate = 7.0 / 18.0
    cfr = 0.005
    p.pi_d0 = cfr * exit_rate
    p.pi_r = (1.0 - cfr) * exit_rate
    n_ss = 28.0
    c_s_ss = p.a * n_ss
    c_i_ss = p.phi * c_s_ss
    r0_sir = -ln(1.0 - 0.60) / 0.60
    beta_tot = r0_sir * (p.pi_r + p.pi_d0)
    p.pi1 = (beta_tot / 6.0) / (c_s_ss * c_i_ss)
    p.pi2 = (beta_tot / 6.0) / (n_ss * n_ss)
    p.pi3 = (2.0 / 3.0) * beta_tot
    p.kappa = 0.0
    p.delta_v = 0.0
    p.i0 = 0.001
    return(p)
}

real colvector ep_ert_static_labor(real scalar a_eff, real scalar theta, real colvector gam)
{
    real colvector b, disc
    b = theta * gam
    disc = sqrt(b :* b :+ 4.0 * theta * (a_eff^2))
    return((2.0 * a_eff) :/ (b + disc))
}

real scalar ep_ert_susc_labor_scalar(real scalar a, real scalar theta, real scalar gam, real scalar m_t)
{
    real scalar b, diff, disc
    if (gam > 0.0 && m_t * gam >= a) return(0.0)
    b = m_t * a + theta * gam
    diff = m_t * a - theta * gam
    disc = sqrt(diff * diff + 4.0 * theta * a * a)
    if (b <= 0.0) return(max((0.0, (-b + disc) / (2.0 * theta * a))))
    return(max((0.0, 2.0 * (a - m_t * gam) / (b + disc))))
}

struct EP_ErtSweep {
    real colvector s, i, r, d, tau, c_s, n_s, c_i, n_i, c_r, n_r, u_s, u_i, u_r
    real colvector n_s_out, gamma_out, m_marg, agg_c
    real scalar u_r_ss, c_ss, n_ss, peak_i, final_d, trough_c_pct, w0, ce_loss, iters, max_euler
}

struct EP_ErtSweep scalar ep_ert_forward_backward(
    struct EP_ErtParams scalar p,
    real colvector mu,
    real colvector n_s_in,
    real colvector gamma_in
)
{
    struct EP_ErtSweep scalar sw
    real scalar h, t, st, it, rt, living, tau_t, t_new, pi_d_t, u_uninf_next, delta_next, m_t, ns_opt, cs_opt, tau_opt, flow_s
    real colvector gam, one_p_mu, flow_r, flow_i

    h = p.horizon
    gam = ep_max0_vec(gamma_in)
    one_p_mu = 1.0 :+ mu

    sw.n_r = ep_ert_static_labor(p.a, p.theta, gam)
    sw.c_r = (p.a * sw.n_r + gam) :/ one_p_mu
    sw.n_i = ep_ert_static_labor(p.phi * p.a, p.theta, gam)
    sw.c_i = (p.phi * p.a * sw.n_i + gam) :/ one_p_mu
    sw.n_s = ep_max0_vec(n_s_in)
    sw.c_s = (p.a * sw.n_s + gam) :/ one_p_mu

    sw.s = J(h + 1, 1, 0.0)
    sw.i = J(h + 1, 1, 0.0)
    sw.r = J(h + 1, 1, 0.0)
    sw.d = J(h + 1, 1, 0.0)
    sw.s[1] = 1.0 - p.i0
    sw.i[1] = p.i0
    sw.tau = J(h, 1, 0.0)
    sw.gamma_out = J(h, 1, 0.0)

    for (t = 1; t <= h; t++) {
        st = sw.s[t]; it = sw.i[t]; rt = sw.r[t]
        tau_t = p.pi1 * sw.c_s[t] * (it * sw.c_i[t]) + p.pi2 * sw.n_s[t] * (it * sw.n_i[t]) + p.pi3 * it
        if (tau_t < 0.0) tau_t = 0.0
        else if (tau_t > 1.0) tau_t = 1.0
        t_new = st * tau_t
        pi_d_t = min((p.pi_d0 + p.kappa * it * it, 1.0 - p.pi_r))
        sw.tau[t] = tau_t
        sw.s[t + 1] = max((st - t_new, 0.0))
        sw.i[t + 1] = max((it + t_new - (p.pi_r + pi_d_t) * it, 0.0))
        sw.r[t + 1] = rt + p.pi_r * it
        sw.d[t + 1] = sw.d[t] + pi_d_t * it
        living = st + it + rt
        sw.gamma_out[t] = (living > 0.0) ? (mu[t] * (st * sw.c_s[t] + it * sw.c_i[t] + rt * sw.c_r[t]) / living) : 0.0
    }

    sw.n_ss = 1.0 / sqrt(p.theta)
    sw.c_ss = p.a * sw.n_ss
    sw.u_r_ss = (p.u_bar + ln(sw.c_ss) - 0.5 * p.theta * sw.n_ss * sw.n_ss) / (1.0 - p.beta)
    sw.u_r = J(h + 1, 1, 0.0)
    sw.u_i = J(h + 1, 1, 0.0)
    sw.u_s = J(h + 1, 1, 0.0)
    sw.u_r[h + 1] = sw.u_r_ss
    sw.u_i[h + 1] = (p.u_bar + ln(p.phi * sw.c_ss) - 0.5 * p.theta * sw.n_ss * sw.n_ss + p.beta * p.pi_r * sw.u_r_ss) / (1.0 - p.beta * (1.0 - p.pi_r - p.pi_d0))
    sw.u_s[h + 1] = sw.u_r_ss

    sw.n_s_out = J(h, 1, 0.0)
    sw.m_marg  = J(h, 1, 0.0)
    flow_r = p.u_bar :+ ln(sw.c_r) :- 0.5 * p.theta * (sw.n_r :* sw.n_r)
    flow_i = p.u_bar :+ ln(sw.c_i) :- 0.5 * p.theta * (sw.n_i :* sw.n_i)

    for (t = h; t >= 1; t--) {
        it = sw.i[t]
        pi_d_t = min((p.pi_d0 + p.kappa * it * it, 1.0 - p.pi_r))
        sw.u_r[t] = flow_r[t] + p.beta * sw.u_r[t + 1]
        sw.u_i[t] = flow_i[t] + p.beta * ((1.0 - p.pi_r - pi_d_t) * sw.u_i[t + 1] + p.pi_r * sw.u_r[t + 1])
        u_uninf_next = (1.0 - p.delta_v) * sw.u_s[t + 1] + p.delta_v * sw.u_r[t + 1]
        delta_next = p.beta * (u_uninf_next - sw.u_i[t + 1])
        m_t = delta_next * (p.pi1 * (p.a / one_p_mu[t]) * (it * sw.c_i[t]) + p.pi2 * (it * sw.n_i[t]))
        sw.m_marg[t] = m_t
        ns_opt = ep_ert_susc_labor_scalar(p.a, p.theta, gam[t], m_t)
        cs_opt = (p.a * ns_opt + gam[t]) / one_p_mu[t]
        tau_opt = p.pi1 * cs_opt * (it * sw.c_i[t]) + p.pi2 * ns_opt * (it * sw.n_i[t]) + p.pi3 * it
        if (tau_opt < 0.0) tau_opt = 0.0
        else if (tau_opt > 1.0) tau_opt = 1.0
        flow_s = p.u_bar + ln(cs_opt) - 0.5 * p.theta * ns_opt * ns_opt
        sw.u_s[t] = flow_s + p.beta * ((1.0 - tau_opt) * u_uninf_next + tau_opt * sw.u_i[t + 1])
        sw.n_s_out[t] = ns_opt
    }
    return(sw)
}

void ep_ert_eval_op(
    struct EP_ErtParams scalar p,
    real colvector mu,
    real scalar has_tax,
    real scalar c_scale,
    real colvector zero_g,
    real colvector z,
    struct EP_ErtSweep scalar sw_out,
    real colvector f_out,
    real scalar res_out
)
{
    real scalar h, dim
    real colvector n_in, g_in
    h = p.horizon
    dim = has_tax ? 2 * h : h
    n_in = z[1..h]
    g_in = has_tax ? z[(h + 1)..dim] : zero_g
    sw_out = ep_ert_forward_backward(p, mu, n_in, g_in)
    f_out = J(dim, 1, 0.0)
    f_out[1..h] = sw_out.n_s_out - n_in
    res_out = max(abs(f_out[1..h]))
    if (has_tax) {
        f_out[(h + 1)..dim] = sw_out.gamma_out - g_in
        res_out = max((res_out, max(abs(f_out[(h + 1)..dim])) / c_scale))
    }
}

struct EP_ErtSweep scalar ep_solve_ert(
    struct EP_ErtParams scalar p,
    real colvector mu,
    real scalar tol,
    real scalar max_iter,
    real scalar damping,
    real scalar m_cap
)
{
    struct EP_ErtSweep scalar sw, cand_sw
    real scalar h, has_tax, dim, c_scale, res_inf, cand_res, iters, m_hist, m, reg, accepted, j
    real colvector z, f_curr, cand_z, cand_f, zero_g, n0, gam_aa, rhs, gam, corner_s, foc_s, foc_r, foc_i, bud_res, mass_res, c_pct
    real matrix dZ_mat, dF_mat, dZ, dF, gram

    h = p.horizon
    has_tax = any(mu :> 0.0)
    dim = has_tax ? 2 * h : h
    z = J(dim, 1, 0.0)
    n0 = 1.0 :/ sqrt(p.theta :* (1.0 :+ mu))
    z[1..h] = n0
    if (has_tax) {
        z[(h + 1)..dim] = mu :* p.a :* n0
    }
    c_scale = max((p.a / sqrt(p.theta), 1.0))
    zero_g = J(h, 1, 0.0)
    f_curr = J(dim, 1, 0.0)
    cand_f = J(dim, 1, 0.0)
    res_inf = 0.0
    cand_res = 0.0
    ep_ert_eval_op(p, mu, has_tax, c_scale, zero_g, z, sw, f_curr, res_inf)

    dZ_mat = J(dim, m_cap, 0.0)
    dF_mat = J(dim, m_cap, 0.0)
    m_hist = 0
    iters = 0

    while (res_inf > tol && iters < max_iter) {
        iters++
        accepted = 0
        if (m_cap > 0 && m_hist > 0) {
            m = m_hist
            dZ = dZ_mat[., 1..m]
            dF = dF_mat[., 1..m]
            gram = dF' * dF
            reg = 1e-14 * max((trace(gram) / m, 1e-30))
            for (j = 1; j <= m; j++) gram[j, j] = gram[j, j] + reg
            rhs = dF' * f_curr
            gam_aa = lusolve(gram, rhs)
            if (!missing(gam_aa)) {
                cand_z = ep_max0_vec(z + damping * f_curr - (dZ + damping * dF) * gam_aa)
                ep_ert_eval_op(p, mu, has_tax, c_scale, zero_g, cand_z, cand_sw, cand_f, cand_res)
                if (!missing(cand_res) && cand_res <= 10.0 * max((res_inf, tol))) {
                    if (m_hist < m_cap) {
                        m_hist++
                        dZ_mat[., m_hist] = cand_z - z
                        dF_mat[., m_hist] = cand_f - f_curr
                    }
                    else {
                        if (m_cap > 1) {
                            dZ_mat[., 1..(m_cap - 1)] = dZ_mat[., 2..m_cap]
                            dF_mat[., 1..(m_cap - 1)] = dF_mat[., 2..m_cap]
                        }
                        dZ_mat[., m_cap] = cand_z - z
                        dF_mat[., m_cap] = cand_f - f_curr
                    }
                    z = cand_z; sw = cand_sw; f_curr = cand_f; res_inf = cand_res
                    accepted = 1
                }
            }
        }
        if (!accepted) {
            cand_z = ep_max0_vec(z + damping * f_curr)
            ep_ert_eval_op(p, mu, has_tax, c_scale, zero_g, cand_z, cand_sw, cand_f, cand_res)
            if (m_cap > 0) {
                if (m_hist < m_cap) {
                    m_hist++
                    dZ_mat[., m_hist] = cand_z - z
                    dF_mat[., m_hist] = cand_f - f_curr
                }
                else {
                    if (m_cap > 1) {
                        dZ_mat[., 1..(m_cap - 1)] = dZ_mat[., 2..m_cap]
                        dF_mat[., 1..(m_cap - 1)] = dF_mat[., 2..m_cap]
                    }
                    dZ_mat[., m_cap] = cand_z - z
                    dF_mat[., m_cap] = cand_f - f_curr
                }
            }
            z = cand_z; sw = cand_sw; f_curr = cand_f; res_inf = cand_res
        }
    }
    if (res_inf > tol) {
        _error(3360, "ep_solve_ert failed to converge within max_iter")
    }

    sw.agg_c = sw.s[1..h] :* sw.c_s + sw.i[1..h] :* sw.c_i + sw.r[1..h] :* sw.c_r
    c_pct = 100.0 :* (sw.agg_c :- sw.c_ss) :/ sw.c_ss
    sw.peak_i = max(sw.i)
    sw.final_d = sw.d[h + 1]
    sw.trough_c_pct = min(c_pct)
    sw.w0 = sw.s[1] * sw.u_s[1] + sw.i[1] * sw.u_i[1] + sw.r[1] * sw.u_r[1]
    sw.ce_loss = exp((1.0 - p.beta) * (sw.w0 - sw.u_r_ss)) - 1.0
    sw.iters = iters

    gam = has_tax ? z[(h + 1)..dim] : zero_g
    corner_s = (sw.n_s :== 0.0) :& (gam :> 0.0) :& ((sw.m_marg :* gam) :>= p.a)
    foc_s = (!corner_s) :* abs(p.a :/ (p.a * sw.n_s + gam) :- p.theta * sw.n_s :- sw.m_marg)
    foc_r = abs(p.a :/ (p.a * sw.n_r + gam) :- p.theta * sw.n_r)
    foc_i = abs((p.phi * p.a) :/ (p.phi * p.a * sw.n_i + gam) :- p.theta * sw.n_i)
    bud_res = abs(gam - sw.gamma_out) :/ c_scale
    mass_res = abs(sw.s + sw.i + sw.r + sw.d :- 1.0)
    sw.max_euler = max((max(foc_s), max(foc_r), max(foc_i), max(bud_res), max(mass_res)))
    return(sw)
}

// ---- Pillar 5: Optimal Age-Targeted Vaccine Allocation ----
real colvector ep_project_capped_simplex(real colvector y, real colvector upper, real scalar budget)
{
    real colvector x0, bps, tmp
    real scalar k, nu_hi, nu_lo, mid, g_hi, g_lo, free_cnt, nu_star

    x0 = ep_elem_max_col(J(rows(y), 1, 0.0), y)
    x0 = x0 - ((x0 :> upper) :* (x0 - upper))
    if (sum(x0) <= budget) return(x0)

    bps = sort(y \ (y - upper), -1)
    for (k = 1; k <= rows(bps) - 1; k++) {
        nu_hi = bps[k]
        nu_lo = bps[k + 1]
        mid = 0.5 * (nu_hi + nu_lo)
        tmp = y :- nu_hi
        g_hi = sum((tmp :> 0.0) :* (tmp - ((tmp :> upper) :* (tmp - upper))))
        tmp = y :- nu_lo
        g_lo = sum((tmp :> 0.0) :* (tmp - ((tmp :> upper) :* (tmp - upper))))
        if (g_hi <= budget && budget <= g_lo) {
            tmp = y :- mid
            free_cnt = sum((tmp :> 0.0) :& (tmp :< upper))
            if (free_cnt > 0) {
                nu_star = nu_hi - (budget - g_hi) / free_cnt
                tmp = y :- nu_star
                return((tmp :> 0.0) :* (tmp - ((tmp :> upper) :* (tmp - upper))))
            }
        }
    }
    tmp = y :- bps[rows(bps)]
    return((tmp :> 0.0) :* (tmp - ((tmp :> upper) :* (tmp - upper))))
}

real colvector ep_heuristic_alloc(string scalar kind, struct EP_SeirvParams scalar p, real colvector upper, real scalar budget)
{
    real scalar n, total_u, rem, a, k, give
    real colvector doses, order, row_sums, idx, w_idx

    n = rows(upper)
    if (kind == "no_vaccine") return(J(n, 1, 0.0))
    if (kind == "uniform") {
        total_u = sum(upper)
        return((total_u <= budget) ? upper : upper * (budget / total_u))
    }
    if (kind == "oldest_first") {
        order = J(n, 1, 0)
        for (k = 1; k <= n; k++) order[k] = n - k + 1
    }
    else {
        row_sums = rowsum(p.c_mat)
        idx = J(0, 1, 0); w_idx = J(0, 1, 0)
        maxindex(row_sums, n, idx, w_idx)
        order = idx
    }
    doses = J(n, 1, 0.0)
    rem = budget
    for (k = 1; k <= n; k++) {
        a = order[k]
        give = min((upper[a], rem))
        doses[a] = give
        rem = rem - give
        if (rem <= 0.0) break
    }
    return(doses)
}

real scalar ep_eval_deaths_and_adjoint(
    struct EP_SeirvParams scalar p,
    real colvector y0_base,
    real colvector doses,
    real scalar horizon,
    real colvector grad_out
)
{
    real scalar n, n_fev, obj
    real colvector y0, y_end, psi_end, psi0
    struct EP_DenseTraj scalar fwd_traj
    real matrix sol_end

    n = p.n
    y0 = y0_base
    y0[1..n] = y0[1..n] - doses
    y0[(n+1)..(2*n)] = y0[(n+1)..(2*n)] + doses

    fwd_traj = ep_dense_init(8 * n, 800, 1)
    n_fev = 0
    sol_end = ep_solve_rk45_seirv(p, y0, 0.0, horizon, J(1, 0, 0.0), 1, fwd_traj, 1e-9, 1e-11, n_fev)
    y_end = sol_end[., 1]
    obj = sum(y_end[(7*n + 1)..(8*n)])

    psi_end = J(8 * n, 1, 0.0)
    psi_end[(7*n + 1)..(8*n)] = J(n, 1, 1.0)
    psi0 = ep_solve_rk45_adjoint(p, fwd_traj, horizon, 0.0, psi_end, 1e-9, 1e-11)
    grad_out = psi0[(n+1)..(2*n)] - psi0[1..n]
    return(obj)
}

real scalar ep_scaled_kkt(real colvector v, real colvector grad, real colvector upper, real scalar budget)
{
    real scalar g_inf, b_scale, step
    g_inf = max(abs(grad))
    if (g_inf <= 1e-30) return(0.0)
    b_scale = max((budget, 1.0))
    step = b_scale / g_inf
    return(max(abs(ep_project_capped_simplex(v - step * grad, upper, budget) - v)) / b_scale)
}

void ep_optimize_pgd(
    real scalar mode_deaths,
    struct EP_SeirvParams scalar p,
    real colvector y0_base,
    real colvector upper,
    real scalar budget,
    real scalar best_obj_out,
    real colvector best_v_out,
    real scalar best_kkt_out
)
{
    string rowvector starts
    real scalar s_idx, n, b_scale, kkt_tol, max_iter, obj, g_norm, base_scale, alpha_min, alpha_max, alpha
    real scalar iter, alpha_trial, accepted, bt, obj_trial, denom, kkt_final
    real colvector s0, v0, v, grad, v_trial, dv, grad_trial, dg

    n = p.n
    s0 = y0_base[1..n]
    v0 = y0_base[(n+1)..(2*n)]
    starts = ("uniform", "oldest_first", "highest_contact")
    kkt_tol = 1e-7
    max_iter = 200
    b_scale = max((budget, 1.0))

    best_obj_out = .
    best_v_out = J(n, 1, 0.0)
    best_kkt_out = .
    grad = J(n, 1, 0.0)
    grad_trial = J(n, 1, 0.0)

    for (s_idx = 1; s_idx <= 3; s_idx++) {
        v = ep_heuristic_alloc(starts[s_idx], p, upper, budget)
        obj = mode_deaths ? ep_eval_deaths_and_adjoint(p, y0_base, v, 365.0, grad) : ep_reff_and_gradient(p, s0, v0, v, grad)
        g_norm = max(abs(grad))
        if (g_norm <= 1e-30) {
            if (missing(best_obj_out) || obj < best_obj_out) {
                best_obj_out = obj; best_v_out = v; best_kkt_out = 0.0
            }
            continue
        }
        base_scale = b_scale / g_norm
        alpha_min = 1e-12 * base_scale
        alpha_max = 1e6 * base_scale
        alpha = 0.25 * base_scale

        for (iter = 1; iter <= max_iter; iter++) {
            if (ep_scaled_kkt(v, grad, upper, budget) <= kkt_tol) break
            alpha_trial = min((alpha_max, max((alpha_min, alpha))))
            accepted = 0
            for (bt = 1; bt <= 30; bt++) {
                v_trial = ep_project_capped_simplex(v - alpha_trial * grad, upper, budget)
                dv = v_trial - v
                if (max(abs(dv)) <= 1e-13 * b_scale) break
                obj_trial = mode_deaths ? ep_eval_deaths_and_adjoint(p, y0_base, v_trial, 365.0, grad_trial) : ep_reff_and_gradient(p, s0, v0, v_trial, grad_trial)
                if (obj_trial <= obj + 1e-4 * (grad' * dv)) {
                    dg = grad_trial - grad
                    denom = dv' * dg
                    if (denom > 1e-30 * max((dv' * dv, 1.0))) {
                        alpha = min((alpha_max, max((alpha_min, (dv' * dv) / denom))))
                    }
                    else {
                        alpha = min((alpha_max, max((alpha_min, alpha_trial * 1.5))))
                    }
                    v = v_trial; obj = obj_trial; grad = grad_trial
                    accepted = 1
                    break
                }
                alpha_trial = alpha_trial * 0.5
            }
            if (!accepted) break
        }
        kkt_final = max(abs(ep_project_capped_simplex(v - grad, upper, budget) - v))
        if (missing(best_obj_out) || obj < best_obj_out) {
            best_obj_out = obj; best_v_out = v; best_kkt_out = kkt_final
        }
    }
}

// ---- Orchestration Runners Called From Stata ----
void ep_run_parity_oracle(
    real colvector pop,
    real colvector susc,
    real colvector ifr,
    real colvector le,
    real colvector cases_parity
)
{
    struct EP_SeirvParams scalar p
    struct EP_EpiResult scalar epi
    struct EP_ErtParams scalar ert_p
    struct EP_ErtSweep scalar ert_lf, ert_fixed, ert_tax
    struct EP_DenseTraj scalar dummy_traj
    real colvector y0_sir, y0_seir, y0_seirv, zeros, test_doses, grad10, v_eig, w_eig, mu_zero, mu_tax
    real colvector upper, d_dummy, v_opt_d, v_opt_r, col_elas, inf_s, dea_s, uninf_s
    real rowvector t_eval_sir, t_eval_365
    real matrix sir_sol, seir_sol, seirv_sol, ks, elas, yb
    real scalar sir_r0, sir_s_inf, sir_r_inf, sir_nfev, seir_r0, seir_gr, seir_nfev
    real scalar r0_s, r0_l, elas_sum, var_g, var_c, var_q, analytic_se, reff10, seirv_nfev
    real scalar total_pop, max_drift, peak_inf, final_ar, final_d, k, idx_cp, d
    real scalar d_none, d_unif, d_old, d_hc, d_opt, kkt_d, r_opt, kkt_r
    real rowvector cp_days, ert_cps
    string scalar prefix

    // 1. SIR & SEIR RK45
    t_eval_sir = (0, 10, 20, 30, 60, 90, 180)
    y0_sir = (999900.0 \ 100.0 \ 0.0)
    sir_nfev = 0
    sir_sol = ep_solve_rk45_sir(0.35, 0.14, 1000000.0, y0_sir, t_eval_sir, 1e-10, 1e-12, sir_nfev)
    sir_r0 = 0.35 / 0.14
    sir_s_inf = ep_sir_final_size(sir_r0, 1000000.0, y0_sir[1], y0_sir[2])
    sir_r_inf = 1000000.0 - sir_s_inf

    st_global("EP_sir_r0", ep_jnum(sir_r0))
    st_global("EP_sir_sinf", ep_jnum(sir_s_inf))
    st_global("EP_sir_rinf", ep_jnum(sir_r_inf))
    st_global("EP_sir_nfev", ep_jint(sir_nfev))
    for (k = 1; k <= 7; k++) {
        prefix = "EP_sc_" + strofreal(k) + "_"
        st_global(prefix + "t", ep_jnum(t_eval_sir[k]))
        st_global(prefix + "S", ep_jnum(sir_sol[1, k]))
        st_global(prefix + "I", ep_jnum(sir_sol[2, k]))
        st_global(prefix + "R", ep_jnum(sir_sol[3, k]))
    }

    y0_seir = (999900.0 \ 50.0 \ 50.0 \ 0.0)
    seir_nfev = 0
    seir_sol = ep_solve_rk45_seir(0.42, 0.20, 0.14, 1000000.0, y0_seir, t_eval_sir, 1e-10, 1e-12, seir_nfev)
    seir_r0 = 0.42 / 0.14
    seir_gr = 0.5 * (-(0.20 + 0.14) + sqrt((0.20 - 0.14)^2 + 4.0 * 0.20 * 0.14 * seir_r0))
    st_global("EP_seir_r0", ep_jnum(seir_r0))
    st_global("EP_seir_gr", ep_jnum(seir_gr))
    st_global("EP_seir_fs", ep_jnum(seir_sol[1, 7]))
    st_global("EP_seir_fr", ep_jnum(seir_sol[4, 7]))
    st_global("EP_seir_nfev", ep_jint(seir_nfev))

    // 2. 16-Age-Group POLYMOD SEIR-V + NGM
    y0_seirv = J(128, 1, 0.0)
    p = ep_build_seirv_params(pop, susc, ifr, le, 2.5, 1.0/5.0, 1.0/7.0, 0.80, 0.50, 0.90, 1e-4, y0_seirv)
    zeros = J(p.n, 1, 0.0)
    r0_s = 0.0; ks = J(p.n, p.n, 0.0); v_eig = J(p.n, 1, 0.0); w_eig = J(p.n, 1, 0.0); elas = J(p.n, p.n, 0.0)
    ep_ngm_small_domain(p, p.pop, zeros, r0_s, ks, v_eig, w_eig, elas)
    r0_l = ep_ngm_large_domain_r0(p)
    elas_sum = ep_neumaier_sum(vec(elas))
    col_elas = colsum(elas)'
    var_g = sum((-r0_s * col_elas * 0.03):^2)
    var_c = ((r0_s * 0.02)^2) * sum(elas :* elas)
    var_q = (r0_s * 0.04)^2
    analytic_se = sqrt(var_q + var_g + var_c)

    test_doses = 0.1 * p.pop
    grad10 = J(p.n, 1, 0.0)
    reff10 = ep_reff_and_gradient(p, p.pop, zeros, test_doses, grad10)

    t_eval_365 = 0..365
    dummy_traj = ep_dense_init(1, 1, 1)
    seirv_nfev = 0
    seirv_sol = ep_solve_rk45_seirv(p, y0_seirv, 0.0, 365.0, t_eval_365, 0, dummy_traj, 1e-9, 1e-11, seirv_nfev)

    total_pop = ep_neumaier_sum(p.pop)
    max_drift = 0.0
    inf_s = J(366, 1, 0.0)
    dea_s = J(366, 1, 0.0)
    uninf_s = J(366, 1, 0.0)
    for (k = 1; k <= 366; k++) {
        yb = rowshape(seirv_sol[., k], 8)'
        max_drift = max((max_drift, max(abs(rowsum(yb) - p.pop) :/ p.pop)))
        uninf_s[k] = ep_neumaier_sum(yb[., 1] + yb[., 2])
        inf_s[k]   = ep_neumaier_sum(yb[., 5] + yb[., 6])
        dea_s[k]   = ep_neumaier_sum(yb[., 8])
    }
    peak_inf = max(inf_s)
    final_d = dea_s[366]
    final_ar = min((1.0, max((0.0, (total_pop - uninf_s[366]) / total_pop))))

    st_global("EP_ngm_n", ep_jint(p.n))
    st_global("EP_ngm_r0s", ep_jnum(r0_s))
    st_global("EP_ngm_r0l", ep_jnum(r0_l))
    st_global("EP_ngm_rdiff", ep_jnum(abs(r0_s - r0_l)))
    st_global("EP_ngm_q", ep_jnum(p.q))
    st_global("EP_ngm_esum", ep_jnum(elas_sum))
    st_global("EP_ngm_rvec", ep_jvec(v_eig))
    st_global("EP_ngm_lvec", ep_jvec(w_eig))
    st_global("EP_ngm_se", ep_jnum(analytic_se))
    st_global("EP_ngm_r10", ep_jnum(reff10))
    st_global("EP_ngm_g10", ep_jvec(grad10))
    st_global("EP_ngm_ar", ep_jnum(final_ar))
    st_global("EP_ngm_dea", ep_jnum(final_d))
    st_global("EP_ngm_pinf", ep_jnum(peak_inf))
    st_global("EP_ngm_drift", ep_jnum(max_drift))
    st_global("EP_ngm_nfev", ep_jint(seirv_nfev))

    cp_days = (0, 30, 60, 90, 180, 365)
    for (k = 1; k <= 6; k++) {
        d = cp_days[k]
        idx_cp = d + 1
        prefix = "EP_sv_" + strofreal(k) + "_"
        st_global(prefix + "d", ep_jint(d))
        st_global(prefix + "i", ep_jnum(inf_s[idx_cp]))
        st_global(prefix + "dea", ep_jnum(dea_s[idx_cp]))
        st_global(prefix + "ar", ep_jnum(min((1.0, max((0.0, (total_pop - uninf_s[idx_cp]) / total_pop))))))
    }

    // 3. Cori et al. (2013, EpiEstim)
    epi = ep_run_epiestim(cases_parity, 4.7, 2.9, 7, 1.0, 0.2, 1)
    st_global("EP_ep_nd", ep_jint(epi.n_days))
    st_global("EP_ep_nw", ep_jint(epi.n_windows))
    st_global("EP_ep_sis", ep_jnum(epi.si_sum))
    st_global("EP_ep_sim", ep_jnum(epi.si_mean))
    st_global("EP_ep_si20", ep_jvec(epi.si_first20))
    st_global("EP_ep_last", ep_jnum(epi.last_rt_mean))
    for (k = 1; k <= epi.n_windows; k++) {
        prefix = "EP_ew_" + strofreal(k) + "_"
        st_global(prefix + "ts", ep_jint(epi.windows[k, 1]))
        st_global(prefix + "te", ep_jint(epi.windows[k, 2]))
        st_global(prefix + "sh", ep_jnum(epi.windows[k, 3]))
        st_global(prefix + "rt", ep_jnum(epi.windows[k, 4]))
        st_global(prefix + "mn", ep_jnum(epi.windows[k, 5]))
        st_global(prefix + "sd", ep_jnum(epi.windows[k, 6]))
        st_global(prefix + "ql", ep_jnum(epi.windows[k, 7]))
        st_global(prefix + "md", ep_jnum(epi.windows[k, 8]))
        st_global(prefix + "qh", ep_jnum(epi.windows[k, 9]))
        st_global(prefix + "pg", ep_jnum(epi.windows[k, 10]))
    }
    st_global("EP_qm_ts", ep_jint(epi.q_t_start))
    st_global("EP_qm_te", ep_jint(epi.q_t_end))
    st_global("EP_qm_rh", ep_jnum(epi.q_r_hat))
    st_global("EP_qm_sa", ep_jnum(epi.q_se_an))
    st_global("EP_qm_sq", ep_jnum(epi.q_se_qp))
    st_global("EP_qm_sh", ep_jnum(epi.q_se_hc1))
    st_global("EP_qm_ph", ep_jnum(epi.q_phi))
    st_global("EP_qm_dv", ep_jnum(epi.q_dev))

    // Store lam back to Stata for built-in QMLE / OLS cross-checks
    st_numscalar("EP_qm_s0", epi.q_t_start)
    st_numscalar("EP_qm_e0", epi.q_t_end)
    if (st_nvar() > 0) {
        (void) st_addvar("double", "_ep_lam")
        st_store(., "_ep_lam", epi.lam)
    }

    // 4. ERT (2021) Epi-Macro 250w
    ert_p = ep_ert_2021_baseline(250)
    mu_zero = J(250, 1, 0.0)
    ert_lf = ep_solve_ert(ert_p, mu_zero, 1e-12, 2000, 0.5, 6)
    ert_fixed = ep_ert_forward_backward(ert_p, mu_zero, J(250, 1, 1.0 / sqrt(ert_p.theta)), mu_zero)
    mu_tax = J(250, 1, 0.0)
    mu_tax[6..40] = J(35, 1, 0.20)
    ert_tax = ep_solve_ert(ert_p, mu_tax, 1e-12, 2000, 0.5, 6)

    st_global("EP_ert_pi", ep_jnum(ert_lf.peak_i))
    st_global("EP_ert_fd", ep_jnum(ert_lf.final_d))
    st_global("EP_ert_tc", ep_jnum(ert_lf.trough_c_pct))
    st_global("EP_ert_w0", ep_jnum(ert_lf.w0))
    st_global("EP_ert_ce", ep_jnum(ert_lf.ce_loss))
    st_global("EP_ert_it", ep_jint(ert_lf.iters))
    st_global("EP_ert_er", ep_jnum(ert_lf.max_euler))
    st_global("EP_ert_fb_pi", ep_jnum(max(ert_fixed.i)))
    st_global("EP_ert_fb_fd", ep_jnum(ert_fixed.d[251]))
    st_global("EP_ert_tx_pi", ep_jnum(ert_tax.peak_i))
    st_global("EP_ert_tx_fd", ep_jnum(ert_tax.final_d))
    st_global("EP_ert_tx_er", ep_jnum(ert_tax.max_euler))

    ert_cps = (0, 10, 20, 30, 50, 100, 249)
    for (k = 1; k <= 7; k++) {
        d = ert_cps[k]
        idx_cp = d + 1
        prefix = "EP_ec_" + strofreal(k) + "_"
        st_global(prefix + "w", ep_jint(d))
        st_global(prefix + "S", ep_jnum(ert_lf.s[idx_cp]))
        st_global(prefix + "I", ep_jnum(ert_lf.i[idx_cp]))
        st_global(prefix + "R", ep_jnum(ert_lf.r[idx_cp]))
        st_global(prefix + "D", ep_jnum(ert_lf.d[idx_cp]))
        st_global(prefix + "cs", ep_jnum(ert_lf.c_s[idx_cp]))
        st_global(prefix + "ns", ep_jnum(ert_lf.n_s[idx_cp]))
        st_global(prefix + "us", ep_jnum(ert_lf.u_s[idx_cp]))
        st_global(prefix + "ac", ep_jnum(ert_lf.agg_c[idx_cp]))
    }

    // 5. Optimal Age-Targeted Vaccine Allocation
    upper = 0.85 * y0_seirv[1..p.n]
    total_pop = ep_neumaier_sum(p.pop)
    d_dummy = J(p.n, 1, 0.0)
    d_none = ep_eval_deaths_and_adjoint(p, y0_seirv, ep_heuristic_alloc("no_vaccine", p, upper, 0.25 * total_pop), 365.0, d_dummy)
    d_unif = ep_eval_deaths_and_adjoint(p, y0_seirv, ep_heuristic_alloc("uniform", p, upper, 0.25 * total_pop), 365.0, d_dummy)
    d_old  = ep_eval_deaths_and_adjoint(p, y0_seirv, ep_heuristic_alloc("oldest_first", p, upper, 0.25 * total_pop), 365.0, d_dummy)
    d_hc   = ep_eval_deaths_and_adjoint(p, y0_seirv, ep_heuristic_alloc("highest_contact", p, upper, 0.25 * total_pop), 365.0, d_dummy)
    d_opt = 0.0; v_opt_d = J(p.n, 1, 0.0); kkt_d = 0.0
    ep_optimize_pgd(1, p, y0_seirv, upper, 0.25 * total_pop, d_opt, v_opt_d, kkt_d)
    r_opt = 0.0; v_opt_r = J(p.n, 1, 0.0); kkt_r = 0.0
    ep_optimize_pgd(0, p, y0_seirv, upper, 0.25 * total_pop, r_opt, v_opt_r, kkt_r)

    st_global("EP_vac_none", ep_jnum(d_none))
    st_global("EP_vac_unif", ep_jnum(d_unif))
    st_global("EP_vac_old",  ep_jnum(d_old))
    st_global("EP_vac_hc",   ep_jnum(d_hc))
    st_global("EP_vac_opt",  ep_jnum(d_opt))
    st_global("EP_vac_kktd", ep_jnum(kkt_d))
    st_global("EP_vac_doses", ep_jvec(v_opt_d))
    st_global("EP_vac_ropt", ep_jnum(r_opt))
    st_global("EP_vac_kktr", ep_jnum(kkt_r))
}

void ep_run_bench_single_pass(
    struct EP_SeirvParams scalar p,
    real colvector y0_seirv,
    real colvector cases,
    real scalar trajectories,
    real scalar batch_size,
    real scalar days,
    real scalar ert_horizon,
    real scalar total_ms_out,
    real scalar seirv_ms_out,
    real scalar epi_ms_out,
    real scalar ert_ms_out,
    real scalar ngm_r0_out,
    real scalar ar_mean_out,
    real scalar ar_q025_out,
    real scalar ar_q975_out,
    real scalar deaths_mean_out,
    real scalar total_fev_out,
    real scalar epi_nw_out,
    real scalar epi_last_out,
    real scalar ert_pi_out,
    real scalar ert_fd_out,
    real scalar ert_tc_out,
    real scalar ert_w0_out,
    real scalar ert_er_out,
    real colvector ar_vec_out,
    real colvector deaths_vec_out
)
{
    struct EP_EpiResult scalar rt
    struct EP_ErtParams scalar ert_p
    struct EP_ErtSweep scalar ert
    real colvector zeros, v_eig, w_eig, mu_zero
    real matrix ks, elas

    ert_p = ep_ert_2021_baseline(ert_horizon)
    mu_zero = J(ert_horizon, 1, 0.0)
    zeros = J(p.n, 1, 0.0)
    ks = J(p.n, p.n, 0.0); v_eig = J(p.n, 1, 0.0); w_eig = J(p.n, 1, 0.0); elas = J(p.n, p.n, 0.0)

    timer_clear(20)
    timer_on(20)

    timer_clear(21)
    timer_on(21)
    ep_ngm_small_domain(p, p.pop, zeros, ngm_r0_out, ks, v_eig, w_eig, elas)
    ep_run_seirv_ensemble(p, y0_seirv, days, trajectories, batch_size, ar_mean_out, ar_q025_out, ar_q975_out, deaths_mean_out, total_fev_out, ar_vec_out, deaths_vec_out)
    timer_off(21)
    seirv_ms_out = timer_value(21)[1] * 1000.0

    timer_clear(22)
    timer_on(22)
    rt = ep_run_epiestim(cases, 4.7, 2.9, 7, 1.0, 0.2, 0)
    timer_off(22)
    epi_ms_out = timer_value(22)[1] * 1000.0
    epi_nw_out = rt.n_windows
    epi_last_out = rt.last_rt_mean

    timer_clear(23)
    timer_on(23)
    ert = ep_solve_ert(ert_p, mu_zero, 1e-12, 2000, 0.5, 6)
    timer_off(23)
    ert_ms_out = timer_value(23)[1] * 1000.0
    ert_pi_out = ert.peak_i
    ert_fd_out = ert.final_d
    ert_tc_out = ert.trough_c_pct
    ert_w0_out = ert.w0
    ert_er_out = ert.max_euler

    timer_off(20)
    total_ms_out = timer_value(20)[1] * 1000.0
}

void ep_export_bench_globals(
    string scalar prefix,
    real scalar runs,
    real scalar batch_size,
    real scalar days,
    real scalar epi_days,
    real scalar ert_h,
    real scalar traj,
    real colvector totals,
    real colvector seirvs,
    real colvector epis,
    real colvector erts,
    real scalar cold_ms,
    real scalar ngm_r0,
    real scalar ar_mean,
    real scalar ar_q025,
    real scalar ar_q975,
    real scalar deaths_mean,
    real scalar total_fev,
    real scalar epi_nw,
    real scalar epi_last,
    real scalar ert_pi,
    real scalar ert_fd,
    real scalar ert_tc,
    real scalar ert_w0,
    real scalar ert_er
)
{
    real scalar med_tot, med_seirv, med_epi, med_ert, tps
    med_tot   = ep_median_vec(totals)
    med_seirv = ep_median_vec(seirvs)
    med_epi   = ep_median_vec(epis)
    med_ert   = ep_median_vec(erts)
    tps = (med_seirv > 0.0) ? (traj / (med_seirv / 1000.0)) : 0.0

    st_global(prefix + "_runs", ep_jint(runs))
    st_global(prefix + "_bs",   ep_jint(batch_size))
    st_global(prefix + "_days", ep_jint(days))
    st_global(prefix + "_ed",   ep_jint(epi_days))
    st_global(prefix + "_eh",   ep_jint(ert_h))
    st_global(prefix + "_tr",   ep_jint(traj))
    st_global(prefix + "_cold", ep_jnum(cold_ms))
    st_global(prefix + "_med",  ep_jnum(med_tot))
    st_global(prefix + "_min",  ep_jnum(min(totals)))
    st_global(prefix + "_max",  ep_jnum(max(totals)))
    st_global(prefix + "_rmsv", ep_jvec(totals))
    st_global(prefix + "_msv",  ep_jnum(med_seirv))
    st_global(prefix + "_mep",  ep_jnum(med_epi))
    st_global(prefix + "_mer",  ep_jnum(med_ert))
    st_global(prefix + "_tps",  ep_jnum(tps))
    st_global(prefix + "_r0",   ep_jnum(ngm_r0))
    st_global(prefix + "_arm",  ep_jnum(ar_mean))
    st_global(prefix + "_arl",  ep_jnum(ar_q025))
    st_global(prefix + "_arh",  ep_jnum(ar_q975))
    st_global(prefix + "_dm",   ep_jnum(deaths_mean))
    st_global(prefix + "_fev",  ep_jint(total_fev))
    st_global(prefix + "_enw",  ep_jint(epi_nw))
    st_global(prefix + "_ela",  ep_jnum(epi_last))
    st_global(prefix + "_epi",  ep_jnum(ert_pi))
    st_global(prefix + "_efd",  ep_jnum(ert_fd))
    st_global(prefix + "_etc",  ep_jnum(ert_tc))
    st_global(prefix + "_ew0",  ep_jnum(ert_w0))
    st_global(prefix + "_eer",  ep_jnum(ert_er))
}

void ep_push_mc_vars(real colvector ar_v, real colvector d_v)
{
    st_addobs(rows(ar_v))
    (void) st_addvar("double", "_ep_mc_ar")
    (void) st_addvar("double", "_ep_mc_deaths")
    st_store(., "_ep_mc_ar", ar_v)
    st_store(., "_ep_mc_deaths", d_v)
}

void ep_push_ert_vars(struct EP_ErtParams scalar p)
{
    struct EP_ErtSweep scalar sw
    real colvector mu_zero
    mu_zero = J(p.horizon, 1, 0.0)
    sw = ep_solve_ert(p, mu_zero, 1e-12, 2000, 0.5, 6)
    st_addobs(p.horizon)
    (void) st_addvar("double", "_ep_ert_cs")
    (void) st_addvar("double", "_ep_ert_ns")
    st_store(., "_ep_ert_cs", sw.c_s)
    st_store(., "_ep_ert_ns", sw.n_s)
}

end

// ---------------------------------------------------------------------------
// 1. Load Demographics & Parity Suite on benchmarks/data/parity.csv (Timer 1)
// ---------------------------------------------------------------------------
import delimited using "benchmarks/data/demographics_cdc_16.csv", clear asdouble
mata:
EP_demo_pop  = st_data(., "population")
EP_demo_susc = st_data(., "susceptibility")
EP_demo_ifr  = st_data(., "ifr")
EP_demo_le   = st_data(., "remaining_life_expectancy")
end

timer clear 1
timer on 1
import delimited using "benchmarks/data/parity.csv", clear asdouble
mata:
EP_cases_p = st_data(., "cases")
ep_run_parity_oracle(EP_demo_pop, EP_demo_susc, EP_demo_ifr, EP_demo_le, EP_cases_p)
end
timer off 1

quietly timer list 1
local p_oracle_ms = r(t1) * 1000.0
mata:
st_global("EP_p_ms", ep_jnum(`p_oracle_ms'))
st_global("EP_stata_ver", ep_jstr(strofreal(c("stata_version"))))
end

// ---------------------------------------------------------------------------
// 2. Built-in Stata Cross-Checks on parity.csv (outside benchmark timers)
// ---------------------------------------------------------------------------
preserve
gen long _ep_day = _n - 1
local q_s1 = scalar(EP_qm_s0) + 1
local q_e1 = scalar(EP_qm_e0) + 1
gen double _ep_ln_lam = ln(_ep_lam) if _ep_lam > 0
quietly poisson cases in `q_s1'/`q_e1', offset(_ep_ln_lam) vce(robust)
local st_qm_r_pois = exp(_b[_cons])
local st_qm_se_hc1 = exp(_b[_cons]) * _se[_cons]

quietly glm cases in `q_s1'/`q_e1', family(poisson) exposure(_ep_lam) scale(x2)
local st_qm_r_qp   = exp(_b[_cons])
local st_qm_se_qp  = exp(_b[_cons]) * _se[_cons]
local st_qm_phi    = e(dispers_p)
local st_qm_dev    = e(deviance)

gen double _ep_ln_cases = ln(cases)
quietly regress _ep_ln_cases _ep_day in 1/30, vce(hc2)
local st_ols_gr    = _b[_ep_day]
local st_ols_se    = _se[_ep_day]
local st_ols_r2    = e(r2)

clear
mata: ep_push_ert_vars(ep_ert_2021_baseline(250))
quietly regress _ep_ert_cs _ep_ert_ns
local st_ert_slope = _b[_ep_ert_ns]
local st_ert_cons  = _b[_cons]
local st_ert_r2    = e(r2)
restore

// ---------------------------------------------------------------------------
// 3. Parity Benchmark: 200 SEIR-V traj x 365d + 150d EpiEstim + 250w ERT
// ---------------------------------------------------------------------------
mata:
EP_y0_p = J(128, 1, 0.0)
EP_par = ep_build_seirv_params(EP_demo_pop, EP_demo_susc, EP_demo_ifr, EP_demo_le, 2.5, 1.0/5.0, 1.0/7.0, 0.80, 0.50, 0.90, 1e-4, EP_y0_p)
EP_bp_tot = J(3, 1, 0.0); EP_bp_sv = J(3, 1, 0.0); EP_bp_ep = J(3, 1, 0.0); EP_bp_er = J(3, 1, 0.0)
EP_bp_r0 = 0; EP_bp_arm = 0; EP_bp_arl = 0; EP_bp_arh = 0; EP_bp_dm = 0; EP_bp_fev = 0
EP_bp_enw = 0; EP_bp_ela = 0; EP_bp_epi = 0; EP_bp_efd = 0; EP_bp_etc = 0; EP_bp_ew0 = 0; EP_bp_eer = 0
EP_bp_ar_v = J(0, 1, 0.0); EP_bp_d_v = J(0, 1, 0.0)
EP_bp_cold = 0; EP_bp_t0 = 0; EP_bp_t1 = 0; EP_bp_t2 = 0; EP_bp_t3 = 0

// Cold run
ep_run_bench_single_pass(EP_par, EP_y0_p, EP_cases_p, 200, 200, 365, 250, EP_bp_cold, EP_bp_t1, EP_bp_t2, EP_bp_t3, EP_bp_r0, EP_bp_arm, EP_bp_arl, EP_bp_arh, EP_bp_dm, EP_bp_fev, EP_bp_enw, EP_bp_ela, EP_bp_epi, EP_bp_efd, EP_bp_etc, EP_bp_ew0, EP_bp_eer, EP_bp_ar_v, EP_bp_d_v)

for (EP_r = 1; EP_r <= 3; EP_r++) {
    ep_run_bench_single_pass(EP_par, EP_y0_p, EP_cases_p, 200, 200, 365, 250, EP_bp_t0, EP_bp_t1, EP_bp_t2, EP_bp_t3, EP_bp_r0, EP_bp_arm, EP_bp_arl, EP_bp_arh, EP_bp_dm, EP_bp_fev, EP_bp_enw, EP_bp_ela, EP_bp_epi, EP_bp_efd, EP_bp_etc, EP_bp_ew0, EP_bp_eer, EP_bp_ar_v, EP_bp_d_v)
    EP_bp_tot[EP_r] = EP_bp_t0
    EP_bp_sv[EP_r]  = EP_bp_t1
    EP_bp_ep[EP_r]  = EP_bp_t2
    EP_bp_er[EP_r]  = EP_bp_t3
}
ep_export_bench_globals("EP_bp", 3, 200, 365, 150, 250, 200, EP_bp_tot, EP_bp_sv, EP_bp_ep, EP_bp_er, EP_bp_cold, EP_bp_r0, EP_bp_arm, EP_bp_arl, EP_bp_arh, EP_bp_dm, EP_bp_fev, EP_bp_enw, EP_bp_ela, EP_bp_epi, EP_bp_efd, EP_bp_etc, EP_bp_ew0, EP_bp_eer)
end

// Built-in Stata summarize + qreg checks on 200-trajectory Monte Carlo outputs
preserve
clear
mata: ep_push_mc_vars(EP_bp_ar_v, EP_bp_d_v)
quietly summarize _ep_mc_ar, detail
local st_mc_ar_mean = r(mean)
local st_mc_ar_sd   = r(sd)
local st_mc_ar_p50  = r(p50)
quietly qreg _ep_mc_ar, quantile(0.025)
local st_mc_q025    = _b[_cons]
quietly qreg _ep_mc_ar, quantile(0.975)
local st_mc_q975    = _b[_cons]
restore

// ---------------------------------------------------------------------------
// 4. Scale Benchmark on benchmarks/data/scale.csv (Timer 2, 60s Timeout Guard)
// ---------------------------------------------------------------------------
// Warmup tiny batch before scale timing (matching bench_python.py)
mata:
EP_w_arm = 0; EP_w_arl = 0; EP_w_arh = 0; EP_w_dm = 0; EP_w_fev = 0
EP_w_arv = J(0, 1, 0.0); EP_w_dv = J(0, 1, 0.0)
ep_run_seirv_ensemble(EP_par, EP_y0_p, 365, 20, 20, EP_w_arm, EP_w_arl, EP_w_arh, EP_w_dm, EP_w_fev, EP_w_arv, EP_w_dv)
end

local scale_traj = 5000
local scale_bs   = 250
local max_runs   = 3
local n_runs     = 0
local tot_sc_ms  = 0.0
local first_sc_ms = 0.0
local scale_note ""

mata:
EP_bs_tot = J(0, 1, 0.0); EP_bs_sv = J(0, 1, 0.0); EP_bs_ep = J(0, 1, 0.0); EP_bs_er = J(0, 1, 0.0)
EP_bs_r0 = 0; EP_bs_arm = 0; EP_bs_arl = 0; EP_bs_arh = 0; EP_bs_dm = 0; EP_bs_fev = 0
EP_bs_enw = 0; EP_bs_ela = 0; EP_bs_epi = 0; EP_bs_efd = 0; EP_bs_etc = 0; EP_bs_ew0 = 0; EP_bs_eer = 0
EP_bs_ar_v = J(0, 1, 0.0); EP_bs_d_v = J(0, 1, 0.0)
EP_bs_t0 = 0; EP_bs_t1 = 0; EP_bs_t2 = 0; EP_bs_t3 = 0
end

import delimited using "benchmarks/data/scale.csv", clear asdouble
mata: EP_cases_s = st_data(., "cases")

forvalues r = 1/`max_runs' {
    if `r' > 1 {
        if (`tot_sc_ms' + `first_sc_ms' > 50000.0) {
            local scale_note "Capped warm scale repetitions to `n_runs' of `max_runs' (full 5,000 trajectories x 365d + 500d EpiEstim + 250w ERT processed) to stay cleanly within 60s Stata SE timeout"
            continue, break
        }
    }

    timer clear 2
    timer on 2
    mata: ep_run_bench_single_pass(EP_par, EP_y0_p, EP_cases_s, `scale_traj', `scale_bs', 365, 250, EP_bs_t0, EP_bs_t1, EP_bs_t2, EP_bs_t3, EP_bs_r0, EP_bs_arm, EP_bs_arl, EP_bs_arh, EP_bs_dm, EP_bs_fev, EP_bs_enw, EP_bs_ela, EP_bs_epi, EP_bs_efd, EP_bs_etc, EP_bs_ew0, EP_bs_eer, EP_bs_ar_v, EP_bs_d_v)
    timer off 2

    quietly timer list 2
    local run_sc_ms = r(t2) * 1000.0
    if `r' == 1 {
        local first_sc_ms = `run_sc_ms'
    }
    local tot_sc_ms = `tot_sc_ms' + `run_sc_ms'
    local n_runs = `r'
    mata: EP_bs_tot = EP_bs_tot \ `run_sc_ms'; EP_bs_sv = EP_bs_sv \ EP_bs_t1; EP_bs_ep = EP_bs_ep \ EP_bs_t2; EP_bs_er = EP_bs_er \ EP_bs_t3
}

mata:
ep_export_bench_globals("EP_bs", `n_runs', `scale_bs', 365, rows(EP_cases_s), 250, `scale_traj', EP_bs_tot, EP_bs_sv, EP_bs_ep, EP_bs_er, ., EP_bs_r0, EP_bs_arm, EP_bs_arl, EP_bs_arh, EP_bs_dm, EP_bs_fev, EP_bs_enw, EP_bs_ela, EP_bs_epi, EP_bs_efd, EP_bs_etc, EP_bs_ew0, EP_bs_eer)
st_global("EP_chk_pois_r",  ep_jnum(`st_qm_r_pois'))
st_global("EP_chk_pois_se", ep_jnum(`st_qm_se_hc1'))
st_global("EP_chk_qp_r",    ep_jnum(`st_qm_r_qp'))
st_global("EP_chk_qp_se",   ep_jnum(`st_qm_se_qp'))
st_global("EP_chk_qp_phi",  ep_jnum(`st_qm_phi'))
st_global("EP_chk_qp_dev",  ep_jnum(`st_qm_dev'))
st_global("EP_chk_ols_gr",  ep_jnum(`st_ols_gr'))
st_global("EP_chk_ols_se",  ep_jnum(`st_ols_se'))
st_global("EP_chk_ols_r2",  ep_jnum(`st_ols_r2'))
st_global("EP_chk_ert_sl",  ep_jnum(`st_ert_slope'))
st_global("EP_chk_ert_cn",  ep_jnum(`st_ert_cons'))
st_global("EP_chk_ert_r2",  ep_jnum(`st_ert_r2'))
st_global("EP_chk_mc_mn",   ep_jnum(`st_mc_ar_mean'))
st_global("EP_chk_mc_sd",   ep_jnum(`st_mc_ar_sd'))
st_global("EP_chk_mc_p50",  ep_jnum(`st_mc_ar_p50'))
st_global("EP_chk_mc_ql",   ep_jnum(`st_mc_q025'))
st_global("EP_chk_mc_qh",   ep_jnum(`st_mc_q975'))
st_global("EP_scale_note",  ep_jstr(st_local("scale_note")))
end

// ---------------------------------------------------------------------------
// 5. Write Valid RFC 8259 JSON to benchmarks/stata_results.json
// ---------------------------------------------------------------------------
file open fh using "benchmarks/stata_results.json", write replace
file write fh `"{"' _n
file write fh `"  "engine": "StataNow 19.5 SE","' _n
file write fh `"  "stata_version": ${EP_stata_ver},"' _n
file write fh `"  "seed": 42,"' _n
file write fh `"  "parity_ms": ${EP_p_ms},"' _n
file write fh `"  "scale_ms_median": ${EP_bs_med},"' _n
if `"`scale_note'"' != "" {
    file write fh `"  "scale_note": ${EP_scale_note},"' _n
}
file write fh `"  "parity_metrics": {"' _n
file write fh `"    "engine": "StataNow 19.5 SE","' _n
file write fh `"    "input_schema": "incidence_series","' _n
file write fh `"    "elapsed_ms": ${EP_p_ms},"' _n
file write fh `"    "peak_rss_mb": null,"' _n
file write fh `"    "sir_rk45": {"' _n
file write fh `"      "r0": ${EP_sir_r0},"' _n
file write fh `"      "analytical_s_inf": ${EP_sir_sinf},"' _n
file write fh `"      "analytical_r_inf": ${EP_sir_rinf},"' _n
file write fh `"      "n_fev": ${EP_sir_nfev},"' _n
file write fh `"      "checkpoints": ["' _n
forvalues k = 1/7 {
    local comma ","
    if `k' == 7 {
        local comma ""
    }
    file write fh `"        {"' _n
    file write fh `"          "t": ${EP_sc_`k'_t},"' _n
    file write fh `"          "S": ${EP_sc_`k'_S},"' _n
    file write fh `"          "I": ${EP_sc_`k'_I},"' _n
    file write fh `"          "R": ${EP_sc_`k'_R}"' _n
    file write fh `"        }`comma'"' _n
}
file write fh `"      ]"' _n
file write fh `"    },"' _n
file write fh `"    "seir_rk45": {"' _n
file write fh `"      "r0": ${EP_seir_r0},"' _n
file write fh `"      "exact_growth_rate": ${EP_seir_gr},"' _n
file write fh `"      "final_s": ${EP_seir_fs},"' _n
file write fh `"      "final_r": ${EP_seir_fr},"' _n
file write fh `"      "n_fev": ${EP_seir_nfev}"' _n
file write fh `"    },"' _n
file write fh `"    "polymod_seirv_ngm": {"' _n
file write fh `"      "age_groups": ${EP_ngm_n},"' _n
file write fh `"      "r0_small_domain": ${EP_ngm_r0s},"' _n
file write fh `"      "r0_large_domain": ${EP_ngm_r0l},"' _n
file write fh `"      "r0_domain_abs_diff": ${EP_ngm_rdiff},"' _n
file write fh `"      "calibrated_q": ${EP_ngm_q},"' _n
file write fh `"      "elasticity_sum": ${EP_ngm_esum},"' _n
file write fh `"      "right_perron_eigenvector": ${EP_ngm_rvec},"' _n
file write fh `"      "left_perron_eigenvector": ${EP_ngm_lvec},"' _n
file write fh `"      "ngm_analytic_se": ${EP_ngm_se},"' _n
file write fh `"      "reff_at_10pct_doses": ${EP_ngm_r10},"' _n
file write fh `"      "reff_gradient_at_10pct_doses": ${EP_ngm_g10},"' _n
file write fh `"      "final_attack_rate": ${EP_ngm_ar},"' _n
file write fh `"      "final_deaths": ${EP_ngm_dea},"' _n
file write fh `"      "peak_infectious": ${EP_ngm_pinf},"' _n
file write fh `"      "max_conservation_drift": ${EP_ngm_drift},"' _n
file write fh `"      "n_fev": ${EP_ngm_nfev},"' _n
file write fh `"      "checkpoints": ["' _n
forvalues k = 1/6 {
    local comma ","
    if `k' == 6 {
        local comma ""
    }
    file write fh `"        {"' _n
    file write fh `"          "day": ${EP_sv_`k'_d},"' _n
    file write fh `"          "infectious": ${EP_sv_`k'_i},"' _n
    file write fh `"          "cumulative_deaths": ${EP_sv_`k'_dea},"' _n
    file write fh `"          "attack_rate": ${EP_sv_`k'_ar}"' _n
    file write fh `"        }`comma'"' _n
}
file write fh `"      ]"' _n
file write fh `"    },"' _n
file write fh `"    "epiestim": {"' _n
file write fh `"      "n_days": ${EP_ep_nd},"' _n
file write fh `"      "n_windows": ${EP_ep_nw},"' _n
file write fh `"      "si_weights_sum": ${EP_ep_sis},"' _n
file write fh `"      "si_weights_mean": ${EP_ep_sim},"' _n
file write fh `"      "si_weights_first_20": ${EP_ep_si20},"' _n
file write fh `"      "last_rt_mean": ${EP_ep_last},"' _n
file write fh `"      "windows": ["' _n
local nw = ${EP_ep_nw}
forvalues k = 1/`nw' {
    local comma ","
    if `k' == `nw' {
        local comma ""
    }
    file write fh `"        {"' _n
    file write fh `"          "t_start": ${EP_ew_`k'_ts},"' _n
    file write fh `"          "t_end": ${EP_ew_`k'_te},"' _n
    file write fh `"          "posterior_shape": ${EP_ew_`k'_sh},"' _n
    file write fh `"          "posterior_rate": ${EP_ew_`k'_rt},"' _n
    file write fh `"          "mean": ${EP_ew_`k'_mn},"' _n
    file write fh `"          "sd": ${EP_ew_`k'_sd},"' _n
    file write fh `"          "q025": ${EP_ew_`k'_ql},"' _n
    file write fh `"          "median": ${EP_ew_`k'_md},"' _n
    file write fh `"          "q975": ${EP_ew_`k'_qh},"' _n
    file write fh `"          "prob_gt_one": ${EP_ew_`k'_pg}"' _n
    file write fh `"        }`comma'"' _n
}
file write fh `"      ],"' _n
file write fh `"      "renewal_qmle": {"' _n
file write fh `"        "t_start": ${EP_qm_ts},"' _n
file write fh `"        "t_end": ${EP_qm_te},"' _n
file write fh `"        "r_hat": ${EP_qm_rh},"' _n
file write fh `"        "se_analytic": ${EP_qm_sa},"' _n
file write fh `"        "se_quasi_poisson": ${EP_qm_sq},"' _n
file write fh `"        "se_sandwich_hc1": ${EP_qm_sh},"' _n
file write fh `"        "dispersion_phi": ${EP_qm_ph},"' _n
file write fh `"        "poisson_deviance": ${EP_qm_dv}"' _n
file write fh `"      }"' _n
file write fh `"    },"' _n
file write fh `"    "ert_macro_250w": {"' _n
file write fh `"      "peak_infected": ${EP_ert_pi},"' _n
file write fh `"      "final_deaths": ${EP_ert_fd},"' _n
file write fh `"      "trough_consumption_pct": ${EP_ert_tc},"' _n
file write fh `"      "welfare_w0": ${EP_ert_w0},"' _n
file write fh `"      "consumption_equivalent_loss": ${EP_ert_ce},"' _n
file write fh `"      "iterations": ${EP_ert_it},"' _n
file write fh `"      "max_euler_residual": ${EP_ert_er},"' _n
file write fh `"      "fixed_behavior_peak_infected": ${EP_ert_fb_pi},"' _n
file write fh `"      "fixed_behavior_final_deaths": ${EP_ert_fb_fd},"' _n
file write fh `"      "tax20_peak_infected": ${EP_ert_tx_pi},"' _n
file write fh `"      "tax20_final_deaths": ${EP_ert_tx_fd},"' _n
file write fh `"      "tax20_max_euler_residual": ${EP_ert_tx_er},"' _n
file write fh `"      "checkpoints": ["' _n
forvalues k = 1/7 {
    local comma ","
    if `k' == 7 {
        local comma ""
    }
    file write fh `"        {"' _n
    file write fh `"          "week": ${EP_ec_`k'_w},"' _n
    file write fh `"          "S": ${EP_ec_`k'_S},"' _n
    file write fh `"          "I": ${EP_ec_`k'_I},"' _n
    file write fh `"          "R": ${EP_ec_`k'_R},"' _n
    file write fh `"          "D": ${EP_ec_`k'_D},"' _n
    file write fh `"          "c_s": ${EP_ec_`k'_cs},"' _n
    file write fh `"          "n_s": ${EP_ec_`k'_ns},"' _n
    file write fh `"          "u_s": ${EP_ec_`k'_us},"' _n
    file write fh `"          "agg_consumption": ${EP_ec_`k'_ac}"' _n
    file write fh `"        }`comma'"' _n
}
file write fh `"      ]"' _n
file write fh `"    },"' _n
file write fh `"    "vaccine_opt": {"' _n
file write fh `"      "deaths_no_vaccine": ${EP_vac_none},"' _n
file write fh `"      "deaths_uniform": ${EP_vac_unif},"' _n
file write fh `"      "deaths_oldest_first": ${EP_vac_old},"' _n
file write fh `"      "deaths_highest_contact": ${EP_vac_hc},"' _n
file write fh `"      "deaths_optimal": ${EP_vac_opt},"' _n
file write fh `"      "deaths_optimal_kkt_residual": ${EP_vac_kktd},"' _n
file write fh `"      "deaths_optimal_doses": ${EP_vac_doses},"' _n
file write fh `"      "minimize_reff_optimal": ${EP_vac_ropt},"' _n
file write fh `"      "minimize_reff_kkt_residual": ${EP_vac_kktr}"' _n
file write fh `"    }"' _n
file write fh `"  },"' _n
file write fh `"  "bench_parity": {"' _n
file write fh `"    "engine": "StataNow 19.5 SE","' _n
file write fh `"    "input_schema": "incidence_series","' _n
file write fh `"    "runs": ${EP_bp_runs},"' _n
file write fh `"    "batch_size": ${EP_bp_bs},"' _n
file write fh `"    "workload": {"' _n
file write fh `"      "seirv_age_groups": 16,"' _n
file write fh `"      "seirv_days": ${EP_bp_days},"' _n
file write fh `"      "seirv_trajectories": ${EP_bp_tr},"' _n
file write fh `"      "epiestim_days": ${EP_bp_ed},"' _n
file write fh `"      "ert_horizon_weeks": ${EP_bp_eh}"' _n
file write fh `"    },"' _n
file write fh `"    "cold_ms": ${EP_bp_cold},"' _n
file write fh `"    "median_ms": ${EP_bp_med},"' _n
file write fh `"    "min_ms": ${EP_bp_min},"' _n
file write fh `"    "max_ms": ${EP_bp_max},"' _n
file write fh `"    "runs_ms": ${EP_bp_rmsv},"' _n
file write fh `"    "peak_rss_mb": null,"' _n
file write fh `"    "stage_timings_ms": {"' _n
file write fh `"      "seirv_ensemble_median_ms": ${EP_bp_msv},"' _n
file write fh `"      "epiestim_median_ms": ${EP_bp_mep},"' _n
file write fh `"      "ert_macro_median_ms": ${EP_bp_mer},"' _n
file write fh `"      "seirv_trajectories_per_sec": ${EP_bp_tps}"' _n
file write fh `"    },"' _n
file write fh `"    "estimates": {"' _n
file write fh `"      "ngm_r0": ${EP_bp_r0},"' _n
file write fh `"      "seirv_final_attack_rate_mean": ${EP_bp_arm},"' _n
file write fh `"      "seirv_final_attack_rate_q025": ${EP_bp_arl},"' _n
file write fh `"      "seirv_final_attack_rate_q975": ${EP_bp_arh},"' _n
file write fh `"      "seirv_final_deaths_mean": ${EP_bp_dm},"' _n
file write fh `"      "seirv_total_fev": ${EP_bp_fev},"' _n
file write fh `"      "epiestim_n_windows": ${EP_bp_enw},"' _n
file write fh `"      "epiestim_last_rt_mean": ${EP_bp_ela},"' _n
file write fh `"      "ert_peak_infected": ${EP_bp_epi},"' _n
file write fh `"      "ert_final_deaths": ${EP_bp_efd},"' _n
file write fh `"      "ert_trough_consumption_pct": ${EP_bp_etc},"' _n
file write fh `"      "ert_welfare_w0": ${EP_bp_ew0},"' _n
file write fh `"      "ert_max_euler_residual": ${EP_bp_eer}"' _n
file write fh `"    }"' _n
file write fh `"  },"' _n
file write fh `"  "bench_scale": {"' _n
file write fh `"    "engine": "StataNow 19.5 SE","' _n
file write fh `"    "input_schema": "incidence_series","' _n
file write fh `"    "runs": ${EP_bs_runs},"' _n
file write fh `"    "batch_size": ${EP_bs_bs},"' _n
file write fh `"    "workload": {"' _n
file write fh `"      "seirv_age_groups": 16,"' _n
file write fh `"      "seirv_days": ${EP_bs_days},"' _n
file write fh `"      "seirv_trajectories": ${EP_bs_tr},"' _n
file write fh `"      "epiestim_days": ${EP_bs_ed},"' _n
file write fh `"      "ert_horizon_weeks": ${EP_bs_eh}"' _n
file write fh `"    },"' _n
file write fh `"    "cold_ms": ${EP_bs_cold},"' _n
file write fh `"    "median_ms": ${EP_bs_med},"' _n
file write fh `"    "min_ms": ${EP_bs_min},"' _n
file write fh `"    "max_ms": ${EP_bs_max},"' _n
file write fh `"    "runs_ms": ${EP_bs_rmsv},"' _n
file write fh `"    "peak_rss_mb": null,"' _n
file write fh `"    "stage_timings_ms": {"' _n
file write fh `"      "seirv_ensemble_median_ms": ${EP_bs_msv},"' _n
file write fh `"      "epiestim_median_ms": ${EP_bs_mep},"' _n
file write fh `"      "ert_macro_median_ms": ${EP_bs_mer},"' _n
file write fh `"      "seirv_trajectories_per_sec": ${EP_bs_tps}"' _n
file write fh `"    },"' _n
file write fh `"    "estimates": {"' _n
file write fh `"      "ngm_r0": ${EP_bs_r0},"' _n
file write fh `"      "seirv_final_attack_rate_mean": ${EP_bs_arm},"' _n
file write fh `"      "seirv_final_attack_rate_q025": ${EP_bs_arl},"' _n
file write fh `"      "seirv_final_attack_rate_q975": ${EP_bs_arh},"' _n
file write fh `"      "seirv_final_deaths_mean": ${EP_bs_dm},"' _n
file write fh `"      "seirv_total_fev": ${EP_bs_fev},"' _n
file write fh `"      "epiestim_n_windows": ${EP_bs_enw},"' _n
file write fh `"      "epiestim_last_rt_mean": ${EP_bs_ela},"' _n
file write fh `"      "ert_peak_infected": ${EP_bs_epi},"' _n
file write fh `"      "ert_final_deaths": ${EP_bs_efd},"' _n
file write fh `"      "ert_trough_consumption_pct": ${EP_bs_etc},"' _n
file write fh `"      "ert_welfare_w0": ${EP_bs_ew0},"' _n
file write fh `"      "ert_max_euler_residual": ${EP_bs_eer}"' _n
file write fh `"    }"' _n
file write fh `"  },"' _n
file write fh `"  "stata_builtin_checks": {"' _n
file write fh `"    "poisson_offset_r_hat": ${EP_chk_pois_r},"' _n
file write fh `"    "poisson_offset_se_hc1": ${EP_chk_pois_se},"' _n
file write fh `"    "glm_quasipoisson_r_hat": ${EP_chk_qp_r},"' _n
file write fh `"    "glm_quasipoisson_se": ${EP_chk_qp_se},"' _n
file write fh `"    "glm_quasipoisson_phi": ${EP_chk_qp_phi},"' _n
file write fh `"    "glm_poisson_deviance": ${EP_chk_qp_dev},"' _n
file write fh `"    "ols_early_30d_growth_rate": ${EP_chk_ols_gr},"' _n
file write fh `"    "ols_early_30d_se_hc2": ${EP_chk_ols_se},"' _n
file write fh `"    "ols_early_30d_r2": ${EP_chk_ols_r2},"' _n
file write fh `"    "ert_budget_regress_slope": ${EP_chk_ert_sl},"' _n
file write fh `"    "ert_budget_regress_intercept": ${EP_chk_ert_cn},"' _n
file write fh `"    "ert_budget_regress_r2": ${EP_chk_ert_r2},"' _n
file write fh `"    "mc200_ar_summarize_mean": ${EP_chk_mc_mn},"' _n
file write fh `"    "mc200_ar_summarize_sd": ${EP_chk_mc_sd},"' _n
file write fh `"    "mc200_ar_summarize_p50": ${EP_chk_mc_p50},"' _n
file write fh `"    "mc200_ar_qreg_q025": ${EP_chk_mc_ql},"' _n
file write fh `"    "mc200_ar_qreg_q975": ${EP_chk_mc_qh}"' _n
file write fh `"  }"' _n
file write fh `"}"' _n
file close fh

display "STATA_DONE parity_ms=${EP_p_ms} scale_ms_median=${EP_bs_med} scale_runs=${EP_bs_runs}"
macro drop EP_*
exit, clear

# Mathematical & Algorithmic Specification (`epidemic-rs`)

**Crate Prefix:** `epidemic` (`epidemic-core`, `epidemic-cli`)  
**Precision Standard:** Strict IEEE-754 `f64` (zero external dependencies; Rust `std` only)  
**Parity Tolerance Target:** $\le 10^{-8}$ relative/absolute parity against SciPy (`solve_ivp(..., method="RK45")`, `linalg.eigvals`), R `EpiEstim` (Cori et al., 2013), and reference Eichenbaum–Rebelo–Trabandt (2021) dynamic equilibrium solvers.

---

## Table of Contents

1. [Notation, Conventions & Numerical Hygiene](#1-notation-conventions--numerical-hygiene)
2. [Dormand–Prince RK45 Adaptive ODE Solver with Quartic Dense Output](#2-dormandprince-rk45-adaptive-ode-solver-with-quartic-dense-output)
3. [Compartmental Dynamics: SIR, SEIR & 16-Age-Group POLYMOD SEIR-V](#3-compartmental-dynamics-sir-seir--16-age-group-polymod-seir-v)
4. [Exact Next-Generation Matrix (NGM) $\mathcal{R}_0$, Spectral Radius & Sensitivity](#4-exact-next-generation-matrix-ngm-mathcalr_0-spectral-radius--sensitivity)
5. [Cori et al. (2013, EpiEstim) Exact Bayesian Gamma Posterior $R_t$](#5-cori-et-al-2013-epiestim-exact-bayesian-gamma-posterior-r_t)
6. [Eichenbaum–Rebelo–Trabandt (2021) Epi-Macro Behavioral Equilibrium](#6-eichenbaumrebelotrabandt-2021-epi-macro-behavioral-equilibrium)
7. [Optimal Age-Targeted Vaccine Allocation (Adjoint ODE & Capped-Simplex PGD)](#7-optimal-age-targeted-vaccine-allocation-adjoint-ode--capped-simplex-pgd)
8. [Special Functions, Linear Algebra & Parallel Monte Carlo Engine](#8-special-functions-linear-algebra--parallel-monte-carlo-engine)
9. [Empirical Data Provenance & Calibration Interfaces](#9-empirical-data-provenance--calibration-interfaces)
10. [Algorithmic Complexity Summary](#10-algorithmic-complexity-summary)
11. [References](#11-references)

---

## 1. Notation, Conventions & Numerical Hygiene

- **Scalars:** Lowercase italic letters ($t, h, q, \beta, \gamma, \sigma, \theta$). Machine epsilon for IEEE-754 binary64 is $\varepsilon_{\text{mach}} = 2^{-52} \approx 2.220446049250313 \times 10^{-16}$.
- **Vectors and Matrices:** Vectors in $\mathbb{R}^d$ are indexed $0, \dots, d-1$ (0-based in code, written $a, b \in \{0, \dots, A-1\}$ for age strata). Matrices $M \in \mathbb{R}^{m \times n}$ are stored in contiguous row-major order $M_{i,j} = \texttt{data}[i \cdot n + j]$.
- **Error Handling:** All library routines validate finiteness, positivity, simplex/probability bounds, and dimensional conformability up front, returning `Result<T, EpidemicError>` with zero `unwrap()` or `expect()` calls.
- **Compensated Summation & Online Moments:**
  - Long reductions (ensemble sums, cumulative incidence/deaths, renewal convolutions, welfare sums) use **Neumaier compensated summation**:
    $$s_{\text{new}} = s + x_k, \qquad c \leftarrow c + \begin{cases} (s - s_{\text{new}}) + x_k & \text{if } |s| \ge |x_k|, \\ (x_k - s_{\text{new}}) + s & \text{otherwise.} \end{cases}$$
    Returning $s + c$ preserves accuracy to $O(\varepsilon_{\text{mach}})$ independent of series length $N$.
  - Online ensemble mean and variance use **Welford's single-pass algorithm** with exact unbiased sample degrees-of-freedom correction ($n - 1$ for sample variance, $n$ for population variance):
    $$\delta_k = x_k - \mu_{k-1}, \quad \mu_k = \mu_{k-1} + \frac{\delta_k}{k}, \quad M_{2,k} = M_{2,k-1} + \delta_k (x_k - \mu_k), \quad s^2 = \frac{M_{2,n}}{n - 1} \;\; (n \ge 2).$$
  - Log-domain probability aggregations use shifted **log-sum-exp**:
    $$\operatorname{LSE}(z_0, \dots, z_{m-1}) = z_{\max} + \ln \sum_{k=0}^{m-1} \exp(z_k - z_{\max}), \qquad z_{\max} = \max_k z_k.$$
- **Quantile Convention (Hyndman & Fan Type 7):** Matches R's `quantile(..., type = 7)` and NumPy's `np.quantile(..., method="linear")` for sorted sample $x_{(0)} \le \dots \le x_{(n-1)}$ and probability $p \in [0, 1]$:
  $$h = p (n - 1), \quad j = \lfloor h \rfloor, \quad g = h - j, \quad \hat{q}_p = (1 - g) x_{(j)} + g x_{(\min(j+1, n-1))}.$$

---

## 2. Dormand–Prince RK45 Adaptive ODE Solver with Quartic Dense Output

We solve initial value problems of the form
$$\frac{dy}{dt} = f(t, y), \qquad y(t_0) = y_0 \in \mathbb{R}^d, \qquad t \in [t_0, t_1],$$
supporting both forward ($t_1 > t_0$) and backward ($t_1 < t_0$, used in the adjoint ODE of Section 7) integration with direction $\eta = \operatorname{sgn}(t_1 - t_0) \in \{-1, +1\}$.

### 2.1 Exact 7-Stage FSAL Butcher Tableau (DOPRI5)

Following Dormand & Prince (1980, Table 2) and Hairer, Nørsett & Wanner (1993, Section II.5, Table 5.2), the embedded $5(4)$ explicit Runge–Kutta method computes 7 stages per step (6 new RHS evaluations per accepted step via the First-Same-As-Last property $k_1^{(n+1)} = k_7^{(n)}$):

$$k_i = f\!\left(t_n + c_i h,\; y_n + h \sum_{j=1}^{i-1} a_{i,j} k_j\right), \qquad i = 1, \dots, 7,$$

with exact rational tableau coefficients:

| Stage $i$ | $c_i$ | $a_{i,1}$ | $a_{i,2}$ | $a_{i,3}$ | $a_{i,4}$ | $a_{i,5}$ | $a_{i,6}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | $0$ | | | | | | |
| 2 | $\frac{1}{5}$ | $\frac{1}{5}$ | | | | | |
| 3 | $\frac{3}{10}$ | $\frac{3}{40}$ | $\frac{9}{40}$ | | | | |
| 4 | $\frac{4}{5}$ | $\frac{44}{45}$ | $-\frac{56}{15}$ | $\frac{32}{9}$ | | | |
| 5 | $\frac{8}{9}$ | $\frac{19372}{6561}$ | $-\frac{25360}{2187}$ | $\frac{64448}{6561}$ | $-\frac{212}{729}$ | | |
| 6 | $1$ | $\frac{9017}{3168}$ | $-\frac{355}{33}$ | $\frac{46732}{5247}$ | $\frac{49}{176}$ | $-\frac{5103}{18656}$ | |
| 7 | $1$ | $\frac{35}{384}$ | $0$ | $\frac{500}{1113}$ | $\frac{125}{192}$ | $-\frac{2187}{6784}$ | $\frac{11}{84}$ |

The 5th-order propagating solution (local extrapolation) and 4th-order embedded estimate are:
$$y_{n+1} = y_n + h \sum_{i=1}^{7} b_i k_i, \qquad \hat{y}_{n+1} = y_n + h \sum_{i=1}^{7} \hat{b}_i k_i,$$
where $b_i = a_{7,i}$ (with $b_7 = 0$), and the exact error weights $e_i = b_i - \hat{b}_i$ are:
$$e = \left(\frac{71}{57600},\; 0,\; -\frac{71}{16695},\; \frac{71}{1920},\; -\frac{17253}{339200},\; \frac{22}{525},\; -\frac{1}{40}\right), \qquad \sum_{i=1}^{7} e_i = 0.$$

### 2.2 Local Error Control, Initial Step & Step-Size Controller

1. **Hairer–Nørsett–Wanner Initial Step Selection** (when `initial_step` is `None`):
   Given $f_0 = f(t_0, y_0)$ and scale $\text{sc}_j = \text{atol}_j + \text{rtol} \cdot |y_{0,j}|$:
   $$d_0 = \sqrt{\frac{1}{d}\sum_{j=0}^{d-1}\left(\frac{y_{0,j}}{\text{sc}_j}\right)^2}, \qquad d_1 = \sqrt{\frac{1}{d}\sum_{j=0}^{d-1}\left(\frac{f_{0,j}}{\text{sc}_j}\right)^2}.$$
   Set $h_0 = 10^{-6}$ if $\min(d_0, d_1) < 10^{-5}$, else $h_0 = 0.01 (d_0 / d_1)$. Evaluate $y_1 = y_0 + \eta h_0 f_0$, $f_1 = f(t_0 + \eta h_0, y_1)$, and second-derivative norm
   $$d_2 = \frac{1}{h_0}\sqrt{\frac{1}{d}\sum_{j=0}^{d-1}\left(\frac{f_{1,j} - f_{0,j}}{\text{sc}_j}\right)^2}.$$
   If $\max(d_1, d_2) \le 10^{-15}$, set $h_1 = \max(10^{-6}, h_0 \cdot 10^{-3})$; else $h_1 = (0.01 / \max(d_1, d_2))^{1/5}$. The initial step is $h_{\text{init}} = \eta \cdot \min(100 h_0, h_1, |t_1 - t_0|, h_{\max})$.

2. **Scaled RMS Local Error Norm:**
   $$\text{scale}_j = \text{atol}_j + \text{rtol} \cdot \max(|y_{n,j}|, |y_{n+1,j}|), \qquad \text{err} = \sqrt{\frac{1}{d}\sum_{j=0}^{d-1}\left(\frac{h \sum_{i=1}^{7} e_i k_{i,j}}{\text{scale}_j}\right)^2}.$$
   A step is **accepted** iff $\text{err} \le 1.0$ (and all entries of $y_{n+1}, k_7$ are finite).

3. **Step-Size Update:**
   With safety factor $S = 0.9$, minimum factor $f_{\min} = 0.2$, maximum factor $f_{\max} = 10.0$, and error-order exponent $p_{\text{err}} = 1/5$ (matching SciPy `RK45` and Hairer et al. `DOPRI5`):
   - **Standard I-Controller (default for exact SciPy parity):**
     $$\text{fac} = \begin{cases} f_{\max} & \text{if } \text{err} = 0, \\ \operatorname{clip}\!\left(S \cdot \text{err}^{-1/5},\; f_{\min},\; f_{\max}\right) & \text{if } \text{err} > 0. \end{cases}$$
     On step rejection, cap growth at $\le 1.0$; immediately after a rejection, cap next accepted growth at $\le 1.0$ to prevent step-size thrashing.
   - **Optional Gustaffson PI-Controller** (`use_pi_controller = true`, Hairer & Wanner II.4):
     $$h_{\text{new}} = h \cdot \operatorname{clip}\!\left(S \cdot \text{err}_n^{-\alpha} \cdot \text{err}_{n-1}^{\beta_{\text{PI}}},\; f_{\min},\; f_{\max}\right), \qquad \alpha = 0.7 / 5 = 0.14,\; \beta_{\text{PI}} = 0.4 / 5 = 0.08.$$

4. **Edge Cases & Guards:**
   - **Step-size underflow:** If $|h| < \max(h_{\min},\; 10 \cdot \varepsilon_{\text{mach}} \cdot \max(|t_n|, |t_1|))$ before reaching $t_1$, return `EpidemicError::StepSizeUnderflow`.
   - **Max steps exceeded:** If total accepted + rejected steps exceeds `max_steps`, return `EpidemicError::MaxStepsExceeded`.
   - **Non-finite RHS / state:** Any `NaN` or `±Inf` rejects step immediately or returns `EpidemicError::NonFiniteValue`.
   - **Zero-length span ($t_0 = t_1$):** Returns `[t_0]` and `[y_0]` immediately with $0$ RHS evaluations.

### 2.3 Exact Quartic Continuous Dense Output (Shampine, 1986)

To evaluate $y(t)$ at arbitrary output times $t \in [t_n, t_{n+1}]$ (for `t_eval` grids and backward adjoint interpolation) without distorting adaptive step sizes, we use the exact 4th-order Shampine (1986) $C^1$-continuous quartic polynomial matching `scipy.integrate.solve_ivp`'s `RkDenseOutput`:

Let $\theta = (t - t_n)/h \in [0, 1]$, and let $K \in \mathbb{R}^{d \times 7}$ have columns $k_1, \dots, k_7$. Define the polynomial coefficient matrix $Q = K P \in \mathbb{R}^{d \times 4}$, where $P \in \mathbb{R}^{7 \times 4}$ has exact rational entries:

$$P = \begin{pmatrix}
1 & -\frac{8048581381}{2820520608} & \frac{8663915743}{2820520608} & -\frac{12715105075}{11282082432} \\
0 & 0 & 0 & 0 \\
0 & \frac{131558114200}{32700410799} & -\frac{68118460800}{10900136933} & \frac{87487479700}{32700410799} \\
0 & -\frac{1754552775}{470086768} & \frac{14199869525}{1410260304} & -\frac{10690763975}{1880347072} \\
0 & \frac{127303824393}{49829197408} & -\frac{318862633887}{49829197408} & \frac{701980252875}{199316789632} \\
0 & -\frac{282668133}{205662961} & \frac{2019193451}{616988883} & -\frac{1453857185}{822651844} \\
0 & \frac{40617522}{29380423} & -\frac{110615467}{29380423} & \frac{69997945}{29380423}
\end{pmatrix}.$$

Then for any $\theta \in [0, 1]$, Horner evaluation gives:
$$u(t_n + \theta h) = y_n + h \left(\theta Q_{\cdot,0} + \theta^2 Q_{\cdot,1} + \theta^3 Q_{\cdot,2} + \theta^4 Q_{\cdot,3}\right),$$
satisfying $u(t_n) = y_n$, $u(t_{n+1}) = y_{n+1}$ (since $\sum_{m=0}^3 P_{i,m} = b_i$), $u'(t_n) = k_1$, $u'(t_{n+1}) = k_7$, and uniform error $\sup_{\theta \in [0,1]} \|u(t_n + \theta h) - y(t_n + \theta h)\| = O(h^5)$.

---

## 3. Compartmental Dynamics: SIR, SEIR & 16-Age-Group POLYMOD SEIR-V

### 3.1 Homogeneous SIR Model ($d = 3$)

State vector $y = (S, I, R)^T \in \mathbb{R}_{\ge 0}^3$, constant total population $N = S(0) + I(0) + R(0) > 0$, transmission rate $\beta > 0$, recovery rate $\gamma > 0$:
$$\frac{dS}{dt} = -\beta \frac{S I}{N}, \qquad \frac{dI}{dt} = \beta \frac{S I}{N} - \gamma I, \qquad \frac{dR}{dt} = \gamma I.$$
- **Exact invariants:** $S(t) + I(t) + R(t) = N$, and first integral $I(t) + S(t) - \frac{N}{\mathcal{R}_0} \ln S(t) = \text{const}$, where $\mathcal{R}_0 = \beta / \gamma$.
- **Exact final-size relation** (for $I(0) \to 0^+$ or general $(S_0, I_0, R_0)$):
  $$S_\infty = S_0 \exp\!\left(-\frac{\mathcal{R}_0}{N}(N - R_0 - S_\infty)\right), \qquad R_\infty = N - S_\infty,$$
  solvable to $10^{-15}$ via Newton–Raphson on $g(S_\infty) = S_\infty - S_0 \exp(-\frac{\mathcal{R}_0}{N}(S_0 + I_0 - S_\infty)) = 0$ (useful as an analytical ODE verification check).

### 3.2 Homogeneous SEIR Model ($d = 4$)

State vector $y = (S, E, I, R)^T \in \mathbb{R}_{\ge 0}^4$, total population $N = S + E + I + R$, incubation/progression rate $\sigma > 0$ (mean latent period $1/\sigma$), recovery rate $\gamma > 0$:
$$\frac{dS}{dt} = -\beta \frac{S I}{N}, \qquad \frac{dE}{dt} = \beta \frac{S I}{N} - \sigma E, \qquad \frac{dI}{dt} = \sigma E - \gamma I, \qquad \frac{dR}{dt} = \gamma I.$$
Exact basic reproduction number $\mathcal{R}_0 = \beta / \gamma$ (invariant to $\sigma > 0$ in the absence of vital dynamics); exact epidemic exponential growth rate $r$ solves the characteristic quadratic $r^2 + (\sigma + \gamma) r + \sigma \gamma (1 - \mathcal{R}_0) = 0$:
$$r = \frac{-(\sigma + \gamma) + \sqrt{(\sigma - \gamma)^2 + 4 \sigma \gamma \mathcal{R}_0}}{2}.$$

### 3.3 Age-Stratified POLYMOD Contact-Matrix SEIR-V Model ($d = 8A$, canonical $A = 16$)

The population is partitioned into $A$ age strata indexed $a \in \{0, \dots, A-1\}$ (canonical $A = 16$ five-year brackets: `0-4, 5-9, 10-14, ..., 70-74, 75+`, matching Mossong et al., 2008 POLYMOD and Prem et al., 2017/2021).

#### State Layout ($y \in \mathbb{R}^{8A}$)
For each stratum $a \in \{0, \dots, A-1\}$, we track 8 compartments stored in contiguous age-major layout (block offset $8a$):
1. $S_a$: unvaccinated susceptible
2. $V_a$: vaccinated susceptible (leaky protection against infection $\text{ve}_S \in [0, 1]$)
3. $E_a$: unvaccinated exposed (latent)
4. $E_a^V$: vaccinated breakthrough exposed (latent)
5. $I_a$: unvaccinated infectious
6. $I_a^V$: vaccinated breakthrough infectious (onward infectiousness reduced by $\text{ve}_I \in [0, 1]$)
7. $R_a$: recovered with infection-acquired immunity
8. $D_a$: cumulative disease-induced deaths (fatality reduced by $\text{ve}_D \in [0, 1]$ for breakthrough cases)

When $\text{ve}_I = 0$ and $\text{ve}_D = 0$, the sums $E_a + E_a^V$ and $I_a + I_a^V$ collapse identically to the 6-compartment SEIR-V system.

#### Demographic Reciprocity of the Contact Matrix
Let $C \in \mathbb{R}_{\ge 0}^{A \times A}$ denote the contact matrix where $C_{a,b}$ is the mean daily number of contacts an individual in age group $a$ makes with individuals in age group $b$, and $N_a > 0$ is the population of age group $a$. Physical contact reciprocity requires $N_a C_{a,b} = N_b C_{b,a}$ for all $a, b$. Given a raw survey matrix $C^{\text{raw}}$ (e.g., POLYMOD), reciprocity symmetrization (Arregui et al., 2018) is:
$$C_{a,b} = \frac{N_a C_{a,b}^{\text{raw}} + N_b C_{b,a}^{\text{raw}}}{2 N_a}.$$

#### Force of Infection
With baseline transmissibility scalar $q > 0$, age-specific susceptibility $u_a > 0$, and contact scaling denominator $\tilde{N}_b(t)$ (either `FixedPopulation`: $\tilde{N}_b = N_b$, the standard POLYMOD/Bubar et al. 2021 convention, or `LivingPopulation`: $\tilde{N}_b(t) = \max(N_b - D_b(t), \epsilon)$):
$$\lambda_a(t) = q \, u_a \sum_{b=0}^{A-1} C_{a,b} \, \frac{I_b(t) + (1 - \text{ve}_I) I_b^V(t)}{\tilde{N}_b(t)}.$$

#### Governing Differential Equations ($8A$ Equations)
Let $\phi_a(t) \ge 0$ be the per-capita vaccination hazard for susceptibles in stratum $a$ (piecewise-constant or smooth schedule), $\omega_V \ge 0$ the vaccine immunity waning rate, $\omega_R \ge 0$ the infection-acquired immunity waning rate, $\sigma_a > 0$ the latent progression rate, $\gamma_a > 0$ the recovery/removal rate, $\text{ifr}_a \in [0, 1]$ the unvaccinated infection fatality ratio, and $\text{ifr}_a^V = (1 - \text{ve}_D)\,\text{ifr}_a$:

$$\begin{aligned}
\frac{dS_a}{dt} &= -\lambda_a(t) S_a - \phi_a(t) S_a + \omega_V V_a + \omega_R R_a, \\
\frac{dV_a}{dt} &= \phi_a(t) S_a - (1 - \text{ve}_S)\lambda_a(t) V_a - \omega_V V_a, \\
\frac{dE_a}{dt} &= \lambda_a(t) S_a - \sigma_a E_a, \\
\frac{dE_a^V}{dt} &= (1 - \text{ve}_S)\lambda_a(t) V_a - \sigma_a E_a^V, \\
\frac{dI_a}{dt} &= \sigma_a E_a - \gamma_a I_a, \\
\frac{dI_a^V}{dt} &= \sigma_a E_a^V - \gamma_a I_a^V, \\
\frac{dR_a}{dt} &= (1 - \text{ifr}_a)\gamma_a I_a + (1 - \text{ifr}_a^V)\gamma_a I_a^V - \omega_R R_a, \\
\frac{dD_a}{dt} &= \text{ifr}_a \gamma_a I_a + \text{ifr}_a^V \gamma_a I_a^V.
\end{aligned}$$

- **Exact stratum mass conservation:** Summing all 8 derivatives yields $\frac{d}{dt}(S_a + V_a + E_a + E_a^V + I_a + I_a^V + R_a + D_a) \equiv 0$ identically for every $a \in \{0, \dots, A-1\}$. Along every RK45 trajectory we track
  $$\Delta_{\text{cons}} = \max_{t, a} \frac{\left|\sum_{c} c_a(t) - N_a\right|}{N_a}.$$
- **Instantaneous incidence rate** (new infections per day entering $E + E^V$):
  $$\iota_a(t) = \lambda_a(t)\left(S_a(t) + (1 - \text{ve}_S) V_a(t)\right), \qquad \iota(t) = \sum_{a=0}^{A-1} \iota_a(t).$$

#### Multi-Core Parameter-Uncertainty Monte Carlo Ensemble
For $M$ draws (benchmark: $M = 5{,}000$ trajectories over $T = 365$ days across $A = 16$ age groups):
- Each draw $m \in \{0, \dots, M-1\}$ receives an independent deterministic PRNG stream seeded from `(master_seed, m)` via `SplitMix64` $\to$ `Xoshiro256PlusPlus`, guaranteeing **bit-for-bit identical output regardless of thread count**.
- Work is partitioned across worker threads via `std::thread::scope` (zero external crates).
- Parameters sampled per trajectory (optional per-parameter distributions): transmissibility $q$ (or target $\mathcal{R}_0$), latent rate $\sigma$, recovery rate $\gamma$, vaccine efficacies $(\text{ve}_S, \text{ve}_I, \text{ve}_D)$, and multiplicative IFR / contact scale factors.
- Summary statistics at every evaluation day $t_k$: Welford mean, unbiased SD ($\text{DOF} = M - 1$), and Hyndman–Fan Type 7 quantiles $\{0.025, 0.05, 0.25, 0.50, 0.75, 0.95, 0.975\}$.

---

## 4. Exact Next-Generation Matrix (NGM) $\mathcal{R}_0$, Spectral Radius & Sensitivity

Following Diekmann, Heesterbeek & Roberts (2010, *JRSI* 7:873–885) and van den Driessche & Watmough (2002, *Math. Biosci.* 180:29–48), consider the infected subsystem $x \in \mathbb{R}^m$ linearized about a disease-free state $y^*$:
$$\frac{dx}{dt} = (F - V) x = (T + \Sigma) x,$$
where:
- $F = T \in \mathbb{R}_{\ge 0}^{m \times m}$ is the **transmission matrix** (rates of appearance of *new* infections in each infected state),
- $V = -\Sigma \in \mathbb{R}^{m \times m}$ is the **transition matrix** (progression, recovery, mortality, waning between/out of infected states), where $-V$ is a Metzler matrix with all eigenvalues having strictly negative real parts ($V$ is a nonsingular $M$-matrix, hence $V^{-1} \ge 0$).

### 4.1 General NGM Construction (Domain at Large $K_L$)
$$K_L = F V^{-1} = -T \Sigma^{-1} \in \mathbb{R}_{\ge 0}^{m \times m}, \qquad \mathcal{R}_0 = \rho(K_L) = \max_{k} |\lambda_k(K_L)|.$$
We compute $V^{-1}$ via LU factorization with partial pivoting (`LuDecomposition::solve` applied to columns of $I_m$, never explicit Gauss–Jordan), form $K_L = F V^{-1}$ (or solve $V^T X^T = F^T$ directly), and compute the complete spectrum $\{\lambda_k\}_{k=0}^{m-1} \subset \mathbb{C}$ via **Householder Hessenberg reduction + Francis implicit double-shift QR iteration**. By the Perron–Frobenius theorem, because $K_L \ge 0$, the spectral radius $\rho(K_L)$ is itself a nonnegative real eigenvalue of $K_L$.

### 4.2 Reduced Small-Domain NGM for Age-Stratified SEIR-V ($K_S \in \mathbb{R}^{A \times A}$)

For the $A$-group SEIR-V system with infected states ordered as $x = (E, E^V, I, I^V) \in \mathbb{R}^{4A}$ evaluated at any state $(S^*, V^*)$, let $M \in \mathbb{R}_{\ge 0}^{A \times A}$ have entries $M_{a,b} = q u_a C_{a,b} / \tilde{N}_b$, and let $D_z = \operatorname{diag}(z)$. Then:
$$F = \begin{pmatrix}
0 & 0 & D_{S^*} M & (1-\text{ve}_I) D_{S^*} M \\
0 & 0 & (1-\text{ve}_S) D_{V^*} M & (1-\text{ve}_S)(1-\text{ve}_I) D_{V^*} M \\
0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0
\end{pmatrix}, \qquad
V = \begin{pmatrix}
D_\sigma & 0 & 0 & 0 \\
0 & D_\sigma & 0 & 0 \\
-D_\sigma & 0 & D_\gamma & 0 \\
0 & -D_\sigma & 0 & D_\gamma
\end{pmatrix}.$$

Inverting the block lower-triangular matrix $V$ analytically gives:
$$V^{-1} = \begin{pmatrix}
D_\sigma^{-1} & 0 & 0 & 0 \\
0 & D_\sigma^{-1} & 0 & 0 \\
D_\gamma^{-1} & 0 & D_\gamma^{-1} & 0 \\
0 & D_\gamma^{-1} & 0 & D_\gamma^{-1}
\end{pmatrix}.$$

Hence the upper-left $2A \times 2A$ block of $K_L = F V^{-1}$ factors as $K_{2A} = P' Q'$, where
$$P' = \begin{pmatrix} D_{S^*} \\ (1-\text{ve}_S) D_{V^*} \end{pmatrix} M D_\gamma^{-1} \in \mathbb{R}^{2A \times A}, \qquad Q' = \begin{pmatrix} I_A & (1-\text{ve}_I) I_A \end{pmatrix} \in \mathbb{R}^{A \times 2A}.$$

By Sylvester's nonzero eigenvalue theorem ($\operatorname{spec}_{\neq 0}(P' Q') = \operatorname{spec}_{\neq 0}(Q' P')$; Diekmann et al., 2010, Theorem 2.1), the nonzero eigenvalues of the $4A \times 4A$ matrix $K_L$ coincide identically with the nonzero eigenvalues of the $A \times A$ small-domain NGM:
$$(K_S)_{a,b} = \left[ S_a^* + (1 - \text{ve}_S)(1 - \text{ve}_I) V_a^* \right] \frac{q \, u_a \, C_{a,b}}{\tilde{N}_b \, \gamma_b}, \qquad a, b \in \{0, \dots, A-1\}.$$

- **Basic reproduction number:** $\mathcal{R}_0 = \rho(K_S(N, 0))$ at the wholly susceptible disease-free equilibrium ($S^* = N, V^* = 0$).
- **Effective reproduction number:** $R_{\text{eff}}(t) = \rho(K_S(S(t), V(t)))$ at any time $t$.
- **Exact transmissibility calibration:** Since $K_S$ is strictly homogeneous of degree 1 in $q$, calibrating $q$ to achieve an exact target $\mathcal{R}_0^{\text{target}} > 0$ requires one eigenvalue solve at $q = 1$:
  $$q^* = \frac{\mathcal{R}_0^{\text{target}}}{\rho\big(K_S\big|_{q=1}\big)}.$$

### 4.3 Perron Eigenvectors & Caswell Sensitivity / Elasticity

When $\rho(K_S) > 0$ is a simple dominant eigenvalue (guaranteed for irreducible $K_S$), let $v \in \mathbb{R}_{\ge 0}^A$ and $w \in \mathbb{R}_{\ge 0}^A$ be the right and left Perron eigenvectors satisfying $K_S v = \rho v$ and $K_S^T w = \rho w$, normalized so that $\|v\|_1 = 1$ and $w^T v = 1$. They are computed via shifted inverse iteration $(K_S - (\rho + \delta) I)^{-1}$ (and its transpose) with $\delta = 10^{-12} \max(1, \rho)$ and verified by residual $\|K_S v - \rho v\|_\infty < 10^{-11}$.

The exact **sensitivity** and **elasticity** matrices (Caswell, 2001) are:
$$\frac{\partial \mathcal{R}_0}{\partial (K_S)_{a,b}} = \frac{w_a v_b}{w^T v}, \qquad E_{a,b} = \frac{(K_S)_{a,b}}{\mathcal{R}_0}\frac{\partial \mathcal{R}_0}{\partial (K_S)_{a,b}}, \qquad \sum_{a,b} E_{a,b} = 1.$$
And the exact gradient of post-vaccination $R_{\text{eff}}(v) = \rho(K_S(S^0 - v, V^0 + v))$ with respect to vaccine doses $v_a$ allocated to stratum $a$ is:
$$\frac{\partial R_{\text{eff}}}{\partial v_a} = -\left[1 - (1 - \text{ve}_S)(1 - \text{ve}_I)\right] \frac{w_a \sum_{b=0}^{A-1} (M D_\gamma^{-1})_{a,b} v_b^{\text{eig}}}{w^T v^{\text{eig}}}.$$

**Edge Cases:**
- Zero matrix ($K = 0$) or strictly nilpotent $K$: $\rho(K) = 0$ cleanly returned without division by zero.
- Reducible or imprimitive (cyclic/bipartite) contact matrices: Francis double-shift QR finds all eigenvalues without power-iteration oscillation; if multiple eigenvalues share modulus $\rho$, $\mathcal{R}_0 = \rho$ is still exact and eigenvector non-uniqueness is handled gracefully.

---

## 5. Cori et al. (2013, EpiEstim) Exact Bayesian Gamma Posterior $R_t$

Following Cori, Ferguson, Fraser & Cauchemez (2013, *American Journal of Epidemiology* 178(9):1505–1512), we estimate the instantaneous reproduction number $R_t$ from a daily incidence series $I_0, I_1, \dots, I_{T-1} \in \mathbb{R}_{\ge 0}$ and a discrete serial interval distribution $w = (w_1, \dots, w_S)$ satisfying $w_s \ge 0$, $\sum_{s=1}^S w_s = 1$ (with $w_0 = 0$).

### 5.1 Discrete Shifted-Gamma Serial Interval (`EpiEstim::discr_si`)

For a continuous serial interval $T_{\text{si}} = 1 + X$ shifted by $1$ day with mean $\mu_{\text{si}} > 1$ and standard deviation $\sigma_{\text{si}} > 0$, $X \sim \text{Gamma}(a_{\text{si}}, \text{scale} = b_{\text{si}})$ has shape and scale parameters:
$$a_{\text{si}} = \left(\frac{\mu_{\text{si}} - 1}{\sigma_{\text{si}}}\right)^2, \qquad b_{\text{si}} = \frac{\sigma_{\text{si}}^2}{\mu_{\text{si}} - 1}.$$
Convolving the shifted Gamma density with the triangular kernel $K(u) = (1 - |u|)_+$ representing daily rounding of both infector and infectee symptom onset times (Cori et al., 2013, Web Appendix 11) yields the exact closed-form discrete probability mass at lag $k \ge 1$:
$$\begin{aligned}
w_k &= k \, F_\Gamma(k; a_{\text{si}}, b_{\text{si}}) + (k - 2) F_\Gamma(k - 2; a_{\text{si}}, b_{\text{si}}) - 2(k - 1) F_\Gamma(k - 1; a_{\text{si}}, b_{\text{si}}) \\
&\quad + a_{\text{si}} b_{\text{si}} \Big[ 2 F_\Gamma(k - 1; a_{\text{si}} + 1, b_{\text{si}}) - F_\Gamma(k - 2; a_{\text{si}} + 1, b_{\text{si}}) - F_\Gamma(k; a_{\text{si}} + 1, b_{\text{si}}) \Big],
\end{aligned}$$
where $F_\Gamma(x; a, b) = P(a, x/b)$ for $x > 0$ and $F_\Gamma(x; a, b) = 0$ for $x \le 0$. We clamp numerical noise $< 0$ to $0$ and renormalize over $k = 1, \dots, S_{\max}$ when truncated at $S_{\max}$ (choosing $S_{\max}$ automatically so tail mass $< 10^{-12}$ when not manually specified).

### 5.2 Renewal Equation & Exact Conjugate Gamma Posterior

1. **Total infectiousness (renewal kernel convolution)** at day $t \in \{0, \dots, T-1\}$:
   $$\Lambda_t = \sum_{s=1}^{\min(t, S)} I_{t - s} \, w_s, \qquad (\Lambda_0 = 0),$$
   computed with Neumaier compensated summation.

2. **Sliding-Window Poisson Likelihood:**
   Assuming $R_t$ is constant over the $W$-day window $[t_1, t_2]$ where $t_1 = t_2 - W + 1 \ge 1$ (default $W = 7$, corresponding to Cori et al.'s $\tau = W - 1 = 6$, i.e. `[t_start, t_end]` with `t_end = t_start + 6`):
   $$I_u \mid I_{0..u-1}, R_{t_1, t_2} \sim \operatorname{Poisson}\!\left(R_{t_1, t_2} \Lambda_u\right) \quad \text{independently for } u \in \{t_1, \dots, t_2\}.$$
   Joint likelihood:
   $$\mathcal{L}(R_{t_1, t_2}) = \prod_{u=t_1}^{t_2} \frac{(R_{t_1, t_2} \Lambda_u)^{I_u} e^{-R_{t_1, t_2} \Lambda_u}}{I_u!} \propto R_{t_1, t_2}^{\sum_{u=t_1}^{t_2} I_u} \exp\!\left(-R_{t_1, t_2} \sum_{u=t_1}^{t_2} \Lambda_u\right).$$

3. **Conjugate Gamma Prior** (default Cori et al. 2013: $\mu_0 = 5.0, \sigma_0 = 5.0 \implies a_0 = 1.0, b_0 = 0.2$):
   $$R_{t_1, t_2} \sim \operatorname{Gamma}(a_0, \text{rate} = b_0), \qquad a_0 = \left(\frac{\mu_0}{\sigma_0}\right)^2, \qquad b_0 = \frac{\mu_0}{\sigma_0^2} = \frac{1}{\theta_0}.$$

4. **Exact Conjugate Gamma Posterior:**
   $$R_{t_1, t_2} \mid I_{0..t_2} \sim \operatorname{Gamma}(a_{\text{post}}, \text{rate} = b_{\text{post}}),$$
   $$a_{\text{post}} = a_0 + \sum_{u=t_1}^{t_2} I_u, \qquad b_{\text{post}} = b_0 + \sum_{u=t_1}^{t_2} \Lambda_u.$$

5. **Exact Posterior Summary Statistics:**
   $$\begin{aligned}
   \mathbb{E}[R_t \mid I] &= \frac{a_{\text{post}}}{b_{\text{post}}}, & \operatorname{SD}(R_t \mid I) &= \frac{\sqrt{a_{\text{post}}}}{b_{\text{post}}}, \\
   \operatorname{Mode}(R_t \mid I) &= \frac{\max(a_{\text{post}} - 1, 0)}{b_{\text{post}}}, & \operatorname{CV}(R_t \mid I) &= \frac{1}{\sqrt{a_{\text{post}}}}, \\
   q_p(R_t \mid I) &= F_\Gamma^{-1}(p; a_{\text{post}}, \text{rate} = b_{\text{post}}), & P(R_t > 1 \mid I) &= Q(a_{\text{post}}, b_{\text{post}}),
   \end{aligned}$$
   evaluated for $p \in \{0.025, 0.05, 0.25, 0.50, 0.75, 0.95, 0.975\}$.
   - **Cori et al. (2013) Minimum-Data / Reliability Criterion:** Flags windows with $\operatorname{CV} > 0.3$ (equivalently $\sum_{u=t_1}^{t_2} I_u < a_0^{-1}\text{-adjusted } 1/0.3^2 - a_0 \approx 11.11 - a_0$, or total infectiousness $\sum \Lambda_u = 0$) with `low_incidence_warning = true` while still returning the exact mathematically well-defined Gamma posterior (which smoothly reverts to the prior when $\sum I_u = \sum \Lambda_u = 0$).

### 5.3 Uncertain Serial Interval Extension (`method = "uncertain_si"`)

When $(\mu_{\text{si}}, \sigma_{\text{si}})$ are themselves uncertain, draw $M_{\text{si}}$ pairs from truncated normal distributions:
$$\mu_{\text{si}}^{(m)} \sim \mathcal{TN}(\bar{\mu}, s_\mu^2;\; \mu_{\min}, \mu_{\max}), \qquad \sigma_{\text{si}}^{(m)} \sim \mathcal{TN}(\bar{\sigma}, s_\sigma^2;\; \sigma_{\min}, \sigma_{\max})$$
with $\mu_{\min} > 1, \sigma_{\min} > 0$. For each window $[t_1, t_2]$, the marginal posterior is the equally weighted mixture of $M_{\text{si}}$ Gamma distributions $\frac{1}{M_{\text{si}}} \sum_{m=1}^{M_{\text{si}}} \operatorname{Gamma}(a_{\text{post}}, b_{\text{post}}^{(m)})$:
- **Exact mixture mean & variance** (Laws of Total Expectation and Variance):
  $$\mu_{\text{mix}} = \frac{1}{M_{\text{si}}} \sum_{m=1}^{M_{\text{si}}} \mu_m, \qquad \sigma_{\text{mix}}^2 = \frac{1}{M_{\text{si}}} \sum_{m=1}^{M_{\text{si}}} \sigma_m^2 + \frac{1}{M_{\text{si}}} \sum_{m=1}^{M_{\text{si}}} (\mu_m - \mu_{\text{mix}})^2.$$
- **Exact mixture quantiles:** Computed deterministically by bracketed Newton/bisection inversion of the exact mixture CDF $F_{\text{mix}}(r) = \frac{1}{M_{\text{si}}} \sum_{m=1}^{M_{\text{si}}} P(a_{\text{post}}, b_{\text{post}}^{(m)} r) = p$ to tolerance $10^{-12}$ (eliminating Monte Carlo sampling noise in the quantile inversion while matching Cori et al.'s `uncertain_si` marginal posterior).

---

## 6. Eichenbaum–Rebelo–Trabandt (2021) Epi-Macro Behavioral Equilibrium

Following Eichenbaum, Rebelo & Trabandt (2021, *Review of Financial Studies* 34(11):5149–5187), time is discrete in weeks $t = 0, 1, \dots, H - 1$ (benchmark $H = 250$). Initial population is normalized to $1$: $S_0 = 1 - \varepsilon, I_0 = \varepsilon, R_0 = 0, D_0 = 0$.

### 6.1 Preferences, Production & Budget Constraints

Per-period utility for consumption $c > 0$ and hours worked $n \ge 0$ is:
$$u(c, n) = \bar{u} + \ln(c) - \frac{\theta}{2} n^2,$$
with weekly discount factor $\beta \in (0, 1)$, labor disutility parameter $\theta > 0$, optional utility-level shift $\bar{u} \ge 0$ (baseline ERT 2021 sets $\bar{u} = 0$, with death normalized to lifetime utility $0$).

Production is linear in effective labor with productivity $A > 0$, real wage $w_t = A$, and health-state productivity multipliers $\phi^s = \phi^r = 1$, $\phi^i = \phi \in (0, 1]$ (ERT baseline $\phi = 0.8$). Under an optional containment consumption tax $\mu_t \ge 0$ rebated lump-sum as $\Gamma_t$:
$$(1 + \mu_t) c_t^j = A \phi^j n_t^j + \Gamma_t, \qquad j \in \{s, i, r\},$$
with government budget balance over the living population ($S_t + I_t + R_t = 1 - D_t$), preserving aggregate resource feasibility $C_t \equiv Y_t$ (ERT 2021, Eq. 18):
$$\Gamma_t = \frac{\mu_t \left(S_t C_t^s + I_t C_t^i + R_t C_t^r\right)}{S_t + I_t + R_t}.$$
In laissez-faire decentralized equilibrium, $\mu_t \equiv 0$ and $\Gamma_t \equiv 0$.

### 6.2 Endogenous Infection Probability & Epidemiological Law of Motion

An individual susceptible choosing $(c_t^s, n_t^s)$ faces probability of becoming infected in week $t$:
$$\tau_t = \pi_1 c_t^s (I_t C_t^i) + \pi_2 n_t^s (I_t N_t^i) + \pi_3 I_t,$$
taking aggregate infected consumption $I_t C_t^i$, aggregate infected labor $I_t N_t^i$, and aggregate prevalence $I_t$ as given. In symmetric equilibrium ($c_t^s = C_t^s, n_t^s = N_t^s$), aggregate new infections are:
$$T_t = S_t \tau_t = \pi_1 (S_t C_t^s)(I_t C_t^i) + \pi_2 (S_t N_t^s)(I_t N_t^i) + \pi_3 S_t I_t.$$

Weekly health-state transitions with recovery probability $\pi_r \in (0, 1)$ and (possibly congestion-dependent) mortality probability $\pi_d(I_t) = \pi_{d0} + \kappa I_t^2$ ($\kappa \ge 0$, ERT Section 3.3):
$$\begin{aligned}
S_{t+1} &= S_t - T_t, \\
I_{t+1} &= I_t + T_t - \left(\pi_r + \pi_d(I_t)\right) I_t, \\
R_{t+1} &= R_t + \pi_r I_t, \\
D_{t+1} &= D_t + \pi_d(I_t) I_t.
\end{aligned}$$
Exact mass conservation $S_t + I_t + R_t + D_t = 1$ holds at every $t$.

### 6.3 Bellman Equations & Exact Closed-Form First-Order Conditions

Allowing an optional constant weekly arrival hazard $\delta_v \in [0, 1)$ of a perfect vaccine (transitioning remaining susceptibles to recovered; baseline $\delta_v = 0$):

1. **Recovered Agent ($j = r$):**
   $$U_t^r = \max_{c_t^r, n_t^r} \left\{ u(c_t^r, n_t^r) + \beta U_{t+1}^r \right\} \quad \text{s.t.} \quad (1+\mu_t) c_t^r = A n_t^r + \Gamma_t.$$
   Eliminating $c_t^r$ yields the strictly concave static FOC $\frac{A}{A n_t^r + \Gamma_t} = \theta n_t^r$, with exact unique positive root:
   $$n_t^r = \frac{-\theta \Gamma_t + \sqrt{(\theta \Gamma_t)^2 + 4 \theta A^2}}{2 \theta A}, \qquad c_t^r = \frac{A n_t^r + \Gamma_t}{1 + \mu_t}.$$
   Pre-epidemic / post-epidemic steady state ($\mu = \Gamma = 0$): $n_{ss} = \theta^{-1/2}$, $c_{ss} = A \theta^{-1/2}$, $U_{ss}^r = \frac{u(c_{ss}, n_{ss})}{1 - \beta}$.

2. **Infected Agent ($j = i$):**
   Takes no account of infection externality on susceptibles in decentralized equilibrium. Static FOC gives:
   $$n_t^i = \frac{-\theta \Gamma_t + \sqrt{(\theta \Gamma_t)^2 + 4 \theta (\phi A)^2}}{2 \theta \phi A}, \qquad c_t^i = \frac{\phi A n_t^i + \Gamma_t}{1 + \mu_t}.$$
   Bellman recursion (with death value $0$):
   $$U_t^i = u(c_t^i, n_t^i) + \beta \left[ \left(1 - \pi_r - \pi_d(I_t)\right) U_{t+1}^i + \pi_r U_{t+1}^r \right],$$
   and terminal steady state:
   $$U_H^i = \frac{u(c_{ss}^i, n_{ss}^i) + \beta \pi_r U_H^r}{1 - \beta (1 - \pi_r - \pi_{d0})}.$$

3. **Susceptible Agent ($j = s$):**
   $$U_t^s = \max_{c_t^s, n_t^s} \left\{ u(c_t^s, n_t^s) + \beta \left[ (1 - \tau_t)\Big((1 - \delta_v) U_{t+1}^s + \delta_v U_{t+1}^r\Big) + \tau_t U_{t+1}^i \right] \right\}$$
   subject to $(1+\mu_t) c_t^s = A n_t^s + \Gamma_t$ and $\tau_t = \pi_1 c_t^s I_t C_t^i + \pi_2 n_t^s I_t N_t^i + \pi_3 I_t$ (ERT 2021, Section 3.4, Eq. 14: a vaccine protects uninfected susceptibles, increasing precautionary restraint when $\delta_v > 0$).

   Define the discounted private cost of infection and marginal infection-risk disutility per hour worked:
   $$\Delta_{t+1} \equiv \beta \left[ (1 - \delta_v) U_{t+1}^s + \delta_v U_{t+1}^r - U_{t+1}^i \right], \qquad M_t \equiv \Delta_{t+1} \left( \pi_1 \frac{A}{1 + \mu_t} I_t C_t^i + \pi_2 I_t N_t^i \right).$$
   Substituting $c_t^s(n) = (A n + \Gamma_t)/(1 + \mu_t)$, the exact FOC is:
   $$\frac{A}{A n_t^s + \Gamma_t} - \theta n_t^s - M_t = 0.$$
   Its second derivative is $-A^2/(A n + \Gamma_t)^2 - \theta < 0$ everywhere on $A n + \Gamma_t > 0$, proving **strict concavity and a unique global maximum**. Multiplying by $A n_t^s + \Gamma_t > 0$ produces an exact quadratic equation:
   $$\theta A (n_t^s)^2 + \left(M_t A + \theta \Gamma_t\right) n_t^s + \left(M_t \Gamma_t - A\right) = 0.$$
   Let $B_t = M_t A + \theta \Gamma_t$ and $D_t = B_t^2 - 4 \theta A (M_t \Gamma_t - A) = (M_t A - \theta \Gamma_t)^2 + 4 \theta A^2 > 0$. Using the Citardauq / numerically cancellation-free formula:
   $$n_t^s = \begin{cases}
   \dfrac{-B_t + \sqrt{D_t}}{2 \theta A} & \text{if } B_t \le 0, \\[8pt]
   \dfrac{2(A - M_t \Gamma_t)}{B_t + \sqrt{D_t}} & \text{if } B_t > 0 \text{ and } A > M_t \Gamma_t,
   \end{cases}$$
   clamped at $n_t^s \ge 0$ if $M_t \Gamma_t \ge A$ (corner shutdown when lump-sum transfers allow zero labor while keeping $c_t^s = \Gamma_t / (1 + \mu_t) > 0$). When $\Gamma_t = 0$, this simplifies cleanly to $n_t^s = \frac{2}{M_t + \sqrt{M_t^2 + 4\theta}}$, free of catastrophic cancellation even for large $M_t$.

### 6.4 Equilibrium Solver: Forward–Backward Shooting with Anderson Acceleration

The decentralized equilibrium is a fixed point $z = G(z)$ in $\mathbb{R}^{H}$ (for laissez-faire $\mu_t \equiv 0$, $z = (n_0^s, \dots, n_{H-1}^s)$) or $\mathbb{R}^{2H}$ (with containment $\mu_t \neq 0$, $z = (n_0^s, \dots, n_{H-1}^s, \Gamma_0, \dots, \Gamma_{H-1})$):
1. **Forward Epidemic Pass ($t = 0 \to H-1$):** Compute $(c_t^s, n_t^i, c_t^i, n_t^r, c_t^r)$, implied $\tilde{\Gamma}_t = \mu_t (S_t c_t^s + I_t c_t^i + R_t c_t^r) / (S_t + I_t + R_t)$, $T_t$, and $(S_{t+1}, I_{t+1}, R_{t+1}, D_{t+1})$.
2. **Backward Bellman Pass ($t = H-1 \to 0$):** Start from terminal steady-state values $(U_H^r, U_H^i, U_H^s = U_H^r)$ and compute $(U_t^r, U_t^i, U_t^s)$ and implied optimal $\tilde{n}_t^s$ from the exact closed-form FOC.
3. **Residual & Acceleration:** Define $r(z) = G(z) - z$. We accelerate fixed-point convergence using **Type-II Anderson Acceleration** (memory $m = 6$, damping $\beta_{\text{AA}} \in (0, 1]$, Tikhonov safeguard $10^{-14} I$ on the $m \times m$ least-squares normal system), falling back to damped Picard iteration if an Anderson step increases $\|r\|_\infty$. Convergence requires $\|r\|_\infty < \text{tol}$ (default $10^{-12}$).
4. **Verification Diagnostics:** Compute the independent maximum Euler / FOC / budget / conservation residual across all $t \in \{0, \dots, H-1\}$, aggregate macroeconomic outcomes ($C_t, N_t, Y_t$ and % deviations from steady state), present-value welfare $W_0 = S_0 U_0^s + I_0 U_0^i + R_0 U_0^r$, and consumption-equivalent welfare loss $\lambda_{\text{CE}} = \exp\big((1-\beta)(W_0 - U_{ss}^r)\big) - 1$.

### 6.5 ERT (2021) Baseline Calibration & Transmission Weight Solver

ERT (2021, Table 1) baseline weekly calibration:
- $\beta = 0.96^{1/52} \approx 0.999215364$, $A = 39.835$, $\theta = 1 / 28^2 \approx 1.275510204 \times 10^{-3}$ ($n_{ss} = 28$ hr/wk, $c_{ss} \approx \$1{,}115.38$/wk), $\phi = 0.8$, $\varepsilon = 0.001$.
- Mean illness duration $18$ days $\implies \pi_r + \pi_{d0} = 7/18$, with baseline $\text{CFR} = 0.005$: $\pi_{d0} = 0.005 \times 7/18$, $\pi_r = 0.995 \times 7/18$.
- Given target pre-behavioral SIR transmission shares $(s_c, s_n, s_o)$ summing to $1$ (ERT baseline: $s_c = 1/6$, $s_n = 1/6$, $s_o = 2/3$) and target pre-behavioral basic reproduction number $\mathcal{R}_0^{\text{SIR}}$ (or final herd-immunity share $R_\infty^{\text{SIR}} = 0.60$, where $\mathcal{R}_0^{\text{SIR}}$ solves the discrete SIR system or continuous approximation $-\ln(1 - R_\infty)/R_\infty \approx 1.527$):
  Let $\beta_{\text{tot}} = \mathcal{R}_0^{\text{SIR}} (\pi_r + \pi_{d0})$. Then:
  $$\pi_1 = \frac{s_c \beta_{\text{tot}}}{c_{ss}^s c_{ss}^i}, \qquad \pi_2 = \frac{s_n \beta_{\text{tot}}}{n_{ss}^s n_{ss}^i}, \qquad \pi_3 = s_o \beta_{\text{tot}},$$
  where $n_{ss}^s = n_{ss}^i = 1/\sqrt{\theta}$, $c_{ss}^s = A/\sqrt{\theta}$, $c_{ss}^i = \phi A/\sqrt{\theta}$.

---

## 7. Optimal Age-Targeted Vaccine Allocation (Adjoint ODE & Capped-Simplex PGD)

### 7.1 Problem Formulation

Given initial pre-campaign compartments $(S^0, V^0, \dots)$ across $A$ age groups, per-stratum uptake caps $0 \le u_a \le S_a^0$, and total vaccine supply budget $B \in [0, \sum_a u_a]$, choose the age-targeted dose allocation vector $v \in \mathbb{R}^A$ solving:
$$\min_{v \in \mathcal{C}} J(v), \qquad \mathcal{C} = \left\{ v \in \mathbb{R}^A : 0 \le v_a \le u_a \;\forall a,\;\; \sum_{a=0}^{A-1} v_a \le B \right\},$$
where $v$ shifts the initial condition $S_a(0) = S_a^0 - v_a$, $V_a(0) = V_a^0 + v_a$ (and optionally scales ongoing rollout rates).

Supported objectives $J(v)$:
1. **Minimize Deaths:** $J(v) = \sum_{a=0}^{A-1} D_a(T)$.
2. **Minimize Years of Life Lost (YLL):** $J(v) = \sum_{a=0}^{A-1} e_a D_a(T)$, with remaining life expectancy $e_a > 0$ per stratum (anchored to CDC NCHS USALEEP / US life tables).
3. **Minimize Total Infections:** $J(v) = \sum_{a=0}^{A-1} (N_a - S_a(T) - V_a(T))$.
4. **Minimize Post-Vaccination $R_{\text{eff}}$:** $J(v) = \rho\big(K_S(S^0 - v, V^0 + v)\big)$ (Section 4.3 analytical gradient).
5. **Minimize Monetized Economic Loss:** $J(v) = \sum_{a=0}^{A-1} \left[\text{VSL}_a D_a(T) + \text{cost}_a^{\text{inf}} (N_a - S_a(T) - V_a(T))\right]$.

### 7.2 Exact Continuous Adjoint Gradient for ODE Objectives

For any differentiable terminal objective $\Phi(y(T))$ of the $8A$-dimensional SEIR-V ODE $\dot{y} = f(t, y)$, $y(0) = y_0(v)$, the costate $\psi(t) \in \mathbb{R}^{8A}$ solves the linear backward terminal-value ODE on $t \in [T, 0]$:
$$\dot{\psi}(t) = -\left(\frac{\partial f}{\partial y}(t, y(t))\right)^T \psi(t), \qquad \psi(T) = \nabla_y \Phi(y(T)).$$

Exploiting the sparse structure of the SEIR-V system, define $g_a(t) \equiv (\psi_{E_a} - \psi_{S_a}) S_a + (1-\text{ve}_S)(\psi_{E_a^V} - \psi_{V_a}) V_a$ and $M_{c,a} = q u_c C_{c,a} / \tilde{N}_a$. Under fixed-population contact scaling, the exact adjoint RHS requires only one $A \times A$ transpose matrix-vector product ($O(A^2)$):
$$\begin{aligned}
\dot{\psi}_{S_a} &= \lambda_a (\psi_{S_a} - \psi_{E_a}) + \phi_a (\psi_{S_a} - \psi_{V_a}), \\
\dot{\psi}_{V_a} &= (1 - \text{ve}_S)\lambda_a (\psi_{V_a} - \psi_{E_a^V}) + \omega_V (\psi_{V_a} - \psi_{S_a}), \\
\dot{\psi}_{E_a} &= \sigma_a (\psi_{E_a} - \psi_{I_a}), \\
\dot{\psi}_{E_a^V} &= \sigma_a (\psi_{E_a^V} - \psi_{I_a^V}), \\
\dot{\psi}_{I_a} &= \gamma_a \left[\psi_{I_a} - (1 - \text{ifr}_a)\psi_{R_a} - \text{ifr}_a \psi_{D_a}\right] - \sum_{c=0}^{A-1} M_{c,a} g_c, \\
\dot{\psi}_{I_a^V} &= \gamma_a \left[\psi_{I_a^V} - (1 - \text{ifr}_a^V)\psi_{R_a} - \text{ifr}_a^V \psi_{D_a}\right] - (1 - \text{ve}_I) \sum_{c=0}^{A-1} M_{c,a} g_c, \\
\dot{\psi}_{R_a} &= \omega_R (\psi_{R_a} - \psi_{S_a}), \\
\dot{\psi}_{D_a} &= 0.
\end{aligned}$$
(Under `LivingPopulation` scaling $\tilde{N}_a(t) = N_a - D_a(t)$, $\dot{\psi}_{D_a}$ includes the exact quotient-rule term $-\frac{I_a + (1-\text{ve}_I)I_a^V}{\tilde{N}_a^2}\sum_c q u_c C_{c,a} g_c$.)

Forward states $y(t)$ at arbitrary backward RK45 stages are evaluated directly via the Shampine quartic dense-output interpolant from the forward pass. The exact gradient across all $A$ strata is then obtained in a single backward integration:
$$\frac{\partial J}{\partial v_a} = \psi_{V_a}(0) - \psi_{S_a}(0), \qquad a = 0, \dots, A - 1.$$

### 7.3 Exact $O(A \log A)$ Capped-Simplex Euclidean Projection & Projected Gradient Descent

At each optimization step, Euclidean projection onto $\mathcal{C}$ solves:
$$\Pi_{\mathcal{C}}(y) = \arg\min_{x \in \mathcal{C}} \frac{1}{2} \|x - y\|_2^2.$$
By KKT optimality with Lagrange multiplier $\nu \ge 0$ on $\sum_a x_a \le B$:
$$x_a(\nu) = \min\!\left(u_a,\; \max(0,\; y_a - \nu)\right).$$
1. If $\sum_a x_a(0) \le B$, return $x(0)$ ($\nu^* = 0$).
2. Otherwise, sort the $2A$ piecewise-linear breakpoints $\{y_a, y_a - u_a\}_{a=0}^{A-1}$ in descending order and locate the unique interval $[\nu_{k+1}, \nu_k]$ where $g(\nu_k) \le B \le g(\nu_{k+1})$ ($g(\nu) = \sum_a x_a(\nu)$). On this interval, the active free count $m_{\text{free}} = |\{a : 0 < y_a - \nu < u_a\}| > 0$ is constant, yielding the exact multiplier in closed form:
   $$\nu^* = \nu_k - \frac{B - g(\nu_k)}{m_{\text{free}}}.$$

**Projected Gradient Descent (Spectral / Barzilai–Borwein PGD with Armijo Line Search):**
- Multi-start initialization from `Uniform`, `OldestFirst`, and `HighestContactFirst` policies (guards against non-convex local minima in nonlinear SEIR-V dynamics).
- Spectral step size $\alpha_k^{\text{BB}} = \frac{\Delta v^T \Delta v}{\Delta v^T \Delta g}$ (clamped to $[\alpha_{\min}, \alpha_{\max}]$) with projected Armijo backtracking:
  $$J\big(\Pi_{\mathcal{C}}(v^{(k)} - \alpha \nabla J(v^{(k)}))\big) \le J(v^{(k)}) + c_1 \nabla J(v^{(k)})^T \big(v_{\text{trial}} - v^{(k)}\big), \qquad c_1 = 10^{-4}.$$
- **KKT Stationarity Stopping Criterion:**
  $$r_{\text{KKT}}(v) = \left\| \Pi_{\mathcal{C}}\!\left(v - \nabla J(v)\right) - v \right\|_\infty < \text{tol}_{\text{KKT}}.$$

---

## 8. Special Functions, Linear Algebra & Parallel Monte Carlo Engine

### 8.1 Special Functions (`special.rs`)

1. **Log-Gamma $\ln \Gamma(x)$ ($x > 0$):** Lanczos approximation with $g = 7$ and 9 double-precision Spouge/Godfrey coefficients (plus Euler reflection formula for $x < 0.5$):
   $$\Gamma(z + 1) = \sqrt{2\pi}\left(z + g + \frac{1}{2}\right)^{z + 1/2} e^{-(z + g + 1/2)} \left(c_0 + \sum_{k=1}^{8} \frac{c_k}{z + k}\right),$$
   accurate to $< 2 \times 10^{-15}$ relative error across $(0, \infty)$.
2. **Regularized Incomplete Gamma $P(a, x)$ and $Q(a, x) = 1 - P(a, x)$ ($a > 0, x \ge 0$):**
   - For $x < a + 1$: series expansion $P(a, x) = e^{-x + a \ln x - \ln \Gamma(a)} \sum_{k=0}^\infty \frac{x^k}{a(a+1)\cdots(a+k)}$.
   - For $x \ge a + 1$: modified Lentz continued fraction for $Q(a, x)$ (Press et al., *Numerical Recipes*, §6.2), with underflow safeguard $\text{fpmin} = 10^{-300}$, achieving $< 10^{-14}$ accuracy across all $(a, x)$.
3. **Exact Inverse Gamma CDF $F_\Gamma^{-1}(p; a, \text{rate} = b)$:**
   - Solves $P(a, z) = p$ for $z = b x$, then returns $x = z / b$.
   - Initial approximation: Wilson–Hilferty cube-root approximation $z_0 = a \left(1 - \frac{1}{9a} + \Phi^{-1}(p)\sqrt{\frac{1}{9a}}\right)^3$ for $a > 1$ (with small-$a$ power-law initialization $z_0 = (p \, \Gamma(a+1))^{1/a}$ when $a \le 1$ or extreme left tail).
   - Refinement: safeguarded **Halley's third-order method** maintaining a strict bracket $[z_{\text{lo}}, z_{\text{hi}}]$ (falling back to bisection if a Halley step leaves the bracket), converging to $|P(a, z) - p| \le 10^{-14}$ and $|\Delta z| \le 10^{-14} z$ in typically 3–5 iterations.
4. **Standard Normal CDF $\Phi(x)$ and Inverse CDF $\Phi^{-1}(p)$:**
   - $\Phi(x) = \frac{1}{2}\operatorname{erfc}(-x/\sqrt{2})$ via rational Chebyshev approximation (Cody, 1969) to full `f64` precision.
   - $\Phi^{-1}(p)$ via Acklam's minimax rational approximation followed by 1 Halley polishing step to $< 10^{-15}$ relative accuracy.

### 8.2 Dense Linear Algebra & Exact Non-Symmetric Eigensolver (`linalg.rs`)

- **LU Decomposition with Partial Pivoting:** $P A = L U$, $O(n^3/3)$ flops, detecting singular pivots $|U_{k,k}| \le \varepsilon_{\text{mach}} \|A\|_\infty$.
- **Householder Reduction to Upper Hessenberg Form:** Orthogonal similarity $H = Q^T A Q$ in $\frac{10}{3} n^3$ flops (using stable Householder sign choice to prevent cancellation).
- **Francis Implicit Double-Shift QR Algorithm:** Iteratively applies bulge-chasing $3 \times 3$ Householder reflectors on active unreduced subblocks with Wilkinson double shifts (eigenvalues of trailing $2 \times 2$ block), exceptional ad-hoc shifts every 10 non-convergent sweeps to break periodic cycles, and exact $2 \times 2$ quadratic formula for real/complex-conjugate eigenvalue pairs. Converges to $\|H_{k,k-1}\| \le \varepsilon_{\text{mach}}(|H_{k-1,k-1}| + |H_{k,k}|)$ in $O(n^3)$ total flops, matching LAPACK `dgeev` to $< 10^{-13}$.

### 8.3 Deterministic Parallel PRNG (`rng.rs`)

- **Seeding:** `SplitMix64` expands any 64-bit `(seed, stream_id)` into four independent 64-bit state words.
- **Generator:** `Xoshiro256PlusPlus` (Blackman & Vigna, 2021), period $2^{256} - 1$, passing BigCrush, with exact $2^{128}$-step `jump()` polynomial.
- **Exact Variates:** 53-bit uniform $[0, 1)$, Marsaglia polar normal, Marsaglia–Tsang (2000) Gamma ($\alpha \ge 1$) with Ahrens–Dieter boost ($0 < \alpha < 1$), Knuth/Atkinson Poisson, inverse-CDF truncated normal (exact without rejection slowdown in tails).

---

## 9. Empirical Data Provenance & Calibration Interfaces

Public empirical datasets in `$REAL_DATA_DIR` verified during workspace scaffolding (never committed to git if $> 500\text{ KB}$; sliced/documented in `docs/DATA_PROVENANCE.md` in Stage 3):

1. **CDC PLACES / ACS 2017–2021 Census Tract SDOH (`cdc_places_acs_real.csv`, 20,000 data rows):** Provides empirical US census-tract total population, 65+ age share (`AGE65`), household crowding (`CROWD`), and unemployment (`UNEMP`) for demographic/vulnerability anchoring.
2. **CDC NCHS USALEEP 2010–2015 Life Expectancy (`cdc_usaleep_real.csv`, 20,000 data rows):** Provides empirical census-tract life expectancy at birth (`le_birth_yr`, `se_le_birth_yr`) to anchor YLL weighting in optimal age-targeted vaccine allocation.
3. **US Census 16-Age-Group Demographics & POLYMOD Contact Structure:** Standardized 16 five-year age brackets (`0-4` through `75+`), Mossong et al. (2008) POLYMOD contact matrix, and CDC/VAERS-anchored age-stratified IFR and incidence profiles (loaded cleanly via `io.rs` with strict schema validation when `$REAL_DATA_DIR/us_age_pop_epidemic.csv` or derived real slices are supplied).

---

## 10. Algorithmic Complexity Summary

| Component | State / Problem Size | Time Complexity | Memory Complexity |
| :--- | :--- | :--- | :--- |
| RK45 Single Step (FSAL) | State dim $d$ | $6 \cdot T_{\text{RHS}}(d) + O(d)$ | $O(d)$ (plus $O(4d)$ per dense segment) |
| Age-Stratified SEIR-V RHS | $A$ age groups ($d = 8A$) | $O(A^2)$ | $O(A^2)$ |
| SEIR-V Ensemble ($M$ draws, $P$ cores) | $M = 5{,}000, T = 365, A = 16$ | $O\big(\frac{M}{P} N_{\text{steps}} A^2\big)$ | $O(M T_{\text{eval}})$ |
| NGM $K_L = F V^{-1}$ & Francis QR | $m \times m$ ($m = A$ or $4A$) | $O(m^3)$ | $O(m^2)$ |
| EpiEstim $R_t$ (Fixed SI) | $T$ days, SI length $S$ | $O(T S + T \cdot N_{\text{Halley}})$ | $O(T + S)$ |
| EpiEstim $R_t$ (Uncertain SI) | $T$ days, $M_{\text{si}}$ draws | $O(M_{\text{si}} T S + T M_{\text{si}} \log(1/\varepsilon))$ | $O(T + M_{\text{si}} S)$ |
| ERT Epi-Macro Equilibrium | Horizon $H$ weeks, $K_{\text{it}}$ iters | $O(K_{\text{it}} (H m_{\text{AA}} + m_{\text{AA}}^3))$ | $O(H m_{\text{AA}})$ |
| Capped-Simplex Projection | $A$ age strata | $O(A \log A)$ | $O(A)$ |
| Adjoint Vaccine Optimization | $K_{\text{PGD}}$ iters, $A$ strata | $O(K_{\text{PGD}} N_{\text{steps}} A^2)$ | $O(N_{\text{steps}} A)$ |

---

## 11. References

1. **Cori, A., Ferguson, N. M., Fraser, C., & Cauchemez, S. (2013).** "A New Framework and Software to Estimate Time-Varying Reproduction Numbers During Epidemics." *American Journal of Epidemiology*, 178(9), 1505–1512. https://doi.org/10.1093/aje/kwt133
2. **Eichenbaum, M. S., Rebelo, S., & Trabandt, M. (2021).** "The Macroeconomics of Epidemics." *The Review of Financial Studies*, 34(11), 5149–5187. https://doi.org/10.1093/rfs/hhab040
3. **Diekmann, O., Heesterbeek, J. A. P., & Roberts, M. G. (2010).** "The construction of next-generation matrices for compartmental epidemic models." *Journal of the Royal Society Interface*, 7(47), 873–885. https://doi.org/10.1098/rsif.2009.0386
4. **van den Driessche, P., & Watmough, J. (2002).** "Reproduction numbers and sub-threshold endemic equilibria for compartmental models of disease transmission." *Mathematical Biosciences*, 180(1–2), 29–48.
5. **Dormand, J. R., & Prince, P. J. (1980).** "A family of embedded Runge–Kutta formulae." *Journal of Computational and Applied Mathematics*, 6(1), 19–26.
6. **Shampine, L. F. (1986).** "Some Practical Runge–Kutta Formulas." *Mathematics of Computation*, 46(173), 135–150.
7. **Hairer, E., Nørsett, S. P., & Wanner, G. (1993).** *Solving Ordinary Differential Equations I: Nonstiff Problems* (2nd rev. ed.). Springer-Verlag, Berlin.
8. **Mossong, J., Hens, N., Jit, M., Beutels, P., Auranen, K., Mikolajczyk, R., ... & Edmunds, W. J. (2008).** "Social Contacts and Mixing Patterns Relevant to the Spread of Infectious Diseases." *PLoS Medicine*, 5(3), e74.
9. **Bubar, K. M., Reinholt, K., Kissler, S. M., Lipsitch, M., Cobey, S., Grad, Y. H., & Larremore, D. B. (2021).** "Model-informed COVID-19 vaccine prioritization strategies by age and serostatus." *Science*, 371(6532), 916–921.
10. **Arregui, S., Aleta, A., Sanz, J., & Moreno, Y. (2018).** "Projecting social contact matrices to different demographic structures." *PLoS Computational Biology*, 14(12), e1006638.
11. **Caswell, H. (2001).** *Matrix Population Models: Construction, Analysis, and Interpretation* (2nd ed.). Sinauer Associates.
12. **Walker, H. F., & Ni, P. (2011).** "Anderson Acceleration for Fixed-Point Iterations." *SIAM Journal on Numerical Analysis*, 49(4), 1715–1735.
13. **Marsaglia, G., & Tsang, W. W. (2000).** "A Simple Method for Generating Gamma Variables." *ACM Transactions on Mathematical Software*, 26(3), 363–372.
14. **Blackman, D., & Vigna, S. (2021).** "Scrambled Linear Pseudorandom Number Generators." *ACM Transactions on Mathematical Software*, 47(4), Article 36.

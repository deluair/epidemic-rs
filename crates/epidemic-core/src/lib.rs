//! Pure-Rust epidemiological-economic modeling library.
//!
//! `epidemic-core` implements high-precision numerical methods for infectious disease
//! dynamics and macroeconomic-epidemiological equilibrium using strictly Rust's standard
//! library (`std`) with zero external dependencies and strict IEEE-754 `f64` arithmetic:
//!
//! - [`ode`]: Adaptive Dormand-Prince RK45 solver with FSAL and Shampine quartic dense output.
//! - [`compartmental`]: SIR, SEIR, and 16-age-group POLYMOD contact-matrix SEIR-V models
//!   with multi-core (`std::thread::scope`) parameter-uncertainty ensembles.
//! - [`ngm`]: Exact Next-Generation Matrix (NGM) basic and effective reproduction numbers
//!   ($\mathcal{R}_0$, $R_{\mathrm{eff}}$), spectral radius, Perron eigenvectors, and Caswell
//!   sensitivities (Diekmann, Heesterbeek & Roberts, 2010).
//! - [`epiestim`]: Cori et al. (2013) exact Bayesian Gamma posterior instantaneous
//!   reproduction number $R_t$ with credible intervals and uncertain serial interval mixtures.
//! - [`ert_macro`]: Eichenbaum, Rebelo & Trabandt (2021) Epi-Macro decentralized behavioral
//!   equilibrium and containment policy analysis.
//! - [`vaccine_opt`]: Optimal age-targeted vaccine allocation via continuous adjoint ODE
//!   gradients, NGM spectral gradients, and exact $O(A \log A)$ capped-simplex projected
//!   gradient descent.
//! - [`linalg`], [`special`], [`rng`], [`io`]: Zero-dependency linear algebra (LU, Householder
//!   Hessenberg, Francis double-shift QR), special functions (Lanczos log-gamma, incomplete
//!   gamma, exact inverse Gamma CDF), deterministic parallel PRNGs, and CSV/JSON utilities.

#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod compartmental;
pub mod epiestim;
pub mod error;
pub mod ert_macro;
pub mod io;
pub mod linalg;
pub mod ngm;
pub mod ode;
pub mod rng;
pub mod special;
pub mod vaccine_opt;

pub use error::{EpidemicError, Result};

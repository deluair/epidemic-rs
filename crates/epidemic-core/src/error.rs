//! Error types and `Result` alias for `epidemic-core`.
//!
//! Every fallible routine in `epidemic-core` returns [`Result<T>`] without panicking
//! (`unwrap`/`expect` are forbidden in library code).

use std::fmt;

/// Convenience result alias using [`EpidemicError`].
pub type Result<T> = std::result::Result<T, EpidemicError>;

/// Structured error enumeration for all epidemiological, numerical, and I/O failures.
#[derive(Debug, Clone, PartialEq)]
pub enum EpidemicError {
    /// A numeric parameter violated its mathematical domain (e.g., negative rate or probability outside `[0, 1]`).
    InvalidParameter {
        /// Parameter identifier.
        name: &'static str,
        /// Observed invalid value.
        value: f64,
        /// Human-readable domain requirement.
        reason: &'static str,
    },
    /// Two vectors, matrices, or state arrays had incompatible dimensions.
    DimensionMismatch {
        /// Expected shape or length description.
        expected: String,
        /// Observed shape or length description.
        actual: String,
    },
    /// A `NaN` or infinite IEEE-754 value was encountered during validation or iteration.
    NonFiniteValue {
        /// Operation or variable context where the non-finite value appeared.
        context: &'static str,
    },
    /// Total compartmental population mass drifted beyond tolerance.
    NonConservation {
        /// Maximum relative mass drift observed across strata and time points.
        max_drift: f64,
        /// Configured acceptable tolerance.
        tolerance: f64,
    },
    /// A linear system or matrix inversion encountered a singular or numerically rank-deficient matrix.
    SingularMatrix {
        /// Context of the failed factorization or solve.
        context: &'static str,
    },
    /// An iterative root-finder, eigensolver, equilibrium solver, or optimizer did not converge.
    ConvergenceFailure {
        /// Name of the iterative algorithm.
        algorithm: &'static str,
        /// Number of iterations executed before aborting.
        iterations: usize,
        /// Final achieved residual norm.
        residual: f64,
    },
    /// Adaptive ODE step size shrank below machine resolution before reaching the terminal time.
    StepSizeUnderflow {
        /// Current integration time when underflow occurred.
        t: f64,
        /// Attempted step size.
        h: f64,
    },
    /// Adaptive ODE solver exceeded its configured maximum step budget.
    MaxStepsExceeded {
        /// Configured step cap.
        max_steps: usize,
        /// Last reached integration time.
        t: f64,
    },
    /// Provided integration span or evaluation time grid was invalid or unordered.
    InvalidTimeSpan {
        /// Start time.
        t0: f64,
        /// End time.
        t1: f64,
    },
    /// A probability mass function or statistical distribution violated normalization or support constraints.
    InvalidDistribution {
        /// Name of the distribution or kernel.
        context: &'static str,
        /// Reason validation failed.
        reason: &'static str,
    },
    /// Vaccine allocation budget or box constraints were infeasible.
    InvalidBudget {
        /// Requested total dose budget.
        budget: f64,
        /// Maximum feasible allocation sum given upper bounds.
        max_feasible: f64,
    },
    /// Underlying filesystem or stream I/O failure.
    IoError {
        /// Stringified I/O error message.
        message: String,
    },
    /// CSV or configuration text parsing failure.
    ParseError {
        /// 1-indexed line number in the input source.
        line: usize,
        /// Description of the syntax or conversion error.
        message: String,
    },
    /// Scaffold placeholder returned by Stage 1 APIs prior to Stage 2 kernel implementation.
    NotImplemented {
        /// Fully qualified feature or function identifier.
        feature: &'static str,
    },
}

impl fmt::Display for EpidemicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter {
                name,
                value,
                reason,
            } => write!(f, "invalid parameter `{name}` = {value}: {reason}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::NonFiniteValue { context } => {
                write!(f, "non-finite floating-point value in {context}")
            }
            Self::NonConservation {
                max_drift,
                tolerance,
            } => write!(
                f,
                "compartmental mass non-conservation: max drift {max_drift:.3e} > tolerance {tolerance:.3e}"
            ),
            Self::SingularMatrix { context } => {
                write!(f, "singular or near-singular matrix in {context}")
            }
            Self::ConvergenceFailure {
                algorithm,
                iterations,
                residual,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iterations (residual = {residual:.3e})"
            ),
            Self::StepSizeUnderflow { t, h } => {
                write!(f, "ODE step size underflow at t = {t:.6e} (h = {h:.3e})")
            }
            Self::MaxStepsExceeded { max_steps, t } => {
                write!(f, "ODE exceeded maximum {max_steps} steps at t = {t:.6e}")
            }
            Self::InvalidTimeSpan { t0, t1 } => {
                write!(f, "invalid time span [{t0}, {t1}]")
            }
            Self::InvalidDistribution { context, reason } => {
                write!(f, "invalid distribution in {context}: {reason}")
            }
            Self::InvalidBudget {
                budget,
                max_feasible,
            } => write!(
                f,
                "invalid vaccine budget {budget}: maximum feasible supply is {max_feasible}"
            ),
            Self::IoError { message } => write!(f, "I/O error: {message}"),
            Self::ParseError { line, message } => {
                write!(f, "parse error at line {line}: {message}")
            }
            Self::NotImplemented { feature } => {
                write!(f, "not yet implemented: {feature}")
            }
        }
    }
}

impl std::error::Error for EpidemicError {}

impl From<std::io::Error> for EpidemicError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError {
            message: err.to_string(),
        }
    }
}

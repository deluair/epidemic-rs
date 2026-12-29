//! Zero-dependency dense linear algebra, non-symmetric eigensolver, and stable reductions.
//!
//! Provides:
//! - Contiguous row-major [`Matrix`] arithmetic (`matmul`, `matvec`, `transpose`, norms).
//! - LU decomposition with partial pivoting ([`LuDecomposition`]).
//! - Cholesky decomposition ([`CholeskyDecomposition`]) and Householder QR least-squares
//!   ([`solve_least_squares`]).
//! - Exact real non-symmetric eigensolver via diagonal balancing, Householder Hessenberg
//!   reduction, and Francis implicit double-shift QR ([`real_eigenvalues`]), returning
//!   [`Complex64`] pairs.
//! - Shifted inverse iteration for dominant eigenvectors ([`dominant_eigenvector`]).
//! - Numerically stable reductions: Neumaier compensated summation ([`neumaier_sum`]),
//!   [`log_sum_exp`], [`WelfordStats`], and Hyndman-Fan Type 7 [`quantile_sorted`].

use crate::error::{EpidemicError, Result};

/// Double-precision complex number for non-symmetric eigenvalue spectra.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex64 {
    /// Constructs a new complex number `re + i * im`.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Constructs a purely real complex number.
    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Overflow-safe Euclidean modulus $\sqrt{\mathrm{re}^2 + \mathrm{im}^2}$.
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Complex conjugate `re - i * im`.
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Complex addition.
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    /// Complex subtraction.
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }

    /// Complex multiplication.
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

impl std::ops::Add for Complex64 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::add(self, rhs)
    }
}

impl std::ops::Sub for Complex64 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::sub(self, rhs)
    }
}

impl std::ops::Mul for Complex64 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::mul(self, rhs)
    }
}

/// Contiguous row-major dense `f64` matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a `rows x cols` zero-initialized matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Creates a diagonal matrix from a slice of diagonal entries.
    pub fn diag(entries: &[f64]) -> Result<Self> {
        if entries.iter().any(|x| !x.is_finite()) {
            return Err(EpidemicError::NonFiniteValue {
                context: "Matrix::diag",
            });
        }
        let n = entries.len();
        let mut m = Self::zeros(n, n);
        for (i, &val) in entries.iter().enumerate() {
            m.data[i * n + i] = val;
        }
        Ok(m)
    }

    /// Constructs a matrix from row-major `data`, validating length and finiteness.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows.saturating_mul(cols);
        if data.len() != expected {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("{rows}x{cols} ({expected} entries)"),
                actual: format!("{} entries", data.len()),
            });
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err(EpidemicError::NonFiniteValue {
                context: "Matrix::from_vec",
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Constructs a matrix by evaluating `f(row, col)` for each entry.
    pub fn from_fn<F>(rows: usize, cols: usize, mut f: F) -> Result<Self>
    where
        F: FnMut(usize, usize) -> f64,
    {
        let mut data = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                let v = f(i, j);
                if !v.is_finite() {
                    return Err(EpidemicError::NonFiniteValue {
                        context: "Matrix::from_fn",
                    });
                }
                data.push(v);
            }
        }
        Ok(Self { rows, cols, data })
    }

    /// Returns `(rows, cols)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Returns the number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Returns `true` if `rows == cols`.
    pub fn is_square(&self) -> bool {
        self.rows == self.cols
    }

    /// Returns the underlying row-major slice.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns a checked copy of entry `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("index within ({}, {})", self.rows, self.cols),
                actual: format!("({row}, {col})"),
            });
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Sets entry `(row, col)` after bounds and finiteness checks.
    pub fn set(&mut self, row: usize, col: usize, val: f64) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("index within ({}, {})", self.rows, self.cols),
                actual: format!("({row}, {col})"),
            });
        }
        if !val.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "Matrix::set",
            });
        }
        self.data[row * self.cols + col] = val;
        Ok(())
    }

    /// Returns the transpose $A^T$.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        out
    }

    /// Matrix-matrix multiplication $C = A B$ using 4x-unrolled inner AXPY kernels.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("rhs.rows == {}", self.cols),
                actual: format!("rhs.rows == {}", rhs.rows),
            });
        }
        let m = self.rows;
        let p = self.cols;
        let n = rhs.cols;
        let mut out = vec![0.0_f64; m * n];
        for i in 0..m {
            let a_row = &self.data[i * p..(i + 1) * p];
            let c_row = &mut out[i * n..(i + 1) * n];
            for (k, &a_ik) in a_row.iter().enumerate() {
                if a_ik == 0.0 {
                    continue;
                }
                let b_row = &rhs.data[k * n..(k + 1) * n];
                axpy_unrolled(a_ik, b_row, c_row);
            }
        }
        if out.iter().any(|x| !x.is_finite()) {
            return Err(EpidemicError::NonFiniteValue {
                context: "Matrix::matmul",
            });
        }
        Ok(Self {
            rows: m,
            cols: n,
            data: out,
        })
    }

    /// Matrix-vector product $y = A x$ written into preallocated `y` without heap allocation.
    pub fn matvec_into(&self, x: &[f64], y: &mut [f64]) -> Result<()> {
        if self.cols != x.len() {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("x len == {}", self.cols),
                actual: format!("len == {}", x.len()),
            });
        }
        if self.rows != y.len() {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("y len == {}", self.rows),
                actual: format!("len == {}", y.len()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(EpidemicError::NonFiniteValue {
                context: "Matrix::matvec input",
            });
        }
        for (i, y_slot) in y.iter_mut().enumerate().take(self.rows) {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for (&rij, &xj) in row.iter().zip(x.iter()) {
                let prod = rij * xj;
                let t = sum + prod;
                if sum.abs() >= prod.abs() {
                    comp += (sum - t) + prod;
                } else {
                    comp += (prod - t) + sum;
                }
                sum = t;
            }
            let val = sum + comp;
            if !val.is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "Matrix::matvec output",
                });
            }
            *y_slot = val;
        }
        Ok(())
    }

    /// Matrix-vector product $y = A x$.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut y = vec![0.0_f64; self.rows];
        self.matvec_into(x, &mut y)?;
        Ok(y)
    }

    /// Computes the infinity norm $\max_i \sum_j |A_{i,j}|$ using 4x-unrolled row reductions.
    pub fn inf_norm(&self) -> f64 {
        let mut max_row = 0.0_f64;
        for i in 0..self.rows {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            let (chunks, rem) = row.as_chunks::<4>();
            let mut a0 = 0.0_f64;
            let mut a1 = 0.0_f64;
            let mut a2 = 0.0_f64;
            let mut a3 = 0.0_f64;
            for c in chunks {
                a0 += c[0].abs();
                a1 += c[1].abs();
                a2 += c[2].abs();
                a3 += c[3].abs();
            }
            let mut s = (a0 + a1) + (a2 + a3);
            for &v in rem {
                s += v.abs();
            }
            if s > max_row {
                max_row = s;
            }
        }
        max_row
    }

    /// Computes the overflow-safe Frobenius norm $\sqrt{\sum_{i,j} A_{i,j}^2}$.
    pub fn frobenius_norm(&self) -> f64 {
        let max_abs = self.data.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_abs == 0.0 {
            return 0.0;
        }
        if !max_abs.is_finite() {
            return max_abs;
        }
        if max_abs < 1e150 && max_abs > 1e-150 {
            sum_sq_unrolled(&self.data).sqrt()
        } else {
            let inv = 1.0 / max_abs;
            let scaled_sq: f64 = self.data.iter().map(|&v| (v * inv) * (v * inv)).sum();
            max_abs * scaled_sq.sqrt()
        }
    }
}

/// LU factorization with partial pivoting ($P A = L U$).
#[derive(Debug, Clone)]
pub struct LuDecomposition {
    n: usize,
    lu: Vec<f64>,
    pivots: Vec<usize>,
    parity: f64,
}

impl LuDecomposition {
    /// Factorizes a square matrix $A$ using partial pivoting.
    pub fn factorize(a: &Matrix) -> Result<Self> {
        if !a.is_square() || a.rows() == 0 {
            return Err(EpidemicError::DimensionMismatch {
                expected: "non-empty square matrix".to_string(),
                actual: format!("{}x{}", a.rows(), a.cols()),
            });
        }
        let n = a.rows();
        let norm_inf = a.inf_norm();
        if norm_inf == 0.0 {
            return Err(EpidemicError::SingularMatrix {
                context: "LuDecomposition::factorize (zero matrix)",
            });
        }
        let pivot_tol = f64::EPSILON * (n as f64) * norm_inf;

        let mut lu = a.as_slice().to_vec();
        let mut pivots: Vec<usize> = (0..n).collect();
        let mut parity = 1.0_f64;

        for k in 0..n {
            // Find pivot row with largest absolute entry in column k.
            let mut pivot_row = k;
            let mut max_abs = lu[k * n + k].abs();
            for i in (k + 1)..n {
                let v = lu[i * n + k].abs();
                if v > max_abs {
                    max_abs = v;
                    pivot_row = i;
                }
            }
            if !max_abs.is_finite() || max_abs <= pivot_tol {
                return Err(EpidemicError::SingularMatrix {
                    context: "LuDecomposition::factorize",
                });
            }
            if pivot_row != k {
                pivots.swap(k, pivot_row);
                parity = -parity;
                let (top, bot) = lu.split_at_mut(pivot_row * n);
                top[k * n..(k + 1) * n].swap_with_slice(&mut bot[..n]);
            }

            let diag = lu[k * n + k];
            let (head, tail) = lu.split_at_mut((k + 1) * n);
            let pivot_tail = &head[k * n + (k + 1)..(k + 1) * n];
            for row_i in tail.chunks_exact_mut(n) {
                let factor = row_i[k] / diag;
                row_i[k] = factor;
                if factor != 0.0 {
                    axpy_unrolled(-factor, pivot_tail, &mut row_i[(k + 1)..n]);
                }
            }
        }

        Ok(Self {
            n,
            lu,
            pivots,
            parity,
        })
    }

    /// Matrix dimension `n`.
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Solves $A x = b$ into preallocated slice `x` without heap allocation.
    pub fn solve_into(&self, b: &[f64], x: &mut [f64]) -> Result<()> {
        if b.len() != self.n || x.len() != self.n {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("len == {}", self.n),
                actual: format!("b={}, x={}", b.len(), x.len()),
            });
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(EpidemicError::NonFiniteValue {
                context: "LuDecomposition::solve input",
            });
        }
        let n = self.n;
        for i in 0..n {
            x[i] = b[self.pivots[i]];
        }
        // Forward substitution: L y = P b (unit lower triangular).
        for i in 1..n {
            let row = &self.lu[i * n..i * n + i];
            x[i] -= dot_unrolled(row, &x[..i]);
        }
        // Backward substitution: U x = y.
        for i in (0..n).rev() {
            let row = &self.lu[i * n..(i + 1) * n];
            let sum = x[i] - dot_unrolled(&row[(i + 1)..n], &x[(i + 1)..n]);
            let val = sum / row[i];
            if !val.is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "LuDecomposition::solve",
                });
            }
            x[i] = val;
        }
        Ok(())
    }

    /// Solves $A x = b$ for a single right-hand side vector `b`.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let mut x = vec![0.0_f64; self.n];
        self.solve_into(b, &mut x)?;
        Ok(x)
    }

    /// Solves $A^T x = b$ into `x` using caller-provided workspace `work` (length `n`) without allocation.
    pub fn solve_transpose_into(&self, b: &[f64], x: &mut [f64], work: &mut [f64]) -> Result<()> {
        if b.len() != self.n || x.len() != self.n || work.len() != self.n {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("len == {}", self.n),
                actual: format!("b={}, x={}, work={}", b.len(), x.len(), work.len()),
            });
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(EpidemicError::NonFiniteValue {
                context: "LuDecomposition::solve_transpose input",
            });
        }
        let n = self.n;
        work.copy_from_slice(b);
        // 1. Solve U^T y = b (forward substitution via row-wise AXPY).
        for k in 0..n {
            let yk = work[k] / self.lu[k * n + k];
            work[k] = yk;
            if yk != 0.0 && k + 1 < n {
                axpy_unrolled(
                    -yk,
                    &self.lu[k * n + (k + 1)..(k + 1) * n],
                    &mut work[(k + 1)..n],
                );
            }
        }
        // 2. Solve L^T z = y (backward substitution, unit diagonal).
        for k in (1..n).rev() {
            let zk = work[k];
            if zk != 0.0 {
                axpy_unrolled(-zk, &self.lu[k * n..k * n + k], &mut work[..k]);
            }
        }
        // 3. Unpermute P x = z => x[pivots[i]] = z[i].
        for i in 0..n {
            if !work[i].is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "LuDecomposition::solve_transpose",
                });
            }
            x[self.pivots[i]] = work[i];
        }
        Ok(())
    }

    /// Solves $A^T x = b$ using the existing LU factors ($U^T L^T P x = b$).
    pub fn solve_transpose(&self, b: &[f64]) -> Result<Vec<f64>> {
        let mut x = vec![0.0_f64; self.n];
        let mut work = vec![0.0_f64; self.n];
        self.solve_transpose_into(b, &mut x, &mut work)?;
        Ok(x)
    }

    /// Computes $A^{-1}$ by solving $A X = I$ with reusable column workspace.
    pub fn inverse(&self) -> Result<Matrix> {
        let n = self.n;
        let mut inv = vec![0.0_f64; n * n];
        let mut rhs = vec![0.0_f64; n];
        let mut col = vec![0.0_f64; n];
        for j in 0..n {
            rhs[j] = 1.0;
            self.solve_into(&rhs, &mut col)?;
            rhs[j] = 0.0;
            for i in 0..n {
                inv[i * n + j] = col[i];
            }
        }
        Matrix::from_vec(n, n, inv)
    }

    /// Computes $\det(A) = \mathrm{parity} \cdot \prod_i U_{i,i}$.
    pub fn determinant(&self) -> f64 {
        let mut prod = self.parity;
        for i in 0..self.n {
            prod *= self.lu[i * self.n + i];
        }
        prod
    }
}

/// Cholesky factorization $A = L L^T$ for symmetric positive definite matrices.
#[derive(Debug, Clone)]
pub struct CholeskyDecomposition {
    n: usize,
    lower: Vec<f64>,
}

impl CholeskyDecomposition {
    /// Factorizes a symmetric positive definite matrix $A$ into lower triangular $L$.
    pub fn factorize(a: &Matrix) -> Result<Self> {
        if !a.is_square() || a.rows() == 0 {
            return Err(EpidemicError::DimensionMismatch {
                expected: "non-empty square matrix".to_string(),
                actual: format!("{}x{}", a.rows(), a.cols()),
            });
        }
        let n = a.rows();
        let data = a.as_slice();
        let scale = a.inf_norm().max(1.0);
        let sym_tol = 1e-11 * scale;
        for i in 0..n {
            for j in (i + 1)..n {
                let asym = (data[i * n + j] - data[j * n + i]).abs();
                if asym > sym_tol {
                    return Err(EpidemicError::InvalidParameter {
                        name: "matrix_symmetry",
                        value: asym,
                        reason: "CholeskyDecomposition::factorize requires a symmetric matrix",
                    });
                }
            }
        }
        let mut lower = vec![0.0_f64; n * n];

        for i in 0..n {
            for j in 0..=i {
                let sum = data[i * n + j]
                    - dot_unrolled(&lower[i * n..i * n + j], &lower[j * n..j * n + j]);
                if i == j {
                    if !sum.is_finite() || sum <= 0.0 {
                        return Err(EpidemicError::SingularMatrix {
                            context: "CholeskyDecomposition::factorize (not positive definite)",
                        });
                    }
                    lower[i * n + j] = sum.sqrt();
                } else {
                    lower[i * n + j] = sum / lower[j * n + j];
                }
            }
        }

        Ok(Self { n, lower })
    }

    /// Solves $A x = b$ into preallocated slice `x` using $L L^T x = b$.
    pub fn solve_into(&self, b: &[f64], x: &mut [f64]) -> Result<()> {
        if b.len() != self.n || x.len() != self.n {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("len == {}", self.n),
                actual: format!("b={}, x={}", b.len(), x.len()),
            });
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(EpidemicError::NonFiniteValue {
                context: "CholeskyDecomposition::solve input",
            });
        }
        let n = self.n;
        x.copy_from_slice(b);
        for i in 0..n {
            let sum = x[i] - dot_unrolled(&self.lower[i * n..i * n + i], &x[..i]);
            let val = sum / self.lower[i * n + i];
            if !val.is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "CholeskyDecomposition::solve forward substitution",
                });
            }
            x[i] = val;
        }
        for i in (0..n).rev() {
            let xi = x[i] / self.lower[i * n + i];
            if !xi.is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "CholeskyDecomposition::solve backward substitution",
                });
            }
            x[i] = xi;
            if xi != 0.0 && i > 0 {
                axpy_unrolled(-xi, &self.lower[i * n..i * n + i], &mut x[..i]);
            }
        }
        Ok(())
    }

    /// Solves $A x = b$ using $L L^T x = b$.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let mut x = vec![0.0_f64; self.n];
        self.solve_into(b, &mut x)?;
        Ok(x)
    }

    /// Computes $A^{-1}$ from the Cholesky factor $L$ by solving $L L^T X = I$ with reusable workspace.
    pub fn inverse(&self) -> Result<Matrix> {
        let n = self.n;
        let mut inv = vec![0.0_f64; n * n];
        let mut rhs = vec![0.0_f64; n];
        let mut col = vec![0.0_f64; n];
        for j in 0..n {
            rhs[j] = 1.0;
            self.solve_into(&rhs, &mut col)?;
            rhs[j] = 0.0;
            for i in 0..n {
                inv[i * n + j] = col[i];
            }
        }
        Matrix::from_vec(n, n, inv)
    }

    /// Computes $\det(A) = \left(\prod_{i=0}^{n-1} L_{i,i}\right)^2$.
    pub fn determinant(&self) -> f64 {
        let mut prod = 1.0_f64;
        for i in 0..self.n {
            prod *= self.lower[i * self.n + i];
        }
        prod * prod
    }
}

/// Solves the linear least-squares problem $\min_x \|A x - b\|_2$ via Householder QR
/// factorization for $A \in \mathbb{R}^{m \times n}$ with $m \ge n$.
pub fn solve_least_squares(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let m = a.rows();
    let n = a.cols();
    if m < n || n == 0 {
        return Err(EpidemicError::DimensionMismatch {
            expected: "m >= n >= 1".to_string(),
            actual: format!("{m}x{n}"),
        });
    }
    if b.len() != m {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("b len == {m}"),
            actual: format!("len == {}", b.len()),
        });
    }
    if b.iter().any(|v| !v.is_finite()) {
        return Err(EpidemicError::NonFiniteValue {
            context: "solve_least_squares rhs b",
        });
    }
    let a_frob = a.frobenius_norm();
    if a_frob == 0.0 || !a_frob.is_finite() {
        return Err(EpidemicError::SingularMatrix {
            context: "solve_least_squares (zero or non-finite design matrix)",
        });
    }
    let mut r = a.as_slice().to_vec();
    let mut rhs = b.to_vec();

    for k in 0..n {
        let mut col_scale = 0.0_f64;
        for i in k..m {
            col_scale = col_scale.max(r[i * n + k].abs());
        }
        if col_scale == 0.0 || !col_scale.is_finite() {
            return Err(EpidemicError::SingularMatrix {
                context: "solve_least_squares (rank-deficient column)",
            });
        }
        let inv_scale = 1.0 / col_scale;
        let mut norm_sq = 0.0_f64;
        for i in k..m {
            let v = r[i * n + k] * inv_scale;
            norm_sq += v * v;
        }
        let norm_scaled = norm_sq.sqrt();
        let x0_scaled = r[k * n + k] * inv_scale;
        let alpha_scaled = if x0_scaled >= 0.0 {
            -norm_scaled
        } else {
            norm_scaled
        };
        let v0 = x0_scaled - alpha_scaled;
        let mut v_norm_sq = v0 * v0;
        for i in (k + 1)..m {
            let vi = r[i * n + k] * inv_scale;
            r[i * n + k] = vi;
            v_norm_sq += vi * vi;
        }
        if v_norm_sq == 0.0 {
            r[k * n + k] = alpha_scaled * col_scale;
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Apply reflector to remaining columns of R.
        r[k * n + k] = alpha_scaled * col_scale;
        for j in (k + 1)..n {
            let mut dot = v0 * r[k * n + j];
            for i in (k + 1)..m {
                dot += r[i * n + k] * r[i * n + j];
            }
            let scale = beta * dot;
            r[k * n + j] -= scale * v0;
            for i in (k + 1)..m {
                r[i * n + j] -= scale * r[i * n + k];
            }
        }
        // Apply reflector to rhs.
        let mut dot_b = v0 * rhs[k];
        for i in (k + 1)..m {
            dot_b += r[i * n + k] * rhs[i];
        }
        let scale_b = beta * dot_b;
        rhs[k] -= scale_b * v0;
        for i in (k + 1)..m {
            rhs[i] -= scale_b * r[i * n + k];
        }
        for i in (k + 1)..m {
            r[i * n + k] = 0.0;
        }
    }

    // Back-substitution on upper triangular R[0..n, 0..n].
    let r_tol = 1e-14 * a_frob;
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let diag = r[i * n + i];
        if !diag.is_finite() || diag.abs() <= r_tol {
            return Err(EpidemicError::SingularMatrix {
                context: "solve_least_squares (singular R)",
            });
        }
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= r[i * n + j] * x[j];
        }
        let val = sum / diag;
        if !val.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "solve_least_squares back-substitution",
            });
        }
        x[i] = val;
    }
    Ok(x)
}

/// Osborne / Parlett-Reinsch exact power-of-2 diagonal balancing to improve eigenvalue accuracy.
fn balance_matrix(h: &mut [f64], n: usize) {
    const RADIX: f64 = 2.0;
    const SQRDX: f64 = RADIX * RADIX;
    for _ in 0..32 {
        let mut converged = true;
        for i in 0..n {
            let mut r = 0.0_f64;
            let mut c = 0.0_f64;
            for j in 0..n {
                if j != i {
                    c += h[j * n + i].abs();
                    r += h[i * n + j].abs();
                }
            }
            if c > 0.0 && r > 0.0 {
                let mut g = r / RADIX;
                let mut f = 1.0_f64;
                let s = c + r;
                while c < g {
                    f *= RADIX;
                    c *= SQRDX;
                }
                g = r * RADIX;
                while c > g {
                    f /= RADIX;
                    c /= SQRDX;
                }
                if (c + r) / f < 0.95 * s {
                    converged = false;
                    let inv_f = 1.0 / f;
                    for j in 0..n {
                        h[i * n + j] *= inv_f;
                    }
                    for j in 0..n {
                        h[j * n + i] *= f;
                    }
                }
            }
        }
        if converged {
            break;
        }
    }
}

/// Orthogonal Householder reduction of a real $n \times n$ matrix to upper Hessenberg form in place
/// using caller-provided workspace `v` (length $\ge n$) with zero heap allocations.
fn reduce_to_hessenberg_with_work(h: &mut [f64], n: usize, v: &mut [f64]) {
    if n <= 2 {
        return;
    }
    for k in 0..(n - 2) {
        let m = n - k - 1;
        let mut scale = 0.0_f64;
        for i in (k + 1)..n {
            scale = scale.max(h[i * n + k].abs());
        }
        if scale == 0.0 {
            continue;
        }
        let mut norm_sq = 0.0_f64;
        for i in 0..m {
            let val = h[(k + 1 + i) * n + k] / scale;
            v[i] = val;
            norm_sq += val * val;
        }
        let norm = norm_sq.sqrt();
        let alpha = if v[0] >= 0.0 { -norm } else { norm };
        v[0] -= alpha;
        let denom = sum_sq_unrolled(&v[..m]);
        if denom == 0.0 {
            continue;
        }
        let beta = 2.0 / denom;

        // Left multiply: H[k+1..n, k..n] -= beta * v * (v^T H[k+1..n, k..n])
        for j in k..n {
            let mut dot = 0.0_f64;
            for i in 0..m {
                dot += v[i] * h[(k + 1 + i) * n + j];
            }
            let factor = beta * dot;
            for i in 0..m {
                h[(k + 1 + i) * n + j] -= factor * v[i];
            }
        }
        // Explicitly clean sub-subdiagonal column k.
        h[(k + 1) * n + k] = scale * alpha;
        for i in (k + 2)..n {
            h[i * n + k] = 0.0;
        }

        // Right multiply: H[0..n, k+1..n] -= beta * (H[0..n, k+1..n] * v) * v^T
        for i in 0..n {
            let row_slice = &mut h[i * n + (k + 1)..(i + 1) * n];
            let dot = dot_unrolled(row_slice, &v[..m]);
            let factor = beta * dot;
            if factor != 0.0 {
                axpy_unrolled(-factor, &v[..m], row_slice);
            }
        }
    }
}

/// Orthogonal Householder reduction of a real $n \times n$ matrix to upper Hessenberg form in place.
fn reduce_to_hessenberg(h: &mut [f64], n: usize) {
    if n <= 2 {
        return;
    }
    let mut v = vec![0.0_f64; n];
    reduce_to_hessenberg_with_work(h, n, &mut v);
}

/// Computes overflow-safe exact eigenvalues of a real $2 \times 2$ block `[[a, b], [c, d]]`.
#[inline]
fn eig_2x2(a: f64, b: f64, c: f64, d: f64) -> (Complex64, Complex64) {
    let scale = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
    if scale == 0.0 {
        return (Complex64::from_real(0.0), Complex64::from_real(0.0));
    }
    let inv = 1.0 / scale;
    let a = a * inv;
    let b = b * inv;
    let c = c * inv;
    let d = d * inv;
    let mid = 0.5 * (a + d);
    let half_diff = 0.5 * (a - d);
    let disc = half_diff * half_diff + b * c;
    if disc >= 0.0 {
        let s = disc.sqrt();
        (
            Complex64::from_real(scale * (mid + s)),
            Complex64::from_real(scale * (mid - s)),
        )
    } else {
        let im = (-disc).sqrt();
        (
            Complex64::new(scale * mid, scale * im),
            Complex64::new(scale * mid, -scale * im),
        )
    }
}

/// Zero-allocation in-place spectral radius $\max_k |\lambda_k|$ via diagonal balancing,
/// Householder Hessenberg reduction, and Francis implicit double-shift QR on `h` (`n * n`).
pub(crate) fn spectral_radius_in_place(
    h: &mut [f64],
    n: usize,
    hess_work: &mut [f64],
) -> Result<f64> {
    if n == 0 || h.len() != n * n || hess_work.len() < n {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("{n}x{n} flat matrix and workspace >= {n}"),
            actual: format!("h={}, work={}", h.len(), hess_work.len()),
        });
    }
    if h.iter().any(|x| !x.is_finite()) {
        return Err(EpidemicError::NonFiniteValue {
            context: "linalg::spectral_radius_in_place",
        });
    }
    if n == 1 {
        return Ok(h[0].abs());
    }
    if n == 2 {
        let (e1, e2) = eig_2x2(h[0], h[1], h[2], h[3]);
        return Ok(e1.norm().max(e2.norm()));
    }

    let scale_max = h.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale_max == 0.0 {
        return Ok(0.0);
    }
    let rescale = !(1e-100..=1e100).contains(&scale_max);
    if rescale {
        let inv_s = 1.0 / scale_max;
        for v in h.iter_mut() {
            *v *= inv_s;
        }
    }

    balance_matrix(h, n);
    reduce_to_hessenberg_with_work(h, n, hess_work);

    let h_norm: f64 = h.iter().map(|v| v.abs()).sum::<f64>();
    if h_norm == 0.0 {
        return Ok(0.0);
    }

    let mut max_mod = 0.0_f64;
    let mut hi = n - 1;
    let mut sub_iter = 0_usize;
    let max_sub_iter = 80 * n.max(10);

    loop {
        if hi == 0 {
            max_mod = max_mod.max(h[0].abs());
            break;
        }

        let mut lo = hi;
        while lo > 0 {
            let s = h[(lo - 1) * n + (lo - 1)].abs() + h[lo * n + lo].abs();
            let tol = if s > 0.0 {
                f64::EPSILON * s
            } else {
                f64::EPSILON * h_norm
            };
            if h[lo * n + (lo - 1)].abs() <= tol {
                h[lo * n + (lo - 1)] = 0.0;
                break;
            }
            lo -= 1;
        }

        if lo == hi {
            max_mod = max_mod.max(h[hi * n + hi].abs());
            hi -= 1;
            sub_iter = 0;
            continue;
        }

        if lo == hi - 1 {
            let (e1, e2) = eig_2x2(
                h[lo * n + lo],
                h[lo * n + hi],
                h[hi * n + lo],
                h[hi * n + hi],
            );
            max_mod = max_mod.max(e1.norm()).max(e2.norm());
            if lo == 0 {
                break;
            }
            hi = lo - 1;
            sub_iter = 0;
            continue;
        }

        sub_iter += 1;
        if sub_iter > max_sub_iter {
            return Err(EpidemicError::ConvergenceFailure {
                algorithm: "linalg::spectral_radius_in_place (Francis double-shift QR)",
                iterations: sub_iter,
                residual: h[hi * n + (hi - 1)].abs(),
            });
        }

        let (s, t) = if sub_iter % 10 == 0 {
            let w = h[hi * n + (hi - 1)].abs() + h[(hi - 1) * n + (hi - 2)].abs();
            (1.5 * w, w * w)
        } else {
            let h_mm = h[(hi - 1) * n + (hi - 1)];
            let h_nn = h[hi * n + hi];
            let h_mn = h[(hi - 1) * n + hi];
            let h_nm = h[hi * n + (hi - 1)];
            (h_mm + h_nn, h_mm * h_nn - h_mn * h_nm)
        };

        let mut m_start = hi - 2;
        let (mut p, mut q, mut r);
        loop {
            let h_mm = h[m_start * n + m_start];
            let h_m1m1 = h[(m_start + 1) * n + (m_start + 1)];
            let h_m1m = h[(m_start + 1) * n + m_start];
            let h_mm1 = h[m_start * n + (m_start + 1)];
            let h_m2m1 = h[(m_start + 2) * n + (m_start + 1)];

            p = h_mm * (h_mm - s) + h_mm1 * h_m1m + t;
            q = h_m1m * (h_mm + h_m1m1 - s);
            r = h_m1m * h_m2m1;

            let norm = p.abs() + q.abs() + r.abs();
            if norm > 0.0 {
                p /= norm;
                q /= norm;
                r /= norm;
            }
            if m_start == lo {
                break;
            }
            let h_m_m1 = h[m_start * n + (m_start - 1)].abs();
            let lhs = h_m_m1 * (q.abs() + r.abs());
            let rhs = f64::EPSILON
                * p.abs()
                * (h[(m_start - 1) * n + (m_start - 1)].abs() + h_mm.abs() + h_m1m1.abs());
            if lhs <= rhs {
                break;
            }
            m_start -= 1;
        }

        for k in m_start..hi {
            let last = k == hi - 1;
            if k != m_start {
                p = h[k * n + (k - 1)];
                q = h[(k + 1) * n + (k - 1)];
                r = if last { 0.0 } else { h[(k + 2) * n + (k - 1)] };
                let scale = p.abs() + q.abs() + r.abs();
                if scale == 0.0 {
                    continue;
                }
                p /= scale;
                q /= scale;
                r /= scale;
            }

            let mut x_norm = (p * p + q * q + r * r).sqrt();
            if x_norm == 0.0 {
                continue;
            }
            if p < 0.0 {
                x_norm = -x_norm;
            }

            if k != m_start {
                let scale = h[k * n + (k - 1)].abs()
                    + h[(k + 1) * n + (k - 1)].abs()
                    + if last {
                        0.0
                    } else {
                        h[(k + 2) * n + (k - 1)].abs()
                    };
                h[k * n + (k - 1)] = -x_norm * scale;
            }
            p += x_norm;
            let u1 = p / x_norm;
            let u2 = q / x_norm;
            let u3 = r / x_norm;
            let q_div_p = q / p;
            let r_div_p = r / p;

            if k == m_start && m_start > lo {
                h[k * n + (k - 1)] *= 1.0 - u1;
            }

            for j in k..=hi {
                let mut dot = h[k * n + j] + q_div_p * h[(k + 1) * n + j];
                if !last {
                    dot += r_div_p * h[(k + 2) * n + j];
                    h[(k + 2) * n + j] -= dot * u3;
                }
                h[(k + 1) * n + j] -= dot * u2;
                h[k * n + j] -= dot * u1;
            }

            let row_end = (k + 3).min(hi);
            for i in lo..=row_end {
                let mut dot = u1 * h[i * n + k] + u2 * h[i * n + (k + 1)];
                if !last {
                    dot += u3 * h[i * n + (k + 2)];
                    h[i * n + (k + 2)] -= dot * r_div_p;
                }
                h[i * n + (k + 1)] -= dot * q_div_p;
                h[i * n + k] -= dot;
            }

            if k != m_start {
                h[(k + 1) * n + (k - 1)] = 0.0;
                if !last {
                    h[(k + 2) * n + (k - 1)] = 0.0;
                }
            }
        }
    }

    Ok(if rescale {
        max_mod * scale_max
    } else {
        max_mod
    })
}

/// Computes all eigenvalues of a real square matrix via diagonal balancing, Householder
/// Hessenberg reduction, and Francis implicit double-shift QR iteration.
pub fn real_eigenvalues(a: &Matrix) -> Result<Vec<Complex64>> {
    if !a.is_square() || a.rows() == 0 {
        return Err(EpidemicError::DimensionMismatch {
            expected: "non-empty square matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    let n = a.rows();
    if n == 1 {
        return Ok(vec![Complex64::from_real(a.as_slice()[0])]);
    }
    if n == 2 {
        let d = a.as_slice();
        let (e1, e2) = eig_2x2(d[0], d[1], d[2], d[3]);
        return Ok(vec![e1, e2]);
    }

    let mut h = a.as_slice().to_vec();
    let scale_max = h.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale_max == 0.0 {
        return Ok(vec![Complex64::from_real(0.0); n]);
    }
    let rescale = !(1e-100..=1e100).contains(&scale_max);
    if rescale {
        let inv_s = 1.0 / scale_max;
        for v in h.iter_mut() {
            *v *= inv_s;
        }
    }
    balance_matrix(&mut h, n);
    reduce_to_hessenberg(&mut h, n);

    let h_norm: f64 = h.iter().map(|v| v.abs()).sum::<f64>();
    if h_norm == 0.0 {
        return Ok(vec![Complex64::from_real(0.0); n]);
    }

    let mut eigenvalues = Vec::with_capacity(n);
    let mut hi = n - 1;
    let mut sub_iter = 0_usize;
    let max_sub_iter = 80 * n.max(10);

    loop {
        if hi == 0 {
            eigenvalues.push(Complex64::from_real(h[0]));
            break;
        }

        // Deflation scan from hi downward.
        let mut lo = hi;
        while lo > 0 {
            let s = h[(lo - 1) * n + (lo - 1)].abs() + h[lo * n + lo].abs();
            let tol = if s > 0.0 {
                f64::EPSILON * s
            } else {
                f64::EPSILON * h_norm
            };
            if h[lo * n + (lo - 1)].abs() <= tol {
                h[lo * n + (lo - 1)] = 0.0;
                break;
            }
            lo -= 1;
        }

        if lo == hi {
            eigenvalues.push(Complex64::from_real(h[hi * n + hi]));
            hi -= 1;
            sub_iter = 0;
            continue;
        }

        if lo == hi - 1 {
            let (e1, e2) = eig_2x2(
                h[lo * n + lo],
                h[lo * n + hi],
                h[hi * n + lo],
                h[hi * n + hi],
            );
            eigenvalues.push(e1);
            eigenvalues.push(e2);
            if lo == 0 {
                break;
            }
            hi = lo - 1;
            sub_iter = 0;
            continue;
        }

        sub_iter += 1;
        if sub_iter > max_sub_iter {
            return Err(EpidemicError::ConvergenceFailure {
                algorithm: "linalg::real_eigenvalues (Francis double-shift QR)",
                iterations: sub_iter,
                residual: h[hi * n + (hi - 1)].abs(),
            });
        }

        // Compute Wilkinson double shift (with exceptional ad-hoc shifts every 10 sweeps).
        let (s, t) = if sub_iter % 10 == 0 {
            let w = h[hi * n + (hi - 1)].abs() + h[(hi - 1) * n + (hi - 2)].abs();
            let s_ex = 1.5 * w;
            let t_ex = w * w;
            (s_ex, t_ex)
        } else {
            let h_mm = h[(hi - 1) * n + (hi - 1)];
            let h_nn = h[hi * n + hi];
            let h_mn = h[(hi - 1) * n + hi];
            let h_nm = h[hi * n + (hi - 1)];
            (h_mm + h_nn, h_mm * h_nn - h_mn * h_nm)
        };

        // Find smallest starting index m in [lo, hi-2] for bulge creation.
        let mut m_start = hi - 2;
        let (mut p, mut q, mut r);
        loop {
            let h_mm = h[m_start * n + m_start];
            let h_m1m1 = h[(m_start + 1) * n + (m_start + 1)];
            let h_m1m = h[(m_start + 1) * n + m_start];
            let h_mm1 = h[m_start * n + (m_start + 1)];
            let h_m2m1 = h[(m_start + 2) * n + (m_start + 1)];

            p = h_mm * (h_mm - s) + h_mm1 * h_m1m + t;
            q = h_m1m * (h_mm + h_m1m1 - s);
            r = h_m1m * h_m2m1;

            // Normalize to avoid overflow/underflow.
            let norm = p.abs() + q.abs() + r.abs();
            if norm > 0.0 {
                p /= norm;
                q /= norm;
                r /= norm;
            }
            if m_start == lo {
                break;
            }
            let h_m_m1 = h[m_start * n + (m_start - 1)].abs();
            let lhs = h_m_m1 * (q.abs() + r.abs());
            let rhs = f64::EPSILON
                * p.abs()
                * (h[(m_start - 1) * n + (m_start - 1)].abs() + h_mm.abs() + h_m1m1.abs());
            if lhs <= rhs {
                break;
            }
            m_start -= 1;
        }

        // Bulge chasing sweep from k = m_start to hi - 1.
        for k in m_start..hi {
            let last = k == hi - 1;
            if k != m_start {
                p = h[k * n + (k - 1)];
                q = h[(k + 1) * n + (k - 1)];
                r = if last { 0.0 } else { h[(k + 2) * n + (k - 1)] };
                let scale = p.abs() + q.abs() + r.abs();
                if scale == 0.0 {
                    continue;
                }
                p /= scale;
                q /= scale;
                r /= scale;
            }

            let mut x_norm = (p * p + q * q + r * r).sqrt();
            if x_norm == 0.0 {
                continue;
            }
            if p < 0.0 {
                x_norm = -x_norm;
            }

            if k != m_start {
                let scale = h[k * n + (k - 1)].abs()
                    + h[(k + 1) * n + (k - 1)].abs()
                    + if last {
                        0.0
                    } else {
                        h[(k + 2) * n + (k - 1)].abs()
                    };
                h[k * n + (k - 1)] = -x_norm * scale;
            }
            p += x_norm;
            let u1 = p / x_norm;
            let u2 = q / x_norm;
            let u3 = r / x_norm;
            let q_div_p = q / p;
            let r_div_p = r / p;

            if k == m_start && m_start > lo {
                h[k * n + (k - 1)] *= 1.0 - u1;
            }

            // Left Householder update on rows k..=k+2 (or k..=k+1), cols k..=hi.
            for j in k..=hi {
                let mut dot = h[k * n + j] + q_div_p * h[(k + 1) * n + j];
                if !last {
                    dot += r_div_p * h[(k + 2) * n + j];
                    h[(k + 2) * n + j] -= dot * u3;
                }
                h[(k + 1) * n + j] -= dot * u2;
                h[k * n + j] -= dot * u1;
            }

            // Right Householder update on rows lo..=min(k+3, hi), cols k..=k+2 (or k..=k+1).
            let row_end = (k + 3).min(hi);
            for i in lo..=row_end {
                let mut dot = u1 * h[i * n + k] + u2 * h[i * n + (k + 1)];
                if !last {
                    dot += u3 * h[i * n + (k + 2)];
                    h[i * n + (k + 2)] -= dot * r_div_p;
                }
                h[i * n + (k + 1)] -= dot * q_div_p;
                h[i * n + k] -= dot;
            }

            if k != m_start {
                h[(k + 1) * n + (k - 1)] = 0.0;
                if !last {
                    h[(k + 2) * n + (k - 1)] = 0.0;
                }
            }
        }
    }

    if rescale {
        for ev in &mut eigenvalues {
            ev.re *= scale_max;
            ev.im *= scale_max;
        }
    }
    Ok(eigenvalues)
}

/// Computes the dominant right eigenvector corresponding to a simple real eigenvalue `lambda`
/// via shifted inverse iteration $(A - (\lambda + \delta) I)^{-1}$, normalized to $\|v\|_1 = 1$.
pub fn dominant_eigenvector(
    a: &Matrix,
    lambda: f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>> {
    if !a.is_square() || a.rows() == 0 {
        return Err(EpidemicError::DimensionMismatch {
            expected: "non-empty square matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    if !lambda.is_finite() || !tol.is_finite() || tol <= 0.0 || max_iter == 0 {
        return Err(EpidemicError::InvalidParameter {
            name: "lambda/tol/max_iter",
            value: tol,
            reason: "requires finite lambda, tol > 0, and max_iter >= 1",
        });
    }
    let n = a.rows();
    if n == 1 {
        return Ok(vec![1.0]);
    }

    let scale = lambda.abs().max(a.inf_norm()).max(1.0);
    let shifts = [1e-12 * scale, 1e-10 * scale, 1e-8 * scale, -1e-10 * scale];
    let mut lu_opt = None;
    for &delta in &shifts {
        let mut shifted = a.clone();
        for i in 0..n {
            let val = shifted.get(i, i)? - (lambda + delta);
            shifted.set(i, i, val)?;
        }
        if let Ok(lu) = LuDecomposition::factorize(&shifted) {
            lu_opt = Some(lu);
            break;
        }
    }
    let lu = match lu_opt {
        Some(lu) => lu,
        None => {
            return Err(EpidemicError::SingularMatrix {
                context: "linalg::dominant_eigenvector (all shifts singular)",
            });
        }
    };

    let mut last_res = f64::INFINITY;
    let mut w = vec![0.0_f64; n];
    let mut aw = vec![0.0_f64; n];
    for attempt in 0..2 {
        let mut v: Vec<f64> = if attempt == 0 {
            vec![1.0 / (n as f64); n]
        } else {
            let raw: Vec<f64> = (0..n)
                .map(|i| 1.0 + 0.13 * ((i + 1) as f64) / (n as f64))
                .collect();
            let s: f64 = raw.iter().sum();
            raw.into_iter().map(|x| x / s).collect()
        };

        for _ in 0..max_iter {
            lu.solve_into(&v, &mut w)?;
            let norm1: f64 = w.iter().map(|x| x.abs()).sum();
            if !norm1.is_finite() || norm1 == 0.0 {
                break;
            }
            let inv_norm1 = 1.0 / norm1;
            for x in &mut w {
                *x *= inv_norm1;
            }
            // Enforce canonical sign: largest-magnitude entry positive (and if all share sign, positive).
            let mut max_idx = 0;
            let mut max_val = 0.0_f64;
            for (idx, &x) in w.iter().enumerate() {
                if x.abs() > max_val {
                    max_val = x.abs();
                    max_idx = idx;
                }
            }
            if w[max_idx] < 0.0 {
                for x in &mut w {
                    *x = -*x;
                }
            }

            a.matvec_into(&w, &mut aw)?;
            let res = aw
                .iter()
                .zip(w.iter())
                .map(|(&awi, &wi)| (awi - lambda * wi).abs())
                .fold(0.0_f64, f64::max);
            last_res = res;

            let diff = w
                .iter()
                .zip(v.iter())
                .map(|(&wi, &vi)| (wi - vi).abs())
                .fold(0.0_f64, f64::max);
            v.copy_from_slice(&w);
            if res <= tol * scale && diff <= tol.max(1e-12) {
                return Ok(v);
            }
        }
        if last_res <= tol * scale * 10.0 {
            return Ok(v);
        }
    }

    Err(EpidemicError::ConvergenceFailure {
        algorithm: "linalg::dominant_eigenvector",
        iterations: max_iter,
        residual: last_res,
    })
}

/// 4x-unrolled inner dot product $\sum_i a_i b_i$ exposing 4 independent FMA accumulators
/// for LLVM auto-vectorization on Apple Silicon NEON and x86_64 AVX2.
#[inline]
pub fn dot_unrolled(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a_chunks, a_rem) = a[..n].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..n].as_chunks::<4>();
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
        acc0 += ca[0] * cb[0];
        acc1 += ca[1] * cb[1];
        acc2 += ca[2] * cb[2];
        acc3 += ca[3] * cb[3];
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for (&ai, &bi) in a_rem.iter().zip(b_rem.iter()) {
        sum += ai * bi;
    }
    sum
}

/// 4x-unrolled sum of squares $\sum_i a_i^2$ for SIMD auto-vectorization.
#[inline]
pub fn sum_sq_unrolled(a: &[f64]) -> f64 {
    let (chunks, rem) = a.as_chunks::<4>();
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    for c in chunks {
        acc0 += c[0] * c[0];
        acc1 += c[1] * c[1];
        acc2 += c[2] * c[2];
        acc3 += c[3] * c[3];
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for &v in rem {
        sum += v * v;
    }
    sum
}

/// 4x-unrolled linear reduction $\sum_i a_i$ for non-negative / non-cancelling slices.
#[inline]
pub fn sum_unrolled(a: &[f64]) -> f64 {
    let (chunks, rem) = a.as_chunks::<4>();
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    for c in chunks {
        acc0 += c[0];
        acc1 += c[1];
        acc2 += c[2];
        acc3 += c[3];
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for &v in rem {
        sum += v;
    }
    sum
}

/// 4x-unrolled AXPY update `y[i] += alpha * x[i]` for SIMD auto-vectorization.
#[inline]
pub fn axpy_unrolled(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len().min(y.len());
    let (x_chunks, x_rem) = x[..n].as_chunks::<4>();
    let (y_chunks, y_rem) = y[..n].as_chunks_mut::<4>();
    for (cx, cy) in x_chunks.iter().zip(y_chunks.iter_mut()) {
        cy[0] += alpha * cx[0];
        cy[1] += alpha * cx[1];
        cy[2] += alpha * cx[2];
        cy[3] += alpha * cx[3];
    }
    for (&xi, yi) in x_rem.iter().zip(y_rem.iter_mut()) {
        *yi += alpha * xi;
    }
}

/// Zero-allocation in-place Gaussian elimination with partial pivoting solving $A x = b$
/// where `a` (`n * n`, row-major) is overwritten with LU factors and `b` (`n`) is overwritten with `x`.
pub(crate) fn solve_linear_in_place(a: &mut [f64], b: &mut [f64], n: usize) -> Result<()> {
    if n == 0 || a.len() < n * n || b.len() < n {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("non-empty {n}x{n} flat matrix and rhs len >= {n}"),
            actual: format!("a={}, b={}", a.len(), b.len()),
        });
    }
    let mut norm_inf = 0.0_f64;
    for i in 0..n {
        let mut row_sum = 0.0_f64;
        for j in 0..n {
            let v = a[i * n + j].abs();
            if !v.is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "linalg::solve_linear_in_place",
                });
            }
            row_sum += v;
        }
        if row_sum > norm_inf {
            norm_inf = row_sum;
        }
    }
    if norm_inf == 0.0 {
        return Err(EpidemicError::SingularMatrix {
            context: "linalg::solve_linear_in_place (zero matrix)",
        });
    }
    let pivot_tol = f64::EPSILON * (n as f64) * norm_inf;

    for k in 0..n {
        let mut pivot_row = k;
        let mut max_abs = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = i;
            }
        }
        if !max_abs.is_finite() || max_abs <= pivot_tol {
            return Err(EpidemicError::SingularMatrix {
                context: "linalg::solve_linear_in_place",
            });
        }
        if pivot_row != k {
            let (top, bot) = a.split_at_mut(pivot_row * n);
            top[k * n..(k + 1) * n].swap_with_slice(&mut bot[..n]);
            b.swap(k, pivot_row);
        }

        let diag = a[k * n + k];
        let bk = b[k];
        let (head, tail) = a.split_at_mut((k + 1) * n);
        let pivot_tail = &head[k * n + (k + 1)..(k + 1) * n];
        for (i_off, row_i) in tail.chunks_exact_mut(n).take(n - k - 1).enumerate() {
            let factor = row_i[k] / diag;
            row_i[k] = 0.0;
            if factor != 0.0 {
                axpy_unrolled(-factor, pivot_tail, &mut row_i[(k + 1)..n]);
                b[k + 1 + i_off] -= factor * bk;
            }
        }
    }

    // Back-substitution into b.
    for i in (0..n).rev() {
        let row = &a[i * n..(i + 1) * n];
        let sum = b[i] - dot_unrolled(&row[(i + 1)..n], &b[(i + 1)..n]);
        let val = sum / row[i];
        if !val.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "linalg::solve_linear_in_place back-substitution",
            });
        }
        b[i] = val;
    }
    Ok(())
}

/// Zero-allocation Neumaier compensated inner product $\sum_i a_i b_i$.
#[inline]
pub fn neumaier_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        let x = ai * bi;
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Neumaier compensated summation with $O(\varepsilon_{\mathrm{mach}})$ rounding drift.
pub fn neumaier_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Numerically stable $\ln \sum_i \exp(z_i)$ via max-shift scaling.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(EpidemicError::InvalidParameter {
            name: "values",
            value: 0.0,
            reason: "log_sum_exp requires at least one element",
        });
    }
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if !v.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "linalg::log_sum_exp",
            });
        }
        if v > max_v {
            max_v = v;
        }
    }
    let shifted_sum: f64 = values.iter().map(|&v| (v - max_v).exp()).sum();
    Ok(max_v + shifted_sum.ln())
}

/// Online single-pass Welford accumulator for numerically stable mean and variance.
#[derive(Debug, Clone, Copy, Default)]
pub struct WelfordStats {
    count: usize,
    mean: f64,
    m2: f64,
}

impl WelfordStats {
    /// Creates an empty Welford accumulator.
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Incorporates a single finite observation `x`.
    pub fn push(&mut self, x: f64) -> Result<()> {
        if !x.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "WelfordStats::push",
            });
        }
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
        Ok(())
    }

    /// Number of pushed observations.
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Sample mean, or `None` if no observations have been pushed.
    pub fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Unbiased sample variance with Bessel correction (`count - 1` DOF), or `None` if `count < 2`.
    pub fn sample_variance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some(self.m2 / ((self.count - 1) as f64))
        }
    }

    /// Population variance (`count` denominator), or `None` if `count == 0`.
    pub fn population_variance(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.m2 / (self.count as f64))
        }
    }

    /// Unbiased sample standard deviation (`count - 1` DOF), or `None` if `count < 2`.
    pub fn sample_std(&self) -> Option<f64> {
        self.sample_variance().map(f64::sqrt)
    }
}

/// Computes the Hyndman-Fan Type 7 linear-interpolated quantile at probability `p` in `[0, 1]`
/// from an already-sorted ascending non-empty slice.
pub fn quantile_sorted(sorted: &[f64], p: f64) -> Result<f64> {
    if sorted.is_empty() {
        return Err(EpidemicError::InvalidParameter {
            name: "sorted",
            value: 0.0,
            reason: "quantile requires a non-empty sample",
        });
    }
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(EpidemicError::InvalidParameter {
            name: "p",
            value: p,
            reason: "quantile probability must lie in [0, 1]",
        });
    }
    let n = sorted.len();
    if n == 1 {
        if !sorted[0].is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "quantile_sorted",
            });
        }
        return Ok(sorted[0]);
    }
    let h = p * ((n - 1) as f64);
    let idx = h.floor() as usize;
    let frac = h - (idx as f64);
    let next = (idx + 1).min(n - 1);
    if !sorted[idx].is_finite() || !sorted[next].is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "quantile_sorted",
        });
    }
    Ok((1.0 - frac) * sorted[idx] + frac * sorted[next])
}

/// Computes all eigenvalues (sorted descending) and orthonormal eigenvectors (columns of $V$)
/// of a real symmetric matrix $A$ ($A V = V \operatorname{diag}(\lambda)$) via cyclic Jacobi rotations.
pub fn jacobi_eigen_symmetric(
    a: &Matrix,
    max_sweeps: usize,
    tol: f64,
) -> Result<(Vec<f64>, Matrix)> {
    if !a.is_square() || a.rows() == 0 {
        return Err(EpidemicError::DimensionMismatch {
            expected: "non-empty square symmetric matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    if !tol.is_finite() || tol <= 0.0 || max_sweeps == 0 {
        return Err(EpidemicError::InvalidParameter {
            name: "tol/max_sweeps",
            value: tol,
            reason: "requires finite tol > 0 and max_sweeps >= 1",
        });
    }
    let n = a.rows();
    let scale = a.inf_norm().max(1.0);
    let sym_tol = 1e-11 * scale;
    for i in 0..n {
        for j in (i + 1)..n {
            if (a.data[i * n + j] - a.data[j * n + i]).abs() > sym_tol {
                return Err(EpidemicError::InvalidParameter {
                    name: "matrix_symmetry",
                    value: (a.data[i * n + j] - a.data[j * n + i]).abs(),
                    reason: "jacobi_eigen_symmetric requires a symmetric matrix",
                });
            }
        }
    }
    if n == 1 {
        return Ok((vec![a.data[0]], Matrix::identity(1)));
    }

    let mut d = a.data.clone();
    // Enforce exact symmetry from upper triangle.
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (d[i * n + j] + d[j * n + i]);
            d[i * n + j] = avg;
            d[j * n + i] = avg;
        }
    }
    let mut v = Matrix::identity(n).data;
    let abs_tol = tol * scale;
    let mut max_off = 0.0_f64;

    for _ in 0..max_sweeps {
        max_off = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                let off = d[p * n + q].abs();
                if off > max_off {
                    max_off = off;
                }
            }
        }
        if max_off <= abs_tol {
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[p * n + q];
                if apq.abs() <= abs_tol * 0.01 {
                    d[p * n + q] = 0.0;
                    d[q * n + p] = 0.0;
                    continue;
                }
                let app = d[p * n + p];
                let aqq = d[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let h_tau = tau.hypot(1.0);
                let t = if tau >= 0.0 {
                    1.0 / (tau + h_tau)
                } else {
                    -1.0 / (-tau + h_tau)
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                let rho = s / (1.0 + c);

                d[p * n + p] = app - t * apq;
                d[q * n + q] = aqq + t * apq;
                d[p * n + q] = 0.0;
                d[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = d[r * n + p];
                        let arq = d[r * n + q];
                        let new_rp = arp - s * (arq + rho * arp);
                        let new_rq = arq + s * (arp - rho * arq);
                        d[r * n + p] = new_rp;
                        d[p * n + r] = new_rp;
                        d[r * n + q] = new_rq;
                        d[q * n + r] = new_rq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = vrp - s * (vrq + rho * vrp);
                    v[r * n + q] = vrq + s * (vrp - rho * vrq);
                }
            }
        }
    }

    if max_off > abs_tol * 10.0 {
        return Err(EpidemicError::ConvergenceFailure {
            algorithm: "linalg::jacobi_eigen_symmetric",
            iterations: max_sweeps,
            residual: max_off,
        });
    }

    let mut order: Vec<(usize, f64)> = (0..n).map(|i| (i, d[i * n + i])).collect();
    order.sort_by(|x, y| y.1.total_cmp(&x.1));
    let eigs: Vec<f64> = order.iter().map(|&(_, val)| val).collect();
    let mut v_sorted = vec![0.0_f64; n * n];
    for (new_col, &(old_col, _)) in order.iter().enumerate() {
        for r in 0..n {
            v_sorted[r * n + new_col] = v[r * n + old_col];
        }
    }
    Ok((eigs, Matrix::from_vec(n, n, v_sorted)?))
}

/// Compressed Sparse Row (CSR) matrix for $O(\mathrm{nnz})$ sparse contact and network products.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    rows: usize,
    cols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Converts a dense [`Matrix`] into CSR format, dropping entries with $|A_{i,j}| \le \text{drop\_tol}$.
    pub fn from_dense(dense: &Matrix, drop_tol: f64) -> Result<Self> {
        if !drop_tol.is_finite() || drop_tol < 0.0 {
            return Err(EpidemicError::InvalidParameter {
                name: "drop_tol",
                value: drop_tol,
                reason: "drop_tol must be finite and >= 0",
            });
        }
        let m = dense.rows();
        let n = dense.cols();
        let mut row_ptr = Vec::with_capacity(m + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for i in 0..m {
            let row = &dense.data[i * n..(i + 1) * n];
            for (j, &v) in row.iter().enumerate() {
                if v.abs() > drop_tol {
                    col_idx.push(j);
                    values.push(v);
                }
            }
            row_ptr.push(values.len());
        }
        Ok(Self {
            rows: m,
            cols: n,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Builds a CSR matrix from `(row, col, value)` triplets (summing duplicate coordinates).
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self> {
        let mut sorted: Vec<(usize, usize, f64)> = Vec::with_capacity(triplets.len());
        for &(r, c, v) in triplets {
            if r >= rows || c >= cols {
                return Err(EpidemicError::DimensionMismatch {
                    expected: format!("triplet within ({rows}, {cols})"),
                    actual: format!("({r}, {c})"),
                });
            }
            if !v.is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "CsrMatrix::from_triplets",
                });
            }
            if v != 0.0 {
                sorted.push((r, c, v));
            }
        }
        sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut row_ptr = vec![0_usize; rows + 1];
        let mut col_idx: Vec<usize> = Vec::new();
        let mut values: Vec<f64> = Vec::new();
        let mut cur_r = 0_usize;

        for (r, c, v) in sorted {
            while cur_r < r {
                row_ptr[cur_r + 1] = values.len();
                cur_r += 1;
            }
            if let Some(&last_c) = col_idx.last() {
                if col_idx.len() > row_ptr[r] && last_c == c {
                    if let Some(last_v) = values.last_mut() {
                        *last_v += v;
                    }
                    continue;
                }
            }
            col_idx.push(c);
            values.push(v);
        }
        while cur_r < rows {
            row_ptr[cur_r + 1] = values.len();
            cur_r += 1;
        }

        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Returns `(rows, cols)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Number of stored nonzeros.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Sparse matrix-vector product $y = A x$ using Neumaier compensated row reductions.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("len == {}", self.cols),
                actual: format!("len == {}", x.len()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(EpidemicError::NonFiniteValue {
                context: "CsrMatrix::matvec input",
            });
        }
        let mut y = Vec::with_capacity(self.rows);
        for i in 0..self.rows {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for idx in start..end {
                let prod = self.values[idx] * x[self.col_idx[idx]];
                let t = sum + prod;
                if sum.abs() >= prod.abs() {
                    comp += (sum - t) + prod;
                } else {
                    comp += (prod - t) + sum;
                }
                sum = t;
            }
            y.push(sum + comp);
        }
        Ok(y)
    }

    /// Sparse transpose matrix-vector product $y = A^T x$.
    pub fn transpose_matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.rows {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("len == {}", self.rows),
                actual: format!("len == {}", x.len()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(EpidemicError::NonFiniteValue {
                context: "CsrMatrix::transpose_matvec input",
            });
        }
        let mut y = vec![0.0_f64; self.cols];
        for i in 0..self.rows {
            let xi = x[i];
            if xi == 0.0 {
                continue;
            }
            for idx in self.row_ptr[i]..self.row_ptr[i + 1] {
                y[self.col_idx[idx]] += self.values[idx] * xi;
            }
        }
        Ok(y)
    }
}

/// Brent-Dekker safeguarded 1D root-finder solving $f(x) = 0$ on a sign-changing bracket $[a, b]$.
pub fn brent_root<F>(mut f: F, mut a: f64, mut b: f64, tol: f64, max_iter: usize) -> Result<f64>
where
    F: FnMut(f64) -> Result<f64>,
{
    if !a.is_finite() || !b.is_finite() || !tol.is_finite() || tol <= 0.0 || max_iter == 0 {
        return Err(EpidemicError::InvalidParameter {
            name: "brent_root",
            value: tol,
            reason: "requires finite bracket [a, b], tol > 0, and max_iter >= 1",
        });
    }
    let mut fa = f(a)?;
    let mut fb = f(b)?;
    if !fa.is_finite() || !fb.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "linalg::brent_root",
        });
    }
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    if (fa > 0.0) == (fb > 0.0) {
        return Err(EpidemicError::InvalidParameter {
            name: "bracket",
            value: fa * fb,
            reason: "brent_root requires opposite signs at bracket endpoints",
        });
    }

    let mut c = b;
    let mut fc = fb;
    let mut d = b - a;
    let mut e = d;

    for _ in 0..max_iter {
        if (fb > 0.0) == (fc > 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }

        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb == 0.0 {
            return Ok(b);
        }

        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if (a - c).abs() == 0.0 {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r0 = fb / fc;
                (
                    s * (2.0 * xm * q0 * (q0 - r0) - (b - a) * (r0 - 1.0)),
                    (q0 - 1.0) * (r0 - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            }
            p = p.abs();
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if 2.0 * p < min1.min(min2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += if xm >= 0.0 { tol1 } else { -tol1 };
        }
        fb = f(b)?;
        if !fb.is_finite() {
            return Err(EpidemicError::NonFiniteValue {
                context: "linalg::brent_root evaluation",
            });
        }
    }

    Err(EpidemicError::ConvergenceFailure {
        algorithm: "linalg::brent_root",
        iterations: max_iter,
        residual: fb.abs(),
    })
}

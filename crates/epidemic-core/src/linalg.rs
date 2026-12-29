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

/// Dimension threshold above which dense matrix kernels dispatch to L1/L2 cache-blocked algorithms.
const BLOCK_THRESHOLD: usize = 64;
/// Row tile size for cache-blocked GEMM.
const GEMM_BM: usize = 64;
/// Inner-dimension tile size for cache-blocked GEMM.
const GEMM_BK: usize = 64;
/// Column tile size for cache-blocked GEMM (`GEMM_BK * GEMM_BN * 8 = 32 KiB` L1d tile).
const GEMM_BN: usize = 64;
/// Panel block width for blocked right-looking LU, Cholesky, and Compact-WY Householder QR.
const PANEL_NB: usize = 32;

/// 4-row register-blocked AXPY micro-kernel: updates 4 contiguous rows of `C` (`c0..c3`, length `bn`)
/// with `alpha0..alpha3` times `b_tile` (length `bn`) in a single pass over `b_tile`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn axpy_4row_tile(
    a0: f64,
    a1: f64,
    a2: f64,
    a3: f64,
    b_tile: &[f64],
    c0: &mut [f64],
    c1: &mut [f64],
    c2: &mut [f64],
    c3: &mut [f64],
) {
    let (bc, br) = b_tile.as_chunks::<4>();
    let (c0c, c0r) = c0.as_chunks_mut::<4>();
    let (c1c, c1r) = c1.as_chunks_mut::<4>();
    let (c2c, c2r) = c2.as_chunks_mut::<4>();
    let (c3c, c3r) = c3.as_chunks_mut::<4>();
    for ((((b4, r0), r1), r2), r3) in bc
        .iter()
        .zip(c0c.iter_mut())
        .zip(c1c.iter_mut())
        .zip(c2c.iter_mut())
        .zip(c3c.iter_mut())
    {
        let bv0 = b4[0];
        let bv1 = b4[1];
        let bv2 = b4[2];
        let bv3 = b4[3];
        r0[0] += a0 * bv0;
        r0[1] += a0 * bv1;
        r0[2] += a0 * bv2;
        r0[3] += a0 * bv3;
        r1[0] += a1 * bv0;
        r1[1] += a1 * bv1;
        r1[2] += a1 * bv2;
        r1[3] += a1 * bv3;
        r2[0] += a2 * bv0;
        r2[1] += a2 * bv1;
        r2[2] += a2 * bv2;
        r2[3] += a2 * bv3;
        r3[0] += a3 * bv0;
        r3[1] += a3 * bv1;
        r3[2] += a3 * bv2;
        r3[3] += a3 * bv3;
    }
    for ((((&bv, r0), r1), r2), r3) in br
        .iter()
        .zip(c0r.iter_mut())
        .zip(c1r.iter_mut())
        .zip(c2r.iter_mut())
        .zip(c3r.iter_mut())
    {
        *r0 += a0 * bv;
        *r1 += a1 * bv;
        *r2 += a2 * bv;
        *r3 += a3 * bv;
    }
}

/// Pure-safe 4x4 register-blocked GEMM micro-kernel updating `C[0..4, 0..4]` across `kk..k_end`
/// in strictly ascending `k` order (zero IEEE-754 reassociation, 16 accumulators in registers).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gemm_micro_4x4(
    kk: usize,
    k_end: usize,
    sign: f64,
    a: &[f64],
    lda: usize,
    a_row0: usize,
    b: &[f64],
    ldb: usize,
    jj: usize,
    c0: &mut [f64],
    c1: &mut [f64],
    c2: &mut [f64],
    c3: &mut [f64],
) {
    let mut acc00 = c0[0];
    let mut acc01 = c0[1];
    let mut acc02 = c0[2];
    let mut acc03 = c0[3];
    let mut acc10 = c1[0];
    let mut acc11 = c1[1];
    let mut acc12 = c1[2];
    let mut acc13 = c1[3];
    let mut acc20 = c2[0];
    let mut acc21 = c2[1];
    let mut acc22 = c2[2];
    let mut acc23 = c2[3];
    let mut acc30 = c3[0];
    let mut acc31 = c3[1];
    let mut acc32 = c3[2];
    let mut acc33 = c3[3];
    let a_row1 = a_row0 + lda;
    let a_row2 = a_row1 + lda;
    let a_row3 = a_row2 + lda;

    for k in kk..k_end {
        let a0 = sign * a[a_row0 + k];
        let a1 = sign * a[a_row1 + k];
        let a2 = sign * a[a_row2 + k];
        let a3 = sign * a[a_row3 + k];
        let b_off = k * ldb + jj;
        let b0 = b[b_off];
        let b1 = b[b_off + 1];
        let b2 = b[b_off + 2];
        let b3 = b[b_off + 3];
        acc00 += a0 * b0;
        acc01 += a0 * b1;
        acc02 += a0 * b2;
        acc03 += a0 * b3;
        acc10 += a1 * b0;
        acc11 += a1 * b1;
        acc12 += a1 * b2;
        acc13 += a1 * b3;
        acc20 += a2 * b0;
        acc21 += a2 * b1;
        acc22 += a2 * b2;
        acc23 += a2 * b3;
        acc30 += a3 * b0;
        acc31 += a3 * b1;
        acc32 += a3 * b2;
        acc33 += a3 * b3;
    }

    c0[0] = acc00;
    c0[1] = acc01;
    c0[2] = acc02;
    c0[3] = acc03;
    c1[0] = acc10;
    c1[1] = acc11;
    c1[2] = acc12;
    c1[3] = acc13;
    c2[0] = acc20;
    c2[1] = acc21;
    c2[2] = acc22;
    c2[3] = acc23;
    c3[0] = acc30;
    c3[1] = acc31;
    c3[2] = acc32;
    c3[3] = acc33;
}

/// Cache-blocked GEMM accumulation `C += sign * A * B` on arbitrary row-major strided submatrices.
///
/// Updates `C[0..m, 0..n]` (row stride `ldc`) using `A[0..m, 0..p]` (row stride `lda`)
/// and `B[0..p, 0..n]` (row stride `ldb`), iterating `k` strictly in ascending `0..p` order
/// to preserve exact IEEE-754 summation parity with unblocked multiplication.
#[allow(clippy::too_many_arguments)]
fn gemm_blocked_strided(
    m: usize,
    p: usize,
    n: usize,
    sign: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    for ii in (0..m).step_by(GEMM_BM) {
        let i_end = (ii + GEMM_BM).min(m);
        for kk in (0..p).step_by(GEMM_BK) {
            let k_end = (kk + GEMM_BK).min(p);
            for jj in (0..n).step_by(GEMM_BN) {
                let j_end = (jj + GEMM_BN).min(n);
                let mut i = ii;
                while i + 4 <= i_end {
                    let (r0, rest) = c[i * ldc..].split_at_mut(ldc);
                    let (r1, rest) = rest.split_at_mut(ldc);
                    let (r2, rest) = rest.split_at_mut(ldc);
                    // Only slice up to j_end on row i+3 so submatrix views whose final row
                    // has length n <= ldc (e.g., LU/QR trailing updates) stay in bounds.
                    let c0 = &mut r0[jj..j_end];
                    let c1 = &mut r1[jj..j_end];
                    let c2 = &mut r2[jj..j_end];
                    let c3 = &mut rest[jj..j_end];
                    let a_row0 = i * lda;
                    let tile_n = j_end - jj;
                    let mut j_off = 0_usize;
                    while j_off + 4 <= tile_n {
                        gemm_micro_4x4(
                            kk,
                            k_end,
                            sign,
                            a,
                            lda,
                            a_row0,
                            b,
                            ldb,
                            jj + j_off,
                            &mut c0[j_off..j_off + 4],
                            &mut c1[j_off..j_off + 4],
                            &mut c2[j_off..j_off + 4],
                            &mut c3[j_off..j_off + 4],
                        );
                        j_off += 4;
                    }
                    if j_off < tile_n {
                        let a_row1 = a_row0 + lda;
                        let a_row2 = a_row1 + lda;
                        let a_row3 = a_row2 + lda;
                        let c0_t = &mut c0[j_off..];
                        let c1_t = &mut c1[j_off..];
                        let c2_t = &mut c2[j_off..];
                        let c3_t = &mut c3[j_off..];
                        for k in kk..k_end {
                            let a0 = sign * a[a_row0 + k];
                            let a1 = sign * a[a_row1 + k];
                            let a2 = sign * a[a_row2 + k];
                            let a3 = sign * a[a_row3 + k];
                            if a0 == 0.0 && a1 == 0.0 && a2 == 0.0 && a3 == 0.0 {
                                continue;
                            }
                            let b_tile = &b[k * ldb + jj + j_off..k * ldb + j_end];
                            axpy_4row_tile(a0, a1, a2, a3, b_tile, c0_t, c1_t, c2_t, c3_t);
                        }
                    }
                    i += 4;
                }
                while i < i_end {
                    let c_tile = &mut c[i * ldc + jj..i * ldc + j_end];
                    let a_row = i * lda;
                    for k in kk..k_end {
                        let a_ik = sign * a[a_row + k];
                        if a_ik == 0.0 {
                            continue;
                        }
                        let b_tile = &b[k * ldb + jj..k * ldb + j_end];
                        axpy_unrolled(a_ik, b_tile, c_tile);
                    }
                    i += 1;
                }
            }
        }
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

    /// Returns the transpose $A^T$, using cache-friendly 32x32 tiling when dimensions exceed 64.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        if self.rows > BLOCK_THRESHOLD || self.cols > BLOCK_THRESHOLD {
            const BT: usize = 32;
            for ii in (0..self.rows).step_by(BT) {
                let i_end = (ii + BT).min(self.rows);
                for jj in (0..self.cols).step_by(BT) {
                    let j_end = (jj + BT).min(self.cols);
                    for i in ii..i_end {
                        let src_row = i * self.cols;
                        for j in jj..j_end {
                            out.data[j * self.rows + i] = self.data[src_row + j];
                        }
                    }
                }
            }
        } else {
            for i in 0..self.rows {
                for j in 0..self.cols {
                    out.data[j * self.rows + i] = self.data[i * self.cols + j];
                }
            }
        }
        out
    }

    /// Matrix-matrix multiplication $C = A B$ using 4x-unrolled AXPY kernels for small matrices
    /// and L1/L2 cache-blocked 4-row micro-kernels when any dimension exceeds 64.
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
        if m > BLOCK_THRESHOLD || p > BLOCK_THRESHOLD || n > BLOCK_THRESHOLD {
            gemm_blocked_strided(m, p, n, 1.0, &self.data, p, &rhs.data, n, &mut out, n);
        } else {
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

        if n > BLOCK_THRESHOLD {
            // Blocked right-looking LU factorization with partial pivoting (LAPACK DGETRF).
            let mut l21_buf = vec![0.0_f64; n * PANEL_NB];
            let mut u12_buf = vec![0.0_f64; PANEL_NB * n];
            let mut k0 = 0_usize;
            while k0 < n {
                let kb = PANEL_NB.min(n - k0);
                let k_end = k0 + kb;

                // 1. Panel factorization on columns k0..k_end with full-row pivoting.
                for j in k0..k_end {
                    let mut pivot_row = j;
                    let mut max_abs = lu[j * n + j].abs();
                    for i in (j + 1)..n {
                        let v = lu[i * n + j].abs();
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
                    if pivot_row != j {
                        pivots.swap(j, pivot_row);
                        parity = -parity;
                        let (top, bot) = lu.split_at_mut(pivot_row * n);
                        top[j * n..(j + 1) * n].swap_with_slice(&mut bot[..n]);
                    }
                    let diag = lu[j * n + j];
                    let (head, tail) = lu.split_at_mut((j + 1) * n);
                    let pivot_panel = &head[j * n + (j + 1)..j * n + k_end];
                    for row_i in tail.chunks_exact_mut(n) {
                        let factor = row_i[j] / diag;
                        row_i[j] = factor;
                        if factor != 0.0 && j + 1 < k_end {
                            axpy_unrolled(-factor, pivot_panel, &mut row_i[(j + 1)..k_end]);
                        }
                    }
                }

                if k_end < n {
                    let n_trail = n - k_end;
                    // 2. Solve unit lower triangular L11 * U12 = A12 for trailing columns k_end..n.
                    for i in (k0 + 1)..k_end {
                        let (top, bot) = lu.split_at_mut(i * n);
                        let (l_part, u_row_i) = bot[..n].split_at_mut(k_end);
                        for p in k0..i {
                            let l_ip = l_part[p];
                            if l_ip != 0.0 {
                                let u_row_p = &top[p * n + k_end..p * n + n];
                                axpy_unrolled(-l_ip, u_row_p, u_row_i);
                            }
                        }
                    }

                    // 3. Trailing Schur-complement update A22 -= L21 * U12 via L1-blocked GEMM.
                    let m_trail = n - k_end;
                    for i_loc in 0..m_trail {
                        let src = &lu[(k_end + i_loc) * n + k0..(k_end + i_loc) * n + k_end];
                        l21_buf[i_loc * kb..(i_loc + 1) * kb].copy_from_slice(src);
                    }
                    for p_loc in 0..kb {
                        let src = &lu[(k0 + p_loc) * n + k_end..(k0 + p_loc) * n + n];
                        u12_buf[p_loc * n_trail..(p_loc + 1) * n_trail].copy_from_slice(src);
                    }
                    gemm_blocked_strided(
                        m_trail,
                        kb,
                        n_trail,
                        -1.0,
                        &l21_buf[..m_trail * kb],
                        kb,
                        &u12_buf[..kb * n_trail],
                        n_trail,
                        &mut lu[k_end * n + k_end..],
                        n,
                    );
                }
                k0 = k_end;
            }
        } else {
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

        if n > BLOCK_THRESHOLD {
            // Copy lower triangle of A into `lower` for in-place blocked right-looking Cholesky (LAPACK DPOTRF).
            for i in 0..n {
                lower[i * n..i * n + i + 1].copy_from_slice(&data[i * n..i * n + i + 1]);
            }
            let mut k0 = 0_usize;
            while k0 < n {
                let kb = PANEL_NB.min(n - k0);
                let k_end = k0 + kb;

                // 1. Unblocked Cholesky on diagonal kb x kb block L11.
                for i in k0..k_end {
                    for j in k0..=i {
                        let sum = lower[i * n + j]
                            - dot_unrolled(
                                &lower[i * n + k0..i * n + j],
                                &lower[j * n + k0..j * n + j],
                            );
                        if i == j {
                            if !sum.is_finite() || sum <= 0.0 {
                                return Err(EpidemicError::SingularMatrix {
                                    context:
                                        "CholeskyDecomposition::factorize (not positive definite)",
                                });
                            }
                            lower[i * n + j] = sum.sqrt();
                        } else {
                            lower[i * n + j] = sum / lower[j * n + j];
                        }
                    }
                }

                // 2. Panel triangular solve L21 * L11^T = A21 for rows k_end..n.
                if k_end < n {
                    for i in k_end..n {
                        for j in k0..k_end {
                            let sum = lower[i * n + j]
                                - dot_unrolled(
                                    &lower[i * n + k0..i * n + j],
                                    &lower[j * n + k0..j * n + j],
                                );
                            lower[i * n + j] = sum / lower[j * n + j];
                        }
                    }

                    // 3. Tiled lower-triangular symmetric rank-k update A22 -= L21 * L21^T.
                    const SYRK_TILE: usize = 32;
                    let mut ii = k_end;
                    while ii < n {
                        let i_end = (ii + SYRK_TILE).min(n);
                        let mut jj = k_end;
                        while jj < i_end {
                            let j_end = (jj + SYRK_TILE).min(i_end);
                            if jj + SYRK_TILE <= ii {
                                // Strictly off-diagonal tile: 4x4 register-blocked SYRK micro-kernel.
                                let mut i = ii;
                                while i + 4 <= i_end {
                                    let mut j = jj;
                                    while j + 4 <= j_end {
                                        let mut acc = [[0.0_f64; 4]; 4];
                                        for p in k0..k_end {
                                            let li0 = lower[i * n + p];
                                            let li1 = lower[(i + 1) * n + p];
                                            let li2 = lower[(i + 2) * n + p];
                                            let li3 = lower[(i + 3) * n + p];
                                            let lj0 = lower[j * n + p];
                                            let lj1 = lower[(j + 1) * n + p];
                                            let lj2 = lower[(j + 2) * n + p];
                                            let lj3 = lower[(j + 3) * n + p];
                                            acc[0][0] += li0 * lj0;
                                            acc[0][1] += li0 * lj1;
                                            acc[0][2] += li0 * lj2;
                                            acc[0][3] += li0 * lj3;
                                            acc[1][0] += li1 * lj0;
                                            acc[1][1] += li1 * lj1;
                                            acc[1][2] += li1 * lj2;
                                            acc[1][3] += li1 * lj3;
                                            acc[2][0] += li2 * lj0;
                                            acc[2][1] += li2 * lj1;
                                            acc[2][2] += li2 * lj2;
                                            acc[2][3] += li2 * lj3;
                                            acc[3][0] += li3 * lj0;
                                            acc[3][1] += li3 * lj1;
                                            acc[3][2] += li3 * lj2;
                                            acc[3][3] += li3 * lj3;
                                        }
                                        for (di, acc_row) in acc.iter().enumerate() {
                                            let row_off = (i + di) * n + j;
                                            lower[row_off] -= acc_row[0];
                                            lower[row_off + 1] -= acc_row[1];
                                            lower[row_off + 2] -= acc_row[2];
                                            lower[row_off + 3] -= acc_row[3];
                                        }
                                        j += 4;
                                    }
                                    while j < j_end {
                                        for di in 0..4 {
                                            let r = i + di;
                                            let d = dot_unrolled(
                                                &lower[r * n + k0..r * n + k_end],
                                                &lower[j * n + k0..j * n + k_end],
                                            );
                                            lower[r * n + j] -= d;
                                        }
                                        j += 1;
                                    }
                                    i += 4;
                                }
                                while i < i_end {
                                    for j in jj..j_end {
                                        let d = dot_unrolled(
                                            &lower[i * n + k0..i * n + k_end],
                                            &lower[j * n + k0..j * n + k_end],
                                        );
                                        lower[i * n + j] -= d;
                                    }
                                    i += 1;
                                }
                            } else {
                                // Diagonal or straddling tile: update lower triangle j <= i only.
                                for i in ii..i_end {
                                    let j_lim = j_end.min(i + 1);
                                    for j in jj..j_lim {
                                        let d = dot_unrolled(
                                            &lower[i * n + k0..i * n + k_end],
                                            &lower[j * n + k0..j * n + k_end],
                                        );
                                        lower[i * n + j] -= d;
                                    }
                                }
                            }
                            jj = j_end;
                        }
                        ii = i_end;
                    }
                }
                k0 = k_end;
            }
        } else {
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

    if m > BLOCK_THRESHOLD && n > BLOCK_THRESHOLD {
        // Blocked Compact-WY Householder QR (Schreiber & Van Loan 1989 / LAPACK DGEQRF):
        // Factorizes panels of width PANEL_NB into Q_panel = I - Y T Y^T and applies
        // Q_panel^T = I - Y T^T Y^T to the trailing matrix via cache-blocked Level-3 GEMM.
        let mut y_panel = vec![0.0_f64; m * PANEL_NB];
        let mut t_mat = vec![0.0_f64; PANEL_NB * PANEL_NB];
        let mut z_vec = vec![0.0_f64; PANEL_NB];
        let mut w_panel = vec![0.0_f64; PANEL_NB];
        let mut w_trail = vec![0.0_f64; PANEL_NB * n];
        let mut w2_trail = vec![0.0_f64; PANEL_NB * n];

        let mut k0 = 0_usize;
        while k0 < n {
            let kb = PANEL_NB.min(n - k0);
            let k_end = k0 + kb;
            let m_panel = m - k0;

            y_panel[..m_panel * kb].fill(0.0);
            t_mat[..kb * kb].fill(0.0);

            for j_loc in 0..kb {
                let k = k0 + j_loc;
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
                let v0_raw = x0_scaled - alpha_scaled;
                if v0_raw == 0.0 {
                    r[k * n + k] = alpha_scaled * col_scale;
                    continue;
                }
                let inv_v0 = 1.0 / v0_raw;
                y_panel[j_loc * kb + j_loc] = 1.0;
                let mut u_norm_sq = 1.0_f64;
                for i_loc in (j_loc + 1)..m_panel {
                    let u_i = (r[(k0 + i_loc) * n + k] * inv_scale) * inv_v0;
                    y_panel[i_loc * kb + j_loc] = u_i;
                    u_norm_sq += u_i * u_i;
                }
                let tau = 2.0 / u_norm_sq;
                r[k * n + k] = alpha_scaled * col_scale;
                for i in (k + 1)..m {
                    r[i * n + k] = 0.0;
                }

                // Apply reflector to remaining panel columns (k+1)..k_end in row-major order.
                let rem_cols = k_end - (k + 1);
                if rem_cols > 0 {
                    w_panel[..rem_cols].copy_from_slice(&r[k * n + (k + 1)..k * n + k_end]);
                    for i_loc in (j_loc + 1)..m_panel {
                        let u_i = y_panel[i_loc * kb + j_loc];
                        if u_i != 0.0 {
                            let row = &r[(k0 + i_loc) * n + (k + 1)..(k0 + i_loc) * n + k_end];
                            axpy_unrolled(u_i, row, &mut w_panel[..rem_cols]);
                        }
                    }
                    axpy_unrolled(
                        -tau,
                        &w_panel[..rem_cols],
                        &mut r[k * n + (k + 1)..k * n + k_end],
                    );
                    for i_loc in (j_loc + 1)..m_panel {
                        let u_i = y_panel[i_loc * kb + j_loc];
                        if u_i != 0.0 {
                            let row = &mut r[(k0 + i_loc) * n + (k + 1)..(k0 + i_loc) * n + k_end];
                            axpy_unrolled(-tau * u_i, &w_panel[..rem_cols], row);
                        }
                    }
                }

                // Apply reflector to rhs[k..m].
                let mut dot_b = rhs[k];
                for i_loc in (j_loc + 1)..m_panel {
                    dot_b += y_panel[i_loc * kb + j_loc] * rhs[k0 + i_loc];
                }
                let scale_b = tau * dot_b;
                rhs[k] -= scale_b;
                for i_loc in (j_loc + 1)..m_panel {
                    rhs[k0 + i_loc] -= scale_b * y_panel[i_loc * kb + j_loc];
                }

                // Update column j_loc of upper triangular T (DLARFT).
                t_mat[j_loc * kb + j_loc] = tau;
                if j_loc > 0 {
                    z_vec[..j_loc].fill(0.0);
                    for i_loc in j_loc..m_panel {
                        let u_i = y_panel[i_loc * kb + j_loc];
                        if u_i != 0.0 {
                            axpy_unrolled(
                                -tau * u_i,
                                &y_panel[i_loc * kb..i_loc * kb + j_loc],
                                &mut z_vec[..j_loc],
                            );
                        }
                    }
                    for p in 0..j_loc {
                        t_mat[p * kb + j_loc] =
                            dot_unrolled(&t_mat[p * kb + p..p * kb + j_loc], &z_vec[p..j_loc]);
                    }
                }
            }

            // Apply block reflector Q_panel^T = I - Y T^T Y^T to trailing columns R[k0..m, k_end..n].
            if k_end < n {
                let n_trail = n - k_end;
                let w_slice = &mut w_trail[..kb * n_trail];
                let w2_slice = &mut w2_trail[..kb * n_trail];
                w_slice.fill(0.0);

                // 1. W = Y^T * R_trail (kb x n_trail), cache-tiled over trailing columns.
                for jj in (0..n_trail).step_by(GEMM_BN) {
                    let j_end = (jj + GEMM_BN).min(n_trail);
                    for i_loc in 0..m_panel {
                        let r_tile =
                            &r[(k0 + i_loc) * n + k_end + jj..(k0 + i_loc) * n + k_end + j_end];
                        let y_row = &y_panel[i_loc * kb..(i_loc + 1) * kb];
                        for (p, &y_ip) in y_row.iter().enumerate() {
                            if y_ip != 0.0 {
                                axpy_unrolled(
                                    y_ip,
                                    r_tile,
                                    &mut w_slice[p * n_trail + jj..p * n_trail + j_end],
                                );
                            }
                        }
                    }
                }

                // 2. W2 = T^T * W (kb x n_trail); T is upper triangular so T^T is lower triangular.
                w2_slice.fill(0.0);
                for p in 0..kb {
                    let w2_row = &mut w2_slice[p * n_trail..(p + 1) * n_trail];
                    for q in 0..=p {
                        let t_qp = t_mat[q * kb + p];
                        if t_qp != 0.0 {
                            axpy_unrolled(t_qp, &w_slice[q * n_trail..(q + 1) * n_trail], w2_row);
                        }
                    }
                }

                // 3. R_trail -= Y * W2 via L1-blocked 4-row GEMM.
                gemm_blocked_strided(
                    m_panel,
                    kb,
                    n_trail,
                    -1.0,
                    &y_panel[..m_panel * kb],
                    kb,
                    w2_slice,
                    n_trail,
                    &mut r[k0 * n + k_end..],
                    n,
                );
            }

            k0 = k_end;
        }
    } else {
        // Row-major sequential Householder QR for matrices with m <= 64 or n <= 64.
        let mut w_row = vec![0.0_f64; n];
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

            // Apply reflector to remaining columns of R in sequential row-major order.
            r[k * n + k] = alpha_scaled * col_scale;
            let rem_cols = n - (k + 1);
            if rem_cols > 0 {
                let w = &mut w_row[..rem_cols];
                for (wj, &rkj) in w.iter_mut().zip(r[k * n + (k + 1)..(k + 1) * n].iter()) {
                    *wj = v0 * rkj;
                }
                for i in (k + 1)..m {
                    let vi = r[i * n + k];
                    if vi != 0.0 {
                        axpy_unrolled(vi, &r[i * n + (k + 1)..(i + 1) * n], w);
                    }
                }
                axpy_unrolled(-beta * v0, w, &mut r[k * n + (k + 1)..(k + 1) * n]);
                for i in (k + 1)..m {
                    let vi = r[i * n + k];
                    if vi != 0.0 {
                        axpy_unrolled(-beta * vi, w, &mut r[i * n + (k + 1)..(i + 1) * n]);
                    }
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
/// using caller-provided workspace `work` (length $\ge 2 n$) with zero heap allocations and
/// 100% row-major contiguous memory access.
fn reduce_to_hessenberg_with_work(h: &mut [f64], n: usize, work: &mut [f64]) {
    if n <= 2 {
        return;
    }
    let (v, w) = work.split_at_mut(n);
    for k in 0..(n - 2) {
        let m = n - k - 1;
        let mut scale = 0.0_f64;
        for i in (k + 1)..n {
            scale = scale.max(h[i * n + k].abs());
        }
        if scale == 0.0 {
            continue;
        }
        let inv_scale = 1.0 / scale;
        let mut norm_sq = 0.0_f64;
        for i in 0..m {
            let val = h[(k + 1 + i) * n + k] * inv_scale;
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

        // Left multiply: H[k+1..n, k..n] -= beta * v * (v^T H[k+1..n, k..n]) in row-major order.
        let cols_rem = n - k;
        let w_rem = &mut w[..cols_rem];
        w_rem.fill(0.0);
        for (i, &vi) in v.iter().enumerate().take(m) {
            if vi != 0.0 {
                let row = &h[(k + 1 + i) * n + k..(k + 1 + i) * n + n];
                axpy_unrolled(vi, row, w_rem);
            }
        }
        for (i, &vi) in v.iter().enumerate().take(m) {
            let factor = beta * vi;
            if factor != 0.0 {
                let row = &mut h[(k + 1 + i) * n + k..(k + 1 + i) * n + n];
                axpy_unrolled(-factor, w_rem, row);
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
    let mut work = vec![0.0_f64; 2 * n];
    reduce_to_hessenberg_with_work(h, n, &mut work);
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
/// Householder Hessenberg reduction, and Francis implicit double-shift QR on `h` (`n * n`),
/// using caller-provided workspace `hess_work` (length $\ge 2 n$).
pub(crate) fn spectral_radius_in_place(
    h: &mut [f64],
    n: usize,
    hess_work: &mut [f64],
) -> Result<f64> {
    if n == 0 || h.len() != n * n || hess_work.len() < 2 * n {
        return Err(EpidemicError::DimensionMismatch {
            expected: format!("{n}x{n} flat matrix and workspace >= {}", 2 * n),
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

/// 4-row register-blocked matrix-vector dot product kernel computing `[r0·x, r1·x, r2·x, r3·x]`
/// in a single pass over `x`, loading each 4-element chunk of `x` once for all 4 rows while
/// preserving the exact bit-for-bit `(acc0 + acc1) + (acc2 + acc3)` reduction tree of [`dot_unrolled`].
#[inline]
pub(crate) fn dot_4rows_unrolled(
    r0: &[f64],
    r1: &[f64],
    r2: &[f64],
    r3: &[f64],
    x: &[f64],
) -> [f64; 4] {
    let n = x
        .len()
        .min(r0.len())
        .min(r1.len())
        .min(r2.len())
        .min(r3.len());
    let (xc, xr) = x[..n].as_chunks::<4>();
    let (c0, r0_rem) = r0[..n].as_chunks::<4>();
    let (c1, r1_rem) = r1[..n].as_chunks::<4>();
    let (c2, r2_rem) = r2[..n].as_chunks::<4>();
    let (c3, r3_rem) = r3[..n].as_chunks::<4>();
    let (mut a00, mut a01, mut a02, mut a03) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut a10, mut a11, mut a12, mut a13) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut a20, mut a21, mut a22, mut a23) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut a30, mut a31, mut a32, mut a33) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for ((((x4, v0), v1), v2), v3) in xc
        .iter()
        .zip(c0.iter())
        .zip(c1.iter())
        .zip(c2.iter())
        .zip(c3.iter())
    {
        let x0 = x4[0];
        let x1 = x4[1];
        let x2 = x4[2];
        let x3 = x4[3];
        a00 += v0[0] * x0;
        a01 += v0[1] * x1;
        a02 += v0[2] * x2;
        a03 += v0[3] * x3;
        a10 += v1[0] * x0;
        a11 += v1[1] * x1;
        a12 += v1[2] * x2;
        a13 += v1[3] * x3;
        a20 += v2[0] * x0;
        a21 += v2[1] * x1;
        a22 += v2[2] * x2;
        a23 += v2[3] * x3;
        a30 += v3[0] * x0;
        a31 += v3[1] * x1;
        a32 += v3[2] * x2;
        a33 += v3[3] * x3;
    }
    let mut s0 = (a00 + a01) + (a02 + a03);
    let mut s1 = (a10 + a11) + (a12 + a13);
    let mut s2 = (a20 + a21) + (a22 + a23);
    let mut s3 = (a30 + a31) + (a32 + a33);
    for ((((xv, v0), v1), v2), v3) in xr
        .iter()
        .zip(r0_rem.iter())
        .zip(r1_rem.iter())
        .zip(r2_rem.iter())
        .zip(r3_rem.iter())
    {
        let xi = *xv;
        s0 += v0 * xi;
        s1 += v1 * xi;
        s2 += v2 * xi;
        s3 += v3 * xi;
    }
    [s0, s1, s2, s3]
}

/// Computes `y = A * x` (row-major `n x n` matrix `a`) using 4-row register-blocked dot products,
/// preserving bit-for-bit parity with row-by-row [`dot_unrolled`].
#[inline]
pub(crate) fn matvec_4row_unrolled(a: &[f64], n: usize, x: &[f64], y: &mut [f64]) {
    let mut row = 0_usize;
    while row + 4 <= n {
        let base = row * n;
        let out4 = dot_4rows_unrolled(
            &a[base..base + n],
            &a[base + n..base + 2 * n],
            &a[base + 2 * n..base + 3 * n],
            &a[base + 3 * n..base + 4 * n],
            x,
        );
        y[row] = out4[0];
        y[row + 1] = out4[1];
        y[row + 2] = out4[2];
        y[row + 3] = out4[3];
        row += 4;
    }
    while row < n {
        y[row] = dot_unrolled(&a[row * n..(row + 1) * n], x);
        row += 1;
    }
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

/// Computes exact finite-checked `(mean, sample_std)` via two-pass 4x-unrolled accumulation
/// (zero inner-loop divisions), falling back to [`WelfordStats`] when magnitudes exceed `1e150`.
pub(crate) fn mean_sample_std_unrolled(samples: &[f64]) -> Result<(f64, f64)> {
    let n = samples.len();
    if n == 0 {
        return Err(EpidemicError::InvalidParameter {
            name: "samples",
            value: 0.0,
            reason: "mean_sample_std_unrolled requires at least one sample",
        });
    }
    let (chunks, rem) = samples.as_chunks::<4>();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut fin_ok = true;
    for c in chunks {
        fin_ok &= c[0].is_finite() & c[1].is_finite() & c[2].is_finite() & c[3].is_finite();
        s0 += c[0];
        s1 += c[1];
        s2 += c[2];
        s3 += c[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for &v in rem {
        fin_ok &= v.is_finite();
        sum += v;
    }
    if !fin_ok {
        return Err(EpidemicError::NonFiniteValue {
            context: "mean_sample_std_unrolled",
        });
    }
    if n == 1 {
        return Ok((samples[0], 0.0));
    }
    let mean = sum / (n as f64);
    if !mean.is_finite() || mean.abs() > 1e150 {
        let mut stats = WelfordStats::new();
        for &x in samples {
            stats.push(x)?;
        }
        return Ok((
            stats.mean().unwrap_or(0.0),
            stats.sample_std().unwrap_or(0.0),
        ));
    }
    let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for c in chunks {
        let d0 = c[0] - mean;
        let d1 = c[1] - mean;
        let d2 = c[2] - mean;
        let d3 = c[3] - mean;
        q0 += d0 * d0;
        q1 += d1 * d1;
        q2 += d2 * d2;
        q3 += d3 * d3;
    }
    let mut m2 = (q0 + q1) + (q2 + q3);
    for &v in rem {
        let d = v - mean;
        m2 += d * d;
    }
    if !m2.is_finite() {
        let mut stats = WelfordStats::new();
        for &x in samples {
            stats.push(x)?;
        }
        return Ok((
            stats.mean().unwrap_or(0.0),
            stats.sample_std().unwrap_or(0.0),
        ));
    }
    Ok((mean, (m2 / ((n - 1) as f64)).sqrt()))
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

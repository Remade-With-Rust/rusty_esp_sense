//! The readout: ridge regression, closed form. Fitting it is the
//! calibration.
//!
//! Features are standardised per column over the calibration data, the
//! targets centred, and `(ZᵀZ + λI) β = ZᵀY` solved by Cholesky with
//! `λ = alpha · n`. The Gram matrix is a candle matmul in f64; the solve is
//! written here, because candle has no linear solve and a `D × D` system
//! for `D` in the low thousands is milliseconds of plain loops.
//! Classification is the same fit on `±1` one-hot targets.

use candle_core::{DType, Device, Tensor};

use crate::prof::{self, Counter, Stage};

/// Per-column mean and standard deviation.
#[derive(Debug, Clone, PartialEq)]
pub struct Standardize {
    /// Column means.
    pub mean: Vec<f32>,
    /// Column standard deviations; a constant column's is 1.
    pub std: Vec<f32>,
}

impl Standardize {
    /// The statistics of `x` (`[n, d]`).
    ///
    /// # Errors
    ///
    /// A tensor error when `x` is not two-dimensional.
    pub fn fit(x: &Tensor) -> crate::Result<Self> {
        let _g = prof::scope(Stage::InputStd);
        let (_, d) = x.dims2()?;
        let v: Vec<f32> = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        Ok(Self::of(v.chunks_exact(d.max(1)), d))
    }

    /// The statistics of `rows` where they lie, each `d` wide: no stacked
    /// copy is needed to fit.
    pub fn of_rows<R: AsRef<[f32]>>(rows: &[R], d: usize) -> Self {
        let _g = prof::scope(Stage::InputStd);
        Self::of(rows.iter().map(AsRef::as_ref), d)
    }

    /// `rows` stacked into one `[n, d]` tensor and standardised: each row
    /// copied in and standardised while it is in cache -- the same two f32
    /// operations per element as [`Standardize::apply`] on a stacked copy,
    /// without the stacked copy.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Input`] when a row is not this width.
    pub fn stack_apply<R: AsRef<[f32]>>(&self, rows: &[R]) -> crate::Result<Tensor> {
        let _g = prof::scope(Stage::Stack);
        let d = self.mean.len();
        prof::add(Counter::StackBytes, (rows.len() * d * 4) as u64);
        prof::add(Counter::TensorBuilds, 1);
        if rows.iter().any(|w| w.as_ref().len() != d) {
            return Err(crate::Error::Input(format!(
                "a window is not {d} values wide"
            )));
        }
        let mut v: Vec<f32> = Vec::with_capacity(rows.len() * d);
        for r in rows {
            let at = v.len();
            v.extend_from_slice(r.as_ref());
            self.apply_in_place(&mut v[at..]);
        }
        Ok(Tensor::from_vec(v, (rows.len(), d), &Device::Cpu)?)
    }

    /// The statistics of `rows`, each `d` wide, in order.
    fn of<'a, I: Iterator<Item = &'a [f32]> + Clone>(rows: I, d: usize) -> Self {
        // Column sums in f64, row by row, streamed from the f32 values: no
        // f64 copy of the input, no deviations tensor, no squares tensor.
        let n = rows.clone().count();
        let nf = n as f64;
        let mut mean = vec![0f64; d];
        for row in rows.clone() {
            widen_add(&mut mean, row);
        }
        for m in &mut mean {
            *m /= nf;
        }
        let mut var = vec![0f64; d];
        for row in rows {
            widen_add_squared_deviations(&mut var, row, &mean);
        }
        for s in &mut var {
            *s /= nf;
        }
        Standardize {
            mean: mean.iter().map(|&m| m as f32).collect(),
            std: var
                .iter()
                .map(|&v| if v > 1e-12 { v.sqrt() as f32 } else { 1.0 })
                .collect(),
        }
    }

    /// `(x - mean) / std`, for an `[n, d]` tensor.
    ///
    /// One pass into one buffer: the same two `f32` operations per element,
    /// in the same order, as the broadcast subtract and divide it replaces --
    /// which built a mean tensor, a std tensor and an intermediate of the
    /// whole input on every call.
    ///
    /// # Errors
    ///
    /// A tensor error when `x`'s width is not this one's.
    pub fn apply(&self, x: &Tensor) -> crate::Result<Tensor> {
        let _g = prof::scope(Stage::InputStd);
        let (n, d) = x.dims2()?;
        if d != self.mean.len() {
            return Err(crate::Error::Input(format!(
                "standardise: {d} columns, fitted on {}",
                self.mean.len()
            )));
        }
        // Read `x` where it lies and write each value once: a copy out and
        // a second pass over the copy did the same.
        let v = crate::host::with_f32(x, |x| {
            let mut v = Vec::with_capacity(x.len());
            for row in x.chunks_exact(d.max(1)) {
                extend_standardized(&mut v, row, &self.mean, &self.std);
            }
            v
        })?;
        Ok(Tensor::from_vec(v, (n, d), &Device::Cpu)?)
    }

    /// `(e - mean) / std` over `v`, row-major at this width.
    fn apply_in_place(&self, v: &mut [f32]) {
        for row in v.chunks_exact_mut(self.mean.len().max(1)) {
            for ((e, &m), &s) in row.iter_mut().zip(&self.mean).zip(&self.std) {
                *e = (*e - m) / s;
            }
        }
    }
}

/// Append `(row[c] - mean[c]) / std[c]`, in f32.
#[inline(never)]
fn extend_standardized(out: &mut Vec<f32>, row: &[f32], mean: &[f32], std: &[f32]) {
    out.extend(
        row.iter()
            .zip(mean)
            .zip(std)
            .map(|((&e, &m), &s)| (e - m) / s),
    );
}

/// Append `(row[c] - mean[c]) / std[c]` in f32, widened to f64 -- exactly
/// what standardising in f32 and then converting the tensor gave.
#[inline(never)]
fn extend_standardized_f64(out: &mut Vec<f64>, row: &[f32], mean: &[f32], std: &[f32]) {
    out.extend(
        row.iter()
            .zip(mean)
            .zip(std)
            .map(|((&e, &m), &s)| f64::from((e - m) / s)),
    );
}

/// `acc[c] += row[c] as f64`, every column's accumulator side by side --
/// each still summed over rows in order. Its own frame so the slices arrive
/// as non-aliasing parameters and the loop vectorises; inlined into
/// [`Standardize::fit`] it stayed scalar (the census, as for `wander`).
#[inline(never)]
fn widen_add(acc: &mut [f64], row: &[f32]) {
    for (a, &e) in acc.iter_mut().zip(row) {
        *a += f64::from(e);
    }
}

/// `acc[c] += (row[c] as f64 - mean[c])²`, as [`widen_add`].
#[inline(never)]
fn widen_add_squared_deviations(acc: &mut [f64], row: &[f32], mean: &[f64]) {
    for ((a, &e), &m) in acc.iter_mut().zip(row).zip(mean) {
        let dev = f64::from(e) - m;
        *a += dev * dev;
    }
}

/// A fitted ridge readout.
#[derive(Debug, Clone, PartialEq)]
pub struct Ridge {
    /// How the features were standardised.
    pub norm: Standardize,
    /// `d × k`, row-major.
    pub beta: Vec<f32>,
    /// The targets' means, `k`.
    pub intercept: Vec<f32>,
    /// Outputs.
    pub outputs: usize,
}

impl Ridge {
    /// Fit `y` (`n × k`, row-major) from `phi` (`[n, d]`).
    ///
    /// # Errors
    ///
    /// [`crate::Error::Input`] when the shapes disagree or the system is not
    /// positive definite (which `alpha > 0` prevents); a tensor error
    /// otherwise.
    pub fn fit(phi: &Tensor, y: &[f32], outputs: usize, alpha: f64) -> crate::Result<Self> {
        let (n, d) = phi.dims2()?;
        if n == 0 || outputs == 0 || y.len() != n * outputs {
            return Err(crate::Error::Input(format!(
                "ridge: {n} rows, {} targets for {outputs} outputs",
                y.len()
            )));
        }
        // Statistics from the features where they lie, then each value
        // standardised in f32 and widened straight into the f64 buffer the
        // Gram reads: no f32 copy, no second f32 pass, no conversion pass.
        let (norm, z) = crate::host::with_f32(phi, |v| {
            let norm = {
                let _g = prof::scope(Stage::InputStd);
                Standardize::of(v.chunks_exact(d.max(1)), d)
            };
            let _g = prof::scope(Stage::RidgeStd);
            let mut z: Vec<f64> = Vec::with_capacity(v.len());
            for row in v.chunks_exact(d.max(1)) {
                extend_standardized_f64(&mut z, row, &norm.mean, &norm.std);
            }
            (norm, z)
        })?;
        let z = Tensor::from_vec(z, (n, d), &Device::Cpu)?;
        let intercept: Vec<f64> = (0..outputs)
            .map(|j| (0..n).map(|i| f64::from(y[i * outputs + j])).sum::<f64>() / n as f64)
            .collect();
        let yc: Vec<f64> = (0..n * outputs)
            .map(|k| f64::from(y[k]) - intercept[k % outputs])
            .collect();
        let yc = Tensor::from_vec(yc, (n, outputs), &Device::Cpu)?;
        // The Gram matrix and the factor's packed panel come from this
        // thread's scratch and go back to it, so a fit that follows another
        // on the same thread (one thread, or --fit-jobs) reuses them instead
        // of taking fresh pages from the OS. Taken out for the duration, not
        // borrowed: a fit waiting inside a multiply can have another fit
        // stolen onto this thread, and that one simply finds it empty.
        let mut scratch = SCRATCH.with(|c| c.take());
        let solved = (|| {
            let (gram, pack) = (&mut scratch.gram, &mut scratch.pack);
            let rhs = {
                let _g = prof::scope(Stage::Gram);
                prof::add(Counter::GramMacs, (n * d * outputs) as u64);
                // The transposed VIEW: the multiply reads it by stride, so
                // the full transposed copy `.contiguous()` made is not needed.
                let zt = z.t()?;
                lower_gram(&zt, &z, d, gram)?;
                let rhs: Vec<f64> = zt.matmul(&yc)?.flatten_all()?.to_vec1()?;
                rhs
            };
            let lambda = alpha * n as f64;
            for i in 0..d {
                gram[i * d + i] += lambda;
            }
            cholesky_solve_with(gram, d, &rhs, outputs, pack)
                .ok_or_else(|| crate::Error::Input("ridge: not positive definite".into()))
        })();
        SCRATCH.with(|c| c.set(scratch));
        let beta = solved?;
        Ok(Ridge {
            norm,
            beta: beta.iter().map(|&b| b as f32).collect(),
            intercept: intercept.iter().map(|&m| m as f32).collect(),
            outputs,
        })
    }

    /// The readout's outputs for `phi` (`[n, d]`), `[n, k]`.
    ///
    /// # Errors
    ///
    /// A tensor error when `phi`'s width is not the fitted one.
    pub fn predict(&self, phi: &Tensor) -> crate::Result<Tensor> {
        let z = self.norm.apply(&phi.to_dtype(DType::F32)?)?;
        self.predict_standardised(&z)
    }

    /// [`Ridge::predict`] for features the caller alone holds: they are
    /// standardised in their own buffer, not copied into a second one.
    pub(crate) fn predict_owned(&self, phi: Tensor) -> crate::Result<Tensor> {
        let z = if phi.dtype() == DType::F32 && phi.is_contiguous() {
            let _g = prof::scope(Stage::InputStd);
            crate::host::rewrite_f32(&phi, |v| self.norm.apply_in_place(v))?;
            phi
        } else {
            self.norm.apply(&phi.to_dtype(DType::F32)?)?
        };
        self.predict_standardised(&z)
    }

    fn predict_standardised(&self, z: &Tensor) -> crate::Result<Tensor> {
        let _g = prof::scope(Stage::Predict);
        prof::add(Counter::TensorBuilds, 2);
        prof::add(
            Counter::PredictMacs,
            (z.dim(0)? * self.norm.mean.len() * self.outputs) as u64,
        );
        let d = self.norm.mean.len();
        let beta = Tensor::from_slice(&self.beta, (d, self.outputs), &Device::Cpu)?;
        let icpt = Tensor::from_slice(&self.intercept, self.outputs, &Device::Cpu)?;
        Ok(z.matmul(&beta)?.broadcast_add(&icpt)?)
    }
}

/// Rows of `ZᵀZ` computed per panel: GRAM_PANEL rows of `Zᵀ` against only
/// the columns up to the panel's end. The Cholesky reads the lower triangle
/// alone, so the rest of the square is never computed; it stays zero.
const GRAM_PANEL: usize = 128;

/// A fit's reusable buffers: the Gram matrix and the factor's packed panel.
#[derive(Default)]
struct FitScratch {
    gram: Vec<f64>,
    pack: Vec<[f64; PANEL]>,
}

thread_local! {
    static SCRATCH: core::cell::Cell<FitScratch> = core::cell::Cell::new(FitScratch::default());
}

fn lower_gram(zt: &Tensor, z: &Tensor, d: usize, gram: &mut Vec<f64>) -> crate::Result<()> {
    // Every entry starts at zero, as a fresh `vec![0; d * d]` did.
    gram.clear();
    gram.resize(d * d, 0.0);
    let mut r0 = 0;
    while r0 < d {
        let r1 = (r0 + GRAM_PANEL).min(d);
        prof::add(Counter::GramMacs, (z.dim(0)? * (r1 - r0) * r1) as u64);
        let block = zt.narrow(0, r0, r1 - r0)?.matmul(&z.narrow(1, 0, r1)?)?;
        // Placed straight from the product's own buffer: copying it out
        // first (to_vec1) made every panel twice.
        crate::host::with_values(&block, |block: &[f64]| {
            for (row, src) in gram[r0 * d..r1 * d]
                .chunks_exact_mut(d)
                .zip(block.chunks_exact(r1))
            {
                row[..r1].copy_from_slice(src);
            }
        })?;
        r0 = r1;
    }
    Ok(())
}

/// Solve `A X = B` for symmetric positive definite `A` (`d × d`, row-major,
/// overwritten with its Cholesky factor) and `B` (`d × k`). `None` when `A`
/// is not positive definite.
///
/// The kernels below are written for the vector unit and the cache, and
/// every one of them is bit-identical to the plain loops kept as
/// `tests::reference_solve` -- each sum runs in its original order; what
/// is vectorised is independent accumulators side by side, never one sum
/// reassociated.
#[cfg(test)]
fn cholesky_solve(a: &mut [f64], d: usize, b: &[f64], k: usize) -> Option<Vec<f64>> {
    cholesky_solve_with(a, d, b, k, &mut Vec::new())
}

/// [`cholesky_solve`] with the factor's packed panel in the caller's buffer.
fn cholesky_solve_with(
    a: &mut [f64],
    d: usize,
    b: &[f64],
    k: usize,
    pack: &mut Vec<[f64; PANEL]>,
) -> Option<Vec<f64>> {
    let _g = prof::scope(Stage::Cholesky);
    // Inner-loop multiply-adds, exactly: the factor's plus two triangular
    // solves per right-hand side.
    let factor: u64 = (0..d as u64).map(|j| j + (d as u64 - j - 1) * j).sum();
    prof::add(
        Counter::CholeskyMacs,
        factor + (k as u64) * (d as u64) * (d as u64).saturating_sub(1),
    );
    if !cholesky_factor_with(a, d, pack) {
        return None;
    }
    let mut x = b.to_vec();
    if k == 2 {
        solve_forward_pair(a, d, &mut x);
        solve_back_pair(a, d, &mut x);
    } else {
        for c in 0..k {
            solve_forward(a, d, &mut x, k, c);
            solve_back(a, d, &mut x, k, c);
        }
    }
    Some(x)
}

/// Columns per panel of the blocked factor, and the side of its tile.
const PANEL: usize = 16;

/// `A = L Lᵀ`, `L` in the lower triangle of `a` and, stored beside it as
/// each entry is made, `Lᵀ` in the upper (`a[j][i] = L[i][j]`, `i > j`), so
/// the back-substitutions read a row of `Lᵀ` contiguously where they walked
/// a column of `L` a row apart per element. The factor never reads the
/// upper triangle. `false` when `A` is not positive definite.
///
/// Blocked by panels of [`PANEL`] columns, for the cache: before a panel is
/// finished, the products over every earlier column are subtracted from it
/// row by row, each row's prefix streamed once against the packed panel.
/// Each entry sees exactly the subtractions of the unblocked loop in
/// exactly its order -- blocking changes only which entries are worked on
/// together.
#[cfg(test)]
fn cholesky_factor(a: &mut [f64], d: usize) -> bool {
    cholesky_factor_with(a, d, &mut Vec::new())
}

/// The factor described above, its packed panel in the caller's buffer
/// (reused fit after fit on a thread; [`cholesky_factor`] is this with a
/// fresh one).
#[inline(never)]
fn cholesky_factor_with(a: &mut [f64], d: usize, pack: &mut Vec<[f64; PANEL]>) -> bool {
    // pack[p][jj] = L[j0 + jj][p]: the panel's rows over EVERY earlier
    // column, packed so sixteen columns load side by side (16·j0 values,
    // at most 128 KiB at d = 1024: L2).
    pack.reserve(d);
    let mut j0 = 0;
    while j0 < d {
        let j1 = (j0 + PANEL).min(d);
        let w = j1 - j0;
        if j0 > 0 {
            pack.clear();
            pack.resize(j0, [0.0; PANEL]);
            for jj in 0..w {
                for (t, &v) in pack.iter_mut().zip(&a[(j0 + jj) * d..(j0 + jj) * d + j0]) {
                    t[jj] = v;
                }
            }
            for i in j0..d {
                let jn = (i + 1).min(j1) - j0;
                update_row(&mut a[i * d..i * d + j1], j0, jn, pack);
            }
        }
        if !factor_panel(a, d, j0, j1) {
            return false;
        }
        // The rows below the panel; there are none below a short one.
        if j1 < d {
            finish_rows(a, d, j0);
        }
        j0 = j1;
    }
    true
}

/// `row[j0 + jj] -= Σ_p row[p] · pack[p][jj]` over every earlier column
/// `p < j0`, in order, for `jj < jn`: sixteen independent accumulators side
/// by side, kept in registers the whole row, each subtracted exactly as the
/// unblocked loop subtracts. Lanes at or past `jn` compute and are dropped.
#[inline(never)]
fn update_row(row: &mut [f64], j0: usize, jn: usize, pack: &[[f64; PANEL]]) {
    let (prefix, panel) = row.split_at_mut(j0);
    let mut acc = [0f64; PANEL];
    acc[..jn].copy_from_slice(&panel[..jn]);
    // Four earlier columns a trip, still one after another: the loop's own
    // counting is paid once for the four.
    let (fours, packs) = (prefix.chunks_exact(4), pack.chunks_exact(4));
    let rest = fours.remainder().iter().zip(packs.remainder());
    for (xs, ts) in fours.zip(packs) {
        for (&xp, t) in xs.iter().zip(ts) {
            subtract(&mut acc, xp, t);
        }
    }
    for (&xp, t) in rest {
        subtract(&mut acc, xp, t);
    }
    panel[..jn].copy_from_slice(&acc[..jn]);
}

/// `acc[jj] -= x · t[jj]`, sixteen lanes.
#[inline(always)]
fn subtract(acc: &mut [f64; PANEL], x: f64, t: &[f64; PANEL]) {
    for (s, &y) in acc.iter_mut().zip(t) {
        *s -= x * y;
    }
}

/// Rows worked on together below a panel.
const ROWS: usize = 8;

/// The rows below the finished panel at `j0`, their products over every
/// earlier column already subtracted, turned into `L`: for each entry the
/// products over the panel's own columns in order, then the division, as
/// [`factor_panel`] does inside the panel. Eight rows at once, copied out so
/// that a column's eight entries lie side by side; an entry never reads
/// another row, so the lanes are independent.
#[inline(never)]
fn finish_rows(a: &mut [f64], d: usize, j0: usize) {
    let (done, below) = a.split_at_mut((j0 + PANEL) * d);
    let mut lower = [[0f64; PANEL]; PANEL];
    for (l, row) in lower.iter_mut().zip(done[j0 * d..].chunks_exact(d)) {
        l.copy_from_slice(&row[j0..j0 + PANEL]);
    }
    for (rows, i) in below.chunks_mut(ROWS * d).zip((j0 + PANEL..).step_by(ROWS)) {
        // tile[j][r] = row r's entry in the panel's column j. Fewer than
        // eight rows leave lanes of zeros, which are not written back.
        let mut tile = [[0f64; ROWS]; PANEL];
        for (r, row) in rows.chunks_exact(d).enumerate() {
            let row: &[f64] = &row[j0..j0 + PANEL];
            for (t, &v) in tile.iter_mut().zip(row) {
                t[r] = v;
            }
        }
        substitute(&mut tile, &lower);
        for (r, row) in rows.chunks_exact_mut(d).enumerate() {
            let row = &mut row[j0..j0 + PANEL];
            for (t, v) in tile.iter().zip(row) {
                *v = t[r];
            }
        }
        // Lᵀ in the upper triangle, the panel's rows; the last few columns
        // when fewer than eight are left.
        for (t, row) in tile.iter().zip(done[j0 * d..].chunks_exact_mut(d)) {
            match row[i..].first_chunk_mut() {
                Some(up) => *up = *t,
                None => {
                    for (up, &v) in row[i..].iter_mut().zip(t) {
                        *up = v;
                    }
                }
            }
        }
    }
}

/// `tile[j] = (tile[j] - Σ_{p < j} tile[p] · lower[j][p]) / lower[j][j]`, in
/// order, for each `j` in turn and in every lane.
#[inline(never)]
fn substitute(tile: &mut [[f64; ROWS]; PANEL], lower: &[[f64; PANEL]; PANEL]) {
    for (j, l) in lower.iter().enumerate() {
        let (done, rest) = tile.split_at_mut(j);
        let mut s = rest[0];
        for (x, &y) in done.iter().zip(l) {
            for (s, &x) in s.iter_mut().zip(x) {
                *s -= x * y;
            }
        }
        for (t, s) in rest[0].iter_mut().zip(s) {
            *t = s / l[j];
        }
    }
}

/// Finish rows and columns `from..to`: subtract the products over columns
/// `from..j` (everything before `from` was subtracted already, in order),
/// then take the root and divide. With `from = 0, to = d` this is the whole
/// unblocked factor.
#[inline(never)]
fn factor_panel(a: &mut [f64], d: usize, from: usize, to: usize) -> bool {
    for j in from..to {
        // The row's prefix as a slice: the same subtractions in the same
        // order, without a bounds check on each of two indexings per trip.
        let mut s = a[j * d + j];
        for &v in &a[j * d + from..j * d + j] {
            s -= v * v;
        }
        if s <= 0.0 || !s.is_finite() {
            return false;
        }
        let ljj = s.sqrt();
        a[j * d + j] = ljj;
        // Four rows at once: four independent accumulators, each summed in
        // its own row's order exactly as below, sharing each load of row j.
        // Vertical, not reassociated -- bit for bit the one-row loop.
        let mut i = j + 1;
        while i + 4 <= to {
            let s = {
                let rj = &a[j * d + from..j * d + j];
                let r0 = &a[i * d + from..i * d + j];
                let r1 = &a[(i + 1) * d + from..(i + 1) * d + j];
                let r2 = &a[(i + 2) * d + from..(i + 2) * d + j];
                let r3 = &a[(i + 3) * d + from..(i + 3) * d + j];
                let mut s = [
                    a[i * d + j],
                    a[(i + 1) * d + j],
                    a[(i + 2) * d + j],
                    a[(i + 3) * d + j],
                ];
                for ((((&y, &x0), &x1), &x2), &x3) in rj.iter().zip(r0).zip(r1).zip(r2).zip(r3) {
                    s[0] -= x0 * y;
                    s[1] -= x1 * y;
                    s[2] -= x2 * y;
                    s[3] -= x3 * y;
                }
                s
            };
            for (r, v) in s.iter().enumerate() {
                let l = v / ljj;
                a[(i + r) * d + j] = l;
                // Lᵀ in the upper triangle, row j: a sequential store.
                a[j * d + i + r] = l;
            }
            i += 4;
        }
        for i in i..to {
            // Both rows' prefixes as slices, zipped: the same order, no
            // bounds check per trip; the write waits until they are done.
            let s = {
                let (row_i, row_j) = (&a[i * d + from..i * d + j], &a[j * d + from..j * d + j]);
                let mut s = a[i * d + j];
                for (&x, &y) in row_i.iter().zip(row_j) {
                    s -= x * y;
                }
                s
            };
            let l = s / ljj;
            a[i * d + j] = l;
            a[j * d + i] = l;
        }
    }
    true
}

/// `L y = b` for column `c` of `x` (`d × k`), in place.
#[inline(never)]
fn solve_forward(a: &[f64], d: usize, x: &mut [f64], k: usize, c: usize) {
    for i in 0..d {
        let mut s = x[i * k + c];
        for p in 0..i {
            s -= a[i * d + p] * x[p * k + c];
        }
        x[i * k + c] = s / a[i * d + i];
    }
}

/// `L y = b` for both columns of a two-column `x` (`d × 2`) at once: two
/// independent lanes, each subtracted in its own column's order, sharing
/// each load of `L` -- and each row's pair of `x` is contiguous, so the
/// lanes load, multiply and subtract as one packed pair. Bit for bit two
/// calls of [`solve_forward`]; the two columns' back-substitutions run
/// after, as before, since a column's forward and back solves never read
/// the other column.
#[inline(never)]
fn solve_forward_pair(a: &[f64], d: usize, x: &mut [f64]) {
    for i in 0..d {
        let s = {
            let mut s = [x[2 * i], x[2 * i + 1]];
            for (&l, pair) in a[i * d..i * d + i].iter().zip(x.chunks_exact(2)) {
                s[0] -= l * pair[0];
                s[1] -= l * pair[1];
            }
            s
        };
        let dii = a[i * d + i];
        x[2 * i] = s[0] / dii;
        x[2 * i + 1] = s[1] / dii;
    }
}

/// `Lᵀ x = y` for both columns of a two-column `x` at once, as
/// [`solve_forward_pair`] does forward: bit for bit two calls of
/// [`solve_back`].
#[inline(never)]
fn solve_back_pair(a: &[f64], d: usize, x: &mut [f64]) {
    for i in (0..d).rev() {
        let s = {
            let mut s = [x[2 * i], x[2 * i + 1]];
            // Column i of L below the diagonal, read as row i of Lᵀ in the
            // upper triangle (written by the factor): contiguous, the same order.
            let column = &a[i * d + i + 1..(i + 1) * d];
            for (&l, pair) in column.iter().zip(x[2 * (i + 1)..].chunks_exact(2)) {
                s[0] -= l * pair[0];
                s[1] -= l * pair[1];
            }
            s
        };
        let dii = a[i * d + i];
        x[2 * i] = s[0] / dii;
        x[2 * i + 1] = s[1] / dii;
    }
}

/// `Lᵀ x = y` for column `c` of `x` (`d × k`), in place.
#[inline(never)]
fn solve_back(a: &[f64], d: usize, x: &mut [f64], k: usize, c: usize) {
    for i in (0..d).rev() {
        let mut s = x[i * k + c];
        // Row i of Lᵀ (written by the factor), contiguous.
        for (p, &l) in (i + 1..d).zip(&a[i * d + i + 1..(i + 1) * d]) {
            s -= l * x[p * k + c];
        }
        x[i * k + c] = s / a[i * d + i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plain loops the kernels are held to, bit for bit: the solve as it
    /// was written before any optimisation, kept as the oracle.
    /// Solve `A X = B` for symmetric positive definite `A` (`d × d`, row-major,
    /// overwritten with its Cholesky factor) and `B` (`d × k`). `None` when `A`
    /// is not positive definite.
    fn reference_solve(a: &mut [f64], d: usize, b: &[f64], k: usize) -> Option<Vec<f64>> {
        // Inner-loop multiply-adds, exactly: the factor's plus two triangular
        // solves per right-hand side.
        let factor: u64 = (0..d as u64).map(|j| j + (d as u64 - j - 1) * j).sum();
        prof::add(
            Counter::CholeskyMacs,
            factor + (k as u64) * (d as u64) * (d as u64).saturating_sub(1),
        );
        // A = L Lᵀ, L in the lower triangle.
        for j in 0..d {
            let mut s = a[j * d + j];
            for p in 0..j {
                s -= a[j * d + p] * a[j * d + p];
            }
            if s <= 0.0 || !s.is_finite() {
                return None;
            }
            let ljj = s.sqrt();
            a[j * d + j] = ljj;
            for i in j + 1..d {
                let mut s = a[i * d + j];
                for p in 0..j {
                    s -= a[i * d + p] * a[j * d + p];
                }
                a[i * d + j] = s / ljj;
            }
        }
        let mut x = b.to_vec();
        for c in 0..k {
            // L y = b
            for i in 0..d {
                let mut s = x[i * k + c];
                for p in 0..i {
                    s -= a[i * d + p] * x[p * k + c];
                }
                x[i * k + c] = s / a[i * d + i];
            }
            // Lᵀ x = y
            for i in (0..d).rev() {
                let mut s = x[i * k + c];
                for p in i + 1..d {
                    s -= a[p * d + i] * x[p * k + c];
                }
                x[i * k + c] = s / a[i * d + i];
            }
        }
        Some(x)
    }

    /// Every kernel against the oracle, bit for bit, over sizes that hit
    /// every remainder of every unrolled or blocked loop, and 1-3 columns.
    #[test]
    fn the_kernels_match_the_reference_bit_for_bit() {
        for d in (1usize..=40).chain([63, 64, 65, 127, 128, 129, 200]) {
            let mut a0 = vec![0.0f64; d * d];
            for i in 0..d {
                for j in 0..=i {
                    let v = (((i * 7919 + j * 104_729) % 997) as f64 / 997.0 - 0.5) * 0.9;
                    a0[i * d + j] = v;
                    a0[j * d + i] = v;
                }
                a0[i * d + i] += d as f64 * 0.6 + 1.0;
            }
            // Features that never fire leave whole rows and columns of signed
            // zeros under the ridge.
            let mut dead = a0.clone();
            for i in (0..d).filter(|i| i % 5 == 3) {
                for j in (0..d).filter(|&j| j != i) {
                    dead[i * d + j] = if j % 2 == 0 { 0.0 } else { -0.0 };
                    dead[j * d + i] = dead[i * d + j];
                }
            }
            for (k, a0) in [(1, &a0), (2, &a0), (3, &a0), (2, &dead)] {
                let b: Vec<f64> = (0..d * k)
                    .map(|i| ((i * 31) % 17) as f64 - 8.0 + i as f64 / 7.0)
                    .collect();
                let want = reference_solve(&mut a0.clone(), d, &b, k).expect("SPD");
                let got = cholesky_solve(&mut a0.clone(), d, &b, k).expect("SPD");
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "d {d} k {k}");
                let mut fa = a0.clone();
                let mut ra = a0.clone();
                assert!(cholesky_factor(&mut fa, d));
                let _ = reference_solve(&mut ra, d, &b, k);
                let lower = |m: &[f64]| {
                    (0..d)
                        .flat_map(|i| (0..=i).map(move |j| (i, j)))
                        .map(|(i, j)| m[i * d + j].to_bits())
                        .collect::<Vec<_>>()
                };
                assert_eq!(lower(&fa), lower(&ra), "factor, d {d}");
                for i in 0..d {
                    for j in 0..i {
                        assert_eq!(
                            fa[j * d + i].to_bits(),
                            fa[i * d + j].to_bits(),
                            "Lᵀ, d {d}"
                        );
                    }
                }
            }
        }
        // Not positive definite: refused by both.
        let mut bad = vec![1.0, 2.0, 2.0, 1.0];
        assert!(cholesky_solve(&mut bad.clone(), 2, &[1.0, 1.0], 1).is_none());
        assert!(reference_solve(&mut bad, 2, &[1.0, 1.0], 1).is_none());
    }

    /// C3's probe: the back-substitution as it was (column `i` of `L`, a
    /// row apart per element) against the contiguous walk over `Lᵀ`, which the
    /// factor now stores as it goes (no separate pass to price). Timing,
    /// best of N; not a gate (the oracle test is).
    #[test]
    #[ignore = "timing probe"]
    fn probe_back_solve_layout() {
        fn strided(a: &[f64], d: usize, x: &mut [f64]) {
            for i in (0..d).rev() {
                let mut s = [x[2 * i], x[2 * i + 1]];
                let column = a.get((i + 1) * d + i..).unwrap_or(&[]).iter().step_by(d);
                for (&l, pair) in column.zip(x[2 * (i + 1)..].chunks_exact(2)) {
                    s[0] -= l * pair[0];
                    s[1] -= l * pair[1];
                }
                let dii = a[i * d + i];
                x[2 * i] = s[0] / dii;
                x[2 * i + 1] = s[1] / dii;
            }
        }
        for d in [256usize, 512, 1024, 2048] {
            let mut a = vec![0.0f64; d * d];
            for i in 0..d {
                for j in 0..i {
                    a[i * d + j] = (((i * 7919 + j * 104_729) % 997) as f64 / 997.0 - 0.5) * 0.01;
                }
                a[i * d + i] = 1.0 + (i % 5) as f64;
            }
            let x0: Vec<f64> = (0..2 * d).map(|i| (i % 7) as f64).collect();
            let (mut old, mut new) = (f64::MAX, f64::MAX);
            for _ in 0..9 {
                let mut x = x0.clone();
                let t = std::time::Instant::now();
                strided(&a, d, &mut x);
                old = old.min(t.elapsed().as_nanos() as f64);
                let want = std::hint::black_box(x);
                let mut m = a.clone();
                let mut x = x0.clone();
                for i in 0..d {
                    for p in i + 1..d {
                        m[i * d + p] = m[p * d + i];
                    }
                }
                let t = std::time::Instant::now();
                solve_back_pair(&m, d, &mut x);
                new = new.min(t.elapsed().as_nanos() as f64);
                assert_eq!(want, x);
            }
            println!(
                "probe d={d:5}  strided {:>9.0} ns  contiguous {:>9.0} ns  ratio {:.3}",
                old,
                new,
                new / old
            );
        }
    }

    /// The cache sweep (codec-analyzer #3): nanoseconds per multiply-add of
    /// the solve as the factor outgrows L1, L2 and L3. Flat means compute;
    /// climbing means memory. Timing, so best-of-N; not a gate.
    #[test]
    #[ignore = "probe: run with --ignored --nocapture, release"]
    fn probe_cholesky_cache_sweep() {
        for d in [64usize, 128, 256, 512, 768, 1024, 1536, 2048] {
            // A = M Mᵀ/d + I, symmetric positive definite, deterministic.
            let m: Vec<f64> = (0..d * d)
                .map(|i| ((i * 2_654_435_761) % 1000) as f64 / 1000.0 - 0.5)
                .collect();
            let mut a0 = vec![0.0; d * d];
            for i in 0..d {
                for j in 0..=i {
                    let s: f64 =
                        (0..d).map(|p| m[i * d + p] * m[j * d + p]).sum::<f64>() / d as f64;
                    a0[i * d + j] = s;
                    a0[j * d + i] = s;
                }
                a0[i * d + i] += 1.0;
            }
            let b: Vec<f64> = (0..2 * d).map(|i| (i % 7) as f64).collect();
            let macs: f64 = (0..d).map(|j| (j + (d - j - 1) * j) as f64).sum::<f64>()
                + 2.0 * (d * (d - 1)) as f64;
            let mut best = f64::MAX;
            let reps = if d <= 512 { 7 } else { 3 };
            for _ in 0..reps {
                let mut a = a0.clone();
                let t = std::time::Instant::now();
                let x = cholesky_solve(&mut a, d, &b, 2).unwrap();
                let ns = t.elapsed().as_nanos() as f64;
                std::hint::black_box(x);
                best = best.min(ns);
            }
            println!(
                "probe d={d:5} working set {:>8} KiB  {:.3} ns/MAC",
                d * d * 8 / 1024,
                best / macs
            );
        }
    }

    #[test]
    fn cholesky_solves_a_known_system() {
        // A = [[4,2],[2,3]], x = [1,2] -> b = [8,8]
        let mut a = vec![4.0, 2.0, 2.0, 3.0];
        let x = cholesky_solve(&mut a, 2, &[8.0, 8.0], 1).unwrap();
        assert!(
            (x[0] - 1.0).abs() < 1e-12 && (x[1] - 2.0).abs() < 1e-12,
            "{x:?}"
        );
        let mut not_pd = vec![1.0, 2.0, 2.0, 1.0];
        assert!(cholesky_solve(&mut not_pd, 2, &[1.0, 1.0], 1).is_none());
    }

    #[test]
    fn ridge_recovers_a_linear_map_and_its_offset() {
        // y0 = 2 a - b + 3, y1 = a + 5 b, exactly, over a spread of points.
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for i in 0..60 {
            let a = (i % 7) as f32 - 3.0;
            let b = (i % 11) as f32 * 0.5;
            xs.extend([a, b]);
            ys.extend([2.0 * a - b + 3.0, a + 5.0 * b]);
        }
        let x = Tensor::from_vec(xs.clone(), (60, 2), &Device::Cpu).unwrap();
        let r = Ridge::fit(&x, &ys, 2, 1e-9).unwrap();
        let p = r.predict(&x).unwrap().to_vec2::<f32>().unwrap();
        for (i, row) in p.iter().enumerate() {
            assert!((row[0] - ys[2 * i]).abs() < 1e-3, "{row:?}");
            assert!((row[1] - ys[2 * i + 1]).abs() < 1e-3, "{row:?}");
        }
    }

    #[test]
    fn a_constant_column_does_not_break_the_fit() {
        let x =
            Tensor::from_vec(vec![1f32, 5.0, 2.0, 5.0, 3.0, 5.0], (3, 2), &Device::Cpu).unwrap();
        let r = Ridge::fit(&x, &[1.0, 2.0, 3.0], 1, 1e-6).unwrap();
        assert_eq!(r.norm.std[1], 1.0);
        let p = r.predict(&x).unwrap().to_vec2::<f32>().unwrap();
        assert!((p[2][0] - 3.0).abs() < 1e-3);
    }

    #[test]
    fn mismatched_targets_are_refused() {
        let x = Tensor::zeros((3, 2), DType::F32, &Device::Cpu).unwrap();
        assert!(Ridge::fit(&x, &[1.0, 2.0], 1, 1.0).is_err());
    }
}

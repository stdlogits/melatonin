//! Dense f64 products and a symmetric eigensolver for `[n, n]` row-major matrices.

use crate::error::{MelatoninError, Result};

const K_BLOCK: usize = 128;

/// `out[j] += c[0] * r0[j] + .. + c[3] * r3[j]`.
fn add_rows4(out: &mut [f64], c: [f64; 4], rows: [&[f64]; 4]) {
    let n = out.len();
    let (r0, r1, r2, r3) = (&rows[0][..n], &rows[1][..n], &rows[2][..n], &rows[3][..n]);
    for j in 0..n {
        out[j] += c[0] * r0[j] + c[1] * r1[j] + c[2] * r2[j] + c[3] * r3[j];
    }
}

fn add_row(out: &mut [f64], c: f64, row: &[f64]) {
    for (o, r) in out.iter_mut().zip(row) {
        *o += c * r;
    }
}

/// `a @ b` for `[n, n]` matrices.
pub(super) fn mul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for k0 in (0..n).step_by(K_BLOCK) {
        let k1 = (k0 + K_BLOCK).min(n);
        for (i, out_row) in out.chunks_exact_mut(n).enumerate() {
            let a_row = &a[i * n..(i + 1) * n];
            let row = |k: usize| &b[k * n..(k + 1) * n];
            let mut k = k0;
            while k + 4 <= k1 {
                add_rows4(
                    out_row,
                    [a_row[k], a_row[k + 1], a_row[k + 2], a_row[k + 3]],
                    [row(k), row(k + 1), row(k + 2), row(k + 3)],
                );
                k += 4;
            }
            for (k, &c) in a_row[..k1].iter().enumerate().skip(k) {
                add_row(out_row, c, row(k));
            }
        }
    }
    out
}

/// Add `u^T @ u` to the upper triangle of `out`, for `u` of shape `[rows, n]`.
pub(super) fn add_gram_upper(out: &mut [f64], u: &[f64], n: usize) {
    let rows = u.len() / n;
    for (i, out_row) in out.chunks_exact_mut(n).enumerate() {
        let out_tail = &mut out_row[i..];
        let row = |r: usize| &u[r * n + i..(r + 1) * n];
        let mut r = 0;
        while r + 4 <= rows {
            add_rows4(
                out_tail,
                [
                    u[r * n + i],
                    u[(r + 1) * n + i],
                    u[(r + 2) * n + i],
                    u[(r + 3) * n + i],
                ],
                [row(r), row(r + 1), row(r + 2), row(r + 3)],
            );
            r += 4;
        }
        for r in r..rows {
            add_row(out_tail, u[r * n + i], row(r));
        }
    }
}

pub(super) fn transpose<T: Copy>(a: &[T], n: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(n * n);
    for j in 0..n {
        out.extend((0..n).map(|i| a[i * n + j]));
    }
    out
}

pub(super) fn symmetrize(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in i + 1..n {
            let v = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    }
}

/// Eigendecomposition of a symmetric matrix, eigenvalues ascending.
pub(super) struct Eigen {
    pub values: Vec<f64>,
    /// Row `i` is the unit eigenvector of `values[i]`; empty for [`eigenvalues`].
    pub vectors: Vec<f64>,
}

impl Eigen {
    /// `sum_i f[i] v_i v_i^T`, the matrix function with eigenvalues `f`.
    pub fn apply(&self, f: &[f64]) -> Vec<f64> {
        let n = f.len();
        let mut scaled = self.vectors.clone();
        for (row, &s) in scaled.chunks_exact_mut(n).zip(f) {
            row.iter_mut().for_each(|x| *x *= s);
        }
        mul(&transpose(&self.vectors, n), &scaled, n)
    }
}

pub(super) fn eigh(a: Vec<f64>, n: usize) -> Result<Eigen> {
    solve(a, n, true)
}

pub(super) fn eigenvalues(a: Vec<f64>, n: usize) -> Result<Vec<f64>> {
    Ok(solve(a, n, false)?.values)
}

/// Householder reduction to tridiagonal form followed by implicit-shift QL. Only the
/// symmetric input `a` is supported: rows stand in for columns throughout.
fn solve(mut a: Vec<f64>, n: usize, want_vectors: bool) -> Result<Eigen> {
    debug_assert_eq!(a.len(), n * n);
    let mut diag = vec![0.0; n];
    let mut off = vec![0.0; n];
    let mut betas = vec![0.0; n];
    let mut p = vec![0.0; n];
    for k in 0..n.saturating_sub(2) {
        let m = n - k - 1;
        let (head, tail) = a.split_at_mut((k + 1) * n);
        diag[k] = head[k * n + k];
        // The reflector is built in row `k`, which the reduction no longer reads.
        let v = &mut head[k * n + k + 1..][..m];
        let scale = v.iter().fold(0.0f64, |s, x| s.max(x.abs()));
        if scale == 0.0 {
            continue;
        }
        v.iter_mut().for_each(|x| *x /= scale);
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let alpha = -norm.copysign(v[0]);
        let beta = 1.0 / (norm * (norm + v[0].abs()));
        v[0] -= alpha;
        off[k] = alpha * scale;
        betas[k] = beta;
        let p = &mut p[..m];
        for (pi, row) in p.iter_mut().zip(tail.chunks_exact(n)) {
            *pi = beta
                * row[k + 1..]
                    .iter()
                    .zip(v.iter())
                    .map(|(x, y)| x * y)
                    .sum::<f64>();
        }
        let half = 0.5 * beta * v.iter().zip(p.iter()).map(|(x, y)| x * y).sum::<f64>();
        for (pi, vi) in p.iter_mut().zip(v.iter()) {
            *pi -= half * vi;
        }
        for (i, row) in tail.chunks_exact_mut(n).enumerate() {
            let (vi, wi) = (v[i], p[i]);
            for ((x, vj), wj) in row[k + 1..].iter_mut().zip(v.iter()).zip(p.iter()) {
                *x -= vi * wj + wi * vj;
            }
        }
    }
    if n >= 2 {
        diag[n - 2] = a[(n - 2) * n + n - 2];
        off[n - 2] = a[(n - 2) * n + n - 1];
    }
    if n >= 1 {
        diag[n - 1] = a[n * n - 1];
    }

    let mut vectors = Vec::new();
    if want_vectors {
        let mut q = vec![0.0; n * n];
        for i in 0..n {
            q[i * n + i] = 1.0;
        }
        let mut s = vec![0.0; n];
        for k in (0..n.saturating_sub(2)).rev() {
            if betas[k] == 0.0 {
                continue;
            }
            let m = n - k - 1;
            let v = &a[k * n + k + 1..(k + 1) * n];
            let s = &mut s[..m];
            s.fill(0.0);
            for (vi, row) in v.iter().zip(q[(k + 1) * n..].chunks_exact(n)) {
                add_row(s, *vi, &row[k + 1..]);
            }
            for (vi, row) in v.iter().zip(q[(k + 1) * n..].chunks_exact_mut(n)) {
                add_row(&mut row[k + 1..], -betas[k] * vi, s);
            }
        }
        vectors = transpose(&q, n);
    }
    drop(a);

    ql_implicit(&mut diag, &mut off, &mut vectors)?;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| diag[i].total_cmp(&diag[j]));
    let values = order.iter().map(|&i| diag[i]).collect();
    if want_vectors {
        let mut sorted = Vec::with_capacity(n * n);
        for &i in &order {
            sorted.extend_from_slice(&vectors[i * n..(i + 1) * n]);
        }
        vectors = sorted;
    }
    Ok(Eigen { values, vectors })
}

/// Diagonalise the tridiagonal matrix `(d, e)`, `e[i]` coupling `i` and `i + 1`, applying each
/// rotation to the rows of `z` when it is non-empty.
fn ql_implicit(d: &mut [f64], e: &mut [f64], z: &mut [f64]) -> Result<()> {
    let n = d.len();
    let mut shift = 0.0;
    let mut scale = 0.0f64;
    for l in 0..n {
        scale = scale.max(d[l].abs() + e[l].abs());
        let small = f64::EPSILON * scale;
        let mut m = l;
        while m + 1 < n && e[m].abs() > small {
            m += 1;
        }
        if m > l {
            let mut iterations = 0;
            loop {
                iterations += 1;
                if iterations > 60 {
                    return Err(MelatoninError::Unsupported(
                        "symmetric eigensolver did not converge".into(),
                    ));
                }
                let g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let r = p.hypot(1.0).copysign(p);
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let next = d[l + 1];
                let h = g - d[l];
                d[l + 2..].iter_mut().for_each(|x| *x -= h);
                shift += h;

                p = d[m];
                let (mut c, mut c2, mut c3) = (1.0, 1.0, 1.0);
                let first = e[l + 1];
                let (mut s, mut s2) = (0.0, 0.0);
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    let g = c * e[i];
                    let h = c * p;
                    let r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    if !z.is_empty() {
                        let (upper, lower) = z[i * n..(i + 2) * n].split_at_mut(n);
                        for (x, y) in upper.iter_mut().zip(lower) {
                            let (a, b) = (*x, *y);
                            *x = c * a - s * b;
                            *y = s * a + c * b;
                        }
                    }
                }
                p = -s * s2 * c3 * first * e[l] / next;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= small {
                    break;
                }
            }
        }
        d[l] += shift;
        e[l] = 0.0;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..n * n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    }

    fn check(a: &[f64], n: usize) -> Vec<f64> {
        let eig = eigh(a.to_vec(), n).unwrap();
        let scale = a.iter().fold(1e-300f64, |s, x| s.max(x.abs()));
        let back = eig.apply(&eig.values);
        for (x, y) in back.iter().zip(a) {
            assert!((x - y).abs() <= 1e-12 * scale * n as f64, "{x} != {y}");
        }
        let v = &eig.vectors;
        let vvt = mul(v, &transpose(v, n), n);
        for (i, x) in vvt.iter().enumerate() {
            let want = if i % (n + 1) == 0 { 1.0 } else { 0.0 };
            assert!((x - want).abs() <= 1e-12 * n as f64);
        }
        assert!(eig.values.windows(2).all(|w| w[0] <= w[1]));
        let only = eigenvalues(a.to_vec(), n).unwrap();
        for (x, y) in only.iter().zip(&eig.values) {
            assert!((x - y).abs() <= 1e-12 * scale * n as f64);
        }
        eig.values
    }

    #[test]
    fn mul_matches_the_definition() {
        let n = 137;
        let (a, b) = (random(n, 1), random(n, 2));
        let c = mul(&a, &b, n);
        for i in 0..n {
            for j in 0..n {
                let want: f64 = (0..n).map(|k| a[i * n + k] * b[k * n + j]).sum();
                assert!((c[i * n + j] - want).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn eigh_reconstructs_symmetric_matrices() {
        for n in [1, 2, 3, 7, 64, 131] {
            let mut a = random(n, n as u64);
            symmetrize(&mut a, n);
            check(&a, n);
        }
    }

    #[test]
    fn eigh_handles_degenerate_spectra() {
        let n = 40;
        check(&vec![0.0; n * n], n);
        let mut identity = vec![0.0; n * n];
        (0..n).for_each(|i| identity[i * n + i] = 1.0);
        assert!(check(&identity, n).iter().all(|&v| (v - 1.0).abs() < 1e-13));

        // Rank 5, tiny in magnitude: 35 zero eigenvalues must still converge.
        let b = random(n, 9);
        let mut low = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                low[i * n + j] = 1e-9 * (0..5).map(|k| b[i * n + k] * b[j * n + k]).sum::<f64>();
            }
        }
        let values = check(&low, n);
        let top = values[n - 1];
        assert!(values[..n - 5].iter().all(|v| v.abs() < 1e-13 * top));
        assert!(values[n - 5..].iter().all(|&v| v > 1e-6 * top));
    }
}

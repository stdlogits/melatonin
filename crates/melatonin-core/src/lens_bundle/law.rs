//! rslens' Canonical Readout Law: the four read-ready matrices from a raw lens, its Hessians,
//! the residual covariance and a vocabulary Gram. All matrices are `[n, n]` row-major.

use super::linalg::{eigenvalues, eigh, mul, symmetrize, transpose};
use crate::error::Result;

const TINY: f64 = 1e-12;
const COV_FLOOR: f64 = 1e-4;

fn nonzero(a: &[f64]) -> bool {
    a.iter().any(|&x| x != 0.0)
}

fn frob2(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum()
}

fn trace(a: &[f64], n: usize) -> f64 {
    a.iter().step_by(n + 1).sum()
}

fn sym(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    symmetrize(&mut a, n);
    a
}

/// Mean of the positive part of the spectrum, `tr(S_+) / n`.
fn psd_trace_mean(s: Vec<f64>, n: usize) -> Result<f64> {
    let values = eigenvalues(sym(s, n), n)?;
    Ok(values.iter().map(|v| v.max(0.0)).sum::<f64>() / n as f64)
}

/// Two-sided `trace_floor` Hessian conditioning at `power = 0.5`.
pub(super) fn condition(
    lens: Vec<f64>,
    sigma_out: Vec<f64>,
    sigma_in: Vec<f64>,
    n: usize,
) -> Result<Vec<f64>> {
    let alpha = frob2(&lens) / n as f64;
    let mut out = lens;
    if alpha <= 0.0 {
        return Ok(out);
    }
    for (sigma, left) in [(sigma_out, true), (sigma_in, false)] {
        if !nonzero(&sigma) {
            continue;
        }
        let eig = eigh(sym(sigma, n), n)?;
        let w: Vec<f64> = eig
            .values
            .iter()
            .map(|v| (alpha / (v.max(0.0) + alpha)).powf(0.25))
            .collect();
        let factor = eig.apply(&w);
        out = if left {
            mul(&factor, &out, n)
        } else {
            mul(&out, &factor, n)
        };
    }
    Ok(out)
}

/// `L` with `L L^T = S`, the SPD residual metric of covariance `cov` behind norm scale `gamma`.
fn metric_factor(cov: Vec<f64>, gamma: Option<Vec<f64>>, n: usize) -> Result<Vec<f64>> {
    let g = match gamma {
        None => vec![1.0; n],
        Some(gamma) => {
            let abs: Vec<f64> = gamma.iter().map(|x| x.abs()).collect();
            let floor = (1e-6 * lower_median(&abs)).max(TINY);
            abs.iter().map(|&x| x.max(floor)).collect()
        }
    };
    let mut scaled = sym(cov, n);
    for i in 0..n {
        for j in 0..n {
            scaled[i * n + j] *= g[i] * g[j];
        }
    }
    let eig = eigh(sym(scaled, n), n)?;
    let mean = eig.values.iter().map(|v| v.max(0.0)).sum::<f64>() / n as f64;
    let floor = (COV_FLOOR * mean).max(TINY);
    let quarter: Vec<f64> = eig
        .values
        .iter()
        .map(|v| (v.max(0.0) + floor).powf(0.25))
        .collect();
    let mut factor = transpose(&eig.vectors, n);
    for (i, row) in factor.chunks_exact_mut(n).enumerate() {
        for (x, q) in row.iter_mut().zip(&quarter) {
            *x *= q / g[i];
        }
    }
    Ok(factor)
}

/// `(P + nu I)^{-1/2}` for PSD `p`. Without a noise floor, exact null modes are zeroed.
fn floored_inv_sqrt(p: Vec<f64>, nu: f64, n: usize) -> Result<(super::linalg::Eigen, Vec<f64>)> {
    let eig = eigh(p, n)?;
    let max = eig.values.last().copied().unwrap_or(0.0).max(0.0);
    let eps = (max * TINY).max(1e-30);
    let f = eig
        .values
        .iter()
        .map(|&v| {
            let v = v.max(0.0);
            if nu > 0.0 {
                (v + nu).max(eps).sqrt().recip()
            } else if max > 1e-30 {
                if v > eps { v.sqrt().recip() } else { 0.0 }
            } else {
                1.0
            }
        })
        .collect();
    Ok((eig, f))
}

fn lower_median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[(sorted.len() - 1) / 2]
}

/// R-lens read metric `G = L (L^T Q L + nu I)^{-1/2} L^T`, unit median diagonal.
pub(super) fn read_metric(
    j: &[f64],
    cov: Vec<f64>,
    gamma: Option<Vec<f64>>,
    gram: &[f64],
    sigma_in: Vec<f64>,
    n: usize,
) -> Result<Vec<f64>> {
    let l = metric_factor(cov, gamma, n)?;
    let lt = transpose(&l, n);
    let jl = mul(j, &l, n);
    let q = sym(mul(&mul(&transpose(&jl, n), gram, n), &jl, n), n);
    let tr_jj = frob2(&jl);
    let tr_q = trace(&q, n);
    let nu = if tr_jj > 0.0 && tr_q > 0.0 && nonzero(&sigma_in) {
        tr_q / tr_jj * psd_trace_mean(mul(&mul(&lt, &sigma_in, n), &l, n), n)?
    } else {
        0.0
    };
    let (eig, f) = floored_inv_sqrt(q, nu, n)?;
    let mut g = sym(mul(&mul(&l, &eig.apply(&f), n), &lt, n), n);
    let diag: Vec<f64> = g.iter().step_by(n + 1).copied().collect();
    let mut scale = lower_median(&diag);
    if scale <= 1e-30 {
        scale = (diag.iter().sum::<f64>() / n as f64).max(1e-30);
    }
    g.iter_mut().for_each(|x| *x /= scale);
    Ok(g)
}

/// S-lens polar whitener `(K Gamma_E K^T + nu I)^{-1/2}`, unit mean diagonal.
pub(super) fn polar(k: &[f64], gram: &[f64], sigma_out: Vec<f64>, n: usize) -> Result<Vec<f64>> {
    let p = sym(mul(&mul(k, gram, n), &transpose(k, n), n), n);
    let tr_kk = frob2(k);
    let tr_p = trace(&p, n);
    let nu = if tr_kk > 0.0 && tr_p > 0.0 && nonzero(&sigma_out) {
        tr_p / tr_kk * psd_trace_mean(sigma_out, n)?
    } else {
        0.0
    };
    let (eig, f) = floored_inv_sqrt(p, nu, n)?;
    let mut m = sym(eig.apply(&f), n);
    let scale = (trace(&m, n) / n as f64).max(1e-30);
    m.iter_mut().for_each(|x| *x /= scale);
    Ok(m)
}

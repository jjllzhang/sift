use crate::field::{F, K};
use crate::ntt::horner_k_at_base;
use rayon::prelude::*;

/// Compute the full multilinear equality basis chi_z[x] for x in {0,1}^d (little-endian: z[0] is LSB).
pub fn eq_table(z: &[K]) -> Vec<K> {
    let d = z.len();
    if d == 0 {
        return vec![K::ONE];
    }
    if d >= 16 {
        let d_lo = d / 2;
        let eq_lo = eq_table_seq(&z[..d_lo]);
        let eq_hi = eq_table_seq(&z[d_lo..]);
        let n_lo = eq_lo.len();
        let mut out = vec![K::ZERO; 1usize << d];
        out.par_chunks_exact_mut(n_lo)
            .enumerate()
            .for_each(|(hi, chunk)| {
                let scale = eq_hi[hi];
                for lo in 0..n_lo {
                    chunk[lo] = scale * eq_lo[lo];
                }
            });
        return out;
    }
    eq_table_seq(z)
}

fn eq_table_seq(z: &[K]) -> Vec<K> {
    let mut out = vec![K::ZERO; 1usize << z.len()];
    out[0] = K::ONE;
    for (bit, &zv) in z.iter().enumerate() {
        let half = 1usize << bit;
        let one_minus = K::ONE - zv;
        for i in (0..half).rev() {
            let v = out[i];
            out[i] = v * one_minus;
            out[i + half] = v * zv;
        }
    }
    out
}

/// Evaluate MLE of base-field vector `v` at multiple points in a single memory pass using split-eq.
pub fn mle_multi_f(v: &[F], points: &[Vec<K>]) -> Vec<K> {
    if points.is_empty() {
        return Vec::new();
    }
    assert!(v.len().is_power_of_two());
    let d = v.len().trailing_zeros() as usize;
    for pt in points {
        assert_eq!(pt.len(), d);
    }
    if d == 0 {
        return vec![K::from_base(v[0]); points.len()];
    }

    let num_pts = points.len();
    let d_lo = (d / 2).min(12);
    let n_lo = 1usize << d_lo;

    let eq_lo: Vec<Vec<K>> = points.iter().map(|pt| eq_table_seq(&pt[..d_lo])).collect();
    let eq_hi: Vec<Vec<K>> = points.iter().map(|pt| eq_table_seq(&pt[d_lo..])).collect();

    if v.len() >= 4096 {
        v.par_chunks_exact(n_lo)
            .enumerate()
            .fold(
                || vec![K::ZERO; num_pts],
                |mut acc, (hi, chunk)| {
                    for p in 0..num_pts {
                        let elo = &eq_lo[p];
                        let mut inner = K::ZERO;
                        for lo in 0..n_lo {
                            inner += elo[lo].mul_base(chunk[lo]);
                        }
                        acc[p] += eq_hi[p][hi] * inner;
                    }
                    acc
                },
            )
            .reduce(
                || vec![K::ZERO; num_pts],
                |mut a, b| {
                    for i in 0..num_pts {
                        a[i] += b[i];
                    }
                    a
                },
            )
    } else {
        let mut acc = vec![K::ZERO; num_pts];
        for (hi, chunk) in v.chunks_exact(n_lo).enumerate() {
            for p in 0..num_pts {
                let elo = &eq_lo[p];
                let mut inner = K::ZERO;
                for lo in 0..n_lo {
                    inner += elo[lo].mul_base(chunk[lo]);
                }
                acc[p] += eq_hi[p][hi] * inner;
            }
        }
        acc
    }
}

/// Evaluate MLE of extension-field vector `v` at multiple points in a single memory pass using split-eq.
pub fn mle_multi_k(v: &[K], points: &[Vec<K>]) -> Vec<K> {
    if points.is_empty() {
        return Vec::new();
    }
    assert!(v.len().is_power_of_two());
    let d = v.len().trailing_zeros() as usize;
    for pt in points {
        assert_eq!(pt.len(), d);
    }
    if d == 0 {
        return vec![v[0]; points.len()];
    }

    let num_pts = points.len();
    let d_lo = (d / 2).min(11);
    let n_lo = 1usize << d_lo;

    let eq_lo: Vec<Vec<K>> = points.iter().map(|pt| eq_table_seq(&pt[..d_lo])).collect();
    let eq_hi: Vec<Vec<K>> = points.iter().map(|pt| eq_table_seq(&pt[d_lo..])).collect();

    if v.len() >= 2048 {
        v.par_chunks_exact(n_lo)
            .enumerate()
            .fold(
                || vec![K::ZERO; num_pts],
                |mut acc, (hi, chunk)| {
                    for p in 0..num_pts {
                        let elo = &eq_lo[p];
                        let mut inner = K::ZERO;
                        for lo in 0..n_lo {
                            inner += chunk[lo] * elo[lo];
                        }
                        acc[p] += eq_hi[p][hi] * inner;
                    }
                    acc
                },
            )
            .reduce(
                || vec![K::ZERO; num_pts],
                |mut a, b| {
                    for i in 0..num_pts {
                        a[i] += b[i];
                    }
                    a
                },
            )
    } else {
        let mut acc = vec![K::ZERO; num_pts];
        for (hi, chunk) in v.chunks_exact(n_lo).enumerate() {
            for p in 0..num_pts {
                let elo = &eq_lo[p];
                let mut inner = K::ZERO;
                for lo in 0..n_lo {
                    inner += chunk[lo] * elo[lo];
                }
                acc[p] += eq_hi[p][hi] * inner;
            }
        }
        acc
    }
}

pub fn mle_f(v: &[F], z: &[K]) -> K {
    mle_multi_f(v, &[z.to_vec()])[0]
}

pub fn mle_k(v: &[K], z: &[K]) -> K {
    assert_eq!(v.len(), 1usize << z.len());
    if v.len() <= 512 {
        // Zero-allocation sequential fold on stack for small vectors (e.g. terminal vector g).
        let mut buf = [K::ZERO; 512];
        let mut len = v.len();
        buf[..len].copy_from_slice(v);
        for &t in z {
            let half = len >> 1;
            for i in 0..half {
                buf[i] = K::lerp(buf[2 * i], buf[2 * i + 1], t);
            }
            len = half;
        }
        return buf[0];
    }
    mle_multi_k(v, &[z.to_vec()])[0]
}

/// Compute slopes s_i = \tilde{M_1}(a'_i) - \tilde{M_0}(a'_i) = \tilde{M_1 - M_0}(a'_i)
/// for base-field M of length 2^d and suffix points a'_i of length d - 1.
pub fn slopes_f(m: &[F], suffix_points: &[&[K]]) -> Vec<K> {
    if suffix_points.is_empty() {
        return Vec::new();
    }
    let half_len = m.len() >> 1;
    let d_half = half_len.trailing_zeros() as usize;
    let num_pts = suffix_points.len();
    if d_half == 0 {
        let diff = m[1] - m[0];
        return vec![K::from_base(diff); num_pts];
    }

    let d_lo = (d_half / 2).min(11);
    let n_lo = 1usize << d_lo;
    let eq_lo: Vec<Vec<K>> = suffix_points
        .iter()
        .map(|pt| eq_table_seq(&pt[..d_lo]))
        .collect();
    let eq_hi: Vec<Vec<K>> = suffix_points
        .iter()
        .map(|pt| eq_table_seq(&pt[d_lo..]))
        .collect();

    if half_len >= 2048 {
        m.par_chunks_exact(2 * n_lo)
            .enumerate()
            .fold(
                || (vec![K::ZERO; num_pts], vec![F::ZERO; n_lo]),
                |(mut acc, mut diff_buf), (hi, pair_chunk)| {
                    for lo in 0..n_lo {
                        diff_buf[lo] = pair_chunk[2 * lo + 1] - pair_chunk[2 * lo];
                    }
                    for p in 0..num_pts {
                        let elo = &eq_lo[p];
                        let mut inner = K::ZERO;
                        for lo in 0..n_lo {
                            inner += elo[lo].mul_base(diff_buf[lo]);
                        }
                        acc[p] += eq_hi[p][hi] * inner;
                    }
                    (acc, diff_buf)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(
                || vec![K::ZERO; num_pts],
                |mut a, b| {
                    for i in 0..num_pts {
                        a[i] += b[i];
                    }
                    a
                },
            )
    } else {
        let mut acc = vec![K::ZERO; num_pts];
        let mut diff_buf = vec![F::ZERO; n_lo];
        for (hi, pair_chunk) in m.chunks_exact(2 * n_lo).enumerate() {
            for lo in 0..n_lo {
                diff_buf[lo] = pair_chunk[2 * lo + 1] - pair_chunk[2 * lo];
            }
            for p in 0..num_pts {
                let elo = &eq_lo[p];
                let mut inner = K::ZERO;
                for lo in 0..n_lo {
                    inner += elo[lo].mul_base(diff_buf[lo]);
                }
                acc[p] += eq_hi[p][hi] * inner;
            }
        }
        acc
    }
}

/// Compute slopes s_i = \tilde{M_1 - M_0}(a'_i) for extension-field M of length 2^d.
pub fn slopes_k(m: &[K], suffix_points: &[&[K]]) -> Vec<K> {
    if suffix_points.is_empty() {
        return Vec::new();
    }
    let half_len = m.len() >> 1;
    let d_half = half_len.trailing_zeros() as usize;
    let num_pts = suffix_points.len();
    if d_half == 0 {
        let diff = m[1] - m[0];
        return vec![diff; num_pts];
    }

    let d_lo = (d_half / 2).min(11);
    let n_lo = 1usize << d_lo;
    let eq_lo: Vec<Vec<K>> = suffix_points
        .iter()
        .map(|pt| eq_table_seq(&pt[..d_lo]))
        .collect();
    let eq_hi: Vec<Vec<K>> = suffix_points
        .iter()
        .map(|pt| eq_table_seq(&pt[d_lo..]))
        .collect();

    if half_len >= 2048 {
        m.par_chunks_exact(2 * n_lo)
            .enumerate()
            .fold(
                || (vec![K::ZERO; num_pts], vec![K::ZERO; n_lo]),
                |(mut acc, mut diff_buf), (hi, pair_chunk)| {
                    for lo in 0..n_lo {
                        diff_buf[lo] = pair_chunk[2 * lo + 1] - pair_chunk[2 * lo];
                    }
                    for p in 0..num_pts {
                        let elo = &eq_lo[p];
                        let mut inner = K::ZERO;
                        for lo in 0..n_lo {
                            inner += diff_buf[lo] * elo[lo];
                        }
                        acc[p] += eq_hi[p][hi] * inner;
                    }
                    (acc, diff_buf)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(
                || vec![K::ZERO; num_pts],
                |mut a, b| {
                    for i in 0..num_pts {
                        a[i] += b[i];
                    }
                    a
                },
            )
    } else {
        let mut acc = vec![K::ZERO; num_pts];
        let mut diff_buf = vec![K::ZERO; n_lo];
        for (hi, pair_chunk) in m.chunks_exact(2 * n_lo).enumerate() {
            for lo in 0..n_lo {
                diff_buf[lo] = pair_chunk[2 * lo + 1] - pair_chunk[2 * lo];
            }
            for p in 0..num_pts {
                let elo = &eq_lo[p];
                let mut inner = K::ZERO;
                for lo in 0..n_lo {
                    inner += diff_buf[lo] * elo[lo];
                }
                acc[p] += eq_hi[p][hi] * inner;
            }
        }
        acc
    }
}

/// Compute fresh endpoint pairs (\tilde{M_0}(q_m), \tilde{M_1}(q_m)) for base-field M.
pub fn fresh_evals_f(m: &[F], fresh_points: &[Vec<K>]) -> Vec<(K, K)> {
    if fresh_points.is_empty() {
        return Vec::new();
    }
    let half_len = m.len() >> 1;
    let d_half = half_len.trailing_zeros() as usize;
    let num_pts = fresh_points.len();
    if d_half == 0 {
        return vec![(K::from_base(m[0]), K::from_base(m[1])); num_pts];
    }

    let d_lo = (d_half / 2).min(11);
    let n_lo = 1usize << d_lo;
    let eq_lo: Vec<Vec<K>> = fresh_points
        .iter()
        .map(|pt| eq_table_seq(&pt[..d_lo]))
        .collect();
    let eq_hi: Vec<Vec<K>> = fresh_points
        .iter()
        .map(|pt| eq_table_seq(&pt[d_lo..]))
        .collect();

    if half_len >= 2048 {
        m.par_chunks_exact(2 * n_lo)
            .enumerate()
            .fold(
                || vec![(K::ZERO, K::ZERO); num_pts],
                |mut acc, (hi, pair_chunk)| {
                    for p in 0..num_pts {
                        let elo = &eq_lo[p];
                        let mut i0 = K::ZERO;
                        let mut i1 = K::ZERO;
                        for lo in 0..n_lo {
                            let e = elo[lo];
                            i0 += e.mul_base(pair_chunk[2 * lo]);
                            i1 += e.mul_base(pair_chunk[2 * lo + 1]);
                        }
                        let eh = eq_hi[p][hi];
                        acc[p].0 += eh * i0;
                        acc[p].1 += eh * i1;
                    }
                    acc
                },
            )
            .reduce(
                || vec![(K::ZERO, K::ZERO); num_pts],
                |mut a, b| {
                    for i in 0..num_pts {
                        a[i].0 += b[i].0;
                        a[i].1 += b[i].1;
                    }
                    a
                },
            )
    } else {
        let mut acc = vec![(K::ZERO, K::ZERO); num_pts];
        for (hi, pair_chunk) in m.chunks_exact(2 * n_lo).enumerate() {
            for p in 0..num_pts {
                let elo = &eq_lo[p];
                let mut i0 = K::ZERO;
                let mut i1 = K::ZERO;
                for lo in 0..n_lo {
                    let e = elo[lo];
                    i0 += e.mul_base(pair_chunk[2 * lo]);
                    i1 += e.mul_base(pair_chunk[2 * lo + 1]);
                }
                let eh = eq_hi[p][hi];
                acc[p].0 += eh * i0;
                acc[p].1 += eh * i1;
            }
        }
        acc
    }
}

/// Compute fresh endpoint pairs (\tilde{M_0}(q_m), \tilde{M_1}(q_m)) for extension-field M.
pub fn fresh_evals_k(m: &[K], fresh_points: &[Vec<K>]) -> Vec<(K, K)> {
    if fresh_points.is_empty() {
        return Vec::new();
    }
    let half_len = m.len() >> 1;
    let d_half = half_len.trailing_zeros() as usize;
    let num_pts = fresh_points.len();
    if d_half == 0 {
        return vec![(m[0], m[1]); num_pts];
    }

    let d_lo = (d_half / 2).min(11);
    let n_lo = 1usize << d_lo;
    let eq_lo: Vec<Vec<K>> = fresh_points
        .iter()
        .map(|pt| eq_table_seq(&pt[..d_lo]))
        .collect();
    let eq_hi: Vec<Vec<K>> = fresh_points
        .iter()
        .map(|pt| eq_table_seq(&pt[d_lo..]))
        .collect();

    if half_len >= 2048 {
        m.par_chunks_exact(2 * n_lo)
            .enumerate()
            .fold(
                || vec![(K::ZERO, K::ZERO); num_pts],
                |mut acc, (hi, pair_chunk)| {
                    for p in 0..num_pts {
                        let elo = &eq_lo[p];
                        let mut i0 = K::ZERO;
                        let mut i1 = K::ZERO;
                        for lo in 0..n_lo {
                            let e = elo[lo];
                            i0 += pair_chunk[2 * lo] * e;
                            i1 += pair_chunk[2 * lo + 1] * e;
                        }
                        let eh = eq_hi[p][hi];
                        acc[p].0 += eh * i0;
                        acc[p].1 += eh * i1;
                    }
                    acc
                },
            )
            .reduce(
                || vec![(K::ZERO, K::ZERO); num_pts],
                |mut a, b| {
                    for i in 0..num_pts {
                        a[i].0 += b[i].0;
                        a[i].1 += b[i].1;
                    }
                    a
                },
            )
    } else {
        let mut acc = vec![(K::ZERO, K::ZERO); num_pts];
        for (hi, pair_chunk) in m.chunks_exact(2 * n_lo).enumerate() {
            for p in 0..num_pts {
                let elo = &eq_lo[p];
                let mut i0 = K::ZERO;
                let mut i1 = K::ZERO;
                for lo in 0..n_lo {
                    let e = elo[lo];
                    i0 += pair_chunk[2 * lo] * e;
                    i1 += pair_chunk[2 * lo + 1] * e;
                }
                let eh = eq_hi[p][hi];
                acc[p].0 += eh * i0;
                acc[p].1 += eh * i1;
            }
        }
        acc
    }
}

/// Compute sumcheck quadratic coefficients (H_0, H_2) for base-field M and extension-field W.
pub fn sumcheck_quad_f(m: &[F], w: &[K]) -> (K, K) {
    assert_eq!(m.len(), w.len());
    assert!(m.len() >= 2 && m.len() % 2 == 0);
    if m.len() >= 4096 {
        const CHUNK_PAIRS: usize = 2048;
        m.par_chunks(2 * CHUNK_PAIRS)
            .zip(w.par_chunks(2 * CHUNK_PAIRS))
            .map(|(mc, wc)| {
                let mut h0 = K::ZERO;
                let mut h2 = K::ZERO;
                for i in 0..(mc.len() / 2) {
                    let m0 = mc[2 * i];
                    let dm = mc[2 * i + 1] - m0;
                    let w0 = wc[2 * i];
                    let dw = wc[2 * i + 1] - w0;
                    h0 += w0.mul_base(m0);
                    h2 += dw.mul_base(dm);
                }
                (h0, h2)
            })
            .reduce(|| (K::ZERO, K::ZERO), |a, b| (a.0 + b.0, a.1 + b.1))
    } else {
        let mut h0 = K::ZERO;
        let mut h2 = K::ZERO;
        for i in 0..(m.len() / 2) {
            let m0 = m[2 * i];
            let dm = m[2 * i + 1] - m0;
            let w0 = w[2 * i];
            let dw = w[2 * i + 1] - w0;
            h0 += w0.mul_base(m0);
            h2 += dw.mul_base(dm);
        }
        (h0, h2)
    }
}

/// Compute sumcheck quadratic coefficients (H_0, H_2) for extension-field M and W.
pub fn sumcheck_quad_k(m: &[K], w: &[K]) -> (K, K) {
    assert_eq!(m.len(), w.len());
    assert!(m.len() >= 2 && m.len() % 2 == 0);
    if m.len() >= 4096 {
        const CHUNK_PAIRS: usize = 2048;
        m.par_chunks(2 * CHUNK_PAIRS)
            .zip(w.par_chunks(2 * CHUNK_PAIRS))
            .map(|(mc, wc)| {
                let mut h0 = K::ZERO;
                let mut h2 = K::ZERO;
                for i in 0..(mc.len() / 2) {
                    let m0 = mc[2 * i];
                    let dm = mc[2 * i + 1] - m0;
                    let w0 = wc[2 * i];
                    let dw = wc[2 * i + 1] - w0;
                    h0 += m0 * w0;
                    h2 += dm * dw;
                }
                (h0, h2)
            })
            .reduce(|| (K::ZERO, K::ZERO), |a, b| (a.0 + b.0, a.1 + b.1))
    } else {
        let mut h0 = K::ZERO;
        let mut h2 = K::ZERO;
        for i in 0..(m.len() / 2) {
            let m0 = m[2 * i];
            let dm = m[2 * i + 1] - m0;
            let w0 = w[2 * i];
            let dw = w[2 * i + 1] - w0;
            h0 += m0 * w0;
            h2 += dm * dw;
        }
        (h0, h2)
    }
}

/// Fold base-field vector `m` by `beta` into extension-field vector of half the length.
pub fn fold_f_to_k(m: &[F], beta: K) -> Vec<K> {
    assert!(m.len() >= 2 && m.len() % 2 == 0);
    let half = m.len() >> 1;
    let mut out = vec![K::ZERO; half];
    if half >= 2048 {
        out.par_chunks_mut(2048)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                let base = chunk_idx * 2048;
                for i in 0..dst.len() {
                    let idx = base + i;
                    dst[i] = K::lerp_base(m[2 * idx], m[2 * idx + 1], beta);
                }
            });
    } else {
        for i in 0..half {
            out[i] = K::lerp_base(m[2 * i], m[2 * i + 1], beta);
        }
    }
    out
}

/// Fold extension-field vector `v` by `beta` into half the length.
pub fn fold_k(v: &[K], beta: K) -> Vec<K> {
    assert!(v.len() >= 2 && v.len() % 2 == 0);
    let half = v.len() >> 1;
    let mut out = vec![K::ZERO; half];
    if half >= 2048 {
        out.par_chunks_mut(2048)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                let base = chunk_idx * 2048;
                for i in 0..dst.len() {
                    let idx = base + i;
                    dst[i] = K::lerp(v[2 * idx], v[2 * idx + 1], beta);
                }
            });
    } else {
        for i in 0..half {
            out[i] = K::lerp(v[2 * i], v[2 * i + 1], beta);
        }
    }
    out
}

/// Add `sum_m coeff_m * chi_{q_m}` into `w` in-place using split-eq (zero full-size allocations).
pub fn add_scaled_eqs(w: &mut [K], terms: &[(K, &[K])]) {
    if terms.is_empty() {
        return;
    }
    assert!(w.len().is_power_of_two());
    let d = w.len().trailing_zeros() as usize;
    if d == 0 {
        for &(c, _) in terms {
            w[0] += c;
        }
        return;
    }
    let d_lo = (d / 2).min(11);
    let n_lo = 1usize << d_lo;
    let eq_lo: Vec<Vec<K>> = terms
        .iter()
        .map(|&(_, pt)| eq_table_seq(&pt[..d_lo]))
        .collect();
    let eq_hi: Vec<Vec<K>> = terms
        .iter()
        .map(|&(_, pt)| eq_table_seq(&pt[d_lo..]))
        .collect();

    if w.len() >= 4096 {
        w.par_chunks_exact_mut(n_lo)
            .enumerate()
            .for_each(|(hi, chunk)| {
                for m in 0..terms.len() {
                    let scale = terms[m].0 * eq_hi[m][hi];
                    let elo = &eq_lo[m];
                    for lo in 0..n_lo {
                        chunk[lo] += scale * elo[lo];
                    }
                }
            });
    } else {
        for (hi, chunk) in w.chunks_exact_mut(n_lo).enumerate() {
            for m in 0..terms.len() {
                let scale = terms[m].0 * eq_hi[m][hi];
                let elo = &eq_lo[m];
                for lo in 0..n_lo {
                    chunk[lo] += scale * elo[lo];
                }
            }
        }
    }
}

/// Add `sum_l coeff_l * (1, x_l, x_l^2, ..., x_l^{k-1})` into `w` in-place.
pub fn add_scaled_pows(w: &mut [K], terms: &[(K, F)]) {
    if terms.is_empty() {
        return;
    }
    const CHUNK: usize = 1024;
    if w.len() >= 2048 {
        w.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let start = (chunk_idx * CHUNK) as u64;
                for &(coeff, x) in terms {
                    let mut cur = coeff.mul_base(x.pow(start));
                    for slot in chunk.iter_mut() {
                        *slot += cur;
                        cur = cur.mul_base(x);
                    }
                }
            });
    } else {
        for &(coeff, x) in terms {
            let mut cur = coeff;
            for slot in w.iter_mut() {
                *slot += cur;
                cur = cur.mul_base(x);
            }
        }
    }
}

/// Fold a single column of width 2^b with precomputed eq(rs) weights.
#[inline]
pub fn dot_col_f(col: &[F], weights: &[K]) -> K {
    debug_assert_eq!(col.len(), weights.len());
    let mut acc = K::ZERO;
    for i in 0..col.len() {
        acc += weights[i].mul_base(col[i]);
    }
    acc
}

#[inline]
pub fn dot_col_k(col: &[K], weights: &[K]) -> K {
    debug_assert_eq!(col.len(), weights.len());
    let mut acc = K::ZERO;
    for i in 0..col.len() {
        acc += col[i] * weights[i];
    }
    acc
}

/// Deferred linear-weight term used by the sublinear verifier.
#[derive(Debug, Clone)]
pub enum DeferredKind {
    Eq(Vec<K>),
    Pow(F),
}

#[derive(Debug, Clone)]
pub struct DeferredTerm {
    pub coeff: K,
    pub start_chal: usize,
    pub kind: DeferredKind,
}

/// Evaluate the deferred inner product <g, W> directly against explicit terminal vector `g`.
pub fn eval_deferred_direct(
    terms: &[DeferredTerm],
    challenges: &[K],
    terminal_g: &[K],
    parallel: bool,
) -> K {
    debug_assert!(terminal_g.len().is_power_of_two());
    let z_f = terminal_g.len().trailing_zeros() as usize;
    let eval_one = |term: &DeferredTerm| -> K {
        let prefix = &challenges[term.start_chal..];
        let s = prefix.len();
        let (weight, val) = match &term.kind {
            DeferredKind::Eq(a) => {
                debug_assert_eq!(a.len(), s + z_f);
                let mut w = K::ONE;
                for (&ai, &ri) in a[..s].iter().zip(prefix.iter()) {
                    w *= K::lerp(K::ONE - ai, ai, ri);
                }
                let v = mle_k(terminal_g, &a[s..]);
                (w, v)
            }
            DeferredKind::Pow(x) => {
                let mut w = K::ONE;
                let mut cur_x = *x;
                for &ri in prefix {
                    w *= K::lerp_base(F::ONE, cur_x, ri);
                    cur_x = cur_x.square();
                }
                let v = horner_k_at_base(terminal_g, cur_x);
                (w, v)
            }
        };
        term.coeff * weight * val
    };

    if parallel && terms.len() >= 32 {
        terms
            .par_iter()
            .map(eval_one)
            .reduce(|| K::ZERO, |a, b| a + b)
    } else {
        let mut acc = K::ZERO;
        for term in terms {
            acc += eval_one(term);
        }
        acc
    }
}

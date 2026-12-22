use crate::algebra::field::{ExtField, F, K};
use crate::algebra::ntt::horner_k_at_base;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Compute the full multilinear equality basis chi_z[x] for x in {0,1}^d (little-endian: z[0] is LSB).
pub fn eq_table<E: ExtField>(z: &[E]) -> Vec<E> {
    let d = z.len();
    if d == 0 {
        return vec![E::ONE];
    }
    #[cfg(feature = "parallel")]
    if d >= 16 {
        let d_lo = d / 2;
        let eq_lo = eq_table_seq(&z[..d_lo]);
        let eq_hi = eq_table_seq(&z[d_lo..]);
        let n_lo = eq_lo.len();
        let len = 1usize << d;
        assert_eq!(len, eq_hi.len() * n_lo);
        let mut out = Vec::with_capacity(len);
        out.spare_capacity_mut()[..len]
            .par_chunks_exact_mut(n_lo)
            .enumerate()
            .for_each(|(hi, chunk)| {
                let scale = eq_hi[hi];
                for (slot, &lo_val) in chunk.iter_mut().zip(eq_lo.iter()) {
                    slot.write(scale * lo_val);
                }
            });
        // SAFETY: `len == eq_hi.len() * n_lo`, so `par_chunks_exact_mut(n_lo)` visits every
        // element of `0..len` exactly once and initializes it via `MaybeUninit::write`.
        unsafe {
            out.set_len(len);
        }
        return out;
    }
    eq_table_seq(z)
}

fn eq_table_seq<E: ExtField>(z: &[E]) -> Vec<E> {
    let mut out = vec![E::ZERO; 1usize << z.len()];
    out[0] = E::ONE;
    for (bit, &zv) in z.iter().enumerate() {
        let half = 1usize << bit;
        let one_minus = E::ONE - zv;
        for i in (0..half).rev() {
            let v = out[i];
            out[i] = v * one_minus;
            out[i + half] = v * zv;
        }
    }
    out
}

/// Maximum inner-tile length `2^SPLIT_MAX_D_LO` (256 elements => <= 240 KiB for 39 K3 points,
/// staying strictly L2-resident and enabling zero-allocation stack scratch buffers).
const SPLIT_MAX_D_LO: usize = 8;
const SPLIT_MAX_N_LO: usize = 1usize << SPLIT_MAX_D_LO;

/// Partition `d` variables into `(d_lo, d_mid, d_hi)` with `d_lo <= 8` (L1/L2-hot inner dot
/// products), `n_hi >= 256` whenever `d >= 16` (ample Rayon parallelism), and tiny total eq tables.
#[inline]
fn split_dims(d: usize) -> (usize, usize, usize) {
    if d >= 16 {
        let d_lo = SPLIT_MAX_D_LO;
        let rem = d - d_lo;
        let d_hi = (rem / 2).max(8).min(rem);
        let d_mid = rem - d_hi;
        (d_lo, d_mid, d_hi)
    } else {
        let d_lo = (d / 2).min(SPLIT_MAX_D_LO);
        (d_lo, 0, d - d_lo)
    }
}

struct SplitEqTables<E: ExtField> {
    d_lo: usize,
    d_mid: usize,
    eq_lo: Vec<Vec<E>>,
    eq_mid: Vec<Vec<E>>,
    eq_hi: Vec<Vec<E>>,
}

impl<E: ExtField> SplitEqTables<E> {
    fn build(points: &[&[E]], d: usize) -> Self {
        let (d_lo, d_mid, d_hi) = split_dims(d);
        let mid_end = d_lo + d_mid;
        #[cfg(not(feature = "parallel"))]
        let _ = d_hi;
        #[cfg(feature = "parallel")]
        let parallel_build = points.len() >= 4 && (d_hi >= 9 || d_mid >= 9);
        #[cfg(not(feature = "parallel"))]
        let parallel_build = false;
        let (eq_lo, eq_mid, eq_hi) = {
            #[cfg(feature = "parallel")]
            if parallel_build {
                let eq_lo = points
                    .par_iter()
                    .map(|pt| eq_table_seq(&pt[..d_lo]))
                    .collect();
                let eq_mid = if d_mid == 0 {
                    Vec::new()
                } else {
                    points
                        .par_iter()
                        .map(|pt| eq_table_seq(&pt[d_lo..mid_end]))
                        .collect()
                };
                let eq_hi = points
                    .par_iter()
                    .map(|pt| eq_table_seq(&pt[mid_end..]))
                    .collect();
                (eq_lo, eq_mid, eq_hi)
            } else {
                let eq_lo = points.iter().map(|pt| eq_table_seq(&pt[..d_lo])).collect();
                let eq_mid = if d_mid == 0 {
                    Vec::new()
                } else {
                    points
                        .iter()
                        .map(|pt| eq_table_seq(&pt[d_lo..mid_end]))
                        .collect()
                };
                let eq_hi = points
                    .iter()
                    .map(|pt| eq_table_seq(&pt[mid_end..]))
                    .collect();
                (eq_lo, eq_mid, eq_hi)
            }
            #[cfg(not(feature = "parallel"))]
            {
                let _ = parallel_build;
                let eq_lo = points.iter().map(|pt| eq_table_seq(&pt[..d_lo])).collect();
                let eq_mid = if d_mid == 0 {
                    Vec::new()
                } else {
                    points
                        .iter()
                        .map(|pt| eq_table_seq(&pt[d_lo..mid_end]))
                        .collect()
                };
                let eq_hi = points
                    .iter()
                    .map(|pt| eq_table_seq(&pt[mid_end..]))
                    .collect();
                (eq_lo, eq_mid, eq_hi)
            }
        };
        Self {
            d_lo,
            d_mid,
            eq_lo,
            eq_mid,
            eq_hi,
        }
    }
}

/// Evaluate MLE of base-field vector `v` at multiple points in a single memory pass using
/// L2-resident 3-way split-eq and deferred 192-bit Goldilocks accumulation.
pub fn mle_multi_f<E: ExtField>(v: &[F], points: &[Vec<E>]) -> Vec<E> {
    if points.is_empty() {
        return Vec::new();
    }
    assert!(v.len().is_power_of_two());
    let d = v.len().trailing_zeros() as usize;
    for pt in points {
        assert_eq!(pt.len(), d);
    }
    if d == 0 {
        return vec![E::from_base(v[0]); points.len()];
    }

    let num_pts = points.len();
    let pt_slices: Vec<&[E]> = points.iter().map(Vec::as_slice).collect();
    let eq = SplitEqTables::build(&pt_slices, d);
    let n_lo = 1usize << eq.d_lo;
    let n_mid = 1usize << eq.d_mid;
    let hi_stride = n_mid * n_lo;

    let eval_hi = |acc: &mut [E], mid_acc: &mut [E], hi: usize, hi_chunk: &[F]| {
        if eq.d_mid == 0 {
            for (p, acc_p) in acc.iter_mut().enumerate() {
                *acc_p += eq.eq_hi[p][hi] * E::dot_ext_base(&eq.eq_lo[p], hi_chunk);
            }
        } else {
            mid_acc.fill(E::ZERO);
            for (mid, chunk) in hi_chunk.chunks_exact(n_lo).enumerate() {
                for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                    *mid_p += eq.eq_mid[p][mid] * E::dot_ext_base(&eq.eq_lo[p], chunk);
                }
            }
            for (p, (acc_p, &mid_p)) in acc.iter_mut().zip(mid_acc.iter()).enumerate() {
                *acc_p += eq.eq_hi[p][hi] * mid_p;
            }
        }
    };

    #[cfg(feature = "parallel")]
    if v.len() >= 4096 {
        return v
            .par_chunks_exact(hi_stride)
            .enumerate()
            .fold(
                || (vec![E::ZERO; num_pts], vec![E::ZERO; num_pts]),
                |(mut acc, mut mid_acc), (hi, hi_chunk)| {
                    eval_hi(&mut acc, &mut mid_acc, hi, hi_chunk);
                    (acc, mid_acc)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(
                || vec![E::ZERO; num_pts],
                |mut a, b| {
                    for i in 0..num_pts {
                        a[i] += b[i];
                    }
                    a
                },
            );
    }
    let mut acc = vec![E::ZERO; num_pts];
    let mut mid_acc = vec![E::ZERO; num_pts];
    for (hi, hi_chunk) in v.chunks_exact(hi_stride).enumerate() {
        eval_hi(&mut acc, &mut mid_acc, hi, hi_chunk);
    }
    acc
}

/// Evaluate MLE of extension-field vector `v` at multiple points in a single memory pass using
/// L2-resident 3-way split-eq and deferred 192-bit Goldilocks accumulation.
pub fn mle_multi_k<E: ExtField>(v: &[E], points: &[Vec<E>]) -> Vec<E> {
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
    let pt_slices: Vec<&[E]> = points.iter().map(Vec::as_slice).collect();
    let eq = SplitEqTables::build(&pt_slices, d);
    let n_lo = 1usize << eq.d_lo;
    let n_mid = 1usize << eq.d_mid;
    let hi_stride = n_mid * n_lo;

    let eval_hi = |acc: &mut [E], mid_acc: &mut [E], hi: usize, hi_chunk: &[E]| {
        if eq.d_mid == 0 {
            for (p, acc_p) in acc.iter_mut().enumerate() {
                *acc_p += eq.eq_hi[p][hi] * E::dot_ext_ext(hi_chunk, &eq.eq_lo[p]);
            }
        } else {
            mid_acc.fill(E::ZERO);
            for (mid, chunk) in hi_chunk.chunks_exact(n_lo).enumerate() {
                for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                    *mid_p += eq.eq_mid[p][mid] * E::dot_ext_ext(chunk, &eq.eq_lo[p]);
                }
            }
            for (p, (acc_p, &mid_p)) in acc.iter_mut().zip(mid_acc.iter()).enumerate() {
                *acc_p += eq.eq_hi[p][hi] * mid_p;
            }
        }
    };

    #[cfg(feature = "parallel")]
    if v.len() >= 2048 {
        return v
            .par_chunks_exact(hi_stride)
            .enumerate()
            .fold(
                || (vec![E::ZERO; num_pts], vec![E::ZERO; num_pts]),
                |(mut acc, mut mid_acc), (hi, hi_chunk)| {
                    eval_hi(&mut acc, &mut mid_acc, hi, hi_chunk);
                    (acc, mid_acc)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(
                || vec![E::ZERO; num_pts],
                |mut a, b| {
                    for i in 0..num_pts {
                        a[i] += b[i];
                    }
                    a
                },
            );
    }
    let mut acc = vec![E::ZERO; num_pts];
    let mut mid_acc = vec![E::ZERO; num_pts];
    for (hi, hi_chunk) in v.chunks_exact(hi_stride).enumerate() {
        eval_hi(&mut acc, &mut mid_acc, hi, hi_chunk);
    }
    acc
}

pub fn mle_f<E: ExtField>(v: &[F], z: &[E]) -> E {
    mle_multi_f(v, &[z.to_vec()])[0]
}

pub fn mle_k<E: ExtField>(v: &[E], z: &[E]) -> E {
    assert_eq!(v.len(), 1usize << z.len());
    if z.is_empty() {
        return v[0];
    }
    if v.len() <= 512 {
        // Zero-allocation sequential fold on stack: fuse first dimension directly from `v`
        // into a half-sized 256-element buffer (avoids copying `v` before folding).
        let mut buf = [E::ZERO; 256];
        let mut len = v.len() >> 1;
        let t0 = z[0];
        for i in 0..len {
            buf[i] = E::lerp(v[2 * i], v[2 * i + 1], t0);
        }
        for &t in &z[1..] {
            let half = len >> 1;
            for i in 0..half {
                buf[i] = E::lerp(buf[2 * i], buf[2 * i + 1], t);
            }
            len = half;
        }
        return buf[0];
    }
    mle_multi_k(v, &[z.to_vec()])[0]
}

/// Compute slopes s_i = \tilde{M_1}(a'_i) - \tilde{M_0}(a'_i) = \tilde{M_1 - M_0}(a'_i)
/// for base-field M of length 2^d and suffix points a'_i of length d - 1.
pub fn slopes_f<E: ExtField>(m: &[F], suffix_points: &[&[E]]) -> Vec<E> {
    if suffix_points.is_empty() {
        return Vec::new();
    }
    let half_len = m.len() >> 1;
    let d_half = half_len.trailing_zeros() as usize;
    let num_pts = suffix_points.len();
    if d_half == 0 {
        let diff = m[1] - m[0];
        return vec![E::from_base(diff); num_pts];
    }

    let eq = SplitEqTables::build(suffix_points, d_half);
    let n_lo = 1usize << eq.d_lo;
    let n_mid = 1usize << eq.d_mid;
    let hi_pair_stride = 2 * n_mid * n_lo;

    let eval_hi = |acc: &mut [E], mid_acc: &mut [E], hi: usize, hi_pair_chunk: &[F]| {
        let mut diff_buf = [F::ZERO; SPLIT_MAX_N_LO];
        let diff_slice = &mut diff_buf[..n_lo];
        if eq.d_mid == 0 {
            for lo in 0..n_lo {
                diff_slice[lo] = hi_pair_chunk[2 * lo + 1] - hi_pair_chunk[2 * lo];
            }
            for (p, acc_p) in acc.iter_mut().enumerate() {
                *acc_p += eq.eq_hi[p][hi] * E::dot_ext_base(&eq.eq_lo[p], diff_slice);
            }
        } else {
            mid_acc.fill(E::ZERO);
            for (mid, pair_chunk) in hi_pair_chunk.chunks_exact(2 * n_lo).enumerate() {
                for lo in 0..n_lo {
                    diff_slice[lo] = pair_chunk[2 * lo + 1] - pair_chunk[2 * lo];
                }
                for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                    *mid_p += eq.eq_mid[p][mid] * E::dot_ext_base(&eq.eq_lo[p], diff_slice);
                }
            }
            for (p, (acc_p, &mid_p)) in acc.iter_mut().zip(mid_acc.iter()).enumerate() {
                *acc_p += eq.eq_hi[p][hi] * mid_p;
            }
        }
    };

    #[cfg(feature = "parallel")]
    if half_len >= 2048 {
        return m
            .par_chunks_exact(hi_pair_stride)
            .enumerate()
            .fold(
                || (vec![E::ZERO; num_pts], vec![E::ZERO; num_pts]),
                |(mut acc, mut mid_acc), (hi, hi_pair_chunk)| {
                    eval_hi(&mut acc, &mut mid_acc, hi, hi_pair_chunk);
                    (acc, mid_acc)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(
                || vec![E::ZERO; num_pts],
                |mut a, b| {
                    for i in 0..num_pts {
                        a[i] += b[i];
                    }
                    a
                },
            );
    }
    let mut acc = vec![E::ZERO; num_pts];
    let mut mid_acc = vec![E::ZERO; num_pts];
    for (hi, hi_pair_chunk) in m.chunks_exact(hi_pair_stride).enumerate() {
        eval_hi(&mut acc, &mut mid_acc, hi, hi_pair_chunk);
    }
    acc
}

/// Compute slopes s_i = \tilde{M_1 - M_0}(a'_i) for extension-field M of length 2^d.
pub fn slopes_k<E: ExtField>(m: &[E], suffix_points: &[&[E]]) -> Vec<E> {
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

    let eq = SplitEqTables::build(suffix_points, d_half);
    let n_lo = 1usize << eq.d_lo;
    let n_mid = 1usize << eq.d_mid;
    let hi_pair_stride = 2 * n_mid * n_lo;

    let eval_hi = |acc: &mut [E], mid_acc: &mut [E], hi: usize, hi_pair_chunk: &[E]| {
        let mut diff_buf = [E::ZERO; SPLIT_MAX_N_LO];
        let diff_slice = &mut diff_buf[..n_lo];
        if eq.d_mid == 0 {
            for lo in 0..n_lo {
                diff_slice[lo] = hi_pair_chunk[2 * lo + 1] - hi_pair_chunk[2 * lo];
            }
            for (p, acc_p) in acc.iter_mut().enumerate() {
                *acc_p += eq.eq_hi[p][hi] * E::dot_ext_ext(diff_slice, &eq.eq_lo[p]);
            }
        } else {
            mid_acc.fill(E::ZERO);
            for (mid, pair_chunk) in hi_pair_chunk.chunks_exact(2 * n_lo).enumerate() {
                for lo in 0..n_lo {
                    diff_slice[lo] = pair_chunk[2 * lo + 1] - pair_chunk[2 * lo];
                }
                for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                    *mid_p += eq.eq_mid[p][mid] * E::dot_ext_ext(diff_slice, &eq.eq_lo[p]);
                }
            }
            for (p, (acc_p, &mid_p)) in acc.iter_mut().zip(mid_acc.iter()).enumerate() {
                *acc_p += eq.eq_hi[p][hi] * mid_p;
            }
        }
    };

    #[cfg(feature = "parallel")]
    if half_len >= 2048 {
        return m
            .par_chunks_exact(hi_pair_stride)
            .enumerate()
            .fold(
                || (vec![E::ZERO; num_pts], vec![E::ZERO; num_pts]),
                |(mut acc, mut mid_acc), (hi, hi_pair_chunk)| {
                    eval_hi(&mut acc, &mut mid_acc, hi, hi_pair_chunk);
                    (acc, mid_acc)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(
                || vec![E::ZERO; num_pts],
                |mut a, b| {
                    for i in 0..num_pts {
                        a[i] += b[i];
                    }
                    a
                },
            );
    }
    let mut acc = vec![E::ZERO; num_pts];
    let mut mid_acc = vec![E::ZERO; num_pts];
    for (hi, hi_pair_chunk) in m.chunks_exact(hi_pair_stride).enumerate() {
        eval_hi(&mut acc, &mut mid_acc, hi, hi_pair_chunk);
    }
    acc
}

/// Compute fresh endpoint pairs (\tilde{M_0}(q_m), \tilde{M_1}(q_m)) for base-field M.
pub fn fresh_evals_f<E: ExtField>(m: &[F], fresh_points: &[Vec<E>]) -> Vec<(E, E)> {
    if fresh_points.is_empty() {
        return Vec::new();
    }
    let half_len = m.len() >> 1;
    let d_half = half_len.trailing_zeros() as usize;
    let num_pts = fresh_points.len();
    if d_half == 0 {
        return vec![(E::from_base(m[0]), E::from_base(m[1])); num_pts];
    }

    let pt_slices: Vec<&[E]> = fresh_points.iter().map(Vec::as_slice).collect();
    let eq = SplitEqTables::build(&pt_slices, d_half);
    let n_lo = 1usize << eq.d_lo;
    let n_mid = 1usize << eq.d_mid;
    let hi_pair_stride = 2 * n_mid * n_lo;

    let eval_hi = |acc: &mut [(E, E)], mid_acc: &mut [(E, E)], hi: usize, hi_pair_chunk: &[F]| {
        let mut ev_buf = [F::ZERO; SPLIT_MAX_N_LO];
        let mut od_buf = [F::ZERO; SPLIT_MAX_N_LO];
        let ev_slice = &mut ev_buf[..n_lo];
        let od_slice = &mut od_buf[..n_lo];
        if eq.d_mid == 0 {
            for lo in 0..n_lo {
                ev_slice[lo] = hi_pair_chunk[2 * lo];
                od_slice[lo] = hi_pair_chunk[2 * lo + 1];
            }
            for (p, acc_p) in acc.iter_mut().enumerate() {
                let eh = eq.eq_hi[p][hi];
                acc_p.0 += eh * E::dot_ext_base(&eq.eq_lo[p], ev_slice);
                acc_p.1 += eh * E::dot_ext_base(&eq.eq_lo[p], od_slice);
            }
        } else {
            mid_acc.fill((E::ZERO, E::ZERO));
            for (mid, pair_chunk) in hi_pair_chunk.chunks_exact(2 * n_lo).enumerate() {
                for lo in 0..n_lo {
                    ev_slice[lo] = pair_chunk[2 * lo];
                    od_slice[lo] = pair_chunk[2 * lo + 1];
                }
                for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                    let em = eq.eq_mid[p][mid];
                    mid_p.0 += em * E::dot_ext_base(&eq.eq_lo[p], ev_slice);
                    mid_p.1 += em * E::dot_ext_base(&eq.eq_lo[p], od_slice);
                }
            }
            for (p, (acc_p, &mid_p)) in acc.iter_mut().zip(mid_acc.iter()).enumerate() {
                let eh = eq.eq_hi[p][hi];
                acc_p.0 += eh * mid_p.0;
                acc_p.1 += eh * mid_p.1;
            }
        }
    };

    #[cfg(feature = "parallel")]
    if half_len >= 2048 {
        return m
            .par_chunks_exact(hi_pair_stride)
            .enumerate()
            .fold(
                || {
                    (
                        vec![(E::ZERO, E::ZERO); num_pts],
                        vec![(E::ZERO, E::ZERO); num_pts],
                    )
                },
                |(mut acc, mut mid_acc), (hi, hi_pair_chunk)| {
                    eval_hi(&mut acc, &mut mid_acc, hi, hi_pair_chunk);
                    (acc, mid_acc)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(
                || vec![(E::ZERO, E::ZERO); num_pts],
                |mut a, b| {
                    for i in 0..num_pts {
                        a[i].0 += b[i].0;
                        a[i].1 += b[i].1;
                    }
                    a
                },
            );
    }
    let mut acc = vec![(E::ZERO, E::ZERO); num_pts];
    let mut mid_acc = vec![(E::ZERO, E::ZERO); num_pts];
    for (hi, hi_pair_chunk) in m.chunks_exact(hi_pair_stride).enumerate() {
        eval_hi(&mut acc, &mut mid_acc, hi, hi_pair_chunk);
    }
    acc
}

/// Compute fresh endpoint pairs (\tilde{M_0}(q_m), \tilde{M_1}(q_m)) for extension-field M.
pub fn fresh_evals_k<E: ExtField>(m: &[E], fresh_points: &[Vec<E>]) -> Vec<(E, E)> {
    if fresh_points.is_empty() {
        return Vec::new();
    }
    let half_len = m.len() >> 1;
    let d_half = half_len.trailing_zeros() as usize;
    let num_pts = fresh_points.len();
    if d_half == 0 {
        return vec![(m[0], m[1]); num_pts];
    }

    let pt_slices: Vec<&[E]> = fresh_points.iter().map(Vec::as_slice).collect();
    let eq = SplitEqTables::build(&pt_slices, d_half);
    let n_lo = 1usize << eq.d_lo;
    let n_mid = 1usize << eq.d_mid;
    let hi_pair_stride = 2 * n_mid * n_lo;

    let eval_hi = |acc: &mut [(E, E)], mid_acc: &mut [(E, E)], hi: usize, hi_pair_chunk: &[E]| {
        let mut ev_buf = [E::ZERO; SPLIT_MAX_N_LO];
        let mut od_buf = [E::ZERO; SPLIT_MAX_N_LO];
        let ev_slice = &mut ev_buf[..n_lo];
        let od_slice = &mut od_buf[..n_lo];
        if eq.d_mid == 0 {
            for lo in 0..n_lo {
                ev_slice[lo] = hi_pair_chunk[2 * lo];
                od_slice[lo] = hi_pair_chunk[2 * lo + 1];
            }
            for (p, acc_p) in acc.iter_mut().enumerate() {
                let eh = eq.eq_hi[p][hi];
                acc_p.0 += eh * E::dot_ext_ext(ev_slice, &eq.eq_lo[p]);
                acc_p.1 += eh * E::dot_ext_ext(od_slice, &eq.eq_lo[p]);
            }
        } else {
            mid_acc.fill((E::ZERO, E::ZERO));
            for (mid, pair_chunk) in hi_pair_chunk.chunks_exact(2 * n_lo).enumerate() {
                for lo in 0..n_lo {
                    ev_slice[lo] = pair_chunk[2 * lo];
                    od_slice[lo] = pair_chunk[2 * lo + 1];
                }
                for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                    let em = eq.eq_mid[p][mid];
                    mid_p.0 += em * E::dot_ext_ext(ev_slice, &eq.eq_lo[p]);
                    mid_p.1 += em * E::dot_ext_ext(od_slice, &eq.eq_lo[p]);
                }
            }
            for (p, (acc_p, &mid_p)) in acc.iter_mut().zip(mid_acc.iter()).enumerate() {
                let eh = eq.eq_hi[p][hi];
                acc_p.0 += eh * mid_p.0;
                acc_p.1 += eh * mid_p.1;
            }
        }
    };

    #[cfg(feature = "parallel")]
    if half_len >= 2048 {
        return m
            .par_chunks_exact(hi_pair_stride)
            .enumerate()
            .fold(
                || {
                    (
                        vec![(E::ZERO, E::ZERO); num_pts],
                        vec![(E::ZERO, E::ZERO); num_pts],
                    )
                },
                |(mut acc, mut mid_acc), (hi, hi_pair_chunk)| {
                    eval_hi(&mut acc, &mut mid_acc, hi, hi_pair_chunk);
                    (acc, mid_acc)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(
                || vec![(E::ZERO, E::ZERO); num_pts],
                |mut a, b| {
                    for i in 0..num_pts {
                        a[i].0 += b[i].0;
                        a[i].1 += b[i].1;
                    }
                    a
                },
            );
    }
    let mut acc = vec![(E::ZERO, E::ZERO); num_pts];
    let mut mid_acc = vec![(E::ZERO, E::ZERO); num_pts];
    for (hi, hi_pair_chunk) in m.chunks_exact(hi_pair_stride).enumerate() {
        eval_hi(&mut acc, &mut mid_acc, hi, hi_pair_chunk);
    }
    acc
}

/// Compute sumcheck quadratic coefficients (H_0, H_2) for base-field M and extension-field W.
pub fn sumcheck_quad_f<E: ExtField>(m: &[F], w: &[E]) -> (E, E) {
    assert_eq!(m.len(), w.len());
    assert!(m.len() >= 2 && m.len().is_multiple_of(2));
    #[cfg(feature = "parallel")]
    if m.len() >= 4096 {
        const CHUNK_PAIRS: usize = 2048;
        return m
            .par_chunks(2 * CHUNK_PAIRS)
            .zip(w.par_chunks(2 * CHUNK_PAIRS))
            .map(|(mc, wc)| {
                let mut h0 = E::ZERO;
                let mut h2 = E::ZERO;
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
            .reduce(|| (E::ZERO, E::ZERO), |a, b| (a.0 + b.0, a.1 + b.1));
    }
    let mut h0 = E::ZERO;
    let mut h2 = E::ZERO;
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

/// Compute sumcheck quadratic coefficients (H_0, H_2) for extension-field M and W.
pub fn sumcheck_quad_k<E: ExtField>(m: &[E], w: &[E]) -> (E, E) {
    assert_eq!(m.len(), w.len());
    assert!(m.len() >= 2 && m.len().is_multiple_of(2));
    #[cfg(feature = "parallel")]
    if m.len() >= 4096 {
        const CHUNK_PAIRS: usize = 2048;
        return m
            .par_chunks(2 * CHUNK_PAIRS)
            .zip(w.par_chunks(2 * CHUNK_PAIRS))
            .map(|(mc, wc)| {
                let mut h0 = E::ZERO;
                let mut h2 = E::ZERO;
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
            .reduce(|| (E::ZERO, E::ZERO), |a, b| (a.0 + b.0, a.1 + b.1));
    }
    let mut h0 = E::ZERO;
    let mut h2 = E::ZERO;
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

/// Fold base-field vector `m` by `beta` into extension-field vector of half the length.
pub fn fold_f_to_k<E: ExtField>(m: &[F], beta: E) -> Vec<E> {
    assert!(m.len() >= 2 && m.len().is_multiple_of(2));
    let half = m.len() >> 1;
    #[cfg(feature = "parallel")]
    if half >= 2048 {
        return (0..half)
            .into_par_iter()
            .map(|idx| E::lerp_base(m[2 * idx], m[2 * idx + 1], beta))
            .collect();
    }
    (0..half)
        .map(|i| E::lerp_base(m[2 * i], m[2 * i + 1], beta))
        .collect()
}

/// Fold extension-field vector `v` by `beta` into half the length.
pub fn fold_k<E: ExtField>(v: &[E], beta: E) -> Vec<E> {
    assert!(v.len() >= 2 && v.len().is_multiple_of(2));
    let half = v.len() >> 1;
    #[cfg(feature = "parallel")]
    if half >= 2048 {
        return (0..half)
            .into_par_iter()
            .map(|idx| E::lerp(v[2 * idx], v[2 * idx + 1], beta))
            .collect();
    }
    (0..half)
        .map(|i| E::lerp(v[2 * i], v[2 * i + 1], beta))
        .collect()
}

/// Add `sum_m coeff_m * chi_{q_m}` into `w` in-place using split-eq (zero full-size allocations).
pub fn add_scaled_eqs<E: ExtField>(w: &mut [E], terms: &[(E, &[E])]) {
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
    let eq_lo: Vec<Vec<E>> = terms
        .iter()
        .map(|&(_, pt)| eq_table_seq(&pt[..d_lo]))
        .collect();
    let eq_hi: Vec<Vec<E>> = terms
        .iter()
        .map(|&(_, pt)| eq_table_seq(&pt[d_lo..]))
        .collect();

    #[cfg(feature = "parallel")]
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
        return;
    }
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

/// Add `sum_l coeff_l * (1, x_l, x_l^2, ..., x_l^{k-1})` into `w` in-place.
pub fn add_scaled_pows<E: ExtField>(w: &mut [E], terms: &[(E, F)]) {
    if terms.is_empty() {
        return;
    }
    #[cfg(feature = "parallel")]
    if w.len() >= 2048 {
        const CHUNK: usize = 1024;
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
        return;
    }
    for &(coeff, x) in terms {
        let mut cur = coeff;
        for slot in w.iter_mut() {
            *slot += cur;
            cur = cur.mul_base(x);
        }
    }
}

/// Fold a single column of width 2^b with precomputed eq(rs) weights.
#[inline]
pub fn dot_col_f<E: ExtField>(col: &[F], weights: &[E]) -> E {
    E::dot_ext_base(weights, col)
}

#[inline]
pub fn dot_col_k<E: ExtField>(col: &[E], weights: &[E]) -> E {
    E::dot_ext_ext(col, weights)
}

/// Deferred linear-weight term used by the sublinear verifier.
#[derive(Debug, Clone)]
pub enum DeferredKind<E: ExtField = K> {
    Eq(Vec<E>),
    Pow(F),
}

#[derive(Debug, Clone)]
pub struct DeferredTerm<E: ExtField = K> {
    pub coeff: E,
    pub start_chal: usize,
    pub kind: DeferredKind<E>,
}

/// Evaluate the deferred inner product <g, W> directly against explicit terminal vector `g`.
pub fn eval_deferred_direct<E: ExtField>(
    terms: &[DeferredTerm<E>],
    challenges: &[E],
    terminal_g: &[E],
    parallel: bool,
) -> E {
    debug_assert!(terminal_g.len().is_power_of_two());
    let z_f = terminal_g.len().trailing_zeros() as usize;
    let eval_one = |term: &DeferredTerm<E>| -> E {
        let prefix = &challenges[term.start_chal..];
        let s = prefix.len();
        let (weight, val) = match &term.kind {
            DeferredKind::Eq(a) => {
                debug_assert_eq!(a.len(), s + z_f);
                let mut w = E::ONE;
                for (&ai, &ri) in a[..s].iter().zip(prefix.iter()) {
                    w *= E::lerp(E::ONE - ai, ai, ri);
                }
                let v = mle_k(terminal_g, &a[s..]);
                (w, v)
            }
            DeferredKind::Pow(x) => {
                let mut w = E::ONE;
                let mut cur_x = *x;
                for &ri in prefix {
                    w *= E::lerp_base(F::ONE, cur_x, ri);
                    cur_x = cur_x.square();
                }
                let v = horner_k_at_base(terminal_g, cur_x);
                (w, v)
            }
        };
        term.coeff * weight * val
    };

    #[cfg(feature = "parallel")]
    if parallel && terms.len() >= 32 {
        // Coarse chunks (~16 terms/chunk, capped at ~16 tasks) keep per-task work above Rayon
        // dispatch latency and avoid over-splitting ~100-270 tiny terms across 32 threads.
        let chunk_size = (terms.len() / 16).max(16);
        return terms
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut local = E::ZERO;
                for term in chunk {
                    local += eval_one(term);
                }
                local
            })
            .reduce(|| E::ZERO, |a, b| a + b);
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    let mut acc = E::ZERO;
    for term in terms {
        acc += eval_one(term);
    }
    acc
}

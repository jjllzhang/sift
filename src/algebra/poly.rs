//! Multilinear evaluation, folding, sumcheck, and deferred constraint kernels
//! accelerated with Plonky3 `PackedField` / `PackedFieldExtension` SIMD.

use crate::algebra::field::{
    BasedVectorSpace, ExtensionField, Field, Goldilocks, K, PackedFieldExtension, PackedValue,
    PrimeCharacteristicRing, dot_ext_base, dot_ext_ext, lerp, lerp_base, sum_packed_ext,
};
use crate::algebra::ntt::horner_k_at_base_batch;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::mem::MaybeUninit;

type P = <Goldilocks as Field>::Packing;

/// Pack a slice of extension elements of length divisible by `P::WIDTH` into `E::ExtensionPacking`.
#[inline]
fn pack_ext_vec<E: ExtensionField<Goldilocks>>(xs: &[E]) -> Vec<E::ExtensionPacking> {
    let w = P::WIDTH;
    debug_assert_eq!(xs.len() % w, 0);
    let mut out = Vec::with_capacity(xs.len() / w);
    for chunk in xs.chunks_exact(w) {
        out.push(E::ExtensionPacking::from_ext_slice(chunk));
    }
    out
}

/// Inner product between pre-packed extension slice `a_packed` and pre-packed base slice `bp`,
/// dispatching `K2`/`K3` through Plonky3's delayed-reduction `P::dot_product::<4>` kernel.
#[inline(always)]
fn dot_prepacked_ext_packed_base<E: ExtensionField<Goldilocks>>(
    a_packed: &[E::ExtensionPacking],
    bp: &[P],
) -> E {
    debug_assert_eq!(a_packed.len(), bp.len());
    let n = a_packed.len();
    if E::DIMENSION == 2 {
        let mut c0 = P::ZERO;
        let mut c1 = P::ZERO;
        let mut i = 0usize;
        while i + 4 <= n {
            let b4 = [bp[i], bp[i + 1], bp[i + 2], bp[i + 3]];
            let s0 = a_packed[i].as_basis_coefficients_slice();
            let s1 = a_packed[i + 1].as_basis_coefficients_slice();
            let s2 = a_packed[i + 2].as_basis_coefficients_slice();
            let s3 = a_packed[i + 3].as_basis_coefficients_slice();
            c0 += P::dot_product::<4>(&[s0[0], s1[0], s2[0], s3[0]], &b4);
            c1 += P::dot_product::<4>(&[s0[1], s1[1], s2[1], s3[1]], &b4);
            i += 4;
        }
        while i < n {
            let s = a_packed[i].as_basis_coefficients_slice();
            let bv = bp[i];
            c0 += s[0] * bv;
            c1 += s[1] * bv;
            i += 1;
        }
        let limbs = [
            c0.as_slice().iter().copied().sum::<Goldilocks>(),
            c1.as_slice().iter().copied().sum::<Goldilocks>(),
        ];
        E::from_basis_coefficients_slice(&limbs).expect("dimension 2")
    } else if E::DIMENSION == 3 {
        let mut c0 = P::ZERO;
        let mut c1 = P::ZERO;
        let mut c2 = P::ZERO;
        let mut i = 0usize;
        while i + 4 <= n {
            let b4 = [bp[i], bp[i + 1], bp[i + 2], bp[i + 3]];
            let s0 = a_packed[i].as_basis_coefficients_slice();
            let s1 = a_packed[i + 1].as_basis_coefficients_slice();
            let s2 = a_packed[i + 2].as_basis_coefficients_slice();
            let s3 = a_packed[i + 3].as_basis_coefficients_slice();
            c0 += P::dot_product::<4>(&[s0[0], s1[0], s2[0], s3[0]], &b4);
            c1 += P::dot_product::<4>(&[s0[1], s1[1], s2[1], s3[1]], &b4);
            c2 += P::dot_product::<4>(&[s0[2], s1[2], s2[2], s3[2]], &b4);
            i += 4;
        }
        while i < n {
            let s = a_packed[i].as_basis_coefficients_slice();
            let bv = bp[i];
            c0 += s[0] * bv;
            c1 += s[1] * bv;
            c2 += s[2] * bv;
            i += 1;
        }
        let limbs = [
            c0.as_slice().iter().copied().sum::<Goldilocks>(),
            c1.as_slice().iter().copied().sum::<Goldilocks>(),
            c2.as_slice().iter().copied().sum::<Goldilocks>(),
        ];
        E::from_basis_coefficients_slice(&limbs).expect("dimension 3")
    } else {
        let mut acc = E::ExtensionPacking::ZERO;
        for (&av, &bv) in a_packed.iter().zip(bp.iter()) {
            acc += av * bv;
        }
        sum_packed_ext::<E>(acc)
    }
}

/// Inner product between pre-packed extension vector `a_packed` and contiguous base slice `b`.
#[inline(always)]
fn dot_prepacked_ext_base<E: ExtensionField<Goldilocks>>(
    a_packed: &[E::ExtensionPacking],
    b: &[Goldilocks],
) -> E {
    dot_prepacked_ext_packed_base::<E>(a_packed, P::pack_slice(b))
}

/// Inner product between two pre-packed extension slices with 4-way unrolled accumulators.
#[inline(always)]
fn dot_prepacked_ext_ext<E: ExtensionField<Goldilocks>>(
    a_packed: &[E::ExtensionPacking],
    b_packed: &[E::ExtensionPacking],
) -> E {
    debug_assert_eq!(a_packed.len(), b_packed.len());
    let n = a_packed.len();
    let mut acc0 = E::ExtensionPacking::ZERO;
    let mut acc1 = E::ExtensionPacking::ZERO;
    let mut acc2 = E::ExtensionPacking::ZERO;
    let mut acc3 = E::ExtensionPacking::ZERO;
    let mut i = 0usize;
    while i + 4 <= n {
        acc0 += a_packed[i] * b_packed[i];
        acc1 += a_packed[i + 1] * b_packed[i + 1];
        acc2 += a_packed[i + 2] * b_packed[i + 2];
        acc3 += a_packed[i + 3] * b_packed[i + 3];
        i += 4;
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    while i < n {
        acc += a_packed[i] * b_packed[i];
        i += 1;
    }
    sum_packed_ext::<E>(acc)
}

/// Compute the full multilinear equality basis `chi_z[x]` for `x in {0,1}^d` (little-endian: `z[0]` is LSB).
pub fn eq_table<E: ExtensionField<Goldilocks>>(z: &[E]) -> Vec<E> {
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
        let w = P::WIDTH;
        let eq_lo_packed = (w > 1 && n_lo >= w).then(|| pack_ext_vec(&eq_lo));

        let mut out = Vec::with_capacity(len);
        out.spare_capacity_mut()[..len]
            .par_chunks_exact_mut(n_lo)
            .enumerate()
            .for_each(|(hi, chunk)| {
                let scale = eq_hi[hi];
                if let Some(ref lo_p) = eq_lo_packed {
                    let mut tmp = [E::ZERO; 16];
                    debug_assert!(w <= tmp.len());
                    for (j, &lp) in lo_p.iter().enumerate() {
                        (lp * scale).to_ext_slice(&mut tmp[..w]);
                        let base = j * w;
                        for l in 0..w {
                            chunk[base + l].write(tmp[l]);
                        }
                    }
                } else {
                    for (slot, &lo_val) in chunk.iter_mut().zip(eq_lo.iter()) {
                        slot.write(scale * lo_val);
                    }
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

fn eq_table_seq<E: ExtensionField<Goldilocks>>(z: &[E]) -> Vec<E> {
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

/// Maximum inner-tile length `2^SPLIT_MAX_D_LO` (256 elements => stays L1/L2-resident).
const SPLIT_MAX_D_LO: usize = 8;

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

struct SplitEqTables<E: ExtensionField<Goldilocks>> {
    d_lo: usize,
    d_mid: usize,
    eq_lo: Vec<Vec<E>>,
    eq_lo_packed: Option<Vec<Vec<E::ExtensionPacking>>>,
    eq_mid: Vec<Vec<E>>,
    eq_hi: Vec<Vec<E>>,
}

impl<E: ExtensionField<Goldilocks>> SplitEqTables<E> {
    fn build(points: &[&[E]], d: usize) -> Self {
        let (d_lo, d_mid, d_hi) = split_dims(d);
        let mid_end = d_lo + d_mid;
        #[cfg(not(feature = "parallel"))]
        let _ = d_hi;
        #[cfg(feature = "parallel")]
        let parallel_build = points.len() >= 4 && (d_hi >= 9 || d_mid >= 9);
        #[cfg(not(feature = "parallel"))]
        let parallel_build = false;
        let (eq_lo, eq_mid, eq_hi): (Vec<Vec<E>>, Vec<Vec<E>>, Vec<Vec<E>>) = {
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
        let n_lo = 1usize << d_lo;
        let eq_lo_packed = (P::WIDTH > 1 && n_lo >= P::WIDTH)
            .then(|| eq_lo.iter().map(|v| pack_ext_vec(v)).collect());
        Self {
            d_lo,
            d_mid,
            eq_lo,
            eq_lo_packed,
            eq_mid,
            eq_hi,
        }
    }
}

/// Evaluate MLE of base-field vector `v` at multiple points in a single memory pass using
/// L2-resident 3-way split-eq and pre-packed Plonky3 SIMD inner products.
pub fn mle_multi_f<E: ExtensionField<Goldilocks>>(v: &[Goldilocks], points: &[Vec<E>]) -> Vec<E> {
    if points.is_empty() {
        return Vec::new();
    }
    assert!(v.len().is_power_of_two());
    let d = v.len().trailing_zeros() as usize;
    for pt in points {
        assert_eq!(pt.len(), d);
    }
    if d == 0 {
        return vec![E::from(v[0]); points.len()];
    }

    let num_pts = points.len();
    let pt_slices: Vec<&[E]> = points.iter().map(Vec::as_slice).collect();
    let eq = SplitEqTables::build(&pt_slices, d);
    let n_lo = 1usize << eq.d_lo;
    let n_mid = 1usize << eq.d_mid;
    let hi_stride = n_mid * n_lo;

    let eval_hi = |acc: &mut [E], mid_acc: &mut [E], hi: usize, hi_chunk: &[Goldilocks]| {
        if eq.d_mid == 0 {
            if let Some(ref eq_lo_p) = eq.eq_lo_packed {
                for (p, acc_p) in acc.iter_mut().enumerate() {
                    *acc_p += eq.eq_hi[p][hi] * dot_prepacked_ext_base::<E>(&eq_lo_p[p], hi_chunk);
                }
            } else {
                for (p, acc_p) in acc.iter_mut().enumerate() {
                    *acc_p += eq.eq_hi[p][hi] * dot_ext_base(&eq.eq_lo[p], hi_chunk);
                }
            }
        } else {
            mid_acc.fill(E::ZERO);
            if let Some(ref eq_lo_p) = eq.eq_lo_packed {
                for (mid, chunk) in hi_chunk.chunks_exact(n_lo).enumerate() {
                    for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                        *mid_p +=
                            eq.eq_mid[p][mid] * dot_prepacked_ext_base::<E>(&eq_lo_p[p], chunk);
                    }
                }
            } else {
                for (mid, chunk) in hi_chunk.chunks_exact(n_lo).enumerate() {
                    for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                        *mid_p += eq.eq_mid[p][mid] * dot_ext_base(&eq.eq_lo[p], chunk);
                    }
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
/// L2-resident 3-way split-eq and pre-packed Plonky3 SIMD inner products.
pub fn mle_multi_k<E: ExtensionField<Goldilocks>>(v: &[E], points: &[Vec<E>]) -> Vec<E> {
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
    let w = P::WIDTH;
    let n_lo_p = if eq.eq_lo_packed.is_some() {
        n_lo / w
    } else {
        0
    };

    let eval_hi = |acc: &mut [E],
                   mid_acc: &mut [E],
                   chunk_ps: &mut [E::ExtensionPacking],
                   hi: usize,
                   hi_chunk: &[E]| {
        if let Some(ref eq_lo_p) = eq.eq_lo_packed {
            if eq.d_mid == 0 {
                for (slot, sc) in chunk_ps.iter_mut().zip(hi_chunk.chunks_exact(w)) {
                    *slot = E::ExtensionPacking::from_ext_slice(sc);
                }
                for (p, acc_p) in acc.iter_mut().enumerate() {
                    *acc_p += eq.eq_hi[p][hi] * dot_prepacked_ext_ext::<E>(chunk_ps, &eq_lo_p[p]);
                }
            } else {
                mid_acc.fill(E::ZERO);
                for (mid, chunk) in hi_chunk.chunks_exact(n_lo).enumerate() {
                    for (slot, sc) in chunk_ps.iter_mut().zip(chunk.chunks_exact(w)) {
                        *slot = E::ExtensionPacking::from_ext_slice(sc);
                    }
                    for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                        *mid_p +=
                            eq.eq_mid[p][mid] * dot_prepacked_ext_ext::<E>(chunk_ps, &eq_lo_p[p]);
                    }
                }
                for (p, (acc_p, &mid_p)) in acc.iter_mut().zip(mid_acc.iter()).enumerate() {
                    *acc_p += eq.eq_hi[p][hi] * mid_p;
                }
            }
        } else if eq.d_mid == 0 {
            for (p, acc_p) in acc.iter_mut().enumerate() {
                *acc_p += eq.eq_hi[p][hi] * dot_ext_ext(hi_chunk, &eq.eq_lo[p]);
            }
        } else {
            mid_acc.fill(E::ZERO);
            for (mid, chunk) in hi_chunk.chunks_exact(n_lo).enumerate() {
                for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                    *mid_p += eq.eq_mid[p][mid] * dot_ext_ext(chunk, &eq.eq_lo[p]);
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
                || {
                    (
                        vec![E::ZERO; num_pts],
                        vec![E::ZERO; num_pts],
                        vec![E::ExtensionPacking::ZERO; n_lo_p],
                    )
                },
                |(mut acc, mut mid_acc, mut chunk_ps), (hi, hi_chunk)| {
                    eval_hi(&mut acc, &mut mid_acc, &mut chunk_ps, hi, hi_chunk);
                    (acc, mid_acc, chunk_ps)
                },
            )
            .map(|(acc, _, _)| acc)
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
    let mut chunk_ps = vec![E::ExtensionPacking::ZERO; n_lo_p];
    for (hi, hi_chunk) in v.chunks_exact(hi_stride).enumerate() {
        eval_hi(&mut acc, &mut mid_acc, &mut chunk_ps, hi, hi_chunk);
    }
    acc
}

pub fn mle_f<E: ExtensionField<Goldilocks>>(v: &[Goldilocks], z: &[E]) -> E {
    mle_multi_f(v, &[z.to_vec()])[0]
}

pub fn mle_k<E: ExtensionField<Goldilocks>>(v: &[E], z: &[E]) -> E {
    assert_eq!(v.len(), 1usize << z.len());
    if z.is_empty() {
        return v[0];
    }
    if v.len() <= 512 {
        let mut buf = [E::ZERO; 256];
        let mut len = v.len() >> 1;
        let t0 = z[0];
        let w = P::WIDTH;
        if w > 1 && len >= w {
            let t0_p = E::ExtensionPacking::from(t0);
            let mut i = 0usize;
            while i + w <= len {
                let blk = &v[2 * i..2 * (i + w)];
                let v0 = E::ExtensionPacking::from_ext_fn(|l| blk[2 * l]);
                let v1 = E::ExtensionPacking::from_ext_fn(|l| blk[2 * l + 1]);
                (v0 + (v1 - v0) * t0_p).to_ext_slice(&mut buf[i..i + w]);
                i += w;
            }
            while i < len {
                buf[i] = lerp(v[2 * i], v[2 * i + 1], t0);
                i += 1;
            }
        } else {
            for i in 0..len {
                buf[i] = lerp(v[2 * i], v[2 * i + 1], t0);
            }
        }
        for &t in &z[1..] {
            let half = len >> 1;
            if w > 1 && half >= w {
                let t_p = E::ExtensionPacking::from(t);
                let mut i = 0usize;
                while i + w <= half {
                    let v0 = E::ExtensionPacking::from_ext_fn(|l| buf[2 * (i + l)]);
                    let v1 = E::ExtensionPacking::from_ext_fn(|l| buf[2 * (i + l) + 1]);
                    (v0 + (v1 - v0) * t_p).to_ext_slice(&mut buf[i..i + w]);
                    i += w;
                }
                while i < half {
                    buf[i] = lerp(buf[2 * i], buf[2 * i + 1], t);
                    i += 1;
                }
            } else {
                for i in 0..half {
                    buf[i] = lerp(buf[2 * i], buf[2 * i + 1], t);
                }
            }
            len = half;
        }
        return buf[0];
    }
    mle_multi_k(v, &[z.to_vec()])[0]
}

/// Evaluate the same small multilinear polynomial `v` (`v.len() <= 512`) at multiple points
/// simultaneously using cross-point SOA SIMD (`P::WIDTH` points per pass, fused rounds 0+1).
pub fn mle_k_batch<E: ExtensionField<Goldilocks>>(v: &[E], points: &[&[E]], out: &mut [E]) {
    assert_eq!(points.len(), out.len());
    if points.is_empty() {
        return;
    }
    let w = P::WIDTH;
    if w <= 1 || v.len() < 4 || v.len() > 512 || points.len() <= 1 {
        for (&pt, dst) in points.iter().zip(out.iter_mut()) {
            *dst = mle_k(v, pt);
        }
        return;
    }
    debug_assert!(v.len().is_power_of_two());
    let z = v.len().trailing_zeros() as usize;
    let qlen = v.len() >> 2;
    let mut buf = [E::ExtensionPacking::ZERO; 128];
    let mut lanes = [E::ZERO; 16];
    debug_assert!(w <= lanes.len());

    for (pt_chunk, out_chunk) in points.chunks(w).zip(out.chunks_mut(w)) {
        let cnt = pt_chunk.len();
        if cnt == 1 {
            out_chunk[0] = mle_k(v, pt_chunk[0]);
            continue;
        }
        for &pt in pt_chunk {
            debug_assert_eq!(pt.len(), z);
        }
        let t0_p = E::ExtensionPacking::from_ext_fn(|l| pt_chunk[l.min(cnt - 1)][0]);
        let t1_p = E::ExtensionPacking::from_ext_fn(|l| pt_chunk[l.min(cnt - 1)][1]);
        for (i, slot) in buf.iter_mut().enumerate().take(qlen) {
            let base = 4 * i;
            let v0 = E::ExtensionPacking::from(v[base]);
            let d0 = E::ExtensionPacking::from(v[base + 1] - v[base]);
            let a = v0 + d0 * t0_p;
            let v2 = E::ExtensionPacking::from(v[base + 2]);
            let d2 = E::ExtensionPacking::from(v[base + 3] - v[base + 2]);
            let b = v2 + d2 * t0_p;
            *slot = a + (b - a) * t1_p;
        }
        let mut len = qlen;
        #[allow(clippy::needless_range_loop)]
        for r in 2..z {
            let tr_p = E::ExtensionPacking::from_ext_fn(|l| pt_chunk[l.min(cnt - 1)][r]);
            let half = len >> 1;
            for i in 0..half {
                let a = buf[2 * i];
                let b = buf[2 * i + 1];
                buf[i] = a + (b - a) * tr_p;
            }
            len = half;
        }
        buf[0].to_ext_slice(&mut lanes[..w]);
        out_chunk.copy_from_slice(&lanes[..cnt]);
    }
}

/// Compute slopes `s_i = \tilde{M_1 - M_0}(a'_i)` for base-field `M` of length `2^d`.
pub fn slopes_f<E: ExtensionField<Goldilocks>>(m: &[Goldilocks], suffix_points: &[&[E]]) -> Vec<E> {
    if suffix_points.is_empty() {
        return Vec::new();
    }
    let half_len = m.len() >> 1;
    let d_half = half_len.trailing_zeros() as usize;
    let num_pts = suffix_points.len();
    if d_half == 0 {
        let diff = m[1] - m[0];
        return vec![E::from(diff); num_pts];
    }

    let eq = SplitEqTables::build(suffix_points, d_half);
    let n_lo = 1usize << eq.d_lo;
    let n_mid = 1usize << eq.d_mid;
    let hi_pair_stride = 2 * n_mid * n_lo;

    let w = P::WIDTH;
    let n_lo_p = if eq.eq_lo_packed.is_some() {
        n_lo / w
    } else {
        0
    };
    let scalar_len = if n_lo_p == 0 { n_lo } else { 0 };

    let eval_hi = |acc: &mut [E],
                   mid_acc: &mut [E],
                   diff_ps: &mut [P],
                   diff_buf: &mut [Goldilocks],
                   hi: usize,
                   hi_pair_chunk: &[Goldilocks]| {
        if let Some(ref eq_lo_p) = eq.eq_lo_packed {
            if eq.d_mid == 0 {
                for (slot, pair_block) in diff_ps.iter_mut().zip(hi_pair_chunk.chunks_exact(2 * w))
                {
                    let ev = P::from_fn(|l| pair_block[2 * l]);
                    let od = P::from_fn(|l| pair_block[2 * l + 1]);
                    *slot = od - ev;
                }
                for (p, acc_p) in acc.iter_mut().enumerate() {
                    *acc_p +=
                        eq.eq_hi[p][hi] * dot_prepacked_ext_packed_base::<E>(&eq_lo_p[p], diff_ps);
                }
            } else {
                mid_acc.fill(E::ZERO);
                for (mid, pair_chunk) in hi_pair_chunk.chunks_exact(2 * n_lo).enumerate() {
                    for (slot, pair_block) in diff_ps.iter_mut().zip(pair_chunk.chunks_exact(2 * w))
                    {
                        let ev = P::from_fn(|l| pair_block[2 * l]);
                        let od = P::from_fn(|l| pair_block[2 * l + 1]);
                        *slot = od - ev;
                    }
                    for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                        *mid_p += eq.eq_mid[p][mid]
                            * dot_prepacked_ext_packed_base::<E>(&eq_lo_p[p], diff_ps);
                    }
                }
                for (p, (acc_p, &mid_p)) in acc.iter_mut().zip(mid_acc.iter()).enumerate() {
                    *acc_p += eq.eq_hi[p][hi] * mid_p;
                }
            }
        } else if eq.d_mid == 0 {
            for lo in 0..n_lo {
                diff_buf[lo] = hi_pair_chunk[2 * lo + 1] - hi_pair_chunk[2 * lo];
            }
            for (p, acc_p) in acc.iter_mut().enumerate() {
                *acc_p += eq.eq_hi[p][hi] * dot_ext_base(&eq.eq_lo[p], diff_buf);
            }
        } else {
            mid_acc.fill(E::ZERO);
            for (mid, pair_chunk) in hi_pair_chunk.chunks_exact(2 * n_lo).enumerate() {
                for lo in 0..n_lo {
                    diff_buf[lo] = pair_chunk[2 * lo + 1] - pair_chunk[2 * lo];
                }
                for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                    *mid_p += eq.eq_mid[p][mid] * dot_ext_base(&eq.eq_lo[p], diff_buf);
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
                || {
                    (
                        vec![E::ZERO; num_pts],
                        vec![E::ZERO; num_pts],
                        vec![P::ZERO; n_lo_p],
                        vec![Goldilocks::ZERO; scalar_len],
                    )
                },
                |(mut acc, mut mid_acc, mut diff_ps, mut diff_buf), (hi, hi_pair_chunk)| {
                    eval_hi(
                        &mut acc,
                        &mut mid_acc,
                        &mut diff_ps,
                        &mut diff_buf,
                        hi,
                        hi_pair_chunk,
                    );
                    (acc, mid_acc, diff_ps, diff_buf)
                },
            )
            .map(|(acc, _, _, _)| acc)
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
    let mut diff_ps = vec![P::ZERO; n_lo_p];
    let mut diff_buf = vec![Goldilocks::ZERO; scalar_len];
    for (hi, hi_pair_chunk) in m.chunks_exact(hi_pair_stride).enumerate() {
        eval_hi(
            &mut acc,
            &mut mid_acc,
            &mut diff_ps,
            &mut diff_buf,
            hi,
            hi_pair_chunk,
        );
    }
    acc
}

/// Compute slopes `s_i = \tilde{M_1 - M_0}(a'_i)` for extension-field `M` of length `2^d`.
pub fn slopes_k<E: ExtensionField<Goldilocks>>(m: &[E], suffix_points: &[&[E]]) -> Vec<E> {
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
    let w = P::WIDTH;
    let n_lo_p = if eq.eq_lo_packed.is_some() {
        n_lo / w
    } else {
        0
    };
    let scalar_len = if n_lo_p == 0 { n_lo } else { 0 };

    let eval_hi = |acc: &mut [E],
                   mid_acc: &mut [E],
                   diff_ps: &mut [E::ExtensionPacking],
                   diff_buf: &mut [E],
                   hi: usize,
                   hi_pair_chunk: &[E]| {
        if let Some(ref eq_lo_p) = eq.eq_lo_packed {
            if eq.d_mid == 0 {
                for (slot, pair_block) in diff_ps.iter_mut().zip(hi_pair_chunk.chunks_exact(2 * w))
                {
                    let ev = E::ExtensionPacking::from_ext_fn(|l| pair_block[2 * l]);
                    let od = E::ExtensionPacking::from_ext_fn(|l| pair_block[2 * l + 1]);
                    *slot = od - ev;
                }
                for (p, acc_p) in acc.iter_mut().enumerate() {
                    *acc_p += eq.eq_hi[p][hi] * dot_prepacked_ext_ext::<E>(diff_ps, &eq_lo_p[p]);
                }
            } else {
                mid_acc.fill(E::ZERO);
                for (mid, pair_chunk) in hi_pair_chunk.chunks_exact(2 * n_lo).enumerate() {
                    for (slot, pair_block) in diff_ps.iter_mut().zip(pair_chunk.chunks_exact(2 * w))
                    {
                        let ev = E::ExtensionPacking::from_ext_fn(|l| pair_block[2 * l]);
                        let od = E::ExtensionPacking::from_ext_fn(|l| pair_block[2 * l + 1]);
                        *slot = od - ev;
                    }
                    for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                        *mid_p +=
                            eq.eq_mid[p][mid] * dot_prepacked_ext_ext::<E>(diff_ps, &eq_lo_p[p]);
                    }
                }
                for (p, (acc_p, &mid_p)) in acc.iter_mut().zip(mid_acc.iter()).enumerate() {
                    *acc_p += eq.eq_hi[p][hi] * mid_p;
                }
            }
        } else if eq.d_mid == 0 {
            for lo in 0..n_lo {
                diff_buf[lo] = hi_pair_chunk[2 * lo + 1] - hi_pair_chunk[2 * lo];
            }
            for (p, acc_p) in acc.iter_mut().enumerate() {
                *acc_p += eq.eq_hi[p][hi] * dot_ext_ext(diff_buf, &eq.eq_lo[p]);
            }
        } else {
            mid_acc.fill(E::ZERO);
            for (mid, pair_chunk) in hi_pair_chunk.chunks_exact(2 * n_lo).enumerate() {
                for lo in 0..n_lo {
                    diff_buf[lo] = pair_chunk[2 * lo + 1] - pair_chunk[2 * lo];
                }
                for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                    *mid_p += eq.eq_mid[p][mid] * dot_ext_ext(diff_buf, &eq.eq_lo[p]);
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
                || {
                    (
                        vec![E::ZERO; num_pts],
                        vec![E::ZERO; num_pts],
                        vec![E::ExtensionPacking::ZERO; n_lo_p],
                        vec![E::ZERO; scalar_len],
                    )
                },
                |(mut acc, mut mid_acc, mut diff_ps, mut diff_buf), (hi, hi_pair_chunk)| {
                    eval_hi(
                        &mut acc,
                        &mut mid_acc,
                        &mut diff_ps,
                        &mut diff_buf,
                        hi,
                        hi_pair_chunk,
                    );
                    (acc, mid_acc, diff_ps, diff_buf)
                },
            )
            .map(|(acc, _, _, _)| acc)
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
    let mut diff_ps = vec![E::ExtensionPacking::ZERO; n_lo_p];
    let mut diff_buf = vec![E::ZERO; scalar_len];
    for (hi, hi_pair_chunk) in m.chunks_exact(hi_pair_stride).enumerate() {
        eval_hi(
            &mut acc,
            &mut mid_acc,
            &mut diff_ps,
            &mut diff_buf,
            hi,
            hi_pair_chunk,
        );
    }
    acc
}

/// Compute fresh endpoint pairs `(\tilde{M_0}(q_m), \tilde{M_1}(q_m))` for base-field `M`.
pub fn fresh_evals_f<E: ExtensionField<Goldilocks>>(
    m: &[Goldilocks],
    fresh_points: &[Vec<E>],
) -> Vec<(E, E)> {
    if fresh_points.is_empty() {
        return Vec::new();
    }
    let half_len = m.len() >> 1;
    let d_half = half_len.trailing_zeros() as usize;
    let num_pts = fresh_points.len();
    if d_half == 0 {
        return vec![(E::from(m[0]), E::from(m[1])); num_pts];
    }

    let pt_slices: Vec<&[E]> = fresh_points.iter().map(Vec::as_slice).collect();
    let eq = SplitEqTables::build(&pt_slices, d_half);
    let n_lo = 1usize << eq.d_lo;
    let n_mid = 1usize << eq.d_mid;
    let hi_pair_stride = 2 * n_mid * n_lo;

    let w = P::WIDTH;
    let n_lo_p = if eq.eq_lo_packed.is_some() {
        n_lo / w
    } else {
        0
    };
    let scalar_len = if n_lo_p == 0 { n_lo } else { 0 };

    let eval_hi = |acc: &mut [(E, E)],
                   mid_acc: &mut [(E, E)],
                   ev_ps: &mut [P],
                   od_ps: &mut [P],
                   ev_buf: &mut [Goldilocks],
                   od_buf: &mut [Goldilocks],
                   hi: usize,
                   hi_pair_chunk: &[Goldilocks]| {
        if let Some(ref eq_lo_p) = eq.eq_lo_packed {
            if eq.d_mid == 0 {
                for ((ev_slot, od_slot), pair_block) in ev_ps
                    .iter_mut()
                    .zip(od_ps.iter_mut())
                    .zip(hi_pair_chunk.chunks_exact(2 * w))
                {
                    *ev_slot = P::from_fn(|l| pair_block[2 * l]);
                    *od_slot = P::from_fn(|l| pair_block[2 * l + 1]);
                }
                for (p, acc_p) in acc.iter_mut().enumerate() {
                    let eh = eq.eq_hi[p][hi];
                    acc_p.0 += eh * dot_prepacked_ext_packed_base::<E>(&eq_lo_p[p], ev_ps);
                    acc_p.1 += eh * dot_prepacked_ext_packed_base::<E>(&eq_lo_p[p], od_ps);
                }
            } else {
                mid_acc.fill((E::ZERO, E::ZERO));
                for (mid, pair_chunk) in hi_pair_chunk.chunks_exact(2 * n_lo).enumerate() {
                    for ((ev_slot, od_slot), pair_block) in ev_ps
                        .iter_mut()
                        .zip(od_ps.iter_mut())
                        .zip(pair_chunk.chunks_exact(2 * w))
                    {
                        *ev_slot = P::from_fn(|l| pair_block[2 * l]);
                        *od_slot = P::from_fn(|l| pair_block[2 * l + 1]);
                    }
                    for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                        let em = eq.eq_mid[p][mid];
                        mid_p.0 += em * dot_prepacked_ext_packed_base::<E>(&eq_lo_p[p], ev_ps);
                        mid_p.1 += em * dot_prepacked_ext_packed_base::<E>(&eq_lo_p[p], od_ps);
                    }
                }
                for (p, (acc_p, &mid_p)) in acc.iter_mut().zip(mid_acc.iter()).enumerate() {
                    let eh = eq.eq_hi[p][hi];
                    acc_p.0 += eh * mid_p.0;
                    acc_p.1 += eh * mid_p.1;
                }
            }
        } else if eq.d_mid == 0 {
            for lo in 0..n_lo {
                ev_buf[lo] = hi_pair_chunk[2 * lo];
                od_buf[lo] = hi_pair_chunk[2 * lo + 1];
            }
            for (p, acc_p) in acc.iter_mut().enumerate() {
                let eh = eq.eq_hi[p][hi];
                acc_p.0 += eh * dot_ext_base(&eq.eq_lo[p], ev_buf);
                acc_p.1 += eh * dot_ext_base(&eq.eq_lo[p], od_buf);
            }
        } else {
            mid_acc.fill((E::ZERO, E::ZERO));
            for (mid, pair_chunk) in hi_pair_chunk.chunks_exact(2 * n_lo).enumerate() {
                for lo in 0..n_lo {
                    ev_buf[lo] = pair_chunk[2 * lo];
                    od_buf[lo] = pair_chunk[2 * lo + 1];
                }
                for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                    let em = eq.eq_mid[p][mid];
                    mid_p.0 += em * dot_ext_base(&eq.eq_lo[p], ev_buf);
                    mid_p.1 += em * dot_ext_base(&eq.eq_lo[p], od_buf);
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
                        vec![P::ZERO; n_lo_p],
                        vec![P::ZERO; n_lo_p],
                        vec![Goldilocks::ZERO; scalar_len],
                        vec![Goldilocks::ZERO; scalar_len],
                    )
                },
                |(mut acc, mut mid_acc, mut ev_ps, mut od_ps, mut ev_buf, mut od_buf),
                 (hi, hi_pair_chunk)| {
                    eval_hi(
                        &mut acc,
                        &mut mid_acc,
                        &mut ev_ps,
                        &mut od_ps,
                        &mut ev_buf,
                        &mut od_buf,
                        hi,
                        hi_pair_chunk,
                    );
                    (acc, mid_acc, ev_ps, od_ps, ev_buf, od_buf)
                },
            )
            .map(|(acc, _, _, _, _, _)| acc)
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
    let mut ev_ps = vec![P::ZERO; n_lo_p];
    let mut od_ps = vec![P::ZERO; n_lo_p];
    let mut ev_buf = vec![Goldilocks::ZERO; scalar_len];
    let mut od_buf = vec![Goldilocks::ZERO; scalar_len];
    for (hi, hi_pair_chunk) in m.chunks_exact(hi_pair_stride).enumerate() {
        eval_hi(
            &mut acc,
            &mut mid_acc,
            &mut ev_ps,
            &mut od_ps,
            &mut ev_buf,
            &mut od_buf,
            hi,
            hi_pair_chunk,
        );
    }
    acc
}

/// Compute fresh endpoint pairs `(\tilde{M_0}(q_m), \tilde{M_1}(q_m))` for extension-field `M`.
pub fn fresh_evals_k<E: ExtensionField<Goldilocks>>(
    m: &[E],
    fresh_points: &[Vec<E>],
) -> Vec<(E, E)> {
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
    let w = P::WIDTH;
    let n_lo_p = if eq.eq_lo_packed.is_some() {
        n_lo / w
    } else {
        0
    };
    let scalar_len = if n_lo_p == 0 { n_lo } else { 0 };

    let eval_hi = |acc: &mut [(E, E)],
                   mid_acc: &mut [(E, E)],
                   ev_ps: &mut [E::ExtensionPacking],
                   od_ps: &mut [E::ExtensionPacking],
                   ev_buf: &mut [E],
                   od_buf: &mut [E],
                   hi: usize,
                   hi_pair_chunk: &[E]| {
        if let Some(ref eq_lo_p) = eq.eq_lo_packed {
            if eq.d_mid == 0 {
                for ((ev_slot, od_slot), pair_block) in ev_ps
                    .iter_mut()
                    .zip(od_ps.iter_mut())
                    .zip(hi_pair_chunk.chunks_exact(2 * w))
                {
                    *ev_slot = E::ExtensionPacking::from_ext_fn(|l| pair_block[2 * l]);
                    *od_slot = E::ExtensionPacking::from_ext_fn(|l| pair_block[2 * l + 1]);
                }
                for (p, acc_p) in acc.iter_mut().enumerate() {
                    let eh = eq.eq_hi[p][hi];
                    acc_p.0 += eh * dot_prepacked_ext_ext::<E>(ev_ps, &eq_lo_p[p]);
                    acc_p.1 += eh * dot_prepacked_ext_ext::<E>(od_ps, &eq_lo_p[p]);
                }
            } else {
                mid_acc.fill((E::ZERO, E::ZERO));
                for (mid, pair_chunk) in hi_pair_chunk.chunks_exact(2 * n_lo).enumerate() {
                    for ((ev_slot, od_slot), pair_block) in ev_ps
                        .iter_mut()
                        .zip(od_ps.iter_mut())
                        .zip(pair_chunk.chunks_exact(2 * w))
                    {
                        *ev_slot = E::ExtensionPacking::from_ext_fn(|l| pair_block[2 * l]);
                        *od_slot = E::ExtensionPacking::from_ext_fn(|l| pair_block[2 * l + 1]);
                    }
                    for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                        let em = eq.eq_mid[p][mid];
                        mid_p.0 += em * dot_prepacked_ext_ext::<E>(ev_ps, &eq_lo_p[p]);
                        mid_p.1 += em * dot_prepacked_ext_ext::<E>(od_ps, &eq_lo_p[p]);
                    }
                }
                for (p, (acc_p, &mid_p)) in acc.iter_mut().zip(mid_acc.iter()).enumerate() {
                    let eh = eq.eq_hi[p][hi];
                    acc_p.0 += eh * mid_p.0;
                    acc_p.1 += eh * mid_p.1;
                }
            }
        } else if eq.d_mid == 0 {
            for lo in 0..n_lo {
                ev_buf[lo] = hi_pair_chunk[2 * lo];
                od_buf[lo] = hi_pair_chunk[2 * lo + 1];
            }
            for (p, acc_p) in acc.iter_mut().enumerate() {
                let eh = eq.eq_hi[p][hi];
                acc_p.0 += eh * dot_ext_ext(ev_buf, &eq.eq_lo[p]);
                acc_p.1 += eh * dot_ext_ext(od_buf, &eq.eq_lo[p]);
            }
        } else {
            mid_acc.fill((E::ZERO, E::ZERO));
            for (mid, pair_chunk) in hi_pair_chunk.chunks_exact(2 * n_lo).enumerate() {
                for lo in 0..n_lo {
                    ev_buf[lo] = pair_chunk[2 * lo];
                    od_buf[lo] = pair_chunk[2 * lo + 1];
                }
                for (p, mid_p) in mid_acc.iter_mut().enumerate() {
                    let em = eq.eq_mid[p][mid];
                    mid_p.0 += em * dot_ext_ext(ev_buf, &eq.eq_lo[p]);
                    mid_p.1 += em * dot_ext_ext(od_buf, &eq.eq_lo[p]);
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
                        vec![E::ExtensionPacking::ZERO; n_lo_p],
                        vec![E::ExtensionPacking::ZERO; n_lo_p],
                        vec![E::ZERO; scalar_len],
                        vec![E::ZERO; scalar_len],
                    )
                },
                |(mut acc, mut mid_acc, mut ev_ps, mut od_ps, mut ev_buf, mut od_buf),
                 (hi, hi_pair_chunk)| {
                    eval_hi(
                        &mut acc,
                        &mut mid_acc,
                        &mut ev_ps,
                        &mut od_ps,
                        &mut ev_buf,
                        &mut od_buf,
                        hi,
                        hi_pair_chunk,
                    );
                    (acc, mid_acc, ev_ps, od_ps, ev_buf, od_buf)
                },
            )
            .map(|(acc, _, _, _, _, _)| acc)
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
    let mut ev_ps = vec![E::ExtensionPacking::ZERO; n_lo_p];
    let mut od_ps = vec![E::ExtensionPacking::ZERO; n_lo_p];
    let mut ev_buf = vec![E::ZERO; scalar_len];
    let mut od_buf = vec![E::ZERO; scalar_len];
    for (hi, hi_pair_chunk) in m.chunks_exact(hi_pair_stride).enumerate() {
        eval_hi(
            &mut acc,
            &mut mid_acc,
            &mut ev_ps,
            &mut od_ps,
            &mut ev_buf,
            &mut od_buf,
            hi,
            hi_pair_chunk,
        );
    }
    acc
}

#[inline]
fn sumcheck_quad_f_chunk<E: ExtensionField<Goldilocks>>(mc: &[Goldilocks], wc: &[E]) -> (E, E) {
    let w = P::WIDTH;
    let pairs = mc.len() / 2;
    if w > 1 && pairs >= w {
        let mut h0_p = E::ExtensionPacking::ZERO;
        let mut h2_p = E::ExtensionPacking::ZERO;
        let mut i = 0usize;
        while i + w <= pairs {
            let m_blk = &mc[2 * i..2 * (i + w)];
            let w_blk = &wc[2 * i..2 * (i + w)];
            let m0 = P::from_fn(|l| m_blk[2 * l]);
            let dm = P::from_fn(|l| m_blk[2 * l + 1]) - m0;
            let w0 = E::ExtensionPacking::from_ext_fn(|l| w_blk[2 * l]);
            let dw = E::ExtensionPacking::from_ext_fn(|l| w_blk[2 * l + 1]) - w0;
            h0_p += w0 * m0;
            h2_p += dw * dm;
            i += w;
        }
        let mut h0 = sum_packed_ext::<E>(h0_p);
        let mut h2 = sum_packed_ext::<E>(h2_p);
        while i < pairs {
            let m0 = mc[2 * i];
            let dm = mc[2 * i + 1] - m0;
            let w0 = wc[2 * i];
            let dw = wc[2 * i + 1] - w0;
            h0 += w0 * m0;
            h2 += dw * dm;
            i += 1;
        }
        (h0, h2)
    } else {
        let mut h0 = E::ZERO;
        let mut h2 = E::ZERO;
        for i in 0..pairs {
            let m0 = mc[2 * i];
            let dm = mc[2 * i + 1] - m0;
            let w0 = wc[2 * i];
            let dw = wc[2 * i + 1] - w0;
            h0 += w0 * m0;
            h2 += dw * dm;
        }
        (h0, h2)
    }
}

/// Compute sumcheck quadratic coefficients `(H_0, H_2)` for base-field `M` and extension-field `W`.
pub fn sumcheck_quad_f<E: ExtensionField<Goldilocks>>(m: &[Goldilocks], w: &[E]) -> (E, E) {
    assert_eq!(m.len(), w.len());
    assert!(m.len() >= 2 && m.len().is_multiple_of(2));
    #[cfg(feature = "parallel")]
    if m.len() >= 4096 {
        const CHUNK_PAIRS: usize = 2048;
        return m
            .par_chunks(2 * CHUNK_PAIRS)
            .zip(w.par_chunks(2 * CHUNK_PAIRS))
            .map(|(mc, wc)| sumcheck_quad_f_chunk(mc, wc))
            .reduce(|| (E::ZERO, E::ZERO), |a, b| (a.0 + b.0, a.1 + b.1));
    }
    sumcheck_quad_f_chunk(m, w)
}

#[inline]
fn sumcheck_quad_k_chunk<E: ExtensionField<Goldilocks>>(mc: &[E], wc: &[E]) -> (E, E) {
    let w = P::WIDTH;
    let pairs = mc.len() / 2;
    if w > 1 && pairs >= w {
        let mut h0_p = E::ExtensionPacking::ZERO;
        let mut h2_p = E::ExtensionPacking::ZERO;
        let mut i = 0usize;
        while i + w <= pairs {
            let m_blk = &mc[2 * i..2 * (i + w)];
            let w_blk = &wc[2 * i..2 * (i + w)];
            let m0 = E::ExtensionPacking::from_ext_fn(|l| m_blk[2 * l]);
            let dm = E::ExtensionPacking::from_ext_fn(|l| m_blk[2 * l + 1]) - m0;
            let w0 = E::ExtensionPacking::from_ext_fn(|l| w_blk[2 * l]);
            let dw = E::ExtensionPacking::from_ext_fn(|l| w_blk[2 * l + 1]) - w0;
            h0_p += m0 * w0;
            h2_p += dm * dw;
            i += w;
        }
        let mut h0 = sum_packed_ext::<E>(h0_p);
        let mut h2 = sum_packed_ext::<E>(h2_p);
        while i < pairs {
            let m0 = mc[2 * i];
            let dm = mc[2 * i + 1] - m0;
            let w0 = wc[2 * i];
            let dw = wc[2 * i + 1] - w0;
            h0 += m0 * w0;
            h2 += dm * dw;
            i += 1;
        }
        (h0, h2)
    } else {
        let mut h0 = E::ZERO;
        let mut h2 = E::ZERO;
        for i in 0..pairs {
            let m0 = mc[2 * i];
            let dm = mc[2 * i + 1] - m0;
            let w0 = wc[2 * i];
            let dw = wc[2 * i + 1] - w0;
            h0 += m0 * w0;
            h2 += dm * dw;
        }
        (h0, h2)
    }
}

/// Compute sumcheck quadratic coefficients `(H_0, H_2)` for extension-field `M` and `W`.
pub fn sumcheck_quad_k<E: ExtensionField<Goldilocks>>(m: &[E], w: &[E]) -> (E, E) {
    assert_eq!(m.len(), w.len());
    assert!(m.len() >= 2 && m.len().is_multiple_of(2));
    #[cfg(feature = "parallel")]
    if m.len() >= 4096 {
        const CHUNK_PAIRS: usize = 2048;
        return m
            .par_chunks(2 * CHUNK_PAIRS)
            .zip(w.par_chunks(2 * CHUNK_PAIRS))
            .map(|(mc, wc)| sumcheck_quad_k_chunk(mc, wc))
            .reduce(|| (E::ZERO, E::ZERO), |a, b| (a.0 + b.0, a.1 + b.1));
    }
    sumcheck_quad_k_chunk(m, w)
}

#[inline]
fn fold_f_to_k_chunk_uninit<E: ExtensionField<Goldilocks>>(
    mc: &[Goldilocks],
    out: &mut [MaybeUninit<E>],
    beta: E,
) {
    let w = P::WIDTH;
    let half = out.len();
    debug_assert_eq!(mc.len(), 2 * half);
    if w > 1 && half >= w {
        let beta_p = E::ExtensionPacking::from(beta);
        let mut tmp = [E::ZERO; 16];
        debug_assert!(w <= tmp.len());
        let mut i = 0usize;
        while i + w <= half {
            let blk = &mc[2 * i..2 * (i + w)];
            let m0 = P::from_fn(|l| blk[2 * l]);
            let dm = P::from_fn(|l| blk[2 * l + 1]) - m0;
            let res = E::ExtensionPacking::from(m0) + beta_p * dm;
            res.to_ext_slice(&mut tmp[..w]);
            for l in 0..w {
                out[i + l].write(tmp[l]);
            }
            i += w;
        }
        while i < half {
            out[i].write(lerp_base(mc[2 * i], mc[2 * i + 1], beta));
            i += 1;
        }
    } else {
        for i in 0..half {
            out[i].write(lerp_base(mc[2 * i], mc[2 * i + 1], beta));
        }
    }
}

/// Fold base-field vector `m` by `beta` into extension-field vector of half the length.
pub fn fold_f_to_k<E: ExtensionField<Goldilocks>>(m: &[Goldilocks], beta: E) -> Vec<E> {
    assert!(m.len() >= 2 && m.len().is_multiple_of(2));
    let half = m.len() >> 1;
    let mut out: Vec<E> = Vec::with_capacity(half);
    {
        let uninit = &mut out.spare_capacity_mut()[..half];
        #[cfg(feature = "parallel")]
        if half >= 2048 {
            const CHUNK: usize = 2048;
            uninit
                .par_chunks_mut(CHUNK)
                .zip(m.par_chunks(2 * CHUNK))
                .for_each(|(oc, mc)| fold_f_to_k_chunk_uninit(mc, oc, beta));
        } else {
            fold_f_to_k_chunk_uninit(m, uninit, beta);
        }
        #[cfg(not(feature = "parallel"))]
        fold_f_to_k_chunk_uninit(m, uninit, beta);
    }
    // SAFETY: `fold_f_to_k_chunk_uninit` initializes every element in `0..half`.
    unsafe {
        out.set_len(half);
    }
    out
}

#[inline]
fn fold_k_chunk_uninit<E: ExtensionField<Goldilocks>>(
    vc: &[E],
    out: &mut [MaybeUninit<E>],
    beta: E,
) {
    let w = P::WIDTH;
    let half = out.len();
    debug_assert_eq!(vc.len(), 2 * half);
    if w > 1 && half >= w {
        let beta_p = E::ExtensionPacking::from(beta);
        let mut tmp = [E::ZERO; 16];
        debug_assert!(w <= tmp.len());
        let mut i = 0usize;
        while i + w <= half {
            let blk = &vc[2 * i..2 * (i + w)];
            let v0 = E::ExtensionPacking::from_ext_fn(|l| blk[2 * l]);
            let v1 = E::ExtensionPacking::from_ext_fn(|l| blk[2 * l + 1]);
            (v0 + (v1 - v0) * beta_p).to_ext_slice(&mut tmp[..w]);
            for l in 0..w {
                out[i + l].write(tmp[l]);
            }
            i += w;
        }
        while i < half {
            out[i].write(lerp(vc[2 * i], vc[2 * i + 1], beta));
            i += 1;
        }
    } else {
        for i in 0..half {
            out[i].write(lerp(vc[2 * i], vc[2 * i + 1], beta));
        }
    }
}

/// Fold extension-field vector `v` by `beta` into half the length.
pub fn fold_k<E: ExtensionField<Goldilocks>>(v: &[E], beta: E) -> Vec<E> {
    assert!(v.len() >= 2 && v.len().is_multiple_of(2));
    let half = v.len() >> 1;
    let mut out: Vec<E> = Vec::with_capacity(half);
    {
        let uninit = &mut out.spare_capacity_mut()[..half];
        #[cfg(feature = "parallel")]
        if half >= 2048 {
            const CHUNK: usize = 2048;
            uninit
                .par_chunks_mut(CHUNK)
                .zip(v.par_chunks(2 * CHUNK))
                .for_each(|(oc, vc)| fold_k_chunk_uninit(vc, oc, beta));
        } else {
            fold_k_chunk_uninit(v, uninit, beta);
        }
        #[cfg(not(feature = "parallel"))]
        fold_k_chunk_uninit(v, uninit, beta);
    }
    // SAFETY: `fold_k_chunk_uninit` initializes every element in `0..half`.
    unsafe {
        out.set_len(half);
    }
    out
}

/// Add `sum_m coeff_m * chi_{q_m}` into `w` in-place using split-eq and SIMD packing.
pub fn add_scaled_eqs<E: ExtensionField<Goldilocks>>(w: &mut [E], terms: &[(E, &[E])]) {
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
    let pw = P::WIDTH;
    let eq_lo_packed: Option<Vec<Vec<E::ExtensionPacking>>> =
        (pw > 1 && n_lo >= pw).then(|| eq_lo.iter().map(|v| pack_ext_vec(v)).collect());

    let update_chunk = |(hi, chunk): (usize, &mut [E])| {
        if let Some(ref lo_packed) = eq_lo_packed {
            for m in 0..terms.len() {
                let scale = terms[m].0 * eq_hi[m][hi];
                let elo_p = &lo_packed[m];
                for (j, &lp) in elo_p.iter().enumerate() {
                    let off = j * pw;
                    let cur = E::ExtensionPacking::from_ext_slice(&chunk[off..off + pw]);
                    (cur + lp * scale).to_ext_slice(&mut chunk[off..off + pw]);
                }
            }
        } else {
            for m in 0..terms.len() {
                let scale = terms[m].0 * eq_hi[m][hi];
                let elo = &eq_lo[m];
                for lo in 0..n_lo {
                    chunk[lo] += scale * elo[lo];
                }
            }
        }
    };

    #[cfg(feature = "parallel")]
    if w.len() >= 4096 {
        w.par_chunks_exact_mut(n_lo)
            .enumerate()
            .for_each(update_chunk);
        return;
    }
    w.chunks_exact_mut(n_lo).enumerate().for_each(update_chunk);
}

#[inline]
fn add_scaled_pows_chunk<E: ExtensionField<Goldilocks>>(
    chunk: &mut [E],
    start: u64,
    terms: &[(E, Goldilocks)],
) {
    let pw = P::WIDTH;
    if pw > 1 && chunk.len() >= pw {
        for &(coeff, x) in terms {
            let x_start = x.exp_u64(start);
            let mut cur_p = P::from_fn(|l| x_start * x.exp_u64(l as u64));
            let step = x.exp_u64(pw as u64);
            let coeff_p = E::ExtensionPacking::from(coeff);
            let mut i = 0usize;
            while i + pw <= chunk.len() {
                let cur = E::ExtensionPacking::from_ext_slice(&chunk[i..i + pw]);
                (cur + coeff_p * cur_p).to_ext_slice(&mut chunk[i..i + pw]);
                cur_p *= step;
                i += pw;
            }
            if i < chunk.len() {
                let mut cur = coeff * x.exp_u64(start + i as u64);
                for slot in &mut chunk[i..] {
                    *slot += cur;
                    cur *= x;
                }
            }
        }
    } else {
        for &(coeff, x) in terms {
            let mut cur = coeff * x.exp_u64(start);
            for slot in chunk.iter_mut() {
                *slot += cur;
                cur *= x;
            }
        }
    }
}

/// Add `sum_l coeff_l * (1, x_l, x_l^2, ..., x_l^{k-1})` into `w` in-place.
pub fn add_scaled_pows<E: ExtensionField<Goldilocks>>(w: &mut [E], terms: &[(E, Goldilocks)]) {
    if terms.is_empty() {
        return;
    }
    #[cfg(feature = "parallel")]
    if w.len() >= 2048 {
        const CHUNK: usize = 1024;
        w.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                add_scaled_pows_chunk(chunk, (chunk_idx * CHUNK) as u64, terms);
            });
        return;
    }
    add_scaled_pows_chunk(w, 0, terms);
}

/// Fold a single column of width `2^b` with precomputed `eq(rs)` weights.
#[inline]
pub fn dot_col_f<E: ExtensionField<Goldilocks>>(col: &[Goldilocks], weights: &[E]) -> E {
    dot_ext_base(weights, col)
}

#[inline]
pub fn dot_col_k<E: ExtensionField<Goldilocks>>(col: &[E], weights: &[E]) -> E {
    dot_ext_ext(col, weights)
}

/// Deferred linear-weight term used by the sublinear verifier.
#[derive(Debug, Clone)]
pub enum DeferredKind<E: ExtensionField<Goldilocks> = K> {
    Eq(Vec<E>),
    Pow(Goldilocks),
    /// Standard basis vector `e_idx`, evaluated directly without `mle_k_batch`.
    Basis(usize),
}

#[derive(Debug, Clone)]
pub struct DeferredTerm<E: ExtensionField<Goldilocks> = K> {
    pub coeff: E,
    pub start_chal: usize,
    pub kind: DeferredKind<E>,
}

/// Evaluate the deferred inner product `<g, W>` directly against explicit terminal vector `g`,
/// using single-threaded cross-term SIMD batching (`mle_k_batch` / `horner_k_at_base_batch`).
pub fn eval_deferred_direct<E: ExtensionField<Goldilocks>>(
    terms: &[DeferredTerm<E>],
    challenges: &[E],
    terminal_g: &[E],
) -> E {
    debug_assert!(terminal_g.len().is_power_of_two());
    let z_f = terminal_g.len().trailing_zeros() as usize;

    let w = P::WIDTH.clamp(1, 16);
    let mut local = E::ZERO;
    let mut eq_scales = [E::ZERO; 16];
    let mut eq_pts: [&[E]; 16] = [&[]; 16];
    let mut eq_cnt = 0usize;
    let mut pow_scales = [E::ZERO; 16];
    let mut pow_xs = [Goldilocks::ZERO; 16];
    let mut pow_cnt = 0usize;
    let mut vals = [E::ZERO; 16];

    for term in terms {
        let prefix = &challenges[term.start_chal..];
        let s = prefix.len();
        match &term.kind {
            DeferredKind::Eq(a) => {
                debug_assert_eq!(a.len(), s + z_f);
                let mut wt = E::ONE;
                for (&ai, &ri) in a[..s].iter().zip(prefix.iter()) {
                    wt *= lerp(E::ONE - ai, ai, ri);
                }
                eq_scales[eq_cnt] = term.coeff * wt;
                eq_pts[eq_cnt] = &a[s..];
                eq_cnt += 1;
                if eq_cnt == w {
                    mle_k_batch(terminal_g, &eq_pts[..w], &mut vals[..w]);
                    for i in 0..w {
                        local += eq_scales[i] * vals[i];
                    }
                    eq_cnt = 0;
                }
            }
            DeferredKind::Pow(x) => {
                let mut wt = E::ONE;
                let mut cur_x = *x;
                for &ri in prefix {
                    wt *= lerp_base(Goldilocks::ONE, cur_x, ri);
                    cur_x = cur_x.square();
                }
                pow_scales[pow_cnt] = term.coeff * wt;
                pow_xs[pow_cnt] = cur_x;
                pow_cnt += 1;
                if pow_cnt == w {
                    horner_k_at_base_batch(terminal_g, &pow_xs[..w], &mut vals[..w]);
                    for i in 0..w {
                        local += pow_scales[i] * vals[i];
                    }
                    pow_cnt = 0;
                }
            }
            DeferredKind::Basis(idx) => {
                let mut wt = E::ONE;
                let mut cur_idx = *idx;
                for &ri in prefix {
                    wt *= if (cur_idx & 1) == 1 { ri } else { E::ONE - ri };
                    cur_idx >>= 1;
                }
                debug_assert!(cur_idx < terminal_g.len());
                local += term.coeff * wt * terminal_g[cur_idx];
            }
        }
    }
    if eq_cnt > 0 {
        mle_k_batch(terminal_g, &eq_pts[..eq_cnt], &mut vals[..eq_cnt]);
        for i in 0..eq_cnt {
            local += eq_scales[i] * vals[i];
        }
    }
    if pow_cnt > 0 {
        horner_k_at_base_batch(terminal_g, &pow_xs[..pow_cnt], &mut vals[..pow_cnt]);
        for i in 0..pow_cnt {
            local += pow_scales[i] * vals[i];
        }
    }
    local
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::field::{K2, K3};

    #[test]
    fn deferred_basis_matches_boolean_eq() {
        fn check_basis<E: ExtensionField<Goldilocks>>(make_e: impl Fn(u64) -> E) {
            for z in [2usize, 4, 7] {
                let total_chals = 6usize;
                let challenges: Vec<E> = (0..total_chals)
                    .map(|i| make_e(i as u64 * 17 + 3))
                    .collect();
                let terminal_g: Vec<E> = (0..(1usize << z))
                    .map(|i| make_e(i as u64 * 29 + 11))
                    .collect();
                for start_chal in [0usize, 2, 4, 6] {
                    let dim = (total_chals - start_chal) + z;
                    let max_idx = 1usize << dim;
                    let indices = [
                        0usize,
                        1,
                        2,
                        3,
                        5,
                        max_idx / 3,
                        max_idx / 2,
                        max_idx - 2,
                        max_idx - 1,
                    ];
                    let mut basis_terms = Vec::new();
                    let mut eq_terms = Vec::new();
                    for (t_i, &idx) in indices.iter().enumerate() {
                        let idx = idx % max_idx;
                        let coeff = make_e(t_i as u64 * 43 + 7);
                        let bool_vec: Vec<E> = (0..dim)
                            .map(|bit| {
                                if ((idx >> bit) & 1) == 1 {
                                    E::ONE
                                } else {
                                    E::ZERO
                                }
                            })
                            .collect();
                        basis_terms.push(DeferredTerm {
                            coeff,
                            start_chal,
                            kind: DeferredKind::Basis(idx),
                        });
                        eq_terms.push(DeferredTerm {
                            coeff,
                            start_chal,
                            kind: DeferredKind::Eq(bool_vec),
                        });
                    }
                    let got = eval_deferred_direct(&basis_terms, &challenges, &terminal_g);
                    let expected = eval_deferred_direct(&eq_terms, &challenges, &terminal_g);
                    assert_eq!(got, expected, "z={z} start_chal={start_chal}");
                }
            }
        }
        check_basis(|x| K2::new([Goldilocks::new(x * 7 + 1), Goldilocks::new(x * 13 + 5)]));
        check_basis(|x| {
            K3::new([
                Goldilocks::new(x * 7 + 1),
                Goldilocks::new(x * 13 + 5),
                Goldilocks::new(x * 19 + 9),
            ])
        });
    }

    #[test]
    fn mle_k_batch_matches_scalar_across_sizes_and_counts() {
        for z in [1usize, 2, 3, 7, 8, 9] {
            let n = 1usize << z;
            let v2: Vec<K2> = (0..n)
                .map(|i| {
                    K2::new([
                        Goldilocks::new(i as u64 * 13 + 5),
                        Goldilocks::new(i as u64 * 29 + 11),
                    ])
                })
                .collect();
            let v3: Vec<K3> = (0..n)
                .map(|i| {
                    K3::new([
                        Goldilocks::new(i as u64 * 17 + 3),
                        Goldilocks::new(i as u64 * 31 + 7),
                        Goldilocks::new(i as u64 * 53 + 19),
                    ])
                })
                .collect();
            for cnt in [0usize, 1, 2, 7, 8, 9, 17] {
                let pts2: Vec<Vec<K2>> = (0..cnt)
                    .map(|j| {
                        (0..z)
                            .map(|r| {
                                K2::new([
                                    Goldilocks::new((j * 37 + r * 11 + 1) as u64),
                                    Goldilocks::new((j * 41 + r * 23 + 2) as u64),
                                ])
                            })
                            .collect()
                    })
                    .collect();
                let refs2: Vec<&[K2]> = pts2.iter().map(Vec::as_slice).collect();
                let mut got2 = vec![K2::ZERO; cnt];
                mle_k_batch(&v2, &refs2, &mut got2);
                for (j, pt) in pts2.iter().enumerate() {
                    assert_eq!(got2[j], mle_k(&v2, pt), "K2 z={z} cnt={cnt} j={j}");
                }

                let pts3: Vec<Vec<K3>> = (0..cnt)
                    .map(|j| {
                        (0..z)
                            .map(|r| {
                                K3::new([
                                    Goldilocks::new((j * 19 + r * 7 + 1) as u64),
                                    Goldilocks::new((j * 43 + r * 13 + 2) as u64),
                                    Goldilocks::new((j * 67 + r * 29 + 3) as u64),
                                ])
                            })
                            .collect()
                    })
                    .collect();
                let refs3: Vec<&[K3]> = pts3.iter().map(Vec::as_slice).collect();
                let mut got3 = vec![K3::ZERO; cnt];
                mle_k_batch(&v3, &refs3, &mut got3);
                for (j, pt) in pts3.iter().enumerate() {
                    assert_eq!(got3[j], mle_k(&v3, pt), "K3 z={z} cnt={cnt} j={j}");
                }
            }
        }
    }
}

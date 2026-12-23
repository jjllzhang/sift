//! Radix-2 / Radix-4 column-major DIF NTT RS encoders, streaming fused coset-NTT + Merkle
//! construction, and on-demand column openings accelerated with Plonky3 `PackedField` SIMD.

use crate::algebra::field::{
    ExtensionField, Field, Goldilocks, PackedFieldExtension, PackedValue, PrimeCharacteristicRing,
    try_as_base_slice, try_as_base_slice_mut, two_adic_root_of_unity,
};
use crate::hash::{Digest, HashBackend};
use crate::merkle::{InternalBatchBuf, LeafBatchBuf, MERKLE_BATCH, MerkleTree};
use crate::utils::current_num_threads;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::mem::MaybeUninit;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

type P = <Goldilocks as Field>::Packing;

/// In-place bit-reversal permutation on a power-of-two slice.
#[inline]
fn bit_reverse_in_place<T>(buf: &mut [T]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let log_n = n.trailing_zeros();
    if log_n <= 1 {
        return;
    }
    let shift = usize::BITS - log_n;
    for i in 0..n {
        let j = i.reverse_bits() >> shift;
        if i < j {
            buf.swap(i, j);
        }
    }
}

/// Precomputed twiddle tables for radix-2 / radix-4 NTT of size `k`.
/// `stage_twiddles[s]` holds `half = 1 << s` powers of `omega_{2*half}`.
#[derive(Debug, Clone)]
pub struct NttTwiddles {
    pub k: usize,
    pub stage_twiddles: Vec<Vec<Goldilocks>>,
}

impl NttTwiddles {
    pub fn new(k: usize) -> Self {
        assert!(k.is_power_of_two());
        let log_k = k.trailing_zeros();
        let mut stage_twiddles = Vec::with_capacity(log_k as usize);
        for s in 0..log_k {
            let half = 1usize << s;
            let step_omega = two_adic_root_of_unity(s + 1).expect("log_k <= 32");
            let mut tw = Vec::with_capacity(half);
            let mut cur = Goldilocks::ONE;
            for _ in 0..half {
                tw.push(cur);
                cur *= step_omega;
            }
            stage_twiddles.push(tw);
        }
        Self { k, stage_twiddles }
    }
}

/// In-place forward radix-2 DIT NTT over base field `Goldilocks`.
pub fn ntt_f_in_place(buf: &mut [Goldilocks], twiddles: &NttTwiddles) {
    let n = buf.len();
    debug_assert_eq!(n, twiddles.k);
    if n <= 1 {
        return;
    }
    bit_reverse_in_place(buf);
    for (s, tw) in twiddles.stage_twiddles.iter().enumerate() {
        let half = 1usize << s;
        let len = half << 1;
        for chunk in buf.chunks_exact_mut(len) {
            let (lo, hi) = chunk.split_at_mut(half);
            for j in 0..half {
                let u = lo[j];
                let v = hi[j] * tw[j];
                lo[j] = u + v;
                hi[j] = u - v;
            }
        }
    }
}

/// In-place forward radix-2 DIT NTT over extension field `E` using base-field twiddles.
pub fn ntt_k_in_place<E: ExtensionField<Goldilocks>>(buf: &mut [E], twiddles: &NttTwiddles) {
    let n = buf.len();
    debug_assert_eq!(n, twiddles.k);
    if n <= 1 {
        return;
    }
    bit_reverse_in_place(buf);
    for (s, tw) in twiddles.stage_twiddles.iter().enumerate() {
        let half = 1usize << s;
        let len = half << 1;
        for chunk in buf.chunks_exact_mut(len) {
            let (lo, hi) = chunk.split_at_mut(half);
            for j in 0..half {
                let u = lo[j];
                let v = hi[j] * tw[j];
                lo[j] = u + v;
                hi[j] = u - v;
            }
        }
    }
}

#[inline(always)]
fn bit_rev(idx: usize, log_k: u32) -> usize {
    if log_k == 0 {
        0
    } else {
        idx.reverse_bits() >> (usize::BITS - log_k)
    }
}

// ---------------------------------------------------------------------------
// SIMD-vectorized row kernels using `Goldilocks::Packing` (AVX-512 / AVX2 / NEON / scalar)
// ---------------------------------------------------------------------------

#[inline(always)]
fn butterfly2_j0_row(lo: &mut [Goldilocks], hi: &mut [Goldilocks]) {
    let (lo_p, lo_s) = P::pack_slice_with_suffix_mut(lo);
    let (hi_p, hi_s) = P::pack_slice_with_suffix_mut(hi);
    for (u_slot, v_slot) in lo_p.iter_mut().zip(hi_p.iter_mut()) {
        let u = *u_slot;
        let v = *v_slot;
        *u_slot = u + v;
        *v_slot = u - v;
    }
    for (u_slot, v_slot) in lo_s.iter_mut().zip(hi_s.iter_mut()) {
        let u = *u_slot;
        let v = *v_slot;
        *u_slot = u + v;
        *v_slot = u - v;
    }
}

#[inline(always)]
fn butterfly2_tw_row(lo: &mut [Goldilocks], hi: &mut [Goldilocks], w: Goldilocks) {
    let (lo_p, lo_s) = P::pack_slice_with_suffix_mut(lo);
    let (hi_p, hi_s) = P::pack_slice_with_suffix_mut(hi);
    if !lo_p.is_empty() {
        let wp = P::from(w);
        for (u_slot, v_slot) in lo_p.iter_mut().zip(hi_p.iter_mut()) {
            let u = *u_slot;
            let v = *v_slot;
            *u_slot = u + v;
            *v_slot = (u - v) * wp;
        }
    }
    for (u_slot, v_slot) in lo_s.iter_mut().zip(hi_s.iter_mut()) {
        let u = *u_slot;
        let v = *v_slot;
        *u_slot = u + v;
        *v_slot = (u - v) * w;
    }
}

#[inline(always)]
fn butterfly4_j0_row(
    q0: &mut [Goldilocks],
    q1: &mut [Goldilocks],
    q2: &mut [Goldilocks],
    q3: &mut [Goldilocks],
    w4: Goldilocks,
) {
    let (p0, s0) = P::pack_slice_with_suffix_mut(q0);
    let (p1, s1) = P::pack_slice_with_suffix_mut(q1);
    let (p2, s2) = P::pack_slice_with_suffix_mut(q2);
    let (p3, s3) = P::pack_slice_with_suffix_mut(q3);
    let np = p0.len();
    if np > 0 {
        let w4_p = P::from(w4);
        let p1 = &mut p1[..np];
        let p2 = &mut p2[..np];
        let p3 = &mut p3[..np];
        for a in 0..np {
            let x0 = p0[a];
            let x1 = p1[a];
            let x2 = p2[a];
            let x3 = p3[a];
            let t0 = x0 + x2;
            let t1 = x1 + x3;
            let d02 = x0 - x2;
            let d13 = (x1 - x3) * w4_p;
            p0[a] = t0 + t1;
            p1[a] = t0 - t1;
            p2[a] = d02 + d13;
            p3[a] = d02 - d13;
        }
    }
    let ns = s0.len();
    if ns > 0 {
        let s1 = &mut s1[..ns];
        let s2 = &mut s2[..ns];
        let s3 = &mut s3[..ns];
        for a in 0..ns {
            let x0 = s0[a];
            let x1 = s1[a];
            let x2 = s2[a];
            let x3 = s3[a];
            let t0 = x0 + x2;
            let t1 = x1 + x3;
            let d02 = x0 - x2;
            let d13 = (x1 - x3) * w4;
            s0[a] = t0 + t1;
            s1[a] = t0 - t1;
            s2[a] = d02 + d13;
            s3[a] = d02 - d13;
        }
    }
}

#[inline(always)]
fn butterfly4_tw_row(
    q0: &mut [Goldilocks],
    q1: &mut [Goldilocks],
    q2: &mut [Goldilocks],
    q3: &mut [Goldilocks],
    w1: Goldilocks,
    w2: Goldilocks,
    w3: Goldilocks,
    w4: Goldilocks,
) {
    let (p0, s0) = P::pack_slice_with_suffix_mut(q0);
    let (p1, s1) = P::pack_slice_with_suffix_mut(q1);
    let (p2, s2) = P::pack_slice_with_suffix_mut(q2);
    let (p3, s3) = P::pack_slice_with_suffix_mut(q3);
    let np = p0.len();
    if np > 0 {
        let w1_p = P::from(w1);
        let w2_p = P::from(w2);
        let w3_p = P::from(w3);
        let w4_p = P::from(w4);
        let p1 = &mut p1[..np];
        let p2 = &mut p2[..np];
        let p3 = &mut p3[..np];
        for a in 0..np {
            let x0 = p0[a];
            let x1 = p1[a];
            let x2 = p2[a];
            let x3 = p3[a];
            let t0 = x0 + x2;
            let t1 = x1 + x3;
            let d02 = x0 - x2;
            let d13 = (x1 - x3) * w4_p;
            p0[a] = t0 + t1;
            p1[a] = (t0 - t1) * w2_p;
            p2[a] = (d02 + d13) * w1_p;
            p3[a] = (d02 - d13) * w3_p;
        }
    }
    let ns = s0.len();
    if ns > 0 {
        let s1 = &mut s1[..ns];
        let s2 = &mut s2[..ns];
        let s3 = &mut s3[..ns];
        for a in 0..ns {
            let x0 = s0[a];
            let x1 = s1[a];
            let x2 = s2[a];
            let x3 = s3[a];
            let t0 = x0 + x2;
            let t1 = x1 + x3;
            let d02 = x0 - x2;
            let d13 = (x1 - x3) * w4;
            s0[a] = t0 + t1;
            s1[a] = (t0 - t1) * w2;
            s2[a] = (d02 + d13) * w1;
            s3[a] = (d02 - d13) * w3;
        }
    }
}

#[inline(always)]
fn scale_row_f(dst: &mut [Goldilocks], src: &[Goldilocks], scale: Goldilocks) {
    let (dp, ds) = P::pack_slice_with_suffix_mut(dst);
    let (sp, ss) = P::pack_slice_with_suffix(src);
    if !dp.is_empty() {
        let scale_p = P::from(scale);
        for (d, &s) in dp.iter_mut().zip(sp.iter()) {
            *d = s * scale_p;
        }
    }
    for (d, &s) in ds.iter_mut().zip(ss.iter()) {
        *d = s * scale;
    }
}

#[inline(always)]
fn horner_mul_add_row_f(acc: &mut [Goldilocks], row: &[Goldilocks], x: Goldilocks) {
    let (ap, asuf) = P::pack_slice_with_suffix_mut(acc);
    let (rp, rsuf) = P::pack_slice_with_suffix(row);
    if !ap.is_empty() {
        let x_p = P::from(x);
        for (a, &r) in ap.iter_mut().zip(rp.iter()) {
            *a = *a * x_p + r;
        }
    }
    for (a, &r) in asuf.iter_mut().zip(rsuf.iter()) {
        *a = *a * x + r;
    }
}

// ---------------------------------------------------------------------------
// Column-major `[k][B]` Radix-4 / Radix-2 DIF NTT over base field `Goldilocks`
// (also directly powers `K2` with `B_eff = 2*B` and `K3` with `B_eff = 3*B`!)
// ---------------------------------------------------------------------------

#[inline]
fn radix2_stage_f_fixed<const B: usize>(
    chunk: &mut [Goldilocks],
    half: usize,
    tw: &[Goldilocks],
    parallel: bool,
) {
    let (lo, hi) = chunk.split_at_mut(half * B);
    #[cfg(feature = "parallel")]
    if parallel && half >= 1024 {
        let j_tile = (half / 64).clamp(64, 2048);
        lo.par_chunks_mut(j_tile * B)
            .zip(hi.par_chunks_mut(j_tile * B))
            .enumerate()
            .for_each(|(t_idx, (lo_t, hi_t))| {
                let j_base = t_idx * j_tile;
                let count = lo_t.len() / B;
                for dj in 0..count {
                    let j = j_base + dj;
                    let off = dj * B;
                    if j == 0 {
                        butterfly2_j0_row(&mut lo_t[off..off + B], &mut hi_t[off..off + B]);
                    } else {
                        butterfly2_tw_row(&mut lo_t[off..off + B], &mut hi_t[off..off + B], tw[j]);
                    }
                }
            });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    butterfly2_j0_row(&mut lo[..B], &mut hi[..B]);
    for (j, &w) in tw.iter().enumerate().take(half).skip(1) {
        let off = j * B;
        butterfly2_tw_row(&mut lo[off..off + B], &mut hi[off..off + B], w);
    }
}

#[inline]
fn radix4_stage_f_fixed<const B: usize>(
    chunk: &mut [Goldilocks],
    quarter: usize,
    tw_hi: &[Goldilocks],
    tw_lo: &[Goldilocks],
    w4: Goldilocks,
    parallel: bool,
) {
    let stride = quarter * B;
    let (ab, cd) = chunk.split_at_mut(2 * stride);
    let (q0, q1) = ab.split_at_mut(stride);
    let (q2, q3) = cd.split_at_mut(stride);

    if quarter == 1 {
        butterfly4_j0_row(&mut q0[..B], &mut q1[..B], &mut q2[..B], &mut q3[..B], w4);
        return;
    }

    #[cfg(feature = "parallel")]
    if parallel && quarter >= 1024 {
        let j_tile = (quarter / 64).clamp(64, 2048);
        q0.par_chunks_mut(j_tile * B)
            .zip(q1.par_chunks_mut(j_tile * B))
            .zip(q2.par_chunks_mut(j_tile * B))
            .zip(q3.par_chunks_mut(j_tile * B))
            .enumerate()
            .for_each(|(t_idx, (((s0, s1), s2), s3))| {
                let j_base = t_idx * j_tile;
                let count = s0.len() / B;
                for dj in 0..count {
                    let j = j_base + dj;
                    let off = dj * B;
                    if j == 0 {
                        butterfly4_j0_row(
                            &mut s0[off..off + B],
                            &mut s1[off..off + B],
                            &mut s2[off..off + B],
                            &mut s3[off..off + B],
                            w4,
                        );
                    } else {
                        let w1 = tw_hi[j];
                        let w2 = tw_lo[j];
                        let w3 = w1 * w2;
                        butterfly4_tw_row(
                            &mut s0[off..off + B],
                            &mut s1[off..off + B],
                            &mut s2[off..off + B],
                            &mut s3[off..off + B],
                            w1,
                            w2,
                            w3,
                            w4,
                        );
                    }
                }
            });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    butterfly4_j0_row(&mut q0[..B], &mut q1[..B], &mut q2[..B], &mut q3[..B], w4);
    for j in 1..quarter {
        let w1 = tw_hi[j];
        let w2 = tw_lo[j];
        let w3 = w1 * w2;
        let off = j * B;
        butterfly4_tw_row(
            &mut q0[off..off + B],
            &mut q1[off..off + B],
            &mut q2[off..off + B],
            &mut q3[off..off + B],
            w1,
            w2,
            w3,
            w4,
        );
    }
}

fn dif_ntt_cols_f_seq_fixed<const B: usize>(
    buf: &mut [Goldilocks],
    k: usize,
    twiddles: &NttTwiddles,
) {
    debug_assert_eq!(buf.len(), k * B);
    if k <= 1 {
        return;
    }
    let log_k = k.trailing_zeros() as usize;
    let mut s = log_k;
    // If `log_k` is odd, peel off the top radix-2 stage so all remaining stages pair in radix-4.
    if s & 1 == 1 {
        s -= 1;
        let half = 1usize << s;
        let len = half << 1;
        let tw = &twiddles.stage_twiddles[s];
        for chunk in buf.chunks_exact_mut(len * B) {
            radix2_stage_f_fixed::<B>(chunk, half, tw, false);
        }
    }
    if s == 0 {
        return;
    }
    let w4 = twiddles.stage_twiddles[1][1];
    while s >= 2 {
        let s_hi = s - 1;
        let s_lo = s - 2;
        let quarter = 1usize << s_lo;
        let len = quarter << 2;
        let tw_hi = &twiddles.stage_twiddles[s_hi];
        let tw_lo = &twiddles.stage_twiddles[s_lo];
        for chunk in buf.chunks_exact_mut(len * B) {
            radix4_stage_f_fixed::<B>(chunk, quarter, tw_hi, tw_lo, w4, false);
        }
        s -= 2;
    }
}

fn dif_ntt_cols_f_fixed<const B: usize>(
    buf: &mut [Goldilocks],
    k: usize,
    twiddles: &NttTwiddles,
    parallel_inner: bool,
) {
    debug_assert_eq!(buf.len(), k * B);
    if k <= 1 {
        return;
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = parallel_inner;
        dif_ntt_cols_f_seq_fixed::<B>(buf, k, twiddles);
    }
    #[cfg(feature = "parallel")]
    {
        if !parallel_inner || k < 256 {
            dif_ntt_cols_f_seq_fixed::<B>(buf, k, twiddles);
            return;
        }
        let log_k = k.trailing_zeros() as usize;
        let mut s = log_k;
        if s & 1 == 1 {
            s -= 1;
            let half = 1usize << s;
            let len = half << 1;
            let tw = &twiddles.stage_twiddles[s];
            let num_chunks = k / len;
            if num_chunks >= 64 {
                buf.par_chunks_exact_mut(len * B).for_each(|chunk| {
                    radix2_stage_f_fixed::<B>(chunk, half, tw, false);
                    dif_ntt_cols_f_seq_fixed::<B>(&mut chunk[..half * B], half, twiddles);
                    dif_ntt_cols_f_seq_fixed::<B>(&mut chunk[half * B..], half, twiddles);
                });
                return;
            }
            for chunk in buf.chunks_exact_mut(len * B) {
                radix2_stage_f_fixed::<B>(chunk, half, tw, true);
            }
        }
        if s == 0 {
            return;
        }
        let w4 = twiddles.stage_twiddles[1][1];
        while s >= 2 {
            let s_hi = s - 1;
            let s_lo = s - 2;
            let quarter = 1usize << s_lo;
            let len = quarter << 2;
            let num_chunks = k / len;
            if num_chunks >= 64 {
                // Switch to L1/L2-local per-chunk sequential finish with a single Rayon barrier.
                buf.par_chunks_exact_mut(len * B)
                    .for_each(|chunk| dif_ntt_cols_f_seq_fixed::<B>(chunk, len, twiddles));
                return;
            }
            let tw_hi = &twiddles.stage_twiddles[s_hi];
            let tw_lo = &twiddles.stage_twiddles[s_lo];
            if num_chunks >= 8 {
                buf.par_chunks_exact_mut(len * B).for_each(|chunk| {
                    radix4_stage_f_fixed::<B>(chunk, quarter, tw_hi, tw_lo, w4, false);
                });
            } else {
                for chunk in buf.chunks_exact_mut(len * B) {
                    radix4_stage_f_fixed::<B>(chunk, quarter, tw_hi, tw_lo, w4, true);
                }
            }
            s -= 2;
        }
    }
}

fn dif_ntt_cols_f_dyn(
    buf: &mut [Goldilocks],
    k: usize,
    width: usize,
    twiddles: &NttTwiddles,
    parallel_inner: bool,
) {
    debug_assert_eq!(buf.len(), k * width);
    if k <= 1 {
        return;
    }
    let log_k = k.trailing_zeros() as usize;
    for s in (0..log_k).rev() {
        let half = 1usize << s;
        let len = half << 1;
        let tw = &twiddles.stage_twiddles[s];
        let run_chunk = |chunk: &mut [Goldilocks]| {
            let (lo, hi) = chunk.split_at_mut(half * width);
            butterfly2_j0_row(&mut lo[..width], &mut hi[..width]);
            for (j, &w) in tw.iter().enumerate().take(half).skip(1) {
                let off = j * width;
                butterfly2_tw_row(&mut lo[off..off + width], &mut hi[off..off + width], w);
            }
        };
        #[cfg(feature = "parallel")]
        if parallel_inner && k / len >= 16 {
            buf.par_chunks_exact_mut(len * width).for_each(run_chunk);
            continue;
        }
        #[cfg(not(feature = "parallel"))]
        let _ = parallel_inner;
        buf.chunks_exact_mut(len * width).for_each(run_chunk);
    }
}

#[inline]
fn dif_ntt_cols_f(
    buf: &mut [Goldilocks],
    k: usize,
    width: usize,
    twiddles: &NttTwiddles,
    parallel_inner: bool,
) {
    // Fixed const-generic widths cover F (1..=64), K2 (2*B = 2..=64), and K3 (3*B = 3..=96).
    match width {
        1 => dif_ntt_cols_f_fixed::<1>(buf, k, twiddles, parallel_inner),
        2 => dif_ntt_cols_f_fixed::<2>(buf, k, twiddles, parallel_inner),
        3 => dif_ntt_cols_f_fixed::<3>(buf, k, twiddles, parallel_inner),
        4 => dif_ntt_cols_f_fixed::<4>(buf, k, twiddles, parallel_inner),
        6 => dif_ntt_cols_f_fixed::<6>(buf, k, twiddles, parallel_inner),
        8 => dif_ntt_cols_f_fixed::<8>(buf, k, twiddles, parallel_inner),
        12 => dif_ntt_cols_f_fixed::<12>(buf, k, twiddles, parallel_inner),
        16 => dif_ntt_cols_f_fixed::<16>(buf, k, twiddles, parallel_inner),
        24 => dif_ntt_cols_f_fixed::<24>(buf, k, twiddles, parallel_inner),
        32 => dif_ntt_cols_f_fixed::<32>(buf, k, twiddles, parallel_inner),
        48 => dif_ntt_cols_f_fixed::<48>(buf, k, twiddles, parallel_inner),
        64 => dif_ntt_cols_f_fixed::<64>(buf, k, twiddles, parallel_inner),
        96 => dif_ntt_cols_f_fixed::<96>(buf, k, twiddles, parallel_inner),
        _ => dif_ntt_cols_f_dyn(buf, k, width, twiddles, parallel_inner),
    }
}

fn dif_ntt_cols_k_generic<E: ExtensionField<Goldilocks>>(
    buf: &mut [E],
    k: usize,
    width: usize,
    twiddles: &NttTwiddles,
    parallel_inner: bool,
) {
    debug_assert_eq!(buf.len(), k * width);
    if k <= 1 {
        return;
    }
    let log_k = k.trailing_zeros() as usize;
    for s in (0..log_k).rev() {
        let half = 1usize << s;
        let len = half << 1;
        let tw = &twiddles.stage_twiddles[s];
        let run_chunk = |chunk: &mut [E]| {
            let (lo, hi) = chunk.split_at_mut(half * width);
            for (j, &w) in tw.iter().enumerate().take(half) {
                let off = j * width;
                if j == 0 {
                    for a in 0..width {
                        let u = lo[off + a];
                        let v = hi[off + a];
                        lo[off + a] = u + v;
                        hi[off + a] = u - v;
                    }
                } else {
                    for a in 0..width {
                        let u = lo[off + a];
                        let v = hi[off + a];
                        lo[off + a] = u + v;
                        hi[off + a] = (u - v) * w;
                    }
                }
            }
        };
        #[cfg(feature = "parallel")]
        if parallel_inner && k / len >= 16 {
            buf.par_chunks_exact_mut(len * width).for_each(run_chunk);
            continue;
        }
        #[cfg(not(feature = "parallel"))]
        let _ = parallel_inner;
        buf.chunks_exact_mut(len * width).for_each(run_chunk);
    }
}

#[inline]
fn dif_ntt_cols_k<E: ExtensionField<Goldilocks>>(
    buf: &mut [E],
    k: usize,
    width: usize,
    twiddles: &NttTwiddles,
    parallel_inner: bool,
) {
    if let Some((base_buf, dim)) = try_as_base_slice_mut(buf) {
        dif_ntt_cols_f(base_buf, k, width * dim, twiddles, parallel_inner);
    } else {
        dif_ntt_cols_k_generic(buf, k, width, twiddles, parallel_inner);
    }
}

// ---------------------------------------------------------------------------
// Shared-power column-major coset scaling (SIMD-vectorized via `Goldilocks::Packing`)
// ---------------------------------------------------------------------------

fn coset_scale_cols_f(
    message: &[Goldilocks],
    dst: &mut [Goldilocks],
    k: usize,
    width: usize,
    omega_n: Goldilocks,
    coset: usize,
    parallel: bool,
) {
    debug_assert_eq!(message.len(), k * width);
    debug_assert_eq!(dst.len(), k * width);
    if coset == 0 {
        #[cfg(feature = "parallel")]
        if parallel && message.len() >= 16384 {
            dst.par_chunks_mut(4096)
                .zip(message.par_chunks(4096))
                .for_each(|(d, m)| d.copy_from_slice(m));
            return;
        }
        #[cfg(not(feature = "parallel"))]
        let _ = parallel;
        dst.copy_from_slice(message);
        return;
    }
    let step = omega_n.exp_u64(coset as u64);
    #[cfg(feature = "parallel")]
    if parallel && k >= 1024 {
        let j_tile = (k / 64).clamp(64, 4096);
        dst.par_chunks_mut(j_tile * width)
            .zip(message.par_chunks(j_tile * width))
            .enumerate()
            .for_each(|(t_idx, (d_chunk, m_chunk))| {
                let mut cur = step.exp_u64((t_idx * j_tile) as u64);
                for (dc, mc) in d_chunk
                    .chunks_exact_mut(width)
                    .zip(m_chunk.chunks_exact(width))
                {
                    scale_row_f(dc, mc, cur);
                    cur *= step;
                }
            });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    let mut cur = Goldilocks::ONE;
    for (dc, mc) in dst.chunks_exact_mut(width).zip(message.chunks_exact(width)) {
        scale_row_f(dc, mc, cur);
        cur *= step;
    }
}

fn coset_scale_cols_k<E: ExtensionField<Goldilocks>>(
    message: &[E],
    dst: &mut [E],
    k: usize,
    width: usize,
    omega_n: Goldilocks,
    coset: usize,
    parallel: bool,
) {
    debug_assert_eq!(message.len(), k * width);
    debug_assert_eq!(dst.len(), k * width);
    if let (Some((msg_base, dim)), Some((dst_base, _))) =
        (try_as_base_slice(message), try_as_base_slice_mut(dst))
    {
        coset_scale_cols_f(msg_base, dst_base, k, width * dim, omega_n, coset, parallel);
        return;
    }
    if coset == 0 {
        #[cfg(feature = "parallel")]
        if parallel && message.len() >= 16384 {
            dst.par_chunks_mut(4096)
                .zip(message.par_chunks(4096))
                .for_each(|(d, m)| d.copy_from_slice(m));
            return;
        }
        #[cfg(not(feature = "parallel"))]
        let _ = parallel;
        dst.copy_from_slice(message);
        return;
    }
    let step = omega_n.exp_u64(coset as u64);
    #[cfg(feature = "parallel")]
    if parallel && k >= 1024 {
        let j_tile = (k / 64).clamp(64, 4096);
        dst.par_chunks_mut(j_tile * width)
            .zip(message.par_chunks(j_tile * width))
            .enumerate()
            .for_each(|(t_idx, (d_chunk, m_chunk))| {
                let mut cur = step.exp_u64((t_idx * j_tile) as u64);
                for (dc, mc) in d_chunk
                    .chunks_exact_mut(width)
                    .zip(m_chunk.chunks_exact(width))
                {
                    for a in 0..width {
                        dc[a] = mc[a] * cur;
                    }
                    cur *= step;
                }
            });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    let mut cur = Goldilocks::ONE;
    for (dc, mc) in dst.chunks_exact_mut(width).zip(message.chunks_exact(width)) {
        for a in 0..width {
            dc[a] = mc[a] * cur;
        }
        cur *= step;
    }
}

/// Allocate a `Vec<T>` of length `len` initialized directly via `f` without redundant zeroing.
fn alloc_uninit_vec_with<T: Copy + Send>(
    len: usize,
    init: impl FnOnce(&mut [MaybeUninit<T>]),
) -> Vec<T> {
    let mut v: Vec<T> = Vec::with_capacity(len);
    init(&mut v.spare_capacity_mut()[..len]);
    // SAFETY: caller's `init` closure initializes all `len` slots.
    unsafe {
        v.set_len(len);
    }
    v
}

/// Column-major coset-NTT encoder over base field `Goldilocks`:
/// Produces column-major table U of length `n * B` where leaf `c` occupies `U[c*B .. (c+1)*B]`,
/// and `U[c*B + a] = sum_{j=0}^{k-1} M[a + B*j] * omega_n^{c*j}`.
pub fn encode_table_f(message: &[Goldilocks], b: usize, r: usize) -> Vec<Goldilocks> {
    encode_table_f_with_scratch_cap(message, b, r, 4 * 1024 * 1024)
}

fn encode_table_f_with_scratch_cap(
    message: &[Goldilocks],
    b: usize,
    r: usize,
    target_scratch_elems: usize,
) -> Vec<Goldilocks> {
    let width = 1usize << b;
    assert_eq!(message.len() % width, 0);
    let k = message.len() >> b;
    assert!(k.is_power_of_two());
    let log_k = k.trailing_zeros();
    let num_cosets = 1usize << r;
    let n = k.checked_shl(r as u32).expect("domain size overflow");
    let log_n = n.trailing_zeros();
    let omega_n = two_adic_root_of_unity(log_n).expect("log_n <= 32");
    let twiddles = NttTwiddles::new(k);
    let total_len = n.checked_mul(width).expect("table element count overflow");

    let coset_elems = message.len();
    let coset_batch = (target_scratch_elems / coset_elems).clamp(1, num_cosets);
    let scratch_elems = coset_batch
        .checked_mul(coset_elems)
        .expect("scratch buffer size overflow");
    let mut scratch: Vec<Goldilocks> = alloc_uninit_vec_with(scratch_elems, |uninit| {
        #[cfg(feature = "parallel")]
        if scratch_elems >= 16384 {
            uninit.par_chunks_mut(4096).for_each(|c| {
                for slot in c.iter_mut() {
                    slot.write(Goldilocks::ZERO);
                }
            });
            return;
        }
        for slot in uninit.iter_mut() {
            slot.write(Goldilocks::ZERO);
        }
    });

    let mut table: Vec<Goldilocks> = Vec::with_capacity(total_len);
    {
        let table_uninit = &mut table.spare_capacity_mut()[..total_len];
        let row_stride = num_cosets * width;
        assert_eq!(table_uninit.len(), k * row_stride);

        let threads = current_num_threads();
        let mut coset_start = 0usize;
        while coset_start < num_cosets {
            let batch_len = (num_cosets - coset_start).min(coset_batch);
            let active_scratch = &mut scratch[..batch_len * coset_elems];

            #[cfg(feature = "parallel")]
            if batch_len >= threads && batch_len >= 8 {
                active_scratch
                    .par_chunks_exact_mut(coset_elems)
                    .enumerate()
                    .for_each(|(s_local, buf)| {
                        let s = coset_start + s_local;
                        coset_scale_cols_f(message, buf, k, width, omega_n, s, false);
                        dif_ntt_cols_f(buf, k, width, &twiddles, false);
                    });
            } else {
                for s_local in 0..batch_len {
                    let s = coset_start + s_local;
                    let buf =
                        &mut active_scratch[s_local * coset_elems..(s_local + 1) * coset_elems];
                    coset_scale_cols_f(message, buf, k, width, omega_n, s, true);
                    dif_ntt_cols_f(buf, k, width, &twiddles, true);
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                let _ = threads;
                for s_local in 0..batch_len {
                    let s = coset_start + s_local;
                    let buf =
                        &mut active_scratch[s_local * coset_elems..(s_local + 1) * coset_elems];
                    coset_scale_cols_f(message, buf, k, width, omega_n, s, false);
                    dif_ntt_cols_f(buf, k, width, &twiddles, false);
                }
            }

            let copy_row = |(q, row_q): (usize, &mut [MaybeUninit<Goldilocks>])| {
                let idx = bit_rev(q, log_k);
                let src_off = idx * width;
                for s_local in 0..batch_len {
                    let src = &active_scratch[s_local * coset_elems + src_off..][..width];
                    let dst_off = (coset_start + s_local) * width;
                    let dst = &mut row_q[dst_off..dst_off + width];
                    for (slot, &val) in dst.iter_mut().zip(src.iter()) {
                        slot.write(val);
                    }
                }
            };
            #[cfg(feature = "parallel")]
            table_uninit
                .par_chunks_exact_mut(row_stride)
                .enumerate()
                .for_each(copy_row);
            #[cfg(not(feature = "parallel"))]
            table_uninit
                .chunks_exact_mut(row_stride)
                .enumerate()
                .for_each(copy_row);

            coset_start += batch_len;
        }
        assert_eq!(coset_start, num_cosets);
    }
    // SAFETY: across `coset_start` covering `0..num_cosets` and `q` covering `0..k`, every
    // contiguous column slice `[(q * num_cosets + s) * width .. + width]` is initialized once.
    unsafe {
        table.set_len(total_len);
    }
    table
}

/// Column-major coset-NTT encoder over extension field `E`:
/// Produces column-major table U of length `n * B` where leaf `c` occupies `U[c*B .. (c+1)*B]`,
/// and `U[c*B + a] = sum_{j=0}^{k-1} M[a + B*j] * omega_n^{c*j}`.
pub fn encode_table_k<E: ExtensionField<Goldilocks>>(message: &[E], b: usize, r: usize) -> Vec<E> {
    encode_table_k_with_scratch_cap(message, b, r, 16 * 1024 * 1024)
}

fn encode_table_k_with_scratch_cap<E: ExtensionField<Goldilocks>>(
    message: &[E],
    b: usize,
    r: usize,
    target_scratch_elems: usize,
) -> Vec<E> {
    let width = 1usize << b;
    assert_eq!(message.len() % width, 0);
    let k = message.len() >> b;
    assert!(k.is_power_of_two());
    let log_k = k.trailing_zeros();
    let num_cosets = 1usize << r;
    let n = k.checked_shl(r as u32).expect("domain size overflow");
    let log_n = n.trailing_zeros();
    let omega_n = two_adic_root_of_unity(log_n).expect("log_n <= 32");
    let twiddles = NttTwiddles::new(k);
    let total_len = n.checked_mul(width).expect("table element count overflow");

    let coset_elems = message.len();
    let coset_batch = (target_scratch_elems / coset_elems).clamp(1, num_cosets);
    let scratch_elems = coset_batch
        .checked_mul(coset_elems)
        .expect("scratch buffer size overflow");
    let mut scratch: Vec<E> = alloc_uninit_vec_with(scratch_elems, |uninit| {
        #[cfg(feature = "parallel")]
        if scratch_elems >= 16384 {
            uninit.par_chunks_mut(4096).for_each(|c| {
                for slot in c.iter_mut() {
                    slot.write(E::ZERO);
                }
            });
            return;
        }
        for slot in uninit.iter_mut() {
            slot.write(E::ZERO);
        }
    });

    let mut table: Vec<E> = Vec::with_capacity(total_len);
    {
        let table_uninit = &mut table.spare_capacity_mut()[..total_len];
        let row_stride = num_cosets * width;
        assert_eq!(table_uninit.len(), k * row_stride);

        let threads = current_num_threads();
        let mut coset_start = 0usize;
        while coset_start < num_cosets {
            let batch_len = (num_cosets - coset_start).min(coset_batch);
            let active_scratch = &mut scratch[..batch_len * coset_elems];

            #[cfg(feature = "parallel")]
            if batch_len >= threads && batch_len >= 8 {
                active_scratch
                    .par_chunks_exact_mut(coset_elems)
                    .enumerate()
                    .for_each(|(s_local, buf)| {
                        let s = coset_start + s_local;
                        coset_scale_cols_k(message, buf, k, width, omega_n, s, false);
                        dif_ntt_cols_k(buf, k, width, &twiddles, false);
                    });
            } else {
                for s_local in 0..batch_len {
                    let s = coset_start + s_local;
                    let buf =
                        &mut active_scratch[s_local * coset_elems..(s_local + 1) * coset_elems];
                    coset_scale_cols_k(message, buf, k, width, omega_n, s, true);
                    dif_ntt_cols_k(buf, k, width, &twiddles, true);
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                let _ = threads;
                for s_local in 0..batch_len {
                    let s = coset_start + s_local;
                    let buf =
                        &mut active_scratch[s_local * coset_elems..(s_local + 1) * coset_elems];
                    coset_scale_cols_k(message, buf, k, width, omega_n, s, false);
                    dif_ntt_cols_k(buf, k, width, &twiddles, false);
                }
            }

            let copy_row = |(q, row_q): (usize, &mut [MaybeUninit<E>])| {
                let idx = bit_rev(q, log_k);
                let src_off = idx * width;
                for s_local in 0..batch_len {
                    let src = &active_scratch[s_local * coset_elems + src_off..][..width];
                    let dst_off = (coset_start + s_local) * width;
                    let dst = &mut row_q[dst_off..dst_off + width];
                    for (slot, &val) in dst.iter_mut().zip(src.iter()) {
                        slot.write(val);
                    }
                }
            };
            #[cfg(feature = "parallel")]
            table_uninit
                .par_chunks_exact_mut(row_stride)
                .enumerate()
                .for_each(copy_row);
            #[cfg(not(feature = "parallel"))]
            table_uninit
                .chunks_exact_mut(row_stride)
                .enumerate()
                .for_each(copy_row);

            coset_start += batch_len;
        }
        assert_eq!(coset_start, num_cosets);
    }
    // SAFETY: every column slice `[(q * num_cosets + s) * width .. + width]` is initialized once.
    unsafe {
        table.set_len(total_len);
    }
    table
}

// ---------------------------------------------------------------------------
// Streaming Fused Coset-NTT + Merkle Tree Build
// ---------------------------------------------------------------------------

#[cfg(feature = "parallel")]
#[derive(Copy, Clone)]
struct DisjointUninitDigests(*mut MaybeUninit<Digest>);
// SAFETY: every parallel worker only writes to strictly disjoint indices `q * half_cosets + j`
// with disjoint `j in [j_start, j_end)` and never aliases another worker's slot.
#[cfg(feature = "parallel")]
unsafe impl Sync for DisjointUninitDigests {}

#[cfg(feature = "parallel")]
impl DisjointUninitDigests {
    #[inline(always)]
    unsafe fn copy_slice_at(self, idx: usize, src: &[Digest]) {
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr().cast::<MaybeUninit<Digest>>(),
                self.0.add(idx),
                src.len(),
            );
        }
    }
}

/// Streaming fused RS encoding + binary Merkle tree construction over extension field `E`.
///
/// Computes sibling leaf pairs `(2i, 2i+1)` directly in L1/L2 scratch buffers via SIMD
/// column-major DIF coset-NTT and hashes them straight into `MerkleTree` height-1 nodes.
pub fn encode_and_build_merkle_k<H: HashBackend, E: ExtensionField<Goldilocks>>(
    tree_index: u8,
    params_id: [u8; 8],
    message: &[E],
    b: usize,
    r: usize,
    reuse_nodes: Option<Vec<Digest>>,
) -> (MerkleTree<H>, f64, f64) {
    let width = 1usize << b;
    assert_eq!(message.len() % width, 0);
    let k = message.len() >> b;
    assert!(k.is_power_of_two());
    let log_k = k.trailing_zeros();
    let num_cosets = 1usize << r;
    let n = k.checked_shl(r as u32).expect("domain size overflow");
    assert!(
        n <= (1usize << 32),
        "leaf count exceeds 32-bit header address"
    );
    let log_n = n.trailing_zeros() as usize;

    if log_n == 0 {
        drop(reuse_nodes);
        let t_mk = Instant::now();
        let tree = MerkleTree::<H>::build_k(tree_index, params_id, message, width);
        return (tree, 0.0, t_mk.elapsed().as_secs_f64() * 1000.0);
    }

    let omega_n = two_adic_root_of_unity(log_n as u32).expect("log_n <= 32");
    let twiddles = NttTwiddles::new(k);

    if r == 0 {
        let t_ntt = Instant::now();
        let mut buf = message.to_vec();
        dif_ntt_cols_k(&mut buf, k, width, &twiddles, true);
        let ntt_ms = t_ntt.elapsed().as_secs_f64() * 1000.0;

        let t_h1 = Instant::now();
        // SAFETY: the initializer writes every slot of `height1[0..k/2]`.
        let (tree, upper_ms) = unsafe {
            MerkleTree::<H>::from_height1_uninit(
                tree_index,
                params_id,
                log_n,
                reuse_nodes,
                |height1| {
                    let hash_r0_chunk = |(leaf_batch, node_batch): &mut (
                        LeafBatchBuf,
                        InternalBatchBuf,
                    ),
                                         (chunk_idx, slots): (
                        usize,
                        &mut [MaybeUninit<Digest>],
                    )| {
                        let base_i = chunk_idx * MERKLE_BATCH;
                        let cnt = slots.len();
                        let mut l_addrs = [0usize; MERKLE_BATCH];
                        let mut r_addrs = [0usize; MERKLE_BATCH];
                        let mut p_addrs = [0usize; MERKLE_BATCH];
                        let mut l_cols: [&[E]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
                        let mut r_cols: [&[E]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
                        for m in 0..cnt {
                            let i = base_i + m;
                            let idx_l = bit_rev(2 * i, log_k);
                            let idx_r = bit_rev(2 * i + 1, log_k);
                            l_addrs[m] = 2 * i;
                            r_addrs[m] = 2 * i + 1;
                            p_addrs[m] = i;
                            l_cols[m] = &buf[idx_l * width..(idx_l + 1) * width];
                            r_cols[m] = &buf[idx_r * width..(idx_r + 1) * width];
                        }
                        let mut hl = [[0u8; 32]; MERKLE_BATCH];
                        let mut hr = [[0u8; 32]; MERKLE_BATCH];
                        let mut hp = [[0u8; 32]; MERKLE_BATCH];
                        leaf_batch.hash_k_batch::<H, E>(
                            &l_addrs[..cnt],
                            &l_cols[..cnt],
                            &mut hl[..cnt],
                        );
                        leaf_batch.hash_k_batch::<H, E>(
                            &r_addrs[..cnt],
                            &r_cols[..cnt],
                            &mut hr[..cnt],
                        );
                        node_batch.hash_pairs::<H>(
                            &p_addrs[..cnt],
                            &hl[..cnt],
                            &hr[..cnt],
                            &mut hp[..cnt],
                        );
                        for (slot, &d) in slots.iter_mut().zip(hp.iter().take(cnt)) {
                            slot.write(d);
                        }
                    };
                    #[cfg(feature = "parallel")]
                    height1
                        .par_chunks_mut(MERKLE_BATCH)
                        .enumerate()
                        .for_each_init(
                            || {
                                (
                                    LeafBatchBuf::new_k::<E>(tree_index, params_id, width),
                                    InternalBatchBuf::new(tree_index, 1, params_id),
                                )
                            },
                            hash_r0_chunk,
                        );
                    #[cfg(not(feature = "parallel"))]
                    {
                        let mut state = (
                            LeafBatchBuf::new_k::<E>(tree_index, params_id, width),
                            InternalBatchBuf::new(tree_index, 1, params_id),
                        );
                        for item in height1.chunks_mut(MERKLE_BATCH).enumerate() {
                            hash_r0_chunk(&mut state, item);
                        }
                    }
                },
            )
        };
        let merkle_ms = (t_h1.elapsed().as_secs_f64() * 1000.0 - upper_ms).max(0.0) + upper_ms;
        return (tree, ntt_ms, merkle_ms);
    }

    let half_cosets = num_cosets >> 1;
    let coset_elems = message.len();
    #[cfg(feature = "parallel")]
    let pair_bytes = 2 * coset_elems * (E::DIMENSION * 8);
    #[cfg(feature = "parallel")]
    let threads = current_num_threads();

    // Regime A: outer parallel across coset-pair chunks when active single-coset working set
    // across all threads stays L3-resident (`pair_bytes * threads <= 256 MiB`, i.e., active
    // `coset_bytes * threads <= 128 MiB`) so per-thread NTTs avoid L3 thrashing (`d = 18/19 K3`
    // cleanly route to shared-buffer Regime B while `d=17 K3 / d=18 K2` avoid Regime B's inner
    // Rayon barrier overhead on large `r`).
    #[cfg(feature = "parallel")]
    if half_cosets >= 2 * threads && pair_bytes.saturating_mul(threads) <= (1usize << 28) {
        // Chunk `j` in multiples of 8 digests (256 B = 4 cache lines) to eliminate false sharing
        // on `height1[q * half_cosets + j]`.
        let raw_chunk = (half_cosets / (threads * 4)).clamp(8, 64);
        let j_chunk = ((raw_chunk + 7) & !7).min(half_cosets).max(1);
        let num_chunks = half_cosets.div_ceil(j_chunk);
        // Tile `j_block` consecutive coset-pairs in an L2/L3-resident `k * j_block` digest
        // buffer (<= 4 MiB per thread) and flush to `height1` in ascending `q` order as
        // contiguous 64B-512B full-cache-line writes.
        let max_tile_digests = (4 * 1024 * 1024) / std::mem::size_of::<Digest>();
        let j_block = (max_tile_digests / k.max(1))
            .clamp(2, 16)
            .min(j_chunk)
            .max(1);

        let ntt_ns = AtomicU64::new(0);
        let h1_ns = AtomicU64::new(0);
        let mut wall_h1_ms = 0.0f64;

        // SAFETY: every `(q, j)` in `0..k x 0..half_cosets` is written exactly once.
        let (tree, upper_ms) = unsafe {
            MerkleTree::<H>::from_height1_uninit(
                tree_index,
                params_id,
                log_n,
                reuse_nodes,
                |height1| {
                    let t_wall = Instant::now();
                    let ptr = DisjointUninitDigests(height1.as_mut_ptr());
                    (0..num_chunks).into_par_iter().for_each_init(
                        || {
                            (
                                vec![E::ZERO; coset_elems],
                                vec![E::ZERO; coset_elems],
                                vec![[0u8; 32]; k * j_block],
                                LeafBatchBuf::new_k::<E>(tree_index, params_id, width),
                                InternalBatchBuf::new(tree_index, 1, params_id),
                            )
                        },
                        |(buf_even, buf_odd, local_h1, leaf_batch, node_batch), chunk_id| {
                            let j_start = chunk_id * j_chunk;
                            let j_end = (j_start + j_chunk).min(half_cosets);
                            let mut local_ntt = 0u64;
                            let mut local_h1_ns = 0u64;

                            let mut j0 = j_start;
                            while j0 < j_end {
                                let cur_blk = (j_end - j0).min(j_block);
                                for j_local in 0..cur_blk {
                                    let j = j0 + j_local;
                                    let t0 = Instant::now();
                                    coset_scale_cols_k(
                                        message,
                                        buf_even,
                                        k,
                                        width,
                                        omega_n,
                                        2 * j,
                                        false,
                                    );
                                    dif_ntt_cols_k(buf_even, k, width, &twiddles, false);
                                    coset_scale_cols_k(
                                        message,
                                        buf_odd,
                                        k,
                                        width,
                                        omega_n,
                                        2 * j + 1,
                                        false,
                                    );
                                    dif_ntt_cols_k(buf_odd, k, width, &twiddles, false);
                                    local_ntt += t0.elapsed().as_nanos() as u64;

                                    let t1 = Instant::now();
                                    let mut qs = [0usize; MERKLE_BATCH];
                                    let mut pair_idxs = [0usize; MERKLE_BATCH];
                                    let mut ev_addrs = [0usize; MERKLE_BATCH];
                                    let mut od_addrs = [0usize; MERKLE_BATCH];
                                    let mut ev_cols: [&[E]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
                                    let mut od_cols: [&[E]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
                                    let mut hl = [[0u8; 32]; MERKLE_BATCH];
                                    let mut hr = [[0u8; 32]; MERKLE_BATCH];
                                    let mut hp = [[0u8; 32]; MERKLE_BATCH];
                                    let mut idx_base = 0usize;
                                    while idx_base < k {
                                        let cnt = (k - idx_base).min(MERKLE_BATCH);
                                        for m in 0..cnt {
                                            let idx = idx_base + m;
                                            let q = bit_rev(idx, log_k);
                                            let pair_idx = q * half_cosets + j;
                                            let off = idx * width;
                                            qs[m] = q;
                                            pair_idxs[m] = pair_idx;
                                            ev_addrs[m] = 2 * pair_idx;
                                            od_addrs[m] = 2 * pair_idx + 1;
                                            ev_cols[m] = &buf_even[off..off + width];
                                            od_cols[m] = &buf_odd[off..off + width];
                                        }
                                        leaf_batch.hash_k_batch::<H, E>(
                                            &ev_addrs[..cnt],
                                            &ev_cols[..cnt],
                                            &mut hl[..cnt],
                                        );
                                        leaf_batch.hash_k_batch::<H, E>(
                                            &od_addrs[..cnt],
                                            &od_cols[..cnt],
                                            &mut hr[..cnt],
                                        );
                                        node_batch.hash_pairs::<H>(
                                            &pair_idxs[..cnt],
                                            &hl[..cnt],
                                            &hr[..cnt],
                                            &mut hp[..cnt],
                                        );
                                        for m in 0..cnt {
                                            local_h1[qs[m] * cur_blk + j_local] = hp[m];
                                        }
                                        idx_base += cnt;
                                    }
                                    local_h1_ns += t1.elapsed().as_nanos() as u64;
                                }

                                let t_flush = Instant::now();
                                for q in 0..k {
                                    let dst_idx = q * half_cosets + j0;
                                    let src = &local_h1[q * cur_blk..(q + 1) * cur_blk];
                                    ptr.copy_slice_at(dst_idx, src);
                                }
                                local_h1_ns += t_flush.elapsed().as_nanos() as u64;
                                j0 += cur_blk;
                            }
                            ntt_ns.fetch_add(local_ntt, Ordering::Relaxed);
                            h1_ns.fetch_add(local_h1_ns, Ordering::Relaxed);
                        },
                    );
                    wall_h1_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
                },
            )
        };

        let ntt_total = ntt_ns.load(Ordering::Relaxed) as f64;
        let h1_total = h1_ns.load(Ordering::Relaxed) as f64;
        let denom = ntt_total + h1_total;
        let (ntt_ms, h1_ms) = if denom > 0.0 {
            (
                wall_h1_ms * (ntt_total / denom),
                wall_h1_ms * (h1_total / denom),
            )
        } else {
            (wall_h1_ms, 0.0)
        };
        return (tree, ntt_ms, h1_ms + upper_ms);
    }

    // Regime B: shared L3-resident pair buffers with inner parallel NTT and 16-row SIMD Merkle batches.
    let mut ntt_ms = 0.0f64;
    let mut h1_ms = 0.0f64;
    let mut buf_even = vec![E::ZERO; coset_elems];
    let mut buf_odd = vec![E::ZERO; coset_elems];
    let q_batch = k.min(MERKLE_BATCH);

    // SAFETY: every `(q, j)` in `0..k x 0..half_cosets` is initialized once.
    let (tree, upper_ms) = unsafe {
        MerkleTree::<H>::from_height1_uninit(tree_index, params_id, log_n, reuse_nodes, |height1| {
            #[cfg(not(feature = "parallel"))]
            let mut seq_state = (
                LeafBatchBuf::new_k::<E>(tree_index, params_id, width),
                InternalBatchBuf::new(tree_index, 1, params_id),
            );

            for j in 0..half_cosets {
                let t0 = Instant::now();
                coset_scale_cols_k(message, &mut buf_even, k, width, omega_n, 2 * j, true);
                dif_ntt_cols_k(&mut buf_even, k, width, &twiddles, true);
                coset_scale_cols_k(message, &mut buf_odd, k, width, omega_n, 2 * j + 1, true);
                dif_ntt_cols_k(&mut buf_odd, k, width, &twiddles, true);
                ntt_ms += t0.elapsed().as_secs_f64() * 1000.0;

                let t1 = Instant::now();
                let hash_rows_batch = |(leaf_batch, node_batch): &mut (
                    LeafBatchBuf,
                    InternalBatchBuf,
                ),
                                       (chunk_idx, rows_slice): (
                    usize,
                    &mut [MaybeUninit<Digest>],
                )| {
                    let q_base = chunk_idx * q_batch;
                    let mut pair_idxs = [0usize; MERKLE_BATCH];
                    let mut ev_addrs = [0usize; MERKLE_BATCH];
                    let mut od_addrs = [0usize; MERKLE_BATCH];
                    let mut ev_cols: [&[E]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
                    let mut od_cols: [&[E]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
                    for m in 0..q_batch {
                        let q = q_base + m;
                        let idx = bit_rev(q, log_k);
                        let off = idx * width;
                        let pair_idx = q * half_cosets + j;
                        pair_idxs[m] = pair_idx;
                        ev_addrs[m] = 2 * pair_idx;
                        od_addrs[m] = 2 * pair_idx + 1;
                        ev_cols[m] = &buf_even[off..off + width];
                        od_cols[m] = &buf_odd[off..off + width];
                    }
                    let mut hl = [[0u8; 32]; MERKLE_BATCH];
                    let mut hr = [[0u8; 32]; MERKLE_BATCH];
                    let mut hp = [[0u8; 32]; MERKLE_BATCH];
                    leaf_batch.hash_k_batch::<H, E>(
                        &ev_addrs[..q_batch],
                        &ev_cols[..q_batch],
                        &mut hl[..q_batch],
                    );
                    leaf_batch.hash_k_batch::<H, E>(
                        &od_addrs[..q_batch],
                        &od_cols[..q_batch],
                        &mut hr[..q_batch],
                    );
                    node_batch.hash_pairs::<H>(
                        &pair_idxs[..q_batch],
                        &hl[..q_batch],
                        &hr[..q_batch],
                        &mut hp[..q_batch],
                    );
                    for m in 0..q_batch {
                        rows_slice[m * half_cosets + j].write(hp[m]);
                    }
                };
                #[cfg(feature = "parallel")]
                height1
                    .par_chunks_exact_mut(q_batch * half_cosets)
                    .enumerate()
                    .for_each_init(
                        || {
                            (
                                LeafBatchBuf::new_k::<E>(tree_index, params_id, width),
                                InternalBatchBuf::new(tree_index, 1, params_id),
                            )
                        },
                        hash_rows_batch,
                    );
                #[cfg(not(feature = "parallel"))]
                for item in height1.chunks_exact_mut(q_batch * half_cosets).enumerate() {
                    hash_rows_batch(&mut seq_state, item);
                }
                h1_ms += t1.elapsed().as_secs_f64() * 1000.0;
            }
        })
    };

    (tree, ntt_ms, h1_ms + upper_ms)
}

/// Evaluate a small subset of RS table columns `col_indices` directly from the folded message
/// `message` (length `k * B`) without materializing the full `n * B` RS table.
pub fn eval_columns_k<E: ExtensionField<Goldilocks>>(
    message: &[E],
    b: usize,
    r: usize,
    col_indices: &[usize],
) -> Vec<Vec<E>> {
    if col_indices.is_empty() {
        return Vec::new();
    }
    let width = 1usize << b;
    assert_eq!(message.len() % width, 0);
    let k = message.len() >> b;
    assert!(k.is_power_of_two());
    let n = k.checked_shl(r as u32).expect("domain size overflow");
    let log_n = n.trailing_zeros();
    let omega_n = two_adic_root_of_unity(log_n).expect("log_n <= 32");

    let eval_chunk_horner = |slice: &[E], x: Goldilocks, out: &mut [E]| {
        debug_assert_eq!(out.len(), width);
        let len_k = slice.len() / width;
        if len_k == 0 {
            out.fill(E::ZERO);
            return;
        }
        if let (Some((slice_f, dim)), Some((out_f, _))) =
            (try_as_base_slice(slice), try_as_base_slice_mut(out))
        {
            let wf = width * dim;
            if len_k < 4 {
                out_f.fill(Goldilocks::ZERO);
                for j in (0..len_k).rev() {
                    horner_mul_add_row_f(out_f, &slice_f[j * wf..(j + 1) * wf], x);
                }
                return;
            }
            let x2 = x.square();
            let x4 = x2.square();
            let rem = len_k & 3;
            let mut a0 = vec![Goldilocks::ZERO; wf];
            let mut a1 = vec![Goldilocks::ZERO; wf];
            let mut a2 = vec![Goldilocks::ZERO; wf];
            let mut a3 = vec![Goldilocks::ZERO; wf];
            let mut j = len_k - rem;
            while j > 0 {
                j -= 4;
                horner_mul_add_row_f(&mut a0, &slice_f[j * wf..(j + 1) * wf], x4);
                horner_mul_add_row_f(&mut a1, &slice_f[(j + 1) * wf..(j + 2) * wf], x4);
                horner_mul_add_row_f(&mut a2, &slice_f[(j + 2) * wf..(j + 3) * wf], x4);
                horner_mul_add_row_f(&mut a3, &slice_f[(j + 3) * wf..(j + 4) * wf], x4);
            }
            for a in 0..wf {
                out_f[a] = (a0[a] + a1[a] * x) + (a2[a] + a3[a] * x) * x2;
            }
            if rem > 0 {
                let mut high = vec![Goldilocks::ZERO; wf];
                for rj in (len_k - rem..len_k).rev() {
                    horner_mul_add_row_f(&mut high, &slice_f[rj * wf..(rj + 1) * wf], x);
                }
                let scale = x.exp_u64((len_k - rem) as u64);
                for a in 0..wf {
                    out_f[a] += high[a] * scale;
                }
            }
            return;
        }

        // Generic fallback for any custom `ExtensionField<Goldilocks>`.
        if len_k < 4 {
            out.fill(E::ZERO);
            for j in (0..len_k).rev() {
                let row = &slice[j * width..(j + 1) * width];
                for a in 0..width {
                    out[a] = out[a] * x + row[a];
                }
            }
            return;
        }
        let x2 = x.square();
        let x4 = x2.square();
        let rem = len_k & 3;
        let mut a0 = vec![E::ZERO; width];
        let mut a1 = vec![E::ZERO; width];
        let mut a2 = vec![E::ZERO; width];
        let mut a3 = vec![E::ZERO; width];
        let mut j = len_k - rem;
        while j > 0 {
            j -= 4;
            let r0 = &slice[j * width..(j + 1) * width];
            let r1 = &slice[(j + 1) * width..(j + 2) * width];
            let r2 = &slice[(j + 2) * width..(j + 3) * width];
            let r3 = &slice[(j + 3) * width..(j + 4) * width];
            for a in 0..width {
                a0[a] = a0[a] * x4 + r0[a];
                a1[a] = a1[a] * x4 + r1[a];
                a2[a] = a2[a] * x4 + r2[a];
                a3[a] = a3[a] * x4 + r3[a];
            }
        }
        for a in 0..width {
            out[a] = (a0[a] + a1[a] * x) + (a2[a] + a3[a] * x) * x2;
        }
        if rem > 0 {
            let mut high = vec![E::ZERO; width];
            for rj in (len_k - rem..len_k).rev() {
                let row = &slice[rj * width..(rj + 1) * width];
                for a in 0..width {
                    high[a] = high[a] * x + row[a];
                }
            }
            let scale = x.exp_u64((len_k - rem) as u64);
            for a in 0..width {
                out[a] += high[a] * scale;
            }
        }
    };

    let xs: Vec<Goldilocks> = col_indices
        .iter()
        .map(|&c| {
            debug_assert!(c < n);
            omega_n.exp_u64(c as u64)
        })
        .collect();

    #[cfg(feature = "parallel")]
    if k <= 4096 {
        xs.par_iter()
            .map(|&x| {
                let mut col = vec![E::ZERO; width];
                eval_chunk_horner(message, x, &mut col);
                col
            })
            .collect()
    } else {
        let chunk_k = 4096usize;
        let num_cols = xs.len();
        let num_chunks = k / chunk_k;
        debug_assert_eq!(k % chunk_k, 0);

        let partials: Vec<Vec<E>> = message
            .par_chunks_exact(chunk_k * width)
            .map(|chunk_slice| {
                let mut flat = vec![E::ZERO; num_cols * width];
                for (m_idx, &x) in xs.iter().enumerate() {
                    eval_chunk_horner(
                        chunk_slice,
                        x,
                        &mut flat[m_idx * width..(m_idx + 1) * width],
                    );
                }
                flat
            })
            .collect();

        (0..num_cols)
            .into_par_iter()
            .map(|m_idx| {
                let step_x = xs[m_idx].exp_u64(chunk_k as u64);
                let mut col = vec![E::ZERO; width];
                for c_idx in (0..num_chunks).rev() {
                    let part = &partials[c_idx][m_idx * width..(m_idx + 1) * width];
                    for a in 0..width {
                        col[a] = col[a] * step_x + part[a];
                    }
                }
                col
            })
            .collect()
    }

    #[cfg(not(feature = "parallel"))]
    {
        xs.iter()
            .map(|&x| {
                let mut col = vec![E::ZERO; width];
                eval_chunk_horner(message, x, &mut col);
                col
            })
            .collect()
    }
}

/// Evaluate polynomial with coefficients `coeffs` at base-field point `x` via Horner's method.
#[inline]
pub fn horner_f(coeffs: &[Goldilocks], x: Goldilocks) -> Goldilocks {
    let mut acc = Goldilocks::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Evaluate E-coefficient polynomial at base-field point `x` via SIMD-vectorized (`E::ExtensionPacking`)
/// or 4-way unrolled Horner's method.
#[inline]
pub fn horner_k_at_base<E: ExtensionField<Goldilocks>>(coeffs: &[E], x: Goldilocks) -> E {
    let n = coeffs.len();
    let w = P::WIDTH;
    if w > 1 && n >= 2 * w {
        let rem = n % w;
        let x_w = P::from(x.exp_u64(w as u64));
        let mut acc_p = E::ExtensionPacking::ZERO;
        let mut i = n - rem;
        while i > 0 {
            i -= w;
            acc_p = acc_p * x_w + E::ExtensionPacking::from_ext_slice(&coeffs[i..i + w]);
        }
        let mut lanes = [E::ZERO; 16];
        debug_assert!(w <= lanes.len());
        acc_p.to_ext_slice(&mut lanes[..w]);
        let mut low = lanes[w - 1];
        for l in (0..w - 1).rev() {
            low = low * x + lanes[l];
        }
        if rem > 0 {
            let mut high = E::ZERO;
            for &c in coeffs[n - rem..].iter().rev() {
                high = high * x + c;
            }
            low += high * x.exp_u64((n - rem) as u64);
        }
        return low;
    }
    if n < 8 {
        let mut acc = E::ZERO;
        for &c in coeffs.iter().rev() {
            acc = acc * x + c;
        }
        return acc;
    }
    let x2 = x.square();
    let x4 = x2.square();
    let rem = n & 3;
    let mut a0 = E::ZERO;
    let mut a1 = E::ZERO;
    let mut a2 = E::ZERO;
    let mut a3 = E::ZERO;
    let mut i = n - rem;
    while i > 0 {
        i -= 4;
        a0 = a0 * x4 + coeffs[i];
        a1 = a1 * x4 + coeffs[i + 1];
        a2 = a2 * x4 + coeffs[i + 2];
        a3 = a3 * x4 + coeffs[i + 3];
    }
    let mut low = (a0 + a1 * x) + (a2 + a3 * x) * x2;
    if rem > 0 {
        let mut high = E::ZERO;
        for &c in coeffs[n - rem..].iter().rev() {
            high = high * x + c;
        }
        low += high * x.exp_u64((n - rem) as u64);
    }
    low
}

/// Evaluate the same E-coefficient polynomial at multiple base-field points `xs` simultaneously
/// using cross-point SIMD (`P::WIDTH` points per 4-way unrolled Horner pass, zero AOS deinterleave).
pub fn horner_k_at_base_batch<E: ExtensionField<Goldilocks>>(
    coeffs: &[E],
    xs: &[Goldilocks],
    out: &mut [E],
) {
    assert_eq!(xs.len(), out.len());
    if xs.is_empty() {
        return;
    }
    let n = coeffs.len();
    if n == 0 {
        out.fill(E::ZERO);
        return;
    }
    let w = P::WIDTH;
    if w <= 1 || xs.len() <= 1 || n < 4 {
        for (&x, dst) in xs.iter().zip(out.iter_mut()) {
            *dst = horner_k_at_base(coeffs, x);
        }
        return;
    }

    let rem = n & 3;
    let mut lanes = [E::ZERO; 16];
    debug_assert!(w <= lanes.len());

    for (x_chunk, out_chunk) in xs.chunks(w).zip(out.chunks_mut(w)) {
        let cnt = x_chunk.len();
        if cnt == 1 {
            out_chunk[0] = horner_k_at_base(coeffs, x_chunk[0]);
            continue;
        }
        let x_p = P::from_fn(|l| x_chunk[l.min(cnt - 1)]);
        let x2_p = x_p * x_p;
        let x4_p = x2_p * x2_p;

        let mut a0 = E::ExtensionPacking::ZERO;
        let mut a1 = E::ExtensionPacking::ZERO;
        let mut a2 = E::ExtensionPacking::ZERO;
        let mut a3 = E::ExtensionPacking::ZERO;

        let mut i = n;
        while i > rem {
            i -= 4;
            a0 = a0 * x4_p + E::ExtensionPacking::from(coeffs[i]);
            a1 = a1 * x4_p + E::ExtensionPacking::from(coeffs[i + 1]);
            a2 = a2 * x4_p + E::ExtensionPacking::from(coeffs[i + 2]);
            a3 = a3 * x4_p + E::ExtensionPacking::from(coeffs[i + 3]);
        }

        let mut res = (a0 + a1 * x_p) + (a2 + a3 * x_p) * x2_p;
        for &c in coeffs[..rem].iter().rev() {
            res = res * x_p + E::ExtensionPacking::from(c);
        }
        res.to_ext_slice(&mut lanes[..w]);
        out_chunk.copy_from_slice(&lanes[..cnt]);
    }
}

/// Naive O(n * k * B) Horner reference encoder over `Goldilocks` for correctness tests.
pub fn encode_table_f_naive(message: &[Goldilocks], b: usize, r: usize) -> Vec<Goldilocks> {
    let big_b = 1usize << b;
    let k = message.len() >> b;
    let n = k << r;
    let omega_n = two_adic_root_of_unity(n.trailing_zeros()).unwrap();
    let mut out = Vec::with_capacity(n * big_b);
    let mut x = Goldilocks::ONE;
    for _c in 0..n {
        for a in 0..big_b {
            let mut acc = Goldilocks::ZERO;
            for j in (0..k).rev() {
                acc = acc * x + message[a + j * big_b];
            }
            out.push(acc);
        }
        x *= omega_n;
    }
    out
}

/// Naive O(n * k * B) Horner reference encoder over `E` for correctness tests.
pub fn encode_table_k_naive<E: ExtensionField<Goldilocks>>(
    message: &[E],
    b: usize,
    r: usize,
) -> Vec<E> {
    let big_b = 1usize << b;
    let k = message.len() >> b;
    let n = k << r;
    let omega_n = two_adic_root_of_unity(n.trailing_zeros()).unwrap();
    let mut out = Vec::with_capacity(n * big_b);
    let mut x = Goldilocks::ONE;
    for _c in 0..n {
        for a in 0..big_b {
            let mut acc = E::ZERO;
            for j in (0..k).rev() {
                acc = acc * x + message[a + j * big_b];
            }
            out.push(acc);
        }
        x *= omega_n;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::field::{K2, K3};
    use crate::hash::Blake3Backend;
    use crate::merkle::compute_sibling_positions;

    #[test]
    fn coset_ntt_matches_naive_f_k2_and_k3() {
        let cases = [
            (6usize, 2usize, 1usize),
            (7, 3, 2),
            (8, 4, 3),
            (9, 2, 5),
            (10, 4, 1),
            (11, 5, 2),
            (9, 6, 1),
        ];
        for &(d, b, r) in &cases {
            let len = 1usize << d;
            let msg_f: Vec<Goldilocks> = (0..len)
                .map(|i| Goldilocks::new((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x11))
                .collect();
            let naive_f = encode_table_f_naive(&msg_f, b, r);
            assert_eq!(encode_table_f(&msg_f, b, r), naive_f);

            let msg_k2: Vec<K2> = (0..len)
                .map(|i| {
                    K2::new([
                        Goldilocks::new(i as u64 * 13 + 1),
                        Goldilocks::new(i as u64 * 29 + 5),
                    ])
                })
                .collect();
            let naive_k2 = encode_table_k_naive(&msg_k2, b, r);
            assert_eq!(encode_table_k(&msg_k2, b, r), naive_k2);

            let msg_k3: Vec<K3> = (0..len)
                .map(|i| {
                    K3::new([
                        Goldilocks::new(i as u64 * 13 + 1),
                        Goldilocks::new(i as u64 * 29 + 5),
                        Goldilocks::new(i as u64 * 47 + 11),
                    ])
                })
                .collect();
            let naive_k3 = encode_table_k_naive(&msg_k3, b, r);
            assert_eq!(encode_table_k(&msg_k3, b, r), naive_k3);
        }
    }

    #[test]
    fn coset_ntt_multibatch_matches_naive() {
        let (d, b, r) = (9usize, 2usize, 5usize);
        let len = 1usize << d;
        let msg_f: Vec<Goldilocks> = (0..len)
            .map(|i| Goldilocks::new(i as u64 * 7 + 3))
            .collect();
        let msg_k3: Vec<K3> = (0..len)
            .map(|i| {
                K3::new([
                    Goldilocks::new(i as u64 + 1),
                    Goldilocks::new(i as u64 * 3 + 2),
                    Goldilocks::new(i as u64 * 5 + 4),
                ])
            })
            .collect();

        let expected_f = encode_table_f_naive(&msg_f, b, r);
        let expected_k3 = encode_table_k_naive(&msg_k3, b, r);

        let cap = 3 * len;
        let run = || {
            assert_eq!(
                encode_table_f_with_scratch_cap(&msg_f, b, r, cap),
                expected_f
            );
            assert_eq!(
                encode_table_k_with_scratch_cap(&msg_k3, b, r, cap),
                expected_k3
            );
        };
        #[cfg(feature = "parallel")]
        {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            pool.install(run);
        }
        #[cfg(not(feature = "parallel"))]
        run();
    }

    #[test]
    fn streaming_fused_merkle_and_eval_columns_match_dense() {
        let params_id = [3, 1, 4, 1, 5, 9, 2, 6];
        for &(d, b, r) in &[(9usize, 3usize, 7usize), (10, 4, 2), (10, 3, 0), (15, 2, 1)] {
            let len = 1usize << d;
            let width = 1usize << b;
            let n = (len >> b) << r;
            let msg: Vec<K3> = (0..len)
                .map(|i| {
                    K3::new([
                        Goldilocks::new((i as u64).wrapping_mul(17) + 1),
                        Goldilocks::new((i as u64).wrapping_mul(31) + 5),
                        Goldilocks::new((i as u64).wrapping_mul(53) + 9),
                    ])
                })
                .collect();

            let dense_table = encode_table_k(&msg, b, r);
            let dense_tree =
                MerkleTree::<Blake3Backend>::build_k(2, params_id, &dense_table, width);

            let (fused_tree, _, _) =
                encode_and_build_merkle_k::<Blake3Backend, K3>(2, params_id, &msg, b, r, None);
            assert_eq!(fused_tree.root(), dense_tree.root());

            let reused_buf = fused_tree.into_nodes();
            let (fused_tree2, _, _) = encode_and_build_merkle_k::<Blake3Backend, K3>(
                2,
                params_id,
                &msg,
                b,
                r,
                Some(reused_buf),
            );
            assert_eq!(fused_tree2.root(), dense_tree.root());

            let mut queried = vec![0, 1, 5, 17, n / 2, n - 1];
            queried.sort_unstable();
            queried.dedup();
            let positions = compute_sibling_positions(fused_tree2.log_n, &queried);
            let mut needed = queried.clone();
            for &(h, addr) in &positions {
                if h == 0 {
                    needed.push(addr);
                }
            }
            needed.sort_unstable();
            needed.dedup();
            let eval_cols = eval_columns_k(&msg, b, r, &needed);
            for (&c, col) in needed.iter().zip(eval_cols.iter()) {
                assert_eq!(col.as_slice(), &dense_table[c * width..(c + 1) * width]);
            }
            let sibs_ondemand = fused_tree2.open_siblings_k_from_positions(&positions, |addr| {
                let p = needed.binary_search(&addr).unwrap();
                eval_cols[p].as_slice()
            });
            let sibs_dense = dense_tree.open_siblings_k(&dense_table, width, &queried);
            assert_eq!(sibs_ondemand, sibs_dense);
        }
    }

    #[test]
    fn horner_4way_matches_scalar_all_lengths() {
        let x = Goldilocks::new(0x1234_5678_9abc_def1);
        for len in [0usize, 1, 2, 3, 4, 7, 8, 9, 13, 16, 127, 128, 256] {
            let coeffs: Vec<K3> = (0..len)
                .map(|i| {
                    K3::new([
                        Goldilocks::new(i as u64 * 19 + 3),
                        Goldilocks::new(i as u64 * 37 + 7),
                        Goldilocks::new(i as u64 * 61 + 11),
                    ])
                })
                .collect();
            let mut expected = K3::ZERO;
            for &c in coeffs.iter().rev() {
                expected = expected * x + c;
            }
            assert_eq!(horner_k_at_base(&coeffs, x), expected);
        }
    }

    #[test]
    fn horner_batch_matches_scalar_all_lengths_and_counts() {
        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 13, 128, 256] {
            let coeffs: Vec<K3> = (0..len)
                .map(|i| {
                    K3::new([
                        Goldilocks::new(i as u64 * 19 + 3),
                        Goldilocks::new(i as u64 * 37 + 7),
                        Goldilocks::new(i as u64 * 61 + 11),
                    ])
                })
                .collect();
            for cnt in [0usize, 1, 2, 7, 8, 9, 17] {
                let xs: Vec<Goldilocks> = (0..cnt)
                    .map(|j| Goldilocks::new((j as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
                    .collect();
                let mut got = vec![K3::ZERO; cnt];
                horner_k_at_base_batch(&coeffs, &xs, &mut got);
                for (j, &x) in xs.iter().enumerate() {
                    assert_eq!(
                        got[j],
                        horner_k_at_base(&coeffs, x),
                        "len={len} cnt={cnt} j={j}"
                    );
                }
            }
        }
    }
}

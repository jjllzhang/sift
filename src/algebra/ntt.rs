use crate::algebra::field::{ExtField, F};
use crate::hash::{Digest, HashBackend};
use crate::merkle::{
    MerkleTree, hash_internal_in_buf, hash_leaf_k_in_buf, init_internal_buf, init_leaf_k_buf,
};
use crate::utils::current_num_threads;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::mem::MaybeUninit;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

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
    pub stage_twiddles: Vec<Vec<F>>,
}

impl NttTwiddles {
    pub fn new(k: usize) -> Self {
        assert!(k.is_power_of_two());
        let log_k = k.trailing_zeros();
        let mut stage_twiddles = Vec::with_capacity(log_k as usize);
        for s in 0..log_k {
            let half = 1usize << s;
            let step_omega = F::two_adic_root_of_unity(s + 1).expect("log_k <= 32");
            let mut tw = Vec::with_capacity(half);
            let mut cur = F::ONE;
            for _ in 0..half {
                tw.push(cur);
                cur *= step_omega;
            }
            stage_twiddles.push(tw);
        }
        Self { k, stage_twiddles }
    }
}

/// In-place forward radix-2 DIT NTT over base field F.
pub fn ntt_f_in_place(buf: &mut [F], twiddles: &NttTwiddles) {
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

/// In-place forward radix-2 DIT NTT over extension field E using base-field twiddles.
pub fn ntt_k_in_place<E: ExtField>(buf: &mut [E], twiddles: &NttTwiddles) {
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
                let v = hi[j].mul_base(tw[j]);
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
// Column-major `[k][B]` Radix-4 / Radix-2 DIF NTT over base field F
// ---------------------------------------------------------------------------

#[inline]
fn radix2_stage_f_fixed<const B: usize>(chunk: &mut [F], half: usize, tw: &[F], parallel: bool) {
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
                        for a in 0..B {
                            let u = lo_t[off + a];
                            let v = hi_t[off + a];
                            lo_t[off + a] = u + v;
                            hi_t[off + a] = u - v;
                        }
                    } else {
                        let w = tw[j];
                        for a in 0..B {
                            let u = lo_t[off + a];
                            let v = hi_t[off + a];
                            lo_t[off + a] = u + v;
                            hi_t[off + a] = (u - v) * w;
                        }
                    }
                }
            });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    for a in 0..B {
        let u = lo[a];
        let v = hi[a];
        lo[a] = u + v;
        hi[a] = u - v;
    }
    for (j, &w) in tw.iter().enumerate().take(half).skip(1) {
        let off = j * B;
        for a in 0..B {
            let u = lo[off + a];
            let v = hi[off + a];
            lo[off + a] = u + v;
            hi[off + a] = (u - v) * w;
        }
    }
}

#[inline]
fn radix4_stage_f_fixed<const B: usize>(
    chunk: &mut [F],
    quarter: usize,
    tw_hi: &[F],
    tw_lo: &[F],
    w4: F,
    parallel: bool,
) {
    let stride = quarter * B;
    let (ab, cd) = chunk.split_at_mut(2 * stride);
    let (q0, q1) = ab.split_at_mut(stride);
    let (q2, q3) = cd.split_at_mut(stride);

    if quarter == 1 {
        for a in 0..B {
            let x0 = q0[a];
            let x1 = q1[a];
            let x2 = q2[a];
            let x3 = q3[a];
            let t0 = x0 + x2;
            let t1 = x1 + x3;
            let d02 = x0 - x2;
            let d13 = (x1 - x3) * w4;
            q0[a] = t0 + t1;
            q1[a] = t0 - t1;
            q2[a] = d02 + d13;
            q3[a] = d02 - d13;
        }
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
                        for a in 0..B {
                            let x0 = s0[off + a];
                            let x1 = s1[off + a];
                            let x2 = s2[off + a];
                            let x3 = s3[off + a];
                            let t0 = x0 + x2;
                            let t1 = x1 + x3;
                            let d02 = x0 - x2;
                            let d13 = (x1 - x3) * w4;
                            s0[off + a] = t0 + t1;
                            s1[off + a] = t0 - t1;
                            s2[off + a] = d02 + d13;
                            s3[off + a] = d02 - d13;
                        }
                    } else {
                        let w1 = tw_hi[j];
                        let w2 = tw_lo[j];
                        let w3 = w1 * w2;
                        for a in 0..B {
                            let x0 = s0[off + a];
                            let x1 = s1[off + a];
                            let x2 = s2[off + a];
                            let x3 = s3[off + a];
                            let t0 = x0 + x2;
                            let t1 = x1 + x3;
                            let d02 = x0 - x2;
                            let d13 = (x1 - x3) * w4;
                            s0[off + a] = t0 + t1;
                            s1[off + a] = (t0 - t1) * w2;
                            s2[off + a] = (d02 + d13) * w1;
                            s3[off + a] = (d02 - d13) * w3;
                        }
                    }
                }
            });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    for a in 0..B {
        let x0 = q0[a];
        let x1 = q1[a];
        let x2 = q2[a];
        let x3 = q3[a];
        let t0 = x0 + x2;
        let t1 = x1 + x3;
        let d02 = x0 - x2;
        let d13 = (x1 - x3) * w4;
        q0[a] = t0 + t1;
        q1[a] = t0 - t1;
        q2[a] = d02 + d13;
        q3[a] = d02 - d13;
    }
    for j in 1..quarter {
        let w1 = tw_hi[j];
        let w2 = tw_lo[j];
        let w3 = w1 * w2;
        let off = j * B;
        for a in 0..B {
            let x0 = q0[off + a];
            let x1 = q1[off + a];
            let x2 = q2[off + a];
            let x3 = q3[off + a];
            let t0 = x0 + x2;
            let t1 = x1 + x3;
            let d02 = x0 - x2;
            let d13 = (x1 - x3) * w4;
            q0[off + a] = t0 + t1;
            q1[off + a] = (t0 - t1) * w2;
            q2[off + a] = (d02 + d13) * w1;
            q3[off + a] = (d02 - d13) * w3;
        }
    }
}

fn dif_ntt_cols_f_seq_fixed<const B: usize>(buf: &mut [F], k: usize, twiddles: &NttTwiddles) {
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
    buf: &mut [F],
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
                // Switch to L1/L2-local per-chunk sequential finish with a single Rayon barrier!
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
    buf: &mut [F],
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
        let run_chunk = |chunk: &mut [F]| {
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
fn dif_ntt_cols_f(
    buf: &mut [F],
    k: usize,
    width: usize,
    twiddles: &NttTwiddles,
    parallel_inner: bool,
) {
    match width {
        1 => dif_ntt_cols_f_fixed::<1>(buf, k, twiddles, parallel_inner),
        2 => dif_ntt_cols_f_fixed::<2>(buf, k, twiddles, parallel_inner),
        4 => dif_ntt_cols_f_fixed::<4>(buf, k, twiddles, parallel_inner),
        8 => dif_ntt_cols_f_fixed::<8>(buf, k, twiddles, parallel_inner),
        16 => dif_ntt_cols_f_fixed::<16>(buf, k, twiddles, parallel_inner),
        32 => dif_ntt_cols_f_fixed::<32>(buf, k, twiddles, parallel_inner),
        _ => dif_ntt_cols_f_dyn(buf, k, width, twiddles, parallel_inner),
    }
}

// ---------------------------------------------------------------------------
// Column-major `[k][B]` Radix-4 / Radix-2 DIF NTT over extension field E
// ---------------------------------------------------------------------------

#[inline]
fn radix2_stage_k_fixed<E: ExtField, const B: usize>(
    chunk: &mut [E],
    half: usize,
    tw: &[F],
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
                        for a in 0..B {
                            let u = lo_t[off + a];
                            let v = hi_t[off + a];
                            lo_t[off + a] = u + v;
                            hi_t[off + a] = u - v;
                        }
                    } else {
                        let w = tw[j];
                        for a in 0..B {
                            let u = lo_t[off + a];
                            let v = hi_t[off + a];
                            lo_t[off + a] = u + v;
                            hi_t[off + a] = (u - v).mul_base(w);
                        }
                    }
                }
            });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    for a in 0..B {
        let u = lo[a];
        let v = hi[a];
        lo[a] = u + v;
        hi[a] = u - v;
    }
    for (j, &w) in tw.iter().enumerate().take(half).skip(1) {
        let off = j * B;
        for a in 0..B {
            let u = lo[off + a];
            let v = hi[off + a];
            lo[off + a] = u + v;
            hi[off + a] = (u - v).mul_base(w);
        }
    }
}

#[inline]
fn radix4_stage_k_fixed<E: ExtField, const B: usize>(
    chunk: &mut [E],
    quarter: usize,
    tw_hi: &[F],
    tw_lo: &[F],
    w4: F,
    parallel: bool,
) {
    let stride = quarter * B;
    let (ab, cd) = chunk.split_at_mut(2 * stride);
    let (q0, q1) = ab.split_at_mut(stride);
    let (q2, q3) = cd.split_at_mut(stride);

    if quarter == 1 {
        for a in 0..B {
            let x0 = q0[a];
            let x1 = q1[a];
            let x2 = q2[a];
            let x3 = q3[a];
            let t0 = x0 + x2;
            let t1 = x1 + x3;
            let d02 = x0 - x2;
            let d13 = (x1 - x3).mul_base(w4);
            q0[a] = t0 + t1;
            q1[a] = t0 - t1;
            q2[a] = d02 + d13;
            q3[a] = d02 - d13;
        }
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
                        for a in 0..B {
                            let x0 = s0[off + a];
                            let x1 = s1[off + a];
                            let x2 = s2[off + a];
                            let x3 = s3[off + a];
                            let t0 = x0 + x2;
                            let t1 = x1 + x3;
                            let d02 = x0 - x2;
                            let d13 = (x1 - x3).mul_base(w4);
                            s0[off + a] = t0 + t1;
                            s1[off + a] = t0 - t1;
                            s2[off + a] = d02 + d13;
                            s3[off + a] = d02 - d13;
                        }
                    } else {
                        let w1 = tw_hi[j];
                        let w2 = tw_lo[j];
                        let w3 = w1 * w2;
                        for a in 0..B {
                            let x0 = s0[off + a];
                            let x1 = s1[off + a];
                            let x2 = s2[off + a];
                            let x3 = s3[off + a];
                            let t0 = x0 + x2;
                            let t1 = x1 + x3;
                            let d02 = x0 - x2;
                            let d13 = (x1 - x3).mul_base(w4);
                            s0[off + a] = t0 + t1;
                            s1[off + a] = (t0 - t1).mul_base(w2);
                            s2[off + a] = (d02 + d13).mul_base(w1);
                            s3[off + a] = (d02 - d13).mul_base(w3);
                        }
                    }
                }
            });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    for a in 0..B {
        let x0 = q0[a];
        let x1 = q1[a];
        let x2 = q2[a];
        let x3 = q3[a];
        let t0 = x0 + x2;
        let t1 = x1 + x3;
        let d02 = x0 - x2;
        let d13 = (x1 - x3).mul_base(w4);
        q0[a] = t0 + t1;
        q1[a] = t0 - t1;
        q2[a] = d02 + d13;
        q3[a] = d02 - d13;
    }
    for j in 1..quarter {
        let w1 = tw_hi[j];
        let w2 = tw_lo[j];
        let w3 = w1 * w2;
        let off = j * B;
        for a in 0..B {
            let x0 = q0[off + a];
            let x1 = q1[off + a];
            let x2 = q2[off + a];
            let x3 = q3[off + a];
            let t0 = x0 + x2;
            let t1 = x1 + x3;
            let d02 = x0 - x2;
            let d13 = (x1 - x3).mul_base(w4);
            q0[off + a] = t0 + t1;
            q1[off + a] = (t0 - t1).mul_base(w2);
            q2[off + a] = (d02 + d13).mul_base(w1);
            q3[off + a] = (d02 - d13).mul_base(w3);
        }
    }
}

fn dif_ntt_cols_k_seq_fixed<E: ExtField, const B: usize>(
    buf: &mut [E],
    k: usize,
    twiddles: &NttTwiddles,
) {
    debug_assert_eq!(buf.len(), k * B);
    if k <= 1 {
        return;
    }
    let log_k = k.trailing_zeros() as usize;
    let mut s = log_k;
    if s & 1 == 1 {
        s -= 1;
        let half = 1usize << s;
        let len = half << 1;
        let tw = &twiddles.stage_twiddles[s];
        for chunk in buf.chunks_exact_mut(len * B) {
            radix2_stage_k_fixed::<E, B>(chunk, half, tw, false);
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
            radix4_stage_k_fixed::<E, B>(chunk, quarter, tw_hi, tw_lo, w4, false);
        }
        s -= 2;
    }
}

fn dif_ntt_cols_k_fixed<E: ExtField, const B: usize>(
    buf: &mut [E],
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
        dif_ntt_cols_k_seq_fixed::<E, B>(buf, k, twiddles);
    }
    #[cfg(feature = "parallel")]
    {
        if !parallel_inner || k < 256 {
            dif_ntt_cols_k_seq_fixed::<E, B>(buf, k, twiddles);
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
                    radix2_stage_k_fixed::<E, B>(chunk, half, tw, false);
                    dif_ntt_cols_k_seq_fixed::<E, B>(&mut chunk[..half * B], half, twiddles);
                    dif_ntt_cols_k_seq_fixed::<E, B>(&mut chunk[half * B..], half, twiddles);
                });
                return;
            }
            for chunk in buf.chunks_exact_mut(len * B) {
                radix2_stage_k_fixed::<E, B>(chunk, half, tw, true);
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
                buf.par_chunks_exact_mut(len * B)
                    .for_each(|chunk| dif_ntt_cols_k_seq_fixed::<E, B>(chunk, len, twiddles));
                return;
            }
            let tw_hi = &twiddles.stage_twiddles[s_hi];
            let tw_lo = &twiddles.stage_twiddles[s_lo];
            if num_chunks >= 8 {
                buf.par_chunks_exact_mut(len * B).for_each(|chunk| {
                    radix4_stage_k_fixed::<E, B>(chunk, quarter, tw_hi, tw_lo, w4, false);
                });
            } else {
                for chunk in buf.chunks_exact_mut(len * B) {
                    radix4_stage_k_fixed::<E, B>(chunk, quarter, tw_hi, tw_lo, w4, true);
                }
            }
            s -= 2;
        }
    }
}

fn dif_ntt_cols_k_dyn<E: ExtField>(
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
                        hi[off + a] = (u - v).mul_base(w);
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
fn dif_ntt_cols_k<E: ExtField>(
    buf: &mut [E],
    k: usize,
    width: usize,
    twiddles: &NttTwiddles,
    parallel_inner: bool,
) {
    match width {
        1 => dif_ntt_cols_k_fixed::<E, 1>(buf, k, twiddles, parallel_inner),
        2 => dif_ntt_cols_k_fixed::<E, 2>(buf, k, twiddles, parallel_inner),
        4 => dif_ntt_cols_k_fixed::<E, 4>(buf, k, twiddles, parallel_inner),
        8 => dif_ntt_cols_k_fixed::<E, 8>(buf, k, twiddles, parallel_inner),
        16 => dif_ntt_cols_k_fixed::<E, 16>(buf, k, twiddles, parallel_inner),
        32 => dif_ntt_cols_k_fixed::<E, 32>(buf, k, twiddles, parallel_inner),
        _ => dif_ntt_cols_k_dyn(buf, k, width, twiddles, parallel_inner),
    }
}

// ---------------------------------------------------------------------------
// Shared-power column-major coset scaling (computes `cur *= step` ONCE per `j`,
// instead of `B` times per `j`!)
// ---------------------------------------------------------------------------

fn coset_scale_cols_f(
    message: &[F],
    dst: &mut [F],
    k: usize,
    width: usize,
    omega_n: F,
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
    let step = omega_n.pow(coset as u64);
    #[cfg(feature = "parallel")]
    if parallel && k >= 1024 {
        let j_tile = (k / 64).clamp(64, 4096);
        dst.par_chunks_mut(j_tile * width)
            .zip(message.par_chunks(j_tile * width))
            .enumerate()
            .for_each(|(t_idx, (d_chunk, m_chunk))| {
                let mut cur = step.pow((t_idx * j_tile) as u64);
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
    let mut cur = F::ONE;
    for (dc, mc) in dst.chunks_exact_mut(width).zip(message.chunks_exact(width)) {
        for a in 0..width {
            dc[a] = mc[a] * cur;
        }
        cur *= step;
    }
}

fn coset_scale_cols_k<E: ExtField>(
    message: &[E],
    dst: &mut [E],
    k: usize,
    width: usize,
    omega_n: F,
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
    let step = omega_n.pow(coset as u64);
    #[cfg(feature = "parallel")]
    if parallel && k >= 1024 {
        let j_tile = (k / 64).clamp(64, 4096);
        dst.par_chunks_mut(j_tile * width)
            .zip(message.par_chunks(j_tile * width))
            .enumerate()
            .for_each(|(t_idx, (d_chunk, m_chunk))| {
                let mut cur = step.pow((t_idx * j_tile) as u64);
                for (dc, mc) in d_chunk
                    .chunks_exact_mut(width)
                    .zip(m_chunk.chunks_exact(width))
                {
                    for a in 0..width {
                        dc[a] = mc[a].mul_base(cur);
                    }
                    cur *= step;
                }
            });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    let mut cur = F::ONE;
    for (dc, mc) in dst.chunks_exact_mut(width).zip(message.chunks_exact(width)) {
        for a in 0..width {
            dc[a] = mc[a].mul_base(cur);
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

/// Column-major coset-NTT encoder over base field F:
/// Produces column-major table U of length `n * B` where leaf `c` occupies `U[c*B .. (c+1)*B]`,
/// and `U[c*B + a] = sum_{j=0}^{k-1} M[a + B*j] * omega_n^{c*j}` (Eq. (1)).
pub fn encode_table_f(message: &[F], b: usize, r: usize) -> Vec<F> {
    encode_table_f_with_scratch_cap(message, b, r, 4 * 1024 * 1024)
}

fn encode_table_f_with_scratch_cap(
    message: &[F],
    b: usize,
    r: usize,
    target_scratch_elems: usize,
) -> Vec<F> {
    let width = 1usize << b;
    assert_eq!(message.len() % width, 0);
    let k = message.len() >> b;
    assert!(k.is_power_of_two());
    let log_k = k.trailing_zeros();
    let num_cosets = 1usize << r;
    let n = k.checked_shl(r as u32).expect("domain size overflow");
    let log_n = n.trailing_zeros();
    let omega_n = F::two_adic_root_of_unity(log_n).expect("log_n <= 32");
    let twiddles = NttTwiddles::new(k);
    let total_len = n.checked_mul(width).expect("table element count overflow");

    let coset_elems = message.len();
    let coset_batch = (target_scratch_elems / coset_elems).clamp(1, num_cosets);
    let scratch_elems = coset_batch
        .checked_mul(coset_elems)
        .expect("scratch buffer size overflow");
    // Allocate scratch without zeroing (overwritten in full before every read).
    let mut scratch: Vec<F> = alloc_uninit_vec_with(scratch_elems, |uninit| {
        #[cfg(feature = "parallel")]
        if scratch_elems >= 16384 {
            uninit.par_chunks_mut(4096).for_each(|c| {
                for slot in c.iter_mut() {
                    slot.write(F::ZERO);
                }
            });
            return;
        }
        for slot in uninit.iter_mut() {
            slot.write(F::ZERO);
        }
    });

    let mut table: Vec<F> = Vec::with_capacity(total_len);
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
                // Parallelize across cosets in the batch; each coset runs sequential column-major DIF NTT.
                active_scratch
                    .par_chunks_exact_mut(coset_elems)
                    .enumerate()
                    .for_each(|(s_local, buf)| {
                        let s = coset_start + s_local;
                        coset_scale_cols_f(message, buf, k, width, omega_n, s, false);
                        dif_ntt_cols_f(buf, k, width, &twiddles, false);
                    });
            } else {
                // Fewer cosets in batch than threads: saturate all cores inside each coset NTT.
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

            // Copy DIF-bit-reversed columns directly into `table[(q * num_cosets + s) * width ..]`.
            // No leaf transpose needed since `width` is already contiguous!
            let copy_row = |(q, row_q): (usize, &mut [MaybeUninit<F>])| {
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

/// Column-major coset-NTT encoder over extension field E:
/// Produces column-major table U of length `n * B` where leaf `c` occupies `U[c*B .. (c+1)*B]`,
/// and `U[c*B + a] = sum_{j=0}^{k-1} M[a + B*j] * omega_n^{c*j}` (Eq. (1)).
pub fn encode_table_k<E: ExtField>(message: &[E], b: usize, r: usize) -> Vec<E> {
    encode_table_k_with_scratch_cap(message, b, r, 16 * 1024 * 1024)
}

fn encode_table_k_with_scratch_cap<E: ExtField>(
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
    let omega_n = F::two_adic_root_of_unity(log_n).expect("log_n <= 32");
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
// Open #1: Streaming Fused Coset-NTT + Merkle Tree Build (eliminates 48-96 GiB table!)
// ---------------------------------------------------------------------------

/// Wrapper enabling disjoint indexed writes into a preallocated `MaybeUninit<Digest>` slice
/// across parallel coset-pair chunks (each chunk writes a strictly disjoint `j_start..j_end`).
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
/// Computes sibling leaf pairs `(2i, 2i+1)` directly in L1/L2 scratch buffers via column-major
/// DIF coset-NTT and hashes them straight into `MerkleTree` height-1 nodes, **never allocating
/// the full `n * B` extension table** (reducing peak RSS on `cap128` K3 schedules from ~246 GiB
/// to ~16-40 GiB and eliminating ~30+ seconds of `mmap`/page-fault/`munmap` overhead).
///
/// Returns `(tree, ntt_ms, merkle_ms)` with exact wall-time attribution `ntt_ms + merkle_ms == total`.
pub fn encode_and_build_merkle_k<H: HashBackend, E: ExtField>(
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

    let omega_n = F::two_adic_root_of_unity(log_n as u32).expect("log_n <= 32");
    let twiddles = NttTwiddles::new(k);

    if r == 0 {
        // Single coset (`num_cosets == 1`, `n == k >= 2`): encode once into `buf` and pair adjacent q.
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
                    #[cfg(feature = "parallel")]
                    height1.par_chunks_mut(256).enumerate().for_each_init(
                        || {
                            (
                                init_leaf_k_buf::<E>(tree_index, params_id, width),
                                init_internal_buf(tree_index, 1, params_id),
                            )
                        },
                        |(leaf_buf, node_buf), (chunk_idx, slots)| {
                            let base_i = chunk_idx * 256;
                            for (off_i, slot) in slots.iter_mut().enumerate() {
                                let i = base_i + off_i;
                                let idx_l = bit_rev(2 * i, log_k);
                                let idx_r = bit_rev(2 * i + 1, log_k);
                                let hl = hash_leaf_k_in_buf::<H, E>(
                                    leaf_buf,
                                    2 * i,
                                    &buf[idx_l * width..(idx_l + 1) * width],
                                );
                                let hr = hash_leaf_k_in_buf::<H, E>(
                                    leaf_buf,
                                    2 * i + 1,
                                    &buf[idx_r * width..(idx_r + 1) * width],
                                );
                                slot.write(hash_internal_in_buf::<H>(node_buf, i, &hl, &hr));
                            }
                        },
                    );
                    #[cfg(not(feature = "parallel"))]
                    {
                        let mut leaf_buf = init_leaf_k_buf::<E>(tree_index, params_id, width);
                        let mut node_buf = init_internal_buf(tree_index, 1, params_id);
                        for (i, slot) in height1.iter_mut().enumerate() {
                            let idx_l = bit_rev(2 * i, log_k);
                            let idx_r = bit_rev(2 * i + 1, log_k);
                            let hl = hash_leaf_k_in_buf::<H, E>(
                                &mut leaf_buf,
                                2 * i,
                                &buf[idx_l * width..(idx_l + 1) * width],
                            );
                            let hr = hash_leaf_k_in_buf::<H, E>(
                                &mut leaf_buf,
                                2 * i + 1,
                                &buf[idx_r * width..(idx_r + 1) * width],
                            );
                            slot.write(hash_internal_in_buf::<H>(&mut node_buf, i, &hl, &hr));
                        }
                    }
                },
            )
        };
        let merkle_ms = (t_h1.elapsed().as_secs_f64() * 1000.0 - upper_ms).max(0.0) + upper_ms;
        return (tree, ntt_ms, merkle_ms);
    }

    // Main case: `r >= 1` => `num_cosets >= 2`, `half_cosets = num_cosets / 2`.
    // Adjacent leaves `(2 * pair_idx, 2 * pair_idx + 1)` correspond to cosets `(2j, 2j + 1)`
    // at identical `q`, where `pair_idx = q * half_cosets + j`.
    let half_cosets = num_cosets >> 1;
    let coset_elems = message.len();
    #[cfg(feature = "parallel")]
    let pair_bytes = 2 * coset_elems * E::BYTES;
    #[cfg(feature = "parallel")]
    let threads = current_num_threads();

    let mut ntt_ms = 0.0f64;
    let mut h1_ms = 0.0f64;

    // Regime A: outer parallel across coset-pair chunks when per-thread pair scratch is bounded
    // (total <= 1 GiB across active threads) and there are enough coset pairs to saturate cores.
    #[cfg(feature = "parallel")]
    let use_regime_a =
        half_cosets >= 2 * threads && pair_bytes.saturating_mul(threads) <= (1usize << 30);

    // SAFETY: both regimes write every index `q * half_cosets + j` for `q in 0..k, j in 0..half_cosets`
    // exactly once, completely initializing `height1[0..k * half_cosets]`.
    let (tree, upper_ms) = unsafe {
        MerkleTree::<H>::from_height1_uninit(tree_index, params_id, log_n, reuse_nodes, |height1| {
            debug_assert_eq!(height1.len(), k * half_cosets);
            #[cfg(feature = "parallel")]
            if use_regime_a {
                // Chunk `j` in multiples of 8 digests (256 B = 4 cache lines) to eliminate
                // false sharing on `height1[q * half_cosets + j]`.
                let raw_chunk = (half_cosets / (threads * 4)).clamp(8, 64);
                let j_chunk = ((raw_chunk + 7) & !7).min(half_cosets).max(1);
                let num_chunks = half_cosets.div_ceil(j_chunk);
                // Tile `j_block` consecutive coset-pairs in an L2/L3-resident `k * j_block` digest
                // buffer (<= 4 MiB per thread) and flush to `height1` in ascending `q` order as
                // contiguous 64B-512B full-cache-line writes (eliminating partial-line RFOs and
                // bit-reversed TLB scatter on multi-GiB `height1`).
                let max_tile_digests = (4 * 1024 * 1024) / std::mem::size_of::<Digest>();
                let j_block = (max_tile_digests / k.max(1))
                    .clamp(2, 16)
                    .min(j_chunk)
                    .max(1);
                let ptr = DisjointUninitDigests(height1.as_mut_ptr());

                let ntt_ns = AtomicU64::new(0);
                let h1_ns = AtomicU64::new(0);
                let t_fused = Instant::now();

                (0..num_chunks).into_par_iter().for_each_init(
                    || {
                        (
                            vec![E::ZERO; coset_elems],
                            vec![E::ZERO; coset_elems],
                            vec![[0u8; 32]; k * j_block],
                            init_leaf_k_buf::<E>(tree_index, params_id, width),
                            init_internal_buf(tree_index, 1, params_id),
                        )
                    },
                    |(buf_even, buf_odd, local_h1, leaf_buf, node_buf), chunk_id| {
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
                                for idx in 0..k {
                                    let q = bit_rev(idx, log_k);
                                    let pair_idx = q * half_cosets + j;
                                    let off = idx * width;
                                    let hl = hash_leaf_k_in_buf::<H, E>(
                                        leaf_buf,
                                        2 * pair_idx,
                                        &buf_even[off..off + width],
                                    );
                                    let hr = hash_leaf_k_in_buf::<H, E>(
                                        leaf_buf,
                                        2 * pair_idx + 1,
                                        &buf_odd[off..off + width],
                                    );
                                    local_h1[q * cur_blk + j_local] =
                                        hash_internal_in_buf::<H>(node_buf, pair_idx, &hl, &hr);
                                }
                                local_h1_ns += t1.elapsed().as_nanos() as u64;
                            }

                            // Flush `cur_blk` contiguous digests per row in ascending `q` order.
                            let t_flush = Instant::now();
                            for q in 0..k {
                                let dst_idx = q * half_cosets + j0;
                                let src = &local_h1[q * cur_blk..(q + 1) * cur_blk];
                                // SAFETY: `[j0, j0 + cur_blk) subset [j_start, j_end)` is strictly
                                // disjoint across all parallel chunks, and every `q in 0..k` is
                                // visited once per tile.
                                ptr.copy_slice_at(dst_idx, src);
                            }
                            local_h1_ns += t_flush.elapsed().as_nanos() as u64;
                            j0 += cur_blk;
                        }
                        ntt_ns.fetch_add(local_ntt, Ordering::Relaxed);
                        h1_ns.fetch_add(local_h1_ns, Ordering::Relaxed);
                    },
                );

                let wall_ms = t_fused.elapsed().as_secs_f64() * 1000.0;
                let n_sum = ntt_ns.load(Ordering::Relaxed) as f64;
                let h_sum = h1_ns.load(Ordering::Relaxed) as f64;
                let denom = n_sum + h_sum;
                if denom > 0.0 {
                    ntt_ms = wall_ms * (n_sum / denom);
                    h1_ms = wall_ms * (h_sum / denom);
                } else {
                    ntt_ms = wall_ms;
                }
                return;
            }

            // Regime B (large-k / small-r, or sequential builds): keep only ONE pair of
            // coset buffers and parallelize inside each NTT and across `q in 0..k`.
            let mut buf_even: Vec<E> = alloc_uninit_vec_with(coset_elems, |uninit| {
                #[cfg(feature = "parallel")]
                uninit.par_chunks_mut(4096).for_each(|c| {
                    for slot in c.iter_mut() {
                        slot.write(E::ZERO);
                    }
                });
                #[cfg(not(feature = "parallel"))]
                for slot in uninit.iter_mut() {
                    slot.write(E::ZERO);
                }
            });
            let mut buf_odd: Vec<E> = alloc_uninit_vec_with(coset_elems, |uninit| {
                #[cfg(feature = "parallel")]
                uninit.par_chunks_mut(4096).for_each(|c| {
                    for slot in c.iter_mut() {
                        slot.write(E::ZERO);
                    }
                });
                #[cfg(not(feature = "parallel"))]
                for slot in uninit.iter_mut() {
                    slot.write(E::ZERO);
                }
            });

            #[cfg(not(feature = "parallel"))]
            let mut leaf_buf = init_leaf_k_buf::<E>(tree_index, params_id, width);
            #[cfg(not(feature = "parallel"))]
            let mut node_buf = init_internal_buf(tree_index, 1, params_id);

            for j in 0..half_cosets {
                let t0 = Instant::now();
                coset_scale_cols_k(message, &mut buf_even, k, width, omega_n, 2 * j, true);
                dif_ntt_cols_k(&mut buf_even, k, width, &twiddles, true);
                coset_scale_cols_k(message, &mut buf_odd, k, width, omega_n, 2 * j + 1, true);
                dif_ntt_cols_k(&mut buf_odd, k, width, &twiddles, true);
                ntt_ms += t0.elapsed().as_secs_f64() * 1000.0;

                let t1 = Instant::now();
                #[cfg(feature = "parallel")]
                height1
                    .par_chunks_exact_mut(half_cosets)
                    .enumerate()
                    .for_each_init(
                        || {
                            (
                                init_leaf_k_buf::<E>(tree_index, params_id, width),
                                init_internal_buf(tree_index, 1, params_id),
                            )
                        },
                        |(leaf_buf, node_buf), (q, row_q)| {
                            let idx = bit_rev(q, log_k);
                            let off = idx * width;
                            let pair_idx = q * half_cosets + j;
                            let hl = hash_leaf_k_in_buf::<H, E>(
                                leaf_buf,
                                2 * pair_idx,
                                &buf_even[off..off + width],
                            );
                            let hr = hash_leaf_k_in_buf::<H, E>(
                                leaf_buf,
                                2 * pair_idx + 1,
                                &buf_odd[off..off + width],
                            );
                            row_q[j].write(hash_internal_in_buf::<H>(node_buf, pair_idx, &hl, &hr));
                        },
                    );
                #[cfg(not(feature = "parallel"))]
                for (q, row_q) in height1.chunks_exact_mut(half_cosets).enumerate() {
                    let idx = bit_rev(q, log_k);
                    let off = idx * width;
                    let pair_idx = q * half_cosets + j;
                    let hl = hash_leaf_k_in_buf::<H, E>(
                        &mut leaf_buf,
                        2 * pair_idx,
                        &buf_even[off..off + width],
                    );
                    let hr = hash_leaf_k_in_buf::<H, E>(
                        &mut leaf_buf,
                        2 * pair_idx + 1,
                        &buf_odd[off..off + width],
                    );
                    row_q[j].write(hash_internal_in_buf::<H>(&mut node_buf, pair_idx, &hl, &hr));
                }
                h1_ms += t1.elapsed().as_secs_f64() * 1000.0;
            }
        })
    };

    (tree, ntt_ms, h1_ms + upper_ms)
}

/// Evaluate a small subset of RS table columns `col_indices` directly from the folded message
/// `message` (length `k * B`) without materializing the full `n * B` RS table.
///
/// For each column `c in col_indices` (`x = omega_n^c`), returns the `B`-element vector
/// `col[a] = sum_{j=0}^{k-1} message[j * B + a] * x^j` matching `encode_table_k` bit-for-bit.
pub fn eval_columns_k<E: ExtField>(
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
    let omega_n = F::two_adic_root_of_unity(log_n).expect("log_n <= 32");

    let eval_chunk_horner = |slice: &[E], x: F, out: &mut [E]| {
        debug_assert_eq!(out.len(), width);
        let len_k = slice.len() / width;
        if len_k == 0 {
            out.fill(E::ZERO);
            return;
        }
        if len_k < 4 {
            out.fill(E::ZERO);
            for j in (0..len_k).rev() {
                let row = &slice[j * width..(j + 1) * width];
                for a in 0..width {
                    out[a] = out[a].mul_base(x) + row[a];
                }
            }
            return;
        }
        // 4-way unrolled Horner along `j` with contiguous `0..width` vector inner loop.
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
                a0[a] = a0[a].mul_base(x4) + r0[a];
                a1[a] = a1[a].mul_base(x4) + r1[a];
                a2[a] = a2[a].mul_base(x4) + r2[a];
                a3[a] = a3[a].mul_base(x4) + r3[a];
            }
        }
        for a in 0..width {
            out[a] = (a0[a] + a1[a].mul_base(x)) + (a2[a] + a3[a].mul_base(x)).mul_base(x2);
        }
        if rem > 0 {
            let mut high = vec![E::ZERO; width];
            for rj in (len_k - rem..len_k).rev() {
                let row = &slice[rj * width..(rj + 1) * width];
                for a in 0..width {
                    high[a] = high[a].mul_base(x) + row[a];
                }
            }
            let scale = x.pow((len_k - rem) as u64);
            for a in 0..width {
                out[a] += high[a].mul_base(scale);
            }
        }
    };

    let xs: Vec<F> = col_indices
        .iter()
        .map(|&c| {
            debug_assert!(c < n);
            omega_n.pow(c as u64)
        })
        .collect();

    #[cfg(feature = "parallel")]
    if k <= 4096 {
        // Small/medium `k`: parallelize across queried columns.
        xs.par_iter()
            .map(|&x| {
                let mut col = vec![E::ZERO; width];
                eval_chunk_horner(message, x, &mut col);
                col
            })
            .collect()
    } else {
        // Large `k` (e.g. m26..m28 Block 1): single parallel streaming pass over `message` chunks,
        // evaluating all queried columns per chunk in L2 cache and combining chunk powers.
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
                let step_x = xs[m_idx].pow(chunk_k as u64);
                let mut col = vec![E::ZERO; width];
                for c_idx in (0..num_chunks).rev() {
                    let part = &partials[c_idx][m_idx * width..(m_idx + 1) * width];
                    for a in 0..width {
                        col[a] = col[a].mul_base(step_x) + part[a];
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
pub fn horner_f(coeffs: &[F], x: F) -> F {
    let mut acc = F::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Evaluate E-coefficient polynomial at base-field point `x` via 4-way unrolled Horner's method.
#[inline]
pub fn horner_k_at_base<E: ExtField>(coeffs: &[E], x: F) -> E {
    let n = coeffs.len();
    if n < 8 {
        let mut acc = E::ZERO;
        for &c in coeffs.iter().rev() {
            acc = acc.mul_base(x) + c;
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
        a0 = a0.mul_base(x4) + coeffs[i];
        a1 = a1.mul_base(x4) + coeffs[i + 1];
        a2 = a2.mul_base(x4) + coeffs[i + 2];
        a3 = a3.mul_base(x4) + coeffs[i + 3];
    }
    let mut low = (a0 + a1.mul_base(x)) + (a2 + a3.mul_base(x)).mul_base(x2);
    if rem > 0 {
        let mut high = E::ZERO;
        for &c in coeffs[n - rem..].iter().rev() {
            high = high.mul_base(x) + c;
        }
        low += high.mul_base(x.pow((n - rem) as u64));
    }
    low
}

/// Naive O(n * k * B) Horner reference encoder over F for correctness tests (`matches_naive`).
pub fn encode_table_f_naive(message: &[F], b: usize, r: usize) -> Vec<F> {
    let big_b = 1usize << b;
    let k = message.len() >> b;
    let n = k << r;
    let omega_n = F::two_adic_root_of_unity(n.trailing_zeros()).unwrap();
    let mut out = Vec::with_capacity(n * big_b);
    let mut x = F::ONE;
    for _c in 0..n {
        for a in 0..big_b {
            let mut acc = F::ZERO;
            for j in (0..k).rev() {
                acc = acc * x + message[a + j * big_b];
            }
            out.push(acc);
        }
        x *= omega_n;
    }
    out
}

/// Naive O(n * k * B) Horner reference encoder over E for correctness tests (`matches_naive`).
pub fn encode_table_k_naive<E: ExtField>(message: &[E], b: usize, r: usize) -> Vec<E> {
    let big_b = 1usize << b;
    let k = message.len() >> b;
    let n = k << r;
    let omega_n = F::two_adic_root_of_unity(n.trailing_zeros()).unwrap();
    let mut out = Vec::with_capacity(n * big_b);
    let mut x = F::ONE;
    for _c in 0..n {
        for a in 0..big_b {
            let mut acc = E::ZERO;
            for j in (0..k).rev() {
                acc = acc.mul_base(x) + message[a + j * big_b];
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
        // Cover odd and even log_k, small-k/high-r, and large-k/low-r regimes across widths 4..32.
        let cases = [
            (6usize, 2usize, 1usize), // k = 16 (even log_k=4), B = 4
            (7, 3, 2),                // k = 16, B = 8
            (8, 4, 3),                // k = 16, B = 16
            (9, 2, 5),                // k = 128 (odd log_k=7), B = 4, r = 5
            (10, 4, 1),               // k = 64 (even log_k=6), B = 16, r = 1
            (11, 5, 2),               // k = 64, B = 32, r = 2
            (9, 6, 1),                // k = 8 (odd log_k=3), B = 64 (dynamic width fallback)
        ];
        for &(d, b, r) in &cases {
            let len = 1usize << d;
            let msg_f: Vec<F> = (0..len)
                .map(|i| F::from_u64((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x11))
                .collect();
            let naive_f = encode_table_f_naive(&msg_f, b, r);
            assert_eq!(encode_table_f(&msg_f, b, r), naive_f);

            let msg_k2: Vec<K2> = (0..len)
                .map(|i| {
                    K2::new(
                        F::from_u64(i as u64 * 13 + 1),
                        F::from_u64(i as u64 * 29 + 5),
                    )
                })
                .collect();
            let naive_k2 = encode_table_k_naive(&msg_k2, b, r);
            assert_eq!(encode_table_k(&msg_k2, b, r), naive_k2);

            let msg_k3: Vec<K3> = (0..len)
                .map(|i| {
                    K3::new(
                        F::from_u64(i as u64 * 13 + 1),
                        F::from_u64(i as u64 * 29 + 5),
                        F::from_u64(i as u64 * 47 + 11),
                    )
                })
                .collect();
            let naive_k3 = encode_table_k_naive(&msg_k3, b, r);
            assert_eq!(encode_table_k(&msg_k3, b, r), naive_k3);
        }
    }

    #[test]
    fn coset_ntt_multibatch_matches_naive() {
        let (d, b, r) = (9usize, 2usize, 5usize); // k = 128, B = 4, num_cosets = 32
        let len = 1usize << d;
        let msg_f: Vec<F> = (0..len).map(|i| F::from_u64(i as u64 * 7 + 3)).collect();
        let msg_k3: Vec<K3> = (0..len)
            .map(|i| {
                K3::new(
                    F::from_u64(i as u64 + 1),
                    F::from_u64(i as u64 * 3 + 2),
                    F::from_u64(i as u64 * 5 + 4),
                )
            })
            .collect();

        let expected_f = encode_table_f_naive(&msg_f, b, r);
        let expected_k3 = encode_table_k_naive(&msg_k3, b, r);

        // Force coset_batch = 3 -> batches of 3,3,...,3,2.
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
        // Test both Regime A (many cosets, small k), Regime B (few cosets), and r = 0, plus large k > 4096.
        for &(d, b, r) in &[(9usize, 3usize, 7usize), (10, 4, 2), (10, 3, 0), (15, 2, 1)] {
            let len = 1usize << d;
            let width = 1usize << b;
            let n = (len >> b) << r;
            let msg: Vec<K3> = (0..len)
                .map(|i| {
                    K3::new(
                        F::from_u64((i as u64).wrapping_mul(17) + 1),
                        F::from_u64((i as u64).wrapping_mul(31) + 5),
                        F::from_u64((i as u64).wrapping_mul(53) + 9),
                    )
                })
                .collect();

            let dense_table = encode_table_k(&msg, b, r);
            let dense_tree =
                MerkleTree::<Blake3Backend>::build_k(2, params_id, &dense_table, width);

            let (fused_tree, _, _) =
                encode_and_build_merkle_k::<Blake3Backend, K3>(2, params_id, &msg, b, r, None);
            assert_eq!(fused_tree.root(), dense_tree.root());

            // Also test reusing nodes buffer!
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

            // Check eval_columns_k and on-demand sibling opening match dense table bit-for-bit.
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
        let x = F::from_u64(0x1234_5678_9abc_def1);
        for len in [0usize, 1, 2, 3, 4, 7, 8, 9, 13, 16, 127, 128, 256] {
            let coeffs: Vec<K3> = (0..len)
                .map(|i| {
                    K3::new(
                        F::from_u64(i as u64 * 19 + 3),
                        F::from_u64(i as u64 * 37 + 7),
                        F::from_u64(i as u64 * 61 + 11),
                    )
                })
                .collect();
            let mut expected = K3::ZERO;
            for &c in coeffs.iter().rev() {
                expected = expected.mul_base(x) + c;
            }
            assert_eq!(horner_k_at_base(&coeffs, x), expected);
        }
    }
}

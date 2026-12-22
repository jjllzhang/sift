use crate::field::{F, K};
use rayon::prelude::*;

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

/// Precomputed twiddle tables for radix-2 DIT NTT of size `k`.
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

/// In-place forward radix-2 DIT NTT over extension field K using base-field twiddles.
pub fn ntt_k_in_place(buf: &mut [K], twiddles: &NttTwiddles) {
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

/// Batched coset-NTT column encoder over F:
/// Produces column-major table U of length n * B where leaf `c` occupies `U[c*B .. (c+1)*B]`,
/// and `U[c*B + a] = sum_{j=0}^{k-1} M[a + B*j] * omega_n^{c*j}` (Eq. (1)).
pub fn encode_table_f(message: &[F], b: usize, r: usize) -> Vec<F> {
    let big_b = 1usize << b;
    assert_eq!(message.len() % big_b, 0);
    let k = message.len() >> b;
    assert!(k.is_power_of_two());
    let num_cosets = 1usize << r;
    let n = k << r;
    let log_n = n.trailing_zeros();
    let omega_n = F::two_adic_root_of_unity(log_n).expect("log_n <= 32");
    let twiddles = NttTwiddles::new(k);

    // Extract the B base-field rows of length k (total size == message.len()).
    let rows: Vec<Vec<F>> = (0..big_b)
        .into_par_iter()
        .map(|a| {
            let mut row = Vec::with_capacity(k);
            for j in 0..k {
                row.push(message[a + j * big_b]);
            }
            row
        })
        .collect();

    let mut table = vec![F::ZERO; n * big_b];

    // Keep bounded scratch (~256 MiB max for F = 32M elements) and reuse it across coset batches.
    let target_scratch_elems: usize = 32 * 1024 * 1024;
    let coset_batch = (target_scratch_elems / (big_b * k)).clamp(1, num_cosets);
    let mut scratch = vec![F::ZERO; coset_batch * big_b * k];
    let mut coset_start = 0usize;
    while coset_start < num_cosets {
        let batch_len = (num_cosets - coset_start).min(coset_batch);
        let total_tasks = batch_len * big_b;
        let active_scratch = &mut scratch[..total_tasks * k];

        active_scratch
            .par_chunks_exact_mut(k)
            .enumerate()
            .for_each(|(task_idx, buf)| {
                let s_local = task_idx / big_b;
                let a = task_idx % big_b;
                let s = coset_start + s_local;
                let row = &rows[a];
                if s == 0 {
                    buf.copy_from_slice(row);
                } else {
                    let step = omega_n.pow(s as u64);
                    let mut cur = F::ONE;
                    for j in 0..k {
                        buf[j] = row[j] * cur;
                        cur *= step;
                    }
                }
                ntt_f_in_place(buf, &twiddles);
            });

        // Cache-tiled parallel transpose into contiguous q-tiles of U (one tile buffer per thread).
        let q_tile = k.min(64);
        let chunk_stride = q_tile * num_cosets * big_b;
        table
            .par_chunks_exact_mut(chunk_stride)
            .enumerate()
            .for_each_init(
                || vec![F::ZERO; q_tile * big_b],
                |local_tile, (tile_idx, tile_chunk)| {
                    let q_base = tile_idx * q_tile;
                    for s_local in 0..batch_len {
                        let s = coset_start + s_local;
                        let base_task = s_local * big_b;
                        for a in 0..big_b {
                            let src = &active_scratch[(base_task + a) * k + q_base..][..q_tile];
                            for dq in 0..q_tile {
                                local_tile[dq * big_b + a] = src[dq];
                            }
                        }
                        for dq in 0..q_tile {
                            let dst_off = (dq * num_cosets + s) * big_b;
                            tile_chunk[dst_off..dst_off + big_b]
                                .copy_from_slice(&local_tile[dq * big_b..(dq + 1) * big_b]);
                        }
                    }
                },
            );

        coset_start += batch_len;
    }

    table
}

/// Batched coset-NTT column encoder over K:
/// Produces column-major table U of length n * B where leaf `c` occupies `U[c*B .. (c+1)*B]`,
/// and `U[c*B + a] = sum_{j=0}^{k-1} M[a + B*j] * omega_n^{c*j}` (Eq. (1)).
pub fn encode_table_k(message: &[K], b: usize, r: usize) -> Vec<K> {
    let big_b = 1usize << b;
    assert_eq!(message.len() % big_b, 0);
    let k = message.len() >> b;
    assert!(k.is_power_of_two());
    let num_cosets = 1usize << r;
    let n = k << r;
    let log_n = n.trailing_zeros();
    let omega_n = F::two_adic_root_of_unity(log_n).expect("log_n <= 32");
    let twiddles = NttTwiddles::new(k);

    let rows: Vec<Vec<K>> = (0..big_b)
        .into_par_iter()
        .map(|a| {
            let mut row = Vec::with_capacity(k);
            for j in 0..k {
                row.push(message[a + j * big_b]);
            }
            row
        })
        .collect();

    let mut table = vec![K::ZERO; n * big_b];

    // Cap scratch around ~256 MiB (16M K-elements * 16B = 256 MiB) and reuse across coset batches.
    let target_scratch_elems: usize = 16 * 1024 * 1024;
    let coset_batch = (target_scratch_elems / (big_b * k)).clamp(1, num_cosets);
    let mut scratch = vec![K::ZERO; coset_batch * big_b * k];
    let mut coset_start = 0usize;
    while coset_start < num_cosets {
        let batch_len = (num_cosets - coset_start).min(coset_batch);
        let total_tasks = batch_len * big_b;
        let active_scratch = &mut scratch[..total_tasks * k];

        active_scratch
            .par_chunks_exact_mut(k)
            .enumerate()
            .for_each(|(task_idx, buf)| {
                let s_local = task_idx / big_b;
                let a = task_idx % big_b;
                let s = coset_start + s_local;
                let row = &rows[a];
                if s == 0 {
                    buf.copy_from_slice(row);
                } else {
                    let step = omega_n.pow(s as u64);
                    let mut cur = F::ONE;
                    for j in 0..k {
                        buf[j] = row[j].mul_base(cur);
                        cur *= step;
                    }
                }
                ntt_k_in_place(buf, &twiddles);
            });

        let q_tile = k.min(64);
        let chunk_stride = q_tile * num_cosets * big_b;
        table
            .par_chunks_exact_mut(chunk_stride)
            .enumerate()
            .for_each_init(
                || vec![K::ZERO; q_tile * big_b],
                |local_tile, (tile_idx, tile_chunk)| {
                    let q_base = tile_idx * q_tile;
                    for s_local in 0..batch_len {
                        let s = coset_start + s_local;
                        let base_task = s_local * big_b;
                        for a in 0..big_b {
                            let src = &active_scratch[(base_task + a) * k + q_base..][..q_tile];
                            for dq in 0..q_tile {
                                local_tile[dq * big_b + a] = src[dq];
                            }
                        }
                        for dq in 0..q_tile {
                            let dst_off = (dq * num_cosets + s) * big_b;
                            tile_chunk[dst_off..dst_off + big_b]
                                .copy_from_slice(&local_tile[dq * big_b..(dq + 1) * big_b]);
                        }
                    }
                },
            );

        coset_start += batch_len;
    }

    table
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

/// Evaluate K-coefficient polynomial at base-field point `x` via Horner's method.
#[inline]
pub fn horner_k_at_base(coeffs: &[K], x: F) -> K {
    let mut acc = K::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc.mul_base(x) + c;
    }
    acc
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

/// Naive O(n * k * B) Horner reference encoder over K for correctness tests (`matches_naive`).
pub fn encode_table_k_naive(message: &[K], b: usize, r: usize) -> Vec<K> {
    let big_b = 1usize << b;
    let k = message.len() >> b;
    let n = k << r;
    let omega_n = F::two_adic_root_of_unity(n.trailing_zeros()).unwrap();
    let mut out = Vec::with_capacity(n * big_b);
    let mut x = F::ONE;
    for _c in 0..n {
        for a in 0..big_b {
            let mut acc = K::ZERO;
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

    #[test]
    fn coset_ntt_matches_naive_f_and_k() {
        for &(d, b, r) in &[(6usize, 2usize, 1usize), (7, 3, 2), (8, 4, 3)] {
            let len = 1usize << d;
            let msg_f: Vec<F> = (0..len)
                .map(|i| F::from_u64((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 17))
                .collect();
            assert_eq!(
                encode_table_f(&msg_f, b, r),
                encode_table_f_naive(&msg_f, b, r)
            );

            let msg_k: Vec<K> = (0..len)
                .map(|i| {
                    K::new(
                        F::from_u64(i as u64 * 13 + 1),
                        F::from_u64(i as u64 * 29 + 5),
                    )
                })
                .collect();
            assert_eq!(
                encode_table_k(&msg_k, b, r),
                encode_table_k_naive(&msg_k, b, r)
            );
        }
    }
}

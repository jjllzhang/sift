use crate::field::{ExtField, F};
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

/// Batched coset-NTT column encoder over F:
/// Produces column-major table U of length n * B where leaf `c` occupies `U[c*B .. (c+1)*B]`,
/// and `U[c*B + a] = sum_{j=0}^{k-1} M[a + B*j] * omega_n^{c*j}` (Eq. (1)).
pub fn encode_table_f(message: &[F], b: usize, r: usize) -> Vec<F> {
    // Keep bounded scratch (~256 MiB target for F = 32M elements), expanding when needed
    // to ensure enough coset tasks to saturate the active Rayon thread pool.
    encode_table_f_with_scratch_cap(message, b, r, 32 * 1024 * 1024)
}

fn encode_table_f_with_scratch_cap(
    message: &[F],
    b: usize,
    r: usize,
    target_scratch_elems: usize,
) -> Vec<F> {
    let big_b = 1usize << b;
    assert_eq!(message.len() % big_b, 0);
    let k = message.len() >> b;
    assert!(k.is_power_of_two());
    let num_cosets = 1usize << r;
    let n = k.checked_shl(r as u32).expect("domain size overflow");
    let log_n = n.trailing_zeros();
    let omega_n = F::two_adic_root_of_unity(log_n).expect("log_n <= 32");
    let twiddles = NttTwiddles::new(k);

    let total_len = n.checked_mul(big_b).expect("table element count overflow");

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

    let threads = rayon::current_num_threads().max(1);
    let min_cosets = ((threads + big_b - 1) / big_b).clamp(1, num_cosets);
    let coset_batch = (target_scratch_elems / (big_b * k)).clamp(min_cosets, num_cosets);
    let scratch_elems = coset_batch
        .checked_mul(big_b)
        .and_then(|v| v.checked_mul(k))
        .expect("scratch buffer size overflow");
    let mut scratch: Vec<F> = if scratch_elems >= 4096 {
        (0..scratch_elems)
            .into_par_iter()
            .map(|_| F::ZERO)
            .collect()
    } else {
        vec![F::ZERO; scratch_elems]
    };

    let q_tile = (k / 64).clamp(1, 64);
    assert_eq!(k % q_tile, 0);
    let chunk_stride = q_tile
        .checked_mul(num_cosets)
        .and_then(|v| v.checked_mul(big_b))
        .expect("transpose chunk stride overflow");

    let mut table: Vec<F> = Vec::with_capacity(total_len);
    {
        let table_uninit = &mut table.spare_capacity_mut()[..total_len];
        assert_eq!(table_uninit.len(), (k / q_tile) * chunk_stride);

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

            // Cache-tiled parallel transpose: at least 64 parallel chunks whenever k >= 64,
            // L2-resident local_tile, and contiguous streaming writes into table_uninit.
            let s_blk = (16384 / (q_tile * big_b)).clamp(1, batch_len);
            table_uninit
                .par_chunks_exact_mut(chunk_stride)
                .enumerate()
                .for_each_init(
                    || vec![F::ZERO; q_tile * s_blk * big_b],
                    |local_tile, (tile_idx, tile_chunk)| {
                        let q_base = tile_idx * q_tile;
                        for s0 in (0..batch_len).step_by(s_blk) {
                            let s_len = (batch_len - s0).min(s_blk);
                            for ds in 0..s_len {
                                let base_task = (s0 + ds) * big_b;
                                for a in 0..big_b {
                                    let src =
                                        &active_scratch[(base_task + a) * k + q_base..][..q_tile];
                                    for dq in 0..q_tile {
                                        local_tile[(dq * s_len + ds) * big_b + a] = src[dq];
                                    }
                                }
                            }
                            let count = s_len * big_b;
                            for dq in 0..q_tile {
                                let dst_off = (dq * num_cosets + coset_start + s0) * big_b;
                                let src_slice = &local_tile[dq * count..(dq + 1) * count];
                                let dst_slice = &mut tile_chunk[dst_off..dst_off + count];
                                for (slot, &val) in dst_slice.iter_mut().zip(src_slice.iter()) {
                                    slot.write(val);
                                }
                            }
                        }
                    },
                );

            coset_start += batch_len;
        }
        assert_eq!(coset_start, num_cosets);
    }
    // SAFETY:
    // - `table_uninit` aliases indices `0..total_len` of `table`'s spare capacity.
    // - `k % q_tile == 0` and `total_len == (k / q_tile) * chunk_stride`, so
    //   `par_chunks_exact_mut(chunk_stride)` visits every `tile_idx in 0..(k / q_tile)`.
    // - Together with `dq in 0..q_tile`, `q = tile_idx * q_tile + dq` covers `0..k` bijectively.
    // - Across the outer `coset_start` loop (verified to end at `num_cosets`), `s0` + `ds` covers
    //   `0..num_cosets` bijectively, and each contiguous `dst_slice` writes all `a in 0..big_b`
    //   via `MaybeUninit::write` at `(q * num_cosets + s) * big_b + a`.
    // - Thus every slot in `0..total_len` has been initialized exactly once, with no references
    //   to uninitialized `F` values ever constructed.
    unsafe {
        table.set_len(total_len);
    }

    table
}

/// Batched coset-NTT column encoder over extension field E:
/// Produces column-major table U of length n * B where leaf `c` occupies `U[c*B .. (c+1)*B]`,
/// and `U[c*B + a] = sum_{j=0}^{k-1} M[a + B*j] * omega_n^{c*j}` (Eq. (1)).
pub fn encode_table_k<E: ExtField>(message: &[E], b: usize, r: usize) -> Vec<E> {
    // Cap scratch around ~256-384 MiB (16M elements) while keeping enough coset tasks
    // to saturate the active Rayon thread pool on large-k blocks.
    encode_table_k_with_scratch_cap(message, b, r, 16 * 1024 * 1024)
}

fn encode_table_k_with_scratch_cap<E: ExtField>(
    message: &[E],
    b: usize,
    r: usize,
    target_scratch_elems: usize,
) -> Vec<E> {
    let big_b = 1usize << b;
    assert_eq!(message.len() % big_b, 0);
    let k = message.len() >> b;
    assert!(k.is_power_of_two());
    let num_cosets = 1usize << r;
    let n = k.checked_shl(r as u32).expect("domain size overflow");
    let log_n = n.trailing_zeros();
    let omega_n = F::two_adic_root_of_unity(log_n).expect("log_n <= 32");
    let twiddles = NttTwiddles::new(k);

    let total_len = n.checked_mul(big_b).expect("table element count overflow");

    let rows: Vec<Vec<E>> = (0..big_b)
        .into_par_iter()
        .map(|a| {
            let mut row = Vec::with_capacity(k);
            for j in 0..k {
                row.push(message[a + j * big_b]);
            }
            row
        })
        .collect();

    let threads = rayon::current_num_threads().max(1);
    let min_cosets = ((threads + big_b - 1) / big_b).clamp(1, num_cosets);
    let coset_batch = (target_scratch_elems / (big_b * k)).clamp(min_cosets, num_cosets);
    let scratch_elems = coset_batch
        .checked_mul(big_b)
        .and_then(|v| v.checked_mul(k))
        .expect("scratch buffer size overflow");
    let mut scratch: Vec<E> = if scratch_elems >= 4096 {
        (0..scratch_elems)
            .into_par_iter()
            .map(|_| E::ZERO)
            .collect()
    } else {
        vec![E::ZERO; scratch_elems]
    };

    let q_tile = (k / 64).clamp(1, 64);
    assert_eq!(k % q_tile, 0);
    let chunk_stride = q_tile
        .checked_mul(num_cosets)
        .and_then(|v| v.checked_mul(big_b))
        .expect("transpose chunk stride overflow");

    let mut table: Vec<E> = Vec::with_capacity(total_len);
    {
        let table_uninit = &mut table.spare_capacity_mut()[..total_len];
        assert_eq!(table_uninit.len(), (k / q_tile) * chunk_stride);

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

            // Cache-tiled parallel transpose: at least 64 parallel chunks whenever k >= 64,
            // L2-resident local_tile (<= 384 KiB), and contiguous streaming writes into table_uninit.
            let s_blk = (16384 / (q_tile * big_b)).clamp(1, batch_len);
            table_uninit
                .par_chunks_exact_mut(chunk_stride)
                .enumerate()
                .for_each_init(
                    || vec![E::ZERO; q_tile * s_blk * big_b],
                    |local_tile, (tile_idx, tile_chunk)| {
                        let q_base = tile_idx * q_tile;
                        for s0 in (0..batch_len).step_by(s_blk) {
                            let s_len = (batch_len - s0).min(s_blk);
                            for ds in 0..s_len {
                                let base_task = (s0 + ds) * big_b;
                                for a in 0..big_b {
                                    let src =
                                        &active_scratch[(base_task + a) * k + q_base..][..q_tile];
                                    for dq in 0..q_tile {
                                        local_tile[(dq * s_len + ds) * big_b + a] = src[dq];
                                    }
                                }
                            }
                            let count = s_len * big_b;
                            for dq in 0..q_tile {
                                let dst_off = (dq * num_cosets + coset_start + s0) * big_b;
                                let src_slice = &local_tile[dq * count..(dq + 1) * count];
                                let dst_slice = &mut tile_chunk[dst_off..dst_off + count];
                                for (slot, &val) in dst_slice.iter_mut().zip(src_slice.iter()) {
                                    slot.write(val);
                                }
                            }
                        }
                    },
                );

            coset_start += batch_len;
        }
        assert_eq!(coset_start, num_cosets);
    }
    // SAFETY:
    // - `table_uninit` aliases indices `0..total_len` of `table`'s spare capacity.
    // - `k % q_tile == 0` and `total_len == (k / q_tile) * chunk_stride`, so
    //   `par_chunks_exact_mut(chunk_stride)` visits every `tile_idx in 0..(k / q_tile)`.
    // - Together with `dq in 0..q_tile`, `q = tile_idx * q_tile + dq` covers `0..k` bijectively.
    // - Across the outer `coset_start` loop (verified to end at `num_cosets`), `s0` + `ds` covers
    //   `0..num_cosets` bijectively, and each contiguous `dst_slice` writes all `a in 0..big_b`
    //   via `MaybeUninit::write` at `(q * num_cosets + s) * big_b + a`.
    // - Thus every slot in `0..total_len` has been initialized exactly once, with no references
    //   to uninitialized `E` values ever constructed.
    unsafe {
        table.set_len(total_len);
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

/// Evaluate E-coefficient polynomial at base-field point `x` via Horner's method.
#[inline]
pub fn horner_k_at_base<E: ExtField>(coeffs: &[E], x: F) -> E {
    let mut acc = E::ZERO;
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
    use crate::field::{K2, K3};

    #[test]
    fn coset_ntt_matches_naive_f_k2_and_k3() {
        // Cover small-k / high-r (including k < 64 and k = 128) and large-k / low-r regimes.
        let cases = [
            (6usize, 2usize, 1usize),
            (7, 3, 2),
            (8, 4, 3),
            (9, 2, 5),  // k = 128, r = 5 (high-r / low-k regime)
            (10, 4, 1), // k = 64, r = 1 (low-r / larger-b regime)
        ];
        for &(d, b, r) in &cases {
            let len = 1usize << d;
            let msg_f: Vec<F> = (0..len)
                .map(|i| F::from_u64((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 17))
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
        // Force multiple coset batches including non-dividing final batch on lightweight inputs.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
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

        // scratch cap of 3 * B * k = 1536 forces coset_batch = 3 -> batches of 3,3,...,3,2!
        let cap = 3 * (1usize << b) * (len >> b);
        pool.install(|| {
            assert_eq!(
                encode_table_f_with_scratch_cap(&msg_f, b, r, cap),
                expected_f
            );
            assert_eq!(
                encode_table_k_with_scratch_cap(&msg_k3, b, r, cap),
                expected_k3
            );
        });
    }
}

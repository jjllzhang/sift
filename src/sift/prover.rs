//! Sift opening prover (iterative folding, streaming rate-switching, Canopy dual-tree shifts,
//! and on-demand openings).

use crate::algebra::field::{
    ExtensionField, F, Goldilocks, K, PrimeCharacteristicRing, digest_to_ext_limbs, lerp,
    two_adic_root_of_unity,
};
use crate::algebra::ntt::{encode_and_build_merkle_k, eval_columns_k};
use crate::algebra::poly::{
    add_scaled_eqs, add_scaled_pows, dot_col_f, dot_col_k, eq_table, fold_f_to_k, fold_k,
    fresh_evals_f, fresh_evals_k, mle_multi_k, slopes_f, slopes_k, sumcheck_quad_f,
    sumcheck_quad_k,
};
use crate::hash::{Digest, HashBackend};
use crate::merkle::{MerkleTree, compute_sibling_positions};
use crate::sift::proof::{
    BlockMsg, BlockOpening, CanopyProverState, Commitment, FoldRoundMsg, OpenMetrics, PcsError,
    Proof, ProverState, check_plan_ext, hex_digest,
};
use crate::transcript::{MsgTag, StepTag, Transcript};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::time::Instant;

enum CurMessage<'a, E: ExtensionField<Goldilocks>> {
    Base(&'a [F]),
    /// Borrow `message` directly from `OwnedTable::OwnedExt` on the first fold after a rate switch.
    TableExt,
    Ext(Vec<E>),
}

enum CurMessageRef<'a, E: ExtensionField<Goldilocks>> {
    Base(&'a [F]),
    Ext(&'a [E]),
}

#[inline]
fn borrow_cur_msg<'a, H: HashBackend, E: ExtensionField<Goldilocks>>(
    cur_msg: &'a CurMessage<'a, E>,
    cur_table: &'a OwnedTable<H, E>,
) -> CurMessageRef<'a, E> {
    match cur_msg {
        CurMessage::Base(m) => CurMessageRef::Base(m),
        CurMessage::Ext(m) => CurMessageRef::Ext(m),
        CurMessage::TableExt => match cur_table {
            OwnedTable::OwnedExt { message, .. } => CurMessageRef::Ext(message),
            OwnedTable::Borrowed0 | OwnedTable::OwnedDualExt { .. } => {
                unreachable!("TableExt requires OwnedTable::OwnedExt")
            }
        },
    }
}

enum OwnedTable<H: HashBackend, E: ExtensionField<Goldilocks>> {
    Borrowed0,
    OwnedExt {
        /// Folded message `M^{(iota)}` of length `2^{d_iota}` (kept instead of the full table;
        /// queried columns and height-0 siblings are recomputed on demand via `eval_columns_k`).
        message: Vec<E>,
        b: usize,
        r: usize,
        tree: MerkleTree<H>,
    },
    OwnedDualExt {
        /// Folded block-0 message `g` of length `2^a` paired with `st.canopy.z_vec` and `tree_y`.
        message_g: Vec<E>,
        b_phys: usize,
        r: usize,
        tree_g: MerkleTree<H>,
    },
}

/// Little-endian interleave of two equal-length vectors: `out[2*j] = even[j]`, `out[2*j+1] = odd[j]`.
fn interleave_ext<E: ExtensionField<Goldilocks>>(even: &[E], odd: &[E]) -> Vec<E> {
    assert_eq!(even.len(), odd.len());
    let len = even.len() * 2;
    let mut out: Vec<E> = Vec::with_capacity(len);
    {
        let uninit: &mut [MaybeUninit<E>] = &mut out.spare_capacity_mut()[..len];
        #[cfg(feature = "parallel")]
        if even.len() >= 4096 {
            uninit
                .par_chunks_exact_mut(2)
                .zip(even.par_iter().zip(odd.par_iter()))
                .for_each(|(pair, (&ev, &od))| {
                    pair[0].write(ev);
                    pair[1].write(od);
                });
        } else {
            for (pair, (&ev, &od)) in uninit
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(even.iter().zip(odd.iter()))
            {
                pair[0].write(ev);
                pair[1].write(od);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (pair, (&ev, &od)) in uninit
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(even.iter().zip(odd.iter()))
        {
            pair[0].write(ev);
            pair[1].write(od);
        }
    }
    // SAFETY: every pair `[2*j, 2*j + 1]` in `0..len` was initialized above.
    unsafe {
        out.set_len(len);
    }
    out
}

/// Produce a Sift opening proof over the default quadratic extension `K = K2`.
pub fn open<H: HashBackend>(
    cm: &Commitment<K>,
    st: &ProverState<H, K>,
    z: &[K],
    y: K,
) -> Result<(Proof<K>, Vec<u8>, OpenMetrics), PcsError> {
    open_ext::<H, K>(cm, st, z, y)
}

/// Produce a Sift opening proof over extension field `E` (`K2` or `K3`) with direct terminal
/// verification against explicit `terminal_g in E^{2^z}`.
pub fn open_ext<H: HashBackend, E: ExtensionField<Goldilocks>>(
    cm: &Commitment<E>,
    st: &ProverState<H, E>,
    z: &[E],
    y: E,
) -> Result<(Proof<E>, Vec<u8>, OpenMetrics), PcsError> {
    let t_total = Instant::now();
    let plan = &st.plan;
    check_plan_ext::<E>(plan)?;
    if z.len() != plan.d {
        return Err(PcsError::InvalidStatementLength {
            expected: plan.d,
            actual: z.len(),
        });
    }

    let mut folds_ms = 0.0;
    let mut sumcheck_ms = 0.0;
    let mut reencoding_ntt_ms = 0.0;
    let mut reencoding_merkle_ms = 0.0;
    let mut reencoding_eval_ms = 0.0;
    let mut multiproof_ms = 0.0;

    let mut transcript = Transcript::<H>::from_commit_state(
        st.params_hash,
        st.commit_link,
        st.commit_transcript.round_index,
    );
    // Bind complete commitment and opening statement (z, y) before first opening coin request.
    transcript.absorb_root(&cm.root);
    if plan.canopy.is_some() {
        transcript.absorb_k_slice(MsgTag::EarlyEvalVec, &cm.early_evals);
    }
    transcript.absorb_k_slice(MsgTag::EvalVec, &cm.evals);
    transcript.absorb_k_slice(MsgTag::StatementZ, z);
    transcript.absorb_k(MsgTag::StatementY, y);

    let t_init = Instant::now();
    let mut w_vec = eq_table(z);
    let mut w_run = y;
    let step0 = &plan.steps[0];
    let mut pins: Vec<(Vec<E>, E)> = Vec::with_capacity(step0.h);
    for i in 0..step0.h {
        pins.push((st.init_points[i].clone(), cm.evals[i]));
    }
    folds_ms += t_init.elapsed().as_secs_f64() * 1000.0;

    let mut cur_msg: CurMessage<'_, E> = CurMessage::Base(&st.message);
    let mut cur_table: OwnedTable<H, E> = OwnedTable::Borrowed0;
    let mut spare_tree_nodes: Option<Vec<Digest>> = None;

    let num_blocks = plan.steps.len();
    let mut blocks_out = Vec::with_capacity(num_blocks);
    let mut openings_out = Vec::with_capacity(num_blocks);

    let mut next_block_root: Option<Digest> = None;
    let mut next_block_init_evals: Vec<E> = Vec::new();

    for (blk_idx, step) in plan.steps.iter().enumerate() {
        let mut fold_msgs = Vec::with_capacity(step.b);
        let mut block_rs = Vec::with_capacity(step.b);

        for fold_idx in 0..step.b {
            let cur_d = step.d - fold_idx;

            // 1. Sumcheck quadratic coefficients (H_0, H_2).
            let t_sc = Instant::now();
            let (h0, h2) = match borrow_cur_msg(&cur_msg, &cur_table) {
                CurMessageRef::Base(m) => sumcheck_quad_f(m, &w_vec),
                CurMessageRef::Ext(m) => sumcheck_quad_k(m, &w_vec),
            };
            sumcheck_ms += t_sc.elapsed().as_secs_f64() * 1000.0;

            // 2. Persistent slopes.
            let t_fold = Instant::now();
            let suffixes: Vec<&[E]> = pins.iter().map(|(a, _)| &a[1..]).collect();
            let slopes = match borrow_cur_msg(&cur_msg, &cur_table) {
                CurMessageRef::Base(m) => slopes_f(m, &suffixes),
                CurMessageRef::Ext(m) => slopes_k(m, &suffixes),
            };

            transcript.absorb_quad(h0, h2);
            transcript.absorb_k_slice(MsgTag::Slopes, &slopes);

            // 3. Fresh evaluation round (c > 0 route only).
            let (fresh_points, fresh_pairs) = if step.kind.has_fresh_evals() {
                let ng = step.fresh_groups_for_fold(plan, fold_idx)?;
                let q_pts: Vec<Vec<E>> = transcript.sample_power_group_points(
                    StepTag::FoldFreshPoints,
                    step.c,
                    cur_d - 1,
                    ng,
                )?;
                let pairs = match borrow_cur_msg(&cur_msg, &cur_table) {
                    CurMessageRef::Base(m) => fresh_evals_f(m, &q_pts),
                    CurMessageRef::Ext(m) => fresh_evals_k(m, &q_pts),
                };
                transcript.absorb_fresh_pairs(&pairs);
                (q_pts, pairs)
            } else {
                (Vec::new(), Vec::new())
            };

            // 4. Fold challenge beta and updates.
            let beta: E = transcript.sample_k(StepTag::FoldChallenge);
            block_rs.push(beta);

            let h1 = w_run - h0.double() - h2;
            w_run = h0 + beta * (h1 + beta * h2);

            let next_msg_vec = match borrow_cur_msg(&cur_msg, &cur_table) {
                CurMessageRef::Base(m) => fold_f_to_k(m, beta),
                CurMessageRef::Ext(m) => fold_k(m, beta),
            };
            cur_msg = CurMessage::Ext(next_msg_vec);
            w_vec = fold_k(&w_vec, beta);

            for (i, (a, v)) in pins.iter_mut().enumerate() {
                let u0 = a[0];
                *v += (beta - u0) * slopes[i];
                a.remove(0);
            }

            // 5. Batch fresh claims (c > 0 route only).
            if step.kind.has_fresh_evals() {
                let gamma: E = transcript.sample_k(StepTag::FoldFreshBatch);
                let mut g_pow = gamma;
                let mut eq_terms: Vec<(E, &[E])> = Vec::with_capacity(step.c);
                for m_idx in 0..step.c {
                    let (p0, p1) = fresh_pairs[m_idx];
                    let y_m = lerp(p0, p1, beta);
                    eq_terms.push((g_pow, &fresh_points[m_idx]));
                    w_run += g_pow * y_m;
                    g_pow *= gamma;
                }
                add_scaled_eqs(&mut w_vec, &eq_terms);
            }

            fold_msgs.push(FoldRoundMsg {
                h0,
                h2,
                slopes,
                fresh_pairs,
            });
            folds_ms += t_fold.elapsed().as_secs_f64() * 1000.0;
        }

        blocks_out.push(BlockMsg {
            root: next_block_root.take(),
            init_evals: std::mem::take(&mut next_block_init_evals),
            folds: fold_msgs,
        });

        let log_n = step.log_n();
        let omega_n = two_adic_root_of_unity(log_n as u32)?;

        if blk_idx + 1 < num_blocks {
            let next_step = &plan.steps[blk_idx + 1];

            if blk_idx == 0
                && let Some(can) = &plan.canopy
            {
                // Canopy Shift 0 -> 1: stream Enc_1(g), interleave W = (g, Z), open forest0,
                // absorb opening before gamma, and batch [pins, queries, early_Z, 4*t_0 subroots].
                let canopy_st = st
                    .canopy
                    .as_ref()
                    .expect("Canopy plan requires CanopyProverState");
                let g_vec = match std::mem::replace(&mut cur_msg, CurMessage::Base(&[])) {
                    CurMessage::Ext(v) => v,
                    CurMessage::Base(_) | CurMessage::TableExt => {
                        unreachable!("at least one fold executes per block")
                    }
                };

                let (tree_g, blk_ntt_ms, blk_mk_ms) = encode_and_build_merkle_k::<H, E>(
                    1,
                    st.params_id,
                    &g_vec,
                    next_step.physical_b(),
                    next_step.r,
                    spare_tree_nodes.take(),
                );
                reencoding_ntt_ms += blk_ntt_ms;
                reencoding_merkle_ms += blk_mk_ms;
                let next_root = tree_g.root();

                let t_ev = Instant::now();
                let w_msg = interleave_ext(&g_vec, &canopy_st.z_vec);
                transcript.absorb_root(&next_root);
                let new_points: Vec<Vec<E>> = transcript.sample_power_group_points(
                    StepTag::ShiftSeed,
                    next_step.h,
                    next_step.d,
                    next_step.groups,
                )?;
                let new_evals = mle_multi_k(&w_msg, &new_points);
                transcript.absorb_k_slice(MsgTag::EvalVec, &new_evals);
                reencoding_eval_ms += t_ev.elapsed().as_secs_f64() * 1000.0;

                next_block_root = Some(next_root);
                next_block_init_evals.clone_from(&new_evals);

                let t_mp = Instant::now();
                let query_indices =
                    transcript.sample_dyadic_indices(StepTag::ShiftQueries, log_n, step.t);
                let (opening, folded_vals) = extract_opening_and_fold(
                    &cur_table,
                    &st.table0,
                    &st.tree0,
                    st.canopy.as_ref(),
                    step.width(),
                    &block_rs,
                    &query_indices,
                );
                if plan.authenticated_shift_fs {
                    transcript.absorb_opening(&opening);
                }
                openings_out.push(opening);
                multiproof_ms += t_mp.elapsed().as_secs_f64() * 1000.0;

                cur_table = OwnedTable::OwnedDualExt {
                    message_g: g_vec,
                    b_phys: next_step.physical_b(),
                    r: next_step.r,
                    tree_g,
                };
                cur_msg = CurMessage::Ext(w_msg);

                let t_batch = Instant::now();
                let gamma: E = transcript.sample_k(StepTag::ShiftBatch);
                let mut g_pow = gamma;

                let mut even_eq_terms: Vec<(E, &[E])> = Vec::with_capacity(pins.len());
                let mut pow_accum: HashMap<usize, E> = HashMap::with_capacity(step.t);
                for (a, v) in &pins {
                    even_eq_terms.push((g_pow, a.as_slice()));
                    w_run += g_pow * *v;
                    g_pow *= gamma;
                }
                for (q_pos, &idx) in query_indices.iter().enumerate() {
                    let u_val = folded_vals[q_pos];
                    *pow_accum.entry(idx).or_insert(E::ZERO) += g_pow;
                    w_run += g_pow * u_val;
                    g_pow *= gamma;
                }
                if !even_eq_terms.is_empty() {
                    add_scaled_eqs(&mut w_vec, &even_eq_terms);
                }
                if !pow_accum.is_empty() {
                    let pow_terms: Vec<(E, F)> = pow_accum
                        .into_iter()
                        .map(|(idx, coeff)| (coeff, omega_n.exp_u64(idx as u64)))
                        .collect();
                    add_scaled_pows(&mut w_vec, &pow_terms);
                }

                let mut w_odd = vec![E::ZERO; w_vec.len()];
                assert_eq!(
                    cm.early_evals.len(),
                    can.h_z,
                    "commitment early_evals length mismatch"
                );
                let mut odd_eq_terms: Vec<(E, &[E])> = Vec::with_capacity(can.h_z);
                for (q_pt, &ev) in canopy_st.early_points.iter().zip(cm.early_evals.iter()) {
                    odd_eq_terms.push((g_pow, q_pt.as_slice()));
                    w_run += g_pow * ev;
                    g_pow *= gamma;
                }
                if !odd_eq_terms.is_empty() {
                    add_scaled_eqs(&mut w_odd, &odd_eq_terms);
                }
                let subroots = st.tree0.subtree_roots();
                for &idx in &query_indices {
                    let s = idx >> can.subtree_height;
                    let limbs = digest_to_ext_limbs::<E>(&subroots[s]);
                    for (l, &limb_val) in limbs.iter().enumerate() {
                        w_odd[4 * s + l] += g_pow;
                        w_run += g_pow * limb_val;
                        g_pow *= gamma;
                    }
                }

                w_vec = interleave_ext(&w_vec, &w_odd);
                pins = new_points.into_iter().zip(new_evals).collect();
                folds_ms += t_batch.elapsed().as_secs_f64() * 1000.0;
                continue;
            }

            let next_msg = match std::mem::replace(&mut cur_msg, CurMessage::TableExt) {
                CurMessage::Ext(v) => v,
                CurMessage::Base(_) | CurMessage::TableExt => {
                    unreachable!("at least one fold executes per block")
                }
            };

            // Standard rate-switch sub-IOR: fix U^{(blk_idx+1)} and h_{blk_idx+1} before shift queries.
            let (next_tree, blk_ntt_ms, blk_mk_ms) = encode_and_build_merkle_k::<H, E>(
                (blk_idx + 1) as u8,
                st.params_id,
                &next_msg,
                next_step.physical_b(),
                next_step.r,
                spare_tree_nodes.take(),
            );
            reencoding_ntt_ms += blk_ntt_ms;
            reencoding_merkle_ms += blk_mk_ms;
            let next_root = next_tree.root();

            let t_ev = Instant::now();
            transcript.absorb_root(&next_root);
            let new_points: Vec<Vec<E>> = transcript.sample_power_group_points(
                StepTag::ShiftSeed,
                next_step.h,
                next_step.d,
                next_step.groups,
            )?;
            let new_evals = mle_multi_k(&next_msg, &new_points);
            transcript.absorb_k_slice(MsgTag::EvalVec, &new_evals);
            reencoding_eval_ms += t_ev.elapsed().as_secs_f64() * 1000.0;

            next_block_root = Some(next_root);
            next_block_init_evals.clone_from(&new_evals);

            // Sample shift queries into old table U^{(blk_idx)}.
            let t_mp = Instant::now();
            let query_indices =
                transcript.sample_dyadic_indices(StepTag::ShiftQueries, log_n, step.t);
            let (opening, folded_vals) = extract_opening_and_fold(
                &cur_table,
                &st.table0,
                &st.tree0,
                st.canopy.as_ref(),
                step.width(),
                &block_rs,
                &query_indices,
            );
            if plan.authenticated_shift_fs {
                transcript.absorb_opening(&opening);
            }
            openings_out.push(opening);
            multiproof_ms += t_mp.elapsed().as_secs_f64() * 1000.0;

            // Move `next_msg` into `OwnedExt` without cloning; the next block's first fold
            // borrows it directly via `CurMessage::TableExt`.
            let prev_table = std::mem::replace(
                &mut cur_table,
                OwnedTable::OwnedExt {
                    message: next_msg,
                    b: next_step.b,
                    r: next_step.r,
                    tree: next_tree,
                },
            );
            if blk_idx + 2 < num_blocks {
                match prev_table {
                    OwnedTable::OwnedExt { tree, .. } => {
                        spare_tree_nodes = Some(tree.into_nodes());
                    }
                    OwnedTable::OwnedDualExt { tree_g, .. } => {
                        spare_tree_nodes = Some(tree_g.into_nodes());
                    }
                    OwnedTable::Borrowed0 => {}
                }
            }

            // Batch [old_pins, shift_queries].
            let t_batch = Instant::now();
            let gamma: E = transcript.sample_k(StepTag::ShiftBatch);
            let mut g_pow = gamma;

            let mut eq_terms: Vec<(E, &[E])> = Vec::with_capacity(pins.len());
            let mut pow_accum: HashMap<usize, E> = HashMap::with_capacity(step.t);

            for (a, v) in &pins {
                eq_terms.push((g_pow, a.as_slice()));
                w_run += g_pow * *v;
                g_pow *= gamma;
            }
            for (q_pos, &idx) in query_indices.iter().enumerate() {
                let u_val = folded_vals[q_pos];
                *pow_accum.entry(idx).or_insert(E::ZERO) += g_pow;
                w_run += g_pow * u_val;
                g_pow *= gamma;
            }

            if !eq_terms.is_empty() {
                add_scaled_eqs(&mut w_vec, &eq_terms);
            }
            if !pow_accum.is_empty() {
                let pow_terms: Vec<(E, F)> = pow_accum
                    .into_iter()
                    .map(|(idx, coeff)| (coeff, omega_n.exp_u64(idx as u64)))
                    .collect();
                add_scaled_pows(&mut w_vec, &pow_terms);
            }

            pins = new_points.into_iter().zip(new_evals).collect();
            folds_ms += t_batch.elapsed().as_secs_f64() * 1000.0;
        } else {
            // Direct terminal sub-IOR: send explicit terminal vector g in E^{2^z}.
            let terminal_g = match std::mem::replace(&mut cur_msg, CurMessage::Base(&[])) {
                CurMessage::Ext(v) => v,
                CurMessage::Base(_) | CurMessage::TableExt => {
                    unreachable!("at least one fold executes per block")
                }
            };
            debug_assert_eq!(terminal_g.len(), 1usize << plan.z);
            transcript.absorb_k_slice(MsgTag::TerminalVec, &terminal_g);

            let t_mp = Instant::now();
            let query_indices =
                transcript.sample_dyadic_indices(StepTag::TermQueries, log_n, step.t);
            let opening = extract_opening_only(
                &cur_table,
                &st.table0,
                &st.tree0,
                st.canopy.as_ref(),
                step.width(),
                &query_indices,
            );
            openings_out.push(opening);
            drop(cur_table);
            multiproof_ms += t_mp.elapsed().as_secs_f64() * 1000.0;

            let proof = Proof {
                blocks: blocks_out,
                terminal_g,
                openings: openings_out,
                authenticated_shift_fs: plan.authenticated_shift_fs,
            };

            let t_ser = Instant::now();
            let proof_bytes = proof.to_bytes();
            multiproof_ms += t_ser.elapsed().as_secs_f64() * 1000.0;

            let final_ts = transcript.state();
            let reencoding_ms = reencoding_ntt_ms + reencoding_merkle_ms + reencoding_eval_ms;
            let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            let commit_bytes = Commitment::<E>::expected_bytes_ext(plan);
            let metrics = OpenMetrics {
                folds_ms,
                sumcheck_ms,
                reencoding_ms,
                reencoding_ntt_ms,
                reencoding_merkle_ms,
                reencoding_eval_ms,
                multiproof_ms,
                total_ms,
                proof_bytes: proof_bytes.len(),
                total_comm_bytes: commit_bytes + proof_bytes.len(),
                open_fs_requests: final_ts.fs_requests,
                total_compressed_draws: st.commit_transcript.field_draws_compressed
                    + final_ts.field_draws_compressed,
                total_shift_bits: final_ts.shift_index_bits,
                final_round_index: final_ts.round_index,
                final_link_hex: hex_digest(&final_ts.prev_link),
            };
            return Ok((proof, proof_bytes, metrics));
        }
    }

    unreachable!("plan.steps is non-empty")
}

fn extract_ext_opening_ondemand<H: HashBackend, E: ExtensionField<Goldilocks>>(
    message: &[E],
    b: usize,
    r: usize,
    tree: &MerkleTree<H>,
    unique: &[usize],
) -> (Vec<Vec<E>>, Vec<Digest>) {
    let positions = compute_sibling_positions(tree.height, unique);
    let mut needed = Vec::with_capacity(unique.len() * 2);
    needed.extend_from_slice(unique);
    for &(h, addr) in &positions {
        if h == 0 {
            needed.push(addr);
        }
    }
    needed.sort_unstable();
    needed.dedup();

    let eval_cols = eval_columns_k(message, b, r, &needed);
    let siblings = tree.open_siblings_k_from_positions(&positions, |addr| {
        let pos = needed
            .binary_search(&addr)
            .expect("height-0 sibling was evaluated");
        eval_cols[pos].as_slice()
    });
    let columns: Vec<Vec<E>> = unique
        .iter()
        .map(|&idx| {
            let pos = needed
                .binary_search(&idx)
                .expect("queried column was evaluated");
            eval_cols[pos].clone()
        })
        .collect();
    (columns, siblings)
}

fn extract_opening_only<H: HashBackend, E: ExtensionField<Goldilocks>>(
    cur_table: &OwnedTable<H, E>,
    table0: &[F],
    tree0: &MerkleTree<H>,
    canopy: Option<&CanopyProverState<H, E>>,
    width: usize,
    query_indices: &[usize],
) -> BlockOpening<E> {
    let mut unique = query_indices.to_vec();
    unique.sort_unstable();
    unique.dedup();

    match cur_table {
        OwnedTable::Borrowed0 => {
            let columns: Vec<Vec<F>> = unique
                .iter()
                .map(|&idx| table0[idx * width..(idx + 1) * width].to_vec())
                .collect();
            let siblings = tree0.open_siblings_f(table0, width, &unique);
            BlockOpening::Base { columns, siblings }
        }
        OwnedTable::OwnedExt {
            message,
            b,
            r,
            tree,
        } => {
            let (columns, siblings) = extract_ext_opening_ondemand(message, *b, *r, tree, &unique);
            BlockOpening::Ext { columns, siblings }
        }
        OwnedTable::OwnedDualExt {
            message_g,
            b_phys,
            r,
            tree_g,
        } => {
            let canopy_st = canopy.expect("OwnedDualExt requires CanopyProverState");
            let (columns_g, siblings_g) =
                extract_ext_opening_ondemand(message_g, *b_phys, *r, tree_g, &unique);
            let (columns_y, siblings_y) = extract_ext_opening_ondemand(
                &canopy_st.z_vec,
                *b_phys,
                *r,
                &canopy_st.tree_y,
                &unique,
            );
            BlockOpening::DualExt {
                columns_g,
                siblings_g,
                columns_y,
                siblings_y,
            }
        }
    }
}

fn extract_opening_and_fold<H: HashBackend, E: ExtensionField<Goldilocks>>(
    cur_table: &OwnedTable<H, E>,
    table0: &[F],
    tree0: &MerkleTree<H>,
    canopy: Option<&CanopyProverState<H, E>>,
    width: usize,
    block_rs: &[E],
    query_indices: &[usize],
) -> (BlockOpening<E>, Vec<E>) {
    let mut unique = query_indices.to_vec();
    unique.sort_unstable();
    unique.dedup();

    match cur_table {
        OwnedTable::Borrowed0 => {
            let rs_weights = eq_table(block_rs);
            let columns: Vec<Vec<F>> = unique
                .iter()
                .map(|&idx| table0[idx * width..(idx + 1) * width].to_vec())
                .collect();
            let siblings = tree0.open_siblings_f(table0, width, &unique);
            let unique_folded: Vec<E> = columns
                .iter()
                .map(|col| dot_col_f(col, &rs_weights))
                .collect();
            let folded_vals: Vec<E> = query_indices
                .iter()
                .map(|&idx| {
                    let pos = unique.binary_search(&idx).unwrap();
                    unique_folded[pos]
                })
                .collect();
            (BlockOpening::Base { columns, siblings }, folded_vals)
        }
        OwnedTable::OwnedExt {
            message,
            b,
            r,
            tree,
        } => {
            let rs_weights = eq_table(block_rs);
            let (columns, siblings) = extract_ext_opening_ondemand(message, *b, *r, tree, &unique);
            let unique_folded: Vec<E> = columns
                .iter()
                .map(|col| dot_col_k(col, &rs_weights))
                .collect();
            let folded_vals: Vec<E> = query_indices
                .iter()
                .map(|&idx| {
                    let pos = unique.binary_search(&idx).unwrap();
                    unique_folded[pos]
                })
                .collect();
            (BlockOpening::Ext { columns, siblings }, folded_vals)
        }
        OwnedTable::OwnedDualExt {
            message_g,
            b_phys,
            r,
            tree_g,
        } => {
            let canopy_st = canopy.expect("OwnedDualExt requires CanopyProverState");
            let r0 = block_rs[0];
            let phys_weights = eq_table(&block_rs[1..]);
            let (columns_g, siblings_g) =
                extract_ext_opening_ondemand(message_g, *b_phys, *r, tree_g, &unique);
            let (columns_y, siblings_y) = extract_ext_opening_ondemand(
                &canopy_st.z_vec,
                *b_phys,
                *r,
                &canopy_st.tree_y,
                &unique,
            );
            let unique_folded: Vec<E> = columns_g
                .iter()
                .zip(columns_y.iter())
                .map(|(cg, cy)| {
                    lerp(
                        dot_col_k(cg, &phys_weights),
                        dot_col_k(cy, &phys_weights),
                        r0,
                    )
                })
                .collect();
            let folded_vals: Vec<E> = query_indices
                .iter()
                .map(|&idx| {
                    let pos = unique.binary_search(&idx).unwrap();
                    unique_folded[pos]
                })
                .collect();
            (
                BlockOpening::DualExt {
                    columns_g,
                    siblings_g,
                    columns_y,
                    siblings_y,
                },
                folded_vals,
            )
        }
    }
}

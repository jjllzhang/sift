//! Sift sublinear verifier with canonical proof parsing, Merkle multiproof verification,
//! and direct terminal checking.

use crate::algebra::field::{
    BASE_BYTES, ExtensionField, F, Goldilocks, K, PrimeCharacteristicRing, ext_bytes,
    ext_from_le_slice, f_from_le_slice, lerp, two_adic_root_of_unity, verify_field_parameters,
};
use crate::algebra::ntt::horner_k_at_base_batch;
use crate::algebra::poly::{
    DeferredKind, DeferredTerm, dot_col_f, dot_col_k, eq_table, eval_deferred_direct, mle_k_batch,
};
use crate::hash::{Digest, HashBackend, compute_params_hash, params_id_from_hash};
use crate::merkle::{
    MerkleBlockProof, MerkleLeafColumns, count_sibling_positions, verify_multiproofs_batch,
};
use crate::sift::params::Plan;
use crate::sift::proof::{Commitment, PcsError, VerifyMetrics, check_plan_ext, hex_digest};
use crate::transcript::{MsgTag, StepTag, Transcript};
use std::time::Instant;

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_slice(&mut self, n: usize) -> Result<&'a [u8], PcsError> {
        if self.pos + n > self.data.len() {
            return Err(PcsError::ProofParseError(format!(
                "unexpected EOF at offset {} while reading {n} bytes (len={})",
                self.pos,
                self.data.len()
            )));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_digest(&mut self) -> Result<Digest, PcsError> {
        let s = self.read_slice(32)?;
        let mut d = [0u8; 32];
        d.copy_from_slice(s);
        Ok(d)
    }

    fn read_digest_slice(&mut self, count: usize) -> Result<&'a [Digest], PcsError> {
        let raw = self.read_slice(count * 32)?;
        let (chunks, rem) = raw.as_chunks::<32>();
        debug_assert_eq!(rem, [] as [u8; 0]);
        Ok(chunks)
    }

    fn read_f(&mut self) -> Result<F, PcsError> {
        let s = self.read_slice(BASE_BYTES)?;
        Ok(f_from_le_slice(s)?)
    }

    fn read_k<E: ExtensionField<Goldilocks>>(&mut self) -> Result<E, PcsError> {
        let s = self.read_slice(ext_bytes::<E>())?;
        Ok(ext_from_le_slice::<E>(s)?)
    }

    fn read_k_vec<E: ExtensionField<Goldilocks>>(
        &mut self,
        count: usize,
    ) -> Result<Vec<E>, PcsError> {
        let mut v = Vec::with_capacity(count);
        for _ in 0..count {
            v.push(self.read_k::<E>()?);
        }
        Ok(v)
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }
}

struct RecordedFold<E: ExtensionField<Goldilocks>> {
    h0: E,
    h2: E,
    slopes: Vec<E>,
    fresh_points: Vec<Vec<E>>,
    fresh_pairs: Vec<(E, E)>,
    beta: E,
    gamma_fresh: Option<E>,
}

struct RecordedBlock<E: ExtensionField<Goldilocks>> {
    root: Digest,
    init_points: Vec<Vec<E>>,
    init_evals: Vec<E>,
    folds: Vec<RecordedFold<E>>,
    query_indices: Vec<usize>,
    unique_leaves: Vec<usize>,
    gamma_shift: Option<E>,
}

/// Verify serialized commitment and proof bytes over the default quadratic extension `K = K2`
/// (single-threaded SIMD verifier).
pub fn verify_bytes<H: HashBackend>(
    plan: &Plan,
    cm_bytes: &[u8],
    z: &[K],
    y: K,
    proof_bytes: &[u8],
) -> Result<VerifyMetrics, PcsError> {
    verify_bytes_ext::<H, K>(plan, cm_bytes, z, y, proof_bytes)
}

/// Verify serialized commitment and proof bytes over extension field `E` (`K2` or `K3`)
/// with canonical proof parsing, predecessor-linked Fiat-Shamir replay, deduplicated Merkle
/// verification, and direct terminal checking against explicit `g` (single-threaded SIMD).
pub fn verify_bytes_ext<H: HashBackend, E: ExtensionField<Goldilocks>>(
    plan: &Plan,
    cm_bytes: &[u8],
    z: &[E],
    y: E,
    proof_bytes: &[u8],
) -> Result<VerifyMetrics, PcsError> {
    let t_total = Instant::now();
    verify_field_parameters()?;
    plan.validate()?;
    check_plan_ext::<E>(plan)?;
    if z.len() != plan.d {
        return Err(PcsError::InvalidStatementLength {
            expected: plan.d,
            actual: z.len(),
        });
    }

    // Phase 1: Parse commitment + explicit transcript messages, replay FS predecessor chain,
    // and parse deferred Merkle multiproof sections with exact length check.
    let t_parse = Instant::now();
    let cm = Commitment::<E>::from_bytes(plan, cm_bytes)?;
    let params_hash = compute_params_hash::<H>(plan);
    let params_id = params_id_from_hash(&params_hash);
    let mut reader = ByteReader::new(proof_bytes);

    let step0 = &plan.steps[0];
    let mut transcript = Transcript::<H>::new(params_hash);
    transcript.absorb_root(&cm.root);
    let init_points0: Vec<Vec<E>> = transcript.sample_power_group_points(
        StepTag::CommitSeed,
        step0.h,
        step0.d,
        step0.groups,
    )?;

    // Bind complete commitment and statement (z, y).
    transcript.absorb_root(&cm.root);
    transcript.absorb_k_slice(MsgTag::EvalVec, &cm.evals);
    transcript.absorb_k_slice(MsgTag::StatementZ, z);
    transcript.absorb_k(MsgTag::StatementY, y);

    let num_blocks = plan.steps.len();
    let mut recorded_blocks = Vec::with_capacity(num_blocks);
    let mut all_challenges = Vec::with_capacity(plan.d - plan.z);

    let mut cur_root = cm.root;
    let mut cur_init_points = init_points0;
    let mut cur_init_evals = cm.evals;

    let mut terminal_g: Vec<E> = Vec::new();

    for (blk_idx, step) in plan.steps.iter().enumerate() {
        let mut recorded_folds = Vec::with_capacity(step.b);

        for fold_idx in 0..step.b {
            let cur_d = step.d - fold_idx;
            let h0: E = reader.read_k()?;
            let h2: E = reader.read_k()?;
            let slopes: Vec<E> = reader.read_k_vec(step.h)?;

            transcript.absorb_quad(h0, h2);
            transcript.absorb_k_slice(MsgTag::Slopes, &slopes);

            let (fresh_points, fresh_pairs) = if step.kind.has_fresh_evals() {
                let ng = plan.fresh_groups_for_dim(step, cur_d - 1)?;
                let q_pts: Vec<Vec<E>> = transcript.sample_power_group_points(
                    StepTag::FoldFreshPoints,
                    step.c,
                    cur_d - 1,
                    ng,
                )?;
                let mut pairs = Vec::with_capacity(step.c);
                for _ in 0..step.c {
                    let p0: E = reader.read_k()?;
                    let p1: E = reader.read_k()?;
                    pairs.push((p0, p1));
                }
                transcript.absorb_fresh_pairs(&pairs);
                (q_pts, pairs)
            } else {
                (Vec::new(), Vec::new())
            };

            let beta: E = transcript.sample_k(StepTag::FoldChallenge);
            all_challenges.push(beta);

            let gamma_fresh = if step.kind.has_fresh_evals() {
                Some(transcript.sample_k::<E>(StepTag::FoldFreshBatch))
            } else {
                None
            };

            recorded_folds.push(RecordedFold {
                h0,
                h2,
                slopes,
                fresh_points,
                fresh_pairs,
                beta,
                gamma_fresh,
            });
        }

        let log_n = step.log_n();
        if blk_idx + 1 < num_blocks {
            let next_step = &plan.steps[blk_idx + 1];
            let next_root = reader.read_digest()?;
            transcript.absorb_root(&next_root);
            let next_points: Vec<Vec<E>> = transcript.sample_power_group_points(
                StepTag::ShiftSeed,
                next_step.h,
                next_step.d,
                next_step.groups,
            )?;
            let next_evals: Vec<E> = reader.read_k_vec(next_step.h)?;
            transcript.absorb_k_slice(MsgTag::EvalVec, &next_evals);

            let query_indices =
                transcript.sample_dyadic_indices(StepTag::ShiftQueries, log_n, step.t);
            let mut unique_leaves = query_indices.clone();
            unique_leaves.sort_unstable();
            unique_leaves.dedup();

            let gamma_shift: E = transcript.sample_k(StepTag::ShiftBatch);

            recorded_blocks.push(RecordedBlock {
                root: cur_root,
                init_points: cur_init_points,
                init_evals: cur_init_evals,
                folds: recorded_folds,
                query_indices,
                unique_leaves,
                gamma_shift: Some(gamma_shift),
            });

            cur_root = next_root;
            cur_init_points = next_points;
            cur_init_evals = next_evals;
        } else {
            terminal_g = reader.read_k_vec(1usize << plan.z)?;
            transcript.absorb_k_slice(MsgTag::TerminalVec, &terminal_g);

            let query_indices =
                transcript.sample_dyadic_indices(StepTag::TermQueries, log_n, step.t);
            let mut unique_leaves = query_indices.clone();
            unique_leaves.sort_unstable();
            unique_leaves.dedup();

            recorded_blocks.push(RecordedBlock {
                root: cur_root,
                init_points: cur_init_points,
                init_evals: cur_init_evals,
                folds: recorded_folds,
                query_indices,
                unique_leaves,
                gamma_shift: None,
            });
            cur_init_points = Vec::new();
            cur_init_evals = Vec::new();
        }
    }

    enum ParsedOpening<'a, E: ExtensionField<Goldilocks>> {
        Base {
            columns: Vec<F>,
            width: usize,
            siblings: &'a [Digest],
        },
        Ext {
            columns: Vec<E>,
            width: usize,
            siblings: &'a [Digest],
        },
    }

    let mut parsed_openings: Vec<ParsedOpening<'_, E>> = Vec::with_capacity(num_blocks);
    let mut unique_leaves_per_block = Vec::with_capacity(num_blocks);
    let mut siblings_per_block = Vec::with_capacity(num_blocks);
    for (blk_idx, (step, rblk)) in plan.steps.iter().zip(recorded_blocks.iter()).enumerate() {
        let unique_count = rblk.unique_leaves.len();
        let sib_count = count_sibling_positions(step.log_n(), &rblk.unique_leaves);
        unique_leaves_per_block.push(unique_count);
        siblings_per_block.push(sib_count);

        let width = step.width();
        let elem_count = unique_count * width;
        if blk_idx == 0 {
            let mut columns = Vec::with_capacity(elem_count);
            for _ in 0..elem_count {
                columns.push(reader.read_f()?);
            }
            let siblings = reader.read_digest_slice(sib_count)?;
            parsed_openings.push(ParsedOpening::Base {
                columns,
                width,
                siblings,
            });
        } else {
            let columns = reader.read_k_vec(elem_count)?;
            let siblings = reader.read_digest_slice(sib_count)?;
            parsed_openings.push(ParsedOpening::Ext {
                columns,
                width,
                siblings,
            });
        }
    }

    if reader.remaining() != 0 {
        return Err(PcsError::ProofParseError(format!(
            "trailing unparsed bytes in proof: {}",
            reader.remaining()
        )));
    }
    let parse_and_transcript_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

    // Phase 2: Merkle multiproof verification (1T sequential or single-barrier subtree parallel).
    let t_merkle = Instant::now();
    let merkle_blocks: Vec<MerkleBlockProof<'_, E>> = (0..num_blocks)
        .map(|blk_idx| {
            let step = &plan.steps[blk_idx];
            let rblk = &recorded_blocks[blk_idx];
            let (columns, siblings) = match &parsed_openings[blk_idx] {
                ParsedOpening::Base {
                    columns,
                    width,
                    siblings,
                } => (
                    MerkleLeafColumns::FlatBase {
                        data: columns.as_slice(),
                        width: *width,
                    },
                    *siblings,
                ),
                ParsedOpening::Ext {
                    columns,
                    width,
                    siblings,
                } => (
                    MerkleLeafColumns::FlatExt {
                        data: columns.as_slice(),
                        width: *width,
                    },
                    *siblings,
                ),
            };
            MerkleBlockProof {
                tree_index: blk_idx as u8,
                log_n: step.log_n(),
                expected_root: &rblk.root,
                sorted_unique_leaves: &rblk.unique_leaves,
                columns,
                siblings,
            }
        })
        .collect();
    let merkle_work = verify_multiproofs_batch::<H, E>(params_id, &merkle_blocks)
        .map_err(|(block, reason)| PcsError::MerkleVerificationFailed { block, reason })?;
    let merkle_verify_ms = t_merkle.elapsed().as_secs_f64() * 1000.0;

    // Phase 3: Domain operations — fold verified columns, replay w_run & pins, and directly
    // verify all terminal MLE, Horner, and deferred equations against explicit g.
    let t_dom = Instant::now();
    let rs_weights_all: Vec<Vec<E>> = recorded_blocks
        .iter()
        .map(|rblk| {
            let rs: Vec<E> = rblk.folds.iter().map(|f| f.beta).collect();
            eq_table(&rs)
        })
        .collect();

    let unique_folded_all: Vec<Vec<E>> = (0..num_blocks)
        .map(|blk_idx| {
            let weights = &rs_weights_all[blk_idx];
            match &parsed_openings[blk_idx] {
                ParsedOpening::Base { columns, width, .. } => columns
                    .chunks_exact(*width)
                    .map(|col| dot_col_f(col, weights))
                    .collect(),
                ParsedOpening::Ext { columns, width, .. } => columns
                    .chunks_exact(*width)
                    .map(|col| dot_col_k(col, weights))
                    .collect(),
            }
        })
        .collect();

    let mut block_folded_queries: Vec<Vec<E>> = Vec::with_capacity(num_blocks);
    for (blk_idx, rblk) in recorded_blocks.iter().enumerate() {
        let unique_folded = &unique_folded_all[blk_idx];
        let vals: Vec<E> = rblk
            .query_indices
            .iter()
            .map(|&idx| {
                let pos = rblk.unique_leaves.binary_search(&idx).unwrap();
                unique_folded[pos]
            })
            .collect();
        block_folded_queries.push(vals);
    }

    let mut w_run = y;
    let mut terms: Vec<DeferredTerm<E>> = Vec::with_capacity(512);
    terms.push(DeferredTerm {
        coeff: E::ONE,
        start_chal: 0,
        kind: DeferredKind::Eq(z.to_vec()),
    });

    let mut pins: Vec<(Vec<E>, E)> = Vec::with_capacity(step0.h);
    for i in 0..step0.h {
        pins.push((
            recorded_blocks[0].init_points[i].clone(),
            recorded_blocks[0].init_evals[i],
        ));
    }

    let mut chal_offset = 0usize;
    for (blk_idx, (step, rblk)) in plan.steps.iter().zip(recorded_blocks.iter()).enumerate() {
        for rf in &rblk.folds {
            let h1 = w_run - rf.h0.double() - rf.h2;
            w_run = rf.h0 + rf.beta * (h1 + rf.beta * rf.h2);
            chal_offset += 1;

            for (i, (a, v)) in pins.iter_mut().enumerate() {
                let u0 = a[0];
                *v += (rf.beta - u0) * rf.slopes[i];
                a.remove(0);
            }

            if let Some(gamma) = rf.gamma_fresh {
                let mut g_pow = gamma;
                for m_idx in 0..step.c {
                    let (p0, p1) = rf.fresh_pairs[m_idx];
                    let y_m = lerp(p0, p1, rf.beta);
                    terms.push(DeferredTerm {
                        coeff: g_pow,
                        start_chal: chal_offset,
                        kind: DeferredKind::Eq(rf.fresh_points[m_idx].clone()),
                    });
                    w_run += g_pow * y_m;
                    g_pow *= gamma;
                }
            }
        }

        let omega_n = two_adic_root_of_unity(step.log_n() as u32)?;

        if blk_idx + 1 < num_blocks {
            let next_rblk = &recorded_blocks[blk_idx + 1];
            let gamma = rblk.gamma_shift.expect("non-final block has gamma_shift");
            let mut g_pow = gamma;

            for (a, v) in &pins {
                terms.push(DeferredTerm {
                    coeff: g_pow,
                    start_chal: chal_offset,
                    kind: DeferredKind::Eq(a.clone()),
                });
                w_run += g_pow * *v;
                g_pow *= gamma;
            }
            for (q_pos, &idx) in rblk.query_indices.iter().enumerate() {
                let x = omega_n.exp_u64(idx as u64);
                let u_val = block_folded_queries[blk_idx][q_pos];
                terms.push(DeferredTerm {
                    coeff: g_pow,
                    start_chal: chal_offset,
                    kind: DeferredKind::Pow(x),
                });
                w_run += g_pow * u_val;
                g_pow *= gamma;
            }
            pins = next_rblk
                .init_points
                .iter()
                .cloned()
                .zip(next_rblk.init_evals.iter().copied())
                .collect();
        } else {
            let mut eq_idx = 0usize;
            if !pins.is_empty() {
                let pin_pts: Vec<&[E]> = pins.iter().map(|(a, _)| a.as_slice()).collect();
                let mut pin_vals = vec![E::ZERO; pins.len()];
                mle_k_batch(&terminal_g, &pin_pts, &mut pin_vals);
                for (got, (_, expected)) in pin_vals.iter().zip(pins.iter()) {
                    if *got != *expected {
                        return Err(PcsError::DirectEquationFailed { index: eq_idx });
                    }
                    eq_idx += 1;
                }
            }
            if !rblk.query_indices.is_empty() {
                let xs: Vec<Goldilocks> = rblk
                    .query_indices
                    .iter()
                    .map(|&idx| omega_n.exp_u64(idx as u64))
                    .collect();
                let mut q_vals = vec![E::ZERO; xs.len()];
                horner_k_at_base_batch(&terminal_g, &xs, &mut q_vals);
                for (got, &u_val) in q_vals.iter().zip(block_folded_queries[blk_idx].iter()) {
                    if *got != u_val {
                        return Err(PcsError::DirectEquationFailed { index: eq_idx });
                    }
                    eq_idx += 1;
                }
            }

            let expected = eval_deferred_direct(&terms, &all_challenges, &terminal_g);
            if expected != w_run {
                return Err(PcsError::FinalCheckFailed(format!(
                    "direct deferred check failed ({expected:?} != {w_run:?})"
                )));
            }
        }
    }

    let domain_ops_ms = t_dom.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let final_ts = transcript.state();

    Ok(VerifyMetrics {
        parse_and_transcript_ms,
        merkle_verify_ms,
        domain_ops_ms,
        total_ms,
        merkle_leaf_hashes: merkle_work.leaf_hashes,
        merkle_internal_hashes: merkle_work.internal_hashes,
        merkle_total_nodes: merkle_work.total_nodes,
        merkle_total_perms: merkle_work.total_permutations,
        fs_requests: final_ts.fs_requests,
        fs_hash_calls: final_ts.fs_hash_calls,
        fs_perms: final_ts.fs_permutations,
        total_verifier_hashes: merkle_work.total_nodes + final_ts.fs_hash_calls,
        total_verifier_perms: merkle_work.total_permutations + final_ts.fs_permutations,
        total_compressed_draws: final_ts.field_draws_compressed,
        total_shift_bits: final_ts.shift_index_bits,
        unique_leaves_per_block,
        siblings_per_block,
        final_round_index: final_ts.round_index,
        final_link_hex: hex_digest(&final_ts.prev_link),
    })
}

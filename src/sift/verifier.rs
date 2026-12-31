//! Sift sublinear verifier with canonical proof parsing, Merkle multiproof & forest
//! verification, and direct terminal checking (single-threaded SIMD).

use crate::algebra::field::{
    BASE_BYTES, ExtensionField, F, Goldilocks, K, PrimeCharacteristicRing, digest_to_ext_limbs,
    ext_bytes, ext_from_le_slice, f_from_le_slice, lerp, two_adic_root_of_unity,
    verify_field_parameters,
};
use crate::algebra::ntt::horner_k_at_base_batch;
use crate::algebra::poly::{
    DeferredKind, DeferredTerm, dot_col_f, dot_col_k, eq_table, eval_deferred_direct, mle_k_batch,
};
use crate::hash::{
    Digest, HashBackend, TREE_IDX_CANOPY_Y, compute_params_hash, params_id_from_hash,
};
use crate::merkle::{
    MerkleBlockProof, MerkleLeafColumns, MerkleVerifyWork, count_sibling_positions,
    verify_forest_f, verify_multiproofs_batch,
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
    DualExt {
        columns_g: Vec<E>,
        siblings_g: &'a [Digest],
        columns_y: Vec<E>,
        siblings_y: &'a [Digest],
        width: usize,
    },
}

fn parse_block_opening<'a, E: ExtensionField<Goldilocks>>(
    reader: &mut ByteReader<'a>,
    plan: &Plan,
    blk_idx: usize,
    unique_leaves: &[usize],
) -> Result<(ParsedOpening<'a, E>, usize), PcsError> {
    let step = &plan.steps[blk_idx];
    let unique_count = unique_leaves.len();
    let auth_height = if step.subtrees {
        plan.canopy
            .as_ref()
            .expect("validated Canopy plan has canopy config")
            .subtree_height
    } else {
        step.log_n()
    };
    let sib_count = count_sibling_positions(auth_height, unique_leaves);
    let width = step.physical_width();
    let elem_count = unique_count * width;

    if blk_idx == 0 {
        let mut columns = Vec::with_capacity(elem_count);
        for _ in 0..elem_count {
            columns.push(reader.read_f()?);
        }
        let siblings = reader.read_digest_slice(sib_count)?;
        Ok((
            ParsedOpening::Base {
                columns,
                width,
                siblings,
            },
            sib_count,
        ))
    } else if step.num_trees() == 2 {
        let columns_g = reader.read_k_vec(elem_count)?;
        let siblings_g = reader.read_digest_slice(sib_count)?;
        let columns_y = reader.read_k_vec(elem_count)?;
        let siblings_y = reader.read_digest_slice(sib_count)?;
        Ok((
            ParsedOpening::DualExt {
                columns_g,
                siblings_g,
                columns_y,
                siblings_y,
                width,
            },
            2 * sib_count,
        ))
    } else {
        let columns = reader.read_k_vec(elem_count)?;
        let siblings = reader.read_digest_slice(sib_count)?;
        Ok((
            ParsedOpening::Ext {
                columns,
                width,
                siblings,
            },
            sib_count,
        ))
    }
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
/// & forest verification, and direct terminal checking against explicit `g` (single-threaded SIMD).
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
    // and parse Merkle multiproof sections with exact length check.
    let t_parse = Instant::now();
    let cm = Commitment::<E>::from_bytes(plan, cm_bytes)?;
    let cm_root = cm.root;
    let cm_early_evals = cm.early_evals;
    let params_hash = compute_params_hash::<H>(plan);
    let params_id = params_id_from_hash(&params_hash);
    let mut reader = ByteReader::new(proof_bytes);

    let step0 = &plan.steps[0];
    let mut transcript = Transcript::<H>::new(params_hash);
    transcript.absorb_root(&cm_root);

    let early_points: Vec<Vec<E>> = if let Some(can) = &plan.canopy {
        let a = step0.d - step0.b;
        let pts: Vec<Vec<E>> = transcript.sample_power_group_points(
            StepTag::CanopyEarlySeed,
            can.h_z,
            a,
            can.z_groups,
        )?;
        transcript.absorb_k_slice(MsgTag::EarlyEvalVec, &cm_early_evals);
        pts
    } else {
        Vec::new()
    };

    let init_points0: Vec<Vec<E>> = transcript.sample_power_group_points(
        StepTag::CommitSeed,
        step0.h,
        step0.d,
        step0.groups,
    )?;

    // Bind complete commitment and statement (z, y).
    transcript.absorb_root(&cm_root);
    if plan.canopy.is_some() {
        transcript.absorb_k_slice(MsgTag::EarlyEvalVec, &cm_early_evals);
    }
    transcript.absorb_k_slice(MsgTag::EvalVec, &cm.evals);
    transcript.absorb_k_slice(MsgTag::StatementZ, z);
    transcript.absorb_k(MsgTag::StatementY, y);

    let num_blocks = plan.steps.len();
    let total_folds: usize = plan.steps.iter().map(|s| s.b).sum();
    let mut recorded_blocks = Vec::with_capacity(num_blocks);
    let mut all_challenges = Vec::with_capacity(total_folds);
    let mut parsed_openings: Vec<ParsedOpening<'_, E>> = Vec::with_capacity(num_blocks);
    let mut unique_leaves_per_block = Vec::with_capacity(num_blocks);
    let mut siblings_per_block = Vec::with_capacity(num_blocks);

    let mut cur_root = cm_root;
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
                let ng = step.fresh_groups_for_fold(plan, fold_idx)?;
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

            if plan.authenticated_shift_fs {
                let open_start = reader.pos;
                let (parsed, total_sibs) =
                    parse_block_opening(&mut reader, plan, blk_idx, &unique_leaves)?;
                transcript.absorb_shift_opening_bytes(&proof_bytes[open_start..reader.pos]);
                unique_leaves_per_block.push(unique_leaves.len());
                siblings_per_block.push(total_sibs);
                parsed_openings.push(parsed);
            }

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

            if plan.authenticated_shift_fs {
                let (parsed, total_sibs) =
                    parse_block_opening(&mut reader, plan, blk_idx, &unique_leaves)?;
                unique_leaves_per_block.push(unique_leaves.len());
                siblings_per_block.push(total_sibs);
                parsed_openings.push(parsed);
            }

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

    if !plan.authenticated_shift_fs {
        for (blk_idx, rblk) in recorded_blocks.iter().enumerate() {
            let (parsed, total_sibs) =
                parse_block_opening(&mut reader, plan, blk_idx, &rblk.unique_leaves)?;
            unique_leaves_per_block.push(rblk.unique_leaves.len());
            siblings_per_block.push(total_sibs);
            parsed_openings.push(parsed);
        }
    }

    if reader.remaining() != 0 {
        return Err(PcsError::ProofParseError(format!(
            "trailing unparsed bytes in proof: {}",
            reader.remaining()
        )));
    }
    let parse_and_transcript_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

    // Phase 2: Single-threaded 16-way SIMD Merkle verification (forest + dual-tree + full trees).
    let t_merkle = Instant::now();
    let mut merkle_work = MerkleVerifyWork::default();
    let mut forest0_roots: Vec<(usize, Digest)> = Vec::new();
    let mut merkle_blocks: Vec<MerkleBlockProof<'_, E>> = Vec::with_capacity(num_blocks + 1);
    let mut block_ids: Vec<usize> = Vec::with_capacity(num_blocks + 1);

    for blk_idx in 0..num_blocks {
        let step = &plan.steps[blk_idx];
        let rblk = &recorded_blocks[blk_idx];
        if step.subtrees {
            let can = plan
                .canopy
                .as_ref()
                .expect("validated Canopy plan has canopy config");
            let ParsedOpening::Base {
                columns,
                width,
                siblings,
            } = &parsed_openings[blk_idx]
            else {
                unreachable!("block 0 forest opening is always Base");
            };
            let (roots, forest_work) = verify_forest_f::<H, E>(
                0,
                can.subtree_height,
                params_id,
                &rblk.unique_leaves,
                MerkleLeafColumns::FlatBase {
                    data: columns.as_slice(),
                    width: *width,
                },
                siblings,
            )
            .map_err(|reason| PcsError::MerkleVerificationFailed {
                block: blk_idx,
                reason,
            })?;
            forest0_roots = roots;
            merkle_work.add_assign(forest_work);
            continue;
        }

        match &parsed_openings[blk_idx] {
            ParsedOpening::Base {
                columns,
                width,
                siblings,
            } => {
                merkle_blocks.push(MerkleBlockProof {
                    tree_index: blk_idx as u8,
                    log_n: step.log_n(),
                    expected_root: &rblk.root,
                    sorted_unique_leaves: &rblk.unique_leaves,
                    columns: MerkleLeafColumns::FlatBase {
                        data: columns.as_slice(),
                        width: *width,
                    },
                    siblings,
                });
                block_ids.push(blk_idx);
            }
            ParsedOpening::Ext {
                columns,
                width,
                siblings,
            } => {
                merkle_blocks.push(MerkleBlockProof {
                    tree_index: blk_idx as u8,
                    log_n: step.log_n(),
                    expected_root: &rblk.root,
                    sorted_unique_leaves: &rblk.unique_leaves,
                    columns: MerkleLeafColumns::FlatExt {
                        data: columns.as_slice(),
                        width: *width,
                    },
                    siblings,
                });
                block_ids.push(blk_idx);
            }
            ParsedOpening::DualExt {
                columns_g,
                siblings_g,
                columns_y,
                siblings_y,
                width,
            } => {
                merkle_blocks.push(MerkleBlockProof {
                    tree_index: blk_idx as u8,
                    log_n: step.log_n(),
                    expected_root: &rblk.root,
                    sorted_unique_leaves: &rblk.unique_leaves,
                    columns: MerkleLeafColumns::FlatExt {
                        data: columns_g.as_slice(),
                        width: *width,
                    },
                    siblings: siblings_g,
                });
                block_ids.push(blk_idx);
                merkle_blocks.push(MerkleBlockProof {
                    tree_index: TREE_IDX_CANOPY_Y,
                    log_n: step.log_n(),
                    expected_root: &cm_root,
                    sorted_unique_leaves: &rblk.unique_leaves,
                    columns: MerkleLeafColumns::FlatExt {
                        data: columns_y.as_slice(),
                        width: *width,
                    },
                    siblings: siblings_y,
                });
                block_ids.push(blk_idx);
            }
        }
    }
    let batch_work =
        verify_multiproofs_batch::<H, E>(params_id, &merkle_blocks).map_err(|(idx, reason)| {
            PcsError::MerkleVerificationFailed {
                block: block_ids[idx],
                reason,
            }
        })?;
    merkle_work.add_assign(batch_work);
    let merkle_verify_ms = t_merkle.elapsed().as_secs_f64() * 1000.0;

    // Phase 3: Domain operations — fold verified columns, replay w_run & pins, and directly
    // verify all terminal MLE, Horner, and deferred equations against explicit g.
    let t_dom = Instant::now();
    let unique_folded_all: Vec<Vec<E>> = (0..num_blocks)
        .map(|blk_idx| {
            let rblk = &recorded_blocks[blk_idx];
            match &parsed_openings[blk_idx] {
                ParsedOpening::Base { columns, width, .. } => {
                    let rs: Vec<E> = rblk.folds.iter().map(|f| f.beta).collect();
                    let weights = eq_table(&rs);
                    columns
                        .chunks_exact(*width)
                        .map(|col| dot_col_f(col, &weights))
                        .collect()
                }
                ParsedOpening::Ext { columns, width, .. } => {
                    let rs: Vec<E> = rblk.folds.iter().map(|f| f.beta).collect();
                    let weights = eq_table(&rs);
                    columns
                        .chunks_exact(*width)
                        .map(|col| dot_col_k(col, &weights))
                        .collect()
                }
                ParsedOpening::DualExt {
                    columns_g,
                    columns_y,
                    width,
                    ..
                } => {
                    let r0 = rblk.folds[0].beta;
                    let phys_rs: Vec<E> = rblk.folds[1..].iter().map(|f| f.beta).collect();
                    let phys_weights = eq_table(&phys_rs);
                    columns_g
                        .chunks_exact(*width)
                        .zip(columns_y.chunks_exact(*width))
                        .map(|(col_g, col_y)| {
                            lerp(
                                dot_col_k(col_g, &phys_weights),
                                dot_col_k(col_y, &phys_weights),
                                r0,
                            )
                        })
                        .collect()
                }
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

    let term_cap = if plan.canopy.is_some() { 1024 } else { 512 };
    let mut w_run = y;
    let mut terms: Vec<DeferredTerm<E>> = Vec::with_capacity(term_cap);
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

            if blk_idx == 0
                && let Some(can) = &plan.canopy
            {
                // Embed block-0 Eq deferred terms onto the even half of W = (g, Z).
                for term in &mut terms {
                    match &mut term.kind {
                        DeferredKind::Eq(a) => {
                            let insert_pos = chal_offset - term.start_chal;
                            a.insert(insert_pos, E::ZERO);
                        }
                        DeferredKind::Pow(_) | DeferredKind::Basis(_) => {
                            unreachable!("block 0 produces only Eq deferred terms");
                        }
                    }
                }

                let beta_1_0 = all_challenges[chal_offset];
                let one_minus_beta_1_0 = E::ONE - beta_1_0;
                let mut g_pow = gamma;

                // (a) Old block-0 pins on even half (select bit = 0).
                for (a, v) in &pins {
                    let mut ext_a = Vec::with_capacity(a.len() + 1);
                    ext_a.push(E::ZERO);
                    ext_a.extend_from_slice(a);
                    terms.push(DeferredTerm {
                        coeff: g_pow,
                        start_chal: chal_offset,
                        kind: DeferredKind::Eq(ext_a),
                    });
                    w_run += g_pow * *v;
                    g_pow *= gamma;
                }
                // (b) Block-0 shift queries on even half: scale by (1 - beta_{1,0}), fold from chal_offset + 1.
                for (q_pos, &idx) in rblk.query_indices.iter().enumerate() {
                    let x = omega_n.exp_u64(idx as u64);
                    let u_val = block_folded_queries[blk_idx][q_pos];
                    terms.push(DeferredTerm {
                        coeff: g_pow * one_minus_beta_1_0,
                        start_chal: chal_offset + 1,
                        kind: DeferredKind::Pow(x),
                    });
                    w_run += g_pow * u_val;
                    g_pow *= gamma;
                }
                // (c) Early Z OOD evaluations on odd half (select bit = 1).
                for (q_pt, &ev) in early_points.iter().zip(cm_early_evals.iter()) {
                    let mut ext_q = Vec::with_capacity(q_pt.len() + 1);
                    ext_q.push(E::ONE);
                    ext_q.extend_from_slice(q_pt);
                    terms.push(DeferredTerm {
                        coeff: g_pow,
                        start_chal: chal_offset,
                        kind: DeferredKind::Eq(ext_q),
                    });
                    w_run += g_pow * ev;
                    g_pow *= gamma;
                }
                // (d) 4 * t_0 reconstructed subtree root limbs on odd half via Basis((s << 3) | (l << 1) | 1).
                for &idx in &rblk.query_indices {
                    let s = idx >> can.subtree_height;
                    let pos = forest0_roots
                        .binary_search_by_key(&s, |&(sub_idx, _)| sub_idx)
                        .expect("queried leaf subtree root must exist in forest0_roots");
                    let limbs = digest_to_ext_limbs::<E>(&forest0_roots[pos].1);
                    for (l, &limb_val) in limbs.iter().enumerate() {
                        terms.push(DeferredTerm {
                            coeff: g_pow,
                            start_chal: chal_offset,
                            kind: DeferredKind::Basis((s << 3) | (l << 1) | 1),
                        });
                        w_run += g_pow * limb_val;
                        g_pow *= gamma;
                    }
                }
            } else {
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

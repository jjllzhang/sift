use crate::field::{ExtField, F, FieldError, K, verify_field_parameters};
use crate::hash::{Digest, HashBackend, compute_params_hash, params_id_from_hash};
use crate::merkle::{
    MerkleBlockProof, MerkleLeafColumns, MerkleTree, compute_sibling_positions,
    count_sibling_positions, verify_multiproofs_batch,
};
use crate::ntt::{encode_and_build_merkle_k, encode_table_f, eval_columns_k, horner_k_at_base};
use crate::plan::{Plan, PlanError};
use crate::poly::{
    DeferredKind, DeferredTerm, add_scaled_eqs, add_scaled_pows, dot_col_f, dot_col_k, eq_table,
    eval_deferred_direct, fold_f_to_k, fold_k, fresh_evals_f, fresh_evals_k, mle_k, mle_multi_f,
    mle_multi_k, slopes_f, slopes_k, sumcheck_quad_f, sumcheck_quad_k,
};
use crate::transcript::{MsgTag, StepTag, Transcript, TranscriptState};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::time::Instant;

#[derive(Debug, Clone)]
pub enum PcsError {
    Field(FieldError),
    Plan(PlanError),
    InvalidMessageLength { expected: usize, actual: usize },
    InvalidStatementLength { expected: usize, actual: usize },
    ProofParseError(String),
    MerkleVerificationFailed { block: usize, reason: &'static str },
    FinalCheckFailed(String),
    DirectEquationFailed { index: usize },
}

impl fmt::Display for PcsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PcsError::Field(e) => write!(f, "field error: {e}"),
            PcsError::Plan(e) => write!(f, "plan error: {e}"),
            PcsError::InvalidMessageLength { expected, actual } => {
                write!(
                    f,
                    "invalid message length: expected {expected}, got {actual}"
                )
            }
            PcsError::InvalidStatementLength { expected, actual } => {
                write!(f, "invalid point length: expected {expected}, got {actual}")
            }
            PcsError::ProofParseError(msg) => write!(f, "proof parse error: {msg}"),
            PcsError::MerkleVerificationFailed { block, reason } => {
                write!(f, "Merkle verification failed at block {block}: {reason}")
            }
            PcsError::FinalCheckFailed(msg) => write!(f, "final verification check failed: {msg}"),
            PcsError::DirectEquationFailed { index } => {
                write!(f, "direct terminal equation check failed at index {index}")
            }
        }
    }
}

impl std::error::Error for PcsError {}

impl From<FieldError> for PcsError {
    fn from(e: FieldError) -> Self {
        PcsError::Field(e)
    }
}

impl From<PlanError> for PcsError {
    fn from(e: PlanError) -> Self {
        PcsError::Plan(e)
    }
}

fn check_plan_ext<E: ExtField>(plan: &Plan) -> Result<(), PcsError> {
    if plan.ext != E::DEGREE {
        return Err(PcsError::Plan(PlanError(format!(
            "plan extension degree {} does not match field degree {}",
            plan.ext,
            E::DEGREE
        ))));
    }
    Ok(())
}

/// Public commitment cm = (R_0, (v_i^{(0)})_{i=1}^{h_0}).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Commitment<E: ExtField = K> {
    pub root: Digest,
    pub evals: Vec<E>,
}

impl Commitment<K> {
    pub fn expected_bytes(plan: &Plan) -> usize {
        Self::expected_bytes_ext(plan)
    }
}

impl<E: ExtField> Commitment<E> {
    pub fn expected_bytes_ext(plan: &Plan) -> usize {
        32 + E::BYTES * plan.steps[0].h
    }

    /// Canonical zero-framing serialization: 32-byte root followed by h_0 * E::BYTES LE elements.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + self.evals.len() * E::BYTES);
        out.extend_from_slice(&self.root);
        for &v in &self.evals {
            v.extend_le(&mut out);
        }
        out
    }

    pub fn from_bytes(plan: &Plan, bytes: &[u8]) -> Result<Self, PcsError> {
        check_plan_ext::<E>(plan)?;
        let expected = Self::expected_bytes_ext(plan);
        if bytes.len() != expected {
            return Err(PcsError::ProofParseError(format!(
                "commitment length mismatch: expected {expected}, got {}",
                bytes.len()
            )));
        }
        let mut root = [0u8; 32];
        root.copy_from_slice(&bytes[0..32]);
        let h0 = plan.steps[0].h;
        let mut evals = Vec::with_capacity(h0);
        for i in 0..h0 {
            let off = 32 + i * E::BYTES;
            evals.push(E::from_le_slice(&bytes[off..off + E::BYTES])?);
        }
        Ok(Self { root, evals })
    }
}

/// Private prover state produced by Commit and reused across Open calls.
pub struct ProverState<H: HashBackend, E: ExtField = K> {
    pub plan: Plan,
    pub params_hash: Digest,
    pub params_id: [u8; 8],
    pub message: Vec<F>,
    pub table0: Vec<F>,
    pub tree0: MerkleTree<H>,
    pub commit_link: Digest,
    pub init_points: Vec<Vec<E>>,
    pub commit_transcript: TranscriptState,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldRoundMsg<E: ExtField = K> {
    pub h0: E,
    pub h2: E,
    pub slopes: Vec<E>,
    pub fresh_pairs: Vec<(E, E)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockMsg<E: ExtField = K> {
    /// None for block 0 (stored in Commitment); Some(R_iota) for iota >= 1.
    pub root: Option<Digest>,
    /// Empty for block 0 (stored in Commitment); h_iota elements for iota >= 1.
    pub init_evals: Vec<E>,
    pub folds: Vec<FoldRoundMsg<E>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockOpening<E: ExtField = K> {
    Base {
        columns: Vec<Vec<F>>,
        siblings: Vec<Digest>,
    },
    Ext {
        columns: Vec<Vec<E>>,
        siblings: Vec<Digest>,
    },
}

/// Opening proof pi (direct terminal verification: explicit terminal_g in E^{2^{z_f}},
/// no terminal sumcheck messages).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Proof<E: ExtField = K> {
    pub blocks: Vec<BlockMsg<E>>,
    pub terminal_g: Vec<E>,
    pub openings: Vec<BlockOpening<E>>,
}

impl<E: ExtField> Proof<E> {
    /// Canonical zero-framing serialization matching the analytic communication cost model byte-for-byte.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(200 * 1024);
        for blk in &self.blocks {
            if let Some(root) = &blk.root {
                out.extend_from_slice(root);
            }
            for &v in &blk.init_evals {
                v.extend_le(&mut out);
            }
            for fold in &blk.folds {
                fold.h0.extend_le(&mut out);
                fold.h2.extend_le(&mut out);
                for &s in &fold.slopes {
                    s.extend_le(&mut out);
                }
                for &(p0, p1) in &fold.fresh_pairs {
                    p0.extend_le(&mut out);
                    p1.extend_le(&mut out);
                }
            }
        }
        for &g in &self.terminal_g {
            g.extend_le(&mut out);
        }
        for opening in &self.openings {
            match opening {
                BlockOpening::Base { columns, siblings } => {
                    for col in columns {
                        for &v in col {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    for sib in siblings {
                        out.extend_from_slice(sib);
                    }
                }
                BlockOpening::Ext { columns, siblings } => {
                    for col in columns {
                        for &v in col {
                            v.extend_le(&mut out);
                        }
                    }
                    for sib in siblings {
                        out.extend_from_slice(sib);
                    }
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitMetrics {
    pub encoding_ms: f64,
    pub merkle_ms: f64,
    pub initial_eval_ms: f64,
    pub total_ms: f64,
    pub commit_bytes: usize,
    pub commit_fs_requests: u64,
    pub commit_compressed_draws: u64,
    pub commit_link_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenMetrics {
    pub folds_ms: f64,
    pub sumcheck_ms: f64,
    pub reencoding_ms: f64,
    pub reencoding_ntt_ms: f64,
    pub reencoding_merkle_ms: f64,
    pub reencoding_eval_ms: f64,
    pub multiproof_ms: f64,
    pub total_ms: f64,
    pub proof_bytes: usize,
    pub total_comm_bytes: usize,
    pub open_fs_requests: u64,
    pub total_compressed_draws: u64,
    pub total_shift_bits: u64,
    pub final_round_index: u32,
    pub final_link_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyMetrics {
    pub parse_and_transcript_ms: f64,
    pub merkle_verify_ms: f64,
    pub domain_ops_ms: f64,
    pub total_ms: f64,
    pub merkle_leaf_hashes: u64,
    pub merkle_internal_hashes: u64,
    pub merkle_total_nodes: u64,
    pub merkle_total_perms: u64,
    pub fs_requests: u64,
    pub fs_hash_calls: u64,
    pub fs_perms: u64,
    pub total_verifier_hashes: u64,
    pub total_verifier_perms: u64,
    pub total_compressed_draws: u64,
    pub total_shift_bits: u64,
    pub unique_leaves_per_block: Vec<usize>,
    pub siblings_per_block: Vec<usize>,
    pub final_round_index: u32,
    pub final_link_hex: String,
}

fn hex_digest(d: &Digest) -> String {
    let mut s = String::with_capacity(64);
    for &b in d {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

enum CurMessage<'a, E: ExtField> {
    Base(&'a [F]),
    Ext(Vec<E>),
}

enum OwnedTable<H: HashBackend, E: ExtField> {
    Borrowed0,
    OwnedExt {
        /// Folded message `M^{(iota)}` of length `2^{d_iota}` (kept instead of the 48-96 GiB table;
        /// queried columns and height-0 siblings are recomputed on demand via `eval_columns_k`).
        message: Vec<E>,
        b: usize,
        r: usize,
        tree: MerkleTree<H>,
    },
}

/// Commit(plan, M) over the default quadratic extension K = K2.
pub fn commit<H: HashBackend>(
    plan: &Plan,
    message: Vec<F>,
) -> Result<(Commitment<K>, ProverState<H, K>, CommitMetrics), PcsError> {
    commit_ext::<H, K>(plan, message)
}

/// Commit(plan, M) over any static-dispatch extension field E (K2 or K3):
/// base-field RS encoding, Merkle root R_0, CommitSeed sampling, initial h_0 MLEs.
pub fn commit_ext<H: HashBackend, E: ExtField>(
    plan: &Plan,
    message: Vec<F>,
) -> Result<(Commitment<E>, ProverState<H, E>, CommitMetrics), PcsError> {
    let t_total = Instant::now();
    verify_field_parameters()?;
    plan.validate()?;
    check_plan_ext::<E>(plan)?;
    let expected_len = 1usize << plan.d;
    if message.len() != expected_len {
        return Err(PcsError::InvalidMessageLength {
            expected: expected_len,
            actual: message.len(),
        });
    }

    let params_hash = compute_params_hash::<H>(plan);
    let params_id = params_id_from_hash(&params_hash);
    let step0 = &plan.steps[0];

    // 1. Base-field RS encoding U^{(0)}.
    let t_enc = Instant::now();
    let table0 = encode_table_f(&message, step0.b, step0.r);
    let encoding_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

    // 2. Binary Merkle tree on U^{(0)}.
    let t_merkle = Instant::now();
    let tree0 = MerkleTree::<H>::build_f(0, params_id, &table0, step0.width());
    let root0 = tree0.root();
    let merkle_ms = t_merkle.elapsed().as_secs_f64() * 1000.0;

    // 3. CommitSeed FS sampling + initial h_0 MLE evaluations.
    let t_eval = Instant::now();
    let mut transcript = Transcript::<H>::new(params_hash);
    transcript.set_parallel(true);
    transcript.absorb_root(&root0);
    let init_points: Vec<Vec<E>> = transcript.sample_power_group_points(
        StepTag::CommitSeed,
        step0.h,
        step0.d,
        step0.groups,
    )?;
    let evals = mle_multi_f(&message, &init_points);
    let initial_eval_ms = t_eval.elapsed().as_secs_f64() * 1000.0;

    let commit_transcript = transcript.state();
    let cm = Commitment { root: root0, evals };
    let commit_bytes = cm.to_bytes().len();
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let metrics = CommitMetrics {
        encoding_ms,
        merkle_ms,
        initial_eval_ms,
        total_ms,
        commit_bytes,
        commit_fs_requests: commit_transcript.fs_requests,
        commit_compressed_draws: commit_transcript.field_draws_compressed,
        commit_link_hex: hex_digest(&commit_transcript.prev_link),
    };

    let state = ProverState {
        plan: plan.clone(),
        params_hash,
        params_id,
        message,
        table0,
        tree0,
        commit_link: commit_transcript.prev_link,
        init_points,
        commit_transcript,
    };

    Ok((cm, state, metrics))
}

/// Open(plan, cm, st, z, y) over the default quadratic extension K = K2.
pub fn open<H: HashBackend>(
    cm: &Commitment<K>,
    st: &ProverState<H, K>,
    z: &[K],
    y: K,
) -> Result<(Proof<K>, Vec<u8>, OpenMetrics), PcsError> {
    open_ext::<H, K>(cm, st, z, y)
}

/// Open(plan, cm, st, z, y) over any static-dispatch extension field E (K2 or K3):
/// executes the Sift opening IOR with direct terminal verification.
pub fn open_ext<H: HashBackend, E: ExtField>(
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

    let mut transcript = Transcript::<H>::from_commit_link(st.params_hash, st.commit_link);
    // Bind complete commitment and opening statement (z, y) before first opening coin request.
    transcript.absorb_root(&cm.root);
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

    // Track per-block root/init_evals produced at the previous shift transition.
    let mut next_block_root: Option<Digest> = None;
    let mut next_block_init_evals: Vec<E> = Vec::new();

    for (blk_idx, step) in plan.steps.iter().enumerate() {
        let mut fold_msgs = Vec::with_capacity(step.b);
        let mut block_rs = Vec::with_capacity(step.b);

        for fold_idx in 0..step.b {
            let cur_d = step.d - fold_idx;

            // 1. Sumcheck quadratic coefficients (H_0, H_2).
            let t_sc = Instant::now();
            let (h0, h2) = match &cur_msg {
                CurMessage::Base(m) => sumcheck_quad_f(m, &w_vec),
                CurMessage::Ext(m) => sumcheck_quad_k(m, &w_vec),
            };
            sumcheck_ms += t_sc.elapsed().as_secs_f64() * 1000.0;

            // 2. Persistent slopes.
            let t_fold = Instant::now();
            let suffixes: Vec<&[E]> = pins.iter().map(|(a, _)| &a[1..]).collect();
            let slopes = match &cur_msg {
                CurMessage::Base(m) => slopes_f(m, &suffixes),
                CurMessage::Ext(m) => slopes_k(m, &suffixes),
            };

            transcript.absorb_quad(h0, h2);
            transcript.absorb_k_slice(MsgTag::Slopes, &slopes);

            // 3. Fresh evaluation round (c > 0 route only).
            let (fresh_points, fresh_pairs) = if step.kind.has_fresh_evals() {
                let ng = plan.fresh_groups_for_dim(step, cur_d - 1)?;
                let q_pts: Vec<Vec<E>> = transcript.sample_power_group_points(
                    StepTag::FoldFreshPoints,
                    step.c,
                    cur_d - 1,
                    ng,
                )?;
                let pairs = match &cur_msg {
                    CurMessage::Base(m) => fresh_evals_f(m, &q_pts),
                    CurMessage::Ext(m) => fresh_evals_k(m, &q_pts),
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

            let next_msg_vec = match &cur_msg {
                CurMessage::Base(m) => fold_f_to_k(m, beta),
                CurMessage::Ext(m) => fold_k(m, beta),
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
                    let y_m = E::lerp(p0, p1, beta);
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

        let cur_m_slice: &[E] = match &cur_msg {
            CurMessage::Ext(v) => v,
            CurMessage::Base(_) => unreachable!("at least one fold executes per block"),
        };

        let log_n = step.log_n();
        let omega_n = F::two_adic_root_of_unity(log_n as u32)?;

        if blk_idx + 1 < num_blocks {
            // Rate-switch sub-IOR (IOR_shift): fix U^{(blk_idx+1)} and h_{blk_idx+1} BEFORE shift queries.
            let next_step = &plan.steps[blk_idx + 1];

            let (next_tree, blk_ntt_ms, blk_mk_ms) = encode_and_build_merkle_k::<H, E>(
                (blk_idx + 1) as u8,
                st.params_id,
                cur_m_slice,
                next_step.b,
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
            let new_evals = mle_multi_k(cur_m_slice, &new_points);
            transcript.absorb_k_slice(MsgTag::EvalVec, &new_evals);
            reencoding_eval_ms += t_ev.elapsed().as_secs_f64() * 1000.0;

            next_block_root = Some(next_root);
            next_block_init_evals = new_evals.clone();

            // Sample shift queries into OLD table U^{(blk_idx)}.
            let t_mp = Instant::now();
            let query_indices =
                transcript.sample_dyadic_indices(StepTag::ShiftQueries, log_n, step.t);
            let (opening, folded_vals) = extract_opening_and_fold(
                &cur_table,
                &st.table0,
                &st.tree0,
                step.width(),
                &block_rs,
                &query_indices,
            );
            openings_out.push(opening);
            multiproof_ms += t_mp.elapsed().as_secs_f64() * 1000.0;

            // Replace old block state and recycle its MerkleTree backing buffer for the next
            // rate-switch block (if another non-terminal rate-switch follows).
            let prev_table = std::mem::replace(
                &mut cur_table,
                OwnedTable::OwnedExt {
                    message: cur_m_slice.to_vec(),
                    b: next_step.b,
                    r: next_step.r,
                    tree: next_tree,
                },
            );
            if let OwnedTable::OwnedExt { tree, .. } = prev_table
                && blk_idx + 2 < num_blocks
            {
                spare_tree_nodes = Some(tree.into_nodes());
            }

            // Batch [old_pins, shift_queries (1..=t)].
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
                    .map(|(idx, coeff)| (coeff, omega_n.pow(idx as u64)))
                    .collect();
                add_scaled_pows(&mut w_vec, &pow_terms);
            }

            pins = new_points.into_iter().zip(new_evals).collect();
            folds_ms += t_batch.elapsed().as_secs_f64() * 1000.0;
        } else {
            // Direct terminal sub-IOR (IOR_term): send explicit terminal vector g in E^{2^{z_f}}
            // BEFORE terminal shift queries; verifier checks all MLE/Horner/deferred equations directly
            // with zero terminal sumcheck messages, zero terminal batching, and zero 2/Q error terms.
            let terminal_g = cur_m_slice.to_vec();
            debug_assert_eq!(terminal_g.len(), 1usize << plan.z);
            transcript.absorb_k_slice(MsgTag::TerminalVec, &terminal_g);

            let t_mp = Instant::now();
            let query_indices =
                transcript.sample_dyadic_indices(StepTag::TermQueries, log_n, step.t);
            let opening = extract_opening_only(
                &cur_table,
                &st.table0,
                &st.tree0,
                step.width(),
                &query_indices,
            );
            openings_out.push(opening);
            // Drop last owned table immediately.
            drop(cur_table);
            multiproof_ms += t_mp.elapsed().as_secs_f64() * 1000.0;

            let proof = Proof {
                blocks: blocks_out,
                terminal_g,
                openings: openings_out,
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

fn extract_ext_opening_ondemand<H: HashBackend, E: ExtField>(
    message: &[E],
    b: usize,
    r: usize,
    tree: &MerkleTree<H>,
    unique: &[usize],
) -> (Vec<Vec<E>>, Vec<Digest>) {
    let positions = compute_sibling_positions(tree.log_n, unique);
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

fn extract_opening_only<H: HashBackend, E: ExtField>(
    cur_table: &OwnedTable<H, E>,
    table0: &[F],
    tree0: &MerkleTree<H>,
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
    }
}

fn extract_opening_and_fold<H: HashBackend, E: ExtField>(
    cur_table: &OwnedTable<H, E>,
    table0: &[F],
    tree0: &MerkleTree<H>,
    width: usize,
    block_rs: &[E],
    query_indices: &[usize],
) -> (BlockOpening<E>, Vec<E>) {
    let mut unique = query_indices.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let rs_weights = eq_table(block_rs);

    match cur_table {
        OwnedTable::Borrowed0 => {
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
    }
}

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
        debug_assert!(rem.is_empty());
        Ok(chunks)
    }

    fn read_f(&mut self) -> Result<F, PcsError> {
        let s = self.read_slice(F::BYTES)?;
        Ok(F::from_le_slice(s)?)
    }

    fn read_k<E: ExtField>(&mut self) -> Result<E, PcsError> {
        let s = self.read_slice(E::BYTES)?;
        Ok(E::from_le_slice(s)?)
    }

    fn read_k_vec<E: ExtField>(&mut self, count: usize) -> Result<Vec<E>, PcsError> {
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

struct RecordedFold<E: ExtField> {
    h0: E,
    h2: E,
    slopes: Vec<E>,
    fresh_points: Vec<Vec<E>>,
    fresh_pairs: Vec<(E, E)>,
    beta: E,
    gamma_fresh: Option<E>,
}

struct RecordedBlock<E: ExtField> {
    root: Digest,
    init_points: Vec<Vec<E>>,
    init_evals: Vec<E>,
    folds: Vec<RecordedFold<E>>,
    query_indices: Vec<usize>,
    unique_leaves: Vec<usize>,
    gamma_shift: Option<E>,
}

/// Verify(plan, cm_bytes, z, y, proof_bytes) over the default quadratic extension K = K2.
pub fn verify_bytes<H: HashBackend>(
    plan: &Plan,
    cm_bytes: &[u8],
    z: &[K],
    y: K,
    proof_bytes: &[u8],
    parallel: bool,
) -> Result<VerifyMetrics, PcsError> {
    verify_bytes_ext::<H, K>(plan, cm_bytes, z, y, proof_bytes, parallel)
}

/// Verify(plan, cm_bytes, z, y, proof_bytes) over any static-dispatch extension field E (K2 or K3)
/// with full canonical proof parsing, predecessor-linked Fiat-Shamir replay, deduplicated Merkle
/// verification, and direct terminal verification of all retained OOD MLEs, final shift Horner
/// equations, and deferred running constraint against explicit g.
pub fn verify_bytes_ext<H: HashBackend, E: ExtField>(
    plan: &Plan,
    cm_bytes: &[u8],
    z: &[E],
    y: E,
    proof_bytes: &[u8],
    parallel: bool,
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
    transcript.set_parallel(parallel);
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

    // Parse deferred Merkle multiproofs using exact derived leaf and sibling counts.
    // Columns are stored flat (1 allocation per block instead of 1 per leaf), and siblings
    // borrow zero-copy `&[Digest]` slices directly from `proof_bytes`.
    enum ParsedOpening<'a, E: ExtField> {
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
    let merkle_work = verify_multiproofs_batch::<H, E>(params_id, &merkle_blocks, parallel)
        .map_err(|(block, reason)| PcsError::MerkleVerificationFailed { block, reason })?;
    let merkle_verify_ms = t_merkle.elapsed().as_secs_f64() * 1000.0;

    // Phase 3: Domain operations — fold verified columns, replay w_run & pins,
    // and directly verify all terminal MLE, Horner, and deferred equations against explicit g.
    let t_dom = Instant::now();
    let mut block_folded_queries: Vec<Vec<E>> = Vec::with_capacity(num_blocks);
    for (blk_idx, rblk) in recorded_blocks.iter().enumerate() {
        let rs: Vec<E> = rblk.folds.iter().map(|f| f.beta).collect();
        let rs_weights = eq_table(&rs);
        let unique_folded: Vec<E> = match &parsed_openings[blk_idx] {
            ParsedOpening::Base { columns, width, .. } => columns
                .chunks_exact(*width)
                .map(|col| dot_col_f(col, &rs_weights))
                .collect(),
            ParsedOpening::Ext { columns, width, .. } => columns
                .chunks_exact(*width)
                .map(|col| dot_col_k(col, &rs_weights))
                .collect(),
        };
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
                    let y_m = E::lerp(p0, p1, rf.beta);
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

        let omega_n = F::two_adic_root_of_unity(step.log_n() as u32)?;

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
                let x = omega_n.pow(idx as u64);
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
            // Direct terminal check against explicit g in E^{2^{z_f}}:
            // 1. All retained OOD evaluations g~(a_i) == v_i
            // 2. All t_{M-1} final shift equations Horner(g, x_j) == u(x_j)
            // 3. Deferred running constraint <g, W_M> == w_run
            let check_direct_equations = || -> Result<(), PcsError> {
                let mut eq_idx = 0usize;
                for (a, v) in &pins {
                    if mle_k(&terminal_g, a) != *v {
                        return Err(PcsError::DirectEquationFailed { index: eq_idx });
                    }
                    eq_idx += 1;
                }
                for (q_pos, &idx) in rblk.query_indices.iter().enumerate() {
                    let x = omega_n.pow(idx as u64);
                    let u_val = block_folded_queries[blk_idx][q_pos];
                    if horner_k_at_base(&terminal_g, x) != u_val {
                        return Err(PcsError::DirectEquationFailed { index: eq_idx });
                    }
                    eq_idx += 1;
                }
                Ok(())
            };

            let (direct_res, expected) = if parallel && terms.len() >= 32 {
                // Overlap direct terminal MLE/Horner checks with deferred-term evaluation in one
                // Rayon fork-join region while preserving DirectEquationFailed error priority.
                rayon::join(check_direct_equations, || {
                    eval_deferred_direct(&terms, &all_challenges, &terminal_g, true)
                })
            } else {
                (
                    check_direct_equations(),
                    eval_deferred_direct(&terms, &all_challenges, &terminal_g, false),
                )
            };
            direct_res?;
            if expected != w_run {
                return Err(PcsError::FinalCheckFailed(format!(
                    "direct deferred check failed ({:?} != {:?})",
                    expected, w_run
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

//! Base-field Reed-Solomon commitment phase for Sift.

use crate::algebra::field::{ExtField, F, K, verify_field_parameters};
use crate::algebra::ntt::encode_table_f;
use crate::algebra::poly::mle_multi_f;
use crate::hash::{HashBackend, compute_params_hash, params_id_from_hash};
use crate::merkle::MerkleTree;
use crate::sift::params::Plan;
use crate::sift::proof::{
    CommitMetrics, Commitment, PcsError, ProverState, check_plan_ext, hex_digest,
};
use crate::transcript::{StepTag, Transcript};
use std::time::Instant;

/// Commit to a base-field multilinear witness over the default quadratic extension `K = K2`.
pub fn commit<H: HashBackend>(
    plan: &Plan,
    message: Vec<F>,
) -> Result<(Commitment<K>, ProverState<H, K>, CommitMetrics), PcsError> {
    commit_ext::<H, K>(plan, message)
}

/// Commit to a base-field multilinear witness over extension field `E` (`K2` or `K3`):
/// base-field RS encoding, Merkle root `R_0`, `CommitSeed` sampling, and initial `h_0` MLEs.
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
    transcript.set_parallel(cfg!(feature = "parallel"));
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

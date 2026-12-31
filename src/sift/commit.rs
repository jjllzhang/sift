//! Base-field Reed-Solomon commitment phase for Sift (standard tree and Canopy forest).

use crate::algebra::field::{
    ExtensionField, F, Goldilocks, K, digest_to_ext_limbs, verify_field_parameters,
};
use crate::algebra::ntt::{encode_and_build_merkle_k, encode_table_f};
use crate::algebra::poly::{mle_multi_f, mle_multi_k};
use crate::hash::{
    Digest, HashBackend, TREE_IDX_CANOPY_Y, compute_params_hash, params_id_from_hash,
};
use crate::merkle::MerkleTree;
use crate::sift::params::Plan;
use crate::sift::proof::{
    CanopyProverState, CommitMetrics, Commitment, PcsError, ProverState, check_plan_ext, hex_digest,
};
use crate::transcript::{MsgTag, StepTag, Transcript};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::time::Instant;

/// Pack `2^(a-2)` 256-bit subtree roots into `Z in E^{2^a}` (4 limbs per digest).
fn pack_subtree_roots_to_z<E: ExtensionField<Goldilocks>>(subroots: &[Digest]) -> Vec<E> {
    let mut z_vec = vec![E::ZERO; subroots.len() * 4];
    #[cfg(feature = "parallel")]
    if subroots.len() >= 1024 {
        z_vec
            .par_chunks_exact_mut(4)
            .zip(subroots.par_iter())
            .for_each(|(dst, digest)| {
                let limbs = digest_to_ext_limbs::<E>(digest);
                dst.copy_from_slice(&limbs);
            });
        return z_vec;
    }
    for (dst, digest) in z_vec.as_chunks_mut::<4>().0.iter_mut().zip(subroots.iter()) {
        let limbs = digest_to_ext_limbs::<E>(digest);
        dst.copy_from_slice(&limbs);
    }
    z_vec
}

/// Commit to a base-field multilinear witness over the default quadratic extension `K = K2`.
pub fn commit<H: HashBackend>(
    plan: &Plan,
    message: Vec<F>,
) -> Result<(Commitment<K>, ProverState<H, K>, CommitMetrics), PcsError> {
    commit_ext::<H, K>(plan, message)
}

/// Commit to a base-field multilinear witness over extension field `E` (`K2` or `K3`):
/// base-field RS encoding, Merkle tree (or Canopy subtree forest + streaming auxiliary `Y` tree),
/// FS seed sampling, and initial MLE evaluations.
pub fn commit_ext<H: HashBackend, E: ExtensionField<Goldilocks>>(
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
    let mut encoding_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

    if let Some(can) = &plan.canopy {
        // 2a. Canopy block-0 subtree forest + Z packing + streaming auxiliary tree Y = Enc_1(Z).
        let t_merkle = Instant::now();
        let tree0 = MerkleTree::<H>::build_f_forest(
            0,
            params_id,
            &table0,
            step0.width(),
            can.subtree_height,
        );
        let z_vec = pack_subtree_roots_to_z::<E>(tree0.subtree_roots());
        let mut merkle_ms = t_merkle.elapsed().as_secs_f64() * 1000.0;

        let step1 = &plan.steps[1];
        let (tree_y, y_ntt_ms, y_mk_ms) = encode_and_build_merkle_k::<H, E>(
            TREE_IDX_CANOPY_Y,
            params_id,
            &z_vec,
            step1.physical_b(),
            step1.r,
            None,
        );
        encoding_ms += y_ntt_ms;
        merkle_ms += y_mk_ms;
        let root_y = tree_y.root();

        // 3a. Early Z OOD evaluations followed by CommitSeed initial h_0 MLE evaluations.
        let t_eval = Instant::now();
        let mut transcript = Transcript::<H>::new(params_hash);
        transcript.absorb_root(&root_y);
        let a = step0.d - step0.b;
        let early_points: Vec<Vec<E>> = transcript.sample_power_group_points(
            StepTag::CanopyEarlySeed,
            can.h_z,
            a,
            can.z_groups,
        )?;
        let early_evals = mle_multi_k(&z_vec, &early_points);
        transcript.absorb_k_slice(MsgTag::EarlyEvalVec, &early_evals);

        let init_points: Vec<Vec<E>> = transcript.sample_power_group_points(
            StepTag::CommitSeed,
            step0.h,
            step0.d,
            step0.groups,
        )?;
        let evals = mle_multi_f(&message, &init_points);
        let initial_eval_ms = t_eval.elapsed().as_secs_f64() * 1000.0;

        let commit_transcript = transcript.state();
        let cm = Commitment {
            root: root_y,
            early_evals,
            evals,
        };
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
            canopy: Some(CanopyProverState {
                z_vec,
                tree_y,
                early_points,
            }),
        };

        return Ok((cm, state, metrics));
    }

    // 2b. Standard binary Merkle tree on U^{(0)}.
    let t_merkle = Instant::now();
    let tree0 = MerkleTree::<H>::build_f(0, params_id, &table0, step0.width());
    let root0 = tree0.root();
    let merkle_ms = t_merkle.elapsed().as_secs_f64() * 1000.0;

    // 3b. CommitSeed FS sampling + initial h_0 MLE evaluations.
    let t_eval = Instant::now();
    let mut transcript = Transcript::<H>::new(params_hash);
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
    let cm = Commitment {
        root: root0,
        early_evals: Vec::new(),
        evals,
    };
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
        canopy: None,
    };

    Ok((cm, state, metrics))
}

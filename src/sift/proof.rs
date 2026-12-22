//! Commitment, proof, error, and instrumentation types for Sift.

use crate::algebra::field::{ExtField, F, FieldError, K};
use crate::hash::{Digest, HashBackend};
use crate::merkle::MerkleTree;
use crate::sift::params::{Plan, PlanError};
use crate::transcript::TranscriptState;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Errors returned by Sift commit, open, or verify routines.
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
            Self::Field(e) => write!(f, "field error: {e}"),
            Self::Plan(e) => write!(f, "plan error: {e}"),
            Self::InvalidMessageLength { expected, actual } => {
                write!(
                    f,
                    "invalid message length: expected {expected}, got {actual}"
                )
            }
            Self::InvalidStatementLength { expected, actual } => {
                write!(f, "invalid point length: expected {expected}, got {actual}")
            }
            Self::ProofParseError(msg) => write!(f, "proof parse error: {msg}"),
            Self::MerkleVerificationFailed { block, reason } => {
                write!(f, "Merkle verification failed at block {block}: {reason}")
            }
            Self::FinalCheckFailed(msg) => write!(f, "final verification check failed: {msg}"),
            Self::DirectEquationFailed { index } => {
                write!(f, "direct terminal equation check failed at index {index}")
            }
        }
    }
}

impl std::error::Error for PcsError {}

impl From<FieldError> for PcsError {
    fn from(e: FieldError) -> Self {
        Self::Field(e)
    }
}

impl From<PlanError> for PcsError {
    fn from(e: PlanError) -> Self {
        Self::Plan(e)
    }
}

pub(crate) fn check_plan_ext<E: ExtField>(plan: &Plan) -> Result<(), PcsError> {
    if plan.ext != E::DEGREE {
        return Err(PcsError::Plan(PlanError(format!(
            "plan extension degree {} does not match field degree {}",
            plan.ext,
            E::DEGREE
        ))));
    }
    Ok(())
}

pub(crate) fn hex_digest(d: &Digest) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(64);
    for &b in d {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Public commitment `cm = (R_0, (v_i^{(0)})_{i=1}^{h_0})`.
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

    /// Canonical zero-framing serialization: 32-byte root followed by `h_0 * E::BYTES` LE elements.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + self.evals.len() * E::BYTES);
        out.extend_from_slice(&self.root);
        for &v in &self.evals {
            v.extend_le(&mut out);
        }
        out
    }

    /// Parse and canonical-check a serialized commitment.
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

/// Private prover state produced by `commit` and reused across `open` calls.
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
    /// `None` for block 0 (stored in `Commitment`); `Some(R_iota)` for `iota >= 1`.
    pub root: Option<Digest>,
    /// Empty for block 0 (stored in `Commitment`); `h_iota` elements for `iota >= 1`.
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

/// Opening proof `pi` (direct terminal verification against explicit `terminal_g in E^{2^z}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Proof<E: ExtField = K> {
    pub blocks: Vec<BlockMsg<E>>,
    pub terminal_g: Vec<E>,
    pub openings: Vec<BlockOpening<E>>,
}

impl<E: ExtField> Proof<E> {
    /// Canonical zero-framing serialization matching the analytic communication cost model.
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

/// Timing and transcript statistics returned by `commit_with_metrics`.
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

/// Timing and transcript statistics returned by `open_with_metrics`.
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

/// Timing, hash-count, and transcript statistics returned by verification.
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

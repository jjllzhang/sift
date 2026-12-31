//! Commitment, proof, error, and instrumentation types for Sift.

use crate::algebra::field::{
    BASE_BYTES, ExtensionField, F, FieldError, Goldilocks, K, ext_bytes, ext_extend_le,
    ext_from_le_slice, f_to_le_bytes,
};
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

pub(crate) fn check_plan_ext<E: ExtensionField<Goldilocks>>(plan: &Plan) -> Result<(), PcsError> {
    if plan.ext != E::DIMENSION {
        return Err(PcsError::Plan(PlanError(format!(
            "plan extension degree {} does not match field degree {}",
            plan.ext,
            E::DIMENSION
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

/// Public commitment `cm = (R_0, (v_i^{(0)})_{i=1}^{h_0})` (or for Canopy,
/// `(R_Y, (v_j^{(Z)})_{j=1}^{h_Z}, (v_i^{(0)})_{i=1}^{h_0})`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Commitment<E: ExtensionField<Goldilocks> = K> {
    pub root: Digest,
    /// Early OOD evaluations on `Z` (empty for non-Canopy plans, length `h_Z` for Canopy).
    pub early_evals: Vec<E>,
    pub evals: Vec<E>,
}

impl Commitment<K> {
    pub fn expected_bytes(plan: &Plan) -> usize {
        Self::expected_bytes_ext(plan)
    }
}

impl<E: ExtensionField<Goldilocks>> Commitment<E> {
    pub fn expected_bytes_ext(plan: &Plan) -> usize {
        let h_z = plan.canopy.as_ref().map_or(0, |c| c.h_z);
        32 + ext_bytes::<E>() * (h_z + plan.steps[0].h)
    }

    /// Canonical zero-framing serialization: 32-byte root followed by `early_evals` (Canopy)
    /// and `h_0` LE elements.
    pub fn to_bytes(&self) -> Vec<u8> {
        let eb = ext_bytes::<E>();
        let mut out = Vec::with_capacity(32 + (self.early_evals.len() + self.evals.len()) * eb);
        out.extend_from_slice(&self.root);
        for &v in &self.early_evals {
            ext_extend_le(v, &mut out);
        }
        for &v in &self.evals {
            ext_extend_le(v, &mut out);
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
        let h_z = plan.canopy.as_ref().map_or(0, |c| c.h_z);
        let h0 = plan.steps[0].h;
        let eb = ext_bytes::<E>();
        let mut early_evals = Vec::with_capacity(h_z);
        for i in 0..h_z {
            let off = 32 + i * eb;
            early_evals.push(ext_from_le_slice::<E>(&bytes[off..off + eb])?);
        }
        let evals_base = 32 + h_z * eb;
        let mut evals = Vec::with_capacity(h0);
        for i in 0..h0 {
            let off = evals_base + i * eb;
            evals.push(ext_from_le_slice::<E>(&bytes[off..off + eb])?);
        }
        Ok(Self {
            root,
            early_evals,
            evals,
        })
    }
}

/// Extra private prover state retained across openings for `Sift* with Canopy`.
pub struct CanopyProverState<H: HashBackend, E: ExtensionField<Goldilocks> = K> {
    pub z_vec: Vec<E>,
    pub tree_y: MerkleTree<H>,
    pub early_points: Vec<Vec<E>>,
}

/// Private prover state produced by `commit` and reused across `open` calls.
pub struct ProverState<H: HashBackend, E: ExtensionField<Goldilocks> = K> {
    pub plan: Plan,
    pub params_hash: Digest,
    pub params_id: [u8; 8],
    pub message: Vec<F>,
    pub table0: Vec<F>,
    pub tree0: MerkleTree<H>,
    pub commit_link: Digest,
    pub init_points: Vec<Vec<E>>,
    pub commit_transcript: TranscriptState,
    pub canopy: Option<CanopyProverState<H, E>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldRoundMsg<E: ExtensionField<Goldilocks> = K> {
    pub h0: E,
    pub h2: E,
    pub slopes: Vec<E>,
    pub fresh_pairs: Vec<(E, E)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockMsg<E: ExtensionField<Goldilocks> = K> {
    /// `None` for block 0 (stored in `Commitment`); `Some(R_iota)` for `iota >= 1`.
    pub root: Option<Digest>,
    /// Empty for block 0 (stored in `Commitment`); `h_iota` elements for `iota >= 1`.
    pub init_evals: Vec<E>,
    pub folds: Vec<FoldRoundMsg<E>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockOpening<E: ExtensionField<Goldilocks> = K> {
    Base {
        columns: Vec<Vec<F>>,
        siblings: Vec<Digest>,
    },
    Ext {
        columns: Vec<Vec<E>>,
        siblings: Vec<Digest>,
    },
    DualExt {
        columns_g: Vec<Vec<E>>,
        siblings_g: Vec<Digest>,
        columns_y: Vec<Vec<E>>,
        siblings_y: Vec<Digest>,
    },
}

impl<E: ExtensionField<Goldilocks>> BlockOpening<E> {
    /// Exact canonical byte length of this opening (zero framing).
    pub fn serialized_len(&self) -> usize {
        let eb = ext_bytes::<E>();
        match self {
            Self::Base { columns, siblings } => {
                let elems: usize = columns.iter().map(Vec::len).sum();
                elems * BASE_BYTES + siblings.len() * 32
            }
            Self::Ext { columns, siblings } => {
                let elems: usize = columns.iter().map(Vec::len).sum();
                elems * eb + siblings.len() * 32
            }
            Self::DualExt {
                columns_g,
                siblings_g,
                columns_y,
                siblings_y,
            } => {
                let elems_g: usize = columns_g.iter().map(Vec::len).sum();
                let elems_y: usize = columns_y.iter().map(Vec::len).sum();
                (elems_g + elems_y) * eb + (siblings_g.len() + siblings_y.len()) * 32
            }
        }
    }

    /// Append this opening's canonical zero-framing bytes to `out`.
    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        match self {
            Self::Base { columns, siblings } => {
                for col in columns {
                    for &v in col {
                        out.extend_from_slice(&f_to_le_bytes(v));
                    }
                }
                for sib in siblings {
                    out.extend_from_slice(sib);
                }
            }
            Self::Ext { columns, siblings } => {
                for col in columns {
                    for &v in col {
                        ext_extend_le(v, out);
                    }
                }
                for sib in siblings {
                    out.extend_from_slice(sib);
                }
            }
            Self::DualExt {
                columns_g,
                siblings_g,
                columns_y,
                siblings_y,
            } => {
                for col in columns_g {
                    for &v in col {
                        ext_extend_le(v, out);
                    }
                }
                for sib in siblings_g {
                    out.extend_from_slice(sib);
                }
                for col in columns_y {
                    for &v in col {
                        ext_extend_le(v, out);
                    }
                }
                for sib in siblings_y {
                    out.extend_from_slice(sib);
                }
            }
        }
    }
}

/// Opening proof `pi` (direct terminal verification against explicit `terminal_g in E^{2^z}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Proof<E: ExtensionField<Goldilocks> = K> {
    pub blocks: Vec<BlockMsg<E>>,
    pub terminal_g: Vec<E>,
    pub openings: Vec<BlockOpening<E>>,
    /// When `true`, serialize openings in strict interaction chronological order
    /// (`folds || next_root || next_init_evals || opening[i]`).
    pub authenticated_shift_fs: bool,
}

impl<E: ExtensionField<Goldilocks>> Proof<E> {
    /// Canonical zero-framing serialization matching the analytic communication cost model.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(200 * 1024);
        if self.authenticated_shift_fs {
            debug_assert_eq!(self.blocks.len(), self.openings.len());
            let num_blocks = self.blocks.len();
            for blk_idx in 0..num_blocks {
                for fold in &self.blocks[blk_idx].folds {
                    ext_extend_le(fold.h0, &mut out);
                    ext_extend_le(fold.h2, &mut out);
                    for &s in &fold.slopes {
                        ext_extend_le(s, &mut out);
                    }
                    for &(p0, p1) in &fold.fresh_pairs {
                        ext_extend_le(p0, &mut out);
                        ext_extend_le(p1, &mut out);
                    }
                }
                if blk_idx + 1 < num_blocks {
                    let next = &self.blocks[blk_idx + 1];
                    if let Some(root) = &next.root {
                        out.extend_from_slice(root);
                    }
                    for &v in &next.init_evals {
                        ext_extend_le(v, &mut out);
                    }
                    self.openings[blk_idx].write_bytes(&mut out);
                } else {
                    for &g in &self.terminal_g {
                        ext_extend_le(g, &mut out);
                    }
                    self.openings[blk_idx].write_bytes(&mut out);
                }
            }
            return out;
        }
        for blk in &self.blocks {
            if let Some(root) = &blk.root {
                out.extend_from_slice(root);
            }
            for &v in &blk.init_evals {
                ext_extend_le(v, &mut out);
            }
            for fold in &blk.folds {
                ext_extend_le(fold.h0, &mut out);
                ext_extend_le(fold.h2, &mut out);
                for &s in &fold.slopes {
                    ext_extend_le(s, &mut out);
                }
                for &(p0, p1) in &fold.fresh_pairs {
                    ext_extend_le(p0, &mut out);
                    ext_extend_le(p1, &mut out);
                }
            }
        }
        for &g in &self.terminal_g {
            ext_extend_le(g, &mut out);
        }
        for opening in &self.openings {
            opening.write_bytes(&mut out);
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

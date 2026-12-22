//! Core Sift polynomial commitment protocol: parameter derivation, commit, open, and verify.

pub mod commit;
pub mod params;
pub mod proof;
pub mod prover;
pub mod verifier;

use crate::algebra::field::{ExtField, F};
use crate::hash::HashBackend;
use std::fmt;
use std::marker::PhantomData;

pub use commit::{commit, commit_ext};
pub use params::{
    AnalyticSummary, BlockKind, DecodingRegime, MEM_128G_BYTES, Params, Plan, PlanError, PlanStep,
    RateSchedule,
};
pub use proof::{
    BlockMsg, BlockOpening, CommitMetrics, Commitment, FoldRoundMsg, OpenMetrics, PcsError, Proof,
    ProverState, VerifyMetrics,
};
pub use prover::{open, open_ext};
pub use verifier::{verify_bytes, verify_bytes_ext};

/// Configured Sift protocol instance binding a hash backend `H`, extension field `E`, and
/// validated schedule [`Plan`].
///
/// Construct via [`ProtocolConfig::derive`] from high-level [`Params`], or wrap an existing
/// schedule with [`ProtocolConfig::from_plan`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProtocolConfig<H: HashBackend, E: ExtField> {
    plan: Plan,
    _marker: PhantomData<(H, E)>,
}

impl<H: HashBackend, E: ExtField> ProtocolConfig<H, E> {
    /// Derive an optimal, verified folding schedule for `params` over extension field `E`.
    pub fn derive(params: Params) -> Result<Self, PlanError> {
        let plan = Plan::derive(&params, E::DEGREE)?;
        Ok(Self {
            plan,
            _marker: PhantomData,
        })
    }

    /// Wrap and validate an explicit [`Plan`].
    pub fn from_plan(plan: Plan) -> Result<Self, PlanError> {
        plan.validate()?;
        if plan.ext != E::DEGREE {
            return Err(PlanError(format!(
                "plan extension degree {} does not match field degree {}",
                plan.ext,
                E::DEGREE
            )));
        }
        Ok(Self {
            plan,
            _marker: PhantomData,
        })
    }

    /// Underlying validated folding schedule.
    pub const fn plan(&self) -> &Plan {
        &self.plan
    }

    /// Expected witness vector length `2^d`.
    pub const fn vector_size(&self) -> usize {
        1usize << self.plan.d
    }

    /// Commit to a base-field witness of length `2^d`.
    pub fn commit(&self, message: Vec<F>) -> Result<(Commitment<E>, ProverState<H, E>), PcsError> {
        let (cm, st, _) = commit_ext::<H, E>(&self.plan, message)?;
        Ok((cm, st))
    }

    /// Commit to a base-field witness of length `2^d`, returning detailed timing metrics.
    pub fn commit_with_metrics(
        &self,
        message: Vec<F>,
    ) -> Result<(Commitment<E>, ProverState<H, E>, CommitMetrics), PcsError> {
        commit_ext::<H, E>(&self.plan, message)
    }

    /// Open a committed witness at multilinear point `point` with claimed evaluation `value`.
    pub fn open(
        &self,
        commitment: &Commitment<E>,
        state: &ProverState<H, E>,
        point: &[E],
        value: E,
    ) -> Result<(Proof<E>, Vec<u8>), PcsError> {
        let (proof, bytes, _) = open_ext::<H, E>(commitment, state, point, value)?;
        Ok((proof, bytes))
    }

    /// Open a committed witness, returning detailed timing and transcript metrics.
    pub fn open_with_metrics(
        &self,
        commitment: &Commitment<E>,
        state: &ProverState<H, E>,
        point: &[E],
        value: E,
    ) -> Result<(Proof<E>, Vec<u8>, OpenMetrics), PcsError> {
        open_ext::<H, E>(commitment, state, point, value)
    }

    /// Verify serialized commitment and opening proof bytes (single-threaded verifier).
    pub fn verify(
        &self,
        commitment_bytes: &[u8],
        point: &[E],
        value: E,
        proof_bytes: &[u8],
    ) -> Result<VerifyMetrics, PcsError> {
        verify_bytes_ext::<H, E>(
            &self.plan,
            commitment_bytes,
            point,
            value,
            proof_bytes,
            false,
        )
    }

    /// Verify serialized commitment and opening proof bytes with selectable verifier parallelism.
    pub fn verify_with_parallel(
        &self,
        commitment_bytes: &[u8],
        point: &[E],
        value: E,
        proof_bytes: &[u8],
        parallel: bool,
    ) -> Result<VerifyMetrics, PcsError> {
        verify_bytes_ext::<H, E>(
            &self.plan,
            commitment_bytes,
            point,
            value,
            proof_bytes,
            parallel,
        )
    }
}

impl<H: HashBackend, E: ExtField> fmt::Display for ProtocolConfig<H, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Hash: {}", H::NAME)?;
        write!(f, "{}", self.plan)
    }
}

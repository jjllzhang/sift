//! Sift: a Reed-Solomon multilinear polynomial commitment scheme with local-intersection
//! list-decoding schedules and direct terminal verification.
//!
//! Start at [`ProtocolConfig`]: derive it from [`Params`] (or load a [`Plan`]), then call
//! `commit`, `open`, and `verify`.
//!
//! # Example
//!
//! ```
//! use sift::{
//!     DecodingRegime, Params, ProtocolConfig, RateSchedule,
//!     algebra::{Goldilocks, K2, mle_f},
//!     hash::Blake3Backend,
//! };
//!
//! let config = ProtocolConfig::<Blake3Backend, K2>::derive(Params {
//!     security_bits: 100,
//!     num_variables: 14,
//!     rate: 1,
//!     regime: DecodingRegime::Sift,
//!     schedule: RateSchedule::STEPPING,
//!     weights: [0, 0],
//! })
//! .expect("valid parameters");
//!
//! let witness: Vec<Goldilocks> = (0..1u64 << 14).map(Goldilocks::new).collect();
//! let point = vec![K2::from(Goldilocks::new(7)); 14];
//! let value = mle_f(&witness, &point);
//!
//! let (commitment, state) = config.commit(witness).expect("commit");
//! let commitment_bytes = commitment.to_bytes();
//! let (_proof, proof_bytes) = config.open(&commitment, &state, &point, value).expect("open");
//! config
//!     .verify(&commitment_bytes, &point, value, &proof_bytes)
//!     .expect("verify");
//! ```
//!
//! # Where things live
//!
//! ```text
//! sift/                 the protocol
//!   params/             Params -> Plan schedule derivation and soundness analysis
//!     request.rs        Params, DecodingRegime, RateSchedule
//!     certificates.rs   408 verified finite-length local-intersection certificates
//!     security.rs       exact BigUint RBRKS soundness and analytic cost model
//!     derive.rs         dynamic programming schedule optimizer (stepping & capped)
//!   proof.rs            Commitment, Proof, ProverState, PcsError, metrics
//!   commit.rs           base-field RS encoding and Merkle commitment
//!   prover.rs           folding loop, streaming rate-switching, on-demand openings
//!   verifier.rs         canonical parsing, Merkle multiproofs, direct terminal checks
//! algebra/              Goldilocks F_p / K_2 / K_3, radix-2/4 NTT, MLE / sumcheck
//! merkle.rs             deduplicated binary Merkle trees and batch multiproofs
//! hash.rs               domain-separated BLAKE3 and SHA3-256 backends
//! transcript.rs         predecessor-linked Fiat-Shamir transcript and power-group sampling
//! utils.rs              feature-gated Rayon helpers
//! bin/main.rs           command-line demo
//! ```

pub mod algebra;
pub mod hash;
pub mod merkle;
pub mod sift;
pub mod transcript;
mod utils;

pub use sift::{
    AnalyticSummary, BlockKind, CanopyPlan, CommitMetrics, Commitment, DecodingRegime,
    MEM_128G_BYTES, OpenMetrics, Params, PcsError, Plan, PlanError, PlanStep, ProfileRecord,
    ProfileVariant, Proof, ProtocolConfig, ProverState, RateSchedule, VerifyMetrics,
    load_profile_plan, load_profile_records, select_profile_record,
};

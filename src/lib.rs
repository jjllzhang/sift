//! Research prototype for Sift, a Reed-Solomon multilinear polynomial commitment scheme.
//!
//! Implements the commit/open/verify protocol over the Goldilocks prime field `F_p`
//! (`p = 2^64 - 2^32 + 1`) and quadratic extension `K = F_p[u]/(u^2 - 7)` (`Q = p^2`) with
//! canonical little-endian encodings (8B base, 16B extension), pure interactive RBRKS schedules
//! (`target = 106`, `g = 106`, summed local error `<= 2^-100`, no MCA tail), zero proof-of-work,
//! domain-separated SHA3-256 (default, 136B rate, 16B Merkle node header) and optional BLAKE3
//! comparison, predecessor-linked Fiat-Shamir transcripts, compressed power-group sampling,
//! `c > 0` fresh and `c = 0` shared routes, direct terminal verification against explicit
//! `g in K^{2^{z_f}}` (no terminal sumcheck), and deduplicated binary Merkle multiproofs.

pub mod field;
pub mod hash;
pub mod merkle;
pub mod metrics;
pub mod naive;
pub mod ntt;
pub mod pcs;
pub mod plan;
pub mod poly;
pub mod transcript;

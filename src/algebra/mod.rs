//! Algebraic primitives: Goldilocks fields (`F_p`, `K_2`, `K_3`), radix-2/4 NTT RS encoders,
//! and multilinear polynomial / sumcheck operations.

pub mod field;
pub mod ntt;
pub mod poly;

pub use field::{ExtField, F, FieldError, GOLDILOCKS_P, K, K2, K3, verify_field_parameters};
pub use poly::mle_f;

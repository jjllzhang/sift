//! Algebraic primitives: Plonky3 Goldilocks fields (`Goldilocks`, `K2`, `K3`),
//! SIMD-accelerated radix-2/4 NTT RS encoders, and multilinear polynomial / sumcheck kernels.

pub mod field;
pub mod ntt;
pub mod poly;

pub use field::{
    Algebra, BASE_BYTES, BasedVectorSpace, BinomialExtensionField, CubicTrinomialExtensionField,
    ExtensionField, F, Field, FieldError, GOLDILOCKS_P, Goldilocks, K, K2, K3, PackedField,
    PackedFieldExtension, PackedValue, PrimeCharacteristicRing, PrimeField64, TwoAdicField,
    digest_to_ext_limbs, digest_to_k2_limbs, verify_field_parameters,
};
pub use poly::mle_f;

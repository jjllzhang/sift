//! Goldilocks base and extension fields backed directly by Plonky3 (`p3-goldilocks` & `p3-field`),
//! plus canonical little-endian serialization helpers and SIMD-accelerated inner products.
//!
//! - Base field: `F = Goldilocks` ($\mathbb{F}_p$, $p = 2^{64} - 2^{32} + 1$, 8 B canonical LE)
//! - Quadratic extension: `K2 = BinomialExtensionField<Goldilocks, 2>` ($\mathbb{F}_p[u]/(u^2 - 7)$, 16 B)
//! - Cubic extension: `K3 = CubicTrinomialExtensionField<Goldilocks>` ($\mathbb{F}_p[u]/(u^3 - u - 1)$, 24 B)

pub use p3_field::extension::{BinomialExtensionField, CubicTrinomialExtensionField};
pub use p3_field::{
    Algebra, BasedVectorSpace, ExtensionField, Field, PackedField, PackedFieldExtension,
    PackedValue, PrimeCharacteristicRing, PrimeField64, TwoAdicField,
};
pub use p3_goldilocks::Goldilocks;

use std::any::TypeId;
use std::fmt;
use std::mem::{align_of, size_of};
use std::sync::OnceLock;

/// Base Goldilocks prime field `F_p` (`p = 2^64 - 2^32 + 1`).
pub type F = Goldilocks;
/// Quadratic extension field `K2 = F_p[u] / (u^2 - 7)` (16 B canonical LE).
pub type K2 = BinomialExtensionField<Goldilocks, 2>;
/// Cubic extension field `K3 = F_p[u] / (u^3 - u - 1)` (24 B canonical LE).
pub type K3 = CubicTrinomialExtensionField<Goldilocks>;
/// Default quadratic extension alias.
pub type K = K2;

/// Goldilocks prime `p = 2^64 - 2^32 + 1`.
pub const GOLDILOCKS_P: u64 = Goldilocks::ORDER_U64;
/// `Epsilon = 2^64 - p = 2^32 - 1`.
pub const EPSILON: u64 = 0xFFFF_FFFF;
/// Quadratic non-residue and primitive root of `F_p^*` (`u^2 - 7`).
pub const QUADRATIC_NON_RESIDUE: u64 = 7;
/// Canonical defining-polynomial tag for `K3 = F_p[u] / (u^3 - u - 1)`.
pub const CUBIC_TRINOMIAL_TAG: &[u8] = b"X^3-X-1";
/// Default quadratic extension degree `[K2 : F_p] = 2`.
pub const EXT_DEGREE: usize = 2;
/// Cubic extension degree `[K3 : F_p] = 3`.
pub const CUBIC_EXT_DEGREE: usize = 3;
/// Maximum 2-adicity of `F_p^*`: `2^32` divides `p - 1`.
pub const TWO_ADICITY: u32 = Goldilocks::TWO_ADICITY as u32;
/// Primitive `2^32`-th root of unity in `F_p^*`: `7^((p-1)/2^32) mod p`.
pub const TWO_ADIC_GENERATOR: u64 = 0x1856_29dc_da58_878c;
/// Canonical little-endian byte width of a base-field element.
pub const BASE_BYTES: usize = 8;

/// Errors returned during canonical field deserialization or parameter checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldError {
    NonCanonicalBaseElement(u64),
    InvalidByteLength { expected: usize, actual: usize },
    DomainOrderTooLarge { log_n: u32 },
    InvalidFieldParameters(String),
}

impl fmt::Display for FieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonCanonicalBaseElement(v) => {
                write!(f, "non-canonical Goldilocks element: {v} >= {GOLDILOCKS_P}")
            }
            Self::InvalidByteLength { expected, actual } => {
                write!(f, "invalid byte length: expected {expected}, got {actual}")
            }
            Self::DomainOrderTooLarge { log_n } => {
                write!(
                    f,
                    "domain log2 size {log_n} exceeds 2-adicity {TWO_ADICITY}"
                )
            }
            Self::InvalidFieldParameters(msg) => {
                write!(f, "invalid field parameters: {msg}")
            }
        }
    }
}

impl std::error::Error for FieldError {}

/// Canonical byte size of an extension field element (`8 * E::DIMENSION`).
#[inline(always)]
pub const fn ext_bytes<E: ExtensionField<Goldilocks>>() -> usize {
    BASE_BYTES * E::DIMENSION
}

/// Construct a Goldilocks element strictly from a canonical value in `[0, p - 1]`.
#[inline(always)]
pub const fn new_canonical_f(v: u64) -> Result<Goldilocks, FieldError> {
    if v < GOLDILOCKS_P {
        Ok(Goldilocks::new(v))
    } else {
        Err(FieldError::NonCanonicalBaseElement(v))
    }
}

/// Serialize a Goldilocks element to its unique canonical 8-byte little-endian encoding.
#[inline(always)]
pub fn f_to_le_bytes(v: Goldilocks) -> [u8; BASE_BYTES] {
    v.as_canonical_u64().to_le_bytes()
}

/// Deserialize a Goldilocks element from 8 little-endian bytes, rejecting values `>= p`.
#[inline(always)]
pub fn f_from_le_bytes(bytes: [u8; BASE_BYTES]) -> Result<Goldilocks, FieldError> {
    new_canonical_f(u64::from_le_bytes(bytes))
}

/// Deserialize a Goldilocks element from a byte slice, rejecting wrong lengths or values `>= p`.
#[inline(always)]
pub fn f_from_le_slice(slice: &[u8]) -> Result<Goldilocks, FieldError> {
    if slice.len() != BASE_BYTES {
        return Err(FieldError::InvalidByteLength {
            expected: BASE_BYTES,
            actual: slice.len(),
        });
    }
    let mut buf = [0u8; BASE_BYTES];
    buf.copy_from_slice(slice);
    f_from_le_bytes(buf)
}

/// Zero-copy base-field slice view for `#[repr(transparent)]` Plonky3 extensions (`F`, `K2`, `K3`).
#[inline(always)]
pub(crate) fn try_as_base_slice<E: ExtensionField<Goldilocks>>(
    slice: &[E],
) -> Option<(&[Goldilocks], usize)> {
    let tid = TypeId::of::<E>();
    if tid == TypeId::of::<Goldilocks>() {
        // SAFETY: `E` is identical to `Goldilocks`.
        let base =
            unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<Goldilocks>(), slice.len()) };
        Some((base, 1))
    } else if tid == TypeId::of::<K2>() {
        const {
            assert!(size_of::<K2>() == 2 * size_of::<Goldilocks>());
            assert!(align_of::<K2>() == align_of::<Goldilocks>());
        }
        // SAFETY: `K2 = BinomialExtensionField<Goldilocks, 2>` is `#[repr(transparent)]` over
        // `[Goldilocks; 2]`.
        let base = unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<Goldilocks>(), slice.len() * 2)
        };
        Some((base, 2))
    } else if tid == TypeId::of::<K3>() {
        const {
            assert!(size_of::<K3>() == 3 * size_of::<Goldilocks>());
            assert!(align_of::<K3>() == align_of::<Goldilocks>());
        }
        // SAFETY: `K3 = CubicTrinomialExtensionField<Goldilocks>` is `#[repr(transparent)]` over
        // `[Goldilocks; 3]`.
        let base = unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<Goldilocks>(), slice.len() * 3)
        };
        Some((base, 3))
    } else {
        None
    }
}

/// Zero-copy mutable base-field slice view for `#[repr(transparent)]` Plonky3 extensions (`F`, `K2`, `K3`).
#[inline(always)]
pub(crate) fn try_as_base_slice_mut<E: ExtensionField<Goldilocks>>(
    slice: &mut [E],
) -> Option<(&mut [Goldilocks], usize)> {
    let tid = TypeId::of::<E>();
    if tid == TypeId::of::<Goldilocks>() {
        // SAFETY: `E` is identical to `Goldilocks`.
        let base = unsafe {
            std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<Goldilocks>(), slice.len())
        };
        Some((base, 1))
    } else if tid == TypeId::of::<K2>() {
        const {
            assert!(size_of::<K2>() == 2 * size_of::<Goldilocks>());
            assert!(align_of::<K2>() == align_of::<Goldilocks>());
        }
        // SAFETY: `K2 = BinomialExtensionField<Goldilocks, 2>` is `#[repr(transparent)]` over
        // `[Goldilocks; 2]`.
        let base = unsafe {
            std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<Goldilocks>(), slice.len() * 2)
        };
        Some((base, 2))
    } else if tid == TypeId::of::<K3>() {
        const {
            assert!(size_of::<K3>() == 3 * size_of::<Goldilocks>());
            assert!(align_of::<K3>() == align_of::<Goldilocks>());
        }
        // SAFETY: `K3 = CubicTrinomialExtensionField<Goldilocks>` is `#[repr(transparent)]` over
        // `[Goldilocks; 3]`.
        let base = unsafe {
            std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<Goldilocks>(), slice.len() * 3)
        };
        Some((base, 3))
    } else {
        None
    }
}

/// Write a slice of base-field elements as canonical little-endian bytes into `dst` in one flat loop,
/// using explicit 8-wide AVX-512 canonicalization (`vpcmpuq` + `vpsubq`) when available.
#[inline(always)]
pub(crate) fn write_base_slice_le(dst: &mut [u8], elems: &[Goldilocks]) {
    debug_assert_eq!(dst.len(), elems.len() * BASE_BYTES);
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx512f"
    ))]
    {
        if elems.len() >= 8 {
            // SAFETY: `avx512f` is enabled at compile time, `Goldilocks` is `#[repr(transparent)]`
            // over `u64`, x86/x86_64 is little-endian, and `dst.len() == elems.len() * 8`.
            unsafe {
                write_base_slice_le_avx512(dst, elems);
            }
            return;
        }
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "avx512f")
    ))]
    {
        if elems.len() >= 8 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: runtime feature check confirmed `avx512f`, `Goldilocks` is
            // `#[repr(transparent)]` over `u64`, and `dst.len() == elems.len() * 8`.
            unsafe {
                write_base_slice_le_avx512(dst, elems);
            }
            return;
        }
    }
    for (chunk, &elem) in dst
        .as_chunks_mut::<BASE_BYTES>()
        .0
        .iter_mut()
        .zip(elems.iter())
    {
        *chunk = elem.as_canonical_u64().to_le_bytes();
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn write_base_slice_le_avx512(dst: &mut [u8], elems: &[Goldilocks]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m512i, _mm512_cmpge_epu64_mask, _mm512_loadu_si512, _mm512_mask_sub_epi64,
        _mm512_set1_epi64, _mm512_storeu_si512,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m512i, _mm512_cmpge_epu64_mask, _mm512_loadu_si512, _mm512_mask_sub_epi64,
        _mm512_set1_epi64, _mm512_storeu_si512,
    };

    const {
        assert!(size_of::<Goldilocks>() == BASE_BYTES);
    }
    debug_assert_eq!(dst.len(), elems.len() * BASE_BYTES);
    let p_vec = _mm512_set1_epi64(GOLDILOCKS_P.cast_signed());
    let n = elems.len();
    let mut i = 0usize;
    let src_ptr = elems.as_ptr().cast::<u8>();
    let dst_ptr = dst.as_mut_ptr();
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 64 readable bytes from `elems` and 64 writable bytes in `dst`.
        unsafe {
            let v = _mm512_loadu_si512(src_ptr.add(i * BASE_BYTES).cast::<__m512i>());
            let mask = _mm512_cmpge_epu64_mask(v, p_vec);
            let canon = _mm512_mask_sub_epi64(v, mask, v, p_vec);
            _mm512_storeu_si512(dst_ptr.add(i * BASE_BYTES).cast::<__m512i>(), canon);
        }
        i += 8;
    }
    while i < n {
        let off = i * BASE_BYTES;
        dst[off..off + BASE_BYTES].copy_from_slice(&elems[i].as_canonical_u64().to_le_bytes());
        i += 1;
    }
}

/// Write an extension-field element as canonical little-endian limbs into `dst`.
#[inline(always)]
pub fn ext_write_le<E: ExtensionField<Goldilocks>>(v: E, dst: &mut [u8]) {
    let expected = ext_bytes::<E>();
    debug_assert_eq!(dst.len(), expected);
    write_base_slice_le(dst, v.as_basis_coefficients_slice());
}

/// Append an extension-field element's canonical little-endian bytes to `dst`.
#[inline(always)]
pub fn ext_extend_le<E: ExtensionField<Goldilocks>>(v: E, dst: &mut Vec<u8>) {
    for &limb in v.as_basis_coefficients_slice() {
        dst.extend_from_slice(&f_to_le_bytes(limb));
    }
}

/// Parse an extension-field element from canonical little-endian bytes, rejecting any limb `>= p`.
#[inline(always)]
pub fn ext_from_le_slice<E: ExtensionField<Goldilocks>>(slice: &[u8]) -> Result<E, FieldError> {
    let expected = ext_bytes::<E>();
    if slice.len() != expected {
        return Err(FieldError::InvalidByteLength {
            expected,
            actual: slice.len(),
        });
    }
    let mut limbs = [Goldilocks::ZERO; CUBIC_EXT_DEGREE];
    if E::DIMENSION <= CUBIC_EXT_DEGREE {
        for (i, slot) in limbs.iter_mut().take(E::DIMENSION).enumerate() {
            let off = i * BASE_BYTES;
            *slot = f_from_le_slice(&slice[off..off + BASE_BYTES])?;
        }
        Ok(E::from_basis_coefficients_slice(&limbs[..E::DIMENSION])
            .expect("extension basis slice length matches E::DIMENSION"))
    } else {
        let mut dyn_limbs = Vec::with_capacity(E::DIMENSION);
        for i in 0..E::DIMENSION {
            let off = i * BASE_BYTES;
            dyn_limbs.push(f_from_le_slice(&slice[off..off + BASE_BYTES])?);
        }
        Ok(E::from_basis_coefficients_slice(&dyn_limbs)
            .expect("extension basis slice length matches E::DIMENSION"))
    }
}

/// Injectively unpack a 256-bit digest into four canonical `K2` elements (little-endian).
///
/// Since `p = 2^64 - 2^32 + 1 > 2^63`, every 64-bit little-endian word `x` decomposes uniquely
/// as `x = lo + hi * p` with `lo in [0, p)` and `hi in {0, 1}`.
#[inline]
pub fn digest_to_k2_limbs(d: &[u8; 32]) -> [K2; 4] {
    std::array::from_fn(|j| {
        let x = u64::from_le_bytes(d[8 * j..8 * (j + 1)].try_into().expect("8-byte limb"));
        let (lo, hi) = if x >= GOLDILOCKS_P {
            (x - GOLDILOCKS_P, 1u64)
        } else {
            (x, 0u64)
        };
        K2::new([Goldilocks::new(lo), Goldilocks::new(hi)])
    })
}

/// Injectively unpack a 256-bit digest into four canonical elements of degree-2 extension `E`.
#[inline]
pub fn digest_to_ext_limbs<E: ExtensionField<Goldilocks>>(d: &[u8; 32]) -> [E; 4] {
    assert_eq!(E::DIMENSION, EXT_DEGREE, "Canopy digest limbs require K2");
    std::array::from_fn(|j| {
        let x = u64::from_le_bytes(d[8 * j..8 * (j + 1)].try_into().expect("8-byte limb"));
        let (lo, hi) = if x >= GOLDILOCKS_P {
            (x - GOLDILOCKS_P, 1u64)
        } else {
            (x, 0u64)
        };
        E::from_basis_coefficients_slice(&[Goldilocks::new(lo), Goldilocks::new(hi)])
            .expect("degree-2 extension")
    })
}

/// Primitive `2^log_n`-th root of unity in `Goldilocks^*`.
#[inline]
pub fn two_adic_root_of_unity(log_n: u32) -> Result<Goldilocks, FieldError> {
    if log_n > TWO_ADICITY {
        return Err(FieldError::DomainOrderTooLarge { log_n });
    }
    Ok(Goldilocks::two_adic_generator(log_n as usize))
}

/// Linear interpolation `(1 - t) * a + t * b = a + t * (b - a)`.
#[inline(always)]
pub fn lerp<E: ExtensionField<Goldilocks>>(a: E, b: E, t: E) -> E {
    a + t * (b - a)
}

/// Mixed linear interpolation for base-field endpoints `(1 - t) * a + t * b`.
#[inline(always)]
pub fn lerp_base<E: ExtensionField<Goldilocks>>(a: Goldilocks, b: Goldilocks, t: E) -> E {
    E::from(a) + t * (b - a)
}

/// Horizontally sum all SIMD lanes of a packed extension-field vector into a scalar `E`.
#[inline(always)]
pub fn sum_packed_ext<E: ExtensionField<Goldilocks>>(v: E::ExtensionPacking) -> E {
    let basis = v.as_basis_coefficients_slice();
    E::from_basis_coefficients_fn(|d| basis[d].as_slice().iter().copied().sum())
}

/// Inner product `<a, b>` between extension-field slice `a` and base-field slice `b`,
/// using Plonky3 SIMD packing (`Goldilocks::Packing` & `E::ExtensionPacking`) when active.
#[inline]
pub fn dot_ext_base<E: ExtensionField<Goldilocks>>(a: &[E], b: &[Goldilocks]) -> E {
    debug_assert_eq!(a.len(), b.len());
    type P = <Goldilocks as Field>::Packing;
    let w = P::WIDTH;
    if w > 1 && a.len() >= w {
        let mut acc_p = E::ExtensionPacking::ZERO;
        let mut i = 0usize;
        while i + 4 * w <= a.len() {
            let ap0 = E::ExtensionPacking::from_ext_slice(&a[i..i + w]);
            let ap1 = E::ExtensionPacking::from_ext_slice(&a[i + w..i + 2 * w]);
            let ap2 = E::ExtensionPacking::from_ext_slice(&a[i + 2 * w..i + 3 * w]);
            let ap3 = E::ExtensionPacking::from_ext_slice(&a[i + 3 * w..i + 4 * w]);
            let bp0 = *P::from_slice(&b[i..i + w]);
            let bp1 = *P::from_slice(&b[i + w..i + 2 * w]);
            let bp2 = *P::from_slice(&b[i + 2 * w..i + 3 * w]);
            let bp3 = *P::from_slice(&b[i + 3 * w..i + 4 * w]);
            acc_p += (ap0 * bp0 + ap1 * bp1) + (ap2 * bp2 + ap3 * bp3);
            i += 4 * w;
        }
        while i + w <= a.len() {
            let ap = E::ExtensionPacking::from_ext_slice(&a[i..i + w]);
            let bp = *P::from_slice(&b[i..i + w]);
            acc_p += ap * bp;
            i += w;
        }
        let mut acc = sum_packed_ext::<E>(acc_p);
        while i < a.len() {
            acc += a[i] * b[i];
            i += 1;
        }
        acc
    } else {
        let mut acc = E::ZERO;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            acc += av * bv;
        }
        acc
    }
}

/// Inner product `<a, b>` between two extension-field slices,
/// using Plonky3 SIMD packing (`E::ExtensionPacking`) when active.
#[inline]
pub fn dot_ext_ext<E: ExtensionField<Goldilocks>>(a: &[E], b: &[E]) -> E {
    debug_assert_eq!(a.len(), b.len());
    type P = <Goldilocks as Field>::Packing;
    let w = P::WIDTH;
    if w > 1 && a.len() >= w {
        let mut acc_p = E::ExtensionPacking::ZERO;
        let mut i = 0usize;
        while i + 4 * w <= a.len() {
            let ap0 = E::ExtensionPacking::from_ext_slice(&a[i..i + w]);
            let ap1 = E::ExtensionPacking::from_ext_slice(&a[i + w..i + 2 * w]);
            let ap2 = E::ExtensionPacking::from_ext_slice(&a[i + 2 * w..i + 3 * w]);
            let ap3 = E::ExtensionPacking::from_ext_slice(&a[i + 3 * w..i + 4 * w]);
            let bp0 = E::ExtensionPacking::from_ext_slice(&b[i..i + w]);
            let bp1 = E::ExtensionPacking::from_ext_slice(&b[i + w..i + 2 * w]);
            let bp2 = E::ExtensionPacking::from_ext_slice(&b[i + 2 * w..i + 3 * w]);
            let bp3 = E::ExtensionPacking::from_ext_slice(&b[i + 3 * w..i + 4 * w]);
            acc_p += (ap0 * bp0 + ap1 * bp1) + (ap2 * bp2 + ap3 * bp3);
            i += 4 * w;
        }
        while i + w <= a.len() {
            let ap = E::ExtensionPacking::from_ext_slice(&a[i..i + w]);
            let bp = E::ExtensionPacking::from_ext_slice(&b[i..i + w]);
            acc_p += ap * bp;
            i += w;
        }
        let mut acc = sum_packed_ext::<E>(acc_p);
        while i < a.len() {
            acc += a[i] * b[i];
            i += 1;
        }
        acc
    } else {
        let mut acc = E::ZERO;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            acc += av * bv;
        }
        acc
    }
}

/// Deterministic Miller-Rabin primality check for 64-bit integers using a complete deterministic base set.
fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL_PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for p in SMALL_PRIMES {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    let mut d = n - 1;
    let s = d.trailing_zeros();
    d >>= s;

    let mod_pow = |mut base: u128, mut exp: u64| -> u64 {
        let m = n as u128;
        let mut acc = 1u128;
        base %= m;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = (acc * base) % m;
            }
            base = (base * base) % m;
            exp >>= 1;
        }
        acc as u64
    };

    for a in SMALL_PRIMES {
        let mut x = mod_pow(a as u128, d);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = (((x as u128) * (x as u128)) % (n as u128)) as u64;
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

/// Verify that `p = 2^64 - 2^32 + 1` is prime, supports `2^32`-smooth multiplicative subgroups,
/// `K2 = F_p[u]/(u^2 - 7)` is irreducible, and `K3 = F_p[u]/(u^3 - u - 1)` is irreducible.
pub fn verify_field_parameters() -> Result<(), FieldError> {
    static VERIFIED: OnceLock<Result<(), FieldError>> = OnceLock::new();
    VERIFIED
        .get_or_init(verify_field_parameters_uncached)
        .clone()
}

fn verify_field_parameters_uncached() -> Result<(), FieldError> {
    let expected_p: u128 = (1u128 << 64) - (1u128 << 32) + 1;
    if u128::from(GOLDILOCKS_P) != expected_p {
        return Err(FieldError::InvalidFieldParameters(
            "GOLDILOCKS_P != 2^64 - 2^32 + 1".into(),
        ));
    }
    if !is_prime_u64(GOLDILOCKS_P) {
        return Err(FieldError::InvalidFieldParameters(
            "GOLDILOCKS_P failed primality test".into(),
        ));
    }
    if !(GOLDILOCKS_P - 1).is_multiple_of(2) {
        return Err(FieldError::InvalidFieldParameters(
            "2 does not divide p - 1".into(),
        ));
    }

    // Verify 7 is a quadratic non-residue (u^2 - 7 irreducible) and primitive root of F_p^*.
    let quad_char = Goldilocks::new(QUADRATIC_NON_RESIDUE).exp_u64((GOLDILOCKS_P - 1) / 2);
    let expected_quad_char = Goldilocks::NEG_ONE;
    if quad_char != expected_quad_char || quad_char == Goldilocks::ONE {
        return Err(FieldError::InvalidFieldParameters(format!(
            "7^((p-1)/2) = {quad_char:?}, expected {expected_quad_char:?} != 1"
        )));
    }
    let u2 = K2::new([Goldilocks::ZERO, Goldilocks::ONE]);
    if u2.square() != K2::from(Goldilocks::new(QUADRATIC_NON_RESIDUE)) {
        return Err(FieldError::InvalidFieldParameters(
            "K2 generator does not satisfy u^2 = 7".into(),
        ));
    }

    // Verify K3 = F_p[u]/(u^3 - u - 1): u^3 = u + 1 and Frobenius order of u is exactly 3
    // (u^p != u, u^(p^2) != u, u^(p^3) == u proves u^3 - u - 1 is irreducible over F_p).
    let u3 = K3::new([Goldilocks::ZERO, Goldilocks::ONE, Goldilocks::ZERO]);
    if u3.cube() != u3 + K3::ONE {
        return Err(FieldError::InvalidFieldParameters(
            "K3 generator does not satisfy u^3 = u + 1".into(),
        ));
    }
    let u3_p = u3.exp_u64(GOLDILOCKS_P);
    let u3_p2 = u3_p.exp_u64(GOLDILOCKS_P);
    let u3_p3 = u3_p2.exp_u64(GOLDILOCKS_P);
    if u3_p == u3 || u3_p2 == u3 || u3_p3 != u3 {
        return Err(FieldError::InvalidFieldParameters(
            "u^3 - u - 1 failed Frobenius irreducibility check over Goldilocks".into(),
        ));
    }

    // Verify p - 1 = 2^32 * 3 * 5 * 17 * 257 * 65537 and that 7 is a primitive root of F_p^*.
    let fact_prod: u64 = (1u64 << 32) * 3 * 5 * 17 * 257 * 65537;
    if fact_prod != GOLDILOCKS_P - 1 {
        return Err(FieldError::InvalidFieldParameters(
            "unexpected factorization of p - 1".into(),
        ));
    }
    for q in [2u64, 3, 5, 17, 257, 65537] {
        if Goldilocks::new(QUADRATIC_NON_RESIDUE).exp_u64((GOLDILOCKS_P - 1) / q) == Goldilocks::ONE
        {
            return Err(FieldError::InvalidFieldParameters(format!(
                "7 is not a primitive root: 7^((p-1)/{q}) == 1"
            )));
        }
    }

    // Verify primitive 2^32-th root of unity.
    let two_adic_gen = Goldilocks::two_adic_generator(Goldilocks::TWO_ADICITY);
    if two_adic_gen.as_canonical_u64() != TWO_ADIC_GENERATOR {
        return Err(FieldError::InvalidFieldParameters(format!(
            "Plonky3 two_adic_generator(32) = 0x{:016x}, expected 0x{:016x}",
            two_adic_gen.as_canonical_u64(),
            TWO_ADIC_GENERATOR
        )));
    }
    let expected_gen = Goldilocks::new(QUADRATIC_NON_RESIDUE).exp_u64((GOLDILOCKS_P - 1) >> 32);
    if two_adic_gen != expected_gen {
        return Err(FieldError::InvalidFieldParameters(
            "TWO_ADIC_GENERATOR != 7^((p-1)/2^32)".into(),
        ));
    }
    let half_order = two_adic_gen.exp_u64(1u64 << 31);
    if half_order != Goldilocks::NEG_ONE || half_order.square() != Goldilocks::ONE {
        return Err(FieldError::InvalidFieldParameters(
            "TWO_ADIC_GENERATOR does not have exact order 2^32".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_parameters_verified() {
        verify_field_parameters().expect("Goldilocks and K2/K3 parameters must verify");
    }

    #[test]
    fn canonical_deserialization_rejects_noncanonical() {
        assert_eq!(new_canonical_f(0).unwrap(), Goldilocks::ZERO);
        assert_eq!(
            new_canonical_f(GOLDILOCKS_P - 1)
                .unwrap()
                .as_canonical_u64(),
            GOLDILOCKS_P - 1
        );
        assert!(matches!(
            new_canonical_f(GOLDILOCKS_P),
            Err(FieldError::NonCanonicalBaseElement(GOLDILOCKS_P))
        ));
        assert!(matches!(
            f_from_le_bytes(u64::MAX.to_le_bytes()),
            Err(FieldError::NonCanonicalBaseElement(u64::MAX))
        ));

        let mut bad_k2 = [0u8; 16];
        bad_k2[8..16].copy_from_slice(&GOLDILOCKS_P.to_le_bytes());
        assert!(matches!(
            ext_from_le_slice::<K2>(&bad_k2),
            Err(FieldError::NonCanonicalBaseElement(GOLDILOCKS_P))
        ));

        let mut bad_k3 = [0u8; 24];
        bad_k3[16..24].copy_from_slice(&GOLDILOCKS_P.to_le_bytes());
        assert!(matches!(
            ext_from_le_slice::<K3>(&bad_k3),
            Err(FieldError::NonCanonicalBaseElement(GOLDILOCKS_P))
        ));
    }

    #[test]
    fn k2_and_k3_arithmetic_and_codec_roundtrip() {
        let a2 = K2::new([Goldilocks::new(12345), Goldilocks::new(GOLDILOCKS_P - 17)]);
        let b2 = K2::new([Goldilocks::new(GOLDILOCKS_P - 1), Goldilocks::new(42)]);
        assert_eq!(a2 * a2.try_inverse().unwrap(), K2::ONE);
        assert_eq!(a2 * b2, b2 * a2);
        let mut buf2 = Vec::new();
        ext_extend_le(a2 * b2, &mut buf2);
        assert_eq!(buf2.len(), 16);
        assert_eq!(ext_from_le_slice::<K2>(&buf2).unwrap(), a2 * b2);

        let a3 = K3::new([
            Goldilocks::new(12345),
            Goldilocks::new(GOLDILOCKS_P - 17),
            Goldilocks::new(987_654_321),
        ]);
        let b3 = K3::new([
            Goldilocks::new(GOLDILOCKS_P - 1),
            Goldilocks::new(42),
            Goldilocks::new(GOLDILOCKS_P - 99),
        ]);
        assert_eq!(a3 * a3.try_inverse().unwrap(), K3::ONE);
        assert_eq!(a3 * b3, b3 * a3);
        let mut buf3 = [0u8; 24];
        ext_write_le(a3 * b3, &mut buf3);
        assert_eq!(ext_from_le_slice::<K3>(&buf3).unwrap(), a3 * b3);
    }

    #[test]
    fn simd_dot_products_match_scalar() {
        for len in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 256, 261] {
            let b: Vec<Goldilocks> = (0..len)
                .map(|i| Goldilocks::new((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55))
                .collect();
            let a2: Vec<K2> = (0..len)
                .map(|i| {
                    K2::new([
                        Goldilocks::new(i as u64 * 17 + 3),
                        Goldilocks::new(GOLDILOCKS_P - 1 - (i as u64 % 97)),
                    ])
                })
                .collect();
            let c2: Vec<K2> = (0..len)
                .map(|i| {
                    K2::new([
                        Goldilocks::new(i as u64 * 31 + 7),
                        Goldilocks::new(i as u64 * 53 + 11),
                    ])
                })
                .collect();
            let exp_eb2 = a2
                .iter()
                .zip(b.iter())
                .fold(K2::ZERO, |acc, (&x, &y)| acc + x * y);
            let exp_ee2 = a2
                .iter()
                .zip(c2.iter())
                .fold(K2::ZERO, |acc, (&x, &y)| acc + x * y);
            assert_eq!(dot_ext_base(&a2, &b), exp_eb2);
            assert_eq!(dot_ext_ext(&a2, &c2), exp_ee2);

            let a3: Vec<K3> = (0..len)
                .map(|i| {
                    K3::new([
                        Goldilocks::new(i as u64 * 17 + 3),
                        Goldilocks::new(GOLDILOCKS_P - 1 - (i as u64 % 97)),
                        Goldilocks::new(i as u64 * 73 + 5),
                    ])
                })
                .collect();
            let c3: Vec<K3> = (0..len)
                .map(|i| {
                    K3::new([
                        Goldilocks::new(i as u64 * 31 + 7),
                        Goldilocks::new(i as u64 * 53 + 11),
                        Goldilocks::new(GOLDILOCKS_P - 3 - (i as u64 % 83)),
                    ])
                })
                .collect();
            let exp_eb3 = a3
                .iter()
                .zip(b.iter())
                .fold(K3::ZERO, |acc, (&x, &y)| acc + x * y);
            let exp_ee3 = a3
                .iter()
                .zip(c3.iter())
                .fold(K3::ZERO, |acc, (&x, &y)| acc + x * y);
            assert_eq!(dot_ext_base(&a3, &b), exp_eb3);
            assert_eq!(dot_ext_ext(&a3, &c3), exp_ee3);
        }
    }

    #[test]
    fn write_base_slice_le_matches_scalar_with_noncanonical_inputs() {
        for len in [0usize, 1, 7, 8, 9, 15, 16, 24, 32, 48, 51] {
            let elems: Vec<Goldilocks> = (0..len)
                .map(|i| match i % 5 {
                    0 => Goldilocks::new(u64::MAX),
                    1 => Goldilocks::new(GOLDILOCKS_P),
                    2 => Goldilocks::new(GOLDILOCKS_P - 1),
                    3 => Goldilocks::new(GOLDILOCKS_P + (i as u64)),
                    _ => Goldilocks::new((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                })
                .collect();
            let mut got = vec![0u8; len * BASE_BYTES];
            write_base_slice_le(&mut got, &elems);
            let mut expected = Vec::with_capacity(len * BASE_BYTES);
            for &e in &elems {
                expected.extend_from_slice(&f_to_le_bytes(e));
            }
            assert_eq!(got, expected, "mismatch for len={len}");
        }
    }

    #[test]
    fn digest_to_k2_limbs_is_canonical_and_injective() {
        let word_sets: [[u64; 4]; 4] = [
            [0, 0, 0, 0],
            [u64::MAX, u64::MAX, u64::MAX, u64::MAX],
            [0, GOLDILOCKS_P - 1, GOLDILOCKS_P, u64::MAX],
            [
                GOLDILOCKS_P - 2,
                GOLDILOCKS_P + 1,
                1u64 << 63,
                0xdead_beef_cafe_babe,
            ],
        ];
        for words in word_sets {
            let mut digest = [0u8; 32];
            for (j, w) in words.iter().enumerate() {
                digest[8 * j..8 * (j + 1)].copy_from_slice(&w.to_le_bytes());
            }
            let limbs = digest_to_k2_limbs(&digest);
            let limbs_generic = digest_to_ext_limbs::<K2>(&digest);
            assert_eq!(limbs, limbs_generic);
            for (j, &limb) in limbs.iter().enumerate() {
                let basis: &[Goldilocks] = limb.as_basis_coefficients_slice();
                let c0 = basis[0].as_canonical_u64();
                let c1 = basis[1].as_canonical_u64();
                assert!(c0 < GOLDILOCKS_P);
                assert!(c1 <= 1);
                let reconstructed = u128::from(c0) + u128::from(c1) * u128::from(GOLDILOCKS_P);
                assert_eq!(reconstructed, u128::from(words[j]));
            }
        }
    }

    #[test]
    fn two_adic_roots_have_exact_order() {
        for log_n in 0..=TWO_ADICITY {
            let w = two_adic_root_of_unity(log_n).unwrap();
            let n = 1u64 << log_n;
            assert_eq!(w.exp_u64(n), Goldilocks::ONE);
            if log_n > 0 {
                assert_eq!(w.exp_u64(n >> 1), Goldilocks::NEG_ONE);
            }
        }
        assert!(two_adic_root_of_unity(TWO_ADICITY + 1).is_err());
    }
}

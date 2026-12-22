use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Goldilocks prime p = 2^64 - 2^32 + 1.
pub const GOLDILOCKS_P: u64 = 0xFFFF_FFFF_0000_0001;
/// Epsilon = 2^64 - p = 2^32 - 1.
pub const EPSILON: u64 = 0xFFFF_FFFF;
/// Quadratic non-residue and primitive root of F_p^*.
pub const QUADRATIC_NON_RESIDUE: u64 = 7;
/// Extension degree [K : F_p] = 2 (Q = p^2).
pub const EXT_DEGREE: usize = 2;
/// Maximum 2-adicity of F_p^*: 2^32 divides p - 1.
pub const TWO_ADICITY: u32 = 32;
/// Primitive 2^32-th root of unity in F_p^*: 7^((p-1)/2^32) mod p.
pub const TWO_ADIC_GENERATOR: u64 = 0x1856_29dc_da58_878c;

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
            FieldError::NonCanonicalBaseElement(v) => {
                write!(f, "non-canonical Goldilocks element: {v} >= {GOLDILOCKS_P}")
            }
            FieldError::InvalidByteLength { expected, actual } => {
                write!(f, "invalid byte length: expected {expected}, got {actual}")
            }
            FieldError::DomainOrderTooLarge { log_n } => {
                write!(
                    f,
                    "domain log2 size {log_n} exceeds 2-adicity {TWO_ADICITY}"
                )
            }
            FieldError::InvalidFieldParameters(msg) => {
                write!(f, "invalid field parameters: {msg}")
            }
        }
    }
}

impl std::error::Error for FieldError {}

/// Canonical Goldilocks base field element in [0, p - 1].
#[derive(Copy, Clone, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(transparent)]
pub struct F(u64);

impl fmt::Debug for F {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "F({})", self.0)
    }
}

impl F {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);
    pub const BYTES: usize = 8;

    #[inline(always)]
    pub const fn new_canonical(v: u64) -> Option<Self> {
        if v < GOLDILOCKS_P {
            Some(Self(v))
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn from_u64(v: u64) -> Self {
        if v >= GOLDILOCKS_P {
            Self(v - GOLDILOCKS_P)
        } else {
            Self(v)
        }
    }

    #[inline(always)]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    #[inline(always)]
    pub const fn to_le_bytes(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }

    #[inline(always)]
    pub fn from_le_bytes(bytes: [u8; 8]) -> Result<Self, FieldError> {
        let v = u64::from_le_bytes(bytes);
        Self::new_canonical(v).ok_or(FieldError::NonCanonicalBaseElement(v))
    }

    #[inline(always)]
    pub fn from_le_slice(slice: &[u8]) -> Result<Self, FieldError> {
        if slice.len() != Self::BYTES {
            return Err(FieldError::InvalidByteLength {
                expected: Self::BYTES,
                actual: slice.len(),
            });
        }
        let mut buf = [0u8; 8];
        buf.copy_from_slice(slice);
        Self::from_le_bytes(buf)
    }

    #[inline(always)]
    pub const fn reduce128(x: u128) -> Self {
        let x_lo = x as u64;
        let x_hi_all = (x >> 64) as u64;
        let x_mid = x_hi_all & 0xFFFF_FFFF;
        let x_hi = x_hi_all >> 32;

        let (mut t0, borrow) = x_lo.overflowing_sub(x_hi);
        if borrow {
            t0 = t0.wrapping_sub(EPSILON);
        }
        let t1 = x_mid * EPSILON;
        let (mut res, carry) = t0.overflowing_add(t1);
        if carry {
            res = res.wrapping_add(EPSILON);
        }
        if res >= GOLDILOCKS_P {
            res -= GOLDILOCKS_P;
        }
        Self(res)
    }

    #[inline(always)]
    pub const fn add_const(self, rhs: Self) -> Self {
        let (mut s, carry) = self.0.overflowing_add(rhs.0);
        if carry {
            s = s.wrapping_add(EPSILON);
        }
        if s >= GOLDILOCKS_P {
            s -= GOLDILOCKS_P;
        }
        Self(s)
    }

    #[inline(always)]
    pub const fn sub_const(self, rhs: Self) -> Self {
        let (mut d, borrow) = self.0.overflowing_sub(rhs.0);
        if borrow {
            d = d.wrapping_sub(EPSILON);
        }
        Self(d)
    }

    #[inline(always)]
    pub const fn neg_const(self) -> Self {
        if self.0 == 0 {
            Self::ZERO
        } else {
            Self(GOLDILOCKS_P - self.0)
        }
    }

    #[inline(always)]
    pub const fn mul_const(self, rhs: Self) -> Self {
        Self::reduce128((self.0 as u128) * (rhs.0 as u128))
    }

    #[inline(always)]
    pub const fn square(self) -> Self {
        self.mul_const(self)
    }

    #[inline(always)]
    pub const fn double(self) -> Self {
        self.add_const(self)
    }

    #[inline(always)]
    pub const fn mul_by_non_residue(self) -> Self {
        Self::reduce128((self.0 as u128) * (QUADRATIC_NON_RESIDUE as u128))
    }

    #[inline]
    pub const fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul_const(base);
            }
            base = base.square();
            exp >>= 1;
        }
        acc
    }

    /// Multiplicative inverse in F_p via Fermat's little theorem; returns None for 0.
    #[inline]
    pub const fn inv(self) -> Option<Self> {
        if self.0 == 0 {
            return None;
        }
        Some(self.pow(GOLDILOCKS_P - 2))
    }

    /// Primitive 2^{log_n}-th root of unity in F_p^*.
    pub fn two_adic_root_of_unity(log_n: u32) -> Result<Self, FieldError> {
        if log_n > TWO_ADICITY {
            return Err(FieldError::DomainOrderTooLarge { log_n });
        }
        let mut w = Self(TWO_ADIC_GENERATOR);
        for _ in 0..(TWO_ADICITY - log_n) {
            w = w.square();
        }
        Ok(w)
    }
}

impl Add for F {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self.add_const(rhs)
    }
}

impl AddAssign for F {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.add_const(rhs);
    }
}

impl Sub for F {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.sub_const(rhs)
    }
}

impl SubAssign for F {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.sub_const(rhs);
    }
}

impl Neg for F {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.neg_const()
    }
}

impl Mul for F {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.mul_const(rhs)
    }
}

impl MulAssign for F {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_const(rhs);
    }
}

/// Quadratic extension field K = F_p[u] / (u^2 - 7) ~= F_{p^2}, canonical LE encoding of 16 bytes.
#[derive(Copy, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(C)]
pub struct K(pub [F; 2]);

impl fmt::Debug for K {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "K({}, {})", self.0[0].0, self.0[1].0)
    }
}

impl K {
    pub const ZERO: Self = Self([F::ZERO, F::ZERO]);
    pub const ONE: Self = Self([F::ONE, F::ZERO]);
    pub const BYTES: usize = 16;

    #[inline(always)]
    pub const fn new(c0: F, c1: F) -> Self {
        Self([c0, c1])
    }

    #[inline(always)]
    pub const fn from_base(c0: F) -> Self {
        Self([c0, F::ZERO])
    }

    #[inline(always)]
    pub const fn coeffs(self) -> [F; 2] {
        self.0
    }

    #[inline(always)]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.0[0].to_le_bytes());
        out[8..16].copy_from_slice(&self.0[1].to_le_bytes());
        out
    }

    #[inline(always)]
    pub fn from_le_bytes(bytes: [u8; 16]) -> Result<Self, FieldError> {
        let mut b0 = [0u8; 8];
        let mut b1 = [0u8; 8];
        b0.copy_from_slice(&bytes[0..8]);
        b1.copy_from_slice(&bytes[8..16]);
        Ok(Self([F::from_le_bytes(b0)?, F::from_le_bytes(b1)?]))
    }

    #[inline(always)]
    pub fn from_le_slice(slice: &[u8]) -> Result<Self, FieldError> {
        if slice.len() != Self::BYTES {
            return Err(FieldError::InvalidByteLength {
                expected: Self::BYTES,
                actual: slice.len(),
            });
        }
        let mut buf = [0u8; 16];
        buf.copy_from_slice(slice);
        Self::from_le_bytes(buf)
    }

    #[inline(always)]
    pub const fn add_const(self, rhs: Self) -> Self {
        Self([self.0[0].add_const(rhs.0[0]), self.0[1].add_const(rhs.0[1])])
    }

    #[inline(always)]
    pub const fn sub_const(self, rhs: Self) -> Self {
        Self([self.0[0].sub_const(rhs.0[0]), self.0[1].sub_const(rhs.0[1])])
    }

    #[inline(always)]
    pub const fn neg_const(self) -> Self {
        Self([self.0[0].neg_const(), self.0[1].neg_const()])
    }

    #[inline(always)]
    pub const fn double(self) -> Self {
        Self([self.0[0].double(), self.0[1].double()])
    }

    #[inline(always)]
    pub const fn mul_base(self, rhs: F) -> Self {
        Self([self.0[0].mul_const(rhs), self.0[1].mul_const(rhs)])
    }

    /// Karatsuba multiplication in F_p[u] / (u^2 - 7): 3 base-field multiplications.
    #[inline(always)]
    pub const fn mul_const(self, rhs: Self) -> Self {
        let [a0, a1] = self.0;
        let [b0, b1] = rhs.0;

        let v0 = a0.mul_const(b0);
        let v1 = a1.mul_const(b1);
        let c0 = v0.add_const(v1.mul_by_non_residue());
        let c1 = a0
            .add_const(a1)
            .mul_const(b0.add_const(b1))
            .sub_const(v0)
            .sub_const(v1);

        Self([c0, c1])
    }

    /// Complex/quadratic squaring in F_p[u] / (u^2 - 7): 2 general base-field multiplications.
    #[inline(always)]
    pub const fn square(self) -> Self {
        let [a0, a1] = self.0;
        let ab = a0.mul_const(a1);
        let a1_nr = a1.mul_by_non_residue();
        let c0 = a0
            .add_const(a1)
            .mul_const(a0.add_const(a1_nr))
            .sub_const(ab.add_const(ab.mul_by_non_residue()));
        let c1 = ab.double();
        Self([c0, c1])
    }

    /// Linear interpolation (1 - t) * a + t * b = a + t * (b - a).
    #[inline(always)]
    pub const fn lerp(a: Self, b: Self, t: Self) -> Self {
        a.add_const(t.mul_const(b.sub_const(a)))
    }

    /// Mixed linear interpolation for base-field endpoints: (1 - t) * a + t * b.
    #[inline(always)]
    pub const fn lerp_base(a: F, b: F, t: Self) -> Self {
        let diff = b.sub_const(a);
        let prod = t.mul_base(diff);
        Self([prod.0[0].add_const(a), prod.0[1]])
    }

    #[inline]
    pub const fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul_const(base);
            }
            base = base.square();
            exp >>= 1;
        }
        acc
    }

    /// Exact multiplicative inverse in F_p[u]/(u^2 - 7) via quadratic norm a0^2 - 7*a1^2.
    pub const fn inv(self) -> Option<Self> {
        let [a0, a1] = self.0;
        let norm = a0.square().sub_const(a1.square().mul_by_non_residue());
        match norm.inv() {
            Some(inv_norm) => Some(Self([
                a0.mul_const(inv_norm),
                a1.neg_const().mul_const(inv_norm),
            ])),
            None => None,
        }
    }
}

impl Add for K {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self.add_const(rhs)
    }
}

impl AddAssign for K {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.add_const(rhs);
    }
}

impl Sub for K {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.sub_const(rhs)
    }
}

impl SubAssign for K {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.sub_const(rhs);
    }
}

impl Neg for K {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.neg_const()
    }
}

impl Mul for K {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.mul_const(rhs)
    }
}

impl MulAssign for K {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_const(rhs);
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
        if n % p == 0 {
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

/// Verify that p = 2^64 - 2^32 + 1 is prime, supports 2^32-smooth multiplicative subgroups,
/// and that u^2 - 7 is irreducible over F_p (7 is a quadratic non-residue), matching repro/data/check.py.
pub fn verify_field_parameters() -> Result<(), FieldError> {
    let expected_p: u128 = (1u128 << 64) - (1u128 << 32) + 1;
    if GOLDILOCKS_P as u128 != expected_p {
        return Err(FieldError::InvalidFieldParameters(
            "GOLDILOCKS_P != 2^64 - 2^32 + 1".into(),
        ));
    }
    if !is_prime_u64(GOLDILOCKS_P) {
        return Err(FieldError::InvalidFieldParameters(
            "GOLDILOCKS_P failed primality test".into(),
        ));
    }
    if (GOLDILOCKS_P - 1) % 2 != 0 {
        return Err(FieldError::InvalidFieldParameters(
            "2 does not divide p - 1".into(),
        ));
    }
    let quad_char = F(QUADRATIC_NON_RESIDUE).pow((GOLDILOCKS_P - 1) / 2);
    let expected_quad_char = F(GOLDILOCKS_P - 1);
    if quad_char != expected_quad_char || quad_char == F::ONE {
        return Err(FieldError::InvalidFieldParameters(format!(
            "7^((p-1)/2) = {:?}, expected {:?} != 1",
            quad_char, expected_quad_char
        )));
    }
    // Verify p - 1 = 2^32 * 3 * 5 * 17 * 257 * 65537 and that 7 is a primitive root of F_p^*.
    let fact_prod: u64 = (1u64 << 32) * 3 * 5 * 17 * 257 * 65537;
    if fact_prod != GOLDILOCKS_P - 1 {
        return Err(FieldError::InvalidFieldParameters(
            "unexpected factorization of p - 1".into(),
        ));
    }
    for q in [2u64, 3, 5, 17, 257, 65537] {
        if F(QUADRATIC_NON_RESIDUE).pow((GOLDILOCKS_P - 1) / q) == F::ONE {
            return Err(FieldError::InvalidFieldParameters(format!(
                "7 is not a primitive root (order divides (p-1)/{q})"
            )));
        }
    }
    let g32 = F(QUADRATIC_NON_RESIDUE).pow((GOLDILOCKS_P - 1) >> TWO_ADICITY);
    if g32.as_u64() != TWO_ADIC_GENERATOR {
        return Err(FieldError::InvalidFieldParameters(format!(
            "TWO_ADIC_GENERATOR mismatch: got {}, expected {}",
            g32.as_u64(),
            TWO_ADIC_GENERATOR
        )));
    }
    if g32.pow(1u64 << 31) != F(GOLDILOCKS_P - 1) || g32.pow(1u64 << 32) != F::ONE {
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
        verify_field_parameters().expect("Goldilocks and quadratic extension must verify");
    }

    #[test]
    fn base_field_edge_cases() {
        let vals = [
            0u64,
            1,
            2,
            7,
            EPSILON,
            1u64 << 32,
            GOLDILOCKS_P - 2,
            GOLDILOCKS_P - 1,
        ];
        for &a in &vals {
            for &b in &vals {
                let fa = F(a);
                let fb = F(b);
                let sum_ref = ((a as u128 + b as u128) % GOLDILOCKS_P as u128) as u64;
                assert_eq!((fa + fb).as_u64(), sum_ref);

                let sub_ref =
                    ((a as u128 + GOLDILOCKS_P as u128 - b as u128) % GOLDILOCKS_P as u128) as u64;
                assert_eq!((fa - fb).as_u64(), sub_ref);

                let mul_ref = ((a as u128 * b as u128) % GOLDILOCKS_P as u128) as u64;
                assert_eq!((fa * fb).as_u64(), mul_ref);
            }
            if a != 0 {
                let fa = F(a);
                assert_eq!(fa * fa.inv().unwrap(), F::ONE);
            }
        }
        assert_eq!(
            F::reduce128(u128::MAX).as_u64(),
            (u128::MAX % GOLDILOCKS_P as u128) as u64
        );
        assert!(F::from_le_bytes(GOLDILOCKS_P.to_le_bytes()).is_err());
        assert!(F::from_le_bytes(u64::MAX.to_le_bytes()).is_err());
    }

    #[test]
    fn extension_field_identities() {
        let a = K::new(F(123456789012345), F(GOLDILOCKS_P - 3));
        let b = K::new(F(42), F(1u64 << 40));
        let c = K::new(F(7), F(GOLDILOCKS_P - 1));

        assert_eq!(K::BYTES, 16);
        assert_eq!(a * b, b * a);
        assert_eq!((a * b) * c, a * (b * c));
        assert_eq!(a * (b + c), a * b + a * c);
        assert_eq!(a * a, a.square());
        assert_eq!(b * b, b.square());
        assert_eq!(c * c, c.square());
        assert_eq!(a * a.inv().unwrap(), K::ONE);
        assert_eq!(b * b.inv().unwrap(), K::ONE);
        assert_eq!(c * c.inv().unwrap(), K::ONE);
        assert!(K::ZERO.inv().is_none());

        // u^2 == 7
        let u = K::new(F::ZERO, F::ONE);
        assert_eq!(u * u, K::from_base(F(7)));
        assert_eq!(u.square(), K::from_base(F(7)));

        // lerp_base matches lerp
        assert_eq!(
            K::lerp_base(F(17), F(GOLDILOCKS_P - 5), a),
            K::lerp(K::from_base(F(17)), K::from_base(F(GOLDILOCKS_P - 5)), a)
        );

        // Roundtrip 16-byte canonical LE bytes
        let bytes = a.to_le_bytes();
        assert_eq!(bytes.len(), 16);
        assert_eq!(K::from_le_bytes(bytes).unwrap(), a);
        let mut bad = bytes;
        bad[8..16].copy_from_slice(&GOLDILOCKS_P.to_le_bytes());
        assert!(K::from_le_bytes(bad).is_err());
    }
}

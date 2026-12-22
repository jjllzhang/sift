use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::sync::OnceLock;

/// Goldilocks prime p = 2^64 - 2^32 + 1.
pub const GOLDILOCKS_P: u64 = 0xFFFF_FFFF_0000_0001;
/// Epsilon = 2^64 - p = 2^32 - 1.
pub const EPSILON: u64 = 0xFFFF_FFFF;
/// Quadratic non-residue and primitive root of F_p^* (also a cubic non-residue since 3 | p - 1).
pub const QUADRATIC_NON_RESIDUE: u64 = 7;
/// Default quadratic extension degree [K2 : F_p] = 2 (Q = p^2).
pub const EXT_DEGREE: usize = 2;
/// Cubic extension degree [K3 : F_p] = 3 (Q = p^3).
pub const CUBIC_EXT_DEGREE: usize = 3;
/// Expected cubic character 7^((p-1)/3) mod p != 1 confirming u^3 - 7 is irreducible over F_p.
pub const CUBIC_NON_RESIDUE_CHAR: u64 = 0xFFFF_FFFE_0000_0001;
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

    /// Reduce a 192-bit sum `lo + hi * 2^128` modulo Goldilocks `p = 2^64 - 2^32 + 1`.
    /// Uses the exact identity `2^128 = 2^32 * 2^96 ≡ -2^32 (mod p)`, valid for all `hi < 2^32`.
    #[inline(always)]
    pub const fn reduce_u128_carry(lo: u128, hi: u64) -> Self {
        debug_assert!(hi < (1u64 << 32));
        Self::reduce128(lo).sub_const(Self(hi << 32))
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

/// Minimal static-dispatch trait for Goldilocks extension fields (K2 = F_{p^2}, K3 = F_{p^3}).
pub trait ExtField:
    Copy
    + Clone
    + Default
    + PartialEq
    + Eq
    + std::hash::Hash
    + fmt::Debug
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Neg<Output = Self>
    + Mul<Output = Self>
    + MulAssign
{
    const DEGREE: usize;
    const BYTES: usize;
    const ZERO: Self;
    const ONE: Self;

    fn from_base(c0: F) -> Self;
    fn mul_base(self, rhs: F) -> Self;
    fn double(self) -> Self;
    fn square(self) -> Self;
    fn lerp(a: Self, b: Self, t: Self) -> Self;
    fn lerp_base(a: F, b: F, t: Self) -> Self;
    fn inv(self) -> Option<Self>;
    fn from_base_limbs(limbs: &[F]) -> Self;
    fn as_base_limbs(&self) -> &[F];
    fn write_le(self, dst: &mut [u8]);
    fn extend_le(self, dst: &mut Vec<u8>);
    fn from_le_slice(slice: &[u8]) -> Result<Self, FieldError>;

    /// Compute `sum_i a[i].mul_base(b[i])` using deferred 192-bit Goldilocks accumulation.
    fn dot_ext_base(a: &[Self], b: &[F]) -> Self;
    /// Compute `sum_i a[i] * b[i]` using deferred 192-bit Goldilocks accumulation.
    fn dot_ext_ext(a: &[Self], b: &[Self]) -> Self;
}

/// Quadratic extension field K2 = F_p[u] / (u^2 - 7) ~= F_{p^2}, canonical LE encoding of 16 bytes.
#[derive(Copy, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(C)]
pub struct K2(pub [F; 2]);

/// Default quadratic extension type alias preserving existing API compatibility.
pub type K = K2;

impl fmt::Debug for K2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "K2({}, {})", self.0[0].0, self.0[1].0)
    }
}

impl K2 {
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

impl Add for K2 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self.add_const(rhs)
    }
}

impl AddAssign for K2 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.add_const(rhs);
    }
}

impl Sub for K2 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.sub_const(rhs)
    }
}

impl SubAssign for K2 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.sub_const(rhs);
    }
}

impl Neg for K2 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.neg_const()
    }
}

impl Mul for K2 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.mul_const(rhs)
    }
}

impl MulAssign for K2 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_const(rhs);
    }
}

impl ExtField for K2 {
    const DEGREE: usize = EXT_DEGREE;
    const BYTES: usize = Self::BYTES;
    const ZERO: Self = Self::ZERO;
    const ONE: Self = Self::ONE;

    #[inline(always)]
    fn from_base(c0: F) -> Self {
        Self::from_base(c0)
    }

    #[inline(always)]
    fn mul_base(self, rhs: F) -> Self {
        Self::mul_base(self, rhs)
    }

    #[inline(always)]
    fn double(self) -> Self {
        Self::double(self)
    }

    #[inline(always)]
    fn square(self) -> Self {
        Self::square(self)
    }

    #[inline(always)]
    fn lerp(a: Self, b: Self, t: Self) -> Self {
        Self::lerp(a, b, t)
    }

    #[inline(always)]
    fn lerp_base(a: F, b: F, t: Self) -> Self {
        Self::lerp_base(a, b, t)
    }

    #[inline(always)]
    fn inv(self) -> Option<Self> {
        Self::inv(self)
    }

    #[inline(always)]
    fn from_base_limbs(limbs: &[F]) -> Self {
        debug_assert_eq!(limbs.len(), Self::DEGREE);
        Self([limbs[0], limbs[1]])
    }

    #[inline(always)]
    fn as_base_limbs(&self) -> &[F] {
        &self.0
    }

    #[inline(always)]
    fn write_le(self, dst: &mut [u8]) {
        debug_assert_eq!(dst.len(), Self::BYTES);
        dst[0..8].copy_from_slice(&self.0[0].to_le_bytes());
        dst[8..16].copy_from_slice(&self.0[1].to_le_bytes());
    }

    #[inline(always)]
    fn extend_le(self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.to_le_bytes());
    }

    #[inline(always)]
    fn from_le_slice(slice: &[u8]) -> Result<Self, FieldError> {
        Self::from_le_slice(slice)
    }

    #[inline]
    fn dot_ext_base(a: &[Self], b: &[F]) -> Self {
        debug_assert_eq!(a.len(), b.len());
        let mut total = Self::ZERO;
        // Chunk by <= 2^20 so each `hi` carry stays well below 2^32.
        for (ac, bc) in a.chunks(1 << 20).zip(b.chunks(1 << 20)) {
            let (mut lo0, mut hi0) = (0u128, 0u64);
            let (mut lo1, mut hi1) = (0u128, 0u64);
            for (av, &bv) in ac.iter().zip(bc.iter()) {
                let b64 = bv.as_u64() as u128;
                let (n0, c0) = lo0.overflowing_add((av.0[0].as_u64() as u128) * b64);
                lo0 = n0;
                hi0 += c0 as u64;
                let (n1, c1) = lo1.overflowing_add((av.0[1].as_u64() as u128) * b64);
                lo1 = n1;
                hi1 += c1 as u64;
            }
            total += Self([
                F::reduce_u128_carry(lo0, hi0),
                F::reduce_u128_carry(lo1, hi1),
            ]);
        }
        total
    }

    #[inline]
    fn dot_ext_ext(a: &[Self], b: &[Self]) -> Self {
        debug_assert_eq!(a.len(), b.len());
        let mut total = Self::ZERO;
        // Chunk by <= 2^20 so each `hi` carry (<= 2 * 2^20) stays well below 2^32.
        for (ac, bc) in a.chunks(1 << 20).zip(b.chunks(1 << 20)) {
            let (mut lo00, mut hi00) = (0u128, 0u64);
            let (mut lo11, mut hi11) = (0u128, 0u64);
            let (mut lo01, mut hi01) = (0u128, 0u64);
            for (av, bv) in ac.iter().zip(bc.iter()) {
                let a0 = av.0[0].as_u64() as u128;
                let a1 = av.0[1].as_u64() as u128;
                let b0 = bv.0[0].as_u64() as u128;
                let b1 = bv.0[1].as_u64() as u128;

                let (n00, c00) = lo00.overflowing_add(a0 * b0);
                lo00 = n00;
                hi00 += c00 as u64;
                let (n11, c11) = lo11.overflowing_add(a1 * b1);
                lo11 = n11;
                hi11 += c11 as u64;
                let (n01a, c01a) = lo01.overflowing_add(a0 * b1);
                let (n01b, c01b) = n01a.overflowing_add(a1 * b0);
                lo01 = n01b;
                hi01 += (c01a as u64) + (c01b as u64);
            }
            let r00 = F::reduce_u128_carry(lo00, hi00);
            let r11 = F::reduce_u128_carry(lo11, hi11);
            let r01 = F::reduce_u128_carry(lo01, hi01);
            total += Self([r00 + r11.mul_by_non_residue(), r01]);
        }
        total
    }
}

/// Cubic extension field K3 = F_p[u] / (u^3 - 7) ~= F_{p^3}, canonical LE encoding of 24 bytes.
#[derive(Copy, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(C)]
pub struct K3(pub [F; 3]);

impl fmt::Debug for K3 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "K3({}, {}, {})", self.0[0].0, self.0[1].0, self.0[2].0)
    }
}

impl K3 {
    pub const ZERO: Self = Self([F::ZERO, F::ZERO, F::ZERO]);
    pub const ONE: Self = Self([F::ONE, F::ZERO, F::ZERO]);
    pub const BYTES: usize = 24;

    #[inline(always)]
    pub const fn new(c0: F, c1: F, c2: F) -> Self {
        Self([c0, c1, c2])
    }

    #[inline(always)]
    pub const fn from_base(c0: F) -> Self {
        Self([c0, F::ZERO, F::ZERO])
    }

    #[inline(always)]
    pub const fn coeffs(self) -> [F; 3] {
        self.0
    }

    #[inline(always)]
    pub fn to_le_bytes(self) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[0..8].copy_from_slice(&self.0[0].to_le_bytes());
        out[8..16].copy_from_slice(&self.0[1].to_le_bytes());
        out[16..24].copy_from_slice(&self.0[2].to_le_bytes());
        out
    }

    #[inline(always)]
    pub fn from_le_bytes(bytes: [u8; 24]) -> Result<Self, FieldError> {
        let mut b0 = [0u8; 8];
        let mut b1 = [0u8; 8];
        let mut b2 = [0u8; 8];
        b0.copy_from_slice(&bytes[0..8]);
        b1.copy_from_slice(&bytes[8..16]);
        b2.copy_from_slice(&bytes[16..24]);
        Ok(Self([
            F::from_le_bytes(b0)?,
            F::from_le_bytes(b1)?,
            F::from_le_bytes(b2)?,
        ]))
    }

    #[inline(always)]
    pub fn from_le_slice(slice: &[u8]) -> Result<Self, FieldError> {
        if slice.len() != Self::BYTES {
            return Err(FieldError::InvalidByteLength {
                expected: Self::BYTES,
                actual: slice.len(),
            });
        }
        let mut buf = [0u8; 24];
        buf.copy_from_slice(slice);
        Self::from_le_bytes(buf)
    }

    #[inline(always)]
    pub const fn add_const(self, rhs: Self) -> Self {
        Self([
            self.0[0].add_const(rhs.0[0]),
            self.0[1].add_const(rhs.0[1]),
            self.0[2].add_const(rhs.0[2]),
        ])
    }

    #[inline(always)]
    pub const fn sub_const(self, rhs: Self) -> Self {
        Self([
            self.0[0].sub_const(rhs.0[0]),
            self.0[1].sub_const(rhs.0[1]),
            self.0[2].sub_const(rhs.0[2]),
        ])
    }

    #[inline(always)]
    pub const fn neg_const(self) -> Self {
        Self([
            self.0[0].neg_const(),
            self.0[1].neg_const(),
            self.0[2].neg_const(),
        ])
    }

    #[inline(always)]
    pub const fn double(self) -> Self {
        Self([self.0[0].double(), self.0[1].double(), self.0[2].double()])
    }

    #[inline(always)]
    pub const fn mul_base(self, rhs: F) -> Self {
        Self([
            self.0[0].mul_const(rhs),
            self.0[1].mul_const(rhs),
            self.0[2].mul_const(rhs),
        ])
    }

    /// Karatsuba multiplication in F_p[u] / (u^3 - 7): 6 base-field multiplications + 2 * mul_by_non_residue.
    #[inline(always)]
    pub const fn mul_const(self, rhs: Self) -> Self {
        let [a0, a1, a2] = self.0;
        let [b0, b1, b2] = rhs.0;

        let v0 = a0.mul_const(b0);
        let v1 = a1.mul_const(b1);
        let v2 = a2.mul_const(b2);

        let cross12 = a1
            .add_const(a2)
            .mul_const(b1.add_const(b2))
            .sub_const(v1)
            .sub_const(v2);
        let c0 = v0.add_const(cross12.mul_by_non_residue());

        let cross01 = a0
            .add_const(a1)
            .mul_const(b0.add_const(b1))
            .sub_const(v0)
            .sub_const(v1);
        let c1 = cross01.add_const(v2.mul_by_non_residue());

        let cross02 = a0
            .add_const(a2)
            .mul_const(b0.add_const(b2))
            .sub_const(v0)
            .sub_const(v2);
        let c2 = cross02.add_const(v1);

        Self([c0, c1, c2])
    }

    /// Chung-Hasan squaring in F_p[u] / (u^3 - 7): 5 base-field multiplications + 2 * mul_by_non_residue.
    #[inline(always)]
    pub const fn square(self) -> Self {
        let [a0, a1, a2] = self.0;

        let s0 = a0.square();
        let s1 = a0.mul_const(a1).double();
        let s2 = a0.sub_const(a1).add_const(a2).square();
        let s3 = a1.mul_const(a2).double();
        let s4 = a2.square();

        let c0 = s0.add_const(s3.mul_by_non_residue());
        let c1 = s1.add_const(s4.mul_by_non_residue());
        let c2 = s1.add_const(s2).add_const(s3).sub_const(s0).sub_const(s4);

        Self([c0, c1, c2])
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
        Self([prod.0[0].add_const(a), prod.0[1], prod.0[2]])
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

    /// Exact multiplicative inverse in F_p[u]/(u^3 - 7) via adjugate / cubic norm (1 base inv).
    pub const fn inv(self) -> Option<Self> {
        let [a0, a1, a2] = self.0;
        let t0 = a0.square().sub_const(a1.mul_const(a2).mul_by_non_residue());
        let t1 = a2.square().mul_by_non_residue().sub_const(a0.mul_const(a1));
        let t2 = a1.square().sub_const(a0.mul_const(a2));

        let norm = a0.mul_const(t0).add_const(
            a2.mul_const(t1)
                .add_const(a1.mul_const(t2))
                .mul_by_non_residue(),
        );
        match norm.inv() {
            Some(inv_norm) => Some(Self([
                t0.mul_const(inv_norm),
                t1.mul_const(inv_norm),
                t2.mul_const(inv_norm),
            ])),
            None => None,
        }
    }
}

impl Add for K3 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self.add_const(rhs)
    }
}

impl AddAssign for K3 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.add_const(rhs);
    }
}

impl Sub for K3 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.sub_const(rhs)
    }
}

impl SubAssign for K3 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.sub_const(rhs);
    }
}

impl Neg for K3 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.neg_const()
    }
}

impl Mul for K3 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.mul_const(rhs)
    }
}

impl MulAssign for K3 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_const(rhs);
    }
}

impl ExtField for K3 {
    const DEGREE: usize = CUBIC_EXT_DEGREE;
    const BYTES: usize = Self::BYTES;
    const ZERO: Self = Self::ZERO;
    const ONE: Self = Self::ONE;

    #[inline(always)]
    fn from_base(c0: F) -> Self {
        Self::from_base(c0)
    }

    #[inline(always)]
    fn mul_base(self, rhs: F) -> Self {
        Self::mul_base(self, rhs)
    }

    #[inline(always)]
    fn double(self) -> Self {
        Self::double(self)
    }

    #[inline(always)]
    fn square(self) -> Self {
        Self::square(self)
    }

    #[inline(always)]
    fn lerp(a: Self, b: Self, t: Self) -> Self {
        Self::lerp(a, b, t)
    }

    #[inline(always)]
    fn lerp_base(a: F, b: F, t: Self) -> Self {
        Self::lerp_base(a, b, t)
    }

    #[inline(always)]
    fn inv(self) -> Option<Self> {
        Self::inv(self)
    }

    #[inline(always)]
    fn from_base_limbs(limbs: &[F]) -> Self {
        debug_assert_eq!(limbs.len(), Self::DEGREE);
        Self([limbs[0], limbs[1], limbs[2]])
    }

    #[inline(always)]
    fn as_base_limbs(&self) -> &[F] {
        &self.0
    }

    #[inline(always)]
    fn write_le(self, dst: &mut [u8]) {
        debug_assert_eq!(dst.len(), Self::BYTES);
        dst[0..8].copy_from_slice(&self.0[0].to_le_bytes());
        dst[8..16].copy_from_slice(&self.0[1].to_le_bytes());
        dst[16..24].copy_from_slice(&self.0[2].to_le_bytes());
    }

    #[inline(always)]
    fn extend_le(self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.to_le_bytes());
    }

    #[inline(always)]
    fn from_le_slice(slice: &[u8]) -> Result<Self, FieldError> {
        Self::from_le_slice(slice)
    }

    #[inline]
    fn dot_ext_base(a: &[Self], b: &[F]) -> Self {
        debug_assert_eq!(a.len(), b.len());
        let mut total = Self::ZERO;
        for (ac, bc) in a.chunks(1 << 20).zip(b.chunks(1 << 20)) {
            let (mut lo0, mut hi0) = (0u128, 0u64);
            let (mut lo1, mut hi1) = (0u128, 0u64);
            let (mut lo2, mut hi2) = (0u128, 0u64);
            for (av, &bv) in ac.iter().zip(bc.iter()) {
                let b64 = bv.as_u64() as u128;
                let (n0, c0) = lo0.overflowing_add((av.0[0].as_u64() as u128) * b64);
                lo0 = n0;
                hi0 += c0 as u64;
                let (n1, c1) = lo1.overflowing_add((av.0[1].as_u64() as u128) * b64);
                lo1 = n1;
                hi1 += c1 as u64;
                let (n2, c2) = lo2.overflowing_add((av.0[2].as_u64() as u128) * b64);
                lo2 = n2;
                hi2 += c2 as u64;
            }
            total += Self([
                F::reduce_u128_carry(lo0, hi0),
                F::reduce_u128_carry(lo1, hi1),
                F::reduce_u128_carry(lo2, hi2),
            ]);
        }
        total
    }

    #[inline]
    fn dot_ext_ext(a: &[Self], b: &[Self]) -> Self {
        debug_assert_eq!(a.len(), b.len());
        let mut total = Self::ZERO;
        // Chunk by <= 2^20 so max carry (<= 3 * 2^20) stays well below 2^32.
        for (ac, bc) in a.chunks(1 << 20).zip(b.chunks(1 << 20)) {
            let (mut lo0, mut hi0) = (0u128, 0u64);
            let (mut lo1, mut hi1) = (0u128, 0u64);
            let (mut lo2, mut hi2) = (0u128, 0u64);
            let (mut lo3, mut hi3) = (0u128, 0u64);
            let (mut lo4, mut hi4) = (0u128, 0u64);
            for (av, bv) in ac.iter().zip(bc.iter()) {
                let a0 = av.0[0].as_u64() as u128;
                let a1 = av.0[1].as_u64() as u128;
                let a2 = av.0[2].as_u64() as u128;
                let b0 = bv.0[0].as_u64() as u128;
                let b1 = bv.0[1].as_u64() as u128;
                let b2 = bv.0[2].as_u64() as u128;

                let (n, c) = lo0.overflowing_add(a0 * b0);
                lo0 = n;
                hi0 += c as u64;

                let (n, c1) = lo1.overflowing_add(a0 * b1);
                let (n, c2) = n.overflowing_add(a1 * b0);
                lo1 = n;
                hi1 += (c1 as u64) + (c2 as u64);

                let (n, c1) = lo2.overflowing_add(a0 * b2);
                let (n, c2) = n.overflowing_add(a1 * b1);
                let (n, c3) = n.overflowing_add(a2 * b0);
                lo2 = n;
                hi2 += (c1 as u64) + (c2 as u64) + (c3 as u64);

                let (n, c1) = lo3.overflowing_add(a1 * b2);
                let (n, c2) = n.overflowing_add(a2 * b1);
                lo3 = n;
                hi3 += (c1 as u64) + (c2 as u64);

                let (n, c) = lo4.overflowing_add(a2 * b2);
                lo4 = n;
                hi4 += c as u64;
            }
            let r0 = F::reduce_u128_carry(lo0, hi0);
            let r1 = F::reduce_u128_carry(lo1, hi1);
            let r2 = F::reduce_u128_carry(lo2, hi2);
            let r3 = F::reduce_u128_carry(lo3, hi3);
            let r4 = F::reduce_u128_carry(lo4, hi4);
            total += Self([
                r0 + r3.mul_by_non_residue(),
                r1 + r4.mul_by_non_residue(),
                r2,
            ]);
        }
        total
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
/// and that both u^2 - 7 and u^3 - 7 are irreducible over F_p (7 is a primitive root, hence both
/// a quadratic and cubic non-residue), matching repro/data/check.py.
pub fn verify_field_parameters() -> Result<(), FieldError> {
    static VERIFIED: OnceLock<Result<(), FieldError>> = OnceLock::new();
    VERIFIED
        .get_or_init(verify_field_parameters_uncached)
        .clone()
}

fn verify_field_parameters_uncached() -> Result<(), FieldError> {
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
    if (GOLDILOCKS_P - 1) % 3 != 0 {
        return Err(FieldError::InvalidFieldParameters(
            "3 does not divide p - 1".into(),
        ));
    }
    let cubic_char = F(QUADRATIC_NON_RESIDUE).pow((GOLDILOCKS_P - 1) / 3);
    let expected_cubic_char = F(CUBIC_NON_RESIDUE_CHAR);
    if cubic_char != expected_cubic_char || cubic_char == F::ONE {
        return Err(FieldError::InvalidFieldParameters(format!(
            "7^((p-1)/3) = {:?}, expected {:?} != 1",
            cubic_char, expected_cubic_char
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

    fn naive_k3_mul(a: K3, b: K3) -> K3 {
        let [a0, a1, a2] = a.coeffs();
        let [b0, b1, b2] = b.coeffs();
        let nr = F(QUADRATIC_NON_RESIDUE);
        let c0 = a0 * b0 + nr * (a1 * b2 + a2 * b1);
        let c1 = a0 * b1 + a1 * b0 + nr * (a2 * b2);
        let c2 = a0 * b2 + a1 * b1 + a2 * b0;
        K3::new(c0, c1, c2)
    }

    #[test]
    fn cubic_extension_field_identities_and_naive_equivalence() {
        assert_eq!(K3::BYTES, 24);
        assert_eq!(K3::DEGREE, 3);
        assert_eq!(std::mem::size_of::<K3>(), 24);
        assert_eq!(std::mem::size_of::<K2>(), 16);

        // u^3 == 7 and u^2 != 7, u != 0
        let u = K3::new(F::ZERO, F::ONE, F::ZERO);
        let u2 = u * u;
        assert_eq!(u2, K3::new(F::ZERO, F::ZERO, F::ONE));
        assert_eq!(u.square(), u2);
        assert_eq!(u2 * u, K3::from_base(F(QUADRATIC_NON_RESIDUE)));

        // Base embedding homomorphism F -> K3
        let fx = F(0x1234_5678_9abc_def0);
        let fy = F(GOLDILOCKS_P - 19);
        assert_eq!(
            K3::from_base(fx) + K3::from_base(fy),
            K3::from_base(fx + fy)
        );
        assert_eq!(
            K3::from_base(fx) * K3::from_base(fy),
            K3::from_base(fx * fy)
        );
        assert_eq!(
            K3::from_base(fx).inv().unwrap(),
            K3::from_base(fx.inv().unwrap())
        );

        let samples = [
            K3::ZERO,
            K3::ONE,
            u,
            u2,
            K3::new(F(123456789012345), F(GOLDILOCKS_P - 3), F(42)),
            K3::new(
                F(GOLDILOCKS_P - 1),
                F(GOLDILOCKS_P - 2),
                F(GOLDILOCKS_P - 1),
            ),
            K3::new(F(7), F(1u64 << 40), F(EPSILON)),
            K3::new(F::ZERO, F(999_999_937), F(1u64 << 32)),
        ];

        for &a in &samples {
            assert_eq!(a.square(), naive_k3_mul(a, a));
            assert_eq!(a * a, a.square());
            assert_eq!(a.double(), a + a);
            assert_eq!(a + (-a), K3::ZERO);
            assert_eq!(a.mul_base(fx), a * K3::from_base(fx));
            assert_eq!(
                K3::lerp_base(fx, fy, a),
                K3::lerp(K3::from_base(fx), K3::from_base(fy), a)
            );

            if a == K3::ZERO {
                assert!(a.inv().is_none());
            } else {
                let inv = a.inv().expect("nonzero K3 element must be invertible");
                assert_eq!(a * inv, K3::ONE);
                assert_eq!(inv * a, K3::ONE);
            }

            // Roundtrip 24-byte canonical LE encoding via both inherent and trait methods
            let bytes = a.to_le_bytes();
            assert_eq!(K3::from_le_bytes(bytes).unwrap(), a);
            assert_eq!(<K3 as ExtField>::from_le_slice(&bytes).unwrap(), a);
            let mut buf = [0u8; 24];
            a.write_le(&mut buf);
            assert_eq!(buf, bytes);
            let mut vec_buf = Vec::new();
            a.extend_le(&mut vec_buf);
            assert_eq!(vec_buf.as_slice(), &bytes);

            for &b in &samples {
                let prod = a * b;
                assert_eq!(prod, naive_k3_mul(a, b));
                assert_eq!(prod, b * a);
                for &c in &samples {
                    assert_eq!((a * b) * c, a * (b * c));
                    assert_eq!(a * (b + c), a * b + a * c);
                }
            }
        }

        // Reject non-canonical limb in any of the 3 positions
        for limb_idx in 0..3 {
            let mut bad = K3::ONE.to_le_bytes();
            bad[limb_idx * 8..(limb_idx + 1) * 8].copy_from_slice(&GOLDILOCKS_P.to_le_bytes());
            assert!(K3::from_le_bytes(bad).is_err());
            assert!(K3::from_le_slice(&bad).is_err());
        }
        assert!(K3::from_le_slice(&[0u8; 16]).is_err());
    }

    #[test]
    fn deferred_192bit_dot_products_match_schoolbook() {
        // Stress carry generation with near-p elements as well as pseudo-random inputs.
        let n = 513usize;
        let bf: Vec<F> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    F(GOLDILOCKS_P - 1 - (i as u64 % 5))
                } else {
                    F::from_u64((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa)
                }
            })
            .collect();
        let ak2: Vec<K2> = (0..n)
            .map(|i| {
                K2::new(
                    F(GOLDILOCKS_P - 1 - (i as u64 % 7)),
                    F::from_u64((i as u64).wrapping_mul(17) + 3),
                )
            })
            .collect();
        let bk2: Vec<K2> = (0..n)
            .map(|i| {
                K2::new(
                    F::from_u64((i as u64).wrapping_mul(31) + 9),
                    F(GOLDILOCKS_P - 1 - (i as u64 % 11)),
                )
            })
            .collect();
        let ak3: Vec<K3> = (0..n)
            .map(|i| {
                K3::new(
                    F(GOLDILOCKS_P - 1 - (i as u64 % 7)),
                    F(GOLDILOCKS_P - 1 - (i as u64 % 13)),
                    F::from_u64((i as u64).wrapping_mul(29) + 5),
                )
            })
            .collect();
        let bk3: Vec<K3> = (0..n)
            .map(|i| {
                K3::new(
                    F(GOLDILOCKS_P - 1 - (i as u64 % 17)),
                    F::from_u64((i as u64).wrapping_mul(41) + 11),
                    F(GOLDILOCKS_P - 1 - (i as u64 % 3)),
                )
            })
            .collect();

        let ref_k2_f = ak2
            .iter()
            .zip(bf.iter())
            .fold(K2::ZERO, |acc, (&a, &b)| acc + a.mul_base(b));
        assert_eq!(K2::dot_ext_base(&ak2, &bf), ref_k2_f);

        let ref_k2_k2 = ak2
            .iter()
            .zip(bk2.iter())
            .fold(K2::ZERO, |acc, (&a, &b)| acc + a * b);
        assert_eq!(K2::dot_ext_ext(&ak2, &bk2), ref_k2_k2);

        let ref_k3_f = ak3
            .iter()
            .zip(bf.iter())
            .fold(K3::ZERO, |acc, (&a, &b)| acc + a.mul_base(b));
        assert_eq!(K3::dot_ext_base(&ak3, &bf), ref_k3_f);

        let ref_k3_k3 = ak3
            .iter()
            .zip(bk3.iter())
            .fold(K3::ZERO, |acc, (&a, &b)| acc + a * b);
        assert_eq!(K3::dot_ext_ext(&ak3, &bk3), ref_k3_k3);
    }
}

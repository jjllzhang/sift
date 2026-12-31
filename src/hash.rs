use crate::sift::params::Plan;
use serde::{Deserialize, Serialize};
use sha3::{Digest as Sha3Digest, Sha3_256};

pub type Digest = [u8; 32];

/// SHA3-256 Keccak-f[1600] absorption rate in bytes.
pub const SHA3_RATE_BYTES: usize = 136;
/// Canonical fixed-length Merkle node header size in bytes.
pub const MERKLE_HEADER_BYTES: usize = 16;

// Strictly disjoint domain separation tags.
pub const TAG_PARAMS: u8 = 0x00;
pub const TAG_MERKLE_LEAF: u8 = 0x01;
pub const TAG_MERKLE_INTERNAL: u8 = 0x02;
pub const TAG_FS_REQUEST: u8 = 0x10;
pub const TAG_FS_LINK: u8 = 0x12;
pub const TAG_FS_CHALLENGE: u8 = 0x13;

// Leaf / internal element kind bytes inside the 16-byte Merkle header.
pub const MERKLE_KIND_LEAF_F: u8 = 0x00;
pub const MERKLE_KIND_LEAF_K: u8 = 0x01;
pub const MERKLE_KIND_INTERNAL: u8 = 0x02;

/// Dedicated `tree_index` for the Canopy auxiliary `Y = Enc_1(Z)` Merkle tree in block 1,
/// strictly disjoint from standard block indices `0..16`.
pub const TREE_IDX_CANOPY_Y: u8 = 0x80;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HashKind {
    Sha3_256,
    Blake3,
}

impl HashKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            HashKind::Sha3_256 => "sha3-256",
            HashKind::Blake3 => "blake3",
        }
    }
}

/// Static-dispatch hash backend supporting SHA3-256 and BLAKE3 (with 16-way AVX-512 batching).
pub trait HashBackend: Copy + Clone + Default + Send + Sync + 'static {
    const KIND: HashKind;
    const NAME: &'static str;
    const RATE_BYTES: usize;

    fn hash_bytes(data: &[u8]) -> Digest;
    fn hash_parts(parts: &[&[u8]]) -> Digest;

    /// Hash multiple equal-length byte slices using SIMD multi-buffer compression when supported
    /// (bit-for-bit identical to calling `hash_bytes` on each slice).
    #[inline]
    fn hash_many_same_len(inputs: &[&[u8]], out: &mut [Digest]) {
        debug_assert_eq!(inputs.len(), out.len());
        for (dst, src) in out.iter_mut().zip(inputs.iter()) {
            *dst = Self::hash_bytes(src);
        }
    }

    /// Exact permutation/compression count for an input of `len` bytes.
    fn permutations_for_bytes(len: usize) -> u64;
}

/// Default SHA3-256 backend (136-byte Keccak-f[1600] sponge rate).
#[derive(Debug, Copy, Clone, Default)]
pub struct Sha3Backend;

impl HashBackend for Sha3Backend {
    const KIND: HashKind = HashKind::Sha3_256;
    const NAME: &'static str = "SHA3-256";
    const RATE_BYTES: usize = SHA3_RATE_BYTES;

    #[inline]
    fn hash_bytes(data: &[u8]) -> Digest {
        let mut h = Sha3_256::new();
        h.update(data);
        h.finalize().into()
    }

    #[inline]
    fn hash_parts(parts: &[&[u8]]) -> Digest {
        let mut h = Sha3_256::new();
        for p in parts {
            h.update(p);
        }
        h.finalize().into()
    }

    #[inline(always)]
    fn permutations_for_bytes(len: usize) -> u64 {
        // SHA3-256 appends at least 1 byte of 0x06..0x80 padding, matching hashwork.py:
        // 1 + floor(len / 136).
        1 + (len / SHA3_RATE_BYTES) as u64
    }
}

/// High-throughput BLAKE3 backend with 16-way AVX-512 multi-buffer hashing for equal-length inputs.
#[derive(Debug, Copy, Clone, Default)]
pub struct Blake3Backend;

impl HashBackend for Blake3Backend {
    const KIND: HashKind = HashKind::Blake3;
    const NAME: &'static str = "BLAKE3";
    const RATE_BYTES: usize = 64;

    #[inline]
    fn hash_bytes(data: &[u8]) -> Digest {
        *blake3::hash(data).as_bytes()
    }

    #[inline]
    fn hash_parts(parts: &[&[u8]]) -> Digest {
        let mut h = blake3::Hasher::new();
        for p in parts {
            h.update(p);
        }
        *h.finalize().as_bytes()
    }

    #[inline]
    fn hash_many_same_len(inputs: &[&[u8]], out: &mut [Digest]) {
        debug_assert_eq!(inputs.len(), out.len());
        let n = inputs.len();
        if n == 0 {
            return;
        }
        let len = inputs[0].len();
        debug_assert!(inputs.iter().all(|s| s.len() == len));

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if (1..=1024).contains(&len) && n >= 4 {
            #[cfg(target_feature = "avx512f")]
            let use_avx512 = true;
            #[cfg(not(target_feature = "avx512f"))]
            let use_avx512 = std::arch::is_x86_feature_detected!("avx512f");

            if use_avx512 {
                let mut offset = 0usize;
                while offset + 16 <= n {
                    let batch: [&[u8]; 16] = std::array::from_fn(|i| inputs[offset + i]);
                    let mut digests = [[0u8; 32]; 16];
                    // SAFETY: `avx512f` is available and all 16 slices share `len in 1..=1024`.
                    unsafe {
                        blake3_hash16_avx512(&batch, len, &mut digests);
                    }
                    out[offset..offset + 16].copy_from_slice(&digests);
                    offset += 16;
                }
                let rem = n - offset;
                if rem >= 4 {
                    let pad = inputs[offset];
                    let batch: [&[u8]; 16] =
                        std::array::from_fn(|i| if i < rem { inputs[offset + i] } else { pad });
                    let mut digests = [[0u8; 32]; 16];
                    // SAFETY: `avx512f` is available and all 16 slices share `len in 1..=1024`.
                    unsafe {
                        blake3_hash16_avx512(&batch, len, &mut digests);
                    }
                    out[offset..n].copy_from_slice(&digests[..rem]);
                    return;
                }
                for i in offset..n {
                    out[i] = *blake3::hash(inputs[i]).as_bytes();
                }
                return;
            }
        }

        for (dst, src) in out.iter_mut().zip(inputs.iter()) {
            *dst = *blake3::hash(src).as_bytes();
        }
    }

    #[inline(always)]
    fn permutations_for_bytes(len: usize) -> u64 {
        // BLAKE3 compresses 64-byte blocks (with tree chaining above 1024B).
        let blocks = len.max(1).div_ceil(64) as u64;
        if len > 1024 {
            let chunks = len.div_ceil(1024) as u64;
            blocks + (chunks - 1)
        } else {
            blocks
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(clippy::cast_ptr_alignment)]
mod blake3_avx512 {
    use super::Digest;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m256i, __m512i, _mm256_storeu_si256, _mm512_add_epi32, _mm512_castsi512_si256,
        _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_ror_epi32, _mm512_set1_epi32,
        _mm512_setzero_si512, _mm512_shuffle_i32x4, _mm512_unpackhi_epi32, _mm512_unpackhi_epi64,
        _mm512_unpacklo_epi32, _mm512_unpacklo_epi64, _mm512_xor_si512,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m256i, __m512i, _mm256_storeu_si256, _mm512_add_epi32, _mm512_castsi512_si256,
        _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_ror_epi32, _mm512_set1_epi32,
        _mm512_setzero_si512, _mm512_shuffle_i32x4, _mm512_unpackhi_epi32, _mm512_unpackhi_epi64,
        _mm512_unpacklo_epi32, _mm512_unpacklo_epi64, _mm512_xor_si512,
    };

    const IV: [u32; 8] = [
        0x6A09_E667,
        0xBB67_AE85,
        0x3C6E_F372,
        0xA54F_F53A,
        0x510E_527F,
        0x9B05_688C,
        0x1F83_D9AB,
        0x5BE0_CD19,
    ];
    const CHUNK_START: u32 = 1 << 0;
    const CHUNK_END: u32 = 1 << 1;
    const ROOT: u32 = 1 << 3;

    const MSG_SCHEDULE: [[usize; 16]; 7] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
        [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
        [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
        [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
        [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
        [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
    ];

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn transpose_4x4_in_lanes(
        x0: __m512i,
        x1: __m512i,
        x2: __m512i,
        x3: __m512i,
    ) -> (__m512i, __m512i, __m512i, __m512i) {
        let t0 = _mm512_unpacklo_epi32(x0, x1);
        let t1 = _mm512_unpackhi_epi32(x0, x1);
        let t2 = _mm512_unpacklo_epi32(x2, x3);
        let t3 = _mm512_unpackhi_epi32(x2, x3);
        (
            _mm512_unpacklo_epi64(t0, t2),
            _mm512_unpackhi_epi64(t0, t2),
            _mm512_unpacklo_epi64(t1, t3),
            _mm512_unpackhi_epi64(t1, t3),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn transpose_16x16_u32(rows: &[__m512i; 16]) -> [__m512i; 16] {
        // SAFETY: `avx512f` is enabled.
        unsafe {
            let mut u = [_mm512_setzero_si512(); 16];
            for g in 0..4 {
                let (a, b, c, d) = transpose_4x4_in_lanes(
                    rows[4 * g],
                    rows[4 * g + 1],
                    rows[4 * g + 2],
                    rows[4 * g + 3],
                );
                u[4 * g] = a;
                u[4 * g + 1] = b;
                u[4 * g + 2] = c;
                u[4 * g + 3] = d;
            }
            let mut m = [_mm512_setzero_si512(); 16];
            for j in 0..4 {
                let p0 = _mm512_shuffle_i32x4::<0x44>(u[j], u[4 + j]);
                let p1 = _mm512_shuffle_i32x4::<0xEE>(u[j], u[4 + j]);
                let p2 = _mm512_shuffle_i32x4::<0x44>(u[8 + j], u[12 + j]);
                let p3 = _mm512_shuffle_i32x4::<0xEE>(u[8 + j], u[12 + j]);
                m[j] = _mm512_shuffle_i32x4::<0x88>(p0, p2);
                m[4 + j] = _mm512_shuffle_i32x4::<0xDD>(p0, p2);
                m[8 + j] = _mm512_shuffle_i32x4::<0x88>(p1, p3);
                m[12 + j] = _mm512_shuffle_i32x4::<0xDD>(p1, p3);
            }
            m
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn g_vec(
        v: &mut [__m512i; 16],
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        mx: __m512i,
        my: __m512i,
    ) {
        v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), mx);
        v[d] = _mm512_ror_epi32::<16>(_mm512_xor_si512(v[d], v[a]));
        v[c] = _mm512_add_epi32(v[c], v[d]);
        v[b] = _mm512_ror_epi32::<12>(_mm512_xor_si512(v[b], v[c]));
        v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), my);
        v[d] = _mm512_ror_epi32::<8>(_mm512_xor_si512(v[d], v[a]));
        v[c] = _mm512_add_epi32(v[c], v[d]);
        v[b] = _mm512_ror_epi32::<7>(_mm512_xor_si512(v[b], v[c]));
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn round_vec(v: &mut [__m512i; 16], m: &[__m512i; 16], sched: &[usize; 16]) {
        // SAFETY: `avx512f` is enabled.
        unsafe {
            g_vec(v, 0, 4, 8, 12, m[sched[0]], m[sched[1]]);
            g_vec(v, 1, 5, 9, 13, m[sched[2]], m[sched[3]]);
            g_vec(v, 2, 6, 10, 14, m[sched[4]], m[sched[5]]);
            g_vec(v, 3, 7, 11, 15, m[sched[6]], m[sched[7]]);
            g_vec(v, 0, 5, 10, 15, m[sched[8]], m[sched[9]]);
            g_vec(v, 1, 6, 11, 12, m[sched[10]], m[sched[11]]);
            g_vec(v, 2, 7, 8, 13, m[sched[12]], m[sched[13]]);
            g_vec(v, 3, 4, 9, 14, m[sched[14]], m[sched[15]]);
        }
    }

    /// Hash 16 independent equal-length byte slices (`1 <= len <= 1024`) with 16-way AVX-512 BLAKE3.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn blake3_hash16_avx512(
        inputs: &[&[u8]; 16],
        len: usize,
        out: &mut [Digest; 16],
    ) {
        debug_assert!((1..=1024).contains(&len));
        // SAFETY: `avx512f` is enabled and all inputs have length `len`.
        unsafe {
            let zero = _mm512_setzero_si512();
            let iv0 = _mm512_set1_epi32(IV[0].cast_signed());
            let iv1 = _mm512_set1_epi32(IV[1].cast_signed());
            let iv2 = _mm512_set1_epi32(IV[2].cast_signed());
            let iv3 = _mm512_set1_epi32(IV[3].cast_signed());
            let mut cv = [
                iv0,
                iv1,
                iv2,
                iv3,
                _mm512_set1_epi32(IV[4].cast_signed()),
                _mm512_set1_epi32(IV[5].cast_signed()),
                _mm512_set1_epi32(IV[6].cast_signed()),
                _mm512_set1_epi32(IV[7].cast_signed()),
            ];

            let num_blocks = len.div_ceil(64);
            for blk_idx in 0..num_blocks {
                let blk_off = blk_idx * 64;
                let is_first = blk_idx == 0;
                let is_last = blk_idx + 1 == num_blocks;
                let blk_len = if is_last { len - blk_off } else { 64 };
                let flags = (if is_first { CHUNK_START } else { 0 })
                    | (if is_last { CHUNK_END | ROOT } else { 0 });

                let m = if blk_len == 64 {
                    let mut rows = [zero; 16];
                    for lane in 0..16 {
                        rows[lane] = _mm512_loadu_si512(
                            inputs[lane].as_ptr().add(blk_off).cast::<__m512i>(),
                        );
                    }
                    transpose_16x16_u32(&rows)
                } else if blk_len == 16 {
                    // Fast path covering all Merkle leaves (16 + 8*k bytes) and 80B internal nodes.
                    let mut x = [zero; 4];
                    for j in 0..4 {
                        let mut tmp = [0u8; 64];
                        tmp[0..16].copy_from_slice(&inputs[j][blk_off..blk_off + 16]);
                        tmp[16..32].copy_from_slice(&inputs[4 + j][blk_off..blk_off + 16]);
                        tmp[32..48].copy_from_slice(&inputs[8 + j][blk_off..blk_off + 16]);
                        tmp[48..64].copy_from_slice(&inputs[12 + j][blk_off..blk_off + 16]);
                        x[j] = _mm512_loadu_si512(tmp.as_ptr().cast::<__m512i>());
                    }
                    let (m0, m1, m2, m3) = transpose_4x4_in_lanes(x[0], x[1], x[2], x[3]);
                    let mut m = [zero; 16];
                    m[0] = m0;
                    m[1] = m1;
                    m[2] = m2;
                    m[3] = m3;
                    m
                } else {
                    let mut rows = [zero; 16];
                    for lane in 0..16 {
                        let mut padded = [0u8; 64];
                        padded[..blk_len]
                            .copy_from_slice(&inputs[lane][blk_off..blk_off + blk_len]);
                        rows[lane] = _mm512_loadu_si512(padded.as_ptr().cast::<__m512i>());
                    }
                    transpose_16x16_u32(&rows)
                };

                let mut v = [
                    cv[0],
                    cv[1],
                    cv[2],
                    cv[3],
                    cv[4],
                    cv[5],
                    cv[6],
                    cv[7],
                    iv0,
                    iv1,
                    iv2,
                    iv3,
                    zero,
                    zero,
                    _mm512_set1_epi32((blk_len as u32).cast_signed()),
                    _mm512_set1_epi32(flags.cast_signed()),
                ];

                for sched in &MSG_SCHEDULE {
                    round_vec(&mut v, &m, sched);
                }

                for i in 0..8 {
                    cv[i] = _mm512_xor_si512(v[i], v[i + 8]);
                }
            }

            // Transpose 8x16 u32 chaining values into 16 contiguous 32-byte digests.
            let (lo0, lo1, lo2, lo3) = transpose_4x4_in_lanes(cv[0], cv[1], cv[2], cv[3]);
            let (hi0, hi1, hi2, hi3) = transpose_4x4_in_lanes(cv[4], cv[5], cv[6], cv[7]);
            let lo = [lo0, lo1, lo2, lo3];
            let hi = [hi0, hi1, hi2, hi3];
            for j in 0..4 {
                let d0 = _mm512_shuffle_i32x4::<0x44>(lo[j], hi[j]);
                let d0 = _mm512_shuffle_i32x4::<0xD8>(d0, d0);
                _mm256_storeu_si256(
                    out[j].as_mut_ptr().cast::<__m256i>(),
                    _mm512_castsi512_si256(d0),
                );
                _mm256_storeu_si256(
                    out[4 + j].as_mut_ptr().cast::<__m256i>(),
                    _mm512_extracti64x4_epi64::<1>(d0),
                );

                let d1 = _mm512_shuffle_i32x4::<0xEE>(lo[j], hi[j]);
                let d1 = _mm512_shuffle_i32x4::<0xD8>(d1, d1);
                _mm256_storeu_si256(
                    out[8 + j].as_mut_ptr().cast::<__m256i>(),
                    _mm512_castsi512_si256(d1),
                );
                _mm256_storeu_si256(
                    out[12 + j].as_mut_ptr().cast::<__m256i>(),
                    _mm512_extracti64x4_epi64::<1>(d1),
                );
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use blake3_avx512::blake3_hash16_avx512;

/// Hash the full protocol + schedule parameters into a 32-byte digest.
pub fn compute_params_hash<H: HashBackend>(plan: &Plan) -> Digest {
    let canonical = plan.canonical_bytes();
    H::hash_parts(&[&[TAG_PARAMS], H::NAME.as_bytes(), &canonical])
}

/// Extract the 8-byte parameter identifier placed inside every 16-byte Merkle node header.
#[inline(always)]
pub fn params_id_from_hash(params_hash: &Digest) -> [u8; 8] {
    let mut id = [0u8; 8];
    id.copy_from_slice(&params_hash[0..8]);
    id
}

/// Canonical injective 16-byte Merkle node header binding domain tag, tree index, height,
/// element kind, node address, and protocol/schedule parameters.
#[inline(always)]
pub fn encode_merkle_header(
    domain_tag: u8,
    tree_index: u8,
    height: u8,
    elem_kind: u8,
    node_addr: u32,
    params_id: [u8; 8],
) -> [u8; MERKLE_HEADER_BYTES] {
    let mut hdr = [0u8; MERKLE_HEADER_BYTES];
    hdr[0] = domain_tag;
    hdr[1] = tree_index;
    hdr[2] = height;
    hdr[3] = elem_kind;
    hdr[4..8].copy_from_slice(&node_addr.to_le_bytes());
    hdr[8..16].copy_from_slice(&params_id);
    hdr
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake3_hash_many_matches_scalar_all_lengths_and_counts() {
        let lengths = [
            0usize, 1, 15, 16, 37, 63, 64, 65, 80, 128, 144, 272, 400, 528, 784, 1023, 1024, 1025,
            1552,
        ];
        let counts = [0usize, 1, 3, 4, 7, 8, 15, 16, 17, 23, 32, 35];
        for &len in &lengths {
            for &count in &counts {
                let bufs: Vec<Vec<u8>> = (0..count)
                    .map(|i| {
                        (0..len)
                            .map(|j| {
                                ((i.wrapping_mul(131) ^ j.wrapping_mul(17) ^ 0x5A) & 0xFF) as u8
                            })
                            .collect()
                    })
                    .collect();
                let refs: Vec<&[u8]> = bufs.iter().map(Vec::as_slice).collect();
                let mut got = vec![[0u8; 32]; count];
                Blake3Backend::hash_many_same_len(&refs, &mut got);
                for (i, s) in refs.iter().enumerate() {
                    let exp = Blake3Backend::hash_bytes(s);
                    assert_eq!(got[i], exp, "mismatch at len={len}, count={count}, idx={i}");
                }
            }
        }
    }
}

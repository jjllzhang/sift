use crate::plan::Plan;
use serde::{Deserialize, Serialize};
use sha3::{Digest as Sha3Digest, Sha3_256};

pub type Digest = [u8; 32];

/// SHA3-256 Keccak-f[1600] absorption rate in bytes.
pub const SHA3_RATE_BYTES: usize = 136;
/// Canonical fixed-length Merkle node header size in bytes (matching repro/data/hashwork.py).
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

/// Static-dispatch hash backend supporting SHA3-256 (default) and optional BLAKE3 comparison.
pub trait HashBackend: Copy + Clone + Default + Send + Sync + 'static {
    const KIND: HashKind;
    const NAME: &'static str;
    const RATE_BYTES: usize;

    fn hash_bytes(data: &[u8]) -> Digest;
    fn hash_parts(parts: &[&[u8]]) -> Digest;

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

/// Optional BLAKE3 comparison backend.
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

    #[inline(always)]
    fn permutations_for_bytes(len: usize) -> u64 {
        // BLAKE3 compresses 64-byte blocks (with tree chaining above 1024B).
        let blocks = ((len.max(1) + 63) / 64) as u64;
        if len > 1024 {
            let chunks = ((len + 1023) / 1024) as u64;
            blocks + (chunks - 1)
        } else {
            blocks
        }
    }
}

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

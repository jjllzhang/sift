use crate::field::{EXT_DEGREE, F, GOLDILOCKS_P, K};
use crate::hash::{Digest, HashBackend, TAG_FS_CHALLENGE, TAG_FS_LINK, TAG_FS_REQUEST};
use crate::plan::{PlanError, balanced_group_sizes};
use num_bigint::BigUint;
use num_integer::Integer;
use std::marker::PhantomData;

/// Modulo-reduction slack parameter zeta = 64 bits.
pub const SLACK_BITS: usize = 64;

/// Distinct logical Fiat-Shamir challenge step tags (each step is a separate RO request).
/// Direct terminal verification uses only TermQueries (no terminal batching or terminal sumcheck).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum StepTag {
    CommitSeed = 0x20,
    FoldFreshPoints = 0x22,
    FoldChallenge = 0x23,
    FoldFreshBatch = 0x24,
    ShiftSeed = 0x25,
    ShiftQueries = 0x26,
    ShiftBatch = 0x27,
    TermQueries = 0x28,
}

/// Distinct message type tags absorbed into the transcript between challenges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MsgTag {
    Root = 0x30,
    EvalVec = 0x31,
    StatementZ = 0x32,
    StatementY = 0x33,
    SumcheckQuad = 0x34,
    Slopes = 0x35,
    FreshPairs = 0x36,
    TerminalVec = 0x37,
}

/// Snapshot of transcript synchronization state and Fiat-Shamir work counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranscriptState {
    pub prev_link: Digest,
    pub round_index: u32,
    pub fs_requests: u64,
    pub fs_hash_calls: u64,
    pub fs_permutations: u64,
    pub field_draws_compressed: u64,
    pub shift_index_bits: u64,
}

/// Domain-separated Fiat-Shamir transcript with explicit 32-byte predecessor links.
#[derive(Debug, Clone)]
pub struct Transcript<H: HashBackend> {
    params_hash: Digest,
    prev_link: Digest,
    round_index: u32,
    pending_msgs: Vec<u8>,
    fs_requests: u64,
    fs_hash_calls: u64,
    fs_permutations: u64,
    field_draws_compressed: u64,
    shift_index_bits: u64,
    _marker: PhantomData<H>,
}

impl<H: HashBackend> Transcript<H> {
    pub fn new(params_hash: Digest) -> Self {
        Self {
            params_hash,
            prev_link: [0u8; 32],
            round_index: 0,
            pending_msgs: Vec::with_capacity(1024),
            fs_requests: 0,
            fs_hash_calls: 0,
            fs_permutations: 0,
            field_draws_compressed: 0,
            shift_index_bits: 0,
            _marker: PhantomData,
        }
    }

    /// Resume an opening transcript directly from the commitment seed's predecessor link (round 1).
    pub fn from_commit_link(params_hash: Digest, commit_link: Digest) -> Self {
        Self {
            params_hash,
            prev_link: commit_link,
            round_index: 1,
            pending_msgs: Vec::with_capacity(4096),
            fs_requests: 0,
            fs_hash_calls: 0,
            fs_permutations: 0,
            field_draws_compressed: 0,
            shift_index_bits: 0,
            _marker: PhantomData,
        }
    }

    pub fn state(&self) -> TranscriptState {
        TranscriptState {
            prev_link: self.prev_link,
            round_index: self.round_index,
            fs_requests: self.fs_requests,
            fs_hash_calls: self.fs_hash_calls,
            fs_permutations: self.fs_permutations,
            field_draws_compressed: self.field_draws_compressed,
            shift_index_bits: self.shift_index_bits,
        }
    }

    pub fn prev_link(&self) -> Digest {
        self.prev_link
    }

    pub fn round_index(&self) -> u32 {
        self.round_index
    }

    fn absorb_raw(&mut self, tag: MsgTag, payload: &[u8]) {
        self.pending_msgs.push(tag as u8);
        self.pending_msgs
            .extend_from_slice(&(payload.len() as u64).to_le_bytes());
        self.pending_msgs.extend_from_slice(payload);
    }

    pub fn absorb_root(&mut self, root: &Digest) {
        self.absorb_raw(MsgTag::Root, root);
    }

    pub fn absorb_k(&mut self, tag: MsgTag, v: K) {
        let bytes = v.to_le_bytes();
        self.absorb_raw(tag, &bytes);
    }

    pub fn absorb_k_slice(&mut self, tag: MsgTag, vals: &[K]) {
        let byte_len = vals.len() * K::BYTES;
        self.pending_msgs.push(tag as u8);
        self.pending_msgs
            .extend_from_slice(&(byte_len as u64).to_le_bytes());
        self.pending_msgs.reserve(byte_len);
        for v in vals {
            self.pending_msgs.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub fn absorb_quad(&mut self, h0: K, h2: K) {
        let mut buf = [0u8; 2 * K::BYTES];
        buf[0..K::BYTES].copy_from_slice(&h0.to_le_bytes());
        buf[K::BYTES..2 * K::BYTES].copy_from_slice(&h2.to_le_bytes());
        self.absorb_raw(MsgTag::SumcheckQuad, &buf);
    }

    pub fn absorb_fresh_pairs(&mut self, pairs: &[(K, K)]) {
        let byte_len = pairs.len() * 2 * K::BYTES;
        self.pending_msgs.push(MsgTag::FreshPairs as u8);
        self.pending_msgs
            .extend_from_slice(&(byte_len as u64).to_le_bytes());
        self.pending_msgs.reserve(byte_len);
        for &(p0, p1) in pairs {
            self.pending_msgs.extend_from_slice(&p0.to_le_bytes());
            self.pending_msgs.extend_from_slice(&p1.to_le_bytes());
        }
    }

    /// Execute one distinct logical random-oracle coin request, returning `out_bytes` of uniform
    /// challenge output and advancing the independent 32-byte predecessor link.
    pub fn squeeze_request(&mut self, step_tag: StepTag, out_bytes: usize) -> Vec<u8> {
        let round_le = self.round_index.to_le_bytes();
        let msg_len_le = (self.pending_msgs.len() as u64).to_le_bytes();
        let req_len = 1 + 32 + 32 + 4 + 1 + 8 + self.pending_msgs.len();

        let req_core = H::hash_parts(&[
            &[TAG_FS_REQUEST],
            &self.params_hash,
            &self.prev_link,
            &round_le,
            &[step_tag as u8],
            &msg_len_le,
            &self.pending_msgs,
        ]);
        self.fs_requests += 1;
        self.fs_hash_calls += 1;
        self.fs_permutations += H::permutations_for_bytes(req_len);

        // Derive independent 32-byte predecessor link.
        let next_link = H::hash_parts(&[&[TAG_FS_LINK], &req_core]);
        self.fs_hash_calls += 1;
        self.fs_permutations += H::permutations_for_bytes(33);

        // Expand requested challenge bytes in counter mode from req_core.
        let mut out = vec![0u8; out_bytes];
        let mut offset = 0usize;
        let mut ctr = 0u32;
        while offset < out_bytes {
            let block = H::hash_parts(&[&[TAG_FS_CHALLENGE], &req_core, &ctr.to_le_bytes()]);
            self.fs_hash_calls += 1;
            self.fs_permutations += H::permutations_for_bytes(37);
            let take = (out_bytes - offset).min(32);
            out[offset..offset + take].copy_from_slice(&block[..take]);
            offset += take;
            ctr += 1;
        }

        self.pending_msgs.clear();
        self.prev_link = next_link;
        self.round_index += 1;
        out
    }

    /// Sample `count` uniform elements of K in a single logical FS request over the space of size
    /// s = Q^count = p^(2*count), reducing a uniform (ceil(log2 s) + 64)-bit string modulo s.
    pub fn sample_k_vec(&mut self, step_tag: StepTag, count: usize) -> Vec<K> {
        assert!(count > 0, "sample_k_vec requires count >= 1");
        let base_count = EXT_DEGREE * count;
        let mut pow_cache: Vec<(usize, BigUint)> = Vec::new();
        let modulus = cached_p_pow(base_count, &mut pow_cache);
        // p is odd so p^(2*count) is never a power of 2; ceil(log2(s)) == s.bits().
        let ceil_log2_s = modulus.bits() as usize;
        let total_bits = ceil_log2_s + SLACK_BITS;
        let num_bytes = (total_bits + 7) / 8;

        let mut raw = self.squeeze_request(step_tag, num_bytes);
        let rem_bits = total_bits % 8;
        if rem_bits != 0 {
            let mask = (1u8 << rem_bits) - 1;
            raw[num_bytes - 1] &= mask;
        }

        let big_r = BigUint::from_bytes_le(&raw);
        let reduced = big_r % &modulus;

        let mut base_digits = Vec::with_capacity(base_count);
        extract_base_p(reduced, base_count, &mut pow_cache, &mut base_digits);
        debug_assert_eq!(base_digits.len(), base_count);

        self.field_draws_compressed += count as u64;
        let mut out = Vec::with_capacity(count);
        for chunk in base_digits.chunks_exact(EXT_DEGREE) {
            out.push(K::new(chunk[0], chunk[1]));
        }
        out
    }

    /// Sample a single uniform element of K in one logical FS request.
    pub fn sample_k(&mut self, step_tag: StepTag) -> K {
        self.sample_k_vec(step_tag, 1)[0]
    }

    /// Sample `num_points` evaluation points in K^dim using balanced compressed power-groups:
    /// all `num_points * groups` seeds are drawn in one logical FS request.
    pub fn sample_power_group_points(
        &mut self,
        step_tag: StepTag,
        num_points: usize,
        dim: usize,
        groups: usize,
    ) -> Result<Vec<Vec<K>>, PlanError> {
        let group_sizes = balanced_group_sizes(dim, groups)?;
        let seeds = self.sample_k_vec(step_tag, num_points * groups);
        let mut points = Vec::with_capacity(num_points);
        for p in 0..num_points {
            let mut pt = Vec::with_capacity(dim);
            for (g_idx, &g_len) in group_sizes.iter().enumerate() {
                let mut cur = seeds[p * groups + g_idx];
                for k in 0..g_len {
                    pt.push(cur);
                    if k + 1 < g_len {
                        cur = cur.square();
                    }
                }
            }
            debug_assert_eq!(pt.len(), dim);
            points.push(pt);
        }
        Ok(points)
    }

    /// Sample `count` independent uniform dyadic column indices in [0, 2^log_n) with replacement,
    /// using exact bit lengths with zero modulo bias in one logical FS request.
    pub fn sample_dyadic_indices(
        &mut self,
        step_tag: StepTag,
        log_n: usize,
        count: usize,
    ) -> Vec<usize> {
        assert!(log_n <= 32, "log_n must fit within 32 bits");
        let total_bits = log_n * count;
        let num_bytes = (total_bits + 7) / 8;
        let raw = self.squeeze_request(step_tag, num_bytes);
        self.shift_index_bits += total_bits as u64;

        let mut out = Vec::with_capacity(count);
        let mut bit_pos = 0usize;
        for _ in 0..count {
            let mut val = 0usize;
            for b in 0..log_n {
                let byte = raw[bit_pos >> 3];
                let bit = ((byte >> (bit_pos & 7)) & 1) as usize;
                val |= bit << b;
                bit_pos += 1;
            }
            out.push(val);
        }
        out
    }
}

fn cached_p_pow(exp: usize, cache: &mut Vec<(usize, BigUint)>) -> BigUint {
    if let Some((_, val)) = cache.iter().find(|&&(k, _)| k == exp) {
        return val.clone();
    }
    let val = if exp == 0 {
        BigUint::from(1u32)
    } else if exp == 1 {
        BigUint::from(GOLDILOCKS_P)
    } else {
        let half = cached_p_pow(exp / 2, cache);
        let mut sq = &half * &half;
        if exp & 1 == 1 {
            sq *= GOLDILOCKS_P;
        }
        sq
    };
    cache.push((exp, val.clone()));
    val
}

/// Divide-and-conquer base-p digit extraction: extracts `count` little-endian base-p digits.
fn extract_base_p(
    val: BigUint,
    count: usize,
    pow_cache: &mut Vec<(usize, BigUint)>,
    out: &mut Vec<F>,
) {
    if count == 0 {
        return;
    }
    if count == 1 {
        let limb = val.to_u64_digits().first().copied().unwrap_or(0);
        out.push(F::new_canonical(limb).expect("base-p digit must be < p"));
        return;
    }
    if count <= 8 {
        let p_big = BigUint::from(GOLDILOCKS_P);
        let mut cur = val;
        for _ in 0..count {
            let (q, r) = cur.div_rem(&p_big);
            let limb = r.to_u64_digits().first().copied().unwrap_or(0);
            out.push(F::new_canonical(limb).expect("base-p digit must be < p"));
            cur = q;
        }
        return;
    }
    let mid = count / 2;
    let split = cached_p_pow(mid, pow_cache);
    let (hi, lo) = val.div_rem(&split);
    extract_base_p(lo, mid, pow_cache, out);
    extract_base_p(hi, count - mid, pow_cache, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::Sha3Backend;

    #[test]
    fn sample_k_vec_matches_exact_biguint_base_p() {
        let mut t1 = Transcript::<Sha3Backend>::new([7u8; 32]);
        let mut t2 = Transcript::<Sha3Backend>::new([7u8; 32]);
        let ks = t1.sample_k_vec(StepTag::CommitSeed, 17);
        assert_eq!(ks.len(), 17);

        // Reconstruct BigUint from base-p digits and verify it matches squeezed bytes mod p^34.
        let modulus = BigUint::from(GOLDILOCKS_P).pow(34);
        let total_bits = modulus.bits() as usize + SLACK_BITS;
        let num_bytes = (total_bits + 7) / 8;
        let mut raw = t2.squeeze_request(StepTag::CommitSeed, num_bytes);
        let rem_bits = total_bits % 8;
        if rem_bits != 0 {
            raw[num_bytes - 1] &= (1u8 << rem_bits) - 1;
        }
        let expected = BigUint::from_bytes_le(&raw) % &modulus;

        let p_big = BigUint::from(GOLDILOCKS_P);
        let mut recon = BigUint::from(0u32);
        let mut pow = BigUint::from(1u32);
        for k in &ks {
            for limb in k.coeffs() {
                recon += &pow * BigUint::from(limb.as_u64());
                pow *= &p_big;
            }
        }
        assert_eq!(recon, expected);
        assert_eq!(t1.prev_link(), t2.prev_link());
        assert_eq!(t1.round_index(), t2.round_index());
    }

    #[test]
    fn power_group_squaring_structure() {
        let mut t = Transcript::<Sha3Backend>::new([3u8; 32]);
        let pts = t
            .sample_power_group_points(StepTag::CommitSeed, 3, 24, 5)
            .unwrap();
        assert_eq!(pts.len(), 3);
        // Group sizes for dim=24, groups=5 are [5, 5, 5, 5, 4].
        for pt in &pts {
            assert_eq!(pt.len(), 24);
            let mut idx = 0;
            for &g_len in &[5usize, 5, 5, 5, 4] {
                for j in 1..g_len {
                    assert_eq!(pt[idx + j], pt[idx + j - 1].square());
                }
                idx += g_len;
            }
        }
    }

    #[test]
    fn dyadic_indices_in_range() {
        let mut t = Transcript::<Sha3Backend>::new([9u8; 32]);
        let idxs = t.sample_dyadic_indices(StepTag::ShiftQueries, 21, 156);
        assert_eq!(idxs.len(), 156);
        for &idx in &idxs {
            assert!(idx < (1 << 21));
        }
    }
}

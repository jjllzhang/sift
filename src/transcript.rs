use crate::field::{ExtField, F, GOLDILOCKS_P, K3};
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

    pub fn absorb_k<E: ExtField>(&mut self, tag: MsgTag, v: E) {
        let mut buf = [0u8; K3::BYTES];
        v.write_le(&mut buf[..E::BYTES]);
        self.absorb_raw(tag, &buf[..E::BYTES]);
    }

    pub fn absorb_k_slice<E: ExtField>(&mut self, tag: MsgTag, vals: &[E]) {
        let byte_len = vals.len() * E::BYTES;
        self.pending_msgs.push(tag as u8);
        self.pending_msgs
            .extend_from_slice(&(byte_len as u64).to_le_bytes());
        self.pending_msgs.reserve(byte_len);
        for &v in vals {
            v.extend_le(&mut self.pending_msgs);
        }
    }

    pub fn absorb_quad<E: ExtField>(&mut self, h0: E, h2: E) {
        let mut buf = [0u8; 2 * K3::BYTES];
        h0.write_le(&mut buf[0..E::BYTES]);
        h2.write_le(&mut buf[E::BYTES..2 * E::BYTES]);
        self.absorb_raw(MsgTag::SumcheckQuad, &buf[..2 * E::BYTES]);
    }

    pub fn absorb_fresh_pairs<E: ExtField>(&mut self, pairs: &[(E, E)]) {
        let byte_len = pairs.len() * 2 * E::BYTES;
        self.pending_msgs.push(MsgTag::FreshPairs as u8);
        self.pending_msgs
            .extend_from_slice(&(byte_len as u64).to_le_bytes());
        self.pending_msgs.reserve(byte_len);
        for &(p0, p1) in pairs {
            p0.extend_le(&mut self.pending_msgs);
            p1.extend_le(&mut self.pending_msgs);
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

    /// Sample `count` uniform elements of E in a single logical FS request over the space of size
    /// s = Q^count = p^(E::DEGREE * count), reducing a uniform (ceil(log2 s) + 64)-bit string modulo s.
    pub fn sample_k_vec<E: ExtField>(&mut self, step_tag: StepTag, count: usize) -> Vec<E> {
        assert!(count > 0, "sample_k_vec requires count >= 1");
        let base_count = E::DEGREE * count;
        let mut pow_cache: Vec<(usize, BigUint)> = Vec::new();
        let modulus = cached_p_pow(base_count, &mut pow_cache);
        // p is odd so p^(DEGREE * count) is never a power of 2; ceil(log2(s)) == s.bits().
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
        for chunk in base_digits.chunks_exact(E::DEGREE) {
            out.push(E::from_base_limbs(chunk));
        }
        out
    }

    /// Sample a single uniform element of E in one logical FS request.
    pub fn sample_k<E: ExtField>(&mut self, step_tag: StepTag) -> E {
        self.sample_k_vec(step_tag, 1)[0]
    }

    /// Sample `num_points` evaluation points in E^dim using balanced compressed power-groups:
    /// all `num_points * groups` seeds are drawn in one logical FS request.
    pub fn sample_power_group_points<E: ExtField>(
        &mut self,
        step_tag: StepTag,
        num_points: usize,
        dim: usize,
        groups: usize,
    ) -> Result<Vec<Vec<E>>, PlanError> {
        let group_sizes = balanced_group_sizes(dim, groups)?;
        let seeds: Vec<E> = self.sample_k_vec(step_tag, num_points * groups);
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
    use crate::field::{K2, K3};
    use crate::hash::{Blake3Backend, Sha3Backend};

    fn check_sample_k_vec_exact<H: HashBackend, E: ExtField>(count: usize) {
        let mut t1 = Transcript::<H>::new([7u8; 32]);
        let mut t2 = Transcript::<H>::new([7u8; 32]);
        let ks: Vec<E> = t1.sample_k_vec(StepTag::CommitSeed, count);
        assert_eq!(ks.len(), count);

        let modulus = BigUint::from(GOLDILOCKS_P).pow((E::DEGREE * count) as u32);
        let total_bits = modulus.bits() as usize + SLACK_BITS;
        let num_bytes = (total_bits + 7) / 8;
        let mut raw = t2.squeeze_request(StepTag::CommitSeed, num_bytes);
        let rem_bits = total_bits % 8;
        if rem_bits != 0 {
            let mask = (1u8 << rem_bits) - 1;
            raw[num_bytes - 1] &= mask;
        }
        let expected = BigUint::from_bytes_le(&raw) % &modulus;

        let p_big = BigUint::from(GOLDILOCKS_P);
        let mut recon = BigUint::from(0u32);
        let mut pow = BigUint::from(1u32);
        for k in &ks {
            for &limb in k.as_base_limbs() {
                recon += &pow * BigUint::from(limb.as_u64());
                pow *= &p_big;
            }
        }
        assert_eq!(recon, expected);
        assert_eq!(t1.prev_link(), t2.prev_link());
        assert_eq!(t1.round_index(), t2.round_index());
    }

    #[test]
    fn sample_k_vec_matches_exact_biguint_base_p() {
        check_sample_k_vec_exact::<Sha3Backend, K2>(17);
        check_sample_k_vec_exact::<Blake3Backend, K2>(17);
        check_sample_k_vec_exact::<Sha3Backend, K3>(17);
        check_sample_k_vec_exact::<Blake3Backend, K3>(17);
    }

    #[test]
    fn power_group_squaring_structure() {
        let mut t2 = Transcript::<Sha3Backend>::new([3u8; 32]);
        let pts2: Vec<Vec<K2>> = t2
            .sample_power_group_points(StepTag::CommitSeed, 3, 24, 5)
            .unwrap();
        assert_eq!(pts2.len(), 3);
        for pt in &pts2 {
            assert_eq!(pt.len(), 24);
            let mut idx = 0;
            for &g_len in &[5usize, 5, 5, 5, 4] {
                for j in 1..g_len {
                    assert_eq!(pt[idx + j], pt[idx + j - 1].square());
                }
                idx += g_len;
            }
        }

        let mut t3 = Transcript::<Blake3Backend>::new([5u8; 32]);
        let pts3: Vec<Vec<K3>> = t3
            .sample_power_group_points(StepTag::CommitSeed, 4, 22, 18)
            .unwrap();
        assert_eq!(pts3.len(), 4);
        let expected_sizes = balanced_group_sizes(22, 18).unwrap();
        for pt in &pts3 {
            assert_eq!(pt.len(), 22);
            let mut idx = 0;
            for &g_len in &expected_sizes {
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
        let idxs = t.sample_dyadic_indices(StepTag::ShiftQueries, 28, 156);
        assert_eq!(idxs.len(), 156);
        for &idx in &idxs {
            assert!(idx < (1 << 28));
        }
    }
}

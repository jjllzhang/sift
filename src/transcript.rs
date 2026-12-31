use crate::algebra::field::{
    BASE_BYTES, CUBIC_EXT_DEGREE, ExtensionField, F, GOLDILOCKS_P, Goldilocks, ext_bytes,
    ext_extend_le, ext_write_le,
};
use crate::hash::{Digest, HashBackend, TAG_FS_CHALLENGE, TAG_FS_LINK, TAG_FS_REQUEST};
use crate::sift::params::{PlanError, balanced_group_sizes};
use crate::sift::proof::BlockOpening;
use std::marker::PhantomData;

/// Legacy slack constant kept for API compatibility (current `sample_k_vec` uses exact unbiased
/// per-limb rejection sampling over `[0, p)` with zero modulo bias).
pub const SLACK_BITS: usize = 64;

/// Counter-mode expansion batch size matching 16-way AVX-512 BLAKE3 multi-buffer hashing.
const FS_COUNTER_BATCH: usize = 16;

/// Distinct logical Fiat-Shamir challenge step tags (each step is a separate RO request).
/// Direct terminal verification uses only TermQueries (no terminal batching or terminal sumcheck).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum StepTag {
    CommitSeed = 0x20,
    CanopyEarlySeed = 0x21,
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
    EarlyEvalVec = 0x38,
    ShiftOpening = 0x39,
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

/// Domain-separated Fiat-Shamir transcript with explicit 32-byte predecessor links and
/// unbiased per-limb rejection sampling accelerated via batched counter-mode hashing.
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

    /// Resume an opening transcript directly from the commitment phase's predecessor link
    /// and round index (`1` for standard commitments, `2` for Canopy commitments).
    pub fn from_commit_state(
        params_hash: Digest,
        commit_link: Digest,
        commit_round_index: u32,
    ) -> Self {
        Self {
            params_hash,
            prev_link: commit_link,
            round_index: commit_round_index,
            pending_msgs: Vec::with_capacity(4096),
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
        Self::from_commit_state(params_hash, commit_link, 1)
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

    pub fn absorb_k<E: ExtensionField<Goldilocks>>(&mut self, tag: MsgTag, v: E) {
        let eb = ext_bytes::<E>();
        let mut buf = [0u8; CUBIC_EXT_DEGREE * BASE_BYTES];
        ext_write_le(v, &mut buf[..eb]);
        self.absorb_raw(tag, &buf[..eb]);
    }

    pub fn absorb_k_slice<E: ExtensionField<Goldilocks>>(&mut self, tag: MsgTag, vals: &[E]) {
        let byte_len = vals.len() * ext_bytes::<E>();
        self.pending_msgs.push(tag as u8);
        self.pending_msgs
            .extend_from_slice(&(byte_len as u64).to_le_bytes());
        self.pending_msgs.reserve(byte_len);
        for &v in vals {
            ext_extend_le(v, &mut self.pending_msgs);
        }
    }

    pub fn absorb_quad<E: ExtensionField<Goldilocks>>(&mut self, h0: E, h2: E) {
        let eb = ext_bytes::<E>();
        let mut buf = [0u8; 2 * CUBIC_EXT_DEGREE * BASE_BYTES];
        ext_write_le(h0, &mut buf[0..eb]);
        ext_write_le(h2, &mut buf[eb..2 * eb]);
        self.absorb_raw(MsgTag::SumcheckQuad, &buf[..2 * eb]);
    }

    pub fn absorb_fresh_pairs<E: ExtensionField<Goldilocks>>(&mut self, pairs: &[(E, E)]) {
        let byte_len = pairs.len() * 2 * ext_bytes::<E>();
        self.pending_msgs.push(MsgTag::FreshPairs as u8);
        self.pending_msgs
            .extend_from_slice(&(byte_len as u64).to_le_bytes());
        self.pending_msgs.reserve(byte_len);
        for &(p0, p1) in pairs {
            ext_extend_le(p0, &mut self.pending_msgs);
            ext_extend_le(p1, &mut self.pending_msgs);
        }
    }

    /// Absorb a structured opening's exact canonical wire bytes before sampling `ShiftBatch`.
    pub fn absorb_opening<E: ExtensionField<Goldilocks>>(&mut self, opening: &BlockOpening<E>) {
        let byte_len = opening.serialized_len();
        self.pending_msgs.push(MsgTag::ShiftOpening as u8);
        self.pending_msgs
            .extend_from_slice(&(byte_len as u64).to_le_bytes());
        self.pending_msgs.reserve(byte_len);
        let before = self.pending_msgs.len();
        opening.write_bytes(&mut self.pending_msgs);
        debug_assert_eq!(self.pending_msgs.len() - before, byte_len);
    }

    /// Absorb a verified canonical opening byte slice directly (zero-copy verifier counterpart
    /// to [`Transcript::absorb_opening`]).
    pub fn absorb_shift_opening_bytes(&mut self, opening_bytes: &[u8]) {
        self.absorb_raw(MsgTag::ShiftOpening, opening_bytes);
    }

    /// Finalize one logical random-oracle request, advancing `prev_link` and `round_index`
    /// and returning `req_core` for counter-mode challenge expansion.
    fn start_request(&mut self, step_tag: StepTag) -> Digest {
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

        self.pending_msgs.clear();
        self.prev_link = next_link;
        self.round_index += 1;
        req_core
    }

    /// Expand `count` (`<= FS_COUNTER_BATCH`) 32-byte counter blocks starting at `start_ctr`
    /// using `H::hash_many_same_len` (16-way AVX-512 BLAKE3 when active).
    #[inline]
    fn expand_counter_batch(
        &mut self,
        req_core: &Digest,
        start_ctr: u32,
        count: usize,
        out: &mut [Digest],
    ) {
        debug_assert!(count <= FS_COUNTER_BATCH && out.len() == count);
        if count == 0 {
            return;
        }
        let mut bufs = [[0u8; 37]; FS_COUNTER_BATCH];
        for (i, slot) in bufs.iter_mut().enumerate().take(count) {
            slot[0] = TAG_FS_CHALLENGE;
            slot[1..33].copy_from_slice(req_core);
            slot[33..37].copy_from_slice(&(start_ctr + i as u32).to_le_bytes());
        }
        let mut refs: [&[u8]; FS_COUNTER_BATCH] = [&[]; FS_COUNTER_BATCH];
        for (r, b) in refs.iter_mut().zip(bufs.iter()).take(count) {
            *r = b;
        }
        H::hash_many_same_len(&refs[..count], out);
        self.fs_hash_calls += count as u64;
        self.fs_permutations += (count as u64) * H::permutations_for_bytes(37);
    }

    /// Execute one distinct logical random-oracle coin request, returning `out_bytes` of uniform
    /// challenge output and advancing the independent 32-byte predecessor link.
    pub fn squeeze_request(&mut self, step_tag: StepTag, out_bytes: usize) -> Vec<u8> {
        let req_core = self.start_request(step_tag);
        let mut out = vec![0u8; out_bytes];
        let total_blocks = out_bytes.div_ceil(32);
        let mut blocks = [[0u8; 32]; FS_COUNTER_BATCH];
        let mut ctr = 0usize;
        while ctr < total_blocks {
            let batch = (total_blocks - ctr).min(FS_COUNTER_BATCH);
            self.expand_counter_batch(&req_core, ctr as u32, batch, &mut blocks[..batch]);
            for (i, block) in blocks.iter().take(batch).enumerate() {
                let offset = (ctr + i) * 32;
                let take = (out_bytes - offset).min(32);
                out[offset..offset + take].copy_from_slice(&block[..take]);
            }
            ctr += batch;
        }
        out
    }

    /// Sample `count` exact uniform elements of `E` in a single logical FS request via unbiased
    /// per-limb rejection sampling over `[0, GOLDILOCKS_P)` (`P(reject) = (2^32 - 1)/2^64`).
    ///
    /// Runs in `O(E::DIMENSION * count)` time using 16-way SIMD counter-mode expansion,
    /// eliminating big-integer base-`p` extraction spikes on high-group schedules.
    pub fn sample_k_vec<E: ExtensionField<Goldilocks>>(
        &mut self,
        step_tag: StepTag,
        count: usize,
    ) -> Vec<E> {
        assert!(count > 0, "sample_k_vec requires count >= 1");
        let req_core = self.start_request(step_tag);
        let base_count = E::DIMENSION * count;
        let mut base_digits = Vec::with_capacity(base_count);
        let mut blocks = [[0u8; 32]; FS_COUNTER_BATCH];
        let mut ctr = 0u32;

        while base_digits.len() < base_count {
            let remaining = base_count - base_digits.len();
            let need_blocks = remaining.div_ceil(4).min(FS_COUNTER_BATCH);
            self.expand_counter_batch(&req_core, ctr, need_blocks, &mut blocks[..need_blocks]);
            ctr = ctr
                .checked_add(need_blocks as u32)
                .expect("FS counter overflow");

            'blocks: for block in blocks.iter().take(need_blocks) {
                for &word_bytes in block.as_chunks::<8>().0 {
                    let v = u64::from_le_bytes(word_bytes);
                    if v < GOLDILOCKS_P {
                        base_digits.push(F::new(v));
                        if base_digits.len() == base_count {
                            break 'blocks;
                        }
                    }
                }
            }
        }

        self.field_draws_compressed += count as u64;
        let mut out = Vec::with_capacity(count);
        for chunk in base_digits.chunks_exact(E::DIMENSION) {
            out.push(
                E::from_basis_coefficients_slice(chunk).expect("chunk length equals E::DIMENSION"),
            );
        }
        out
    }

    /// Sample a single uniform element of `E` in one logical FS request.
    pub fn sample_k<E: ExtensionField<Goldilocks>>(&mut self, step_tag: StepTag) -> E {
        self.sample_k_vec(step_tag, 1)[0]
    }

    /// Sample `num_points` evaluation points in `E^dim` using balanced compressed power-groups:
    /// all `num_points * groups` seeds are drawn in one logical FS request.
    pub fn sample_power_group_points<E: ExtensionField<Goldilocks>>(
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

    /// Sample `count` independent uniform dyadic column indices in `[0, 2^log_n)` with replacement,
    /// using exact bit lengths with zero modulo bias in one logical FS request.
    pub fn sample_dyadic_indices(
        &mut self,
        step_tag: StepTag,
        log_n: usize,
        count: usize,
    ) -> Vec<usize> {
        assert!(log_n <= 32, "log_n must fit within 32 bits");
        let total_bits = log_n * count;
        let num_bytes = total_bits.div_ceil(8);
        let raw = self.squeeze_request(step_tag, num_bytes);
        self.shift_index_bits += total_bits as u64;

        let mut indices = Vec::with_capacity(count);
        if log_n == 0 {
            indices.resize(count, 0);
            return indices;
        }
        let mut bit_pos = 0usize;
        for _ in 0..count {
            let mut val = 0u64;
            for b in 0..log_n {
                let byte = raw[(bit_pos + b) >> 3];
                let bit = (byte >> ((bit_pos + b) & 7)) & 1;
                val |= (bit as u64) << b;
            }
            bit_pos += log_n;
            indices.push(val as usize);
        }
        indices
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::field::{K2, K3, PrimeCharacteristicRing, PrimeField64};
    use crate::hash::{Blake3Backend, Sha3Backend};

    fn check_sample_k_vec_rejection<H: HashBackend, E: ExtensionField<Goldilocks>>(count: usize) {
        let mut t1 = Transcript::<H>::new([7u8; 32]);
        let mut t2 = Transcript::<H>::new([7u8; 32]);
        let ks: Vec<E> = t1.sample_k_vec(StepTag::CommitSeed, count);
        assert_eq!(ks.len(), count);

        let base_count = E::DIMENSION * count;
        let raw = t2.squeeze_request(StepTag::CommitSeed, (base_count + 4) * 8);
        let mut expected_limbs = Vec::with_capacity(base_count);
        for &chunk in raw.as_chunks::<8>().0 {
            let v = u64::from_le_bytes(chunk);
            if v < GOLDILOCKS_P {
                expected_limbs.push(v);
                if expected_limbs.len() == base_count {
                    break;
                }
            }
        }
        let got_limbs: Vec<u64> = ks
            .iter()
            .flat_map(|k| {
                k.as_basis_coefficients_slice()
                    .iter()
                    .map(|c| c.as_canonical_u64())
            })
            .collect();
        assert_eq!(got_limbs, expected_limbs);
        assert_eq!(t1.prev_link(), t2.prev_link());
        assert_eq!(t1.round_index(), t2.round_index());
        assert_eq!(t1.state().fs_requests, 1);
        assert_eq!(t1.state().field_draws_compressed, count as u64);
    }

    #[test]
    fn sample_k_vec_matches_exact_per_limb_rejection_stream() {
        check_sample_k_vec_rejection::<Sha3Backend, K2>(17);
        check_sample_k_vec_rejection::<Blake3Backend, K2>(17);
        check_sample_k_vec_rejection::<Sha3Backend, K3>(17);
        check_sample_k_vec_rejection::<Blake3Backend, K3>(17);
        check_sample_k_vec_rejection::<Blake3Backend, K2>(127);
        check_sample_k_vec_rejection::<Blake3Backend, K3>(193);
        check_sample_k_vec_rejection::<Blake3Backend, K3>(620);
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

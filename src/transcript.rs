use crate::algebra::field::{EPSILON, ExtField, F, GOLDILOCKS_P, K3};
use crate::hash::{Digest, HashBackend, TAG_FS_CHALLENGE, TAG_FS_LINK, TAG_FS_REQUEST};
use crate::sift::params::{PlanError, balanced_group_sizes};
use crate::utils::join;
use num_bigint::BigUint;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::{Arc, OnceLock, RwLock};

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
    parallel_extract: bool,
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
            parallel_extract: false,
            _marker: PhantomData,
        }
    }

    /// Enable or disable parallel divide-and-conquer base-p digit extraction for large draws.
    #[inline]
    pub fn set_parallel(&mut self, parallel: bool) {
        self.parallel_extract = parallel;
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
            parallel_extract: false,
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
        let mod_entry = cached_p_pow(base_count);
        // p is odd so p^(DEGREE * count) is never a power of 2; ceil(log2(s)) == s.bits().
        let ceil_log2_s = mod_entry.bits;
        let total_bits = ceil_log2_s + SLACK_BITS;
        let num_bytes = total_bits.div_ceil(8);

        let mut raw = self.squeeze_request(step_tag, num_bytes);
        let rem_bits = total_bits % 8;
        if rem_bits != 0 {
            let mask = (1u8 << rem_bits) - 1;
            raw[num_bytes - 1] &= mask;
        }

        let raw_u64 = bytes_le_to_u64_limbs(&raw);
        let reduced = rem_small_quotient_u64(&raw_u64, &mod_entry.pow_u64);

        let mut base_digits = vec![F::ZERO; base_count];
        extract_base_p_u64(&reduced, &mut base_digits, self.parallel_extract);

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
        let num_bytes = total_bits.div_ceil(8);
        let raw = self.squeeze_request(step_tag, num_bytes);
        self.shift_index_bits += total_bits as u64;

        let mut out = Vec::with_capacity(count);
        if log_n == 0 {
            out.resize(count, 0);
            return out;
        }
        let mask = (1u64 << log_n) - 1;
        let mut bit_pos = 0usize;
        for _ in 0..count {
            let byte_idx = bit_pos >> 3;
            let bit_off = bit_pos & 7;
            // Read up to 8 bytes starting at `byte_idx` (32 bits + 7-bit offset <= 39 bits <= 5 bytes).
            let word = if byte_idx + 8 <= raw.len() {
                u64::from_le_bytes(raw[byte_idx..byte_idx + 8].try_into().unwrap())
            } else {
                let mut tmp = [0u8; 8];
                let avail = raw.len() - byte_idx;
                tmp[..avail].copy_from_slice(&raw[byte_idx..]);
                u64::from_le_bytes(tmp)
            };
            out.push(((word >> bit_off) & mask) as usize);
            bit_pos += log_n;
        }
        out
    }
}

/// Leaf threshold below which division-free in-place `u64` limb extraction is faster than
/// divide-and-conquer Barrett splitting.
const LEAF_BASE_P_THRESHOLD: usize = 48;

/// Karatsuba schoolbook cutoff in 64-bit limbs.
const KARATSUBA_SCHOOLBOOK_THRESHOLD: usize = 32;

/// Parallel Karatsuba threshold in half-length `m` (64-bit limbs).
const KARATSUBA_PAR_THRESHOLD: usize = 64;

#[inline]
fn trim_u64(v: &mut Vec<u64>) {
    while v.last() == Some(&0) {
        v.pop();
    }
}

#[inline]
fn trim_slice(mut s: &[u64]) -> &[u64] {
    while let Some((&0, rest)) = s.split_last() {
        s = rest;
    }
    s
}

#[inline]
fn bits_u64(s: &[u64]) -> usize {
    let s = trim_slice(s);
    match s.last() {
        None => 0,
        Some(&top) => (s.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
    }
}

#[inline]
fn cmp_u64(a: &[u64], b: &[u64]) -> Ordering {
    let a = trim_slice(a);
    let b = trim_slice(b);
    match a.len().cmp(&b.len()) {
        Ordering::Equal => {
            for (&x, &y) in a.iter().rev().zip(b.iter().rev()) {
                match x.cmp(&y) {
                    Ordering::Equal => {}
                    ord => return ord,
                }
            }
            Ordering::Equal
        }
        ord => ord,
    }
}

fn bytes_le_to_u64_limbs(bytes: &[u8]) -> Vec<u64> {
    let mut out = Vec::with_capacity(bytes.len().div_ceil(8));
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        out.push(u64::from_le_bytes(c.try_into().unwrap()));
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tmp = [0u8; 8];
        tmp[..rem.len()].copy_from_slice(rem);
        out.push(u64::from_le_bytes(tmp));
    }
    trim_u64(&mut out);
    out
}

fn u64_limbs_to_biguint(limbs: &[u64]) -> BigUint {
    let mut u32s = Vec::with_capacity(limbs.len() * 2);
    for &w in limbs {
        u32s.push(w as u32);
        u32s.push((w >> 32) as u32);
    }
    BigUint::new(u32s)
}

fn add_u64(a: &[u64], b: &[u64]) -> Vec<u64> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut out = Vec::with_capacity(long.len() + 1);
    let mut carry = 0u128;
    for i in 0..short.len() {
        let s = (long[i] as u128) + (short[i] as u128) + carry;
        out.push(s as u64);
        carry = s >> 64;
    }
    for &x in &long[short.len()..] {
        let s = (x as u128) + carry;
        out.push(s as u64);
        carry = s >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
    out
}

#[inline]
fn add_one_u64(v: &mut Vec<u64>) {
    for w in v.iter_mut() {
        let (nw, overflow) = w.overflowing_add(1);
        *w = nw;
        if !overflow {
            return;
        }
    }
    v.push(1);
}

#[inline]
fn add_assign_shifted(dst: &mut [u64], src: &[u64], shift: usize) {
    let mut carry = 0u128;
    for (d, &s) in dst[shift..].iter_mut().zip(src.iter()) {
        let sum = (*d as u128) + (s as u128) + carry;
        *d = sum as u64;
        carry = sum >> 64;
    }
    let mut idx = shift + src.len();
    while carry != 0 {
        let sum = (dst[idx] as u128) + carry;
        dst[idx] = sum as u64;
        carry = sum >> 64;
        idx += 1;
    }
}

#[inline]
fn sub_assign_in_place(a: &mut [u64], b: &[u64]) {
    let b = trim_slice(b);
    let mut borrow = 0u128;
    for i in 0..b.len() {
        let av = a[i] as u128;
        let sub = (b[i] as u128) + borrow;
        if av >= sub {
            a[i] = (av - sub) as u64;
            borrow = 0;
        } else {
            a[i] = ((1u128 << 64) + av - sub) as u64;
            borrow = 1;
        }
    }
    let mut idx = b.len();
    while borrow != 0 {
        let av = a[idx] as u128;
        if av >= borrow {
            a[idx] = (av - borrow) as u64;
            borrow = 0;
        } else {
            a[idx] = ((1u128 << 64) + av - borrow) as u64;
            borrow = 1;
        }
        idx += 1;
    }
}

fn mul_u64_scalar(a: &[u64], b: u64) -> Vec<u64> {
    if a.is_empty() || b == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(a.len() + 1);
    let mut carry = 0u128;
    let b128 = b as u128;
    for &x in a {
        let prod = (x as u128) * b128 + carry;
        out.push(prod as u64);
        carry = prod >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
    out
}

fn mul_u64_schoolbook(a: &[u64], b: &[u64], out: &mut [u64]) {
    let na = a.len();
    let nb = b.len();
    out[..na + nb].fill(0);
    if na == 0 || nb == 0 {
        return;
    }
    let mut i = 0usize;
    while i + 1 < na {
        let a0 = a[i] as u128;
        let a1 = a[i + 1] as u128;
        if a0 == 0 && a1 == 0 {
            i += 2;
            continue;
        }
        let mut b_prev = b[0] as u128;
        let p0 = (out[i] as u128) + a0 * b_prev;
        out[i] = p0 as u64;
        let mut c0 = p0 >> 64;
        let mut c1 = 0u128;
        for j in 1..nb {
            let bj = b[j] as u128;
            let q0 = (out[i + j] as u128) + a0 * bj + c0;
            c0 = q0 >> 64;
            let q1 = (q0 as u64 as u128) + a1 * b_prev + c1;
            out[i + j] = q1 as u64;
            c1 = q1 >> 64;
            b_prev = bj;
        }
        let tail = c0 + a1 * b_prev + c1;
        out[i + nb] = tail as u64;
        out[i + nb + 1] = (tail >> 64) as u64;
        i += 2;
    }
    if i < na {
        let ai = a[i];
        if ai != 0 {
            let mut carry = 0u128;
            let ai128 = ai as u128;
            let dst = &mut out[i..i + nb];
            for (d, &bj) in dst.iter_mut().zip(b.iter()) {
                let acc = (*d as u128) + ai128 * (bj as u128) + carry;
                *d = acc as u64;
                carry = acc >> 64;
            }
            out[i + nb] = carry as u64;
        }
    }
}

/// Scratch words required for allocation-free sequential Karatsuba on operands of length `<= n`.
#[inline]
fn karatsuba_scratch_len(n: usize) -> usize {
    if n <= KARATSUBA_SCHOOLBOOK_THRESHOLD {
        0
    } else {
        // Each level needs `sa` (m+1) + `sb` (m+1) + `z1` (2m+2) = 4m + 4 <= 2n + 8 words;
        // geometric sum <= 4n + 32 * log2(n) <= 6n + 64.
        6 * n + 64
    }
}

/// Write `a + b` into `dst` (must have len >= max(a.len(), b.len()) + 1), returning written length.
#[inline]
fn add_u64_into(a: &[u64], b: &[u64], dst: &mut [u64]) -> usize {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut carry = 0u128;
    for i in 0..short.len() {
        let s = (long[i] as u128) + (short[i] as u128) + carry;
        dst[i] = s as u64;
        carry = s >> 64;
    }
    for i in short.len()..long.len() {
        let s = (long[i] as u128) + carry;
        dst[i] = s as u64;
        carry = s >> 64;
    }
    if carry != 0 {
        dst[long.len()] = carry as u64;
        long.len() + 1
    } else {
        long.len()
    }
}

/// Allocation-free sequential 64-bit Karatsuba writing exact `a * b` into `out[..a.len() + b.len()]`.
fn mul_u64_karatsuba_seq(a: &[u64], b: &[u64], out: &mut [u64], scratch: &mut [u64]) {
    let total = a.len() + b.len();
    let mut a = trim_slice(a);
    let mut b = trim_slice(b);
    if a.is_empty() || b.is_empty() {
        out[..total].fill(0);
        return;
    }
    if a.len() < b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    let eff = a.len() + b.len();
    if b.len() <= KARATSUBA_SCHOOLBOOK_THRESHOLD {
        mul_u64_schoolbook(a, b, &mut out[..eff]);
        out[eff..total].fill(0);
        return;
    }
    if a.len() > 2 * b.len() {
        out[..total].fill(0);
        let chunk = b.len();
        let (prod_buf, rest) = scratch.split_at_mut(chunk + b.len());
        for (idx, a_part) in a.chunks(chunk).enumerate() {
            let plen = a_part.len() + b.len();
            mul_u64_karatsuba_seq(a_part, b, &mut prod_buf[..plen], rest);
            add_assign_shifted(&mut out[..eff], trim_slice(&prod_buf[..plen]), idx * chunk);
        }
        return;
    }

    let m = a.len().div_ceil(2);
    let (a0, a1) = a.split_at(m);
    let (b0, b1) = if b.len() > m {
        b.split_at(m)
    } else {
        (b, &[][..])
    };
    if b1.is_empty() {
        out[..total].fill(0);
        mul_u64_karatsuba_seq(a0, b0, &mut out[..a0.len() + b0.len()], scratch);
        let z1_len = a1.len() + b0.len();
        let (z1_buf, rest) = scratch.split_at_mut(z1_len);
        mul_u64_karatsuba_seq(a1, b0, z1_buf, rest);
        add_assign_shifted(&mut out[..eff], trim_slice(z1_buf), m);
        return;
    }

    // Write z0 = a0*b0 directly into out[..2*m] and z2 = a1*b1 directly into out[2*m..eff]!
    out[eff..total].fill(0);
    {
        let (out_lo, out_hi) = out[..eff].split_at_mut(2 * m);
        mul_u64_karatsuba_seq(a0, b0, out_lo, scratch);
        mul_u64_karatsuba_seq(a1, b1, out_hi, scratch);
    }

    let s_cap = m + 1;
    let (sa_buf, rest) = scratch.split_at_mut(s_cap);
    let (sb_buf, rest) = rest.split_at_mut(s_cap);
    let sa_len = add_u64_into(a0, a1, sa_buf);
    let sb_len = add_u64_into(b0, b1, sb_buf);
    let z1_len = sa_len + sb_len;
    let (z1_buf, sub_scratch) = rest.split_at_mut(z1_len);
    mul_u64_karatsuba_seq(&sa_buf[..sa_len], &sb_buf[..sb_len], z1_buf, sub_scratch);

    sub_assign_in_place(z1_buf, &out[..2 * m]);
    sub_assign_in_place(z1_buf, &out[2 * m..eff]);
    add_assign_shifted(&mut out[..eff], trim_slice(z1_buf), m);
}

/// 64-bit-limb Karatsuba multiplication (`u64 * u64 -> u128`), optionally parallelizing the 3
/// top-level sub-products with `rayon::join` and using zero-allocation scratch below the cutoff.
fn mul_u64_karatsuba(a: &[u64], b: &[u64], parallel: bool) -> Vec<u64> {
    let mut a = trim_slice(a);
    let mut b = trim_slice(b);
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    if a.len() < b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    if b.len() == 1 {
        return mul_u64_scalar(a, b[0]);
    }
    if !parallel || a.len() < 2 * KARATSUBA_PAR_THRESHOLD || b.len() <= KARATSUBA_PAR_THRESHOLD {
        let mut out = vec![0u64; a.len() + b.len()];
        let mut scratch = vec![0u64; karatsuba_scratch_len(a.len())];
        mul_u64_karatsuba_seq(a, b, &mut out, &mut scratch);
        trim_u64(&mut out);
        return out;
    }
    if a.len() > 2 * b.len() {
        let chunk = b.len();
        let mut out = vec![0u64; a.len() + b.len()];
        for (idx, a_part) in a.chunks(chunk).enumerate() {
            let prod = mul_u64_karatsuba(a_part, b, parallel);
            add_assign_shifted(&mut out, &prod, idx * chunk);
        }
        trim_u64(&mut out);
        return out;
    }

    let m = a.len().div_ceil(2);
    let (a0, a1) = a.split_at(m);
    let (b0, b1) = if b.len() > m {
        b.split_at(m)
    } else {
        (b, &[][..])
    };
    if b1.is_empty() {
        let (z0, z1) = join(
            || mul_u64_karatsuba(a0, b0, true),
            || mul_u64_karatsuba(a1, b0, true),
        );
        let mut out = vec![0u64; a.len() + b.len()];
        out[..z0.len()].copy_from_slice(&z0);
        add_assign_shifted(&mut out, &z1, m);
        trim_u64(&mut out);
        return out;
    }

    let sa = add_u64(a0, a1);
    let sb = add_u64(b0, b1);
    let ((z0, z2), mut z1) = join(
        || {
            join(
                || mul_u64_karatsuba(a0, b0, true),
                || mul_u64_karatsuba(a1, b1, true),
            )
        },
        || mul_u64_karatsuba(&sa, &sb, true),
    );

    sub_assign_in_place(&mut z1, &z0);
    sub_assign_in_place(&mut z1, &z2);
    trim_u64(&mut z1);

    let mut out = vec![0u64; a.len() + b.len()];
    out[..z0.len()].copy_from_slice(&z0);
    add_assign_shifted(&mut out, &z1, m);
    add_assign_shifted(&mut out, &z2, 2 * m);
    trim_u64(&mut out);
    out
}

/// Subtract `q * pow` from `dst` (length `pow.len() + 1`), assuming `dst >= q * pow`.
#[inline]
fn sub_mul_scalar_in_place(dst: &mut [u64], pow: &[u64], q: u64) {
    debug_assert_eq!(dst.len(), pow.len() + 1);
    let q128 = q as u128;
    let mut prod_carry = 0u128;
    let mut borrow = 0u128;
    for i in 0..pow.len() {
        let p = (pow[i] as u128) * q128 + prod_carry;
        prod_carry = p >> 64;
        let sub = (p as u64 as u128) + borrow;
        let dv = dst[i] as u128;
        if dv >= sub {
            dst[i] = (dv - sub) as u64;
            borrow = 0;
        } else {
            dst[i] = ((1u128 << 64) + dv - sub) as u64;
            borrow = 1;
        }
    }
    let sub_top = prod_carry + borrow;
    debug_assert!((dst[pow.len()] as u128) >= sub_top);
    dst[pow.len()] = ((dst[pow.len()] as u128) - sub_top) as u64;
}

/// Exact `O(L)` reduction `val % pow` for `val` at most 2 words wider than `pow` (with MSB set).
/// Falls back to `BigUint` if the top bit of `pow` is ever unset.
fn rem_small_quotient_u64(val: &[u64], pow: &[u64]) -> Vec<u64> {
    let val = trim_slice(val);
    let pow = trim_slice(pow);
    if cmp_u64(val, pow) == Ordering::Less {
        return val.to_vec();
    }
    let l = pow.len();
    let d_top = pow[l - 1];
    if d_top < (1u64 << 63) || val.len() > l + 2 {
        let r = u64_limbs_to_biguint(val) % u64_limbs_to_biguint(pow);
        return r.to_u64_digits();
    }
    let d_top128 = d_top as u128;
    let max_shift = val.len() - l;
    let mut rem = vec![0u64; l + max_shift + 1];
    rem[..val.len()].copy_from_slice(val);

    for shift in (0..=max_shift).rev() {
        let hi = rem[shift + l] as u128;
        let lo = rem[shift + l - 1] as u128;
        let q_est = if hi >= d_top128 {
            u64::MAX
        } else {
            (((hi << 64) | lo) / d_top128).min(u64::MAX as u128) as u64
        };
        // Since d_top >= 2^63, q_exact <= q_est <= q_exact + 2, so `q_est.saturating_sub(2) <= q_exact`
        // guarantees zero underflow and at most 2 cleanup subtractions.
        let q_safe = q_est.saturating_sub(2);
        if q_safe != 0 {
            sub_mul_scalar_in_place(&mut rem[shift..=(shift + l)], pow, q_safe);
        }
        while rem[shift + l] > 0 || cmp_u64(&rem[shift..shift + l], pow) != Ordering::Less {
            sub_assign_in_place(&mut rem[shift..=(shift + l)], pow);
        }
    }
    trim_u64(&mut rem);
    rem
}

struct PowBarrett {
    pow_u64: Vec<u64>,
    bits: usize,
    /// Lazy word-aligned Barrett reciprocal `floor(2^(64 * (2*L + 1)) / pow)`, valid for all
    /// dividends `< 2^(64 * (2*L + 1))` (guaranteed for `val < p * pow^2`).
    barrett_mu_u64: OnceLock<Vec<u64>>,
}

impl PowBarrett {
    fn new(pow_u64: Vec<u64>) -> Self {
        let bits = bits_u64(&pow_u64);
        Self {
            pow_u64,
            bits,
            barrett_mu_u64: OnceLock::new(),
        }
    }

    /// Exact Euclidean `(quotient, remainder)` for `val / self.pow_u64` using word-aligned 64-bit
    /// Karatsuba Barrett reduction (zero bit-shifts, optionally parallel across Karatsuba branches).
    fn div_rem_u64(&self, val: &[u64], parallel: bool) -> (Vec<u64>, Vec<u64>) {
        let val = trim_slice(val);
        if cmp_u64(val, &self.pow_u64) == Ordering::Less {
            return (Vec::new(), val.to_vec());
        }
        let l = self.pow_u64.len();
        debug_assert!(l >= 2);
        let k0 = l - 1;
        let k1 = l + 2;
        let shift_bits = (2 * l + 1) * 64;
        debug_assert!(val.len() <= 2 * l + 1);

        let mu = self.barrett_mu_u64.get_or_init(|| {
            let pow_big = u64_limbs_to_biguint(&self.pow_u64);
            ((BigUint::from(1u32) << shift_bits) / pow_big).to_u64_digits()
        });

        let q1 = if val.len() > k0 { &val[k0..] } else { &[][..] };
        let prod_q = mul_u64_karatsuba(q1, mu, parallel);
        let mut q_hat = if prod_q.len() > k1 {
            prod_q[k1..].to_vec()
        } else {
            Vec::new()
        };
        trim_u64(&mut q_hat);

        let q_times_pow = mul_u64_karatsuba(&q_hat, &self.pow_u64, parallel);
        let mut r = val.to_vec();
        sub_assign_in_place(&mut r, &q_times_pow);
        trim_u64(&mut r);

        while cmp_u64(&r, &self.pow_u64) != Ordering::Less {
            sub_assign_in_place(&mut r, &self.pow_u64);
            trim_u64(&mut r);
            add_one_u64(&mut q_hat);
        }
        (q_hat, r)
    }
}

fn pow_cache_map() -> &'static RwLock<HashMap<usize, Arc<PowBarrett>>> {
    static CACHE: OnceLock<RwLock<HashMap<usize, Arc<PowBarrett>>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn cached_p_pow(exp: usize) -> Arc<PowBarrett> {
    let cache = pow_cache_map();
    if let Some(entry) = cache.read().unwrap().get(&exp) {
        return Arc::clone(entry);
    }
    let pow_u64 = if exp == 0 {
        vec![1u64]
    } else if exp == 1 {
        vec![GOLDILOCKS_P]
    } else {
        let half = cached_p_pow(exp / 2);
        let sq = mul_u64_karatsuba(&half.pow_u64, &half.pow_u64, false);
        if exp & 1 == 1 {
            mul_u64_scalar(&sq, GOLDILOCKS_P)
        } else {
            sq
        }
    };
    let entry = Arc::new(PowBarrett::new(pow_u64));
    let mut guard = cache.write().unwrap();
    Arc::clone(guard.entry(exp).or_insert(entry))
}

/// Divide little-endian `u64` limb slice `limbs` in-place by Goldilocks prime `p = 2^64 - EPSILON`
/// with zero hardware `div` instructions, returning the canonical remainder in `F`.
#[inline]
fn div_rem_u64_limbs_by_p(limbs: &mut [u64]) -> F {
    let mut rem = 0u64;
    let p_u128 = GOLDILOCKS_P as u128;
    let eps_u128 = EPSILON as u128;
    for limb in limbs.iter_mut().rev() {
        // cur = rem * 2^64 + limb = rem * p + (limb + rem * EPSILON).
        let mut q = rem;
        let r_big = (*limb as u128) + (rem as u128) * eps_u128;
        let q2 = (r_big >> 64) as u64;
        let r_lo = r_big as u64;
        q += q2;
        let mut r2 = (r_lo as u128) + (q2 as u128) * eps_u128;
        // Proven bound: r2 < 2 * p always, so at most one subtraction suffices.
        if r2 >= p_u128 {
            r2 -= p_u128;
            q += 1;
        }
        *limb = q;
        rem = r2 as u64;
    }
    F::new_canonical(rem).expect("remainder < GOLDILOCKS_P")
}

/// Extract `out.len()` little-endian base-p digits from `val` via division-free in-place `u64`
/// Goldilocks limb division (zero per-digit heap allocations).
fn extract_base_p_limbs(val: &[u64], out: &mut [F]) {
    let mut limbs = trim_slice(val).to_vec();
    for slot in out.iter_mut() {
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        if limbs.is_empty() {
            *slot = F::ZERO;
        } else {
            *slot = div_rem_u64_limbs_by_p(&mut limbs);
        }
    }
    debug_assert!(limbs.iter().all(|&x| x == 0));
}

/// Divide-and-conquer base-p digit extraction on native `u64` limbs using cached word-aligned
/// Karatsuba Barrett reciprocals and optional Rayon parallelism (both across Karatsuba branches
/// and across recursion halves).
fn extract_base_p_u64(val: &[u64], out: &mut [F], parallel: bool) {
    let count = out.len();
    if count == 0 {
        return;
    }
    if count == 1 {
        let limb = val.first().copied().unwrap_or(0);
        debug_assert!(val.len() <= 1);
        out[0] = F::new_canonical(limb).expect("base-p digit must be < p");
        return;
    }
    if count <= LEAF_BASE_P_THRESHOLD {
        extract_base_p_limbs(val, out);
        return;
    }
    let mid = count / 2;
    let split = cached_p_pow(mid);
    let (hi, lo) = split.div_rem_u64(val, parallel);
    let (out_lo, out_hi) = out.split_at_mut(mid);
    if parallel && count >= 128 {
        join(
            || extract_base_p_u64(&lo, out_lo, true),
            || extract_base_p_u64(&hi, out_hi, true),
        );
    } else {
        extract_base_p_u64(&lo, out_lo, false);
        extract_base_p_u64(&hi, out_hi, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::field::{K2, K3};
    use crate::hash::{Blake3Backend, Sha3Backend};

    fn check_sample_k_vec_exact<H: HashBackend, E: ExtField>(count: usize) {
        let mut t1 = Transcript::<H>::new([7u8; 32]);
        let mut t2 = Transcript::<H>::new([7u8; 32]);
        let ks: Vec<E> = t1.sample_k_vec(StepTag::CommitSeed, count);
        assert_eq!(ks.len(), count);

        let modulus = BigUint::from(GOLDILOCKS_P).pow((E::DEGREE * count) as u32);
        let total_bits = modulus.bits() as usize + SLACK_BITS;
        let num_bytes = total_bits.div_ceil(8);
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
        // Exercise Barrett divide-and-conquer & parallel extraction across even/odd large counts.
        check_sample_k_vec_exact::<Blake3Backend, K2>(127);
        check_sample_k_vec_exact::<Blake3Backend, K3>(193);
        check_sample_k_vec_exact::<Blake3Backend, K3>(576);

        // Verify parallel mode matches sequential mode bit-for-bit on large draws.
        let mut ts = Transcript::<Blake3Backend>::new([0x42u8; 32]);
        let mut tp = Transcript::<Blake3Backend>::new([0x42u8; 32]);
        tp.set_parallel(true);
        let seq_k3: Vec<K3> = ts.sample_k_vec(StepTag::CommitSeed, 576);
        let par_k3: Vec<K3> = tp.sample_k_vec(StepTag::CommitSeed, 576);
        assert_eq!(seq_k3, par_k3);

        // Stress division-free Goldilocks limb division on worst-case near-p limbs.
        let mut limbs = [u64::MAX, GOLDILOCKS_P - 1, u64::MAX, GOLDILOCKS_P - 1];
        let orig = BigUint::from_slice(&[
            limbs[0] as u32,
            (limbs[0] >> 32) as u32,
            limbs[1] as u32,
            (limbs[1] >> 32) as u32,
            limbs[2] as u32,
            (limbs[2] >> 32) as u32,
            limbs[3] as u32,
            (limbs[3] >> 32) as u32,
        ]);
        let p_big = BigUint::from(GOLDILOCKS_P);
        let exp_q = &orig / &p_big;
        let exp_r = (&orig % &p_big)
            .to_u64_digits()
            .first()
            .copied()
            .unwrap_or(0);
        let got_r = div_rem_u64_limbs_by_p(&mut limbs);
        assert_eq!(got_r.as_u64(), exp_r);
        let got_q = BigUint::from_slice(&[
            limbs[0] as u32,
            (limbs[0] >> 32) as u32,
            limbs[1] as u32,
            (limbs[1] >> 32) as u32,
            limbs[2] as u32,
            (limbs[2] >> 32) as u32,
            limbs[3] as u32,
            (limbs[3] >> 32) as u32,
        ]);
        assert_eq!(got_q, exp_q);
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

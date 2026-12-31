use crate::algebra::field::{
    BASE_BYTES, CUBIC_EXT_DEGREE, ExtensionField, F, Goldilocks, ext_bytes, ext_extend_le,
    ext_write_le, f_to_le_bytes, try_as_base_slice, write_base_slice_le,
};
use crate::hash::{
    Digest, HashBackend, MERKLE_HEADER_BYTES, MERKLE_KIND_INTERNAL, MERKLE_KIND_LEAF_F,
    MERKLE_KIND_LEAF_K, TAG_MERKLE_INTERNAL, TAG_MERKLE_LEAF, encode_merkle_header,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::marker::PhantomData;
use std::mem::MaybeUninit;

/// Maximum leaf width supported is 2^8 = 256 elements (256 * 24 = 6144 bytes for K3).
const MAX_STACK_LEAF_BUF: usize = MERKLE_HEADER_BYTES + 256 * (CUBIC_EXT_DEGREE * BASE_BYTES);
/// Fast-path small stack buffer covering common leaf widths (<= 66 F, <= 33 K2, or <= 22 K3 elements).
const SMALL_STACK_LEAF_BUF: usize = 544;

/// Hash a single base-field leaf column using the canonical 16-byte header + LE bytes.
#[inline]
pub fn hash_leaf_f<H: HashBackend>(
    tree_index: u8,
    leaf_addr: usize,
    params_id: [u8; 8],
    col: &[F],
) -> Digest {
    debug_assert!(u32::try_from(leaf_addr).is_ok());
    let hdr = encode_merkle_header(
        TAG_MERKLE_LEAF,
        tree_index,
        0,
        MERKLE_KIND_LEAF_F,
        leaf_addr as u32,
        params_id,
    );
    let total = MERKLE_HEADER_BYTES + col.len() * BASE_BYTES;
    if total <= SMALL_STACK_LEAF_BUF {
        let mut buf = [0u8; SMALL_STACK_LEAF_BUF];
        buf[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
        write_base_slice_le(&mut buf[MERKLE_HEADER_BYTES..total], col);
        H::hash_bytes(&buf[..total])
    } else if total <= MAX_STACK_LEAF_BUF {
        let mut buf = [0u8; MAX_STACK_LEAF_BUF];
        buf[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
        write_base_slice_le(&mut buf[MERKLE_HEADER_BYTES..total], col);
        H::hash_bytes(&buf[..total])
    } else {
        let mut buf = Vec::with_capacity(total);
        buf.extend_from_slice(&hdr);
        for &v in col {
            buf.extend_from_slice(&f_to_le_bytes(v));
        }
        H::hash_bytes(&buf)
    }
}

/// Hash a single extension-field leaf column using the canonical 16-byte header + LE bytes.
#[inline]
pub fn hash_leaf_k<H: HashBackend, E: ExtensionField<Goldilocks>>(
    tree_index: u8,
    leaf_addr: usize,
    params_id: [u8; 8],
    col: &[E],
) -> Digest {
    debug_assert!(u32::try_from(leaf_addr).is_ok());
    let hdr = encode_merkle_header(
        TAG_MERKLE_LEAF,
        tree_index,
        0,
        MERKLE_KIND_LEAF_K,
        leaf_addr as u32,
        params_id,
    );
    let eb = ext_bytes::<E>();
    let total = MERKLE_HEADER_BYTES + col.len() * eb;
    if total <= SMALL_STACK_LEAF_BUF {
        let mut buf = [0u8; SMALL_STACK_LEAF_BUF];
        buf[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
        if let Some((base, _)) = try_as_base_slice(col) {
            write_base_slice_le(&mut buf[MERKLE_HEADER_BYTES..total], base);
        } else {
            for (i, &v) in col.iter().enumerate() {
                let off = MERKLE_HEADER_BYTES + i * eb;
                ext_write_le(v, &mut buf[off..off + eb]);
            }
        }
        H::hash_bytes(&buf[..total])
    } else if total <= MAX_STACK_LEAF_BUF {
        let mut buf = [0u8; MAX_STACK_LEAF_BUF];
        buf[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
        if let Some((base, _)) = try_as_base_slice(col) {
            write_base_slice_le(&mut buf[MERKLE_HEADER_BYTES..total], base);
        } else {
            for (i, &v) in col.iter().enumerate() {
                let off = MERKLE_HEADER_BYTES + i * eb;
                ext_write_le(v, &mut buf[off..off + eb]);
            }
        }
        H::hash_bytes(&buf[..total])
    } else {
        let mut buf = Vec::with_capacity(total);
        buf.extend_from_slice(&hdr);
        for &v in col {
            ext_extend_le(v, &mut buf);
        }
        H::hash_bytes(&buf)
    }
}

/// Maximum SIMD multi-buffer batch width (16-way AVX-512 BLAKE3).
pub(crate) const MERKLE_BATCH: usize = 16;

/// Reusable 16-lane leaf serialization buffer for batched SIMD hashing (`H::hash_many_same_len`).
pub(crate) struct LeafBatchBuf {
    leaf_bytes: usize,
    buf: Vec<u8>,
}

impl LeafBatchBuf {
    #[inline]
    pub(crate) fn new_f(tree_index: u8, params_id: [u8; 8], width: usize) -> Self {
        Self::new_inner(
            tree_index,
            params_id,
            MERKLE_KIND_LEAF_F,
            MERKLE_HEADER_BYTES + width * BASE_BYTES,
        )
    }

    #[inline]
    pub(crate) fn new_k<E: ExtensionField<Goldilocks>>(
        tree_index: u8,
        params_id: [u8; 8],
        width: usize,
    ) -> Self {
        Self::new_inner(
            tree_index,
            params_id,
            MERKLE_KIND_LEAF_K,
            MERKLE_HEADER_BYTES + width * ext_bytes::<E>(),
        )
    }

    fn new_inner(tree_index: u8, params_id: [u8; 8], elem_kind: u8, leaf_bytes: usize) -> Self {
        let mut buf = vec![0u8; MERKLE_BATCH * leaf_bytes];
        let hdr = encode_merkle_header(TAG_MERKLE_LEAF, tree_index, 0, elem_kind, 0, params_id);
        for slot in buf.chunks_exact_mut(leaf_bytes) {
            slot[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
        }
        Self { leaf_bytes, buf }
    }

    #[inline]
    pub(crate) fn hash_f_batch<H: HashBackend>(
        &mut self,
        addrs: &[usize],
        cols: &[&[F]],
        out: &mut [Digest],
    ) {
        let count = addrs.len();
        debug_assert!(count <= MERKLE_BATCH && cols.len() == count && out.len() == count);
        if count == 0 {
            return;
        }
        let lb = self.leaf_bytes;
        for i in 0..count {
            let slot = &mut self.buf[i * lb..(i + 1) * lb];
            slot[4..8].copy_from_slice(&(addrs[i] as u32).to_le_bytes());
            write_base_slice_le(&mut slot[MERKLE_HEADER_BYTES..], cols[i]);
        }
        let mut refs: [&[u8]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
        for (i, r) in refs.iter_mut().take(count).enumerate() {
            *r = &self.buf[i * lb..(i + 1) * lb];
        }
        H::hash_many_same_len(&refs[..count], out);
    }

    #[inline]
    pub(crate) fn hash_k_batch<H: HashBackend, E: ExtensionField<Goldilocks>>(
        &mut self,
        addrs: &[usize],
        cols: &[&[E]],
        out: &mut [Digest],
    ) {
        let count = addrs.len();
        debug_assert!(count <= MERKLE_BATCH && cols.len() == count && out.len() == count);
        if count == 0 {
            return;
        }
        let lb = self.leaf_bytes;
        let eb = ext_bytes::<E>();
        for i in 0..count {
            let slot = &mut self.buf[i * lb..(i + 1) * lb];
            slot[4..8].copy_from_slice(&(addrs[i] as u32).to_le_bytes());
            if let Some((base, _)) = try_as_base_slice(cols[i]) {
                write_base_slice_le(&mut slot[MERKLE_HEADER_BYTES..], base);
            } else {
                for (j, &v) in cols[i].iter().enumerate() {
                    let off = MERKLE_HEADER_BYTES + j * eb;
                    ext_write_le(v, &mut slot[off..off + eb]);
                }
            }
        }
        let mut refs: [&[u8]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
        for (i, r) in refs.iter_mut().take(count).enumerate() {
            *r = &self.buf[i * lb..(i + 1) * lb];
        }
        H::hash_many_same_len(&refs[..count], out);
    }
}

/// Reusable 16-lane internal-node serialization buffer (`80 B` per node) for batched SIMD hashing.
pub(crate) struct InternalBatchBuf {
    bufs: [[u8; MERKLE_HEADER_BYTES + 64]; MERKLE_BATCH],
}

impl InternalBatchBuf {
    #[inline]
    pub(crate) fn new(tree_index: u8, height: u8, params_id: [u8; 8]) -> Self {
        let hdr = encode_merkle_header(
            TAG_MERKLE_INTERNAL,
            tree_index,
            height,
            MERKLE_KIND_INTERNAL,
            0,
            params_id,
        );
        let mut one = [0u8; MERKLE_HEADER_BYTES + 64];
        one[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
        Self {
            bufs: [one; MERKLE_BATCH],
        }
    }

    #[inline]
    pub(crate) fn set_height(&mut self, height: u8) {
        for slot in &mut self.bufs {
            slot[2] = height;
        }
    }

    #[inline]
    pub(crate) fn hash_pairs<H: HashBackend>(
        &mut self,
        addrs: &[usize],
        lefts: &[Digest],
        rights: &[Digest],
        out: &mut [Digest],
    ) {
        let count = addrs.len();
        debug_assert!(
            count <= MERKLE_BATCH
                && lefts.len() == count
                && rights.len() == count
                && out.len() == count
        );
        if count == 0 {
            return;
        }
        for i in 0..count {
            let slot = &mut self.bufs[i];
            slot[4..8].copy_from_slice(&(addrs[i] as u32).to_le_bytes());
            slot[MERKLE_HEADER_BYTES..MERKLE_HEADER_BYTES + 32].copy_from_slice(&lefts[i]);
            slot[MERKLE_HEADER_BYTES + 32..MERKLE_HEADER_BYTES + 64].copy_from_slice(&rights[i]);
        }
        let mut refs: [&[u8]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
        for (i, r) in refs.iter_mut().take(count).enumerate() {
            *r = &self.bufs[i];
        }
        H::hash_many_same_len(&refs[..count], out);
    }
}

/// Hash an internal binary Merkle node: 16-byte header + 32-byte left + 32-byte right = 80 bytes.
#[inline]
pub fn hash_internal<H: HashBackend>(
    tree_index: u8,
    height: u8,
    node_addr: usize,
    params_id: [u8; 8],
    left: &Digest,
    right: &Digest,
) -> Digest {
    debug_assert!(u32::try_from(node_addr).is_ok());
    let hdr = encode_merkle_header(
        TAG_MERKLE_INTERNAL,
        tree_index,
        height,
        MERKLE_KIND_INTERNAL,
        node_addr as u32,
        params_id,
    );
    let mut buf = [0u8; MERKLE_HEADER_BYTES + 64];
    buf[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
    buf[MERKLE_HEADER_BYTES..MERKLE_HEADER_BYTES + 32].copy_from_slice(left);
    buf[MERKLE_HEADER_BYTES + 32..MERKLE_HEADER_BYTES + 64].copy_from_slice(right);
    H::hash_bytes(&buf)
}

/// Memory-efficient binary Merkle tree storing only internal nodes (`n` digests total:
/// index `1` is root at height `u`, indices `(n >> h) .. (2 * (n >> h))` are height `h` for
/// `1 <= h <= u`, index `0` unused). Height-0 leaf digests are hashed directly in pairs into
/// height 1 during build, halving tree memory and bandwidth.
#[derive(Debug, Clone)]
pub struct MerkleTree<H: HashBackend> {
    pub tree_index: u8,
    pub log_n: usize,
    /// Authenticated height of this tree (`log_n` for a full tree, `subtree_height` for a forest).
    pub height: usize,
    pub params_id: [u8; 8],
    /// Heap-indexed internal nodes for heights 1..=height (length == 1 << log_n; for log_n == 0, length == 2 with root at [1]).
    nodes: Vec<Digest>,
    _marker: PhantomData<H>,
}

impl<H: HashBackend> MerkleTree<H> {
    pub fn build_f(tree_index: u8, params_id: [u8; 8], table: &[F], width: usize) -> Self {
        assert_eq!(table.len() % width, 0);
        let n = table.len() / width;
        assert!(n.is_power_of_two());
        assert!(
            n <= (1usize << 32),
            "leaf count exceeds 32-bit header address"
        );
        let log_n = n.trailing_zeros() as usize;

        if log_n == 0 {
            let root = hash_leaf_f::<H>(tree_index, 0, params_id, &table[0..width]);
            return Self {
                tree_index,
                log_n,
                height: 0,
                params_id,
                nodes: vec![[0u8; 32], root],
                _marker: PhantomData,
            };
        }

        Self::build_f_with_height(tree_index, params_id, table, width, log_n, log_n)
    }

    /// Build a truncated binary Merkle forest of height `subtree_height` (`1 <= subtree_height <= log_n`)
    /// over base-field table `table`, exposing `2^(log_n - subtree_height)` subtree roots via
    /// [`MerkleTree::subtree_roots`].
    pub fn build_f_forest(
        tree_index: u8,
        params_id: [u8; 8],
        table: &[F],
        width: usize,
        subtree_height: usize,
    ) -> Self {
        assert_eq!(table.len() % width, 0);
        let n = table.len() / width;
        assert!(n.is_power_of_two());
        assert!(
            n <= (1usize << 32),
            "leaf count exceeds 32-bit header address"
        );
        let log_n = n.trailing_zeros() as usize;
        assert!(
            (1..=log_n).contains(&subtree_height),
            "subtree_height={subtree_height} must be in 1..={log_n}"
        );
        Self::build_f_with_height(tree_index, params_id, table, width, log_n, subtree_height)
    }

    fn build_f_with_height(
        tree_index: u8,
        params_id: [u8; 8],
        table: &[F],
        width: usize,
        log_n: usize,
        height: usize,
    ) -> Self {
        let n = 1usize << log_n;
        let half = n >> 1;
        let cut = log_n - height;
        let unused_end = 1usize << cut;
        let mut nodes: Vec<Digest> = Vec::with_capacity(n);
        {
            let uninit = &mut nodes.spare_capacity_mut()[..n];
            #[cfg(feature = "parallel")]
            if unused_end >= 16384 {
                uninit[..unused_end].par_chunks_mut(4096).for_each(|chunk| {
                    for slot in chunk {
                        slot.write([0u8; 32]);
                    }
                });
            } else {
                for slot in &mut uninit[..unused_end] {
                    slot.write([0u8; 32]);
                }
            }
            #[cfg(not(feature = "parallel"))]
            for slot in &mut uninit[..unused_end] {
                slot.write([0u8; 32]);
            }
            // Build height 1 in 16-pair SIMD batches directly from sibling leaf pairs in `table`.
            let build_h1_chunk =
                |(leaf_batch, node_batch): &mut (LeafBatchBuf, InternalBatchBuf),
                 (chunk_idx, slots): (usize, &mut [MaybeUninit<Digest>])| {
                    let base_i = chunk_idx * MERKLE_BATCH;
                    let cnt = slots.len();
                    let mut l_addrs = [0usize; MERKLE_BATCH];
                    let mut r_addrs = [0usize; MERKLE_BATCH];
                    let mut p_addrs = [0usize; MERKLE_BATCH];
                    let mut l_cols: [&[F]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
                    let mut r_cols: [&[F]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
                    for k in 0..cnt {
                        let i = base_i + k;
                        l_addrs[k] = 2 * i;
                        r_addrs[k] = 2 * i + 1;
                        p_addrs[k] = i;
                        l_cols[k] = &table[(2 * i) * width..(2 * i + 1) * width];
                        r_cols[k] = &table[(2 * i + 1) * width..(2 * i + 2) * width];
                    }
                    let mut hl = [[0u8; 32]; MERKLE_BATCH];
                    let mut hr = [[0u8; 32]; MERKLE_BATCH];
                    let mut hp = [[0u8; 32]; MERKLE_BATCH];
                    leaf_batch.hash_f_batch::<H>(&l_addrs[..cnt], &l_cols[..cnt], &mut hl[..cnt]);
                    leaf_batch.hash_f_batch::<H>(&r_addrs[..cnt], &r_cols[..cnt], &mut hr[..cnt]);
                    node_batch.hash_pairs::<H>(
                        &p_addrs[..cnt],
                        &hl[..cnt],
                        &hr[..cnt],
                        &mut hp[..cnt],
                    );
                    for (slot, &d) in slots.iter_mut().zip(hp.iter().take(cnt)) {
                        slot.write(d);
                    }
                };
            #[cfg(feature = "parallel")]
            uninit[half..n]
                .par_chunks_mut(MERKLE_BATCH)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            LeafBatchBuf::new_f(tree_index, params_id, width),
                            InternalBatchBuf::new(tree_index, 1, params_id),
                        )
                    },
                    build_h1_chunk,
                );
            #[cfg(not(feature = "parallel"))]
            {
                let mut state = (
                    LeafBatchBuf::new_f(tree_index, params_id, width),
                    InternalBatchBuf::new(tree_index, 1, params_id),
                );
                for item in uninit[half..n].chunks_mut(MERKLE_BATCH).enumerate() {
                    build_h1_chunk(&mut state, item);
                }
            }

            // SAFETY: `uninit[half..n]` (height 1) has just been fully initialized above.
            unsafe {
                Self::build_upper_levels_uninit(tree_index, params_id, log_n, height, uninit);
            }
        }
        // SAFETY:
        // - indices `[0..unused_end)` were zero-initialized above;
        // - indices `[half..n)` (height 1) were written by the loop above;
        // - `build_upper_levels_uninit` wrote `[level_size..2*level_size)` for `h in 2..=height`,
        //   covering `[unused_end..half)` inductively. Together they cover `0..n`.
        unsafe {
            nodes.set_len(n);
        }
        Self {
            tree_index,
            log_n,
            height,
            params_id,
            nodes,
            _marker: PhantomData,
        }
    }

    pub fn build_k<E: ExtensionField<Goldilocks>>(
        tree_index: u8,
        params_id: [u8; 8],
        table: &[E],
        width: usize,
    ) -> Self {
        assert_eq!(table.len() % width, 0);
        let n = table.len() / width;
        assert!(n.is_power_of_two());
        assert!(
            n <= (1usize << 32),
            "leaf count exceeds 32-bit header address"
        );
        let log_n = n.trailing_zeros() as usize;

        if log_n == 0 {
            let root = hash_leaf_k::<H, E>(tree_index, 0, params_id, &table[0..width]);
            return Self {
                tree_index,
                log_n,
                height: 0,
                params_id,
                nodes: vec![[0u8; 32], root],
                _marker: PhantomData,
            };
        }

        let half = n >> 1;
        let mut nodes: Vec<Digest> = Vec::with_capacity(n);
        {
            let uninit = &mut nodes.spare_capacity_mut()[..n];
            uninit[0].write([0u8; 32]);
            let build_h1_chunk =
                |(leaf_batch, node_batch): &mut (LeafBatchBuf, InternalBatchBuf),
                 (chunk_idx, slots): (usize, &mut [MaybeUninit<Digest>])| {
                    let base_i = chunk_idx * MERKLE_BATCH;
                    let cnt = slots.len();
                    let mut l_addrs = [0usize; MERKLE_BATCH];
                    let mut r_addrs = [0usize; MERKLE_BATCH];
                    let mut p_addrs = [0usize; MERKLE_BATCH];
                    let mut l_cols: [&[E]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
                    let mut r_cols: [&[E]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
                    for k in 0..cnt {
                        let i = base_i + k;
                        l_addrs[k] = 2 * i;
                        r_addrs[k] = 2 * i + 1;
                        p_addrs[k] = i;
                        l_cols[k] = &table[(2 * i) * width..(2 * i + 1) * width];
                        r_cols[k] = &table[(2 * i + 1) * width..(2 * i + 2) * width];
                    }
                    let mut hl = [[0u8; 32]; MERKLE_BATCH];
                    let mut hr = [[0u8; 32]; MERKLE_BATCH];
                    let mut hp = [[0u8; 32]; MERKLE_BATCH];
                    leaf_batch.hash_k_batch::<H, E>(
                        &l_addrs[..cnt],
                        &l_cols[..cnt],
                        &mut hl[..cnt],
                    );
                    leaf_batch.hash_k_batch::<H, E>(
                        &r_addrs[..cnt],
                        &r_cols[..cnt],
                        &mut hr[..cnt],
                    );
                    node_batch.hash_pairs::<H>(
                        &p_addrs[..cnt],
                        &hl[..cnt],
                        &hr[..cnt],
                        &mut hp[..cnt],
                    );
                    for (slot, &d) in slots.iter_mut().zip(hp.iter().take(cnt)) {
                        slot.write(d);
                    }
                };
            #[cfg(feature = "parallel")]
            uninit[half..n]
                .par_chunks_mut(MERKLE_BATCH)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            LeafBatchBuf::new_k::<E>(tree_index, params_id, width),
                            InternalBatchBuf::new(tree_index, 1, params_id),
                        )
                    },
                    build_h1_chunk,
                );
            #[cfg(not(feature = "parallel"))]
            {
                let mut state = (
                    LeafBatchBuf::new_k::<E>(tree_index, params_id, width),
                    InternalBatchBuf::new(tree_index, 1, params_id),
                );
                for item in uninit[half..n].chunks_mut(MERKLE_BATCH).enumerate() {
                    build_h1_chunk(&mut state, item);
                }
            }

            // SAFETY: `uninit[half..n]` (height 1) has just been fully initialized above.
            unsafe {
                Self::build_upper_levels_uninit(tree_index, params_id, log_n, log_n, uninit);
            }
        }
        // SAFETY:
        // - index 0 was written above;
        // - indices `[half..n)` (height 1) were written by the parallel loop above;
        // - `build_upper_levels_uninit` wrote `[level_size..2*level_size)` for each `h in 2..=log_n`,
        //   covering `[1..half)` inductively. Together `{0} U [1..half) U [half..n) == 0..n`.
        unsafe {
            nodes.set_len(n);
        }
        Self {
            tree_index,
            log_n,
            height: log_n,
            params_id,
            nodes,
            _marker: PhantomData,
        }
    }

    /// Initialize heights `2..=max_height` in `nodes` directly into `MaybeUninit`.
    ///
    /// # Safety
    /// Caller must ensure `nodes.len() == 1 << log_n` (`1 <= max_height <= log_n`) and
    /// `nodes[half..n]` (height 1) are already initialized.
    unsafe fn build_upper_levels_uninit(
        tree_index: u8,
        params_id: [u8; 8],
        log_n: usize,
        max_height: usize,
        nodes: &mut [MaybeUninit<Digest>],
    ) {
        debug_assert_eq!(nodes.len(), 1usize << log_n);
        debug_assert!((1..=log_n).contains(&max_height));
        for h in 2..=max_height {
            let level_size = 1usize << (log_n - h);
            let (low, high) = nodes.split_at_mut(level_size * 2);
            let parents = &mut low[level_size..level_size * 2];
            let children = &high[0..level_size * 2];
            let hash_parent_chunk =
                |node_batch: &mut InternalBatchBuf,
                 (chunk_idx, slots): (usize, &mut [MaybeUninit<Digest>])| {
                    let base_i = chunk_idx * MERKLE_BATCH;
                    let cnt = slots.len();
                    let mut addrs = [0usize; MERKLE_BATCH];
                    let mut lefts = [[0u8; 32]; MERKLE_BATCH];
                    let mut rights = [[0u8; 32]; MERKLE_BATCH];
                    let mut out = [[0u8; 32]; MERKLE_BATCH];
                    for k in 0..cnt {
                        let i = base_i + k;
                        addrs[k] = i;
                        // SAFETY: `children` corresponds to height `h - 1`, already initialized.
                        lefts[k] = unsafe { *children[2 * i].assume_init_ref() };
                        rights[k] = unsafe { *children[2 * i + 1].assume_init_ref() };
                    }
                    node_batch.hash_pairs::<H>(
                        &addrs[..cnt],
                        &lefts[..cnt],
                        &rights[..cnt],
                        &mut out[..cnt],
                    );
                    for (slot, &d) in slots.iter_mut().zip(out.iter().take(cnt)) {
                        slot.write(d);
                    }
                };
            #[cfg(feature = "parallel")]
            if level_size >= 256 {
                parents
                    .par_chunks_mut(MERKLE_BATCH)
                    .enumerate()
                    .for_each_init(
                        || InternalBatchBuf::new(tree_index, h as u8, params_id),
                        hash_parent_chunk,
                    );
                continue;
            }
            let mut node_batch = InternalBatchBuf::new(tree_index, h as u8, params_id);
            for item in parents.chunks_mut(MERKLE_BATCH).enumerate() {
                hash_parent_chunk(&mut node_batch, item);
            }
        }
    }

    /// Build a `MerkleTree` directly from a caller-provided height-1 initializer (used by streaming
    /// fused encode + Merkle build to avoid materializing multi-GiB RS tables). Optionally reuses
    /// a previously allocated `nodes` buffer when `reuse.capacity() >= 1 << log_n`.
    ///
    /// # Safety
    /// For `log_n >= 1`, `init_height1` must initialize every slot of the `1 << (log_n - 1)`
    /// slice passed to it before returning.
    pub(crate) unsafe fn from_height1_uninit<FInit>(
        tree_index: u8,
        params_id: [u8; 8],
        log_n: usize,
        reuse_nodes: Option<Vec<Digest>>,
        init_height1: FInit,
    ) -> (Self, f64)
    where
        FInit: FnOnce(&mut [MaybeUninit<Digest>]),
    {
        assert!((1..=32).contains(&log_n));
        let n = 1usize << log_n;
        let half = n >> 1;
        let mut fresh_alloc = false;
        let mut nodes = match reuse_nodes {
            Some(mut prev) if prev.capacity() >= n => {
                prev.clear();
                prev
            }
            Some(prev) => {
                // Drop undersized buffer first so we do not hold both allocations concurrently.
                drop(prev);
                fresh_alloc = true;
                Vec::with_capacity(n)
            }
            None => {
                fresh_alloc = true;
                Vec::with_capacity(n)
            }
        };
        let upper_ms;
        {
            let uninit = &mut nodes.spare_capacity_mut()[..n];
            uninit[0].write([0u8; 32]);
            // Pre-fault freshly allocated large height-1 buffers in contiguous per-thread regions
            // (1 store per 4 KiB OS page = 128 digests) so tiled strided flushes never contend on
            // the same OS page faults across NUMA nodes.
            #[cfg(feature = "parallel")]
            if fresh_alloc && half >= 16384 {
                uninit[half..n].par_chunks_mut(16384).for_each(|chunk| {
                    for page in chunk.chunks_mut(128) {
                        page[0].write([0u8; 32]);
                    }
                });
            }
            #[cfg(not(feature = "parallel"))]
            let _ = fresh_alloc;
            init_height1(&mut uninit[half..n]);

            let t_up = std::time::Instant::now();
            // SAFETY: caller contract guarantees `uninit[half..n]` is fully initialized.
            unsafe {
                Self::build_upper_levels_uninit(tree_index, params_id, log_n, log_n, uninit);
            }
            upper_ms = t_up.elapsed().as_secs_f64() * 1000.0;
        }
        // SAFETY: index 0, height 1 (`half..n`), and heights `2..=log_n` (`1..half`) are all written.
        unsafe {
            nodes.set_len(n);
        }
        (
            Self {
                tree_index,
                log_n,
                height: log_n,
                params_id,
                nodes,
                _marker: PhantomData,
            },
            upper_ms,
        )
    }

    /// Consume the tree and return its backing node vector for buffer reuse across blocks.
    #[inline]
    pub fn into_nodes(self) -> Vec<Digest> {
        self.nodes
    }

    #[inline(always)]
    pub fn root(&self) -> Digest {
        debug_assert_eq!(self.height, self.log_n, "root() called on truncated forest");
        self.nodes[1]
    }

    /// Zero-copy slice of all `2^(log_n - height)` subtree roots in ascending subtree index order.
    #[inline]
    pub fn subtree_roots(&self) -> &[Digest] {
        if self.log_n == 0 {
            return &self.nodes[1..2];
        }
        let cut = self.log_n - self.height;
        let start = 1usize << cut;
        &self.nodes[start..start * 2]
    }

    #[inline(always)]
    fn internal_node(&self, height: usize, addr: usize) -> Digest {
        debug_assert!(height >= 1 && height <= self.height);
        let level_start = 1usize << (self.log_n - height);
        self.nodes[level_start + addr]
    }

    /// Extract the minimal deduplicated sibling digests in canonical bottom-up order
    /// (height ascending, address ascending) for sorted unique `queried_leaves`.
    pub fn open_siblings_f(
        &self,
        table: &[F],
        width: usize,
        sorted_unique_leaves: &[usize],
    ) -> Vec<Digest> {
        let positions = compute_sibling_positions(self.height, sorted_unique_leaves);
        let mut siblings = Vec::with_capacity(positions.len());
        for (h, addr) in positions {
            if h == 0 {
                let col = &table[addr * width..(addr + 1) * width];
                siblings.push(hash_leaf_f::<H>(self.tree_index, addr, self.params_id, col));
            } else {
                siblings.push(self.internal_node(h, addr));
            }
        }
        siblings
    }

    pub fn open_siblings_k<E: ExtensionField<Goldilocks>>(
        &self,
        table: &[E],
        width: usize,
        sorted_unique_leaves: &[usize],
    ) -> Vec<Digest> {
        let positions = compute_sibling_positions(self.height, sorted_unique_leaves);
        self.open_siblings_k_from_positions(&positions, |addr| {
            &table[addr * width..(addr + 1) * width]
        })
    }

    /// Extract sibling digests for precomputed `positions`, supplying height-0 leaf columns
    /// on demand via `get_leaf_col(addr)` (enables opening without keeping a full RS table).
    pub fn open_siblings_k_from_positions<'a, E: ExtensionField<Goldilocks>, FCol>(
        &self,
        positions: &[(usize, usize)],
        mut get_leaf_col: FCol,
    ) -> Vec<Digest>
    where
        FCol: FnMut(usize) -> &'a [E],
    {
        let mut siblings = Vec::with_capacity(positions.len());
        for &(h, addr) in positions {
            if h == 0 {
                let col = get_leaf_col(addr);
                siblings.push(hash_leaf_k::<H, E>(
                    self.tree_index,
                    addr,
                    self.params_id,
                    col,
                ));
            } else {
                siblings.push(self.internal_node(h, addr));
            }
        }
        siblings
    }
}

/// Deterministically compute the exact minimal list of needed sibling positions `(height, addr)`
/// in canonical order (height 0..log_n ascending, addr ascending) from `sorted_unique_leaves`.
pub fn compute_sibling_positions(
    log_n: usize,
    sorted_unique_leaves: &[usize],
) -> Vec<(usize, usize)> {
    debug_assert_ne!(sorted_unique_leaves, [] as [usize; 0]);
    debug_assert!(sorted_unique_leaves.windows(2).all(|w| w[0] < w[1]));

    let mut positions = Vec::new();
    let mut active: Vec<usize> = sorted_unique_leaves.to_vec();
    let mut next_active = Vec::with_capacity(active.len());

    for h in 0..log_n {
        next_active.clear();
        let mut i = 0;
        while i < active.len() {
            let idx = active[i];
            if (idx & 1) == 0 && i + 1 < active.len() && active[i + 1] == idx + 1 {
                next_active.push(idx >> 1);
                i += 2;
            } else {
                positions.push((h, idx ^ 1));
                next_active.push(idx >> 1);
                i += 1;
            }
        }
        std::mem::swap(&mut active, &mut next_active);
    }
    positions
}

/// Count the exact minimal number of needed sibling digests without allocating the position list.
pub fn count_sibling_positions(log_n: usize, sorted_unique_leaves: &[usize]) -> usize {
    debug_assert_ne!(sorted_unique_leaves, [] as [usize; 0]);
    debug_assert!(sorted_unique_leaves.windows(2).all(|w| w[0] < w[1]));

    let mut count = 0usize;
    let mut active: Vec<usize> = sorted_unique_leaves.to_vec();
    let mut next_active = Vec::with_capacity(active.len());

    for _h in 0..log_n {
        next_active.clear();
        let mut i = 0;
        while i < active.len() {
            let idx = active[i];
            if (idx & 1) == 0 && i + 1 < active.len() && active[i + 1] == idx + 1 {
                next_active.push(idx >> 1);
                i += 2;
            } else {
                count += 1;
                next_active.push(idx >> 1);
                i += 1;
            }
        }
        std::mem::swap(&mut active, &mut next_active);
    }
    count
}

/// Exact verifier hashing work recorded during Merkle multiproof verification.
#[derive(Debug, Clone, Copy, Default)]
pub struct MerkleVerifyWork {
    pub leaf_hashes: u64,
    pub internal_hashes: u64,
    pub total_nodes: u64,
    pub total_permutations: u64,
}

impl MerkleVerifyWork {
    pub fn add_assign(&mut self, other: Self) {
        self.leaf_hashes += other.leaf_hashes;
        self.internal_hashes += other.internal_hashes;
        self.total_nodes += other.total_nodes;
        self.total_permutations += other.total_permutations;
    }
}

/// Borrowed leaf columns for a block's Merkle multiproof.
#[derive(Copy, Clone)]
pub enum MerkleLeafColumns<'a, E: ExtensionField<Goldilocks>> {
    Base(&'a [Vec<F>]),
    Ext(&'a [Vec<E>]),
    FlatBase { data: &'a [F], width: usize },
    FlatExt { data: &'a [E], width: usize },
}

impl<E: ExtensionField<Goldilocks>> MerkleLeafColumns<'_, E> {
    #[inline]
    fn len(self) -> usize {
        match self {
            MerkleLeafColumns::Base(cols) => cols.len(),
            MerkleLeafColumns::Ext(cols) => cols.len(),
            MerkleLeafColumns::FlatBase { data, width } => {
                data.len().checked_div(width).unwrap_or(0)
            }
            MerkleLeafColumns::FlatExt { data, width } => {
                data.len().checked_div(width).unwrap_or(0)
            }
        }
    }

    #[inline]
    fn leaf_bytes(self) -> usize {
        match self {
            MerkleLeafColumns::Base(cols) => MERKLE_HEADER_BYTES + cols[0].len() * BASE_BYTES,
            MerkleLeafColumns::Ext(cols) => MERKLE_HEADER_BYTES + cols[0].len() * ext_bytes::<E>(),
            MerkleLeafColumns::FlatBase { width, .. } => MERKLE_HEADER_BYTES + width * BASE_BYTES,
            MerkleLeafColumns::FlatExt { width, .. } => {
                MERKLE_HEADER_BYTES + width * ext_bytes::<E>()
            }
        }
    }
}

/// Borrowed descriptor of one block's Merkle multiproof for single-threaded SIMD verification.
pub struct MerkleBlockProof<'a, E: ExtensionField<Goldilocks>> {
    pub tree_index: u8,
    pub log_n: usize,
    pub expected_root: &'a Digest,
    pub sorted_unique_leaves: &'a [usize],
    pub columns: MerkleLeafColumns<'a, E>,
    pub siblings: &'a [Digest],
}

/// Hash a slice of queried leaf columns in 16-way SIMD batches into `(leaf_idx, digest)` pairs.
fn hash_queried_leaves_batched<H: HashBackend, E: ExtensionField<Goldilocks>>(
    tree_index: u8,
    params_id: [u8; 8],
    leaves: &[usize],
    columns: MerkleLeafColumns<'_, E>,
    out: &mut Vec<(usize, Digest)>,
) {
    out.clear();
    out.reserve(leaves.len());
    let mut digests = [[0u8; 32]; MERKLE_BATCH];
    match columns {
        MerkleLeafColumns::Base(cols) => {
            if cols.is_empty() {
                return;
            }
            let mut batch = LeafBatchBuf::new_f(tree_index, params_id, cols[0].len());
            let mut col_refs: [&[F]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
            let mut off = 0usize;
            while off < leaves.len() {
                let cnt = (leaves.len() - off).min(MERKLE_BATCH);
                for k in 0..cnt {
                    col_refs[k] = cols[off + k].as_slice();
                }
                batch.hash_f_batch::<H>(
                    &leaves[off..off + cnt],
                    &col_refs[..cnt],
                    &mut digests[..cnt],
                );
                for k in 0..cnt {
                    out.push((leaves[off + k], digests[k]));
                }
                off += cnt;
            }
        }
        MerkleLeafColumns::Ext(cols) => {
            if cols.is_empty() {
                return;
            }
            let mut batch = LeafBatchBuf::new_k::<E>(tree_index, params_id, cols[0].len());
            let mut col_refs: [&[E]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
            let mut off = 0usize;
            while off < leaves.len() {
                let cnt = (leaves.len() - off).min(MERKLE_BATCH);
                for k in 0..cnt {
                    col_refs[k] = cols[off + k].as_slice();
                }
                batch.hash_k_batch::<H, E>(
                    &leaves[off..off + cnt],
                    &col_refs[..cnt],
                    &mut digests[..cnt],
                );
                for k in 0..cnt {
                    out.push((leaves[off + k], digests[k]));
                }
                off += cnt;
            }
        }
        MerkleLeafColumns::FlatBase { data, width } => {
            let mut batch = LeafBatchBuf::new_f(tree_index, params_id, width);
            let mut col_refs: [&[F]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
            let mut off = 0usize;
            while off < leaves.len() {
                let cnt = (leaves.len() - off).min(MERKLE_BATCH);
                for (k, slot) in col_refs.iter_mut().enumerate().take(cnt) {
                    let s = (off + k) * width;
                    *slot = &data[s..s + width];
                }
                batch.hash_f_batch::<H>(
                    &leaves[off..off + cnt],
                    &col_refs[..cnt],
                    &mut digests[..cnt],
                );
                for (&leaf, &digest) in leaves[off..off + cnt].iter().zip(&digests[..cnt]) {
                    out.push((leaf, digest));
                }
                off += cnt;
            }
        }
        MerkleLeafColumns::FlatExt { data, width } => {
            let mut batch = LeafBatchBuf::new_k::<E>(tree_index, params_id, width);
            let mut col_refs: [&[E]; MERKLE_BATCH] = [&[]; MERKLE_BATCH];
            let mut off = 0usize;
            while off < leaves.len() {
                let cnt = (leaves.len() - off).min(MERKLE_BATCH);
                for (k, slot) in col_refs.iter_mut().enumerate().take(cnt) {
                    let s = (off + k) * width;
                    *slot = &data[s..s + width];
                }
                batch.hash_k_batch::<H, E>(
                    &leaves[off..off + cnt],
                    &col_refs[..cnt],
                    &mut digests[..cnt],
                );
                for (&leaf, &digest) in leaves[off..off + cnt].iter().zip(&digests[..cnt]) {
                    out.push((leaf, digest));
                }
                off += cnt;
            }
        }
    }
}

/// Reduce one Merkle verification level from `cur` to `next` using 16-way SIMD batched internal hashing.
#[inline]
fn reduce_verify_level_batched<H: HashBackend>(
    node_batch: &mut InternalBatchBuf,
    height_out: u8,
    cur: &[(usize, Digest)],
    siblings: &[Digest],
    sib_cursor: &mut usize,
    next: &mut Vec<(usize, Digest)>,
) -> Result<u64, &'static str> {
    node_batch.set_height(height_out);
    next.clear();
    let mut p_addrs = [0usize; MERKLE_BATCH];
    let mut lefts = [[0u8; 32]; MERKLE_BATCH];
    let mut rights = [[0u8; 32]; MERKLE_BATCH];
    let mut out = [[0u8; 32]; MERKLE_BATCH];
    let mut b_len = 0usize;
    let mut internal_hashes = 0u64;
    let mut i = 0usize;

    while i < cur.len() {
        let (idx, ha) = cur[i];
        let parent_idx = idx >> 1;
        let (l, r) = if (idx & 1) == 0 && i + 1 < cur.len() && cur[i + 1].0 == idx + 1 {
            let hb = cur[i + 1].1;
            i += 2;
            (ha, hb)
        } else {
            if *sib_cursor >= siblings.len() {
                return Err("truncated Merkle multiproof siblings");
            }
            let sib = siblings[*sib_cursor];
            *sib_cursor += 1;
            i += 1;
            if (idx & 1) == 0 { (ha, sib) } else { (sib, ha) }
        };
        p_addrs[b_len] = parent_idx;
        lefts[b_len] = l;
        rights[b_len] = r;
        b_len += 1;
        internal_hashes += 1;
        if b_len == MERKLE_BATCH {
            node_batch.hash_pairs::<H>(&p_addrs, &lefts, &rights, &mut out);
            for k in 0..MERKLE_BATCH {
                next.push((p_addrs[k], out[k]));
            }
            b_len = 0;
        }
    }
    if b_len > 0 {
        node_batch.hash_pairs::<H>(
            &p_addrs[..b_len],
            &lefts[..b_len],
            &rights[..b_len],
            &mut out[..b_len],
        );
        for k in 0..b_len {
            next.push((p_addrs[k], out[k]));
        }
    }
    Ok(internal_hashes)
}

/// Verify a single block's Merkle multiproof sequentially with 16-way SIMD batched hashing,
/// reusing `cur` and `next` scratch buffers across blocks.
fn verify_block_seq<H: HashBackend, E: ExtensionField<Goldilocks>>(
    params_id: [u8; 8],
    blk: &MerkleBlockProof<'_, E>,
    cur: &mut Vec<(usize, Digest)>,
    next: &mut Vec<(usize, Digest)>,
) -> Result<MerkleVerifyWork, &'static str> {
    let leaves = blk.sorted_unique_leaves;
    if leaves.len() != blk.columns.len() || leaves.is_empty() {
        return Err("mismatched queried leaves and column count");
    }
    let leaf_bytes = blk.columns.leaf_bytes();
    let internal_bytes = MERKLE_HEADER_BYTES + 64;

    hash_queried_leaves_batched::<H, E>(blk.tree_index, params_id, leaves, blk.columns, cur);
    next.clear();
    next.reserve(cur.len());

    let mut node_batch = InternalBatchBuf::new(blk.tree_index, 1, params_id);
    let mut sib_cursor = 0usize;
    let mut internal_hashes = 0u64;

    for h in 0..blk.log_n {
        internal_hashes += reduce_verify_level_batched::<H>(
            &mut node_batch,
            (h + 1) as u8,
            cur,
            blk.siblings,
            &mut sib_cursor,
            next,
        )?;
        std::mem::swap(cur, next);
    }

    if sib_cursor != blk.siblings.len() {
        return Err("extra unused Merkle multiproof siblings");
    }
    if cur.len() != 1 || cur[0].0 != 0 || &cur[0].1 != blk.expected_root {
        return Err("Merkle multiproof root mismatch");
    }

    let leaf_count = leaves.len() as u64;
    Ok(MerkleVerifyWork {
        leaf_hashes: leaf_count,
        internal_hashes,
        total_nodes: leaf_count + internal_hashes,
        total_permutations: leaf_count * H::permutations_for_bytes(leaf_bytes)
            + internal_hashes * H::permutations_for_bytes(internal_bytes),
    })
}

/// Verify a deduplicated base-field Merkle forest multiproof up to `subtree_height`
/// (single-threaded 16-way SIMD), returning sorted reconstructed `(subtree_idx, digest)` pairs
/// and exact Merkle hashing work.
pub fn verify_forest_f<H: HashBackend, E: ExtensionField<Goldilocks>>(
    tree_index: u8,
    subtree_height: usize,
    params_id: [u8; 8],
    sorted_unique_leaves: &[usize],
    columns: MerkleLeafColumns<'_, E>,
    siblings: &[Digest],
) -> Result<(Vec<(usize, Digest)>, MerkleVerifyWork), &'static str> {
    if sorted_unique_leaves.len() != columns.len() || sorted_unique_leaves.is_empty() {
        return Err("mismatched queried leaves and column count");
    }
    let leaf_bytes = columns.leaf_bytes();
    let internal_bytes = MERKLE_HEADER_BYTES + 64;

    let mut cur: Vec<(usize, Digest)> = Vec::with_capacity(sorted_unique_leaves.len());
    hash_queried_leaves_batched::<H, E>(
        tree_index,
        params_id,
        sorted_unique_leaves,
        columns,
        &mut cur,
    );

    let mut next: Vec<(usize, Digest)> = Vec::with_capacity(cur.len());
    let mut node_batch = InternalBatchBuf::new(tree_index, 1, params_id);
    let mut sib_cursor = 0usize;
    let mut internal_hashes = 0u64;

    for h in 0..subtree_height {
        internal_hashes += reduce_verify_level_batched::<H>(
            &mut node_batch,
            (h + 1) as u8,
            &cur,
            siblings,
            &mut sib_cursor,
            &mut next,
        )?;
        std::mem::swap(&mut cur, &mut next);
    }

    if sib_cursor != siblings.len() {
        return Err("extra unused Merkle forest siblings");
    }

    let leaf_count = sorted_unique_leaves.len() as u64;
    let work = MerkleVerifyWork {
        leaf_hashes: leaf_count,
        internal_hashes,
        total_nodes: leaf_count + internal_hashes,
        total_permutations: leaf_count * H::permutations_for_bytes(leaf_bytes)
            + internal_hashes * H::permutations_for_bytes(internal_bytes),
    };
    Ok((cur, work))
}

/// Verify one or more deduplicated Merkle multiproofs sequentially with 16-way SIMD batched hashing.
pub fn verify_multiproofs_batch<H: HashBackend, E: ExtensionField<Goldilocks>>(
    params_id: [u8; 8],
    blocks: &[MerkleBlockProof<'_, E>],
) -> Result<MerkleVerifyWork, (usize, &'static str)> {
    let max_leaves = blocks
        .iter()
        .map(|b| b.sorted_unique_leaves.len())
        .max()
        .unwrap_or(0);
    let mut cur: Vec<(usize, Digest)> = Vec::with_capacity(max_leaves);
    let mut next: Vec<(usize, Digest)> = Vec::with_capacity(max_leaves);
    let mut total = MerkleVerifyWork::default();
    for (blk_idx, blk) in blocks.iter().enumerate() {
        let work = verify_block_seq::<H, E>(params_id, blk, &mut cur, &mut next)
            .map_err(|r| (blk_idx, r))?;
        total.add_assign(work);
    }
    Ok(total)
}

/// Verify a deduplicated Merkle multiproof for base-field columns (single-threaded SIMD).
pub fn verify_multiproof_f<H: HashBackend>(
    tree_index: u8,
    log_n: usize,
    params_id: [u8; 8],
    expected_root: &Digest,
    sorted_unique_leaves: &[usize],
    columns: &[Vec<F>],
    siblings: &[Digest],
) -> Result<MerkleVerifyWork, &'static str> {
    let blk = MerkleBlockProof::<crate::algebra::field::K> {
        tree_index,
        log_n,
        expected_root,
        sorted_unique_leaves,
        columns: MerkleLeafColumns::Base(columns),
        siblings,
    };
    verify_multiproofs_batch::<H, crate::algebra::field::K>(params_id, &[blk])
        .map_err(|(_, reason)| reason)
}

/// Verify a deduplicated Merkle multiproof for extension-field columns (single-threaded SIMD).
pub fn verify_multiproof_k<H: HashBackend, E: ExtensionField<Goldilocks>>(
    tree_index: u8,
    log_n: usize,
    params_id: [u8; 8],
    expected_root: &Digest,
    sorted_unique_leaves: &[usize],
    columns: &[Vec<E>],
    siblings: &[Digest],
) -> Result<MerkleVerifyWork, &'static str> {
    let blk = MerkleBlockProof::<E> {
        tree_index,
        log_n,
        expected_root,
        sorted_unique_leaves,
        columns: MerkleLeafColumns::Ext(columns),
        siblings,
    };
    verify_multiproofs_batch::<H, E>(params_id, &[blk]).map_err(|(_, reason)| reason)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::field::{K3, PrimeCharacteristicRing};
    use crate::hash::{Blake3Backend, Sha3Backend};

    fn test_backend<H: HashBackend>() {
        // Test across small (log_n = 1) and larger (log_n = 10, exercising parallel upper levels) trees.
        for log_n in [1usize, 7, 10] {
            let n = 1usize << log_n;
            let width = 16usize;
            let params_id = [1, 2, 3, 4, 5, 6, 7, 8];
            let table: Vec<F> = (0..n * width).map(|i| F::new(i as u64 + 3)).collect();
            let tree = MerkleTree::<H>::build_f(0, params_id, &table, width);

            let mut queried: Vec<usize> = [0, 1, 5, 19, 19, 63, 64, 127, 42, n - 1]
                .into_iter()
                .filter(|&x| x < n)
                .collect();
            queried.sort_unstable();
            queried.dedup();
            let cols: Vec<Vec<F>> = queried
                .iter()
                .map(|&idx| table[idx * width..(idx + 1) * width].to_vec())
                .collect();
            let sibs = tree.open_siblings_f(&table, width, &queried);

            let w1 =
                verify_multiproof_f::<H>(0, log_n, params_id, &tree.root(), &queried, &cols, &sibs)
                    .expect("verify must pass");
            assert_eq!(w1.leaf_hashes, queried.len() as u64);

            if log_n == 7 {
                // Tamper a leaf element -> must reject.
                let mut bad_cols = cols.clone();
                bad_cols[2][3] += F::ONE;
                assert!(
                    verify_multiproof_f::<H>(
                        0,
                        log_n,
                        params_id,
                        &tree.root(),
                        &queried,
                        &bad_cols,
                        &sibs,
                    )
                    .is_err()
                );

                // Tamper a sibling digest -> must reject.
                let mut bad_sibs = sibs.clone();
                bad_sibs[0][0] ^= 1;
                assert!(
                    verify_multiproof_f::<H>(
                        0,
                        log_n,
                        params_id,
                        &tree.root(),
                        &queried,
                        &cols,
                        &bad_sibs,
                    )
                    .is_err()
                );
            }

            // Also check K3 leaf encoding & multiproof verification.
            let table_k3: Vec<K3> = (0..n * width)
                .map(|i| {
                    K3::new([
                        F::new(i as u64 + 1),
                        F::new(i as u64 * 3 + 2),
                        F::new(i as u64 * 7 + 5),
                    ])
                })
                .collect();
            let tree_k3 = MerkleTree::<H>::build_k(1, params_id, &table_k3, width);
            let cols_k3: Vec<Vec<K3>> = queried
                .iter()
                .map(|&idx| table_k3[idx * width..(idx + 1) * width].to_vec())
                .collect();
            let sibs_k3 = tree_k3.open_siblings_k(&table_k3, width, &queried);
            let wk1 = verify_multiproof_k::<H, K3>(
                1,
                log_n,
                params_id,
                &tree_k3.root(),
                &queried,
                &cols_k3,
                &sibs_k3,
            )
            .expect("K3 verify must pass");
            assert_eq!(wk1.leaf_hashes, queried.len() as u64);
        }
    }

    #[test]
    fn merkle_forest_build_open_and_verify() {
        fn check_forest<H: HashBackend>() {
            let params_id = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
            for &(log_n, subtree_height) in &[(6usize, 3usize), (8, 4), (10, 5), (5, 5)] {
                let n = 1usize << log_n;
                let width = 8usize;
                let table: Vec<F> = (0..n * width)
                    .map(|i| F::new((i as u64).wrapping_mul(31) + 7))
                    .collect();
                let forest =
                    MerkleTree::<H>::build_f_forest(0, params_id, &table, width, subtree_height);
                let expected_subtrees = 1usize << (log_n - subtree_height);
                assert_eq!(forest.subtree_roots().len(), expected_subtrees);

                let mut queried: Vec<usize> = [0, 1, 2, 7, 8, 9, 15, 31, n / 2, n - 2, n - 1]
                    .into_iter()
                    .filter(|&x| x < n)
                    .collect();
                queried.sort_unstable();
                queried.dedup();

                let cols: Vec<Vec<F>> = queried
                    .iter()
                    .map(|&idx| table[idx * width..(idx + 1) * width].to_vec())
                    .collect();
                let sibs = forest.open_siblings_f(&table, width, &queried);
                assert_eq!(
                    sibs.len(),
                    count_sibling_positions(subtree_height, &queried)
                );

                let (reconstructed, work) = verify_forest_f::<H, crate::algebra::field::K2>(
                    0,
                    subtree_height,
                    params_id,
                    &queried,
                    MerkleLeafColumns::Base(&cols),
                    &sibs,
                )
                .expect("forest verify must pass");

                let mut expected_subs: Vec<usize> =
                    queried.iter().map(|&idx| idx >> subtree_height).collect();
                expected_subs.sort_unstable();
                expected_subs.dedup();
                assert_eq!(reconstructed.len(), expected_subs.len());
                for (&(sub_idx, digest), &exp_sub) in reconstructed.iter().zip(expected_subs.iter())
                {
                    assert_eq!(sub_idx, exp_sub);
                    assert_eq!(digest, forest.subtree_roots()[sub_idx]);
                }
                assert_eq!(work.leaf_hashes, queried.len() as u64);
                assert_eq!(work.total_nodes, work.leaf_hashes + work.internal_hashes);
            }
        }
        check_forest::<Sha3Backend>();
        check_forest::<Blake3Backend>();
    }

    #[test]
    fn merkle_roundtrip_sha3_and_blake3() {
        test_backend::<Sha3Backend>();
        test_backend::<Blake3Backend>();
    }

    #[test]
    fn merkle_batch_verify_and_error_cases() {
        let log_n0 = 10usize;
        let n0 = 1usize << log_n0;
        let width0 = 8usize;
        let params_id = [9, 8, 7, 6, 5, 4, 3, 2];
        let table0: Vec<F> = (0..n0 * width0)
            .map(|i| F::new((i as u64).wrapping_mul(17) + 1))
            .collect();
        let tree0 = MerkleTree::<Blake3Backend>::build_f(0, params_id, &table0, width0);

        let mut q0: Vec<usize> = (0..150).map(|i| (i * 7 + (i % 3)) % n0).collect();
        q0.sort_unstable();
        q0.dedup();
        assert!(q0.len() >= 140);
        let cols0: Vec<Vec<F>> = q0
            .iter()
            .map(|&idx| table0[idx * width0..(idx + 1) * width0].to_vec())
            .collect();
        let sibs0 = tree0.open_siblings_f(&table0, width0, &q0);

        let log_n1 = 8usize;
        let n1 = 1usize << log_n1;
        let width1 = 16usize;
        let table1: Vec<K3> = (0..n1 * width1)
            .map(|i| {
                K3::new([
                    F::new(i as u64 + 1),
                    F::new(i as u64 * 5 + 3),
                    F::new(i as u64 * 11 + 7),
                ])
            })
            .collect();
        let tree1 = MerkleTree::<Blake3Backend>::build_k(1, params_id, &table1, width1);
        let q1: Vec<usize> = vec![0, 5, 19, 33, 64, 100, 127, 200, 255];
        let cols1: Vec<Vec<K3>> = q1
            .iter()
            .map(|&idx| table1[idx * width1..(idx + 1) * width1].to_vec())
            .collect();
        let sibs1 = tree1.open_siblings_k(&table1, width1, &q1);

        let root0 = tree0.root();
        let root1 = tree1.root();
        let blocks = [
            MerkleBlockProof::<K3> {
                tree_index: 0,
                log_n: log_n0,
                expected_root: &root0,
                sorted_unique_leaves: &q0,
                columns: MerkleLeafColumns::Base(&cols0),
                siblings: &sibs0,
            },
            MerkleBlockProof::<K3> {
                tree_index: 1,
                log_n: log_n1,
                expected_root: &root1,
                sorted_unique_leaves: &q1,
                columns: MerkleLeafColumns::Ext(&cols1),
                siblings: &sibs1,
            },
        ];

        let w_batch =
            verify_multiproofs_batch::<Blake3Backend, K3>(params_id, &blocks).expect("batch");
        let w0 =
            verify_multiproof_f::<Blake3Backend>(0, log_n0, params_id, &root0, &q0, &cols0, &sibs0)
                .expect("block 0");
        let w1 = verify_multiproof_k::<Blake3Backend, K3>(
            1, log_n1, params_id, &root1, &q1, &cols1, &sibs1,
        )
        .expect("block 1");
        assert_eq!(w_batch.leaf_hashes, w0.leaf_hashes + w1.leaf_hashes);
        assert_eq!(w_batch.total_nodes, w0.total_nodes + w1.total_nodes);
        assert_eq!(
            w_batch.total_permutations,
            w0.total_permutations + w1.total_permutations
        );

        let truncated = &sibs0[..sibs0.len() - 1];
        assert!(
            verify_multiproof_f::<Blake3Backend>(
                0, log_n0, params_id, &root0, &q0, &cols0, truncated
            )
            .is_err()
        );

        let mut extra = sibs0.clone();
        extra.push([0u8; 32]);
        assert!(
            verify_multiproof_f::<Blake3Backend>(0, log_n0, params_id, &root0, &q0, &cols0, &extra)
                .is_err()
        );

        let mut bad_cols0 = cols0.clone();
        bad_cols0[q0.len() / 2][0] += F::ONE;
        assert!(
            verify_multiproof_f::<Blake3Backend>(
                0, log_n0, params_id, &root0, &q0, &bad_cols0, &sibs0
            )
            .is_err()
        );
    }
}

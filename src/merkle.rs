use crate::algebra::field::{ExtField, F, K3};
use crate::hash::{
    Digest, HashBackend, MERKLE_HEADER_BYTES, MERKLE_KIND_INTERNAL, MERKLE_KIND_LEAF_F,
    MERKLE_KIND_LEAF_K, TAG_MERKLE_INTERNAL, TAG_MERKLE_LEAF, encode_merkle_header,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::marker::PhantomData;
use std::mem::MaybeUninit;

/// Maximum leaf width supported is 2^8 = 256 elements (256 * 24 = 6144 bytes for K3).
const MAX_STACK_LEAF_BUF: usize = MERKLE_HEADER_BYTES + 256 * K3::BYTES;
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
    let total = MERKLE_HEADER_BYTES + col.len() * F::BYTES;
    if total <= SMALL_STACK_LEAF_BUF {
        let mut buf = [0u8; SMALL_STACK_LEAF_BUF];
        buf[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
        for (i, &v) in col.iter().enumerate() {
            let off = MERKLE_HEADER_BYTES + i * F::BYTES;
            buf[off..off + F::BYTES].copy_from_slice(&v.to_le_bytes());
        }
        H::hash_bytes(&buf[..total])
    } else if total <= MAX_STACK_LEAF_BUF {
        let mut buf = [0u8; MAX_STACK_LEAF_BUF];
        buf[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
        for (i, &v) in col.iter().enumerate() {
            let off = MERKLE_HEADER_BYTES + i * F::BYTES;
            buf[off..off + F::BYTES].copy_from_slice(&v.to_le_bytes());
        }
        H::hash_bytes(&buf[..total])
    } else {
        let mut buf = Vec::with_capacity(total);
        buf.extend_from_slice(&hdr);
        for &v in col {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        H::hash_bytes(&buf)
    }
}

/// Hash a single extension-field leaf column using the canonical 16-byte header + LE bytes.
#[inline]
pub fn hash_leaf_k<H: HashBackend, E: ExtField>(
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
    let total = MERKLE_HEADER_BYTES + col.len() * E::BYTES;
    if total <= SMALL_STACK_LEAF_BUF {
        let mut buf = [0u8; SMALL_STACK_LEAF_BUF];
        buf[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
        for (i, &v) in col.iter().enumerate() {
            let off = MERKLE_HEADER_BYTES + i * E::BYTES;
            v.write_le(&mut buf[off..off + E::BYTES]);
        }
        H::hash_bytes(&buf[..total])
    } else if total <= MAX_STACK_LEAF_BUF {
        let mut buf = [0u8; MAX_STACK_LEAF_BUF];
        buf[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
        for (i, &v) in col.iter().enumerate() {
            let off = MERKLE_HEADER_BYTES + i * E::BYTES;
            v.write_le(&mut buf[off..off + E::BYTES]);
        }
        H::hash_bytes(&buf[..total])
    } else {
        let mut buf = Vec::with_capacity(total);
        buf.extend_from_slice(&hdr);
        for &v in col {
            v.extend_le(&mut buf);
        }
        H::hash_bytes(&buf)
    }
}

/// Pre-initialize a reusable leaf serialization buffer for extension-field leaf hashing,
/// avoiding per-leaf stack zero-initialization on repeated calls inside hot Merkle build loops.
#[inline]
pub(crate) fn init_leaf_k_buf<E: ExtField>(
    tree_index: u8,
    params_id: [u8; 8],
    width: usize,
) -> Vec<u8> {
    let mut buf = vec![0u8; MERKLE_HEADER_BYTES + width * E::BYTES];
    let hdr = encode_merkle_header(
        TAG_MERKLE_LEAF,
        tree_index,
        0,
        MERKLE_KIND_LEAF_K,
        0,
        params_id,
    );
    buf[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
    buf
}

/// Hash an extension-field leaf column using a pre-initialized reusable buffer from `init_leaf_k_buf`.
#[inline(always)]
pub(crate) fn hash_leaf_k_in_buf<H: HashBackend, E: ExtField>(
    buf: &mut [u8],
    leaf_addr: usize,
    col: &[E],
) -> Digest {
    debug_assert!(u32::try_from(leaf_addr).is_ok());
    debug_assert_eq!(buf.len(), MERKLE_HEADER_BYTES + col.len() * E::BYTES);
    buf[4..8].copy_from_slice(&(leaf_addr as u32).to_le_bytes());
    for (i, &v) in col.iter().enumerate() {
        let off = MERKLE_HEADER_BYTES + i * E::BYTES;
        v.write_le(&mut buf[off..off + E::BYTES]);
    }
    H::hash_bytes(buf)
}

/// Pre-initialize an 80-byte reusable internal-node buffer for fixed `(tree_index, height, params_id)`.
#[inline]
pub(crate) fn init_internal_buf(
    tree_index: u8,
    height: u8,
    params_id: [u8; 8],
) -> [u8; MERKLE_HEADER_BYTES + 64] {
    let mut buf = [0u8; MERKLE_HEADER_BYTES + 64];
    let hdr = encode_merkle_header(
        TAG_MERKLE_INTERNAL,
        tree_index,
        height,
        MERKLE_KIND_INTERNAL,
        0,
        params_id,
    );
    buf[0..MERKLE_HEADER_BYTES].copy_from_slice(&hdr);
    buf
}

/// Hash an internal node using a pre-initialized 80-byte buffer from `init_internal_buf`.
#[inline(always)]
pub(crate) fn hash_internal_in_buf<H: HashBackend>(
    buf: &mut [u8; MERKLE_HEADER_BYTES + 64],
    node_addr: usize,
    left: &Digest,
    right: &Digest,
) -> Digest {
    debug_assert!(u32::try_from(node_addr).is_ok());
    buf[4..8].copy_from_slice(&(node_addr as u32).to_le_bytes());
    buf[MERKLE_HEADER_BYTES..MERKLE_HEADER_BYTES + 32].copy_from_slice(left);
    buf[MERKLE_HEADER_BYTES + 32..MERKLE_HEADER_BYTES + 64].copy_from_slice(right);
    H::hash_bytes(buf)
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
    pub params_id: [u8; 8],
    /// Heap-indexed internal nodes for heights 1..=log_n (length == 1 << log_n; for log_n == 0, length == 2 with root at [1]).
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
            // Build height 1 directly from sibling leaf pairs in `table`.
            let build_h1 = |(i, slot): (usize, &mut MaybeUninit<Digest>)| {
                let left_leaf = &table[(2 * i) * width..(2 * i + 1) * width];
                let right_leaf = &table[(2 * i + 1) * width..(2 * i + 2) * width];
                let hl = hash_leaf_f::<H>(tree_index, 2 * i, params_id, left_leaf);
                let hr = hash_leaf_f::<H>(tree_index, 2 * i + 1, params_id, right_leaf);
                slot.write(hash_internal::<H>(tree_index, 1, i, params_id, &hl, &hr));
            };
            #[cfg(feature = "parallel")]
            uninit[half..n]
                .par_iter_mut()
                .enumerate()
                .for_each(build_h1);
            #[cfg(not(feature = "parallel"))]
            uninit[half..n].iter_mut().enumerate().for_each(build_h1);

            // SAFETY: `uninit[half..n]` (height 1) has just been fully initialized above.
            unsafe {
                Self::build_upper_levels_uninit(tree_index, params_id, log_n, uninit);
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
            params_id,
            nodes,
            _marker: PhantomData,
        }
    }

    pub fn build_k<E: ExtField>(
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
            let build_h1 = |(i, slot): (usize, &mut MaybeUninit<Digest>)| {
                let left_leaf = &table[(2 * i) * width..(2 * i + 1) * width];
                let right_leaf = &table[(2 * i + 1) * width..(2 * i + 2) * width];
                let hl = hash_leaf_k::<H, E>(tree_index, 2 * i, params_id, left_leaf);
                let hr = hash_leaf_k::<H, E>(tree_index, 2 * i + 1, params_id, right_leaf);
                slot.write(hash_internal::<H>(tree_index, 1, i, params_id, &hl, &hr));
            };
            #[cfg(feature = "parallel")]
            uninit[half..n]
                .par_iter_mut()
                .enumerate()
                .for_each(build_h1);
            #[cfg(not(feature = "parallel"))]
            uninit[half..n].iter_mut().enumerate().for_each(build_h1);

            // SAFETY: `uninit[half..n]` (height 1) has just been fully initialized above.
            unsafe {
                Self::build_upper_levels_uninit(tree_index, params_id, log_n, uninit);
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
            params_id,
            nodes,
            _marker: PhantomData,
        }
    }

    /// Initialize heights `2..=log_n` (indices `1..half`) in `nodes` directly into `MaybeUninit`.
    ///
    /// # Safety
    /// Caller must ensure `nodes.len() == 1 << log_n` (`log_n >= 1`) and `nodes[half..n]`
    /// (height 1) are already initialized.
    unsafe fn build_upper_levels_uninit(
        tree_index: u8,
        params_id: [u8; 8],
        log_n: usize,
        nodes: &mut [MaybeUninit<Digest>],
    ) {
        debug_assert_eq!(nodes.len(), 1usize << log_n);
        for h in 2..=log_n {
            let level_size = 1usize << (log_n - h);
            let (low, high) = nodes.split_at_mut(level_size * 2);
            let parents = &mut low[level_size..level_size * 2];
            let children = &high[0..level_size * 2];
            #[cfg(feature = "parallel")]
            if level_size >= 256 {
                parents.par_iter_mut().enumerate().for_each(|(i, slot)| {
                    // SAFETY: `children` corresponds to height `h - 1`, which was completely
                    // initialized either by the caller (`h == 2`) or the previous iteration.
                    let left = unsafe { children[2 * i].assume_init_ref() };
                    let right = unsafe { children[2 * i + 1].assume_init_ref() };
                    slot.write(hash_internal::<H>(
                        tree_index, h as u8, i, params_id, left, right,
                    ));
                });
                continue;
            }
            for (i, slot) in parents.iter_mut().enumerate() {
                // SAFETY: `children` corresponds to height `h - 1`, which is fully initialized.
                let left = unsafe { children[2 * i].assume_init_ref() };
                let right = unsafe { children[2 * i + 1].assume_init_ref() };
                slot.write(hash_internal::<H>(
                    tree_index, h as u8, i, params_id, left, right,
                ));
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
                Self::build_upper_levels_uninit(tree_index, params_id, log_n, uninit);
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
        self.nodes[1]
    }

    #[inline(always)]
    fn internal_node(&self, height: usize, addr: usize) -> Digest {
        debug_assert!(height >= 1 && height <= self.log_n);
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
        let positions = compute_sibling_positions(self.log_n, sorted_unique_leaves);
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

    pub fn open_siblings_k<E: ExtField>(
        &self,
        table: &[E],
        width: usize,
        sorted_unique_leaves: &[usize],
    ) -> Vec<Digest> {
        let positions = compute_sibling_positions(self.log_n, sorted_unique_leaves);
        self.open_siblings_k_from_positions(&positions, |addr| {
            &table[addr * width..(addr + 1) * width]
        })
    }

    /// Extract sibling digests for precomputed `positions`, supplying height-0 leaf columns
    /// on demand via `get_leaf_col(addr)` (enables opening without keeping a full RS table).
    pub fn open_siblings_k_from_positions<'a, E: ExtField, FCol>(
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
    debug_assert!(!sorted_unique_leaves.is_empty());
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
    debug_assert!(!sorted_unique_leaves.is_empty());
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
pub enum MerkleLeafColumns<'a, E: ExtField> {
    Base(&'a [Vec<F>]),
    Ext(&'a [Vec<E>]),
    FlatBase { data: &'a [F], width: usize },
    FlatExt { data: &'a [E], width: usize },
}

impl<E: ExtField> MerkleLeafColumns<'_, E> {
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
            MerkleLeafColumns::Base(cols) => MERKLE_HEADER_BYTES + cols[0].len() * F::BYTES,
            MerkleLeafColumns::Ext(cols) => MERKLE_HEADER_BYTES + cols[0].len() * E::BYTES,
            MerkleLeafColumns::FlatBase { width, .. } => MERKLE_HEADER_BYTES + width * F::BYTES,
            MerkleLeafColumns::FlatExt { width, .. } => MERKLE_HEADER_BYTES + width * E::BYTES,
        }
    }

    #[inline]
    fn slice(self, start: usize, end: usize) -> Self {
        match self {
            MerkleLeafColumns::Base(cols) => MerkleLeafColumns::Base(&cols[start..end]),
            MerkleLeafColumns::Ext(cols) => MerkleLeafColumns::Ext(&cols[start..end]),
            MerkleLeafColumns::FlatBase { data, width } => MerkleLeafColumns::FlatBase {
                data: &data[start * width..end * width],
                width,
            },
            MerkleLeafColumns::FlatExt { data, width } => MerkleLeafColumns::FlatExt {
                data: &data[start * width..end * width],
                width,
            },
        }
    }
}

/// Borrowed descriptor of one block's Merkle multiproof for single-barrier verification.
pub struct MerkleBlockProof<'a, E: ExtField> {
    pub tree_index: u8,
    pub log_n: usize,
    pub expected_root: &'a Digest,
    pub sorted_unique_leaves: &'a [usize],
    pub columns: MerkleLeafColumns<'a, E>,
    pub siblings: &'a [Digest],
}

/// Pick `top_bits` (split height `split_h = log_n - top_bits`) so each non-empty subtree
/// verifies roughly 10-20 leaves end-to-end with zero internal barriers.
#[inline]
fn choose_top_bits(log_n: usize, num_leaves: usize, parallel: bool) -> usize {
    if !parallel || log_n < 4 || num_leaves < 24 {
        return 0;
    }
    let target_subtrees = (num_leaves / 10).clamp(2, 16);
    let bits = (usize::BITS - (target_subtrees - 1).leading_zeros()) as usize;
    bits.min(log_n - 2).min(4)
}

/// Verify a single block's Merkle multiproof sequentially with zero per-level `Vec` reallocations.
fn verify_block_seq<H: HashBackend, E: ExtField>(
    params_id: [u8; 8],
    blk: &MerkleBlockProof<'_, E>,
) -> Result<MerkleVerifyWork, &'static str> {
    let leaves = blk.sorted_unique_leaves;
    if leaves.len() != blk.columns.len() || leaves.is_empty() {
        return Err("mismatched queried leaves and column count");
    }
    let leaf_bytes = blk.columns.leaf_bytes();
    let internal_bytes = MERKLE_HEADER_BYTES + 64;

    let mut cur: Vec<(usize, Digest)> = Vec::with_capacity(leaves.len());
    match blk.columns {
        MerkleLeafColumns::Base(cols) => {
            for (&idx, col) in leaves.iter().zip(cols.iter()) {
                cur.push((idx, hash_leaf_f::<H>(blk.tree_index, idx, params_id, col)));
            }
        }
        MerkleLeafColumns::Ext(cols) => {
            for (&idx, col) in leaves.iter().zip(cols.iter()) {
                cur.push((
                    idx,
                    hash_leaf_k::<H, E>(blk.tree_index, idx, params_id, col),
                ));
            }
        }
        MerkleLeafColumns::FlatBase { data, width } => {
            for (&idx, col) in leaves.iter().zip(data.chunks_exact(width)) {
                cur.push((idx, hash_leaf_f::<H>(blk.tree_index, idx, params_id, col)));
            }
        }
        MerkleLeafColumns::FlatExt { data, width } => {
            for (&idx, col) in leaves.iter().zip(data.chunks_exact(width)) {
                cur.push((
                    idx,
                    hash_leaf_k::<H, E>(blk.tree_index, idx, params_id, col),
                ));
            }
        }
    }

    let mut next: Vec<(usize, Digest)> = Vec::with_capacity(cur.len());
    let mut sib_cursor = 0usize;
    let mut internal_hashes = 0u64;

    for h in 0..blk.log_n {
        let mut i = 0usize;
        while i < cur.len() {
            let (idx, ha) = cur[i];
            let parent_idx = idx >> 1;
            let parent_digest = if (idx & 1) == 0 && i + 1 < cur.len() && cur[i + 1].0 == idx + 1 {
                let hb = cur[i + 1].1;
                i += 2;
                hash_internal::<H>(
                    blk.tree_index,
                    (h + 1) as u8,
                    parent_idx,
                    params_id,
                    &ha,
                    &hb,
                )
            } else {
                if sib_cursor >= blk.siblings.len() {
                    return Err("truncated Merkle multiproof siblings");
                }
                let sib = &blk.siblings[sib_cursor];
                sib_cursor += 1;
                i += 1;
                if (idx & 1) == 0 {
                    hash_internal::<H>(
                        blk.tree_index,
                        (h + 1) as u8,
                        parent_idx,
                        params_id,
                        &ha,
                        sib,
                    )
                } else {
                    hash_internal::<H>(
                        blk.tree_index,
                        (h + 1) as u8,
                        parent_idx,
                        params_id,
                        sib,
                        &ha,
                    )
                }
            };
            next.push((parent_idx, parent_digest));
            internal_hashes += 1;
        }
        std::mem::swap(&mut cur, &mut next);
        next.clear();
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

/// Hash a contiguous subtree leaf slice and reduce it bottom-up through heights `0..split_h`
/// using precomputed sibling offsets into the canonical level-major `siblings` array.
fn verify_subtree_range<H: HashBackend, E: ExtField>(
    tree_index: u8,
    params_id: [u8; 8],
    leaves: &[usize],
    columns: MerkleLeafColumns<'_, E>,
    siblings: &[Digest],
    sib_slices: &[(usize, usize)],
) -> ((usize, Digest), u64) {
    let mut cur: Vec<(usize, Digest)> = Vec::with_capacity(leaves.len());
    match columns {
        MerkleLeafColumns::Base(cols) => {
            for (&idx, col) in leaves.iter().zip(cols.iter()) {
                cur.push((idx, hash_leaf_f::<H>(tree_index, idx, params_id, col)));
            }
        }
        MerkleLeafColumns::Ext(cols) => {
            for (&idx, col) in leaves.iter().zip(cols.iter()) {
                cur.push((idx, hash_leaf_k::<H, E>(tree_index, idx, params_id, col)));
            }
        }
        MerkleLeafColumns::FlatBase { data, width } => {
            for (&idx, col) in leaves.iter().zip(data.chunks_exact(width)) {
                cur.push((idx, hash_leaf_f::<H>(tree_index, idx, params_id, col)));
            }
        }
        MerkleLeafColumns::FlatExt { data, width } => {
            for (&idx, col) in leaves.iter().zip(data.chunks_exact(width)) {
                cur.push((idx, hash_leaf_k::<H, E>(tree_index, idx, params_id, col)));
            }
        }
    }

    let mut next: Vec<(usize, Digest)> = Vec::with_capacity(cur.len());
    let mut internal_hashes = 0u64;

    for (h, &(sib_off, sib_len)) in sib_slices.iter().enumerate() {
        let mut s_pos = sib_off;
        let mut i = 0usize;
        while i < cur.len() {
            let (idx, ha) = cur[i];
            let parent_idx = idx >> 1;
            let parent_digest = if (idx & 1) == 0 && i + 1 < cur.len() && cur[i + 1].0 == idx + 1 {
                let hb = cur[i + 1].1;
                i += 2;
                hash_internal::<H>(tree_index, (h + 1) as u8, parent_idx, params_id, &ha, &hb)
            } else {
                let sib = &siblings[s_pos];
                s_pos += 1;
                i += 1;
                if (idx & 1) == 0 {
                    hash_internal::<H>(tree_index, (h + 1) as u8, parent_idx, params_id, &ha, sib)
                } else {
                    hash_internal::<H>(tree_index, (h + 1) as u8, parent_idx, params_id, sib, &ha)
                }
            };
            next.push((parent_idx, parent_digest));
            internal_hashes += 1;
        }
        debug_assert_eq!(s_pos, sib_off + sib_len);
        std::mem::swap(&mut cur, &mut next);
        next.clear();
    }

    debug_assert_eq!(cur.len(), 1);
    (cur[0], internal_hashes)
}

/// Finish reducing subtree roots through heights `split_h..blk.log_n`, checking exact sibling
/// consumption and root equality.
fn finish_top_levels<H: HashBackend, E: ExtField>(
    blk: &MerkleBlockProof<'_, E>,
    params_id: [u8; 8],
    split_h: usize,
    mut cur: Vec<(usize, Digest)>,
    mut sib_cursor: usize,
) -> Result<u64, &'static str> {
    let mut next: Vec<(usize, Digest)> = Vec::with_capacity(cur.len());
    let mut internal_hashes = 0u64;

    for h in split_h..blk.log_n {
        let mut i = 0usize;
        while i < cur.len() {
            let (idx, ha) = cur[i];
            let parent_idx = idx >> 1;
            let parent_digest = if (idx & 1) == 0 && i + 1 < cur.len() && cur[i + 1].0 == idx + 1 {
                let hb = cur[i + 1].1;
                i += 2;
                hash_internal::<H>(
                    blk.tree_index,
                    (h + 1) as u8,
                    parent_idx,
                    params_id,
                    &ha,
                    &hb,
                )
            } else {
                if sib_cursor >= blk.siblings.len() {
                    return Err("truncated Merkle multiproof siblings");
                }
                let sib = &blk.siblings[sib_cursor];
                sib_cursor += 1;
                i += 1;
                if (idx & 1) == 0 {
                    hash_internal::<H>(
                        blk.tree_index,
                        (h + 1) as u8,
                        parent_idx,
                        params_id,
                        &ha,
                        sib,
                    )
                } else {
                    hash_internal::<H>(
                        blk.tree_index,
                        (h + 1) as u8,
                        parent_idx,
                        params_id,
                        sib,
                        &ha,
                    )
                }
            };
            next.push((parent_idx, parent_digest));
            internal_hashes += 1;
        }
        std::mem::swap(&mut cur, &mut next);
        next.clear();
    }

    if sib_cursor != blk.siblings.len() {
        return Err("extra unused Merkle multiproof siblings");
    }
    if cur.len() != 1 || cur[0].0 != 0 || &cur[0].1 != blk.expected_root {
        return Err("Merkle multiproof root mismatch");
    }
    Ok(internal_hashes)
}

struct SplitBlockMeta {
    split_h: usize,
    top_sib_cursor: usize,
    task_start: usize,
    num_runs: usize,
}

enum BlockPlan {
    Whole { task_idx: usize },
    Split(SplitBlockMeta),
}

enum SubtreeTask {
    FullBlock {
        blk_idx: usize,
    },
    Partial {
        blk_idx: usize,
        leaf_start: usize,
        leaf_end: usize,
        sib_slices_start: usize,
        sib_slices_len: usize,
    },
}

enum SubtreeOutput {
    FullBlock(Result<MerkleVerifyWork, &'static str>),
    Partial {
        root: (usize, Digest),
        internal_hashes: u64,
    },
}

/// Verify one or more deduplicated Merkle multiproofs. When `parallel` is true, partitions large
/// trees by high-order subtree prefix and runs all subtrees across all blocks in a single flat
/// Rayon `par_iter` (one barrier total, zero nested parallelism).
pub fn verify_multiproofs_batch<H: HashBackend, E: ExtField>(
    params_id: [u8; 8],
    blocks: &[MerkleBlockProof<'_, E>],
    parallel: bool,
) -> Result<MerkleVerifyWork, (usize, &'static str)> {
    if !parallel {
        let mut total = MerkleVerifyWork::default();
        for (blk_idx, blk) in blocks.iter().enumerate() {
            let work = verify_block_seq::<H, E>(params_id, blk).map_err(|r| (blk_idx, r))?;
            total.add_assign(work);
        }
        return Ok(total);
    }

    let mut block_plans: Vec<BlockPlan> = Vec::with_capacity(blocks.len());
    let mut tasks: Vec<SubtreeTask> = Vec::with_capacity(blocks.len() + 16);
    let mut all_sib_slices: Vec<(usize, usize)> = Vec::new();
    let mut cur_active: Vec<usize> = Vec::new();
    let mut next_active: Vec<usize> = Vec::new();

    for (blk_idx, blk) in blocks.iter().enumerate() {
        let leaves = blk.sorted_unique_leaves;
        if leaves.len() != blk.columns.len() || leaves.is_empty() {
            return Err((blk_idx, "mismatched queried leaves and column count"));
        }

        let top_bits = choose_top_bits(blk.log_n, leaves.len(), true);
        let can_split = top_bits > 0
            && blk.log_n < usize::BITS as usize
            && leaves.windows(2).all(|w| w[0] < w[1])
            && *leaves.last().unwrap() < (1usize << blk.log_n);

        if !can_split {
            let task_idx = tasks.len();
            tasks.push(SubtreeTask::FullBlock { blk_idx });
            block_plans.push(BlockPlan::Whole { task_idx });
            continue;
        }

        let split_h = blk.log_n - top_bits;
        let mut runs: Vec<(usize, usize, usize)> = Vec::with_capacity(1usize << top_bits);
        let mut start = 0usize;
        while start < leaves.len() {
            let sid = leaves[start] >> split_h;
            let mut end = start + 1;
            while end < leaves.len() && (leaves[end] >> split_h) == sid {
                end += 1;
            }
            runs.push((sid, start, end));
            start = end;
        }

        if runs.len() <= 1 {
            let task_idx = tasks.len();
            tasks.push(SubtreeTask::FullBlock { blk_idx });
            block_plans.push(BlockPlan::Whole { task_idx });
            continue;
        }

        // Precompute exact per-(subtree, height) sibling slices in canonical level-major order.
        let num_runs = runs.len();
        let sib_block_base = all_sib_slices.len();
        all_sib_slices.resize(sib_block_base + num_runs * split_h, (0, 0));

        cur_active.clear();
        cur_active.extend_from_slice(leaves);
        let mut run_counts: Vec<usize> = runs.iter().map(|&(_, s, e)| e - s).collect();
        let mut sib_cursor = 0usize;

        for h in 0..split_h {
            next_active.clear();
            let mut base = 0usize;
            for r in 0..num_runs {
                let cnt = run_counts[r];
                let run_slice = &cur_active[base..base + cnt];
                base += cnt;
                let sib_start = sib_cursor;
                let next_start = next_active.len();
                let mut i = 0usize;
                while i < run_slice.len() {
                    let idx = run_slice[i];
                    if (idx & 1) == 0 && i + 1 < run_slice.len() && run_slice[i + 1] == idx + 1 {
                        next_active.push(idx >> 1);
                        i += 2;
                    } else {
                        sib_cursor += 1;
                        next_active.push(idx >> 1);
                        i += 1;
                    }
                }
                all_sib_slices[sib_block_base + r * split_h + h] =
                    (sib_start, sib_cursor - sib_start);
                run_counts[r] = next_active.len() - next_start;
            }
            std::mem::swap(&mut cur_active, &mut next_active);
        }

        if sib_cursor > blk.siblings.len() {
            return Err((blk_idx, "truncated Merkle multiproof siblings"));
        }

        let task_start = tasks.len();
        for (r, &(_, l_start, l_end)) in runs.iter().enumerate() {
            tasks.push(SubtreeTask::Partial {
                blk_idx,
                leaf_start: l_start,
                leaf_end: l_end,
                sib_slices_start: sib_block_base + r * split_h,
                sib_slices_len: split_h,
            });
        }
        block_plans.push(BlockPlan::Split(SplitBlockMeta {
            split_h,
            top_sib_cursor: sib_cursor,
            task_start,
            num_runs,
        }));
    }

    // Single flat Rayon barrier for all subtrees across all blocks (zero nested parallelism).
    let run_task = |task: &SubtreeTask| -> SubtreeOutput {
        match *task {
            SubtreeTask::FullBlock { blk_idx } => {
                SubtreeOutput::FullBlock(verify_block_seq::<H, E>(params_id, &blocks[blk_idx]))
            }
            SubtreeTask::Partial {
                blk_idx,
                leaf_start,
                leaf_end,
                sib_slices_start,
                sib_slices_len,
            } => {
                let blk = &blocks[blk_idx];
                let (root, internal_hashes) = verify_subtree_range::<H, E>(
                    blk.tree_index,
                    params_id,
                    &blk.sorted_unique_leaves[leaf_start..leaf_end],
                    blk.columns.slice(leaf_start, leaf_end),
                    blk.siblings,
                    &all_sib_slices[sib_slices_start..sib_slices_start + sib_slices_len],
                );
                SubtreeOutput::Partial {
                    root,
                    internal_hashes,
                }
            }
        }
    };

    #[cfg(feature = "parallel")]
    let outputs: Vec<SubtreeOutput> = if tasks.len() > 1 {
        tasks.par_iter().map(run_task).collect()
    } else {
        tasks.iter().map(run_task).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let outputs: Vec<SubtreeOutput> = tasks.iter().map(run_task).collect();

    let internal_bytes = MERKLE_HEADER_BYTES + 64;
    let mut total = MerkleVerifyWork::default();

    for (blk_idx, (blk, plan)) in blocks.iter().zip(block_plans.iter()).enumerate() {
        match *plan {
            BlockPlan::Whole { task_idx } => match outputs[task_idx] {
                SubtreeOutput::FullBlock(res) => {
                    let work = res.map_err(|r| (blk_idx, r))?;
                    total.add_assign(work);
                }
                SubtreeOutput::Partial { .. } => unreachable!(),
            },
            BlockPlan::Split(ref meta) => {
                let mut subtree_roots: Vec<(usize, Digest)> = Vec::with_capacity(meta.num_runs);
                let mut internal_hashes = 0u64;
                for out in &outputs[meta.task_start..meta.task_start + meta.num_runs] {
                    match *out {
                        SubtreeOutput::Partial {
                            root,
                            internal_hashes: ih,
                        } => {
                            subtree_roots.push(root);
                            internal_hashes += ih;
                        }
                        SubtreeOutput::FullBlock(_) => unreachable!(),
                    }
                }
                let top_internal = finish_top_levels::<H, E>(
                    blk,
                    params_id,
                    meta.split_h,
                    subtree_roots,
                    meta.top_sib_cursor,
                )
                .map_err(|r| (blk_idx, r))?;
                internal_hashes += top_internal;

                let leaf_count = blk.sorted_unique_leaves.len() as u64;
                let leaf_bytes = blk.columns.leaf_bytes();
                total.add_assign(MerkleVerifyWork {
                    leaf_hashes: leaf_count,
                    internal_hashes,
                    total_nodes: leaf_count + internal_hashes,
                    total_permutations: leaf_count * H::permutations_for_bytes(leaf_bytes)
                        + internal_hashes * H::permutations_for_bytes(internal_bytes),
                });
            }
        }
    }

    Ok(total)
}

/// Verify a deduplicated Merkle multiproof for base-field columns.
pub fn verify_multiproof_f<H: HashBackend>(
    tree_index: u8,
    log_n: usize,
    params_id: [u8; 8],
    expected_root: &Digest,
    sorted_unique_leaves: &[usize],
    columns: &[Vec<F>],
    siblings: &[Digest],
    parallel: bool,
) -> Result<MerkleVerifyWork, &'static str> {
    let blk = MerkleBlockProof::<crate::algebra::field::K> {
        tree_index,
        log_n,
        expected_root,
        sorted_unique_leaves,
        columns: MerkleLeafColumns::Base(columns),
        siblings,
    };
    verify_multiproofs_batch::<H, crate::algebra::field::K>(params_id, &[blk], parallel)
        .map_err(|(_, reason)| reason)
}

/// Verify a deduplicated Merkle multiproof for extension-field columns.
pub fn verify_multiproof_k<H: HashBackend, E: ExtField>(
    tree_index: u8,
    log_n: usize,
    params_id: [u8; 8],
    expected_root: &Digest,
    sorted_unique_leaves: &[usize],
    columns: &[Vec<E>],
    siblings: &[Digest],
    parallel: bool,
) -> Result<MerkleVerifyWork, &'static str> {
    let blk = MerkleBlockProof::<E> {
        tree_index,
        log_n,
        expected_root,
        sorted_unique_leaves,
        columns: MerkleLeafColumns::Ext(columns),
        siblings,
    };
    verify_multiproofs_batch::<H, E>(params_id, &[blk], parallel).map_err(|(_, reason)| reason)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::field::K3;
    use crate::hash::{Blake3Backend, Sha3Backend};

    fn test_backend<H: HashBackend>() {
        // Test across small (log_n = 1) and larger (log_n = 10, exercising parallel upper levels) trees.
        for log_n in [1usize, 7, 10] {
            let n = 1usize << log_n;
            let width = 16usize;
            let params_id = [1, 2, 3, 4, 5, 6, 7, 8];
            let table: Vec<F> = (0..n * width).map(|i| F::from_u64(i as u64 + 3)).collect();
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

            let w1 = verify_multiproof_f::<H>(
                0,
                log_n,
                params_id,
                &tree.root(),
                &queried,
                &cols,
                &sibs,
                false,
            )
            .expect("1T verify must pass");
            let w2 = verify_multiproof_f::<H>(
                0,
                log_n,
                params_id,
                &tree.root(),
                &queried,
                &cols,
                &sibs,
                true,
            )
            .expect("parallel verify must pass");
            assert_eq!(w1.total_nodes, w2.total_nodes);
            assert_eq!(w1.total_permutations, w2.total_permutations);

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
                        false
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
                        false
                    )
                    .is_err()
                );
            }

            // Also check K3 leaf encoding & multiproof verification.
            let table_k3: Vec<K3> = (0..n * width)
                .map(|i| {
                    K3::new(
                        F::from_u64(i as u64 + 1),
                        F::from_u64(i as u64 * 3 + 2),
                        F::from_u64(i as u64 * 7 + 5),
                    )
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
                false,
            )
            .expect("K3 1T verify must pass");
            let wk2 = verify_multiproof_k::<H, K3>(
                1,
                log_n,
                params_id,
                &tree_k3.root(),
                &queried,
                &cols_k3,
                &sibs_k3,
                true,
            )
            .expect("K3 parallel verify must pass");
            assert_eq!(wk1.total_nodes, wk2.total_nodes);
            assert_eq!(wk1.total_permutations, wk2.total_permutations);
        }
    }

    #[test]
    fn merkle_roundtrip_sha3_and_blake3() {
        test_backend::<Sha3Backend>();
        test_backend::<Blake3Backend>();
    }

    #[test]
    fn merkle_subtree_split_and_batch_matches_seq() {
        // Exercise subtree splitting (num_leaves >= 140 => top_bits = 4, 16 subtrees) and
        // multi-block flat batch verification (split + unsplit blocks together) plus error cases.
        let log_n0 = 10usize;
        let n0 = 1usize << log_n0;
        let width0 = 8usize;
        let params_id = [9, 8, 7, 6, 5, 4, 3, 2];
        let table0: Vec<F> = (0..n0 * width0)
            .map(|i| F::from_u64((i as u64).wrapping_mul(17) + 1))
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
                K3::new(
                    F::from_u64(i as u64 + 1),
                    F::from_u64(i as u64 * 5 + 3),
                    F::from_u64(i as u64 * 11 + 7),
                )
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

        let w_seq = verify_multiproofs_batch::<Blake3Backend, K3>(params_id, &blocks, false)
            .expect("seq batch verify");
        let w_par = verify_multiproofs_batch::<Blake3Backend, K3>(params_id, &blocks, true)
            .expect("par batch verify");
        assert_eq!(w_seq.leaf_hashes, w_par.leaf_hashes);
        assert_eq!(w_seq.internal_hashes, w_par.internal_hashes);
        assert_eq!(w_seq.total_nodes, w_par.total_nodes);
        assert_eq!(w_seq.total_permutations, w_par.total_permutations);

        // Truncated siblings on split block -> Err in both modes.
        let truncated = &sibs0[..sibs0.len() - 1];
        assert!(
            verify_multiproof_f::<Blake3Backend>(
                0, log_n0, params_id, &root0, &q0, &cols0, truncated, true
            )
            .is_err()
        );

        // Extra trailing sibling on split block -> Err in both modes.
        let mut extra = sibs0.clone();
        extra.push([0u8; 32]);
        assert!(
            verify_multiproof_f::<Blake3Backend>(
                0, log_n0, params_id, &root0, &q0, &cols0, &extra, true
            )
            .is_err()
        );

        // Tampered leaf on split block -> Err in parallel mode.
        let mut bad_cols0 = cols0.clone();
        bad_cols0[q0.len() / 2][0] += F::ONE;
        assert!(
            verify_multiproof_f::<Blake3Backend>(
                0, log_n0, params_id, &root0, &q0, &bad_cols0, &sibs0, true
            )
            .is_err()
        );
    }
}

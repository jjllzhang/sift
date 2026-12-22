use crate::field::{ExtField, F, K3};
use crate::hash::{
    Digest, HashBackend, MERKLE_HEADER_BYTES, MERKLE_KIND_INTERNAL, MERKLE_KIND_LEAF_F,
    MERKLE_KIND_LEAF_K, TAG_MERKLE_INTERNAL, TAG_MERKLE_LEAF, encode_merkle_header,
};
use rayon::prelude::*;
use std::marker::PhantomData;
use std::mem::MaybeUninit;

/// Maximum leaf width supported is 2^8 = 256 elements (256 * 24 = 6144 bytes for K3).
const MAX_STACK_LEAF_BUF: usize = MERKLE_HEADER_BYTES + 256 * K3::BYTES;

/// Hash a single base-field leaf column using the canonical 16-byte header + LE bytes.
#[inline]
pub fn hash_leaf_f<H: HashBackend>(
    tree_index: u8,
    leaf_addr: usize,
    params_id: [u8; 8],
    col: &[F],
) -> Digest {
    debug_assert!(leaf_addr <= u32::MAX as usize);
    let hdr = encode_merkle_header(
        TAG_MERKLE_LEAF,
        tree_index,
        0,
        MERKLE_KIND_LEAF_F,
        leaf_addr as u32,
        params_id,
    );
    let total = MERKLE_HEADER_BYTES + col.len() * F::BYTES;
    if total <= MAX_STACK_LEAF_BUF {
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
    debug_assert!(leaf_addr <= u32::MAX as usize);
    let hdr = encode_merkle_header(
        TAG_MERKLE_LEAF,
        tree_index,
        0,
        MERKLE_KIND_LEAF_K,
        leaf_addr as u32,
        params_id,
    );
    let total = MERKLE_HEADER_BYTES + col.len() * E::BYTES;
    if total <= MAX_STACK_LEAF_BUF {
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
    debug_assert!(node_addr <= u32::MAX as usize);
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
            uninit[half..n]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, slot)| {
                    let left_leaf = &table[(2 * i) * width..(2 * i + 1) * width];
                    let right_leaf = &table[(2 * i + 1) * width..(2 * i + 2) * width];
                    let hl = hash_leaf_f::<H>(tree_index, 2 * i, params_id, left_leaf);
                    let hr = hash_leaf_f::<H>(tree_index, 2 * i + 1, params_id, right_leaf);
                    slot.write(hash_internal::<H>(tree_index, 1, i, params_id, &hl, &hr));
                });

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
            uninit[half..n]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, slot)| {
                    let left_leaf = &table[(2 * i) * width..(2 * i + 1) * width];
                    let right_leaf = &table[(2 * i + 1) * width..(2 * i + 2) * width];
                    let hl = hash_leaf_k::<H, E>(tree_index, 2 * i, params_id, left_leaf);
                    let hr = hash_leaf_k::<H, E>(tree_index, 2 * i + 1, params_id, right_leaf);
                    slot.write(hash_internal::<H>(tree_index, 1, i, params_id, &hl, &hr));
                });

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
            } else {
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
        let mut siblings = Vec::with_capacity(positions.len());
        for (h, addr) in positions {
            if h == 0 {
                let col = &table[addr * width..(addr + 1) * width];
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
    if sorted_unique_leaves.len() != columns.len() || sorted_unique_leaves.is_empty() {
        return Err("mismatched queried leaves and column count");
    }
    let width = columns[0].len();
    let leaf_bytes = MERKLE_HEADER_BYTES + width * F::BYTES;
    let leaf_hashes: Vec<(usize, Digest)> = if parallel && columns.len() >= 16 {
        sorted_unique_leaves
            .par_iter()
            .zip(columns.par_iter())
            .map(|(&idx, col)| (idx, hash_leaf_f::<H>(tree_index, idx, params_id, col)))
            .collect()
    } else {
        sorted_unique_leaves
            .iter()
            .zip(columns.iter())
            .map(|(&idx, col)| (idx, hash_leaf_f::<H>(tree_index, idx, params_id, col)))
            .collect()
    };

    let leaf_count = leaf_hashes.len() as u64;
    let mut work = verify_from_leaf_digests::<H>(
        tree_index,
        log_n,
        params_id,
        expected_root,
        leaf_hashes,
        siblings,
        parallel,
    )?;
    work.leaf_hashes = leaf_count;
    work.total_nodes += leaf_count;
    work.total_permutations += leaf_count * H::permutations_for_bytes(leaf_bytes);
    Ok(work)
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
    if sorted_unique_leaves.len() != columns.len() || sorted_unique_leaves.is_empty() {
        return Err("mismatched queried leaves and column count");
    }
    let width = columns[0].len();
    let leaf_bytes = MERKLE_HEADER_BYTES + width * E::BYTES;
    let leaf_hashes: Vec<(usize, Digest)> = if parallel && columns.len() >= 16 {
        sorted_unique_leaves
            .par_iter()
            .zip(columns.par_iter())
            .map(|(&idx, col)| (idx, hash_leaf_k::<H, E>(tree_index, idx, params_id, col)))
            .collect()
    } else {
        sorted_unique_leaves
            .iter()
            .zip(columns.iter())
            .map(|(&idx, col)| (idx, hash_leaf_k::<H, E>(tree_index, idx, params_id, col)))
            .collect()
    };

    let leaf_count = leaf_hashes.len() as u64;
    let mut work = verify_from_leaf_digests::<H>(
        tree_index,
        log_n,
        params_id,
        expected_root,
        leaf_hashes,
        siblings,
        parallel,
    )?;
    work.leaf_hashes = leaf_count;
    work.total_nodes += leaf_count;
    work.total_permutations += leaf_count * H::permutations_for_bytes(leaf_bytes);
    Ok(work)
}

fn verify_from_leaf_digests<H: HashBackend>(
    tree_index: u8,
    log_n: usize,
    params_id: [u8; 8],
    expected_root: &Digest,
    mut current: Vec<(usize, Digest)>,
    siblings: &[Digest],
    parallel: bool,
) -> Result<MerkleVerifyWork, &'static str> {
    let mut sib_cursor = 0usize;
    let mut internal_hashes = 0u64;
    let internal_bytes = MERKLE_HEADER_BYTES + 64;

    for h in 0..log_n {
        let mut tasks: Vec<(usize, Digest, Digest)> = Vec::with_capacity(current.len());
        let mut i = 0;
        while i < current.len() {
            let (idx, ha) = current[i];
            if (idx & 1) == 0 && i + 1 < current.len() && current[i + 1].0 == idx + 1 {
                tasks.push((idx >> 1, ha, current[i + 1].1));
                i += 2;
            } else {
                if sib_cursor >= siblings.len() {
                    return Err("truncated Merkle multiproof siblings");
                }
                let sib = siblings[sib_cursor];
                sib_cursor += 1;
                if (idx & 1) == 0 {
                    tasks.push((idx >> 1, ha, sib));
                } else {
                    tasks.push((idx >> 1, sib, ha));
                }
                i += 1;
            }
        }
        internal_hashes += tasks.len() as u64;
        current = if parallel && tasks.len() >= 128 {
            tasks
                .par_iter()
                .map(|&(p_idx, ref l, ref r)| {
                    (
                        p_idx,
                        hash_internal::<H>(tree_index, (h + 1) as u8, p_idx, params_id, l, r),
                    )
                })
                .collect()
        } else {
            tasks
                .iter()
                .map(|&(p_idx, ref l, ref r)| {
                    (
                        p_idx,
                        hash_internal::<H>(tree_index, (h + 1) as u8, p_idx, params_id, l, r),
                    )
                })
                .collect()
        };
    }

    if sib_cursor != siblings.len() {
        return Err("extra unused Merkle multiproof siblings");
    }
    if current.len() != 1 || current[0].0 != 0 || &current[0].1 != expected_root {
        return Err("Merkle multiproof root mismatch");
    }

    Ok(MerkleVerifyWork {
        leaf_hashes: 0,
        internal_hashes,
        total_nodes: internal_hashes,
        total_permutations: internal_hashes * H::permutations_for_bytes(internal_bytes),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::K3;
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
}

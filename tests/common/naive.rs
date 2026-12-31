//! Independent naive O(N^2) reference implementation over Goldilocks extension fields
//! (K2 = F_p[u]/(u^2 - 7) and K3 = F_p[u]/(u^3 - u - 1)) (Horner encoding, dense eq, dense
//! inner products at every round, direct terminal MLE/Horner/deferred verification, Canopy
//! subtree-forest + dual-tree shifts, and Lagrange column recovery) used for `matches_naive`
//! correctness tests.

use sift::algebra::field::{
    ExtensionField, F, Field, Goldilocks, PrimeCharacteristicRing, digest_to_ext_limbs, lerp,
    lerp_base, two_adic_root_of_unity,
};
use sift::algebra::ntt::{encode_table_f_naive, encode_table_k_naive, horner_k_at_base};
use sift::algebra::poly::{DeferredKind, DeferredTerm};
use sift::hash::{HashBackend, TREE_IDX_CANOPY_Y, compute_params_hash, params_id_from_hash};
use sift::merkle::MerkleTree;
use sift::sift::BlockOpening;
use sift::transcript::{MsgTag, StepTag, Transcript, TranscriptState};
use sift::{Commitment, Plan, Proof};

pub fn dot_k<E: ExtensionField<Goldilocks>>(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    let mut acc = E::ZERO;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

pub fn fold_naive<E: ExtensionField<Goldilocks>>(a: &[E], t: E) -> Vec<E> {
    assert!(a.len() >= 2 && a.len().is_multiple_of(2));
    a.as_chunks::<2>()
        .0
        .iter()
        .map(|&[lo, hi]| lerp(lo, hi, t))
        .collect()
}

pub fn mle_naive<E: ExtensionField<Goldilocks>>(a: &[E], z: &[E]) -> E {
    assert_eq!(a.len(), 1usize << z.len());
    let mut cur = a.to_vec();
    for &t in z {
        cur = fold_naive(&cur, t);
    }
    cur[0]
}

pub fn eq_naive<E: ExtensionField<Goldilocks>>(z: &[E]) -> Vec<E> {
    let n = 1usize << z.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut prod = E::ONE;
        for (j, &x) in z.iter().enumerate() {
            if (i >> j) & 1 == 1 {
                prod *= x;
            } else {
                prod *= E::ONE - x;
            }
        }
        out.push(prod);
    }
    out
}

pub fn deferred_naive<E: ExtensionField<Goldilocks>>(
    terms: &[DeferredTerm<E>],
    challenges: &[E],
    terminal_g: &[E],
) -> E {
    let mut acc = E::ZERO;
    for term in terms {
        let prefix = &challenges[term.start_chal..];
        let (weight, val) = match &term.kind {
            DeferredKind::Eq(a) => {
                let mut w = E::ONE;
                for (&ai, &ri) in a[..prefix.len()].iter().zip(prefix.iter()) {
                    w *= lerp(E::ONE - ai, ai, ri);
                }
                let v = mle_naive(terminal_g, &a[prefix.len()..]);
                (w, v)
            }
            DeferredKind::Pow(x) => {
                let mut w = E::ONE;
                let mut cur_x = *x;
                for &ri in prefix {
                    w *= lerp_base(F::ONE, cur_x, ri);
                    cur_x = cur_x.square();
                }
                let v = horner_k_at_base(terminal_g, cur_x);
                (w, v)
            }
            DeferredKind::Basis(idx) => {
                let mut w = E::ONE;
                let mut cur_idx = *idx;
                for &ri in prefix {
                    w *= if (cur_idx & 1) == 1 { ri } else { E::ONE - ri };
                    cur_idx >>= 1;
                }
                (w, terminal_g[cur_idx])
            }
        };
        acc += term.coeff * weight * val;
    }
    acc
}

/// Lagrange column recovery.
/// Given `k` pairs `(x_j, col_j)` where each `col_j` has length `width`, recovers the
/// interleaved message of length `width * k`.
pub fn recover_columns_naive<E: ExtensionField<Goldilocks>>(
    columns: &[(F, Vec<E>)],
    k: usize,
) -> Vec<E> {
    assert!(columns.len() >= k && k >= 1);
    let width = columns[0].1.len();
    let mut rows = vec![vec![E::ZERO; k]; width];
    let subset = &columns[..k];

    for (j, (xj, col_j)) in subset.iter().enumerate() {
        let mut basis = vec![F::ONE];
        for (i, (ui, _)) in subset.iter().enumerate() {
            if i != j {
                let mut next = vec![F::ZERO; basis.len() + 1];
                for (deg, &c) in basis.iter().enumerate() {
                    next[deg] -= c * *ui;
                    next[deg + 1] += c;
                }
                basis = next;
            }
        }
        // Evaluate basis at xj via Horner.
        let mut denom = F::ZERO;
        for &c in basis.iter().rev() {
            denom = denom * *xj + c;
        }
        let inv = denom.try_inverse().expect("distinct domain points");
        for (row, &y) in rows.iter_mut().zip(col_j.iter()) {
            let scaled = y * inv;
            for (deg, &b_coeff) in basis.iter().enumerate() {
                row[deg] += scaled * b_coeff;
            }
        }
    }

    let mut out = Vec::with_capacity(width * k);
    for col_idx in 0..k {
        for row in &rows {
            out.push(row[col_idx]);
        }
    }
    out
}

/// Run an independent naive O(N^2) dense-algebra check against the commitment and proof produced
/// by the fast prover for extension field E, supporting legacy schedules, authenticated shift FS,
/// and `Sift* with Canopy`, and returning the naive final transcript state.
pub fn check_matches_naive_ext<H: HashBackend, E: ExtensionField<Goldilocks>>(
    plan: &Plan,
    message: &[F],
    z: &[E],
    y: E,
    cm: &Commitment<E>,
    proof: &Proof<E>,
) -> TranscriptState {
    assert_eq!(plan.ext, E::DIMENSION, "plan.ext mismatch with field E");
    let params_hash = compute_params_hash::<H>(plan);
    let params_id = params_id_from_hash(&params_hash);
    let mut transcript = Transcript::<H>::new(params_hash);
    let mut a: Vec<E> = message.iter().copied().map(E::from).collect();
    let original = a.clone();

    assert_eq!(mle_naive(&a, z), y, "initial MLE claim mismatch");

    let step0 = &plan.steps[0];
    let naive_table0_f = encode_table_f_naive(message, step0.b, step0.r);

    let (naive_forest0, naive_z, naive_y_table, early_pts) = if let Some(can) = &plan.canopy {
        let forest0 = MerkleTree::<H>::build_f_forest(
            0,
            params_id,
            &naive_table0_f,
            step0.width(),
            can.subtree_height,
        );
        let z_vec: Vec<E> = forest0
            .subtree_roots()
            .iter()
            .flat_map(digest_to_ext_limbs::<E>)
            .collect();
        let step1 = &plan.steps[1];
        let y_table = encode_table_k_naive(&z_vec, step1.physical_b(), step1.r);
        let tree_y = MerkleTree::<H>::build_k(
            TREE_IDX_CANOPY_Y,
            params_id,
            &y_table,
            step1.physical_width(),
        );
        assert_eq!(cm.root, tree_y.root(), "Canopy root_Y mismatch");
        transcript.absorb_root(&cm.root);
        let a_dim = step0.d - step0.b;
        let e_pts: Vec<Vec<E>> = transcript
            .sample_power_group_points(StepTag::CanopyEarlySeed, can.h_z, a_dim, can.z_groups)
            .unwrap();
        assert_eq!(cm.early_evals.len(), can.h_z);
        for (i, pt) in e_pts.iter().enumerate() {
            assert_eq!(
                mle_naive(&z_vec, pt),
                cm.early_evals[i],
                "Canopy early Z eval {i} mismatch"
            );
        }
        transcript.absorb_k_slice(MsgTag::EarlyEvalVec, &cm.early_evals);
        (Some(forest0), Some(z_vec), Some(y_table), e_pts)
    } else {
        let tree0 = MerkleTree::<H>::build_f(0, params_id, &naive_table0_f, step0.width());
        assert_eq!(cm.root, tree0.root(), "block 0 root mismatch");
        assert_eq!(cm.early_evals, [] as [E; 0]);
        transcript.absorb_root(&cm.root);
        (None, None, None, Vec::new())
    };

    let init_pts0: Vec<Vec<E>> = transcript
        .sample_power_group_points(StepTag::CommitSeed, step0.h, step0.d, step0.groups)
        .unwrap();
    for (i, pt) in init_pts0.iter().enumerate() {
        assert_eq!(
            mle_naive(&a, pt),
            cm.evals[i],
            "block 0 init eval {i} mismatch"
        );
    }

    transcript.absorb_root(&cm.root);
    if plan.canopy.is_some() {
        transcript.absorb_k_slice(MsgTag::EarlyEvalVec, &cm.early_evals);
    }
    transcript.absorb_k_slice(MsgTag::EvalVec, &cm.evals);
    transcript.absorb_k_slice(MsgTag::StatementZ, z);
    transcript.absorb_k(MsgTag::StatementY, y);

    let mut w = eq_naive(z);
    let mut claim = y;
    let mut terms = vec![DeferredTerm {
        coeff: E::ONE,
        start_chal: 0,
        kind: DeferredKind::Eq(z.to_vec()),
    }];
    let mut pending_canopy_pows: Vec<(E, F)> = Vec::new();
    assert_eq!(dot_k(&a, &w), claim);

    let mut pins: Vec<(Vec<E>, E)> = init_pts0
        .into_iter()
        .enumerate()
        .map(|(i, pt)| (pt, cm.evals[i]))
        .collect();

    let mut cur_table_k: Vec<E> = naive_table0_f.iter().copied().map(E::from).collect();
    let mut cur_dual_tables: Option<(Vec<E>, Vec<E>)> = None;
    let mut all_challenges = Vec::new();
    let num_blocks = plan.steps.len();

    for (blk_idx, step) in plan.steps.iter().enumerate() {
        let blk_msg = &proof.blocks[blk_idx];
        let before = a.clone();
        let mut rs = Vec::with_capacity(step.b);

        assert_eq!(blk_msg.folds.len(), step.b);
        for (fold_idx, fmsg) in blk_msg.folds.iter().enumerate() {
            let cur_d = step.d - fold_idx;

            // Naive H_0 and H_2.
            let a0: Vec<E> = a.iter().step_by(2).copied().collect();
            let a1: Vec<E> = a.iter().skip(1).step_by(2).copied().collect();
            let w0: Vec<E> = w.iter().step_by(2).copied().collect();
            let w1: Vec<E> = w.iter().skip(1).step_by(2).copied().collect();
            let da: Vec<E> = a0.iter().zip(a1.iter()).map(|(&x, &y)| y - x).collect();
            let dw: Vec<E> = w0.iter().zip(w1.iter()).map(|(&x, &y)| y - x).collect();
            let naive_h0 = dot_k(&a0, &w0);
            let naive_h2 = dot_k(&da, &dw);
            assert_eq!(
                (fmsg.h0, fmsg.h2),
                (naive_h0, naive_h2),
                "block {blk_idx} fold {fold_idx} sumcheck quad mismatch"
            );

            assert_eq!(fmsg.slopes.len(), step.h);
            for (i, (pt, _)) in pins.iter().enumerate() {
                let s = mle_naive(&a1, &pt[1..]) - mle_naive(&a0, &pt[1..]);
                assert_eq!(
                    fmsg.slopes[i], s,
                    "slope mismatch blk {blk_idx} fold {fold_idx} pin {i}"
                );
            }

            transcript.absorb_quad(fmsg.h0, fmsg.h2);
            transcript.absorb_k_slice(MsgTag::Slopes, &fmsg.slopes);

            let fresh_pts: Vec<Vec<E>> = if step.kind.has_fresh_evals() {
                let ng = step.fresh_groups_for_fold(plan, fold_idx).unwrap();
                let q_pts: Vec<Vec<E>> = transcript
                    .sample_power_group_points(StepTag::FoldFreshPoints, step.c, cur_d - 1, ng)
                    .unwrap();
                assert_eq!(fmsg.fresh_pairs.len(), step.c);
                for (m_idx, q) in q_pts.iter().enumerate() {
                    assert_eq!(fmsg.fresh_pairs[m_idx].0, mle_naive(&a0, q));
                    assert_eq!(fmsg.fresh_pairs[m_idx].1, mle_naive(&a1, q));
                }
                transcript.absorb_fresh_pairs(&fmsg.fresh_pairs);
                q_pts
            } else {
                assert_eq!(fmsg.fresh_pairs, [] as [(E, E); 0]);
                Vec::new()
            };

            let beta: E = transcript.sample_k(StepTag::FoldChallenge);
            rs.push(beta);
            all_challenges.push(beta);

            if !pending_canopy_pows.is_empty() {
                let one_minus_b = E::ONE - beta;
                for (gp, x) in pending_canopy_pows.drain(..) {
                    terms.push(DeferredTerm {
                        coeff: gp * one_minus_b,
                        start_chal: all_challenges.len(),
                        kind: DeferredKind::Pow(x),
                    });
                }
            }

            let h1 = claim - fmsg.h0.double() - fmsg.h2;
            claim = fmsg.h0 + beta * (h1 + beta * fmsg.h2);
            a = fold_naive(&a, beta);
            w = fold_naive(&w, beta);
            assert_eq!(
                dot_k(&a, &w),
                claim,
                "dense sumcheck invariant failed after fold"
            );
            assert_eq!(
                deferred_naive(&terms, &all_challenges, &a),
                claim,
                "deferred invariant failed after fold"
            );

            for (i, (pt, val)) in pins.iter_mut().enumerate() {
                *val += (beta - pt[0]) * fmsg.slopes[i];
                pt.remove(0);
                assert_eq!(mle_naive(&a, pt), *val, "pin invariant failed after fold");
            }

            if step.kind.has_fresh_evals() {
                let gamma: E = transcript.sample_k(StepTag::FoldFreshBatch);
                let mut gp = gamma;
                for (m_idx, q) in fresh_pts.iter().enumerate() {
                    let y_m = lerp(fmsg.fresh_pairs[m_idx].0, fmsg.fresh_pairs[m_idx].1, beta);
                    assert_eq!(mle_naive(&a, q), y_m);
                    let ev = eq_naive(q);
                    for (wv, evv) in w.iter_mut().zip(ev.iter()) {
                        *wv += gp * *evv;
                    }
                    claim += gp * y_m;
                    terms.push(DeferredTerm {
                        coeff: gp,
                        start_chal: all_challenges.len(),
                        kind: DeferredKind::Eq(q.clone()),
                    });
                    gp *= gamma;
                }
                assert_eq!(dot_k(&a, &w), claim, "fresh batch invariant failed");
                assert_eq!(
                    deferred_naive(&terms, &all_challenges, &a),
                    claim,
                    "deferred invariant failed after fresh batch"
                );
            }
        }

        // Check virtual folded column equality & Lagrange recovery on first k columns.
        let width = step.width();
        let k = a.len();
        let n = step.domain_size();
        let omega_n = two_adic_root_of_unity(step.log_n() as u32).unwrap();
        let eq_rs = eq_naive(&rs);

        let mut col_pairs = Vec::with_capacity(k);
        let mut scalar_pairs = Vec::with_capacity(k);
        for c_idx in 0..n {
            let x = omega_n.exp_u64(c_idx as u64);
            let col = &cur_table_k[c_idx * width..(c_idx + 1) * width];
            let folded_y = dot_k(&eq_rs, col);
            assert_eq!(
                folded_y,
                horner_k_at_base(&a, x),
                "virtual column folding mismatch"
            );
            if c_idx < k {
                col_pairs.push((x, col.to_vec()));
                scalar_pairs.push((x, vec![folded_y]));
            }
        }
        assert_eq!(
            recover_columns_naive(&scalar_pairs, k),
            a,
            "Lagrange recovery of folded row failed at block {blk_idx}"
        );
        assert_eq!(
            recover_columns_naive(&col_pairs, k),
            before,
            "Lagrange recovery of parent table failed at block {blk_idx}"
        );

        // If this block is Canopy dual-tree (block 1), also verify separate Lagrange recovery
        // on tree_g and tree_y physical columns.
        if let Some((ref g_tab, ref y_tab)) = cur_dual_tables {
            let phys_w = step.physical_width();
            let phys_eq = eq_naive(&rs[1..]);
            let mut g_pairs = Vec::with_capacity(k);
            let mut y_pairs = Vec::with_capacity(k);
            for c_idx in 0..n {
                let x = omega_n.exp_u64(c_idx as u64);
                let col_g = &g_tab[c_idx * phys_w..(c_idx + 1) * phys_w];
                let col_y = &y_tab[c_idx * phys_w..(c_idx + 1) * phys_w];
                let folded_dual = lerp(dot_k(&phys_eq, col_g), dot_k(&phys_eq, col_y), rs[0]);
                assert_eq!(
                    folded_dual,
                    horner_k_at_base(&a, x),
                    "Canopy dual-tree column folding mismatch"
                );
                if c_idx < k {
                    g_pairs.push((x, col_g.to_vec()));
                    y_pairs.push((x, col_y.to_vec()));
                }
            }
            let expected_g: Vec<E> = before.iter().step_by(2).copied().collect();
            let expected_z: Vec<E> = before.iter().skip(1).step_by(2).copied().collect();
            assert_eq!(recover_columns_naive(&g_pairs, k), expected_g);
            assert_eq!(recover_columns_naive(&y_pairs, k), expected_z);
        }

        let log_n = step.log_n();
        if blk_idx + 1 < num_blocks {
            let next_step = &plan.steps[blk_idx + 1];
            let next_blk_msg = &proof.blocks[blk_idx + 1];
            let next_root = next_blk_msg.root.expect("next block must have root");

            if blk_idx == 0
                && let Some(can) = &plan.canopy
            {
                let g_vec = a.clone();
                let z_vec = naive_z.as_ref().unwrap();
                let g_tab = encode_table_k_naive(&g_vec, next_step.physical_b(), next_step.r);
                let tree_g =
                    MerkleTree::<H>::build_k(1, params_id, &g_tab, next_step.physical_width());
                assert_eq!(next_root, tree_g.root(), "Canopy block 1 root_g mismatch");

                let mut w_msg = Vec::with_capacity(g_vec.len() * 2);
                for (&gv, &zv) in g_vec.iter().zip(z_vec.iter()) {
                    w_msg.push(gv);
                    w_msg.push(zv);
                }

                transcript.absorb_root(&next_root);
                let next_pts: Vec<Vec<E>> = transcript
                    .sample_power_group_points(
                        StepTag::ShiftSeed,
                        next_step.h,
                        next_step.d,
                        next_step.groups,
                    )
                    .unwrap();
                for (i, pt) in next_pts.iter().enumerate() {
                    assert_eq!(mle_naive(&w_msg, pt), next_blk_msg.init_evals[i]);
                }
                transcript.absorb_k_slice(MsgTag::EvalVec, &next_blk_msg.init_evals);

                let query_indices =
                    transcript.sample_dyadic_indices(StepTag::ShiftQueries, log_n, step.t);
                let mut unique = query_indices.clone();
                unique.sort_unstable();
                unique.dedup();
                if let BlockOpening::Base { columns, siblings } = &proof.openings[0] {
                    let forest0 = naive_forest0.as_ref().unwrap();
                    for (pos, &idx) in unique.iter().enumerate() {
                        assert_eq!(
                            columns[pos].as_slice(),
                            &naive_table0_f[idx * width..(idx + 1) * width]
                        );
                    }
                    assert_eq!(
                        *siblings,
                        forest0.open_siblings_f(&naive_table0_f, width, &unique)
                    );
                } else {
                    panic!("expected Base opening for Canopy block 0");
                }
                if plan.authenticated_shift_fs {
                    transcript.absorb_opening(&proof.openings[0]);
                }

                let gamma: E = transcript.sample_k(StepTag::ShiftBatch);
                let mut gp = gamma;

                for term in &mut terms {
                    match &mut term.kind {
                        DeferredKind::Eq(pt) => {
                            let insert_pos = all_challenges.len() - term.start_chal;
                            pt.insert(insert_pos, E::ZERO);
                        }
                        DeferredKind::Pow(_) | DeferredKind::Basis(_) => unreachable!(),
                    }
                }

                let mut w_even = w;
                let mut w_odd = vec![E::ZERO; w_even.len()];

                for (pt, val) in &pins {
                    let ev = eq_naive(pt);
                    for (wv, evv) in w_even.iter_mut().zip(ev.iter()) {
                        *wv += gp * *evv;
                    }
                    claim += gp * *val;
                    let mut ext_pt = Vec::with_capacity(pt.len() + 1);
                    ext_pt.push(E::ZERO);
                    ext_pt.extend_from_slice(pt);
                    terms.push(DeferredTerm {
                        coeff: gp,
                        start_chal: all_challenges.len(),
                        kind: DeferredKind::Eq(ext_pt),
                    });
                    gp *= gamma;
                }
                for &idx in &query_indices {
                    let x = omega_n.exp_u64(idx as u64);
                    let u_val = horner_k_at_base(&g_vec, x);
                    let mut cur_x = F::ONE;
                    for wv in &mut w_even {
                        *wv += gp * cur_x;
                        cur_x *= x;
                    }
                    claim += gp * u_val;
                    pending_canopy_pows.push((gp, x));
                    gp *= gamma;
                }
                for (q_pt, &ev_val) in early_pts.iter().zip(cm.early_evals.iter()) {
                    let ev = eq_naive(q_pt);
                    for (wv, evv) in w_odd.iter_mut().zip(ev.iter()) {
                        *wv += gp * *evv;
                    }
                    claim += gp * ev_val;
                    let mut ext_q = Vec::with_capacity(q_pt.len() + 1);
                    ext_q.push(E::ONE);
                    ext_q.extend_from_slice(q_pt);
                    terms.push(DeferredTerm {
                        coeff: gp,
                        start_chal: all_challenges.len(),
                        kind: DeferredKind::Eq(ext_q),
                    });
                    gp *= gamma;
                }
                let subroots = naive_forest0.as_ref().unwrap().subtree_roots();
                for &idx in &query_indices {
                    let s = idx >> can.subtree_height;
                    let limbs = digest_to_ext_limbs::<E>(&subroots[s]);
                    for (l, &limb_val) in limbs.iter().enumerate() {
                        w_odd[4 * s + l] += gp;
                        claim += gp * limb_val;
                        terms.push(DeferredTerm {
                            coeff: gp,
                            start_chal: all_challenges.len(),
                            kind: DeferredKind::Basis((s << 3) | (l << 1) | 1),
                        });
                        gp *= gamma;
                    }
                }

                let mut w_next = Vec::with_capacity(w_even.len() * 2);
                for (&we, &wo) in w_even.iter().zip(w_odd.iter()) {
                    w_next.push(we);
                    w_next.push(wo);
                }
                w = w_next;
                a = w_msg;
                pins = next_pts
                    .into_iter()
                    .zip(next_blk_msg.init_evals.iter().copied())
                    .collect();
                assert_eq!(dot_k(&a, &w), claim, "Canopy shift 0->1 invariant failed");

                // Interleave physical g_tab and y_table columns into virtual table for block 1.
                let y_tab = naive_y_table.as_ref().unwrap();
                let phys_w = next_step.physical_width();
                let n1 = next_step.domain_size();
                let mut virtual_tab = Vec::with_capacity(n1 * next_step.width());
                for c_idx in 0..n1 {
                    let cg = &g_tab[c_idx * phys_w..(c_idx + 1) * phys_w];
                    let cy = &y_tab[c_idx * phys_w..(c_idx + 1) * phys_w];
                    for (&gv, &yv) in cg.iter().zip(cy.iter()) {
                        virtual_tab.push(gv);
                        virtual_tab.push(yv);
                    }
                }
                cur_table_k = virtual_tab;
                cur_dual_tables = Some((g_tab, y_tab.clone()));
                continue;
            }

            transcript.absorb_root(&next_root);
            let next_pts: Vec<Vec<E>> = transcript
                .sample_power_group_points(
                    StepTag::ShiftSeed,
                    next_step.h,
                    next_step.d,
                    next_step.groups,
                )
                .unwrap();
            for (i, pt) in next_pts.iter().enumerate() {
                assert_eq!(mle_naive(&a, pt), next_blk_msg.init_evals[i]);
            }
            transcript.absorb_k_slice(MsgTag::EvalVec, &next_blk_msg.init_evals);

            let query_indices =
                transcript.sample_dyadic_indices(StepTag::ShiftQueries, log_n, step.t);
            if let Some((ref g_tab, ref y_tab)) = cur_dual_tables {
                let mut unique = query_indices.clone();
                unique.sort_unstable();
                unique.dedup();
                let phys_w = step.physical_width();
                if let BlockOpening::DualExt {
                    columns_g,
                    columns_y,
                    ..
                } = &proof.openings[blk_idx]
                {
                    for (pos, &idx) in unique.iter().enumerate() {
                        assert_eq!(
                            columns_g[pos].as_slice(),
                            &g_tab[idx * phys_w..(idx + 1) * phys_w]
                        );
                        assert_eq!(
                            columns_y[pos].as_slice(),
                            &y_tab[idx * phys_w..(idx + 1) * phys_w]
                        );
                    }
                } else {
                    panic!("expected DualExt opening at block {blk_idx}");
                }
            }
            if plan.authenticated_shift_fs {
                transcript.absorb_opening(&proof.openings[blk_idx]);
            }
            let gamma: E = transcript.sample_k(StepTag::ShiftBatch);
            let mut gp = gamma;

            for (pt, val) in &pins {
                let ev = eq_naive(pt);
                for (wv, evv) in w.iter_mut().zip(ev.iter()) {
                    *wv += gp * *evv;
                }
                claim += gp * *val;
                terms.push(DeferredTerm {
                    coeff: gp,
                    start_chal: all_challenges.len(),
                    kind: DeferredKind::Eq(pt.clone()),
                });
                gp *= gamma;
            }
            for &idx in &query_indices {
                let x = omega_n.exp_u64(idx as u64);
                let u_val = horner_k_at_base(&a, x);
                let mut cur_x = F::ONE;
                for wv in &mut w {
                    *wv += gp * cur_x;
                    cur_x *= x;
                }
                claim += gp * u_val;
                terms.push(DeferredTerm {
                    coeff: gp,
                    start_chal: all_challenges.len(),
                    kind: DeferredKind::Pow(x),
                });
                gp *= gamma;
            }
            pins = next_pts
                .into_iter()
                .zip(next_blk_msg.init_evals.iter().copied())
                .collect();
            assert_eq!(dot_k(&a, &w), claim, "shift batch invariant failed");
            assert_eq!(
                deferred_naive(&terms, &all_challenges, &a),
                claim,
                "deferred invariant failed after shift batch"
            );

            cur_table_k = encode_table_k_naive(&a, next_step.b, next_step.r);
            cur_dual_tables = None;
        } else {
            // Direct terminal check against explicit g in E^{2^{z_f}}.
            assert_eq!(proof.terminal_g.len(), 1usize << plan.z);
            assert_eq!(proof.terminal_g, a, "terminal vector g mismatch");
            if plan.canopy.is_none() {
                let mut reduced = original.clone();
                for &ch in &all_challenges {
                    reduced = fold_naive(&reduced, ch);
                }
                assert_eq!(proof.terminal_g, reduced, "terminal g != folded original");
            }

            transcript.absorb_k_slice(MsgTag::TerminalVec, &proof.terminal_g);
            let query_indices =
                transcript.sample_dyadic_indices(StepTag::TermQueries, log_n, step.t);

            for (pt, val) in &pins {
                assert_eq!(
                    mle_naive(&proof.terminal_g, pt),
                    *val,
                    "direct terminal MLE check failed"
                );
            }
            for &idx in &query_indices {
                let x = omega_n.exp_u64(idx as u64);
                let col = &cur_table_k[idx * width..(idx + 1) * width];
                let folded_y = dot_k(&eq_rs, col);
                assert_eq!(
                    horner_k_at_base(&proof.terminal_g, x),
                    folded_y,
                    "direct terminal Horner shift check failed"
                );
            }
            assert_eq!(
                dot_k(&proof.terminal_g, &w),
                claim,
                "direct terminal dense inner product failed"
            );
            assert_eq!(
                deferred_naive(&terms, &all_challenges, &proof.terminal_g),
                claim,
                "direct terminal deferred kernel check failed"
            );
        }
    }

    transcript.state()
}

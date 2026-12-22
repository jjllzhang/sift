//! Independent naive O(N^2) reference implementation over Goldilocks extension fields
//! (K2 = F_p[u]/(u^2 - 7) and K3 = F_p[u]/(u^3 - 7)) mirroring repro/data/test185.py
//! (Horner encoding, dense eq, dense inner products at every round, direct terminal
//! MLE/Horner/deferred verification, and Lagrange column recovery) used for `matches_naive`
//! correctness tests.

use crate::field::{ExtField, F, K};
use crate::hash::{HashBackend, compute_params_hash};
use crate::ntt::{encode_table_f_naive, encode_table_k_naive, horner_k_at_base};
use crate::pcs::{Commitment, Proof};
use crate::plan::Plan;
use crate::poly::{DeferredKind, DeferredTerm};
use crate::transcript::{MsgTag, StepTag, Transcript};

pub fn dot_k<E: ExtField>(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    let mut acc = E::ZERO;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

pub fn fold_naive<E: ExtField>(a: &[E], t: E) -> Vec<E> {
    assert!(a.len() >= 2 && a.len() % 2 == 0);
    a.chunks_exact(2)
        .map(|pair| E::lerp(pair[0], pair[1], t))
        .collect()
}

pub fn mle_naive<E: ExtField>(a: &[E], z: &[E]) -> E {
    assert_eq!(a.len(), 1usize << z.len());
    let mut cur = a.to_vec();
    for &t in z {
        cur = fold_naive(&cur, t);
    }
    cur[0]
}

pub fn eq_naive<E: ExtField>(z: &[E]) -> Vec<E> {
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

pub fn deferred_naive<E: ExtField>(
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
                    w *= E::lerp(E::ONE - ai, ai, ri);
                }
                let v = mle_naive(terminal_g, &a[prefix.len()..]);
                (w, v)
            }
            DeferredKind::Pow(x) => {
                let mut w = E::ONE;
                let mut cur_x = *x;
                for &ri in prefix {
                    w *= E::lerp_base(F::ONE, cur_x, ri);
                    cur_x = cur_x.square();
                }
                let v = horner_k_at_base(terminal_g, cur_x);
                (w, v)
            }
        };
        acc += term.coeff * weight * val;
    }
    acc
}

/// Lagrange column recovery mirroring repro/data/test185.py::recover.
/// Given `k` pairs `(x_j, col_j)` where each `col_j` has length `width`, recovers the
/// interleaved message of length `width * k`.
pub fn recover_columns_naive<E: ExtField>(columns: &[(F, Vec<E>)], k: usize) -> Vec<E> {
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
        let inv = denom.inv().expect("distinct domain points");
        for (row, &y) in rows.iter_mut().zip(col_j.iter()) {
            let scaled = y.mul_base(inv);
            for (deg, &b_coeff) in basis.iter().enumerate() {
                row[deg] += scaled.mul_base(b_coeff);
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

/// Run an independent naive O(N^2) dense-algebra check over the default quadratic extension K = K2.
pub fn check_matches_naive<H: HashBackend>(
    plan: &Plan,
    message: &[F],
    z: &[K],
    y: K,
    cm: &Commitment<K>,
    proof: &Proof<K>,
) {
    check_matches_naive_ext::<H, K>(plan, message, z, y, cm, proof);
}

/// Run an independent naive O(N^2) dense-algebra check against the commitment and proof produced
/// by the fast prover for extension field E, verifying:
/// 1. Every table encoding matches naive Horner column-by-column;
/// 2. Every sumcheck polynomial (H_0, H_2), slope, fresh pair, and initial evaluation matches naive dense MLE/dot;
/// 3. Dense inner product <M, W> == w_run holds at every single fold and batch transition;
/// 4. Lagrange interpolation on k columns recovers both the folded row and parent table rows;
/// 5. Explicit terminal vector g equals the naive folded original message and directly satisfies
///    all retained OOD MLEs, all final shift Horner equations, and the deferred constraint <g, W> == claim.
pub fn check_matches_naive_ext<H: HashBackend, E: ExtField>(
    plan: &Plan,
    message: &[F],
    z: &[E],
    y: E,
    cm: &Commitment<E>,
    proof: &Proof<E>,
) {
    assert_eq!(plan.ext, E::DEGREE, "plan.ext mismatch with field E");
    let params_hash = compute_params_hash::<H>(plan);
    let mut transcript = Transcript::<H>::new(params_hash);
    let mut a: Vec<E> = message.iter().copied().map(E::from_base).collect();
    let original = a.clone();

    assert_eq!(mle_naive(&a, z), y, "initial MLE claim mismatch");

    let step0 = &plan.steps[0];
    let naive_table0_f = encode_table_f_naive(message, step0.b, step0.r);
    transcript.absorb_root(&cm.root);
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
    assert_eq!(dot_k(&a, &w), claim);

    let mut pins: Vec<(Vec<E>, E)> = init_pts0
        .into_iter()
        .enumerate()
        .map(|(i, pt)| (pt, cm.evals[i]))
        .collect();

    let mut cur_table_k: Vec<E> = naive_table0_f.into_iter().map(E::from_base).collect();
    let mut all_challenges = Vec::new();
    let num_blocks = plan.steps.len();

    for (blk_idx, step) in plan.steps.iter().enumerate() {
        let blk_msg = &proof.blocks[blk_idx];
        let before = a.clone();
        let mut rs = Vec::with_capacity(step.b);

        for fold_idx in 0..step.b {
            let cur_d = step.d - fold_idx;
            let fmsg = &blk_msg.folds[fold_idx];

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
                let ng = plan.fresh_groups_for_dim(step, cur_d - 1).unwrap();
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
                assert!(fmsg.fresh_pairs.is_empty());
                Vec::new()
            };

            let beta: E = transcript.sample_k(StepTag::FoldChallenge);
            rs.push(beta);
            all_challenges.push(beta);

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
                    let y_m = E::lerp(fmsg.fresh_pairs[m_idx].0, fmsg.fresh_pairs[m_idx].1, beta);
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
        let omega_n = F::two_adic_root_of_unity(step.log_n() as u32).unwrap();
        let eq_rs = eq_naive(&rs);

        let mut col_pairs = Vec::with_capacity(k);
        let mut scalar_pairs = Vec::with_capacity(k);
        for c_idx in 0..n {
            let x = omega_n.pow(c_idx as u64);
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

        let log_n = step.log_n();
        if blk_idx + 1 < num_blocks {
            let next_step = &plan.steps[blk_idx + 1];
            let next_blk_msg = &proof.blocks[blk_idx + 1];
            let next_root = next_blk_msg.root.expect("next block must have root");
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
                let x = omega_n.pow(idx as u64);
                let u_val = horner_k_at_base(&a, x);
                let mut cur_x = F::ONE;
                for wv in w.iter_mut() {
                    *wv += gp.mul_base(cur_x);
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
        } else {
            // Direct terminal check against explicit g in E^{2^{z_f}}.
            assert_eq!(proof.terminal_g.len(), 1usize << plan.z);
            assert_eq!(proof.terminal_g, a, "terminal vector g mismatch");
            let mut reduced = original.clone();
            for &ch in &all_challenges {
                reduced = fold_naive(&reduced, ch);
            }
            assert_eq!(proof.terminal_g, reduced, "terminal g != folded original");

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
                let x = omega_n.pow(idx as u64);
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
}

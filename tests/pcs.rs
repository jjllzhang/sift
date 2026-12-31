//! End-to-end PCS correctness, naive-oracle agreement, and tamper-rejection tests.

mod common {
    pub mod naive;
}

use common::naive::check_matches_naive_ext;
use sift::algebra::field::{
    BASE_BYTES, CUBIC_EXT_DEGREE, ExtensionField, F, GOLDILOCKS_P, Goldilocks, K, K2, K3,
    PrimeCharacteristicRing, ext_bytes, new_canonical_f, verify_field_parameters,
};
use sift::algebra::poly::mle_f;
use sift::hash::{Blake3Backend, HashBackend, Sha3Backend};
use sift::sift::{commit, commit_ext, open, open_ext, verify_bytes, verify_bytes_ext};
use sift::{
    BlockKind, CanopyPlan, Commitment, DecodingRegime, Params, PcsError, Plan, PlanStep,
    ProtocolConfig, RateSchedule,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f(&mut self) -> F {
        loop {
            let v = self.next_u64();
            if v < GOLDILOCKS_P {
                return new_canonical_f(v).unwrap();
            }
        }
    }

    fn next_ext<E: ExtensionField<Goldilocks>>(&mut self) -> E {
        let mut limbs = [F::ZERO; CUBIC_EXT_DEGREE];
        for limb in &mut limbs[..E::DIMENSION] {
            *limb = self.next_f();
        }
        E::from_basis_coefficients_slice(&limbs[..E::DIMENSION])
            .expect("slice length equals E::DIMENSION")
    }
}

fn synthetic_plan(
    ext: usize,
    target: u32,
    g: u32,
    rates: [usize; 3],
    modes: [BlockKind; 3],
) -> Plan {
    let steps = modes
        .into_iter()
        .enumerate()
        .map(|(i, kind)| {
            let d = 8 - 2 * i;
            let b = 2;
            let r = rates[i];
            let n = 1u64 << (d + r - b);
            let k = 1u64 << (d - b);
            let (h, c) = match kind {
                BlockKind::D => (3, if ext == 2 { 4 } else { 3 }),
                BlockKind::S => (3, 0),
            };
            PlanStep {
                d,
                r,
                b,
                agreement: u64::midpoint(n, k).max(k),
                t: 7,
                kind,
                h,
                c,
                l_bits: 12,
                mca_exceptions: 0,
                order: 0,
                groups: 2,
                loss: 0,
                physical_b: 0,
                trees: 1,
                subtrees: false,
                log2_c: 0,
                collinearity_t: 0,
                fresh_groups: Vec::new(),
            }
        })
        .collect();
    let is_mem = rates[1] > rates[0] + 1;
    let plan = Plan {
        mode: "RBRKS".to_string(),
        d: 8,
        r: rates[0],
        allow_large_lists: true,
        weights: [0, 0],
        shrink: usize::from(!is_mem),
        z: 2,
        tail: 0,
        ext,
        target,
        g,
        policy: is_mem.then(|| "mem:128g".to_string()),
        expected_bytes: None,
        cost: [0.0; 3],
        steps,
        field_draws: [0, 0],
        security: 100.0,
        variant_name: None,
        authenticated_shift_fs: false,
        canopy: None,
    };
    plan.validate().expect("synthetic plan must be valid");
    plan
}

fn run_matches_naive<H: HashBackend, E: ExtensionField<Goldilocks>>(
    target: u32,
    g: u32,
    rates: [usize; 3],
    combos: &[[BlockKind; 3]],
    seed: u64,
) {
    let mut rng = SplitMix64(seed);
    for &modes in combos {
        let plan = synthetic_plan(E::DIMENSION, target, g, rates, modes);
        let msg: Vec<F> = (0..(1usize << plan.d)).map(|_| rng.next_f()).collect();
        let z: Vec<E> = (0..plan.d).map(|_| rng.next_ext::<E>()).collect();
        let y = mle_f(&msg, &z);

        let (cm, st, cm_m) = commit_ext::<H, E>(&plan, msg.clone()).expect("commit must pass");
        let cm_bytes = cm.to_bytes();
        assert_eq!(cm_bytes.len(), Commitment::<E>::expected_bytes_ext(&plan));

        let (proof, proof_bytes, open_m) =
            open_ext::<H, E>(&cm, &st, &z, y).expect("open must pass");
        assert_eq!(proof.terminal_g.len(), 1usize << plan.z);

        // 1. Independent O(N^2) dense-algebra oracle + Lagrange column recovery.
        check_matches_naive_ext::<H, E>(&plan, &msg, &z, y, &cm, &proof);

        // 2. Verify serialized bytes (single-threaded SIMD verifier).
        let v1 = verify_bytes_ext::<H, E>(&plan, &cm_bytes, &z, y, &proof_bytes).unwrap();

        assert_eq!(v1.final_link_hex, open_m.final_link_hex);
        assert_eq!(v1.final_round_index, open_m.final_round_index);
        assert_eq!(
            v1.fs_requests,
            cm_m.commit_fs_requests + open_m.open_fs_requests
        );
        assert_eq!(v1.total_compressed_draws, open_m.total_compressed_draws);
        assert_eq!(v1.total_shift_bits, open_m.total_shift_bits);

        // 3. Exact zero-framing byte count and analytic draw counts.
        let eb = ext_bytes::<E>();
        let mut expected_proof_bytes = (1usize << plan.z) * eb;
        for (i, step) in plan.steps.iter().enumerate() {
            if i > 0 {
                expected_proof_bytes += 32 + eb * step.h;
            }
            expected_proof_bytes += step.b * (2 + step.h + 2 * step.c) * eb;
            let leaf_elem_bytes = if i == 0 { BASE_BYTES } else { eb };
            expected_proof_bytes += v1.unique_leaves_per_block[i] * step.width() * leaf_elem_bytes;
            expected_proof_bytes += v1.siblings_per_block[i] * 32;
        }
        assert_eq!(proof_bytes.len(), expected_proof_bytes);

        let analytic = plan.analytic_summary().unwrap();
        assert_eq!(v1.total_compressed_draws, analytic.computed_field_draws[1]);
        assert_eq!(cm_bytes.len(), analytic.expected_commit_bytes);
    }
}

#[test]
fn matches_naive_k2_and_k3_across_backends() {
    verify_field_parameters().expect("Goldilocks prime and extension fields valid");

    let all_k2_combos = [
        [BlockKind::D, BlockKind::D, BlockKind::D],
        [BlockKind::D, BlockKind::D, BlockKind::S],
        [BlockKind::D, BlockKind::S, BlockKind::D],
        [BlockKind::D, BlockKind::S, BlockKind::S],
        [BlockKind::S, BlockKind::D, BlockKind::D],
        [BlockKind::S, BlockKind::D, BlockKind::S],
        [BlockKind::S, BlockKind::S, BlockKind::D],
        [BlockKind::S, BlockKind::S, BlockKind::S],
    ];
    run_matches_naive::<Sha3Backend, K2>(106, 106, [1, 2, 3], &all_k2_combos, 0x185_2026);
    run_matches_naive::<Blake3Backend, K2>(106, 106, [1, 2, 3], &all_k2_combos, 0x185_2027);

    let k3_combos = [
        [BlockKind::D, BlockKind::S, BlockKind::S],
        [BlockKind::D, BlockKind::D, BlockKind::S],
        [BlockKind::S, BlockKind::D, BlockKind::D],
        [BlockKind::D, BlockKind::S, BlockKind::D],
    ];
    run_matches_naive::<Blake3Backend, K3>(101, 106, [1, 4, 6], &k3_combos, 0x33_2026);
    run_matches_naive::<Sha3Backend, K3>(101, 106, [1, 4, 6], &k3_combos, 0x33_2027);

    // Extension degree mismatch between plan and field must be rejected cleanly.
    let plan_k2 = synthetic_plan(2, 102, 104, [1, 4, 6], k3_combos[0]);
    let plan_k3 = synthetic_plan(3, 101, 106, [1, 4, 6], k3_combos[0]);
    let msg = vec![F::ONE; 1 << 8];
    assert!(commit_ext::<Blake3Backend, K2>(&plan_k3, msg.clone()).is_err());
    assert!(commit_ext::<Blake3Backend, K3>(&plan_k2, msg).is_err());
}

#[test]
fn tamper_and_parse_rejection() {
    let plan = synthetic_plan(
        2,
        106,
        106,
        [1, 2, 3],
        [BlockKind::D, BlockKind::S, BlockKind::D],
    );
    let mut rng = SplitMix64(0xdead_beef);
    let msg: Vec<F> = (0..(1usize << plan.d)).map(|_| rng.next_f()).collect();
    let z: Vec<K> = (0..plan.d).map(|_| rng.next_ext::<K>()).collect();
    let y = mle_f(&msg, &z);

    let (cm, st, _) = commit::<Sha3Backend>(&plan, msg).unwrap();
    let cm_bytes = cm.to_bytes();
    let (proof, proof_bytes, _) = open::<Sha3Backend>(&cm, &st, &z, y).unwrap();

    verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &proof_bytes).unwrap();

    // Wrong evaluation, tampered root, and non-canonical commitment limb.
    assert!(verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y + K::ONE, &proof_bytes).is_err());

    let mut bad_cm = cm_bytes.clone();
    bad_cm[0] ^= 0x01;
    assert!(verify_bytes::<Sha3Backend>(&plan, &bad_cm, &z, y, &proof_bytes).is_err());

    let mut noncanon_cm = cm_bytes.clone();
    noncanon_cm[32..40].copy_from_slice(&GOLDILOCKS_P.to_le_bytes());
    assert!(matches!(
        verify_bytes::<Sha3Backend>(&plan, &noncanon_cm, &z, y, &proof_bytes),
        Err(PcsError::Field(_))
    ));

    // Tampered terminal_g and non-canonical terminal_g limb.
    let mut bad_term = proof.clone();
    bad_term.terminal_g[0] += K::ONE;
    assert!(verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_term.to_bytes()).is_err());

    let mut noncanon_term = proof_bytes.clone();
    let term_offset: usize = plan
        .steps
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let kb = ext_bytes::<K>();
            usize::from(i > 0) * (32 + kb * s.h) + s.b * (2 + s.h + 2 * s.c) * kb
        })
        .sum();
    noncanon_term[term_offset..term_offset + 8].copy_from_slice(&GOLDILOCKS_P.to_le_bytes());
    assert!(matches!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &noncanon_term),
        Err(PcsError::Field(_))
    ));

    // Tampered slope, trailing/truncated proof, tampered Merkle sibling, tampered sumcheck.
    let mut bad_slope = proof.clone();
    bad_slope.blocks[2].folds[1].slopes[0] += K::ONE;
    assert!(verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_slope.to_bytes()).is_err());

    let mut long_proof = proof_bytes.clone();
    long_proof.push(0);
    assert!(matches!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &long_proof),
        Err(PcsError::ProofParseError(_))
    ));
    assert!(matches!(
        verify_bytes::<Sha3Backend>(
            &plan,
            &cm_bytes,
            &z,
            y,
            &proof_bytes[..proof_bytes.len() - 1]
        ),
        Err(PcsError::ProofParseError(_))
    ));

    let mut bad_sib = proof_bytes.clone();
    *bad_sib.last_mut().unwrap() ^= 0x80;
    assert!(matches!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_sib),
        Err(PcsError::MerkleVerificationFailed { .. })
    ));

    let mut bad_sc = proof_bytes.clone();
    bad_sc[0] ^= 0x01;
    assert!(verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_sc).is_err());
}

#[test]
fn protocol_config_end_to_end_derived_schedules() {
    let cases = [
        (
            18usize,
            1usize,
            DecodingRegime::Sift,
            RateSchedule::STEPPING,
        ),
        (18, 2, DecodingRegime::Johnson, RateSchedule::STEPPING),
        (20, 2, DecodingRegime::Sift, RateSchedule::mem_mib(256)),
    ];

    for (idx, &(d, rate, regime, schedule)) in cases.iter().enumerate() {
        let config = ProtocolConfig::<Blake3Backend, K2>::derive(Params {
            security_bits: 100,
            num_variables: d,
            rate,
            regime,
            schedule,
            weights: [0, 0],
        })
        .expect("schedule must derive");
        let summary = config.plan().analytic_summary().unwrap();

        let mut rng = SplitMix64(0x20_2026 + idx as u64);
        let msg: Vec<F> = (0..config.vector_size()).map(|_| rng.next_f()).collect();
        let z: Vec<K2> = (0..d).map(|_| rng.next_ext::<K2>()).collect();
        let y = mle_f(&msg, &z);

        let (cm, st, cm_m) = config.commit_with_metrics(msg).unwrap();
        let cm_bytes = cm.to_bytes();
        assert_eq!(cm_bytes.len(), summary.expected_commit_bytes);

        let (proof, proof_bytes, open_m) = config.open_with_metrics(&cm, &st, &z, y).unwrap();
        assert_eq!(proof.terminal_g.len(), 1usize << config.plan().z);

        let v1 = config.verify(&cm_bytes, &z, y, &proof_bytes).unwrap();
        assert_eq!(v1.final_link_hex, open_m.final_link_hex);
        assert_eq!(
            v1.fs_requests,
            cm_m.commit_fs_requests + open_m.open_fs_requests
        );

        let measured_kib = (cm_bytes.len() + proof_bytes.len()) as f64 / 1024.0;
        let rel_diff =
            (measured_kib - summary.expected_total_kib).abs() / summary.expected_total_kib;
        assert!(rel_diff < 0.05);
    }

    // Derived K3 + SHA3 end-to-end check.
    let cfg_k3 = ProtocolConfig::<Sha3Backend, K3>::derive(Params::new(16, 1)).unwrap();
    let mut rng = SplitMix64(0x0033_0016);
    let msg: Vec<F> = (0..cfg_k3.vector_size()).map(|_| rng.next_f()).collect();
    let z: Vec<K3> = (0..16).map(|_| rng.next_ext::<K3>()).collect();
    let y = mle_f(&msg, &z);
    let (cm, st) = cfg_k3.commit(msg).unwrap();
    let (_, proof_bytes) = cfg_k3.open(&cm, &st, &z, y).unwrap();
    cfg_k3.verify(&cm.to_bytes(), &z, y, &proof_bytes).unwrap();
}

fn synthetic_auth_standard_plan() -> Plan {
    let steps = vec![
        PlanStep {
            d: 10,
            r: 1,
            b: 3,
            agreement: 192,
            t: 14,
            kind: BlockKind::D,
            h: 3,
            c: 2,
            l_bits: 16,
            mca_exceptions: 0,
            order: 54,
            groups: 2,
            loss: 3,
            physical_b: 3,
            trees: 1,
            subtrees: false,
            log2_c: 115,
            collinearity_t: 100,
            fresh_groups: vec![3, 2, 1],
        },
        PlanStep {
            d: 7,
            r: 3,
            b: 2,
            agreement: 128,
            t: 10,
            kind: BlockKind::D,
            h: 2,
            c: 2,
            l_bits: 14,
            mca_exceptions: 0,
            order: 36,
            groups: 2,
            loss: 2,
            physical_b: 2,
            trees: 1,
            subtrees: false,
            log2_c: 114,
            collinearity_t: 100,
            fresh_groups: vec![2, 1],
        },
        PlanStep {
            d: 5,
            r: 5,
            b: 2,
            agreement: 64,
            t: 7,
            kind: BlockKind::S,
            h: 2,
            c: 0,
            l_bits: 12,
            mca_exceptions: 0,
            order: 16,
            groups: 2,
            loss: 3,
            physical_b: 2,
            trees: 1,
            subtrees: false,
            log2_c: 114,
            collinearity_t: 100,
            fresh_groups: Vec::new(),
        },
    ];
    let plan = Plan {
        mode: "RBRKS".to_string(),
        d: 10,
        r: 1,
        allow_large_lists: true,
        weights: [0, 0],
        shrink: 0,
        z: 3,
        tail: 0,
        ext: 2,
        target: 100,
        g: 100,
        policy: Some("mem:128g".to_string()),
        expected_bytes: None,
        cost: [0.0; 3],
        steps,
        field_draws: [0, 0],
        security: 100.0,
        variant_name: Some("Sift*".to_string()),
        authenticated_shift_fs: true,
        canopy: None,
    };
    plan.validate().expect("auth standard plan valid");
    plan
}

fn synthetic_canopy_3block_plan(block1_fresh: bool) -> Plan {
    let steps = vec![
        PlanStep {
            d: 10,
            r: 1,
            b: 3,
            agreement: 192,
            t: 50,
            kind: BlockKind::D,
            h: 3,
            c: 2,
            l_bits: 16,
            mca_exceptions: 0,
            order: 56,
            groups: 2,
            loss: 4,
            physical_b: 3,
            trees: 1,
            subtrees: true,
            log2_c: 122,
            collinearity_t: 100,
            fresh_groups: vec![3, 2, 1],
        },
        PlanStep {
            d: 8,
            r: 3,
            b: 3,
            agreement: 128,
            t: 9,
            kind: if block1_fresh {
                BlockKind::D
            } else {
                BlockKind::S
            },
            h: 3,
            c: if block1_fresh { 2 } else { 0 },
            l_bits: 14,
            mca_exceptions: 0,
            order: 16,
            groups: 2,
            loss: 3,
            physical_b: 2,
            trees: 2,
            subtrees: false,
            log2_c: 114,
            collinearity_t: 100,
            fresh_groups: if block1_fresh {
                vec![2, 2, 1]
            } else {
                Vec::new()
            },
        },
        PlanStep {
            d: 5,
            r: 5,
            b: 2,
            agreement: 64,
            t: 7,
            kind: BlockKind::S,
            h: 2,
            c: 0,
            l_bits: 12,
            mca_exceptions: 0,
            order: 10,
            groups: 2,
            loss: 3,
            physical_b: 2,
            trees: 1,
            subtrees: false,
            log2_c: 114,
            collinearity_t: 100,
            fresh_groups: Vec::new(),
        },
    ];
    let plan = Plan {
        mode: "RBRKS".to_string(),
        d: 10,
        r: 1,
        allow_large_lists: true,
        weights: [0, 0],
        shrink: 0,
        z: 3,
        tail: 0,
        ext: 2,
        target: 100,
        g: 100,
        policy: Some("mem:128g".to_string()),
        expected_bytes: None,
        cost: [0.0; 3],
        steps,
        field_draws: [0, 0],
        security: 100.0,
        variant_name: Some("Sift* with Canopy".to_string()),
        authenticated_shift_fs: true,
        canopy: Some(CanopyPlan {
            h_z: 3,
            z_groups: 2,
            subtree_height: 3,
            limbs_per_digest: 4,
        }),
    };
    plan.validate().expect("canopy 3-block plan valid");
    plan
}

fn synthetic_canopy_2block_plan(block1_fresh: bool) -> Plan {
    let steps = vec![
        PlanStep {
            d: 8,
            r: 1,
            b: 3,
            agreement: 44,
            t: 24,
            kind: BlockKind::D,
            h: 2,
            c: 2,
            l_bits: 12,
            mca_exceptions: 0,
            order: 36,
            groups: 2,
            loss: 2,
            physical_b: 3,
            trees: 1,
            subtrees: true,
            log2_c: 115,
            collinearity_t: 50,
            fresh_groups: vec![2, 2, 1],
        },
        PlanStep {
            d: 6,
            r: 3,
            b: 3,
            agreement: 28,
            t: 8,
            kind: if block1_fresh {
                BlockKind::D
            } else {
                BlockKind::S
            },
            h: 2,
            c: if block1_fresh { 2 } else { 0 },
            l_bits: 12,
            mca_exceptions: 0,
            order: 10,
            groups: 2,
            loss: 2,
            physical_b: 2,
            trees: 2,
            subtrees: false,
            log2_c: 114,
            collinearity_t: 50,
            fresh_groups: if block1_fresh {
                vec![2, 1, 1]
            } else {
                Vec::new()
            },
        },
    ];
    let plan = Plan {
        mode: "RBRKS".to_string(),
        d: 8,
        r: 1,
        allow_large_lists: true,
        weights: [0, 0],
        shrink: 0,
        z: 3,
        tail: 0,
        ext: 2,
        target: 100,
        g: 100,
        policy: Some("mem:128g".to_string()),
        expected_bytes: None,
        cost: [0.0; 3],
        steps,
        field_draws: [0, 0],
        security: 100.0,
        variant_name: Some("Sift* with Canopy".to_string()),
        authenticated_shift_fs: true,
        canopy: Some(CanopyPlan {
            h_z: 2,
            z_groups: 2,
            subtree_height: 3,
            limbs_per_digest: 4,
        }),
    };
    plan.validate().expect("canopy 2-block plan valid");
    plan
}

fn verify_v4_plan_against_naive<H: HashBackend>(plan: &Plan, seed: u64, expect_b0_dups: bool) {
    let mut rng = SplitMix64(seed);
    let msg: Vec<F> = (0..(1usize << plan.d)).map(|_| rng.next_f()).collect();
    let z: Vec<K2> = (0..plan.d).map(|_| rng.next_ext::<K2>()).collect();
    let y = mle_f(&msg, &z);

    let (cm, st, cm_m) = commit_ext::<H, K2>(plan, msg.clone()).expect("commit must pass");
    let cm_bytes = cm.to_bytes();
    assert_eq!(cm_bytes.len(), Commitment::<K2>::expected_bytes_ext(plan));

    let (proof, proof_bytes, open_m) = open_ext::<H, K2>(&cm, &st, &z, y).expect("open must pass");
    assert!(proof.authenticated_shift_fs);
    assert_eq!(proof.terminal_g.len(), 1usize << plan.z);

    let naive_ts = check_matches_naive_ext::<H, K2>(plan, &msg, &z, y, &cm, &proof);
    let v1 = verify_bytes_ext::<H, K2>(plan, &cm_bytes, &z, y, &proof_bytes)
        .expect("single-threaded verify must pass");

    // Exact transcript synchronization across prover, verifier, and naive oracle.
    assert_eq!(v1.final_link_hex, open_m.final_link_hex);
    assert_eq!(v1.final_round_index, open_m.final_round_index);
    assert_eq!(v1.final_round_index, naive_ts.round_index);
    assert_eq!(
        v1.fs_requests,
        cm_m.commit_fs_requests + open_m.open_fs_requests
    );
    assert_eq!(v1.fs_requests, naive_ts.fs_requests);
    assert_eq!(v1.total_compressed_draws, open_m.total_compressed_draws);
    assert_eq!(v1.total_compressed_draws, naive_ts.field_draws_compressed);
    assert_eq!(v1.total_shift_bits, open_m.total_shift_bits);
    assert_eq!(v1.total_shift_bits, naive_ts.shift_index_bits);

    if expect_b0_dups {
        assert!(
            v1.unique_leaves_per_block[0] < plan.steps[0].t,
            "expected duplicate block-0 query indices to exercise repeated subtree-limb batching"
        );
    }

    // Exact zero-framing wire length check.
    let eb = ext_bytes::<K2>();
    let mut expected_proof_bytes = (1usize << plan.z) * eb;
    for (i, step) in plan.steps.iter().enumerate() {
        if i > 0 {
            expected_proof_bytes += 32 + eb * step.h;
        }
        expected_proof_bytes += step.b * (2 + step.h + 2 * step.c) * eb;
        let leaf_elem_bytes = if i == 0 { BASE_BYTES } else { eb };
        expected_proof_bytes += v1.unique_leaves_per_block[i]
            * step.num_trees()
            * step.physical_width()
            * leaf_elem_bytes;
        expected_proof_bytes += v1.siblings_per_block[i] * 32;
    }
    assert_eq!(proof_bytes.len(), expected_proof_bytes);

    // Analytic draw & commitment byte alignment + measured verifier hash completeness.
    let analytic = plan.analytic_summary().expect("analytic_summary");
    assert_eq!(v1.total_compressed_draws, analytic.computed_field_draws[1]);
    assert_eq!(cm_bytes.len(), analytic.expected_commit_bytes);
    assert_eq!(
        v1.total_verifier_hashes,
        v1.merkle_total_nodes + v1.fs_hash_calls
    );
    let expected_leaf_hashes: u64 = plan
        .steps
        .iter()
        .enumerate()
        .map(|(i, s)| (v1.unique_leaves_per_block[i] * s.num_trees()) as u64)
        .sum();
    assert_eq!(v1.merkle_leaf_hashes, expected_leaf_hashes);
}

#[test]
fn matches_naive_authenticated_shift_and_canopy() {
    verify_field_parameters().expect("field parameters valid");

    let std_plan = synthetic_auth_standard_plan();
    verify_v4_plan_against_naive::<Blake3Backend>(&std_plan, 0x4101, false);
    verify_v4_plan_against_naive::<Sha3Backend>(&std_plan, 0x4102, false);

    let canopy_s = synthetic_canopy_3block_plan(false);
    verify_v4_plan_against_naive::<Blake3Backend>(&canopy_s, 0x4201, true);
    verify_v4_plan_against_naive::<Sha3Backend>(&canopy_s, 0x4202, true);

    let canopy_d = synthetic_canopy_3block_plan(true);
    verify_v4_plan_against_naive::<Blake3Backend>(&canopy_d, 0x4301, true);
    verify_v4_plan_against_naive::<Sha3Backend>(&canopy_d, 0x4302, true);

    let canopy_2b_s = synthetic_canopy_2block_plan(false);
    verify_v4_plan_against_naive::<Blake3Backend>(&canopy_2b_s, 0x4401, true);

    let canopy_2b_d = synthetic_canopy_2block_plan(true);
    verify_v4_plan_against_naive::<Sha3Backend>(&canopy_2b_d, 0x4402, true);
}

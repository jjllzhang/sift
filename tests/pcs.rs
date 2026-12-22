//! End-to-end PCS correctness, naive-oracle agreement, and tamper-rejection tests.

mod common {
    pub mod naive;
}

use common::naive::check_matches_naive_ext;
use sift::algebra::field::{
    CUBIC_EXT_DEGREE, ExtField, F, GOLDILOCKS_P, K, K2, K3, verify_field_parameters,
};
use sift::algebra::poly::mle_f;
use sift::hash::{Blake3Backend, HashBackend, Sha3Backend};
use sift::sift::{commit, commit_ext, open, open_ext, verify_bytes, verify_bytes_ext};
use sift::{
    BlockKind, Commitment, DecodingRegime, Params, PcsError, Plan, PlanStep, ProtocolConfig,
    RateSchedule,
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
                return F::new_canonical(v).unwrap();
            }
        }
    }

    fn next_ext<E: ExtField>(&mut self) -> E {
        let mut limbs = [F::ZERO; CUBIC_EXT_DEGREE];
        for limb in &mut limbs[..E::DEGREE] {
            *limb = self.next_f();
        }
        E::from_base_limbs(&limbs[..E::DEGREE])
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
    };
    plan.validate().expect("synthetic plan must be valid");
    plan
}

fn run_matches_naive<H: HashBackend, E: ExtField>(
    target: u32,
    g: u32,
    rates: [usize; 3],
    combos: &[[BlockKind; 3]],
    seed: u64,
) {
    let mut rng = SplitMix64(seed);
    for &modes in combos {
        let plan = synthetic_plan(E::DEGREE, target, g, rates, modes);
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

        // 2. Verify serialized bytes in sequential and parallel modes.
        let v1 = verify_bytes_ext::<H, E>(&plan, &cm_bytes, &z, y, &proof_bytes, false).unwrap();
        let v2 = verify_bytes_ext::<H, E>(&plan, &cm_bytes, &z, y, &proof_bytes, true).unwrap();

        assert_eq!(v1.final_link_hex, open_m.final_link_hex);
        assert_eq!(v1.final_round_index, open_m.final_round_index);
        assert_eq!(v1.final_link_hex, v2.final_link_hex);
        assert_eq!(
            v1.fs_requests,
            cm_m.commit_fs_requests + open_m.open_fs_requests
        );
        assert_eq!(v1.total_compressed_draws, open_m.total_compressed_draws);
        assert_eq!(v1.total_shift_bits, open_m.total_shift_bits);
        assert_eq!(v1.merkle_total_nodes, v2.merkle_total_nodes);
        assert_eq!(v1.merkle_total_perms, v2.merkle_total_perms);

        // 3. Exact zero-framing byte count and analytic draw counts.
        let mut expected_proof_bytes = (1usize << plan.z) * E::BYTES;
        for (i, step) in plan.steps.iter().enumerate() {
            if i > 0 {
                expected_proof_bytes += 32 + E::BYTES * step.h;
            }
            expected_proof_bytes += step.b * (2 + step.h + 2 * step.c) * E::BYTES;
            let leaf_elem_bytes = if i == 0 { F::BYTES } else { E::BYTES };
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

    verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &proof_bytes, false).unwrap();

    // Wrong evaluation, tampered root, and non-canonical commitment limb.
    assert!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y + K::ONE, &proof_bytes, false).is_err()
    );

    let mut bad_cm = cm_bytes.clone();
    bad_cm[0] ^= 0x01;
    assert!(verify_bytes::<Sha3Backend>(&plan, &bad_cm, &z, y, &proof_bytes, false).is_err());

    let mut noncanon_cm = cm_bytes.clone();
    noncanon_cm[32..40].copy_from_slice(&GOLDILOCKS_P.to_le_bytes());
    assert!(matches!(
        verify_bytes::<Sha3Backend>(&plan, &noncanon_cm, &z, y, &proof_bytes, false),
        Err(PcsError::Field(_))
    ));

    // Tampered terminal_g and non-canonical terminal_g limb.
    let mut bad_term = proof.clone();
    bad_term.terminal_g[0] += K::ONE;
    assert!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_term.to_bytes(), false).is_err()
    );

    let mut noncanon_term = proof_bytes.clone();
    let term_offset: usize = plan
        .steps
        .iter()
        .enumerate()
        .map(|(i, s)| {
            usize::from(i > 0) * (32 + K::BYTES * s.h) + s.b * (2 + s.h + 2 * s.c) * K::BYTES
        })
        .sum();
    noncanon_term[term_offset..term_offset + 8].copy_from_slice(&GOLDILOCKS_P.to_le_bytes());
    assert!(matches!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &noncanon_term, false),
        Err(PcsError::Field(_))
    ));

    // Tampered slope, trailing/truncated proof, tampered Merkle sibling, tampered sumcheck.
    let mut bad_slope = proof.clone();
    bad_slope.blocks[2].folds[1].slopes[0] += K::ONE;
    assert!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_slope.to_bytes(), false).is_err()
    );

    let mut long_proof = proof_bytes.clone();
    long_proof.push(0);
    assert!(matches!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &long_proof, false),
        Err(PcsError::ProofParseError(_))
    ));
    assert!(matches!(
        verify_bytes::<Sha3Backend>(
            &plan,
            &cm_bytes,
            &z,
            y,
            &proof_bytes[..proof_bytes.len() - 1],
            false
        ),
        Err(PcsError::ProofParseError(_))
    ));

    let mut bad_sib = proof_bytes.clone();
    *bad_sib.last_mut().unwrap() ^= 0x80;
    assert!(matches!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_sib, false),
        Err(PcsError::MerkleVerificationFailed { .. })
    ));

    let mut bad_sc = proof_bytes.clone();
    bad_sc[0] ^= 0x01;
    assert!(verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_sc, false).is_err());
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
        let v_par = config
            .verify_with_parallel(&cm_bytes, &z, y, &proof_bytes, true)
            .unwrap();
        assert_eq!(v1.final_link_hex, open_m.final_link_hex);
        assert_eq!(v1.final_link_hex, v_par.final_link_hex);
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

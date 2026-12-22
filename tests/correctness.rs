use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use sift_code::field::{F, GOLDILOCKS_P, K, verify_field_parameters};
use sift_code::hash::{Blake3Backend, HashBackend, Sha3Backend};
use sift_code::naive::check_matches_naive;
use sift_code::pcs::{Commitment, PcsError, commit, open, verify_bytes};
use sift_code::plan::{
    BlockKind, CORE_CONFIGS, OPTIONAL_CONFIGS, Plan, PlanStep, find_config_spec, load_all_plans,
    select_plan,
};
use sift_code::poly::mle_f;
use std::path::PathBuf;

fn plans_json_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("repro/data/plans.json")
}

fn rand_f(rng: &mut ChaCha20Rng) -> F {
    loop {
        let v = rng.next_u64();
        if v < GOLDILOCKS_P {
            return F::new_canonical(v).unwrap();
        }
    }
}

fn rand_k(rng: &mut ChaCha20Rng) -> K {
    K::new(rand_f(rng), rand_f(rng))
}

fn synthetic_plan(modes: [BlockKind; 3]) -> Plan {
    // Small d=8, 3 blocks of b=2, rates 1/2, 1/4, 1/8, z=2 — mirrors repro/data/test185.py.
    // Pure interactive RBRKS (Q = p^2), no MCA tail, direct terminal verification (tail = 0).
    let mut steps = Vec::new();
    for (i, kind) in modes.into_iter().enumerate() {
        let d = 8 - 2 * i;
        let b = 2;
        let r = i + 1;
        let n = 1u64 << (d + r - b);
        let k = 1u64 << (d - b);
        let a = ((n + k) / 2).max(k);
        let (h, c) = match kind {
            BlockKind::D => (3, 4),
            BlockKind::S => (3, 0),
        };
        steps.push(PlanStep {
            d,
            r,
            b,
            agreement: a,
            t: 7,
            kind,
            h,
            c,
            l_bits: 12,
            mca_exceptions: 0,
            order: 0,
            groups: 2,
        });
    }
    let plan = Plan {
        mode: "RBRKS".to_string(),
        d: 8,
        r: 1,
        allow_large_lists: true,
        weights: [0, 0],
        shrink: 1,
        z: 2,
        tail: 0,
        cost: [0.0, 0.0, 0.0],
        steps,
        field_draws: [0, 0],
        security: 100.0,
    };
    plan.validate().expect("synthetic plan must be valid");
    plan
}

fn run_matches_naive_for_backend<H: HashBackend>() {
    let mode_combos: [[BlockKind; 3]; 8] = [
        [BlockKind::D, BlockKind::D, BlockKind::D],
        [BlockKind::D, BlockKind::D, BlockKind::S],
        [BlockKind::D, BlockKind::S, BlockKind::D],
        [BlockKind::D, BlockKind::S, BlockKind::S],
        [BlockKind::S, BlockKind::D, BlockKind::D],
        [BlockKind::S, BlockKind::D, BlockKind::S],
        [BlockKind::S, BlockKind::S, BlockKind::D],
        [BlockKind::S, BlockKind::S, BlockKind::S],
    ];

    let mut rng = ChaCha20Rng::seed_from_u64(0x185_2026);
    for modes in mode_combos {
        let plan = synthetic_plan(modes);
        let msg: Vec<F> = (0..(1usize << plan.d)).map(|_| rand_f(&mut rng)).collect();
        let z: Vec<K> = (0..plan.d).map(|_| rand_k(&mut rng)).collect();
        let y = mle_f(&msg, &z);

        let (cm, st, cm_metrics) = commit::<H>(&plan, msg.clone()).expect("commit must pass");
        let cm_bytes = cm.to_bytes();
        assert_eq!(cm_bytes.len(), Commitment::expected_bytes(&plan));

        let (proof, proof_bytes, open_metrics) =
            open::<H>(&cm, &st, &z, y).expect("open must pass");

        // Explicit terminal vector length == 2^{z_f}; zero terminal sumcheck bytes.
        assert_eq!(proof.terminal_g.len(), 1usize << plan.z);

        // 1. Compare every step against independent naive O(N^2) reference + Lagrange recovery
        //    + direct terminal MLE/Horner/deferred checks.
        check_matches_naive::<H>(&plan, &msg, &z, y, &cm, &proof);

        // 2. Verify serialized proof bytes in both 1T and parallel modes.
        let v1 = verify_bytes::<H>(&plan, &cm_bytes, &z, y, &proof_bytes, false)
            .expect("1T verify must pass");
        let v2 = verify_bytes::<H>(&plan, &cm_bytes, &z, y, &proof_bytes, true)
            .expect("parallel verify must pass");

        // 3. Check exact transcript synchronization and counters (no terminal batch/sumcheck draws).
        assert_eq!(v1.final_link_hex, open_metrics.final_link_hex);
        assert_eq!(v1.final_round_index, open_metrics.final_round_index);
        assert_eq!(v1.final_link_hex, v2.final_link_hex);
        assert_eq!(
            v1.fs_requests,
            cm_metrics.commit_fs_requests + open_metrics.open_fs_requests
        );
        assert_eq!(
            v1.total_compressed_draws,
            open_metrics.total_compressed_draws
        );
        assert_eq!(v1.total_shift_bits, open_metrics.total_shift_bits);
        assert_eq!(v1.merkle_total_nodes, v2.merkle_total_nodes);
        assert_eq!(v1.merkle_total_perms, v2.merkle_total_perms);

        // 4. Verify exact byte count matches direct-terminal layout (no terminal sumcheck bytes).
        let mut expected_proof_bytes = 0usize;
        for (i, step) in plan.steps.iter().enumerate() {
            if i > 0 {
                expected_proof_bytes += 32 + K::BYTES * step.h;
            }
            let per_fold_elems = 2 + step.h + 2 * step.c;
            expected_proof_bytes += step.b * per_fold_elems * K::BYTES;
            let leaf_elem_bytes = if i == 0 { F::BYTES } else { K::BYTES };
            expected_proof_bytes += v1.unique_leaves_per_block[i] * step.width() * leaf_elem_bytes;
            expected_proof_bytes += v1.siblings_per_block[i] * 32;
        }
        expected_proof_bytes += (1usize << plan.z) * K::BYTES;
        assert_eq!(
            proof_bytes.len(),
            expected_proof_bytes,
            "proof byte length must match zero-framing direct terminal layout"
        );

        // 5. Check analytic computed field draws match actual compressed draws.
        let analytic = plan.analytic_summary().expect("analytic summary");
        assert_eq!(v1.total_compressed_draws, analytic.computed_field_draws[1]);
    }
}

#[test]
fn matches_naive_sha3_and_blake3() {
    verify_field_parameters().expect("Goldilocks prime and quadratic extension valid");
    run_matches_naive_for_backend::<Sha3Backend>();
    run_matches_naive_for_backend::<Blake3Backend>();
}

#[test]
fn tamper_and_parse_rejection() {
    let plan = synthetic_plan([BlockKind::D, BlockKind::S, BlockKind::D]);
    let mut rng = ChaCha20Rng::seed_from_u64(0xdead_beef);
    let msg: Vec<F> = (0..(1usize << plan.d)).map(|_| rand_f(&mut rng)).collect();
    let z: Vec<K> = (0..plan.d).map(|_| rand_k(&mut rng)).collect();
    let y = mle_f(&msg, &z);

    let (cm, st, _) = commit::<Sha3Backend>(&plan, msg).unwrap();
    let cm_bytes = cm.to_bytes();
    let (proof, proof_bytes, _) = open::<Sha3Backend>(&cm, &st, &z, y).unwrap();

    // Baseline passes.
    verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &proof_bytes, false).unwrap();

    // Wrong evaluation y -> reject.
    assert!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y + K::ONE, &proof_bytes, false).is_err()
    );

    // Tampered root in cm -> reject.
    let mut bad_cm = cm_bytes.clone();
    bad_cm[0] ^= 0x01;
    assert!(verify_bytes::<Sha3Backend>(&plan, &bad_cm, &z, y, &proof_bytes, false).is_err());

    // Non-canonical F element >= p inside cm -> Field error.
    let mut noncanon_cm = cm_bytes.clone();
    noncanon_cm[32..40].copy_from_slice(&GOLDILOCKS_P.to_le_bytes());
    assert!(matches!(
        verify_bytes::<Sha3Backend>(&plan, &noncanon_cm, &z, y, &proof_bytes, false),
        Err(PcsError::Field(_))
    ));

    // Tampered terminal_g -> must fail direct terminal verification / transcript check.
    let mut bad_term = proof.clone();
    bad_term.terminal_g[0] += K::ONE;
    assert!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_term.to_bytes(), false).is_err()
    );

    // Non-canonical F element inside terminal_g in serialized proof -> Field error.
    let mut noncanon_term = proof_bytes.clone();
    let mut term_offset = 0usize;
    for (i, step) in plan.steps.iter().enumerate() {
        if i > 0 {
            term_offset += 32 + K::BYTES * step.h;
        }
        term_offset += step.b * (2 + step.h + 2 * step.c) * K::BYTES;
    }
    noncanon_term[term_offset..term_offset + 8].copy_from_slice(&GOLDILOCKS_P.to_le_bytes());
    assert!(matches!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &noncanon_term, false),
        Err(PcsError::Field(_))
    ));

    // Tampered persistent slope in final block -> reject.
    let mut bad_slope = proof.clone();
    bad_slope.blocks[2].folds[1].slopes[0] += K::ONE;
    assert!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_slope.to_bytes(), false).is_err()
    );

    // Trailing byte appended to proof -> ProofParseError.
    let mut long_proof = proof_bytes.clone();
    long_proof.push(0);
    assert!(matches!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &long_proof, false),
        Err(PcsError::ProofParseError(_))
    ));

    // Truncated proof -> ProofParseError.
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

    // Flip a bit in Merkle sibling tail -> MerkleVerificationFailed.
    let mut bad_sib = proof_bytes.clone();
    let last = bad_sib.len() - 1;
    bad_sib[last] ^= 0x80;
    assert!(matches!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_sib, false),
        Err(PcsError::MerkleVerificationFailed { .. })
    ));

    // Flip a bit in a prover sumcheck message at start of proof -> reject.
    let mut bad_sc = proof_bytes.clone();
    bad_sc[0] ^= 0x01;
    assert!(verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_sc, false).is_err());
}

#[test]
fn rejects_terminal_sumcheck_and_mca_tail_plans() {
    let mut tail_plan = synthetic_plan([BlockKind::D, BlockKind::S, BlockKind::S]);
    tail_plan.tail = 1;
    assert!(tail_plan.validate().is_err());

    let mut rom_plan = synthetic_plan([BlockKind::D, BlockKind::S, BlockKind::S]);
    rom_plan.mode = "ROM".to_string();
    assert!(rom_plan.validate().is_err());

    let mut e_plan = synthetic_plan([BlockKind::D, BlockKind::S, BlockKind::S]);
    e_plan.steps[0].mca_exceptions = 1;
    assert!(e_plan.validate().is_err());

    // Deserializing an MCA tail ("J") step must fail.
    let j_json = r#"{"d":8,"r":1,"b":2,"A":24,"t":7,"kind":"J","h":1,"c":0,"Lbits":12,"E":0,"order":0,"groups":1}"#;
    assert!(serde_json::from_str::<PlanStep>(j_json).is_err());
}

#[test]
fn plans_json_all_240_exact_verification_and_all_configs() {
    let plans = load_all_plans(plans_json_path()).expect("load repro/data/plans.json");
    assert_eq!(
        plans.len(),
        240,
        "repro/data/plans.json must contain 240 feasible F_p2 RBRKS plans (m in {{18,20,22,24,26,28}}, R0 in {{1/2,1/4,1/8,1/16}})"
    );

    for (idx, p) in plans.iter().enumerate() {
        assert_eq!(p.mode, "RBRKS", "plan {idx}: expected RBRKS mode");
        assert_eq!(
            p.tail, 0,
            "plan {idx}: must use direct terminal mode (tail == 0)"
        );
        assert!(
            p.security >= 100.0,
            "plan {idx}: summed local error security {:.4} < 100 bits",
            p.security
        );
        p.validate()
            .unwrap_or_else(|e| panic!("plan {idx} failed validate: {e}"));
        let summary = p
            .analytic_summary()
            .unwrap_or_else(|e| panic!("plan {idx} failed analytic_summary: {e}"));
        assert!(
            (summary.expected_total_bytes - p.cost[0]).abs() < 1e-5,
            "plan {idx}: expected bytes mismatch {} vs {}",
            summary.expected_total_bytes,
            p.cost[0]
        );
        assert!(
            (summary.expected_tree_nodes - p.cost[1]).abs() < 1e-5,
            "plan {idx}: expected tree nodes mismatch {} vs {}",
            summary.expected_tree_nodes,
            p.cost[1]
        );
        assert_eq!(
            summary.expected_mult as f64, p.cost[2],
            "plan {idx}: mult proxy mismatch"
        );
        assert_eq!(
            summary.computed_field_draws, p.field_draws,
            "plan {idx}: field_draws mismatch {:?} vs {:?}",
            summary.computed_field_draws, p.field_draws
        );
    }

    // Verify all 41 core + 39 optional configurations match exact analytic KiB and table footprints,
    // covering 100% of weights=[0,0] plans in repro/data/plans.json.
    let w0_count = plans.iter().filter(|p| p.weights == [0, 0]).count();
    assert_eq!(
        CORE_CONFIGS.len() + OPTIONAL_CONFIGS.len(),
        w0_count,
        "CORE_CONFIGS + OPTIONAL_CONFIGS must cover every weights=[0,0] plan"
    );
    for spec in CORE_CONFIGS.iter().chain(OPTIONAL_CONFIGS.iter()) {
        let plan = select_plan(&plans, spec).expect("config must exist uniquely");
        assert_eq!(plan.tail, 0);
        assert_eq!(plan.mode, "RBRKS");
        assert!(plan.security >= 100.0);
        let summary = plan.analytic_summary().unwrap();
        let kib_str = format!("{:.2}", summary.expected_total_kib);
        assert_eq!(
            kib_str, spec.expected_kib_2dp,
            "{}: expected KiB {} != {}",
            spec.name, kib_str, spec.expected_kib_2dp
        );
        match spec.name {
            "m24_r2_s1_local" => {
                assert_eq!(summary.analytic_init_table_bytes, 256 * 1024 * 1024);
                assert_eq!(summary.analytic_peak_ext_table_bytes, 256 * 1024 * 1024);
                assert_eq!(summary.expected_commit_bytes, 656);
            }
            "m24_r4_s1_local" => {
                assert_eq!(summary.analytic_init_table_bytes, 512 * 1024 * 1024);
                assert_eq!(summary.analytic_peak_ext_table_bytes, 512 * 1024 * 1024);
            }
            "m24_r8_s1_local" => {
                assert_eq!(summary.analytic_init_table_bytes, 1024 * 1024 * 1024);
                assert_eq!(summary.analytic_peak_ext_table_bytes, 1024 * 1024 * 1024);
            }
            "m24_r16_s1_local" | "m24_r16_s0_local" => {
                assert_eq!(summary.analytic_init_table_bytes, 2048 * 1024 * 1024);
                assert_eq!(summary.analytic_peak_ext_table_bytes, 1024 * 1024 * 1024);
            }
            "m26_r8_s1_local" => {
                assert_eq!(summary.analytic_init_table_bytes, 4096 * 1024 * 1024);
                assert_eq!(summary.analytic_peak_ext_table_bytes, 1024 * 1024 * 1024);
            }
            "m28_r2_s1_local" => {
                assert_eq!(summary.analytic_init_table_bytes, 4096 * 1024 * 1024);
                assert_eq!(summary.analytic_peak_ext_table_bytes, 512 * 1024 * 1024);
            }
            _ => {}
        }
    }
}

#[test]
fn standard_parameter_m18_and_m20_end_to_end_completeness() {
    let plans = load_all_plans(plans_json_path()).unwrap();
    for cfg_name in [
        "m18_r2_s1_local",
        "m18_r8_s1_local",
        "m18_r8_s1_johnson",
        "m18_r16_s1_local",
        "m20_r2_s1_local",
        "m20_r2_s1_johnson",
        "m20_r4_s1_local",
        "m20_r8_s1_local",
    ] {
        let spec = find_config_spec(cfg_name).unwrap();
        let plan = select_plan(&plans, spec).unwrap();
        let summary = plan.analytic_summary().unwrap();

        let mut rng = ChaCha20Rng::seed_from_u64(0x20_2026);
        let msg: Vec<F> = (0..(1usize << plan.d)).map(|_| rand_f(&mut rng)).collect();
        let z: Vec<K> = (0..plan.d).map(|_| rand_k(&mut rng)).collect();
        let y = mle_f(&msg, &z);

        let (cm, st, cm_m) = commit::<Sha3Backend>(&plan, msg).unwrap();
        let cm_bytes = cm.to_bytes();
        assert_eq!(cm_bytes.len(), summary.expected_commit_bytes);

        let (proof, proof_bytes, open_m) = open::<Sha3Backend>(&cm, &st, &z, y).unwrap();
        assert_eq!(proof.terminal_g.len(), 1usize << plan.z);
        let v1 = verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &proof_bytes, false).unwrap();
        let v32 = verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &proof_bytes, true).unwrap();

        assert_eq!(v1.final_link_hex, open_m.final_link_hex);
        assert_eq!(v1.final_round_index, open_m.final_round_index);
        assert_eq!(v1.final_link_hex, v32.final_link_hex);
        assert_eq!(v1.total_compressed_draws, plan.field_draws[1]);
        assert_eq!(
            v1.fs_requests,
            cm_m.commit_fs_requests + open_m.open_fs_requests
        );

        let measured_kib = (cm_bytes.len() + proof_bytes.len()) as f64 / 1024.0;
        let rel_diff =
            (measured_kib - summary.expected_total_kib).abs() / summary.expected_total_kib;
        assert!(
            rel_diff < 0.05,
            "{cfg_name}: measured {measured_kib:.2} KiB diverged >5% from analytic {:.2} KiB",
            summary.expected_total_kib
        );
    }
}

#[test]
fn standard_parameter_m24_r2_s1_local_completeness() {
    // Full standard-parameter m=24 R0=1/2 Local end-to-end completeness test (direct terminal mode).
    let plans = load_all_plans(plans_json_path()).unwrap();
    let spec = find_config_spec("m24_r2_s1_local").unwrap();
    let plan = select_plan(&plans, spec).unwrap();
    let summary = plan.analytic_summary().unwrap();

    let mut rng = ChaCha20Rng::seed_from_u64(0x24_2026);
    let msg: Vec<F> = (0..(1usize << plan.d)).map(|_| rand_f(&mut rng)).collect();
    let z: Vec<K> = (0..plan.d).map(|_| rand_k(&mut rng)).collect();
    let y = mle_f(&msg, &z);

    let (cm, st, cm_m) = commit::<Sha3Backend>(&plan, msg).unwrap();
    let cm_bytes = cm.to_bytes();
    assert_eq!(cm_bytes.len(), 656);

    let (proof, proof_bytes, open_m) = open::<Sha3Backend>(&cm, &st, &z, y).unwrap();
    assert_eq!(proof.terminal_g.len(), 256);
    let v1 = verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &proof_bytes, false).unwrap();
    let v32 = verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &proof_bytes, true).unwrap();

    // Exact transcript synchronization & analytic draw/shift-bit checks.
    assert_eq!(v1.final_link_hex, open_m.final_link_hex);
    assert_eq!(v1.final_round_index, open_m.final_round_index);
    assert_eq!(v1.final_link_hex, v32.final_link_hex);
    assert_eq!(v1.total_compressed_draws, 420);
    assert_eq!(v1.total_shift_bits, 5021);
    assert_eq!(
        v1.fs_requests,
        cm_m.commit_fs_requests + open_m.open_fs_requests
    );

    let measured_kib = (cm_bytes.len() + proof_bytes.len()) as f64 / 1024.0;
    let rel_diff = (measured_kib - summary.expected_total_kib).abs() / summary.expected_total_kib;
    assert!(
        rel_diff < 0.03,
        "m24_r2_s1_local: measured {measured_kib:.2} KiB diverged >3% from analytic {:.2} KiB",
        summary.expected_total_kib
    );

    // Tamper proof -> reject.
    let mut bad = proof_bytes.clone();
    let last = bad.len() - 1;
    bad[last] ^= 1;
    assert!(verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad, false).is_err());

    // Tamper terminal_g -> reject.
    let mut bad_g = proof.clone();
    bad_g.terminal_g[0] += K::ONE;
    assert!(
        verify_bytes::<Sha3Backend>(&plan, &cm_bytes, &z, y, &bad_g.to_bytes(), false).is_err()
    );
}

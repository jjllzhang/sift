use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use sift_code::field::{F, GOLDILOCKS_P, K, K2, K3, verify_field_parameters};
use sift_code::hash::{Blake3Backend, HashBackend, Sha3Backend, compute_params_hash};
use sift_code::naive::{check_matches_naive, check_matches_naive_ext};
use sift_code::pcs::{
    Commitment, PcsError, commit, commit_ext, open, open_ext, verify_bytes, verify_bytes_ext,
};
use sift_code::plan::{
    BlockKind, CAP128_TABLE_BYTES_LIMIT, CORE_CONFIGS, OPTIONAL_CONFIGS, Plan, PlanStep,
    cap128_config_name, find_config_spec, load_all_plans, select_cap128_plan,
    select_cap128_plans_max_r, select_plan,
};
use sift_code::poly::mle_f;
use std::path::PathBuf;

fn plans_json_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("repro/data/plans.json")
}

fn cap128_json_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("repro/data/cap128.json")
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

fn rand_k3(rng: &mut ChaCha20Rng) -> K3 {
    K3::new(rand_f(rng), rand_f(rng), rand_f(rng))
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
        ext: 2,
        target: 106,
        g: 106,
        policy: None,
        expected_bytes: None,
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

fn synthetic_cap128_plan(ext: usize, target: u32, g: u32, modes: [BlockKind; 3]) -> Plan {
    // Lightweight d=8 synthetic plan exercising free rate jumps (r = 1 -> 4 -> 6) and
    // policy="cap128" under K2 or K3 without large memory allocations.
    let rates = [1usize, 4, 6];
    let mut steps = Vec::new();
    for (i, kind) in modes.into_iter().enumerate() {
        let d = 8 - 2 * i;
        let b = 2;
        let r = rates[i];
        let n = 1u64 << (d + r - b);
        let k = 1u64 << (d - b);
        let a = ((n + k) / 2).max(k);
        let (h, c) = match kind {
            BlockKind::D => (3, if ext == 2 { 4 } else { 3 }),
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
        r: rates[0],
        allow_large_lists: true,
        weights: [0, 0],
        shrink: 0,
        z: 2,
        tail: 0,
        ext,
        target,
        g,
        policy: Some("cap128".to_string()),
        expected_bytes: None,
        cost: [0.0, 0.0, 0.0],
        steps,
        field_draws: [0, 0],
        security: 100.0,
    };
    plan.validate()
        .expect("synthetic cap128 plan must validate");
    plan
}

fn run_k3_matches_naive_for_backend<H: HashBackend>() {
    let mode_combos: [[BlockKind; 3]; 4] = [
        [BlockKind::D, BlockKind::S, BlockKind::S],
        [BlockKind::D, BlockKind::D, BlockKind::S],
        [BlockKind::S, BlockKind::D, BlockKind::D],
        [BlockKind::D, BlockKind::S, BlockKind::D],
    ];
    let mut rng = ChaCha20Rng::seed_from_u64(0x33_2026);
    for modes in mode_combos {
        let plan = synthetic_cap128_plan(3, 101, 106, modes);
        let msg: Vec<F> = (0..(1usize << plan.d)).map(|_| rand_f(&mut rng)).collect();
        let z: Vec<K3> = (0..plan.d).map(|_| rand_k3(&mut rng)).collect();
        let y = mle_f(&msg, &z);

        let (cm, st, cm_metrics) =
            commit_ext::<H, K3>(&plan, msg.clone()).expect("K3 commit must pass");
        let cm_bytes = cm.to_bytes();
        assert_eq!(cm_bytes.len(), Commitment::<K3>::expected_bytes_ext(&plan));

        let (proof, proof_bytes, open_metrics) =
            open_ext::<H, K3>(&cm, &st, &z, y).expect("K3 open must pass");
        assert_eq!(proof.terminal_g.len(), 1usize << plan.z);

        // 1. Independent naive O(N^2) dense algebra + Lagrange recovery check over K3.
        check_matches_naive_ext::<H, K3>(&plan, &msg, &z, y, &cm, &proof);

        // 2. Verify serialized proof bytes (24-byte K3 elements) in 1T and parallel modes.
        let v1 = verify_bytes_ext::<H, K3>(&plan, &cm_bytes, &z, y, &proof_bytes, false)
            .expect("K3 1T verify must pass");
        let v2 = verify_bytes_ext::<H, K3>(&plan, &cm_bytes, &z, y, &proof_bytes, true)
            .expect("K3 parallel verify must pass");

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

        // 3. Exact serialized proof byte count matches direct-terminal K3 layout (24B elements).
        let mut expected_proof_bytes = 0usize;
        for (i, step) in plan.steps.iter().enumerate() {
            if i > 0 {
                expected_proof_bytes += 32 + K3::BYTES * step.h;
            }
            let per_fold_elems = 2 + step.h + 2 * step.c;
            expected_proof_bytes += step.b * per_fold_elems * K3::BYTES;
            let leaf_elem_bytes = if i == 0 { F::BYTES } else { K3::BYTES };
            expected_proof_bytes += v1.unique_leaves_per_block[i] * step.width() * leaf_elem_bytes;
            expected_proof_bytes += v1.siblings_per_block[i] * 32;
        }
        expected_proof_bytes += (1usize << plan.z) * K3::BYTES;
        assert_eq!(proof_bytes.len(), expected_proof_bytes);

        let analytic = plan.analytic_summary().expect("K3 analytic summary");
        assert_eq!(v1.total_compressed_draws, analytic.computed_field_draws[1]);
        assert_eq!(cm_bytes.len(), analytic.expected_commit_bytes);
    }
}

#[test]
fn k3_matches_naive_blake3_and_sha3() {
    verify_field_parameters().expect("Goldilocks prime, K2, and K3 must verify");
    run_k3_matches_naive_for_backend::<Blake3Backend>();
    run_k3_matches_naive_for_backend::<Sha3Backend>();

    // Also verify lightweight cap128 K2 end-to-end with non-default (target=102, g=104).
    let plan_k2 = synthetic_cap128_plan(2, 102, 104, [BlockKind::D, BlockKind::S, BlockKind::S]);
    let mut rng = ChaCha20Rng::seed_from_u64(0x22_2026);
    let msg: Vec<F> = (0..(1usize << plan_k2.d))
        .map(|_| rand_f(&mut rng))
        .collect();
    let z: Vec<K2> = (0..plan_k2.d).map(|_| rand_k(&mut rng)).collect();
    let y = mle_f(&msg, &z);
    let (cm, st, _) = commit_ext::<Blake3Backend, K2>(&plan_k2, msg.clone()).unwrap();
    let (proof, proof_bytes, open_m) = open_ext::<Blake3Backend, K2>(&cm, &st, &z, y).unwrap();
    check_matches_naive_ext::<Blake3Backend, K2>(&plan_k2, &msg, &z, y, &cm, &proof);
    let v1 =
        verify_bytes_ext::<Blake3Backend, K2>(&plan_k2, &cm.to_bytes(), &z, y, &proof_bytes, false)
            .unwrap();
    assert_eq!(v1.final_link_hex, open_m.final_link_hex);

    // Extension degree mismatch between plan and field must be rejected cleanly.
    let plan_k3 = synthetic_cap128_plan(3, 101, 106, [BlockKind::D, BlockKind::S, BlockKind::S]);
    assert!(commit_ext::<Blake3Backend, K2>(&plan_k3, msg.clone()).is_err());
    assert!(commit_ext::<Blake3Backend, K3>(&plan_k2, msg).is_err());
}

#[test]
fn cap128_json_all_20_plans_validate_and_match_analytic_bytes() {
    let plans = load_all_plans(cap128_json_path()).expect("load repro/data/cap128.json");
    assert_eq!(plans.len(), 20, "cap128.json must contain exactly 20 plans");
    assert_eq!(
        plans.iter().filter(|p| p.ext == 2).count(),
        7,
        "expected 7 quadratic plans in cap128.json"
    );
    assert_eq!(
        plans.iter().filter(|p| p.ext == 3).count(),
        13,
        "expected 13 cubic plans in cap128.json"
    );

    let mut seen_names = Vec::with_capacity(plans.len());
    for (idx, p) in plans.iter().enumerate() {
        assert_eq!(p.mode, "RBRKS");
        assert_eq!(p.policy.as_deref(), Some("cap128"));
        assert_eq!(p.tail, 0);
        assert!(p.security >= 100.0, "plan {idx}: security < 100 bits");
        p.validate()
            .unwrap_or_else(|e| panic!("cap128 plan {idx} failed validate: {e}"));

        // Verify canonical_bytes uses V3 domain separation and binds ext, target, g, policy.
        let cbytes = p.canonical_bytes();
        assert!(cbytes.starts_with(b"SIFT_RS_PCS_PLAN_DIRECT_V3"));

        let summary = p
            .analytic_summary()
            .unwrap_or_else(|e| panic!("cap128 plan {idx} failed analytic_summary: {e}"));
        let expected_bytes = p
            .expected_bytes
            .expect("cap128.json plan must carry expected_bytes");
        let diff = (summary.expected_total_bytes - expected_bytes).abs();
        assert!(
            diff < 1e-4,
            "cap128 plan {idx} ({}): analytic bytes {} != json expected_bytes {} (diff={diff})",
            cap128_config_name(p),
            summary.expected_total_bytes,
            expected_bytes
        );

        let expected_commit = if p.ext == 2 {
            Commitment::<K2>::expected_bytes_ext(p)
        } else {
            Commitment::<K3>::expected_bytes_ext(p)
        };
        assert_eq!(summary.expected_commit_bytes, expected_commit);

        for (s_idx, step) in p.steps.iter().enumerate() {
            assert_eq!(step.mca_exceptions, 0);
            assert!(step.log_n() <= 32);
            assert!(step.d + step.r <= 32);
            assert!(
                step.analytic_table_bytes_for_ext(s_idx == 0, p.ext) <= CAP128_TABLE_BYTES_LIMIT
            );
            if step.kind == BlockKind::D {
                for fold_i in 0..step.b {
                    let ng = p
                        .fresh_groups_for_dim(step, step.d - 1 - fold_i)
                        .expect("fresh_groups_for_dim must succeed");
                    assert_eq!(ng, 1);
                }
            }
        }

        let name = cap128_config_name(p);
        assert_eq!(select_cap128_plan(&plans, &name).unwrap(), *p);
        seen_names.push(name);
    }

    // Verify all 20 config names are distinct.
    seen_names.sort();
    seen_names.dedup();
    assert_eq!(seen_names.len(), 20);

    // Verify first-batch selection (r <= 2): exactly 10 plans (3 quadratic + 7 cubic).
    let first_batch = select_cap128_plans_max_r(&plans, 2).expect("select r <= 2");
    assert_eq!(first_batch.len(), 10);
    let first_batch_names: Vec<String> = first_batch.iter().map(cap128_config_name).collect();
    assert_eq!(
        first_batch_names,
        vec![
            "cap128_m20_r2_e2",
            "cap128_m20_r4_e2",
            "cap128_m22_r2_e3",
            "cap128_m22_r4_e2",
            "cap128_m24_r2_e3",
            "cap128_m24_r4_e3",
            "cap128_m26_r2_e3",
            "cap128_m26_r4_e3",
            "cap128_m28_r2_e3",
            "cap128_m28_r4_e3",
        ]
    );

    // Parameter binding sensitivity: mutating ext, target, g, or policy changes params hash.
    let base = first_batch[2].clone(); // cap128_m22_r2_e3
    let base_hash = compute_params_hash::<Blake3Backend>(&base);
    let mut mod_target = base.clone();
    mod_target.target += 1;
    assert_ne!(compute_params_hash::<Blake3Backend>(&mod_target), base_hash);
    let mut mod_g = base.clone();
    mod_g.g += 1;
    assert_ne!(compute_params_hash::<Blake3Backend>(&mod_g), base_hash);
    let mut mod_ext = base.clone();
    mod_ext.ext = 2;
    assert_ne!(compute_params_hash::<Blake3Backend>(&mod_ext), base_hash);
    let mut mod_policy = base.clone();
    mod_policy.policy = Some("other".to_string());
    assert_ne!(compute_params_hash::<Blake3Backend>(&mod_policy), base_hash);

    // Legacy plans.json plans retain V2 canonical bytes unchanged.
    let legacy_plans = load_all_plans(plans_json_path()).unwrap();
    assert!(
        legacy_plans[0]
            .canonical_bytes()
            .starts_with(b"SIFT_RS_PCS_PLAN_FP2_DIRECT_V2")
    );
}

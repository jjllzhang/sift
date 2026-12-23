//! Self-contained parameter derivation and soundness verification tests.

use sift::hash::{Blake3Backend, compute_params_hash};
use sift::sift::params::certificates::{CERTIFICATES, contains_certificate};
use sift::sift::params::security::exact_security_bits;
use sift::{BlockKind, DecodingRegime, MEM_128G_BYTES, Params, Plan, PlanStep, RateSchedule};

#[test]
fn certificate_table_invariants() {
    assert_eq!(CERTIFICATES.len(), 408);
    for w in CERTIFICATES.windows(2) {
        assert!((w[0].r, w[0].log_n, w[0].order) <= (w[1].r, w[1].log_n, w[1].order));
    }
    for c in CERTIFICATES {
        assert!((1..=4).contains(&c.r));
        assert!((10..=27).contains(&c.log_n));
        assert!(c.order > 0 && c.agreement < (1u64 << c.log_n));
        assert!(contains_certificate(
            usize::from(c.r),
            usize::from(c.log_n),
            c.agreement,
            u32::from(c.l_bits),
            i32::from(c.order),
        ));
    }
}

#[test]
fn stepping_derivation_matches_golden_schedules() {
    let golden = [
        (18usize, 1usize, DecodingRegime::Sift, 1usize, "90.98"),
        (18, 1, DecodingRegime::Johnson, 1, "108.47"),
        (20, 1, DecodingRegime::Sift, 1, "110.88"),
        (20, 1, DecodingRegime::Johnson, 1, "133.61"),
        (24, 4, DecodingRegime::Sift, 0, "102.51"),
    ];

    for &(d, r, regime, min_shrink, exp_kib) in &golden {
        let params = Params {
            security_bits: 100,
            num_variables: d,
            rate: r,
            regime,
            schedule: RateSchedule::Stepping { min_shrink },
            weights: [0, 0],
        };
        let plan = Plan::derive(&params, 2).expect("stepping plan must derive");
        plan.validate()
            .expect("derived stepping plan must validate");
        assert!(plan.security >= 100.0 && plan.tail == 0);
        assert!(
            plan.canonical_bytes()
                .starts_with(b"SIFT_RS_PCS_PLAN_FP2_DIRECT_V2")
        );

        let summary = plan.analytic_summary().unwrap();
        assert_eq!(format!("{:.2}", summary.expected_total_kib), exp_kib);
        assert!((exact_security_bits(&plan).unwrap() - plan.security).abs() < 1e-9);
    }
}

#[test]
fn mem_128g_derivation_matches_golden_schedules_and_binding() {
    let golden = [
        (20usize, 1usize, 2usize, "95.64", 102u32, 104u32, 8usize),
        (20, 4, 2, "55.18", 100, 104, 8),
        (22, 1, 3, "115.06", 101, 106, 7),
        (24, 4, 3, "79.26", 100, 106, 7),
    ];

    for &(d, r, ext, exp_kib, exp_tgt, exp_g, exp_z) in &golden {
        let plan = Plan::derive(&Params::mem_128g(d, r), ext).expect("mem:128g plan must derive");
        plan.validate()
            .expect("derived mem:128g plan must validate");
        assert_eq!(plan.policy.as_deref(), Some("mem:128g"));
        assert_eq!((plan.target, plan.g, plan.z), (exp_tgt, exp_g, exp_z));
        assert!(plan.security >= 100.0);
        assert!(
            plan.canonical_bytes()
                .starts_with(b"SIFT_RS_PCS_PLAN_DIRECT_V3")
        );

        let summary = plan.analytic_summary().unwrap();
        assert_eq!(format!("{:.2}", summary.expected_total_kib), exp_kib);
        for (i, step) in plan.steps.iter().enumerate() {
            assert!(step.analytic_table_bytes_for_ext(i == 0, ext) <= MEM_128G_BYTES);
            assert_eq!(step.mca_exceptions, 0);
        }
    }

    // Parameter hash binding sensitivity: mutating ext, target, g, or policy changes params hash.
    let base = Plan::derive(&Params::mem_128g(20, 1), 2).unwrap();
    let base_hash = compute_params_hash::<Blake3Backend>(&base);
    let mut mod_target = base.clone();
    mod_target.target += 1;
    assert_ne!(compute_params_hash::<Blake3Backend>(&mod_target), base_hash);
    let mut mod_g = base.clone();
    mod_g.g += 1;
    assert_ne!(compute_params_hash::<Blake3Backend>(&mod_g), base_hash);
    let mut mod_ext = base.clone();
    mod_ext.ext = 3;
    assert_ne!(compute_params_hash::<Blake3Backend>(&mod_ext), base_hash);
    let mut mod_policy = base.clone();
    mod_policy.policy = Some("other".to_string());
    assert_ne!(compute_params_hash::<Blake3Backend>(&mod_policy), base_hash);
}

#[test]
fn derive_works_for_arbitrary_dimensions_and_security_levels() {
    for (d, r, bits, ext) in [
        (12, 1, 80, 2),
        (16, 1, 100, 2),
        (16, 2, 100, 3),
        (18, 1, 128, 3),
    ] {
        let params = Params {
            security_bits: bits,
            num_variables: d,
            rate: r,
            regime: DecodingRegime::Sift,
            schedule: RateSchedule::STEPPING,
            weights: [0, 0],
        };
        let plan = Plan::derive(&params, ext).expect("derive must succeed");
        assert!(plan.security >= f64::from(bits));
        assert!(exact_security_bits(&plan).unwrap() >= f64::from(bits));
        let reparsed = Plan::from_json(&serde_json::to_string(&plan).unwrap()).unwrap();
        assert_eq!(reparsed.canonical_bytes(), plan.canonical_bytes());
    }
}

#[test]
fn rejects_terminal_sumcheck_and_mca_tail_plans() {
    let mut base = Plan::derive(&Params::new(16, 1), 2).unwrap();

    let mut tail_plan = base.clone();
    tail_plan.tail = 1;
    assert!(tail_plan.validate().is_err());

    let mut rom_plan = base.clone();
    rom_plan.mode = "ROM".to_string();
    assert!(rom_plan.validate().is_err());

    base.steps[0].mca_exceptions = 1;
    assert!(base.validate().is_err());

    let j_json = r#"{"d":8,"r":1,"b":2,"A":24,"t":7,"kind":"J","h":1,"c":0,"Lbits":12,"E":0,"order":0,"groups":1}"#;
    assert!(serde_json::from_str::<PlanStep>(j_json).is_err());
    let _ = BlockKind::D;
}

#[test]
fn prover_weighted_derivation_and_auto_select_valid_lower_work_plans() {
    let p_22_1 = Params::mem_128g(22, 1);
    let base_k3 = Plan::derive(&p_22_1, 3).expect("base K3 derive must succeed");
    let w0_k3 = Plan::derive_with_prover_weight(&p_22_1, 3, 0.0)
        .expect("prover_weight=0 must match Plan::derive");
    assert_eq!(w0_k3.canonical_bytes(), base_k3.canonical_bytes());

    let auto_w0 = Plan::derive_auto(&p_22_1, 0.0).expect("auto w=0 must succeed");
    assert_eq!(auto_w0.ext, 3);
    assert!(auto_w0.prover_work_gib() > 50.0);

    // A modest prover weight avoids the 40x K3 cliff on d=22, r=1 while staying >=100-bit sound.
    let auto_weighted = Plan::derive_auto(&p_22_1, 32.0).expect("auto weighted must succeed");
    auto_weighted
        .validate()
        .expect("weighted auto plan must validate");
    assert_eq!(auto_weighted.ext, 2);
    assert!(auto_weighted.prover_work_gib() < auto_w0.prover_work_gib() * 0.25);
    assert!(exact_security_bits(&auto_weighted).unwrap() >= 100.0);

    // For d=28, r=4 where K2 is infeasible, derive_auto must cleanly pick a valid K3 plan.
    let p_28_4 = Params::mem_128g(28, 4);
    let auto_28_4 = Plan::derive_auto(&p_28_4, 32.0).expect("d=28 r=4 auto must succeed");
    auto_28_4.validate().expect("d=28 r=4 plan must validate");
    assert_eq!(auto_28_4.ext, 3);
    assert!(exact_security_bits(&auto_28_4).unwrap() >= 100.0);
}

//! Command-line demo: derive or load a Sift schedule, commit, open, and verify one multilinear evaluation.

use clap::Parser;
use serde::Serialize;
use sift::{
    DecodingRegime, Params, Plan, ProfileVariant, ProtocolConfig, RateSchedule,
    algebra::{
        field::{
            CUBIC_EXT_DEGREE, EXT_DEGREE, ExtensionField, F, Goldilocks, K2, K3,
            PrimeCharacteristicRing,
        },
        poly::mle_f,
    },
    hash::{Blake3Backend, HashBackend, Sha3Backend},
    load_profile_plan,
};
use std::fs;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

fn parse_u64_seed(s: &str) -> Result<u64, String> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        let clean: String = hex.chars().filter(|&c| c != '_').collect();
        u64::from_str_radix(&clean, 16).map_err(|e| format!("invalid hex seed '{s}': {e}"))
    } else {
        let clean: String = trimmed.chars().filter(|&c| c != '_').collect();
        clean
            .parse::<u64>()
            .map_err(|e| format!("invalid decimal seed '{s}': {e}"))
    }
}

/// Read process peak resident set size (`VmHWM`) in MiB from Linux `/proc/self/status`,
/// falling back to `0.0` when unavailable.
fn read_vm_hwm_mib() -> f64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:")
            && let Some(kib_str) = rest.split_whitespace().next()
            && let Ok(kib) = kib_str.parse::<f64>()
        {
            return kib / 1024.0;
        }
    }
    0.0
}

#[derive(Parser, Debug)]
#[command(author, version, about = "Sift polynomial commitment scheme CLI")]
struct Args {
    /// Target pure interactive RBRKS security in bits (summed local error <= 2^-l, PoW = 0).
    #[arg(short = 'l', long, default_value_t = 100)]
    security_level: u32,

    /// Number of multilinear variables (witness has 2^d entries).
    #[arg(short = 'd', long, default_value_t = 20)]
    num_variables: usize,

    /// Log2 inverse of the starting rate (initial rate R_0 = 2^-r).
    #[arg(short = 'r', long, default_value_t = 1)]
    rate: usize,

    /// Number of verifier repetitions to average timings over.
    #[arg(long = "reps", default_value_t = 100)]
    verifier_repetitions: usize,

    /// Reed-Solomon decoding regime: `Sift` (certified local-intersection + Johnson) or `Johnson`.
    #[arg(long = "decoding-regime", default_value = "Sift")]
    decoding_regime: DecodingRegime,

    /// Extension field: `Auto` (minimum proof size across Goldilocks2/3), `Goldilocks2`, or `Goldilocks3`.
    #[arg(short = 'f', long = "field", default_value = "Auto")]
    field: AvailableField,

    /// Merkle tree and Fiat-Shamir hash backend: `Blake3` or `Sha3`.
    #[arg(long = "hash", default_value = "Blake3")]
    hash: AvailableHash,

    /// Rate schedule: `stepping`, `stepping:<min_shrink>`, `mem:<GiB>g`, or `mem:<MiB>m`.
    #[arg(long = "schedule", default_value = "stepping")]
    schedule: RateSchedule,

    /// Optional prover-work weight in bytes per GiB-equivalent of prover RS table work
    /// (0.0 = pure minimum proof size; e.g., 10.0-16.0 eliminates K2/K3 prover cliffs with <=1.7 KiB delta).
    #[arg(long = "prover-weight", default_value_t = 0.0)]
    prover_weight: f64,

    /// Optional path to an explicit JSON schedule file (overrides schedule derivation).
    #[arg(long = "plan")]
    plan_file: Option<PathBuf>,

    /// Optional path to a three-profile JSON parameter table (e.g., `data/parameters.json`).
    #[arg(long = "profiles")]
    profiles_file: Option<PathBuf>,

    /// Profile variant to select from `--profiles`: `sift`, `sift-star`, or `canopy`.
    #[arg(long = "variant")]
    variant: Option<ProfileVariant>,

    /// Optional Rayon worker thread count (effective when built with the `parallel` feature).
    #[arg(long = "threads")]
    threads: Option<usize>,

    /// Deterministic seed (decimal or 0x hex) used to generate the witness and evaluation point.
    #[arg(long = "seed", value_parser = parse_u64_seed, default_value = "0x51f7")]
    seed: u64,

    /// Optional path to write structured JSON metrics (timings, proof sizes, RSS, and verifier hashes).
    #[arg(long = "out-json")]
    out_json: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AvailableField {
    Auto,
    Goldilocks2,
    Goldilocks3,
}

impl FromStr for AvailableField {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "goldilocks2" | "k2" => Ok(Self::Goldilocks2),
            "goldilocks3" | "k3" => Ok(Self::Goldilocks3),
            _ => Err(format!(
                "invalid field '{s}', options are: Auto, Goldilocks2, Goldilocks3"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AvailableHash {
    Blake3,
    Sha3,
}

impl FromStr for AvailableHash {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "blake3" => Ok(Self::Blake3),
            "sha3" | "sha3-256" => Ok(Self::Sha3),
            _ => Err(format!("invalid hash '{s}', options are: Blake3, Sha3")),
        }
    }
}

#[derive(Debug, Serialize)]
struct RunSummary {
    hash: &'static str,
    field: &'static str,
    ext_degree: usize,
    variant: Option<String>,
    num_variables: usize,
    rate: usize,
    initial_rate_den: usize,
    regime: &'static str,
    policy: Option<String>,
    security_bits: f64,
    target: u32,
    g: u32,
    z: usize,
    r_schedule: Vec<usize>,
    b_schedule: Vec<usize>,
    log_n_schedule: Vec<usize>,
    largest_raw_table_mib: f64,
    threads: usize,
    verifier_reps: usize,
    seed: u64,
    analytic_total_kib: f64,
    commit_bytes: usize,
    open_bytes: usize,
    total_bytes: usize,
    total_kib: f64,
    peak_rss_after_commit_mib: f64,
    peak_rss_after_open_mib: f64,
    peak_rss_after_verify_mib: f64,
    peak_rss_total_mib: f64,
    derive_ms: f64,
    commit_total_ms: f64,
    commit_encoding_ms: f64,
    commit_merkle_ms: f64,
    commit_initial_eval_ms: f64,
    open_total_ms: f64,
    open_folds_ms: f64,
    open_sumcheck_ms: f64,
    open_reencoding_ms: f64,
    open_reencoding_ntt_ms: f64,
    open_reencoding_merkle_ms: f64,
    open_reencoding_eval_ms: f64,
    open_multiproof_ms: f64,
    prover_total_ms: f64,
    verify_avg_total_ms: f64,
    verify_avg_parse_transcript_ms: f64,
    verify_avg_merkle_ms: f64,
    verify_avg_domain_ops_ms: f64,
    verify_merkle_leaf_hashes: u64,
    verify_merkle_internal_hashes: u64,
    verify_merkle_nodes: u64,
    verify_merkle_perms: u64,
    verify_fs_hashes: u64,
    verify_fs_perms: u64,
    verify_total_hashes: u64,
    verify_total_perms: u64,
    unique_leaves_per_block: Vec<usize>,
    siblings_per_block: Vec<usize>,
    prover_fs_requests: u64,
    prover_compressed_draws: u64,
    prover_shift_bits: u64,
    prover_final_round_index: u32,
    prover_final_link_hex: String,
    verify_fs_requests: u64,
    verify_compressed_draws: u64,
    verify_shift_bits: u64,
    verify_final_round_index: u32,
    verify_final_link_hex: String,
    transcript_sync_ok: bool,
}

fn active_threads() -> usize {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads().max(1)
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

fn check_explicit_field_compat(field: AvailableField, plan: &Plan) {
    match (field, plan.ext) {
        (AvailableField::Goldilocks2, ext) if ext != EXT_DEGREE => {
            panic!("selected plan has ext={ext}, incompatible with --field Goldilocks2");
        }
        (AvailableField::Goldilocks3, ext) if ext != CUBIC_EXT_DEGREE => {
            panic!("selected plan has ext={ext}, incompatible with --field Goldilocks3");
        }
        _ => {}
    }
}

fn select_plan(args: &Args) -> Plan {
    assert!(
        !(args.plan_file.is_some() && args.profiles_file.is_some()),
        "--plan and --profiles are mutually exclusive"
    );
    if let Some(path) = &args.profiles_file {
        let variant = args
            .variant
            .expect("--variant <sift|sift-star|canopy> is required with --profiles");
        let plan = load_profile_plan(path, variant, args.num_variables, args.rate)
            .unwrap_or_else(|e| panic!("failed to load profile from {}: {e}", path.display()));
        check_explicit_field_compat(args.field, &plan);
        return plan;
    }
    assert!(
        args.variant.is_none(),
        "--variant requires --profiles <path>"
    );
    if let Some(path) = &args.plan_file {
        let plan = Plan::from_json_file(path)
            .unwrap_or_else(|e| panic!("failed to load plan {}: {e}", path.display()));
        check_explicit_field_compat(args.field, &plan);
        return plan;
    }

    let params = Params {
        security_bits: args.security_level,
        num_variables: args.num_variables,
        rate: args.rate,
        regime: args.decoding_regime,
        schedule: args.schedule,
        weights: [0, 0],
    };

    match args.field {
        AvailableField::Goldilocks2 => {
            Plan::derive_with_prover_weight(&params, EXT_DEGREE, args.prover_weight)
                .unwrap_or_else(|e| panic!("failed to derive Goldilocks2 plan: {e}"))
        }
        AvailableField::Goldilocks3 => {
            Plan::derive_with_prover_weight(&params, CUBIC_EXT_DEGREE, args.prover_weight)
                .unwrap_or_else(|e| panic!("failed to derive Goldilocks3 plan: {e}"))
        }
        AvailableField::Auto => Plan::derive_auto(&params, args.prover_weight)
            .unwrap_or_else(|e| panic!("failed to derive Auto plan for {params:?}: {e}")),
    }
}

fn main() {
    let args = Args::parse();

    #[cfg(feature = "parallel")]
    if let Some(threads) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .expect("failed to configure Rayon thread pool");
    }
    #[cfg(not(feature = "parallel"))]
    if args.threads.is_some() {
        eprintln!("warning: --threads ignored because binary was built without `parallel` feature");
    }

    let t_derive = Instant::now();
    let plan = select_plan(&args);
    let derive_time = t_derive.elapsed();

    match (args.hash, plan.ext) {
        (AvailableHash::Blake3, EXT_DEGREE) => {
            run_sift::<Blake3Backend, K2>(&args, plan, derive_time);
        }
        (AvailableHash::Blake3, CUBIC_EXT_DEGREE) => {
            run_sift::<Blake3Backend, K3>(&args, plan, derive_time);
        }
        (AvailableHash::Sha3, EXT_DEGREE) => {
            run_sift::<Sha3Backend, K2>(&args, plan, derive_time);
        }
        (AvailableHash::Sha3, CUBIC_EXT_DEGREE) => {
            run_sift::<Sha3Backend, K3>(&args, plan, derive_time);
        }
        (_, ext) => panic!("unsupported extension degree {ext}"),
    }
}

fn deterministic_point<E: ExtensionField<Goldilocks>>(d: usize, seed: u64) -> Vec<E> {
    (0..d)
        .map(|i| {
            let mut limbs = [F::ZERO; CUBIC_EXT_DEGREE];
            for (k, limb) in limbs.iter_mut().take(E::DIMENSION).enumerate() {
                let v = (i as u64 + 1)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add((k as u64 + 7).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                    ^ seed.rotate_left((k * 17 + i) as u32);
                *limb = F::new(v);
            }
            E::from_basis_coefficients_slice(&limbs[..E::DIMENSION])
                .expect("slice length equals E::DIMENSION")
        })
        .collect()
}

fn run_sift<H: HashBackend, E: ExtensionField<Goldilocks>>(
    args: &Args,
    plan: Plan,
    derive_time: std::time::Duration,
) {
    let config = ProtocolConfig::<H, E>::from_plan(plan).expect("valid plan");
    let plan_ref = config.plan();
    let analytic = plan_ref.analytic_summary().expect("valid analytic summary");
    let d = plan_ref.d;
    let num_coeffs = config.vector_size();
    let reps = args.verifier_repetitions.max(1);
    let field_name = match plan_ref.ext {
        EXT_DEGREE => "Goldilocks2",
        CUBIC_EXT_DEGREE => "Goldilocks3",
        _ => "Unknown",
    };

    println!("=========================================");
    println!("Sift PCS (prepared in {derive_time:.1?})");
    print!("{config}");
    println!("=========================================");

    let seed_mix = args.seed.wrapping_mul(0x94d0_49bb_1331_11eb);
    let witness: Vec<F> = (0..num_coeffs as u64)
        .map(|i| {
            F::new(
                i.wrapping_mul(0x517c_c1b7_2722_0a95)
                    .wrapping_add(seed_mix)
                    .wrapping_add(1),
            )
        })
        .collect();
    let point: Vec<E> = deterministic_point(d, args.seed);
    let value = mle_f(&witness, &point);

    let (commitment, state, cm_m) = config.commit_with_metrics(witness).expect("commit failed");
    let peak_rss_after_commit_mib = read_vm_hwm_mib();
    let commitment_bytes = commitment.to_bytes();

    let (_proof, proof_bytes, open_m) = config
        .open_with_metrics(&commitment, &state, &point, value)
        .expect("open failed");
    let peak_rss_after_open_mib = read_vm_hwm_mib();
    drop(state);

    let total_bytes = commitment_bytes.len() + proof_bytes.len();
    println!(
        "Prover time:   {:.1}ms + {:.1}ms = {:.1}ms",
        cm_m.total_ms,
        open_m.total_ms,
        cm_m.total_ms + open_m.total_ms,
    );
    println!(
        "Proof size:    {:.2} KiB ({} B commit + {:.2} KiB open)",
        total_bytes as f64 / 1024.0,
        commitment_bytes.len(),
        proof_bytes.len() as f64 / 1024.0,
    );

    let mut sum_parse_ms = 0.0;
    let mut sum_merkle_ms = 0.0;
    let mut sum_domain_ms = 0.0;
    let mut last_verify = None;

    let t_verify = Instant::now();
    for _ in 0..reps {
        let vm = config
            .verify(&commitment_bytes, &point, value, &proof_bytes)
            .expect("verify failed");
        sum_parse_ms += vm.parse_and_transcript_ms;
        sum_merkle_ms += vm.merkle_verify_ms;
        sum_domain_ms += vm.domain_ops_ms;
        last_verify = Some(vm);
    }
    let verify_elapsed = t_verify.elapsed();
    let peak_rss_after_verify_mib = read_vm_hwm_mib();
    let peak_rss_total_mib = peak_rss_after_commit_mib
        .max(peak_rss_after_open_mib)
        .max(peak_rss_after_verify_mib);
    let vm = last_verify.expect("reps >= 1");
    let avg_verify_ms = (verify_elapsed.as_secs_f64() * 1000.0) / reps as f64;

    let transcript_sync_ok = vm.final_link_hex == open_m.final_link_hex
        && vm.final_round_index == open_m.final_round_index
        && vm.fs_requests == cm_m.commit_fs_requests + open_m.open_fs_requests
        && vm.total_compressed_draws == open_m.total_compressed_draws
        && vm.total_shift_bits == open_m.total_shift_bits;
    assert!(
        transcript_sync_ok,
        "prover/verifier transcript final state mismatch: prover=({}, round={}, req={}, draws={}, bits={}) vs verifier=({}, round={}, req={}, draws={}, bits={})",
        open_m.final_link_hex,
        open_m.final_round_index,
        cm_m.commit_fs_requests + open_m.open_fs_requests,
        open_m.total_compressed_draws,
        open_m.total_shift_bits,
        vm.final_link_hex,
        vm.final_round_index,
        vm.fs_requests,
        vm.total_compressed_draws,
        vm.total_shift_bits,
    );

    println!(
        "Verifier time: {:.2?} (avg over {reps} reps)",
        verify_elapsed / reps as u32
    );
    println!(
        "Verifier hash: {:.2}k ({}; merkle={}, fs={})",
        vm.total_verifier_hashes as f64 / 1000.0,
        H::NAME,
        vm.merkle_total_nodes,
        vm.fs_hash_calls,
    );
    println!(
        "Peak VmHWM:    commit={peak_rss_after_commit_mib:.2} MiB, open={peak_rss_after_open_mib:.2} MiB, verify={peak_rss_after_verify_mib:.2} MiB, max={peak_rss_total_mib:.2} MiB (max of 3 VmHWM readings, not exact instantaneous RSS)",
    );
    println!(
        "Transcript:    sync={transcript_sync_ok} (round={}, link={}..)",
        vm.final_round_index,
        &vm.final_link_hex[..16],
    );

    if let Some(out_path) = &args.out_json {
        let largest_raw_table_mib = plan_ref.largest_raw_table_bytes() as f64 / (1024.0 * 1024.0);
        let summary = RunSummary {
            hash: H::NAME,
            field: field_name,
            ext_degree: plan_ref.ext,
            variant: plan_ref.variant_name.clone(),
            num_variables: plan_ref.d,
            rate: plan_ref.r,
            initial_rate_den: 1usize << plan_ref.r,
            regime: if plan_ref.allow_large_lists {
                "Sift"
            } else {
                "Johnson"
            },
            policy: plan_ref.policy.clone(),
            security_bits: plan_ref.security,
            target: plan_ref.target,
            g: plan_ref.g,
            z: plan_ref.z,
            r_schedule: plan_ref.steps.iter().map(|s| s.r).collect(),
            b_schedule: plan_ref.steps.iter().map(|s| s.b).collect(),
            log_n_schedule: plan_ref.steps.iter().map(|s| s.log_n()).collect(),
            largest_raw_table_mib,
            threads: active_threads(),
            verifier_reps: reps,
            seed: args.seed,
            analytic_total_kib: analytic.expected_total_kib,
            commit_bytes: commitment_bytes.len(),
            open_bytes: proof_bytes.len(),
            total_bytes,
            total_kib: total_bytes as f64 / 1024.0,
            peak_rss_after_commit_mib,
            peak_rss_after_open_mib,
            peak_rss_after_verify_mib,
            peak_rss_total_mib,
            derive_ms: derive_time.as_secs_f64() * 1000.0,
            commit_total_ms: cm_m.total_ms,
            commit_encoding_ms: cm_m.encoding_ms,
            commit_merkle_ms: cm_m.merkle_ms,
            commit_initial_eval_ms: cm_m.initial_eval_ms,
            open_total_ms: open_m.total_ms,
            open_folds_ms: open_m.folds_ms,
            open_sumcheck_ms: open_m.sumcheck_ms,
            open_reencoding_ms: open_m.reencoding_ms,
            open_reencoding_ntt_ms: open_m.reencoding_ntt_ms,
            open_reencoding_merkle_ms: open_m.reencoding_merkle_ms,
            open_reencoding_eval_ms: open_m.reencoding_eval_ms,
            open_multiproof_ms: open_m.multiproof_ms,
            prover_total_ms: cm_m.total_ms + open_m.total_ms,
            verify_avg_total_ms: avg_verify_ms,
            verify_avg_parse_transcript_ms: sum_parse_ms / reps as f64,
            verify_avg_merkle_ms: sum_merkle_ms / reps as f64,
            verify_avg_domain_ops_ms: sum_domain_ms / reps as f64,
            verify_merkle_leaf_hashes: vm.merkle_leaf_hashes,
            verify_merkle_internal_hashes: vm.merkle_internal_hashes,
            verify_merkle_nodes: vm.merkle_total_nodes,
            verify_merkle_perms: vm.merkle_total_perms,
            verify_fs_hashes: vm.fs_hash_calls,
            verify_fs_perms: vm.fs_perms,
            verify_total_hashes: vm.total_verifier_hashes,
            verify_total_perms: vm.total_verifier_perms,
            unique_leaves_per_block: vm.unique_leaves_per_block,
            siblings_per_block: vm.siblings_per_block,
            prover_fs_requests: cm_m.commit_fs_requests + open_m.open_fs_requests,
            prover_compressed_draws: open_m.total_compressed_draws,
            prover_shift_bits: open_m.total_shift_bits,
            prover_final_round_index: open_m.final_round_index,
            prover_final_link_hex: open_m.final_link_hex,
            verify_fs_requests: vm.fs_requests,
            verify_compressed_draws: vm.total_compressed_draws,
            verify_shift_bits: vm.total_shift_bits,
            verify_final_round_index: vm.final_round_index,
            verify_final_link_hex: vm.final_link_hex,
            transcript_sync_ok,
        };
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .unwrap_or_else(|e| panic!("failed to create {}: {e}", parent.display()));
        }
        let json = serde_json::to_string_pretty(&summary).expect("serialize summary JSON");
        fs::write(out_path, format!("{json}\n"))
            .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
        println!("Saved JSON:    {}", out_path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn cli_profile_selection_and_vm_hwm() {
        let profiles = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/parameters.json");
        for (slug, expected_name) in [
            ("sift", "Sift"),
            ("sift-star", "Sift*"),
            ("canopy", "Sift* with Canopy"),
        ] {
            let args = Args::try_parse_from([
                "main",
                "--profiles",
                profiles.to_str().unwrap(),
                "--variant",
                slug,
                "-d",
                "20",
                "-r",
                "1",
                "-f",
                "Goldilocks2",
                "--hash",
                "Blake3",
            ])
            .expect("CLI args must parse");
            let plan = select_plan(&args);
            assert_eq!(plan.variant_name.as_deref(), Some(expected_name));
            assert!(plan.authenticated_shift_fs);
            assert_eq!(plan.canopy.is_some(), slug == "canopy");
        }
        #[cfg(target_os = "linux")]
        assert!(read_vm_hwm_mib() > 0.0);
    }
}

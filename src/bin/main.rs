//! Command-line demo: derive a Sift schedule, commit, open, and verify one multilinear evaluation.

use clap::Parser;
use serde::Serialize;
use sift::{
    DecodingRegime, Params, Plan, ProtocolConfig, RateSchedule,
    algebra::{
        field::{CUBIC_EXT_DEGREE, EXT_DEGREE, ExtField, F, K2, K3},
        poly::mle_f,
    },
    hash::{Blake3Backend, HashBackend, Sha3Backend},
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

    /// Optional path to an explicit JSON schedule file (overrides schedule derivation).
    #[arg(long = "plan")]
    plan_file: Option<PathBuf>,

    /// Optional Rayon worker thread count (effective when built with the `parallel` feature).
    #[arg(long = "threads")]
    threads: Option<usize>,

    /// Run verifier in parallel mode (effective when built with the `parallel` feature).
    #[arg(long = "parallel-verify", default_value_t = false)]
    parallel_verify: bool,

    /// Deterministic seed (decimal or 0x hex) used to generate the witness and evaluation point.
    #[arg(long = "seed", value_parser = parse_u64_seed, default_value = "0x51f7")]
    seed: u64,

    /// Optional path to write structured JSON metrics (timings, proof sizes, and verifier hashes).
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
    ext_degree: usize,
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
    threads: usize,
    parallel_verify: bool,
    verifier_reps: usize,
    seed: u64,
    analytic_total_kib: f64,
    commit_bytes: usize,
    open_bytes: usize,
    total_bytes: usize,
    total_kib: f64,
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
    verify_merkle_nodes: u64,
    verify_merkle_perms: u64,
    verify_fs_hashes: u64,
    verify_fs_perms: u64,
    verify_total_hashes: u64,
    verify_total_perms: u64,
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

fn select_plan(args: &Args) -> Plan {
    if let Some(path) = &args.plan_file {
        return Plan::from_json_file(path)
            .unwrap_or_else(|e| panic!("failed to load plan {}: {e}", path.display()));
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
        AvailableField::Goldilocks2 => Plan::derive(&params, EXT_DEGREE)
            .unwrap_or_else(|e| panic!("failed to derive Goldilocks2 plan: {e}")),
        AvailableField::Goldilocks3 => Plan::derive(&params, CUBIC_EXT_DEGREE)
            .unwrap_or_else(|e| panic!("failed to derive Goldilocks3 plan: {e}")),
        AvailableField::Auto => {
            let p2 = Plan::derive(&params, EXT_DEGREE).ok();
            let p3 = Plan::derive(&params, CUBIC_EXT_DEGREE).ok();
            match (p2, p3) {
                (Some(a), Some(b)) => {
                    if a.cost[0] <= b.cost[0] {
                        a
                    } else {
                        b
                    }
                }
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => panic!(
                    "no feasible schedule found over Goldilocks2 or Goldilocks3 for {params:?}"
                ),
            }
        }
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

fn deterministic_point<E: ExtField>(d: usize, seed: u64) -> Vec<E> {
    (0..d)
        .map(|i| {
            let mut limbs = [F::ZERO; CUBIC_EXT_DEGREE];
            for (k, limb) in limbs.iter_mut().take(E::DEGREE).enumerate() {
                let v = (i as u64 + 1)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add((k as u64 + 7).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                    ^ seed.rotate_left((k * 17 + i) as u32);
                *limb = F::from_u64(v);
            }
            E::from_base_limbs(&limbs[..E::DEGREE])
        })
        .collect()
}

fn run_sift<H: HashBackend, E: ExtField>(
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

    println!("=========================================");
    println!("Sift PCS (derived in {derive_time:.1?})");
    print!("{config}");
    println!("=========================================");

    let seed_mix = args.seed.wrapping_mul(0x94d0_49bb_1331_11eb);
    let witness: Vec<F> = (0..num_coeffs as u64)
        .map(|i| {
            F::from_u64(
                i.wrapping_mul(0x517c_c1b7_2722_0a95)
                    .wrapping_add(seed_mix)
                    .wrapping_add(1),
            )
        })
        .collect();
    let point: Vec<E> = deterministic_point(d, args.seed);
    let value = mle_f(&witness, &point);

    let (commitment, state, cm_m) = config.commit_with_metrics(witness).expect("commit failed");
    let commitment_bytes = commitment.to_bytes();

    let (_proof, proof_bytes, open_m) = config
        .open_with_metrics(&commitment, &state, &point, value)
        .expect("open failed");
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
            .verify_with_parallel(
                &commitment_bytes,
                &point,
                value,
                &proof_bytes,
                args.parallel_verify,
            )
            .expect("verify failed");
        sum_parse_ms += vm.parse_and_transcript_ms;
        sum_merkle_ms += vm.merkle_verify_ms;
        sum_domain_ms += vm.domain_ops_ms;
        last_verify = Some(vm);
    }
    let verify_elapsed = t_verify.elapsed();
    let vm = last_verify.expect("reps >= 1");
    let avg_verify_ms = (verify_elapsed.as_secs_f64() * 1000.0) / reps as f64;

    println!(
        "Verifier time: {:.2?} (avg over {reps} reps)",
        verify_elapsed / reps as u32
    );
    println!(
        "Verifier hash: {:.2}k ({})",
        vm.total_verifier_hashes as f64 / 1000.0,
        H::NAME,
    );

    if let Some(out_path) = &args.out_json {
        let summary = RunSummary {
            hash: H::NAME,
            ext_degree: plan_ref.ext,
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
            threads: active_threads(),
            parallel_verify: args.parallel_verify && cfg!(feature = "parallel"),
            verifier_reps: reps,
            seed: args.seed,
            analytic_total_kib: analytic.expected_total_kib,
            commit_bytes: commitment_bytes.len(),
            open_bytes: proof_bytes.len(),
            total_bytes,
            total_kib: total_bytes as f64 / 1024.0,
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
            verify_merkle_nodes: vm.merkle_total_nodes,
            verify_merkle_perms: vm.merkle_total_perms,
            verify_fs_hashes: vm.fs_hash_calls,
            verify_fs_perms: vm.fs_perms,
            verify_total_hashes: vm.total_verifier_hashes,
            verify_total_perms: vm.total_verifier_perms,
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

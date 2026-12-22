use clap::{Parser, Subcommand, ValueEnum};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use sift_code::field::{
    CUBIC_EXT_DEGREE, ExtField, F, GOLDILOCKS_P, K2, K3, verify_field_parameters,
};
use sift_code::hash::{Blake3Backend, HashBackend, Sha3Backend};
use sift_code::metrics::{BenchmarkRecord, median_f64, median_u64, peak_rss_kib};
use sift_code::pcs::{Commitment, PcsError, VerifyMetrics, commit_ext, open_ext, verify_bytes_ext};
use sift_code::plan::{
    CORE_CONFIGS, Plan, cap128_config_name, find_config_spec, load_all_plans, select_cap128_plan,
    select_cap128_plans_max_r, select_plan,
};
use sift_code::poly::mle_f;
use std::fmt::Write as FmtWrite;
use std::fs::{self, OpenOptions};
use std::io::Write as IoWrite;
use std::path::{Path, PathBuf};
use std::process::Command;

const REPORT_TITLE: &str = "Sift — Prototype Benchmark Report";
const CAP128_REPORT_TITLE: &str = "Sift — Cap128 Benchmark Report";
const DEFAULT_PROVENANCE_NOTE: &str = "Benchmark records were generated from the recorded benchmark-run branch, commit, and tree; subsequent documentation, comment, or metadata-only updates leave protocol code and numeric records unchanged.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum HashArg {
    Sha3,
    Blake3,
}

impl HashArg {
    const fn cli_str(self) -> &'static str {
        match self {
            HashArg::Sha3 => "sha3",
            HashArg::Blake3 => "blake3",
        }
    }

    const fn backend_name(self) -> &'static str {
        match self {
            HashArg::Sha3 => Sha3Backend::NAME,
            HashArg::Blake3 => Blake3Backend::NAME,
        }
    }
}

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

/// Deterministic, distinct fixed seed for a given `(plan, rep)` pair.
/// Independent of subset/filter ordering so every point always maps to the same fixed seeds.
fn cap128_default_seed(plan: &Plan, rep: usize) -> u64 {
    0x51f7_0000_0000_0000u64
        | ((plan.d as u64 & 0xff) << 24)
        | ((plan.r as u64 & 0xff) << 16)
        | ((plan.ext as u64 & 0xff) << 8)
        | ((rep as u64 + 1) & 0xff)
}

#[derive(Parser)]
#[command(
    name = "bench_runner",
    about = "Reproducible benchmark runner for Sift"
)]
struct Cli {
    /// Path to plans JSON file (repro/data/plans.json or repro/data/cap128.json).
    #[arg(long, default_value = "repro/data/plans.json")]
    plans: PathBuf,

    /// Optional path to cap128.json (overrides --plans and enables cap128 plan lookup).
    #[arg(long)]
    cap128: Option<PathBuf>,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run a single configuration in this process (for clean, unpolluted per-config Peak RSS).
    Single {
        #[arg(long)]
        config: String,
        #[arg(long, value_enum, default_value = "sha3")]
        hash: HashArg,
        #[arg(long, default_value_t = 32)]
        prover_threads: usize,
        #[arg(long, default_value_t = 3)]
        reps: usize,
        #[arg(long, value_parser = parse_u64_seed, default_value = "0x5eed2026")]
        seed: u64,
        #[arg(long)]
        out_json: Option<PathBuf>,
        /// Allow overwriting an existing --out-json file (disabled by default to protect results).
        #[arg(long, default_value_t = false)]
        overwrite: bool,
    },
    /// Run the legacy benchmark suite by spawning a fresh isolated subprocess per configuration
    /// so every Peak RSS measurement is unpolluted, and aggregate JSON/CSV/Markdown reports.
    Suite {
        /// Output directory for JSON, CSV, and Markdown reports (defaults outside tracked results/).
        #[arg(long, default_value = "target/bench-legacy-out")]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 3)]
        reps: usize,
        /// Also measure 1-thread Commit/Open for 1T vs 32T prover comparison.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        include_1t_prover: bool,
        /// Also measure BLAKE3 comparison on all selected configurations at 32T.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        include_blake3: bool,
        /// Optional single hash backend override (runs only this hash at --prover-threads).
        #[arg(long, value_enum)]
        hash: Option<HashArg>,
        /// Prover thread count used with --hash single-backend mode.
        #[arg(long, default_value_t = 32)]
        prover_threads: usize,
        /// Optional max initial rate exponent filter for cap128 plans (e.g. --max-r 2).
        #[arg(long)]
        max_r: Option<usize>,
        /// Optional list of specific config names (defaults to all CORE_CONFIGS or cap128 plans).
        #[arg(long)]
        configs: Vec<String>,
        /// Allow overwriting existing output files in --out-dir.
        #[arg(long, default_value_t = false)]
        overwrite: bool,
    },
    /// Run cap128 configurations sequentially with EVERY repetition in its own fresh isolated
    /// subprocess, distinct fixed seeds per point, strict no-overwrite protection, and resumable
    /// execution from completed successful repetitions.
    Cap128Batch {
        /// Output directory for raw per-rep JSONs and aggregated JSON/CSV/Markdown reports.
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, value_enum, default_value = "blake3")]
        hash: HashArg,
        #[arg(long, default_value_t = 32)]
        prover_threads: usize,
        /// Maximum initial rate exponent r to include when --configs is empty (2 selects R0 in {1/2, 1/4}).
        #[arg(long, default_value_t = 2)]
        max_r: usize,
        /// Number of independent sequential repetitions per point.
        #[arg(long, default_value_t = 3)]
        reps: usize,
        /// Optional explicit fixed seeds (one per repetition, e.g. --seeds 0x1,0x2,0x3).
        #[arg(long, value_delimiter = ',', value_parser = parse_u64_seed)]
        seeds: Vec<u64>,
        /// Optional subset of cap128 config names (e.g. cap128_m20_r2_e2 cap128_m22_r2_e3).
        #[arg(long)]
        configs: Vec<String>,
        /// Resume from existing verified successful per-rep JSON files without overwriting them.
        #[arg(long, default_value_t = false)]
        resume: bool,
        /// Print the exact execution plan and commands without running any benchmark subprocesses.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },
}

fn rand_f(rng: &mut ChaCha20Rng) -> F {
    loop {
        let v = rng.next_u64();
        if v < GOLDILOCKS_P {
            return F::new_canonical(v).unwrap();
        }
    }
}

fn rand_ext<E: ExtField>(rng: &mut ChaCha20Rng) -> E {
    let mut limbs = [F::ZERO; CUBIC_EXT_DEGREE];
    for limb in &mut limbs[..E::DEGREE] {
        *limb = rand_f(rng);
    }
    E::from_base_limbs(&limbs[..E::DEGREE])
}

fn median_combined_prover_ms(commit_ms: &[f64], open_ms: &[f64]) -> f64 {
    assert_eq!(commit_ms.len(), open_ms.len());
    let per_rep_totals: Vec<f64> = commit_ms
        .iter()
        .zip(open_ms.iter())
        .map(|(&c, &o)| c + o)
        .collect();
    median_f64(&per_rep_totals)
}

fn resolve_measured_commit_bytes(
    commit_bytes_per_rep: &[usize],
    analytic_expected_commit_bytes: usize,
) -> Result<usize, String> {
    let Some(&first) = commit_bytes_per_rep.first() else {
        return Err("no commitment length measurements recorded".to_string());
    };
    if let Some(&mismatch) = commit_bytes_per_rep.iter().find(|&&len| len != first) {
        return Err(format!(
            "inconsistent measured commitment bytes across repetitions: {first} vs {mismatch}"
        ));
    }
    if first != analytic_expected_commit_bytes {
        return Err(format!(
            "measured commitment bytes ({first}) != analytic.expected_commit_bytes ({analytic_expected_commit_bytes})"
        ));
    }
    Ok(first)
}

fn write_file_atomic(
    path: &Path,
    contents: &str,
    allow_overwrite: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if !allow_overwrite && path.exists() {
        return Err(format!(
            "refusing to overwrite existing file {} (remove it, pick a new output path, or pass --overwrite / --resume)",
            path.display()
        )
        .into());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("output");
    let pid = std::process::id();
    let mut attempt = 0u32;
    let tmp_path = loop {
        let candidate = path.with_file_name(format!(".{file_name}.tmp.{pid}.{attempt}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(mut f) => {
                f.write_all(contents.as_bytes())?;
                f.sync_all()?;
                break candidate;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                attempt = attempt.wrapping_add(1);
                continue;
            }
            Err(e) => return Err(e.into()),
        }
    };

    if allow_overwrite {
        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e.into());
        }
    } else {
        match fs::hard_link(&tmp_path, path) {
            Ok(()) => {
                let _ = fs::remove_file(&tmp_path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let _ = fs::remove_file(&tmp_path);
                return Err(
                    format!("refusing to overwrite existing file {}", path.display()).into(),
                );
            }
            Err(_) => {
                if path.exists() {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(
                        format!("refusing to overwrite existing file {}", path.display()).into(),
                    );
                }
                if let Err(e) = fs::rename(&tmp_path, path) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(e.into());
                }
            }
        }
    }
    Ok(())
}

fn is_cap128_plan_list(plans: &[Plan]) -> bool {
    !plans.is_empty() && plans.iter().all(|p| p.policy.as_deref() == Some("cap128"))
}

fn resolve_single_plan(
    plans_path: &Path,
    cap128_mode: bool,
    config: &str,
) -> Result<(Plan, String, bool), Box<dyn std::error::Error>> {
    let plans = load_all_plans(plans_path)?;
    let use_cap128 = cap128_mode || config.starts_with("cap128_") || is_cap128_plan_list(&plans);
    if use_cap128 {
        let plan = select_cap128_plan(&plans, config)?;
        let is_core = plan.r <= 2;
        Ok((plan, config.to_string(), is_core))
    } else {
        let spec =
            find_config_spec(config).ok_or_else(|| format!("unknown config name '{config}'"))?;
        let plan = select_plan(&plans, spec)?;
        Ok((plan, spec.name.to_string(), spec.is_core))
    }
}

fn run_single_plan(
    plan: &Plan,
    config_name: &str,
    is_core: bool,
    hash: HashArg,
    prover_threads: usize,
    reps: usize,
    seed: u64,
) -> Result<BenchmarkRecord, Box<dyn std::error::Error>> {
    match (hash, plan.ext) {
        (HashArg::Sha3, 2) => run_single_typed::<Sha3Backend, K2>(
            plan,
            config_name,
            is_core,
            prover_threads,
            reps,
            seed,
        ),
        (HashArg::Sha3, 3) => run_single_typed::<Sha3Backend, K3>(
            plan,
            config_name,
            is_core,
            prover_threads,
            reps,
            seed,
        ),
        (HashArg::Blake3, 2) => run_single_typed::<Blake3Backend, K2>(
            plan,
            config_name,
            is_core,
            prover_threads,
            reps,
            seed,
        ),
        (HashArg::Blake3, 3) => run_single_typed::<Blake3Backend, K3>(
            plan,
            config_name,
            is_core,
            prover_threads,
            reps,
            seed,
        ),
        (_, ext) => Err(format!("unsupported extension degree {ext} (expected 2 or 3)").into()),
    }
}

const VERIFY_CPU_WARM_MS: u64 = 40;
const VERIFY_WARMUP_ITERS: usize = 5;
const VERIFY_SAMPLE_ITERS: usize = 11;

fn warm_cpu_slice(duration_ms: u64) {
    let t = std::time::Instant::now();
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    while t.elapsed() < std::time::Duration::from_millis(duration_ms) {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
    }
    std::hint::black_box(x);
}

/// Measure steady-state verification time (median-by-total over `VERIFY_SAMPLE_ITERS` after
/// untimed warmups) so `schedutil` frequency scaling and cold thread wakeup do not skew 1T vs 32T.
fn measure_verify_steady_state<H: HashBackend, E: ExtField>(
    plan: &Plan,
    cm_bytes: &[u8],
    z: &[E],
    y: E,
    proof_bytes: &[u8],
    parallel: bool,
) -> Result<VerifyMetrics, PcsError> {
    for _ in 0..VERIFY_WARMUP_ITERS {
        let _ = verify_bytes_ext::<H, E>(plan, cm_bytes, z, y, proof_bytes, parallel)?;
    }
    let mut samples = Vec::with_capacity(VERIFY_SAMPLE_ITERS);
    for _ in 0..VERIFY_SAMPLE_ITERS {
        samples.push(verify_bytes_ext::<H, E>(
            plan,
            cm_bytes,
            z,
            y,
            proof_bytes,
            parallel,
        )?);
    }
    samples.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
    Ok(samples.swap_remove(samples.len() / 2))
}

fn run_single_typed<H: HashBackend, E: ExtField>(
    plan: &Plan,
    config_name: &str,
    is_core: bool,
    prover_threads: usize,
    reps: usize,
    seed: u64,
) -> Result<BenchmarkRecord, Box<dyn std::error::Error>> {
    if reps == 0 {
        return Err("reps must be at least 1".into());
    }
    verify_field_parameters()?;
    plan.validate()?;
    let analytic = plan.analytic_summary()?;

    let expected_draws = analytic.computed_field_draws[1];
    if plan.field_draws != [0, 0] && plan.field_draws != analytic.computed_field_draws {
        return Err(format!(
            "plan.field_draws {:?} != analytic.computed_field_draws {:?}",
            plan.field_draws, analytic.computed_field_draws
        )
        .into());
    }

    let prover_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(prover_threads)
        .build()?;
    // Reuse `prover_pool` for 32T verification when `prover_threads == 32` to avoid holding
    // 64 OS threads on a 32-core affinity mask.
    let dedicated_verify32_pool = if prover_threads == 32 {
        None
    } else {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(32).build()?;
        pool.broadcast(|_| {});
        Some(pool)
    };
    let verify32_pool = dedicated_verify32_pool.as_ref().unwrap_or(&prover_pool);
    // Wake worker threads once so one-time OS thread creation does not skew timed sections.
    prover_pool.broadcast(|_| {});

    let mut commit_total = Vec::with_capacity(reps);
    let mut commit_enc = Vec::with_capacity(reps);
    let mut commit_mk = Vec::with_capacity(reps);
    let mut commit_ev = Vec::with_capacity(reps);

    let mut open_total = Vec::with_capacity(reps);
    let mut open_folds = Vec::with_capacity(reps);
    let mut open_sc = Vec::with_capacity(reps);
    let mut open_reenc = Vec::with_capacity(reps);
    let mut open_reenc_ntt = Vec::with_capacity(reps);
    let mut open_reenc_mk = Vec::with_capacity(reps);
    let mut open_reenc_ev = Vec::with_capacity(reps);
    let mut open_mp = Vec::with_capacity(reps);
    let mut prover_totals = Vec::with_capacity(reps);

    let mut v1_total = Vec::with_capacity(reps);
    let mut v1_parse = Vec::with_capacity(reps);
    let mut v1_mk = Vec::with_capacity(reps);
    let mut v1_dom = Vec::with_capacity(reps);

    let mut v32_total = Vec::with_capacity(reps);
    let mut v32_parse = Vec::with_capacity(reps);
    let mut v32_mk = Vec::with_capacity(reps);
    let mut v32_dom = Vec::with_capacity(reps);

    let mut raw_seeds = Vec::with_capacity(reps);
    let mut commit_bytes_all = Vec::with_capacity(reps);
    let mut open_bytes_all = Vec::with_capacity(reps);
    let mut total_bytes_all = Vec::with_capacity(reps);
    let mut v_mk_nodes = Vec::with_capacity(reps);
    let mut v_mk_perms = Vec::with_capacity(reps);
    let mut v_fs_hashes = Vec::with_capacity(reps);
    let mut v_fs_perms = Vec::with_capacity(reps);
    let mut v_tot_hashes = Vec::with_capacity(reps);
    let mut v_tot_perms = Vec::with_capacity(reps);

    let mut raw_completeness_ok = Vec::with_capacity(reps);
    let mut raw_transcript_sync_ok = Vec::with_capacity(reps);
    let mut raw_proof_parse_ok = Vec::with_capacity(reps);

    let mut completeness_ok = true;
    let mut transcript_sync_ok = true;
    let mut proof_parse_ok = true;
    let mut peak_rss_after_commit_mib = 0.0f64;

    for rep in 0..reps {
        let rep_seed = seed.wrapping_add((rep as u64).wrapping_mul(0x9e37_79b9));
        raw_seeds.push(rep_seed);
        let mut rng = ChaCha20Rng::seed_from_u64(rep_seed);
        let msg: Vec<F> = (0..(1usize << plan.d)).map(|_| rand_f(&mut rng)).collect();
        let z: Vec<E> = (0..plan.d).map(|_| rand_ext::<E>(&mut rng)).collect();
        let y = prover_pool.install(|| mle_f(&msg, &z));

        let (cm, st, cm_m) = prover_pool.install(|| commit_ext::<H, E>(plan, msg))?;
        if rep == 0 {
            peak_rss_after_commit_mib = peak_rss_kib() as f64 / 1024.0;
        }
        let cm_bytes = cm.to_bytes();
        let cm_len = cm_bytes.len();
        let mut rep_parse_ok = true;
        if cm_len != Commitment::<E>::expected_bytes_ext(plan)
            || cm_len != analytic.expected_commit_bytes
        {
            rep_parse_ok = false;
        }

        let (_proof, proof_bytes, op_m) =
            prover_pool.install(|| open_ext::<H, E>(&cm, &st, &z, y))?;
        // Free ProverState before verifier timing so memory is clean.
        drop(st);
        if proof_bytes.len() != op_m.proof_bytes
            || cm_len + proof_bytes.len() != op_m.total_comm_bytes
        {
            rep_parse_ok = false;
        }

        warm_cpu_slice(VERIFY_CPU_WARM_MS);
        let v1_m =
            measure_verify_steady_state::<H, E>(plan, &cm_bytes, &z, y, &proof_bytes, false)?;
        verify32_pool.broadcast(|_| warm_cpu_slice(VERIFY_CPU_WARM_MS));
        let v32_m = verify32_pool.install(|| {
            measure_verify_steady_state::<H, E>(plan, &cm_bytes, &z, y, &proof_bytes, true)
        })?;

        let rep_sync_ok = v1_m.final_link_hex == op_m.final_link_hex
            && v1_m.final_round_index == op_m.final_round_index
            && v1_m.final_link_hex == v32_m.final_link_hex
            && v1_m.fs_requests == cm_m.commit_fs_requests + op_m.open_fs_requests
            && v1_m.total_compressed_draws == expected_draws;
        let rep_comp_ok = v1_m.merkle_total_nodes == v32_m.merkle_total_nodes;

        if !rep_parse_ok {
            proof_parse_ok = false;
        }
        if !rep_sync_ok {
            transcript_sync_ok = false;
        }
        if !rep_comp_ok {
            completeness_ok = false;
        }
        raw_completeness_ok.push(rep_comp_ok);
        raw_transcript_sync_ok.push(rep_sync_ok);
        raw_proof_parse_ok.push(rep_parse_ok);

        commit_total.push(cm_m.total_ms);
        commit_enc.push(cm_m.encoding_ms);
        commit_mk.push(cm_m.merkle_ms);
        commit_ev.push(cm_m.initial_eval_ms);

        open_total.push(op_m.total_ms);
        open_folds.push(op_m.folds_ms);
        open_sc.push(op_m.sumcheck_ms);
        open_reenc.push(op_m.reencoding_ms);
        open_reenc_ntt.push(op_m.reencoding_ntt_ms);
        open_reenc_mk.push(op_m.reencoding_merkle_ms);
        open_reenc_ev.push(op_m.reencoding_eval_ms);
        open_mp.push(op_m.multiproof_ms);
        prover_totals.push(cm_m.total_ms + op_m.total_ms);

        v1_total.push(v1_m.total_ms);
        v1_parse.push(v1_m.parse_and_transcript_ms);
        v1_mk.push(v1_m.merkle_verify_ms);
        v1_dom.push(v1_m.domain_ops_ms);

        v32_total.push(v32_m.total_ms);
        v32_parse.push(v32_m.parse_and_transcript_ms);
        v32_mk.push(v32_m.merkle_verify_ms);
        v32_dom.push(v32_m.domain_ops_ms);

        commit_bytes_all.push(cm_len);
        open_bytes_all.push(proof_bytes.len() as u64);
        total_bytes_all.push((cm_len + proof_bytes.len()) as u64);
        v_mk_nodes.push(v1_m.merkle_total_nodes);
        v_mk_perms.push(v1_m.merkle_total_perms);
        v_fs_hashes.push(v1_m.fs_hash_calls);
        v_fs_perms.push(v1_m.fs_perms);
        v_tot_hashes.push(v1_m.total_verifier_hashes);
        v_tot_perms.push(v1_m.total_verifier_perms);
    }

    let peak_rss_total_mib = peak_rss_kib() as f64 / 1024.0;
    let commit_med = median_f64(&commit_total);
    let open_med = median_f64(&open_total);
    let prover_med = median_combined_prover_ms(&commit_total, &open_total);
    let measured_commit_bytes =
        resolve_measured_commit_bytes(&commit_bytes_all, analytic.expected_commit_bytes)?;
    let total_bytes_med = median_u64(&total_bytes_all);
    let open_bytes_med = median_u64(&open_bytes_all);
    let tot_hashes_med = median_u64(&v_tot_hashes);
    let tot_perms_med = median_u64(&v_tot_perms);

    Ok(BenchmarkRecord {
        config_name: config_name.to_string(),
        is_core,
        hash_backend: H::NAME.to_string(),
        prover_threads,
        reps,
        mode: plan.mode.clone(),
        d: plan.d,
        r0_den: 1usize << plan.r,
        shrink: plan.shrink,
        allow_large_lists: plan.allow_large_lists,
        pow_bits: 0,
        security_bits_analytic: plan.security,

        ext_degree: plan.ext,
        target: plan.target,
        g: plan.g,
        z: plan.z,
        policy: plan.policy.clone(),
        r_schedule: plan.r_schedule_string(),
        b_schedule: plan.b_schedule_string(),
        logn_schedule: plan.logn_schedule_string(),
        first_radius_pct: plan.first_radius_pct(),
        seed: if reps == 1 { Some(seed) } else { None },

        analytic_total_kib: analytic.expected_total_kib,
        analytic_commit_bytes: analytic.expected_commit_bytes,
        analytic_open_kib: analytic.expected_open_kib,
        analytic_tree_nodes: analytic.expected_tree_nodes,
        analytic_tree_perms: analytic.expected_tree_perms,
        analytic_init_table_mib: analytic.analytic_init_table_bytes as f64 / (1024.0 * 1024.0),
        analytic_peak_ext_table_mib: analytic.analytic_peak_ext_table_bytes as f64
            / (1024.0 * 1024.0),
        analytic_compressed_draws: expected_draws,

        measured_commit_bytes,
        measured_open_bytes_median: open_bytes_med,
        measured_total_bytes_median: total_bytes_med,
        measured_total_kib_median: total_bytes_med as f64 / 1024.0,
        completeness_ok,
        transcript_sync_ok,
        proof_parse_ok,

        commit_total_ms: commit_med,
        commit_encoding_ms: median_f64(&commit_enc),
        commit_merkle_ms: median_f64(&commit_mk),
        commit_initial_eval_ms: median_f64(&commit_ev),

        open_total_ms: open_med,
        open_folds_ms: median_f64(&open_folds),
        open_sumcheck_ms: median_f64(&open_sc),
        open_reencoding_ms: median_f64(&open_reenc),
        open_reencoding_ntt_ms: median_f64(&open_reenc_ntt),
        open_reencoding_merkle_ms: median_f64(&open_reenc_mk),
        open_reencoding_eval_ms: median_f64(&open_reenc_ev),
        open_multiproof_ms: median_f64(&open_mp),

        prover_commit_plus_open_ms: prover_med,

        verify_1t_total_ms: median_f64(&v1_total),
        verify_1t_parse_transcript_ms: median_f64(&v1_parse),
        verify_1t_merkle_ms: median_f64(&v1_mk),
        verify_1t_domain_ops_ms: median_f64(&v1_dom),

        verify_32t_total_ms: median_f64(&v32_total),
        verify_32t_parse_transcript_ms: median_f64(&v32_parse),
        verify_32t_merkle_ms: median_f64(&v32_mk),
        verify_32t_domain_ops_ms: median_f64(&v32_dom),

        verify_merkle_nodes_median: median_u64(&v_mk_nodes),
        verify_merkle_perms_median: median_u64(&v_mk_perms),
        verify_fs_hash_calls_median: median_u64(&v_fs_hashes),
        verify_fs_perms_median: median_u64(&v_fs_perms),
        verify_total_hashes_median: tot_hashes_med,
        verify_total_perms_median: tot_perms_med,
        verify_hashes_x1e3: tot_hashes_med as f64 / 1000.0,
        verify_perms_x1e3: tot_perms_med as f64 / 1000.0,

        peak_rss_after_commit_mib,
        peak_rss_total_mib,

        raw_commit_ms: commit_total,
        raw_open_ms: open_total,
        raw_verify_1t_ms: v1_total,
        raw_verify_32t_ms: v32_total,
        raw_total_bytes: total_bytes_all,

        raw_seeds,
        raw_commit_bytes: commit_bytes_all,
        raw_open_bytes: open_bytes_all,
        raw_commit_encoding_ms: commit_enc,
        raw_commit_merkle_ms: commit_mk,
        raw_commit_initial_eval_ms: commit_ev,
        raw_open_folds_ms: open_folds,
        raw_open_sumcheck_ms: open_sc,
        raw_open_reencoding_ms: open_reenc,
        raw_open_reencoding_ntt_ms: open_reenc_ntt,
        raw_open_reencoding_merkle_ms: open_reenc_mk,
        raw_open_reencoding_eval_ms: open_reenc_ev,
        raw_open_multiproof_ms: open_mp,
        raw_prover_total_ms: prover_totals,
        raw_verify_1t_parse_transcript_ms: v1_parse,
        raw_verify_1t_merkle_ms: v1_mk,
        raw_verify_1t_domain_ops_ms: v1_dom,
        raw_verify_32t_parse_transcript_ms: v32_parse,
        raw_verify_32t_merkle_ms: v32_mk,
        raw_verify_32t_domain_ops_ms: v32_dom,
        raw_peak_rss_after_commit_mib: vec![peak_rss_after_commit_mib],
        raw_peak_rss_total_mib: vec![peak_rss_total_mib],
        raw_completeness_ok,
        raw_transcript_sync_ok,
        raw_proof_parse_ok,
    })
}

/// Validate a single-repetition raw JSON record for resume reuse.
fn validate_resume_rep_record(
    rec: &BenchmarkRecord,
    expected_config: &str,
    expected_hash_name: &str,
    expected_threads: usize,
    expected_seed: u64,
    path: &Path,
) -> Result<(), String> {
    if rec.config_name != expected_config {
        return Err(format!(
            "{}: config_name mismatch ('{}' != '{}')",
            path.display(),
            rec.config_name,
            expected_config
        ));
    }
    if rec.hash_backend != expected_hash_name {
        return Err(format!(
            "{}: hash_backend mismatch ('{}' != '{}')",
            path.display(),
            rec.hash_backend,
            expected_hash_name
        ));
    }
    if rec.prover_threads != expected_threads {
        return Err(format!(
            "{}: prover_threads mismatch ({} != {})",
            path.display(),
            rec.prover_threads,
            expected_threads
        ));
    }
    if rec.reps != 1 {
        return Err(format!(
            "{}: expected single-rep file (reps == 1), got reps == {}",
            path.display(),
            rec.reps
        ));
    }
    if rec.seed != Some(expected_seed) {
        return Err(format!(
            "{}: seed mismatch ({:?} != Some(0x{:016x}))",
            path.display(),
            rec.seed,
            expected_seed
        ));
    }
    if !rec.completeness_ok || !rec.transcript_sync_ok || !rec.proof_parse_ok {
        return Err(format!(
            "{}: previous repetition did not pass verification checks (ok={}/{}/{})",
            path.display(),
            rec.completeness_ok,
            rec.transcript_sync_ok,
            rec.proof_parse_ok
        ));
    }
    Ok(())
}

/// Aggregate multiple single-shot per-process `BenchmarkRecord`s (`reps == 1` each) into one
/// median record preserving all raw per-repetition arrays, timing breakdowns, RSS, and statuses.
fn aggregate_rep_records(rep_records: &[BenchmarkRecord]) -> Result<BenchmarkRecord, String> {
    let Some(first) = rep_records.first() else {
        return Err("cannot aggregate empty repetition list".to_string());
    };
    for (idx, r) in rep_records.iter().enumerate() {
        if r.reps != 1 {
            return Err(format!(
                "rep {idx} ({}) has reps={} (expected 1)",
                r.config_name, r.reps
            ));
        }
        if r.config_name != first.config_name
            || r.hash_backend != first.hash_backend
            || r.prover_threads != first.prover_threads
            || r.ext_degree != first.ext_degree
            || r.d != first.d
            || r.r0_den != first.r0_den
            || r.target != first.target
            || r.g != first.g
            || r.z != first.z
        {
            return Err(format!(
                "rep {idx} metadata disagrees with rep 0 for {}",
                first.config_name
            ));
        }
    }

    let reps = rep_records.len();
    let raw_seeds: Vec<u64> = rep_records
        .iter()
        .map(|r| r.seed.or_else(|| r.raw_seeds.first().copied()).unwrap_or(0))
        .collect();
    let raw_commit_bytes: Vec<usize> = rep_records
        .iter()
        .map(|r| r.measured_commit_bytes)
        .collect();
    let raw_open_bytes: Vec<u64> = rep_records
        .iter()
        .map(|r| r.measured_open_bytes_median)
        .collect();
    let raw_total_bytes: Vec<u64> = rep_records
        .iter()
        .map(|r| r.measured_total_bytes_median)
        .collect();

    let raw_commit_ms: Vec<f64> = rep_records.iter().map(|r| r.commit_total_ms).collect();
    let raw_commit_encoding_ms: Vec<f64> =
        rep_records.iter().map(|r| r.commit_encoding_ms).collect();
    let raw_commit_merkle_ms: Vec<f64> = rep_records.iter().map(|r| r.commit_merkle_ms).collect();
    let raw_commit_initial_eval_ms: Vec<f64> = rep_records
        .iter()
        .map(|r| r.commit_initial_eval_ms)
        .collect();

    let raw_open_ms: Vec<f64> = rep_records.iter().map(|r| r.open_total_ms).collect();
    let raw_open_folds_ms: Vec<f64> = rep_records.iter().map(|r| r.open_folds_ms).collect();
    let raw_open_sumcheck_ms: Vec<f64> = rep_records.iter().map(|r| r.open_sumcheck_ms).collect();
    let raw_open_reencoding_ms: Vec<f64> =
        rep_records.iter().map(|r| r.open_reencoding_ms).collect();
    let raw_open_reencoding_ntt_ms: Vec<f64> = rep_records
        .iter()
        .map(|r| r.open_reencoding_ntt_ms)
        .collect();
    let raw_open_reencoding_merkle_ms: Vec<f64> = rep_records
        .iter()
        .map(|r| r.open_reencoding_merkle_ms)
        .collect();
    let raw_open_reencoding_eval_ms: Vec<f64> = rep_records
        .iter()
        .map(|r| r.open_reencoding_eval_ms)
        .collect();
    let raw_open_multiproof_ms: Vec<f64> =
        rep_records.iter().map(|r| r.open_multiproof_ms).collect();
    let raw_prover_total_ms: Vec<f64> = rep_records
        .iter()
        .map(|r| r.commit_total_ms + r.open_total_ms)
        .collect();

    let raw_verify_1t_ms: Vec<f64> = rep_records.iter().map(|r| r.verify_1t_total_ms).collect();
    let raw_verify_1t_parse_transcript_ms: Vec<f64> = rep_records
        .iter()
        .map(|r| r.verify_1t_parse_transcript_ms)
        .collect();
    let raw_verify_1t_merkle_ms: Vec<f64> =
        rep_records.iter().map(|r| r.verify_1t_merkle_ms).collect();
    let raw_verify_1t_domain_ops_ms: Vec<f64> = rep_records
        .iter()
        .map(|r| r.verify_1t_domain_ops_ms)
        .collect();

    let raw_verify_32t_ms: Vec<f64> = rep_records.iter().map(|r| r.verify_32t_total_ms).collect();
    let raw_verify_32t_parse_transcript_ms: Vec<f64> = rep_records
        .iter()
        .map(|r| r.verify_32t_parse_transcript_ms)
        .collect();
    let raw_verify_32t_merkle_ms: Vec<f64> =
        rep_records.iter().map(|r| r.verify_32t_merkle_ms).collect();
    let raw_verify_32t_domain_ops_ms: Vec<f64> = rep_records
        .iter()
        .map(|r| r.verify_32t_domain_ops_ms)
        .collect();

    let v_mk_nodes: Vec<u64> = rep_records
        .iter()
        .map(|r| r.verify_merkle_nodes_median)
        .collect();
    let v_mk_perms: Vec<u64> = rep_records
        .iter()
        .map(|r| r.verify_merkle_perms_median)
        .collect();
    let v_fs_hashes: Vec<u64> = rep_records
        .iter()
        .map(|r| r.verify_fs_hash_calls_median)
        .collect();
    let v_fs_perms: Vec<u64> = rep_records
        .iter()
        .map(|r| r.verify_fs_perms_median)
        .collect();
    let v_tot_hashes: Vec<u64> = rep_records
        .iter()
        .map(|r| r.verify_total_hashes_median)
        .collect();
    let v_tot_perms: Vec<u64> = rep_records
        .iter()
        .map(|r| r.verify_total_perms_median)
        .collect();

    let raw_peak_rss_after_commit_mib: Vec<f64> = rep_records
        .iter()
        .map(|r| r.peak_rss_after_commit_mib)
        .collect();
    let raw_peak_rss_total_mib: Vec<f64> =
        rep_records.iter().map(|r| r.peak_rss_total_mib).collect();
    let raw_completeness_ok: Vec<bool> = rep_records.iter().map(|r| r.completeness_ok).collect();
    let raw_transcript_sync_ok: Vec<bool> =
        rep_records.iter().map(|r| r.transcript_sync_ok).collect();
    let raw_proof_parse_ok: Vec<bool> = rep_records.iter().map(|r| r.proof_parse_ok).collect();

    let measured_commit_bytes =
        resolve_measured_commit_bytes(&raw_commit_bytes, first.analytic_commit_bytes)?;
    let open_bytes_med = median_u64(&raw_open_bytes);
    let total_bytes_med = median_u64(&raw_total_bytes);
    let tot_hashes_med = median_u64(&v_tot_hashes);
    let tot_perms_med = median_u64(&v_tot_perms);

    Ok(BenchmarkRecord {
        config_name: first.config_name.clone(),
        is_core: first.is_core,
        hash_backend: first.hash_backend.clone(),
        prover_threads: first.prover_threads,
        reps,
        mode: first.mode.clone(),
        d: first.d,
        r0_den: first.r0_den,
        shrink: first.shrink,
        allow_large_lists: first.allow_large_lists,
        pow_bits: first.pow_bits,
        security_bits_analytic: first.security_bits_analytic,

        ext_degree: first.ext_degree,
        target: first.target,
        g: first.g,
        z: first.z,
        policy: first.policy.clone(),
        r_schedule: first.r_schedule.clone(),
        b_schedule: first.b_schedule.clone(),
        logn_schedule: first.logn_schedule.clone(),
        first_radius_pct: first.first_radius_pct,
        seed: if reps == 1 {
            raw_seeds.first().copied()
        } else {
            None
        },

        analytic_total_kib: first.analytic_total_kib,
        analytic_commit_bytes: first.analytic_commit_bytes,
        analytic_open_kib: first.analytic_open_kib,
        analytic_tree_nodes: first.analytic_tree_nodes,
        analytic_tree_perms: first.analytic_tree_perms,
        analytic_init_table_mib: first.analytic_init_table_mib,
        analytic_peak_ext_table_mib: first.analytic_peak_ext_table_mib,
        analytic_compressed_draws: first.analytic_compressed_draws,

        measured_commit_bytes,
        measured_open_bytes_median: open_bytes_med,
        measured_total_bytes_median: total_bytes_med,
        measured_total_kib_median: total_bytes_med as f64 / 1024.0,
        completeness_ok: raw_completeness_ok.iter().all(|&b| b),
        transcript_sync_ok: raw_transcript_sync_ok.iter().all(|&b| b),
        proof_parse_ok: raw_proof_parse_ok.iter().all(|&b| b),

        commit_total_ms: median_f64(&raw_commit_ms),
        commit_encoding_ms: median_f64(&raw_commit_encoding_ms),
        commit_merkle_ms: median_f64(&raw_commit_merkle_ms),
        commit_initial_eval_ms: median_f64(&raw_commit_initial_eval_ms),

        open_total_ms: median_f64(&raw_open_ms),
        open_folds_ms: median_f64(&raw_open_folds_ms),
        open_sumcheck_ms: median_f64(&raw_open_sumcheck_ms),
        open_reencoding_ms: median_f64(&raw_open_reencoding_ms),
        open_reencoding_ntt_ms: median_f64(&raw_open_reencoding_ntt_ms),
        open_reencoding_merkle_ms: median_f64(&raw_open_reencoding_merkle_ms),
        open_reencoding_eval_ms: median_f64(&raw_open_reencoding_eval_ms),
        open_multiproof_ms: median_f64(&raw_open_multiproof_ms),

        prover_commit_plus_open_ms: median_combined_prover_ms(&raw_commit_ms, &raw_open_ms),

        verify_1t_total_ms: median_f64(&raw_verify_1t_ms),
        verify_1t_parse_transcript_ms: median_f64(&raw_verify_1t_parse_transcript_ms),
        verify_1t_merkle_ms: median_f64(&raw_verify_1t_merkle_ms),
        verify_1t_domain_ops_ms: median_f64(&raw_verify_1t_domain_ops_ms),

        verify_32t_total_ms: median_f64(&raw_verify_32t_ms),
        verify_32t_parse_transcript_ms: median_f64(&raw_verify_32t_parse_transcript_ms),
        verify_32t_merkle_ms: median_f64(&raw_verify_32t_merkle_ms),
        verify_32t_domain_ops_ms: median_f64(&raw_verify_32t_domain_ops_ms),

        verify_merkle_nodes_median: median_u64(&v_mk_nodes),
        verify_merkle_perms_median: median_u64(&v_mk_perms),
        verify_fs_hash_calls_median: median_u64(&v_fs_hashes),
        verify_fs_perms_median: median_u64(&v_fs_perms),
        verify_total_hashes_median: tot_hashes_med,
        verify_total_perms_median: tot_perms_med,
        verify_hashes_x1e3: tot_hashes_med as f64 / 1000.0,
        verify_perms_x1e3: tot_perms_med as f64 / 1000.0,

        peak_rss_after_commit_mib: median_f64(&raw_peak_rss_after_commit_mib),
        peak_rss_total_mib: median_f64(&raw_peak_rss_total_mib),

        raw_commit_ms,
        raw_open_ms,
        raw_verify_1t_ms,
        raw_verify_32t_ms,
        raw_total_bytes,

        raw_seeds,
        raw_commit_bytes,
        raw_open_bytes,
        raw_commit_encoding_ms,
        raw_commit_merkle_ms,
        raw_commit_initial_eval_ms,
        raw_open_folds_ms,
        raw_open_sumcheck_ms,
        raw_open_reencoding_ms,
        raw_open_reencoding_ntt_ms,
        raw_open_reencoding_merkle_ms,
        raw_open_reencoding_eval_ms,
        raw_open_multiproof_ms,
        raw_prover_total_ms,
        raw_verify_1t_parse_transcript_ms,
        raw_verify_1t_merkle_ms,
        raw_verify_1t_domain_ops_ms,
        raw_verify_32t_parse_transcript_ms,
        raw_verify_32t_merkle_ms,
        raw_verify_32t_domain_ops_ms,
        raw_peak_rss_after_commit_mib,
        raw_peak_rss_total_mib,
        raw_completeness_ok,
        raw_transcript_sync_ok,
        raw_proof_parse_ok,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SuiteReport {
    title: String,
    git_commit: String,
    git_tree: String,
    git_branch: String,
    provenance_note: String,
    rustc_version: String,
    cpu_model: String,
    pow_bits: u32,
    security_target: String,
    whir_comparison_note: String,
    records: Vec<BenchmarkRecord>,
}

fn capture_cmd_stdout(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .and_then(|o| {
            if o.status.success() {
                Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
            } else {
                None
            }
        })
        .unwrap_or_else(|| "unknown".to_string())
}

fn capture_git_stdout(args: &[&str]) -> String {
    let direct = capture_cmd_stdout("git", args);
    if direct != "unknown" {
        return direct;
    }
    let mut manifest_args = Vec::with_capacity(args.len() + 2);
    manifest_args.push("-C");
    manifest_args.push(env!("CARGO_MANIFEST_DIR"));
    manifest_args.extend_from_slice(args);
    capture_cmd_stdout("git", &manifest_args)
}

fn capture_git_metadata() -> (String, String, String) {
    let branch = capture_git_stdout(&["rev-parse", "--abbrev-ref", "HEAD"]);
    let commit = capture_git_stdout(&["rev-parse", "HEAD"]);
    let tree = capture_git_stdout(&["rev-parse", "HEAD^{tree}"]);
    (branch, commit, tree)
}

fn cpu_model_name() -> String {
    if let Ok(info) = fs::read_to_string("/proc/cpuinfo") {
        for line in info.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some((_, val)) = rest.split_once(':') {
                    return val.trim().to_string();
                }
            }
        }
    }
    "unknown".to_string()
}

fn write_csv(
    records: &[BenchmarkRecord],
    path: &Path,
    allow_overwrite: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut csv = String::new();
    writeln!(
        csv,
        "config,is_core,hash,prover_threads,reps,d,R0_den,shrink,local,pow_bits,\
analytic_total_kib,measured_total_kib,measured_commit_bytes,measured_open_bytes,\
analytic_init_mib,analytic_peak_ext_mib,peak_rss_commit_mib,peak_rss_total_mib,\
commit_total_ms,commit_encoding_ms,commit_merkle_ms,commit_initial_eval_ms,\
open_total_ms,open_folds_ms,open_sumcheck_ms,open_reencoding_ms,open_multiproof_ms,\
prover_total_ms,verify_1t_total_ms,verify_1t_parse_ms,verify_1t_merkle_ms,verify_1t_domain_ms,\
verify_32t_total_ms,verify_32t_parse_ms,verify_32t_merkle_ms,verify_32t_domain_ms,\
verify_merkle_nodes,verify_total_hashes,verify_hashes_x1e3,verify_merkle_perms,verify_total_perms,\
completeness_ok,transcript_sync_ok,proof_parse_ok"
    )?;
    for r in records {
        writeln!(
            csv,
            "{},{},{},{},{},{},{},{},{},{},\
{:.4},{:.4},{},{},\
{:.2},{:.2},{:.2},{:.2},\
{:.3},{:.3},{:.3},{:.3},\
{:.3},{:.3},{:.3},{:.3},{:.3},\
{:.3},{:.3},{:.3},{:.3},{:.3},\
{:.3},{:.3},{:.3},{:.3},\
{},{},{:.3},{},{},\
{},{},{}",
            r.config_name,
            r.is_core,
            r.hash_backend,
            r.prover_threads,
            r.reps,
            r.d,
            r.r0_den,
            r.shrink,
            r.allow_large_lists,
            r.pow_bits,
            r.analytic_total_kib,
            r.measured_total_kib_median,
            r.measured_commit_bytes,
            r.measured_open_bytes_median,
            r.analytic_init_table_mib,
            r.analytic_peak_ext_table_mib,
            r.peak_rss_after_commit_mib,
            r.peak_rss_total_mib,
            r.commit_total_ms,
            r.commit_encoding_ms,
            r.commit_merkle_ms,
            r.commit_initial_eval_ms,
            r.open_total_ms,
            r.open_folds_ms,
            r.open_sumcheck_ms,
            r.open_reencoding_ms,
            r.open_multiproof_ms,
            r.prover_commit_plus_open_ms,
            r.verify_1t_total_ms,
            r.verify_1t_parse_transcript_ms,
            r.verify_1t_merkle_ms,
            r.verify_1t_domain_ops_ms,
            r.verify_32t_total_ms,
            r.verify_32t_parse_transcript_ms,
            r.verify_32t_merkle_ms,
            r.verify_32t_domain_ops_ms,
            r.verify_merkle_nodes_median,
            r.verify_total_hashes_median,
            r.verify_hashes_x1e3,
            r.verify_merkle_perms_median,
            r.verify_total_perms_median,
            r.completeness_ok,
            r.transcript_sync_ok,
            r.proof_parse_ok,
        )?;
    }
    write_file_atomic(path, &csv, allow_overwrite)?;
    Ok(())
}

fn render_cap128_csv(records: &[BenchmarkRecord]) -> Result<String, std::fmt::Error> {
    let mut csv = String::new();
    writeln!(
        csv,
        "config,policy,ext,target,g,z,hash,prover_threads,reps,d,R0_den,\
r_schedule,b_schedule,logn_schedule,first_radius_pct,pow_bits,security_bits_analytic,\
analytic_total_kib,measured_total_kib,measured_commit_bytes,measured_open_bytes,\
analytic_init_mib,analytic_peak_ext_mib,peak_rss_commit_mib,peak_rss_total_mib,\
commit_total_ms,commit_encoding_ms,commit_merkle_ms,commit_initial_eval_ms,\
open_total_ms,open_folds_ms,open_sumcheck_ms,open_reencoding_ms,\
open_reencoding_ntt_ms,open_reencoding_merkle_ms,open_reencoding_eval_ms,open_multiproof_ms,\
prover_total_ms,verify_1t_total_ms,verify_1t_parse_ms,verify_1t_merkle_ms,verify_1t_domain_ms,\
verify_32t_total_ms,verify_32t_parse_ms,verify_32t_merkle_ms,verify_32t_domain_ms,\
verify_merkle_nodes,verify_total_hashes,verify_hashes_x1e3,verify_merkle_perms,verify_total_perms,\
completeness_ok,transcript_sync_ok,proof_parse_ok"
    )?;
    for r in records {
        writeln!(
            csv,
            "{},{},{},{},{},{},{},{},{},{},{},\
\"{}\",\"{}\",\"{}\",{:.4},{},{:.6},\
{:.4},{:.4},{},{},\
{:.2},{:.2},{:.2},{:.2},\
{:.3},{:.3},{:.3},{:.3},\
{:.3},{:.3},{:.3},{:.3},\
{:.3},{:.3},{:.3},{:.3},\
{:.3},{:.3},{:.3},{:.3},{:.3},\
{:.3},{:.3},{:.3},{:.3},\
{},{},{:.3},{},{},\
{},{},{}",
            r.config_name,
            r.policy.as_deref().unwrap_or("cap128"),
            r.ext_degree,
            r.target,
            r.g,
            r.z,
            r.hash_backend,
            r.prover_threads,
            r.reps,
            r.d,
            r.r0_den,
            r.r_schedule,
            r.b_schedule,
            r.logn_schedule,
            r.first_radius_pct,
            r.pow_bits,
            r.security_bits_analytic,
            r.analytic_total_kib,
            r.measured_total_kib_median,
            r.measured_commit_bytes,
            r.measured_open_bytes_median,
            r.analytic_init_table_mib,
            r.analytic_peak_ext_table_mib,
            r.peak_rss_after_commit_mib,
            r.peak_rss_total_mib,
            r.commit_total_ms,
            r.commit_encoding_ms,
            r.commit_merkle_ms,
            r.commit_initial_eval_ms,
            r.open_total_ms,
            r.open_folds_ms,
            r.open_sumcheck_ms,
            r.open_reencoding_ms,
            r.open_reencoding_ntt_ms,
            r.open_reencoding_merkle_ms,
            r.open_reencoding_eval_ms,
            r.open_multiproof_ms,
            r.prover_commit_plus_open_ms,
            r.verify_1t_total_ms,
            r.verify_1t_parse_transcript_ms,
            r.verify_1t_merkle_ms,
            r.verify_1t_domain_ops_ms,
            r.verify_32t_total_ms,
            r.verify_32t_parse_transcript_ms,
            r.verify_32t_merkle_ms,
            r.verify_32t_domain_ops_ms,
            r.verify_merkle_nodes_median,
            r.verify_total_hashes_median,
            r.verify_hashes_x1e3,
            r.verify_merkle_perms_median,
            r.verify_total_perms_median,
            r.completeness_ok,
            r.transcript_sync_ok,
            r.proof_parse_ok,
        )?;
    }
    Ok(csv)
}

fn write_cap128_csv(
    records: &[BenchmarkRecord],
    path: &Path,
    allow_overwrite: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let csv = render_cap128_csv(records)?;
    write_file_atomic(path, &csv, allow_overwrite)?;
    Ok(())
}

fn render_markdown(report: &SuiteReport) -> Result<String, std::fmt::Error> {
    let mut md = String::new();
    writeln!(md, "# {}\n", report.title)?;
    writeln!(
        md,
        "- **Benchmark run branch / commit / tree**: `{}` / `{}` / `{}`",
        report.git_branch, report.git_commit, report.git_tree
    )?;
    writeln!(md, "- **Provenance note**: {}", report.provenance_note)?;
    writeln!(md, "- **Toolchain**: `{}`", report.rustc_version)?;
    writeln!(md, "- **CPU**: `{}`", report.cpu_model)?;
    writeln!(
        md,
        "- **Parameters**: `mode=RBRKS`, `weights=[0, 0]`, Goldilocks `p = 2^64 - 2^32 + 1`, `K = F_p[u]/(u^2 - 7)` (8B F / 16B K canonical LE, `Q = p^2`), `PoW = 0`, pure interactive RBRKS (`target = 106`, `g = 106`, `sum(local errors) <= 2^-100`, no MCA tail, direct terminal verification against explicit `g in K^{{2^{{z_f}}}}` with no terminal sumcheck), default SHA3-256 (136B rate, 16B node header)."
    )?;
    writeln!(md, "- **Scope note**: {}\n", report.whir_comparison_note)?;
    writeln!(
        md,
        "> **Important**: Analytic expected communication (from `repro/data/plans.json`) and analytic table footprints are listed separately from measured serialized proof sizes, measured timings (median of 3 repetitions; combined Prover total is the median of per-repetition Commit+Open sums), and measured per-process Peak RSS. No measured soundness is claimed.\n"
    )?;

    let sha3_32t: Vec<&BenchmarkRecord> = report
        .records
        .iter()
        .filter(|r| r.hash_backend == "SHA3-256" && r.prover_threads == 32)
        .collect();
    let sha3_1t: Vec<&BenchmarkRecord> = report
        .records
        .iter()
        .filter(|r| r.hash_backend == "SHA3-256" && r.prover_threads == 1)
        .collect();
    let blake3_32t: Vec<&BenchmarkRecord> = report
        .records
        .iter()
        .filter(|r| r.hash_backend == "BLAKE3" && r.prover_threads == 32)
        .collect();

    writeln!(
        md,
        "## 1. Core Comparison Summary — SHA3-256 (Median of 3 Reps, PoW = 0)\n"
    )?;
    writeln!(
        md,
        "| Config | Analytic KiB | Measured KiB | Analytic Init / Peak K (MiB) | Peak RSS Commit / Total (MiB) | Prover 1T (ms) | Prover 32T (ms) | Commit 32T (ms) | Open 32T (ms) | Verify 1T (ms) | Verify 32T (ms) | Verifier Hashes (x10^3) | Completeness / Sync / Parse |"
    )?;
    writeln!(
        md,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"
    )?;
    for r in &sha3_32t {
        let p1t_str = sha3_1t
            .iter()
            .find(|x| x.config_name == r.config_name)
            .map(|x| format!("{:.1}", x.prover_commit_plus_open_ms))
            .unwrap_or_else(|| "n/a".to_string());
        writeln!(
            md,
            "| `{}` | {:.2} | {:.2} | {:.0} / {:.0} | {:.1} / {:.1} | {} | {:.1} | {:.1} | {:.1} | {:.2} | {:.2} | {:.2} (tree {:.2}) | {} / {} / {} |",
            r.config_name,
            r.analytic_total_kib,
            r.measured_total_kib_median,
            r.analytic_init_table_mib,
            r.analytic_peak_ext_table_mib,
            r.peak_rss_after_commit_mib,
            r.peak_rss_total_mib,
            p1t_str,
            r.prover_commit_plus_open_ms,
            r.commit_total_ms,
            r.open_total_ms,
            r.verify_1t_total_ms,
            r.verify_32t_total_ms,
            r.verify_hashes_x1e3,
            r.verify_merkle_nodes_median as f64 / 1000.0,
            if r.completeness_ok { "PASS" } else { "FAIL" },
            if r.transcript_sync_ok { "PASS" } else { "FAIL" },
            if r.proof_parse_ok { "PASS" } else { "FAIL" },
        )?;
    }

    writeln!(
        md,
        "\n## 2. Detailed Prover Breakdown — SHA3-256 (32T, ms)\n"
    )?;
    writeln!(
        md,
        "| Config | Commit Total | Enc | Merkle | InitEval | Open Total | Folds | Sumcheck | Re-enc (NTT / Merkle / Eval) | Multiproof |"
    )?;
    writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")?;
    for r in &sha3_32t {
        writeln!(
            md,
            "| `{}` | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} ({:.1} / {:.1} / {:.1}) | {:.1} |",
            r.config_name,
            r.commit_total_ms,
            r.commit_encoding_ms,
            r.commit_merkle_ms,
            r.commit_initial_eval_ms,
            r.open_total_ms,
            r.open_folds_ms,
            r.open_sumcheck_ms,
            r.open_reencoding_ms,
            r.open_reencoding_ntt_ms,
            r.open_reencoding_merkle_ms,
            r.open_reencoding_eval_ms,
            r.open_multiproof_ms,
        )?;
    }

    writeln!(
        md,
        "\n## 3. Detailed Verifier Breakdown — SHA3-256 (1T vs 32T, ms & Keccak-f perms)\n"
    )?;
    writeln!(
        md,
        "| Config | V 1T Total | 1T Parse+FS | 1T Merkle | 1T Domain | V 32T Total | 32T Merkle | Tree Nodes (Analytic / Meas) | Tree Perms (Analytic / Meas) | Total V Perms (x10^3) |"
    )?;
    writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")?;
    for r in &sha3_32t {
        writeln!(
            md,
            "| `{}` | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.0} / {} | {:.0} / {} | {:.2} |",
            r.config_name,
            r.verify_1t_total_ms,
            r.verify_1t_parse_transcript_ms,
            r.verify_1t_merkle_ms,
            r.verify_1t_domain_ops_ms,
            r.verify_32t_total_ms,
            r.verify_32t_merkle_ms,
            r.analytic_tree_nodes,
            r.verify_merkle_nodes_median,
            r.analytic_tree_perms,
            r.verify_merkle_perms_median,
            r.verify_perms_x1e3,
        )?;
    }

    if !sha3_1t.is_empty() {
        writeln!(md, "\n## 4. Prover Scaling — 1T vs 32T (SHA3-256, ms)\n")?;
        writeln!(
            md,
            "| Config | Commit 1T | Open 1T | Total 1T | Commit 32T | Open 32T | Total 32T | Speedup (1T/32T) |"
        )?;
        writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|")?;
        for r1 in &sha3_1t {
            if let Some(r32) = sha3_32t.iter().find(|x| x.config_name == r1.config_name) {
                let speedup = r1.prover_commit_plus_open_ms / r32.prover_commit_plus_open_ms;
                writeln!(
                    md,
                    "| `{}` | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.2}x |",
                    r1.config_name,
                    r1.commit_total_ms,
                    r1.open_total_ms,
                    r1.prover_commit_plus_open_ms,
                    r32.commit_total_ms,
                    r32.open_total_ms,
                    r32.prover_commit_plus_open_ms,
                    speedup,
                )?;
            }
        }
    }

    if !blake3_32t.is_empty() {
        writeln!(
            md,
            "\n## 5. Optional Hash Comparison — BLAKE3 vs SHA3-256 (32T Prover, 1T/32T Verifier)\n"
        )?;
        writeln!(
            md,
            "| Config | Measured KiB (BLAKE3) | Commit 32T (SHA3 -> BLAKE3 ms) | Open 32T (SHA3 -> BLAKE3 ms) | Verify 1T (SHA3 -> BLAKE3 ms) | Verify 32T (BLAKE3 ms) | Peak RSS Total (MiB) |"
        )?;
        writeln!(md, "|---|---:|---:|---:|---:|---:|---:|")?;
        for rb in &blake3_32t {
            if let Some(rs) = sha3_32t.iter().find(|x| x.config_name == rb.config_name) {
                writeln!(
                    md,
                    "| `{}` | {:.2} | {:.1} -> {:.1} | {:.1} -> {:.1} | {:.2} -> {:.2} | {:.2} | {:.1} |",
                    rb.config_name,
                    rb.measured_total_kib_median,
                    rs.commit_total_ms,
                    rb.commit_total_ms,
                    rs.open_total_ms,
                    rb.open_total_ms,
                    rs.verify_1t_total_ms,
                    rb.verify_1t_total_ms,
                    rb.verify_32t_total_ms,
                    rb.peak_rss_total_mib,
                )?;
            }
        }
    }

    Ok(md)
}

fn render_cap128_markdown(report: &SuiteReport) -> Result<String, std::fmt::Error> {
    let mut md = String::new();
    writeln!(md, "# {}\n", report.title)?;
    writeln!(
        md,
        "- **Benchmark run branch / commit / tree**: `{}` / `{}` / `{}`",
        report.git_branch, report.git_commit, report.git_tree
    )?;
    writeln!(md, "- **Provenance note**: {}", report.provenance_note)?;
    writeln!(md, "- **Toolchain**: `{}`", report.rustc_version)?;
    writeln!(md, "- **CPU**: `{}`", report.cpu_model)?;
    writeln!(md, "- **Security model**: {}", report.security_target)?;
    writeln!(md, "- **Scope note**: {}\n", report.whir_comparison_note)?;
    writeln!(
        md,
        "> **Important**: Analytic expected communication and single-table footprints are listed separately from measured serialized sizes, median timings (combined Prover total is the median of per-repetition Commit+Open sums), and per-process Peak RSS (`VmHWM`). No measured soundness is claimed.\n"
    )?;

    writeln!(md, "## 1. Cap128 Summary (Per-Rep Isolated Processes)\n")?;
    writeln!(
        md,
        "| Config | Hash | Ext | `(target, g, z)` | `r` schedule | Analytic KiB | Measured KiB | Peak RSS Commit / Total (GiB) | Commit (ms) | Open (ms) | Prover (ms) | Verify 1T (ms) | Verify 32T (ms) | Completeness / Sync / Parse |"
    )?;
    writeln!(
        md,
        "|---|---:|---:|:---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"
    )?;
    for r in &report.records {
        writeln!(
            md,
            "| `{}` | {} | {} | `({}, {}, {})` | `{}` | {:.2} | {:.2} | {:.2} / {:.2} | {:.1} | {:.1} | {:.1} | {:.2} | {:.2} | {} / {} / {} |",
            r.config_name,
            r.hash_backend,
            r.ext_degree,
            r.target,
            r.g,
            r.z,
            r.r_schedule,
            r.analytic_total_kib,
            r.measured_total_kib_median,
            r.peak_rss_after_commit_mib / 1024.0,
            r.peak_rss_total_mib / 1024.0,
            r.commit_total_ms,
            r.open_total_ms,
            r.prover_commit_plus_open_ms,
            r.verify_1t_total_ms,
            r.verify_32t_total_ms,
            if r.completeness_ok { "PASS" } else { "FAIL" },
            if r.transcript_sync_ok { "PASS" } else { "FAIL" },
            if r.proof_parse_ok { "PASS" } else { "FAIL" },
        )?;
    }

    writeln!(md, "\n## 2. Detailed Prover Breakdown (Median, ms)\n")?;
    writeln!(
        md,
        "| Config | Commit Total | Enc | Merkle | InitEval | Open Total | Folds | Sumcheck | Re-enc (NTT / Merkle / Eval) | Multiproof |"
    )?;
    writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")?;
    for r in &report.records {
        writeln!(
            md,
            "| `{}` | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} ({:.1} / {:.1} / {:.1}) | {:.1} |",
            r.config_name,
            r.commit_total_ms,
            r.commit_encoding_ms,
            r.commit_merkle_ms,
            r.commit_initial_eval_ms,
            r.open_total_ms,
            r.open_folds_ms,
            r.open_sumcheck_ms,
            r.open_reencoding_ms,
            r.open_reencoding_ntt_ms,
            r.open_reencoding_merkle_ms,
            r.open_reencoding_eval_ms,
            r.open_multiproof_ms,
        )?;
    }

    writeln!(md, "\n## 3. Detailed Verifier Breakdown (Median, ms)\n")?;
    writeln!(
        md,
        "| Config | V 1T Total | 1T Parse+FS | 1T Merkle | 1T Domain | V 32T Total | 32T Merkle | Tree Nodes (Analytic / Meas) | Total V Hashes (x10^3) | Total V Perms (x10^3) |"
    )?;
    writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")?;
    for r in &report.records {
        writeln!(
            md,
            "| `{}` | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.0} / {} | {:.2} | {:.2} |",
            r.config_name,
            r.verify_1t_total_ms,
            r.verify_1t_parse_transcript_ms,
            r.verify_1t_merkle_ms,
            r.verify_1t_domain_ops_ms,
            r.verify_32t_total_ms,
            r.verify_32t_merkle_ms,
            r.analytic_tree_nodes,
            r.verify_merkle_nodes_median,
            r.verify_hashes_x1e3,
            r.verify_perms_x1e3,
        )?;
    }

    Ok(md)
}

fn write_markdown(
    report: &SuiteReport,
    path: &Path,
    cap128_format: bool,
    allow_overwrite: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let md = if cap128_format {
        render_cap128_markdown(report)?
    } else {
        render_markdown(report)?
    };
    write_file_atomic(path, &md, allow_overwrite)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let effective_plans = cli.cap128.clone().unwrap_or_else(|| cli.plans.clone());
    let cap128_flag = cli.cap128.is_some();

    match cli.cmd {
        Cmd::Single {
            config,
            hash,
            prover_threads,
            reps,
            seed,
            out_json,
            overwrite,
        } => {
            if let Some(ref path) = out_json {
                if !overwrite && path.exists() {
                    return Err(format!(
                        "refusing to overwrite existing output {} (pass --overwrite to replace)",
                        path.display()
                    )
                    .into());
                }
            }
            let (plan, resolved_name, is_core) =
                resolve_single_plan(&effective_plans, cap128_flag, &config)?;
            let record = run_single_plan(
                &plan,
                &resolved_name,
                is_core,
                hash,
                prover_threads,
                reps,
                seed,
            )?;
            let json = serde_json::to_string_pretty(&record)?;
            if let Some(path) = out_json {
                write_file_atomic(&path, &json, overwrite)?;
            }
            println!(
                "[{}] ext={} hash={} T={} seed=0x{:016x} analytic={:.2}KiB meas={:.2}KiB commit={:.1}ms open={:.1}ms v1t={:.2}ms v32t={:.2}ms rss={:.1}/{:.1}MiB v_hashes={:.2}k ok={}/{}/{}",
                record.config_name,
                record.ext_degree,
                record.hash_backend,
                record.prover_threads,
                seed,
                record.analytic_total_kib,
                record.measured_total_kib_median,
                record.commit_total_ms,
                record.open_total_ms,
                record.verify_1t_total_ms,
                record.verify_32t_total_ms,
                record.peak_rss_after_commit_mib,
                record.peak_rss_total_mib,
                record.verify_hashes_x1e3,
                record.completeness_ok,
                record.transcript_sync_ok,
                record.proof_parse_ok,
            );
        }
        Cmd::Suite {
            out_dir,
            reps,
            include_1t_prover,
            include_blake3,
            hash,
            prover_threads,
            max_r,
            configs,
            overwrite,
        } => {
            let loaded_plans = load_all_plans(&effective_plans)?;
            let is_cap128 = cap128_flag || is_cap128_plan_list(&loaded_plans);

            fs::create_dir_all(&out_dir)?;
            let raw_dir = out_dir.join("raw");
            fs::create_dir_all(&raw_dir)?;
            let exe = std::env::current_exe()?;

            let selected_names: Vec<String> = if !configs.is_empty() {
                configs
            } else if is_cap128 {
                let limit_r = max_r.unwrap_or(usize::MAX);
                select_cap128_plans_max_r(&loaded_plans, limit_r)?
                    .iter()
                    .map(cap128_config_name)
                    .collect()
            } else {
                CORE_CONFIGS.iter().map(|c| c.name.to_string()).collect()
            };

            let mut jobs: Vec<(String, &'static str, usize)> = Vec::new();
            if let Some(single_hash) = hash {
                for name in &selected_names {
                    jobs.push((name.clone(), single_hash.cli_str(), prover_threads));
                }
            } else if is_cap128 {
                for name in &selected_names {
                    jobs.push((name.clone(), "blake3", prover_threads));
                }
            } else {
                for name in &selected_names {
                    jobs.push((name.clone(), "sha3", 32));
                }
                if include_1t_prover {
                    for name in &selected_names {
                        jobs.push((name.clone(), "sha3", 1));
                    }
                }
                if include_blake3 {
                    for name in &selected_names {
                        jobs.push((name.clone(), "blake3", 32));
                    }
                }
            }

            let summary_json = out_dir.join("benchmark_summary.json");
            let summary_csv = out_dir.join(if is_cap128 {
                "benchmark_cap128.csv"
            } else {
                "benchmark_core.csv"
            });
            let summary_md = out_dir.join("benchmark_report.md");

            if !overwrite {
                for p in [&summary_json, &summary_csv, &summary_md] {
                    if p.exists() {
                        return Err(format!(
                            "refusing to overwrite existing report {} (pass --overwrite or choose a fresh --out-dir)",
                            p.display()
                        )
                        .into());
                    }
                }
                for (name, hash_str, threads) in &jobs {
                    let raw_path = raw_dir.join(format!("{name}_{hash_str}_{threads}t.json"));
                    if raw_path.exists() {
                        return Err(format!(
                            "refusing to overwrite existing raw output {} (pass --overwrite or choose a fresh --out-dir)",
                            raw_path.display()
                        )
                        .into());
                    }
                }
            }

            let mut records = Vec::with_capacity(jobs.len());
            for (name, hash_str, threads) in jobs {
                let raw_path = raw_dir.join(format!("{name}_{hash_str}_{threads}t.json"));
                eprintln!(
                    "==> Running isolated subprocess: config={name}, hash={hash_str}, prover_threads={threads}, reps={reps}"
                );
                let mut cmd = Command::new(&exe);
                if is_cap128 {
                    cmd.arg("--cap128").arg(&effective_plans);
                } else {
                    cmd.arg("--plans").arg(&effective_plans);
                }
                cmd.arg("single")
                    .arg("--config")
                    .arg(&name)
                    .arg("--hash")
                    .arg(hash_str)
                    .arg("--prover-threads")
                    .arg(threads.to_string())
                    .arg("--reps")
                    .arg(reps.to_string())
                    .arg("--out-json")
                    .arg(&raw_path);
                if overwrite {
                    cmd.arg("--overwrite");
                }
                let status = cmd.status()?;
                if !status.success() {
                    return Err(format!(
                        "subprocess failed for config={name} hash={hash_str} threads={threads}: {status}"
                    )
                    .into());
                }
                let rec: BenchmarkRecord = serde_json::from_str(&fs::read_to_string(&raw_path)?)?;
                records.push(rec);
            }

            let (git_branch, git_commit, git_tree) = capture_git_metadata();
            let report = SuiteReport {
                title: if is_cap128 {
                    CAP128_REPORT_TITLE.to_string()
                } else {
                    REPORT_TITLE.to_string()
                },
                git_commit,
                git_tree,
                git_branch,
                provenance_note: DEFAULT_PROVENANCE_NOTE.to_string(),
                rustc_version: capture_cmd_stdout("rustc", &["--version"]),
                cpu_model: cpu_model_name(),
                pow_bits: 0,
                security_target: if is_cap128 {
                    "Pure interactive RBRKS >=100-bit summed local error (cap128 single-table <=128 GiB, F_{p^2}/F_{p^3}, PoW = 0, no MCA tail, direct terminal verification)".to_string()
                } else {
                    "Pure interactive RBRKS 100-bit (Q = p^2, 16B extension, target = 106, g = 106, sum(local errors) <= 2^-100, no MCA tail, direct terminal verification)".to_string()
                },
                whir_comparison_note: if is_cap128 {
                    "All cap128 measurements execute the full protocol with PoW = 0 and direct terminal verification. No measured soundness is claimed.".to_string()
                } else {
                    "Published WHIR benchmarks (ACFY24b Sec. 6) enable m - log2(rho) - 3 bits of proof-of-work and use BLAKE3 Merkle trees with Keccak/SHA3 transcripts, whereas all measurements in this experiment use PoW=0 (with default SHA3-256 136B rate / 16B header and optional BLAKE3 comparison). No measured soundness is claimed.".to_string()
                },
                records,
            };

            write_file_atomic(
                &summary_json,
                &serde_json::to_string_pretty(&report)?,
                overwrite,
            )?;
            if is_cap128 {
                write_cap128_csv(&report.records, &summary_csv, overwrite)?;
            } else {
                write_csv(&report.records, &summary_csv, overwrite)?;
            }
            write_markdown(&report, &summary_md, is_cap128, overwrite)?;
            eprintln!(
                "Wrote reports:\n  {}\n  {}\n  {}",
                summary_json.display(),
                summary_csv.display(),
                summary_md.display()
            );
        }
        Cmd::Cap128Batch {
            out_dir,
            hash,
            prover_threads,
            max_r,
            reps,
            seeds,
            configs,
            resume,
            dry_run,
        } => {
            if reps == 0 {
                return Err("reps must be at least 1".into());
            }
            if !seeds.is_empty() && seeds.len() != reps {
                return Err(format!(
                    "--seeds length ({}) must equal --reps ({reps})",
                    seeds.len()
                )
                .into());
            }
            // Check explicit seeds are distinct when multiple reps are requested.
            if !seeds.is_empty() {
                let mut uniq = seeds.clone();
                uniq.sort_unstable();
                uniq.dedup();
                if uniq.len() != seeds.len() {
                    return Err("--seeds must provide distinct seeds across repetitions".into());
                }
            }

            let cap128_path = if let Some(ref p) = cli.cap128 {
                p.clone()
            } else if cli.plans != Path::new("repro/data/plans.json") {
                cli.plans.clone()
            } else {
                PathBuf::from("repro/data/cap128.json")
            };
            let all_plans = load_all_plans(&cap128_path)?;
            let selected_plans: Vec<Plan> = if !configs.is_empty() {
                let mut out = Vec::with_capacity(configs.len());
                for name in &configs {
                    out.push(select_cap128_plan(&all_plans, name)?);
                }
                out
            } else {
                select_cap128_plans_max_r(&all_plans, max_r)?
            };

            let raw_dir = out_dir.join("raw");
            let summary_json = out_dir.join("benchmark_summary.json");
            let summary_csv = out_dir.join("benchmark_cap128.csv");
            let summary_md = out_dir.join("benchmark_report.md");
            let exe = std::env::current_exe()?;
            let hash_cli = hash.cli_str();
            let hash_name = hash.backend_name();

            // Pre-flight no-overwrite check before launching any work.
            if !resume && !dry_run {
                for p in [&summary_json, &summary_csv, &summary_md] {
                    if p.exists() {
                        return Err(format!(
                            "refusing to overwrite existing output {} (use --resume or a fresh --out-dir)",
                            p.display()
                        )
                        .into());
                    }
                }
                for plan in &selected_plans {
                    let name = cap128_config_name(plan);
                    for rep in 0..reps {
                        let raw_path = raw_dir
                            .join(format!("{name}_{hash_cli}_{prover_threads}t_rep{rep}.json"));
                        if raw_path.exists() {
                            return Err(format!(
                                "refusing to overwrite existing raw result {} (use --resume or a fresh --out-dir)",
                                raw_path.display()
                            )
                            .into());
                        }
                    }
                }
            }

            if dry_run {
                println!(
                    "Cap128 batch plan: {} points, hash={}, prover_threads={}, reps={}, out_dir={}, resume={}",
                    selected_plans.len(),
                    hash_name,
                    prover_threads,
                    reps,
                    out_dir.display(),
                    resume
                );
                for plan in &selected_plans {
                    let name = cap128_config_name(plan);
                    for rep in 0..reps {
                        let seed = if seeds.is_empty() {
                            cap128_default_seed(plan, rep)
                        } else {
                            seeds[rep]
                        };
                        let raw_path = raw_dir
                            .join(format!("{name}_{hash_cli}_{prover_threads}t_rep{rep}.json"));
                        let state = if resume && raw_path.exists() {
                            "RESUME_CHECK"
                        } else {
                            "RUN"
                        };
                        println!(
                            "  [{state}] {name} ext={} (target={},g={},z={}) rep={rep} seed=0x{seed:016x} -> {}",
                            plan.ext,
                            plan.target,
                            plan.g,
                            plan.z,
                            raw_path.display()
                        );
                    }
                }
                return Ok(());
            }

            fs::create_dir_all(&raw_dir)?;

            let mut aggregated_records = Vec::with_capacity(selected_plans.len());
            let mut ran_any = false;

            for plan in &selected_plans {
                let name = cap128_config_name(plan);
                let mut rep_records = Vec::with_capacity(reps);
                for rep in 0..reps {
                    let seed = if seeds.is_empty() {
                        cap128_default_seed(plan, rep)
                    } else {
                        seeds[rep]
                    };
                    let raw_path =
                        raw_dir.join(format!("{name}_{hash_cli}_{prover_threads}t_rep{rep}.json"));

                    if raw_path.exists() {
                        if !resume {
                            return Err(format!(
                                "refusing to overwrite existing raw result {}",
                                raw_path.display()
                            )
                            .into());
                        }
                        let text = fs::read_to_string(&raw_path)?;
                        let rec: BenchmarkRecord = serde_json::from_str(&text).map_err(|e| {
                            format!(
                                "failed to parse existing raw result {} during --resume: {e}",
                                raw_path.display()
                            )
                        })?;
                        validate_resume_rep_record(
                            &rec,
                            &name,
                            hash_name,
                            prover_threads,
                            seed,
                            &raw_path,
                        )?;
                        eprintln!(
                            "==> [RESUME SKIP] config={name} hash={hash_cli} T={prover_threads} rep={rep} seed=0x{seed:016x} (verified existing {})",
                            raw_path.display()
                        );
                        rep_records.push(rec);
                        continue;
                    }

                    eprintln!(
                        "==> [RUN] isolated subprocess: config={name} ext={} hash={hash_cli} T={prover_threads} rep={rep}/{reps} seed=0x{seed:016x}",
                        plan.ext
                    );
                    let status = Command::new(&exe)
                        .arg("--cap128")
                        .arg(&cap128_path)
                        .arg("single")
                        .arg("--config")
                        .arg(&name)
                        .arg("--hash")
                        .arg(hash_cli)
                        .arg("--prover-threads")
                        .arg(prover_threads.to_string())
                        .arg("--reps")
                        .arg("1")
                        .arg("--seed")
                        .arg(format!("0x{seed:016x}"))
                        .arg("--out-json")
                        .arg(&raw_path)
                        .status()?;
                    if !status.success() {
                        return Err(format!(
                            "subprocess failed for config={name} rep={rep} seed=0x{seed:016x}: {status}"
                        )
                        .into());
                    }
                    let rec: BenchmarkRecord =
                        serde_json::from_str(&fs::read_to_string(&raw_path)?)?;
                    validate_resume_rep_record(
                        &rec,
                        &name,
                        hash_name,
                        prover_threads,
                        seed,
                        &raw_path,
                    )?;
                    ran_any = true;
                    rep_records.push(rec);
                }

                let agg = aggregate_rep_records(&rep_records)?;
                aggregated_records.push(agg);
            }

            let all_aggregates_exist =
                summary_json.exists() && summary_csv.exists() && summary_md.exists();
            if resume && !ran_any && all_aggregates_exist {
                eprintln!(
                    "All {} points x {} reps and aggregate reports already exist in {}; nothing to do.",
                    selected_plans.len(),
                    reps,
                    out_dir.display()
                );
                return Ok(());
            }

            let (git_branch, git_commit, git_tree) = capture_git_metadata();
            let report = SuiteReport {
                title: CAP128_REPORT_TITLE.to_string(),
                git_commit,
                git_tree,
                git_branch,
                provenance_note: DEFAULT_PROVENANCE_NOTE.to_string(),
                rustc_version: capture_cmd_stdout("rustc", &["--version"]),
                cpu_model: cpu_model_name(),
                pow_bits: 0,
                security_target: "Pure interactive RBRKS >=100-bit summed local error (cap128 single-table <=128 GiB, F_{p^2}/F_{p^3}, PoW = 0, no MCA tail, direct terminal verification)".to_string(),
                whir_comparison_note: "All cap128 measurements execute the full protocol with PoW = 0 and direct terminal verification; each repetition runs sequentially in an isolated process with fixed distinct seeds. No measured soundness is claimed.".to_string(),
                records: aggregated_records,
            };

            let allow_agg_update = resume;
            write_file_atomic(
                &summary_json,
                &serde_json::to_string_pretty(&report)?,
                allow_agg_update,
            )?;
            write_cap128_csv(&report.records, &summary_csv, allow_agg_update)?;
            write_markdown(&report, &summary_md, true, allow_agg_update)?;
            eprintln!(
                "Wrote cap128 reports:\n  {}\n  {}\n  {}",
                summary_json.display(),
                summary_csv.display(),
                summary_md.display()
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combined_prover_median_uses_per_repetition_sums() {
        // Odd reps where median(commit_i + open_i) != median(commit) + median(open).
        let commit_ms = [966.462323, 930.526514, 903.686331];
        let open_ms = [3363.612957, 3156.376111, 3347.643962];

        let commit_med = median_f64(&commit_ms);
        let open_med = median_f64(&open_ms);
        let combined_med = median_combined_prover_ms(&commit_ms, &open_ms);

        // Per-rep sums: [4330.075280, 4086.902625, 4251.330293] -> median is 4251.330293.
        assert!((commit_med - 930.526514).abs() < 1e-9);
        assert!((open_med - 3347.643962).abs() < 1e-9);
        assert!((combined_med - 4251.330293).abs() < 1e-9);
        assert!((combined_med - (commit_med + open_med)).abs() > 20.0);

        // Even reps: per-rep sums [310, 120, 230, 400] -> sorted [120, 230, 310, 400] -> 270.
        let commit_even = [10.0, 20.0, 30.0, 100.0];
        let open_even = [300.0, 100.0, 200.0, 300.0];
        assert!((median_combined_prover_ms(&commit_even, &open_even) - 270.0).abs() < 1e-9);
    }

    #[test]
    fn resolve_measured_commit_bytes_checks_actual_and_analytic() {
        assert_eq!(
            resolve_measured_commit_bytes(&[656, 656, 656], 656),
            Ok(656)
        );
        assert!(resolve_measured_commit_bytes(&[656, 656], 640).is_err());
        assert!(resolve_measured_commit_bytes(&[656, 672], 656).is_err());
        assert!(resolve_measured_commit_bytes(&[], 656).is_err());
    }

    #[test]
    fn parse_seed_supports_hex_and_decimal() {
        assert_eq!(parse_u64_seed("0x5eed2026").unwrap(), 0x5eed_2026);
        assert_eq!(
            parse_u64_seed("0x51f7_0000_1401_0201").unwrap(),
            0x51f7000014010201
        );
        assert_eq!(parse_u64_seed("123456789").unwrap(), 123_456_789);
        assert!(parse_u64_seed("not_a_seed").is_err());
    }

    #[test]
    fn cap128_selection_and_distinct_default_seeds() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let all = load_all_plans(root.join("repro/data/cap128.json")).expect("load cap128.json");
        assert_eq!(all.len(), 20);
        let batch = select_cap128_plans_max_r(&all, 2).expect("select r <= 2");
        assert_eq!(batch.len(), 10);
        assert_eq!(batch.iter().filter(|p| p.ext == 2).count(), 3);
        assert_eq!(batch.iter().filter(|p| p.ext == 3).count(), 7);

        let mut all_seeds = Vec::new();
        for p in &batch {
            for rep in 0..3 {
                all_seeds.push(cap128_default_seed(p, rep));
            }
        }
        all_seeds.sort_unstable();
        all_seeds.dedup();
        assert_eq!(all_seeds.len(), 30, "all 10x3 default seeds must be unique");
    }

    #[test]
    fn aggregate_and_resume_validation_work_without_overwriting() {
        let make_rep = |seed: u64, c: f64, o: f64, rss: f64, total_b: u64| BenchmarkRecord {
            config_name: "cap128_m20_r2_e2".to_string(),
            is_core: true,
            hash_backend: "BLAKE3".to_string(),
            prover_threads: 32,
            reps: 1,
            mode: "RBRKS".to_string(),
            d: 20,
            r0_den: 2,
            shrink: 0,
            allow_large_lists: true,
            pow_bits: 0,
            security_bits_analytic: 100.17,
            ext_degree: 2,
            target: 102,
            g: 104,
            z: 8,
            policy: Some("cap128".to_string()),
            r_schedule: "1,11,15".to_string(),
            b_schedule: "3,5,4".to_string(),
            logn_schedule: "18,23,23".to_string(),
            first_radius_pct: 37.6057,
            seed: Some(seed),
            analytic_total_kib: 95.64,
            analytic_commit_bytes: 576,
            analytic_open_kib: 95.08,
            analytic_tree_nodes: 3000.0,
            analytic_tree_perms: 3100.0,
            analytic_init_table_mib: 16.0,
            analytic_peak_ext_table_mib: 4096.0,
            analytic_compressed_draws: 400,
            measured_commit_bytes: 576,
            measured_open_bytes_median: total_b - 576,
            measured_total_bytes_median: total_b,
            measured_total_kib_median: total_b as f64 / 1024.0,
            completeness_ok: true,
            transcript_sync_ok: true,
            proof_parse_ok: true,
            commit_total_ms: c,
            commit_encoding_ms: c * 0.5,
            commit_merkle_ms: c * 0.3,
            commit_initial_eval_ms: c * 0.2,
            open_total_ms: o,
            open_folds_ms: o * 0.1,
            open_sumcheck_ms: o * 0.1,
            open_reencoding_ms: o * 0.7,
            open_reencoding_ntt_ms: o * 0.4,
            open_reencoding_merkle_ms: o * 0.25,
            open_reencoding_eval_ms: o * 0.05,
            open_multiproof_ms: o * 0.1,
            prover_commit_plus_open_ms: c + o,
            verify_1t_total_ms: 1.5,
            verify_1t_parse_transcript_ms: 0.4,
            verify_1t_merkle_ms: 0.9,
            verify_1t_domain_ops_ms: 0.2,
            verify_32t_total_ms: 0.9,
            verify_32t_parse_transcript_ms: 0.4,
            verify_32t_merkle_ms: 0.3,
            verify_32t_domain_ops_ms: 0.2,
            verify_merkle_nodes_median: 2900,
            verify_merkle_perms_median: 3000,
            verify_fs_hash_calls_median: 120,
            verify_fs_perms_median: 130,
            verify_total_hashes_median: 3020,
            verify_total_perms_median: 3130,
            verify_hashes_x1e3: 3.02,
            verify_perms_x1e3: 3.13,
            peak_rss_after_commit_mib: 64.0,
            peak_rss_total_mib: rss,
            raw_commit_ms: vec![c],
            raw_open_ms: vec![o],
            raw_verify_1t_ms: vec![1.5],
            raw_verify_32t_ms: vec![0.9],
            raw_total_bytes: vec![total_b],
            raw_seeds: vec![seed],
            raw_commit_bytes: vec![576],
            raw_open_bytes: vec![total_b - 576],
            raw_commit_encoding_ms: vec![c * 0.5],
            raw_commit_merkle_ms: vec![c * 0.3],
            raw_commit_initial_eval_ms: vec![c * 0.2],
            raw_open_folds_ms: vec![o * 0.1],
            raw_open_sumcheck_ms: vec![o * 0.1],
            raw_open_reencoding_ms: vec![o * 0.7],
            raw_open_reencoding_ntt_ms: vec![o * 0.4],
            raw_open_reencoding_merkle_ms: vec![o * 0.25],
            raw_open_reencoding_eval_ms: vec![o * 0.05],
            raw_open_multiproof_ms: vec![o * 0.1],
            raw_prover_total_ms: vec![c + o],
            raw_verify_1t_parse_transcript_ms: vec![0.4],
            raw_verify_1t_merkle_ms: vec![0.9],
            raw_verify_1t_domain_ops_ms: vec![0.2],
            raw_verify_32t_parse_transcript_ms: vec![0.4],
            raw_verify_32t_merkle_ms: vec![0.3],
            raw_verify_32t_domain_ops_ms: vec![0.2],
            raw_peak_rss_after_commit_mib: vec![64.0],
            raw_peak_rss_total_mib: vec![rss],
            raw_completeness_ok: vec![true],
            raw_transcript_sync_ok: vec![true],
            raw_proof_parse_ok: vec![true],
        };

        let r0 = make_rep(1, 100.0, 500.0, 6800.0, 97800);
        let r1 = make_rep(2, 120.0, 400.0, 6900.0, 97900);
        let r2 = make_rep(3, 110.0, 450.0, 6850.0, 98000);

        validate_resume_rep_record(
            &r0,
            "cap128_m20_r2_e2",
            "BLAKE3",
            32,
            1,
            Path::new("r0.json"),
        )
        .expect("valid resume rep");
        assert!(
            validate_resume_rep_record(
                &r0,
                "cap128_m20_r2_e2",
                "BLAKE3",
                32,
                999,
                Path::new("r0.json")
            )
            .is_err()
        );

        let agg = aggregate_rep_records(&[r0, r1, r2]).expect("aggregate 3 reps");
        assert_eq!(agg.reps, 3);
        assert_eq!(agg.raw_seeds, vec![1, 2, 3]);
        assert!((agg.commit_total_ms - 110.0).abs() < 1e-9);
        assert!((agg.open_total_ms - 450.0).abs() < 1e-9);
        // Sums: [600, 520, 560] -> median 560.
        assert!((agg.prover_commit_plus_open_ms - 560.0).abs() < 1e-9);
        assert!((agg.peak_rss_total_mib - 6850.0).abs() < 1e-9);
        assert_eq!(agg.measured_total_bytes_median, 97900);
        assert!(agg.completeness_ok && agg.transcript_sync_ok && agg.proof_parse_ok);

        // No-overwrite atomic writer refuses to clobber existing file.
        let tmp_dir =
            std::env::temp_dir().join(format!("sift_no_clobber_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        let file = tmp_dir.join("rep0.json");
        write_file_atomic(&file, "{\"ok\":true}", false).expect("first write succeeds");
        assert!(write_file_atomic(&file, "{\"ok\":false}", false).is_err());
        assert_eq!(fs::read_to_string(&file).unwrap(), "{\"ok\":true}");
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn markdown_header_includes_sift_title_and_full_commit_and_tree() {
        let (branch, commit, tree) = capture_git_metadata();
        assert_eq!(
            commit.len(),
            40,
            "expected full 40-char git commit hash, got {commit}"
        );
        assert!(commit.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(
            tree.len(),
            40,
            "expected full 40-char git tree hash, got {tree}"
        );
        assert!(tree.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(branch, "unknown");

        let report = SuiteReport {
            title: REPORT_TITLE.to_string(),
            git_commit: commit.clone(),
            git_tree: tree.clone(),
            git_branch: branch.clone(),
            provenance_note: DEFAULT_PROVENANCE_NOTE.to_string(),
            rustc_version: "rustc test".to_string(),
            cpu_model: "test cpu".to_string(),
            pow_bits: 0,
            security_target: "Pure interactive RBRKS 100-bit".to_string(),
            whir_comparison_note: "scope note text".to_string(),
            records: Vec::new(),
        };
        let md = render_markdown(&report).expect("render markdown");
        assert!(md.starts_with(&format!("# {REPORT_TITLE}\n")));
        assert!(md.contains(&format!(
            "- **Benchmark run branch / commit / tree**: `{branch}` / `{commit}` / `{tree}`"
        )));
        assert!(md.contains(&format!("- **Provenance note**: {DEFAULT_PROVENANCE_NOTE}")));
        assert!(md.contains("- **Scope note**: scope note text"));
        assert!(md.contains("listed separately from measured serialized proof sizes"));
    }

    #[test]
    fn committed_summary_json_matches_committed_markdown_report() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let plans = load_all_plans(root.join("repro/data/cap128.json")).expect("load cap128.json");
        assert_eq!(plans.len(), 20);

        let summary_text =
            fs::read_to_string(root.join("results/benchmark_summary.json")).expect("read summary");
        let report: SuiteReport = serde_json::from_str(&summary_text).expect("parse SuiteReport");
        assert_eq!(report.title, CAP128_REPORT_TITLE);
        assert!(!report.provenance_note.is_empty());
        assert_eq!(report.git_commit.len(), 40);
        assert!(report.git_commit.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(report.git_tree.len(), 40);
        assert!(report.git_tree.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(report.pow_bits, 0);
        assert_eq!(report.records.len(), 20);

        // Verify strict ordering by (d, r0_den) ascending matching cap128.json.
        let order_keys: Vec<(usize, usize)> =
            report.records.iter().map(|r| (r.d, r.r0_den)).collect();
        let mut sorted_keys = order_keys.clone();
        sorted_keys.sort();
        assert_eq!(
            order_keys, sorted_keys,
            "committed cap128 records must be ordered by (m, r0_den) ascending"
        );

        // Verify results/raw/ contains exactly 60 raw JSON files (20 configs x 3 reps).
        let raw_dir = root.join("results/raw");
        let raw_entries: Vec<PathBuf> = fs::read_dir(&raw_dir)
            .expect("read results/raw")
            .map(|e| e.expect("raw dir entry").path())
            .collect();
        assert_eq!(
            raw_entries.len(),
            60,
            "expected exactly 60 raw JSON files in results/raw"
        );

        let mut recomputed_records = Vec::with_capacity(20);
        for (plan, rec) in plans.iter().zip(report.records.iter()) {
            let expected_name = cap128_config_name(plan);
            assert_eq!(rec.config_name, expected_name);
            assert_eq!(rec.mode, "RBRKS");
            assert_eq!(rec.policy.as_deref(), Some("cap128"));
            assert_eq!(rec.hash_backend, Blake3Backend::NAME);
            assert_eq!(rec.prover_threads, 32);
            assert_eq!(rec.reps, 3);
            assert_eq!(rec.ext_degree, plan.ext);
            assert_eq!(rec.d, plan.d);
            assert_eq!(rec.r0_den, 1usize << plan.r);
            assert_eq!(rec.target, plan.target);
            assert_eq!(rec.g, plan.g);
            assert_eq!(rec.z, plan.z);
            assert!(rec.security_bits_analytic >= 100.0);
            assert!(rec.completeness_ok && rec.transcript_sync_ok && rec.proof_parse_ok);

            // Re-aggregate the 3 committed raw JSON files.
            let mut rep_records = Vec::with_capacity(3);
            for rep in 0..3 {
                let expected_seed = cap128_default_seed(plan, rep);
                let raw_path = raw_dir.join(format!("{expected_name}_blake3_32t_rep{rep}.json"));
                let raw_text = fs::read_to_string(&raw_path)
                    .unwrap_or_else(|e| panic!("missing raw file {}: {e}", raw_path.display()));
                let raw_rec: BenchmarkRecord = serde_json::from_str(&raw_text)
                    .unwrap_or_else(|e| panic!("invalid raw JSON {}: {e}", raw_path.display()));
                validate_resume_rep_record(
                    &raw_rec,
                    &expected_name,
                    Blake3Backend::NAME,
                    32,
                    expected_seed,
                    &raw_path,
                )
                .unwrap_or_else(|e| panic!("raw rep validation failed: {e}"));
                rep_records.push(raw_rec);
            }
            recomputed_records
                .push(aggregate_rep_records(&rep_records).expect("recompute aggregate"));
        }

        // Verify re-aggregating all 60 raw JSON files reproduces results/benchmark_summary.json byte-for-byte.
        let recomputed_report = SuiteReport {
            records: recomputed_records,
            ..report.clone()
        };
        let recomputed_summary_json =
            serde_json::to_string_pretty(&recomputed_report).expect("serialize recomputed summary");
        assert_eq!(recomputed_summary_json, summary_text);

        let rendered_csv =
            render_cap128_csv(&recomputed_report.records).expect("render cap128 csv");
        let committed_csv =
            fs::read_to_string(root.join("results/benchmark_cap128.csv")).expect("read csv");
        assert_eq!(rendered_csv, committed_csv);

        let rendered_md =
            render_cap128_markdown(&recomputed_report).expect("render cap128 markdown");
        let committed_md =
            fs::read_to_string(root.join("results/benchmark_report.md")).expect("read report md");
        assert_eq!(rendered_md, committed_md);
    }
}

use clap::{Parser, Subcommand, ValueEnum};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use sift_code::field::{F, GOLDILOCKS_P, K, verify_field_parameters};
use sift_code::hash::{Blake3Backend, HashBackend, Sha3Backend};
use sift_code::metrics::{BenchmarkRecord, median_f64, median_u64, peak_rss_kib};
use sift_code::pcs::{Commitment, commit, open, verify_bytes};
use sift_code::plan::{CORE_CONFIGS, ConfigSpec, find_config_spec, load_all_plans, select_plan};
use sift_code::poly::mle_f;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const REPORT_TITLE: &str = "Sift — Prototype Benchmark Report";
const DEFAULT_PROVENANCE_NOTE: &str = "Benchmark records were generated from the recorded benchmark-run branch, commit, and tree; subsequent documentation, comment, or metadata-only updates leave protocol code and numeric records unchanged.";

#[derive(Debug, Clone, Copy, ValueEnum)]
enum HashArg {
    Sha3,
    Blake3,
}

#[derive(Parser)]
#[command(
    name = "bench_runner",
    about = "Reproducible benchmark runner for Sift"
)]
struct Cli {
    /// Path to repro/data/plans.json.
    #[arg(long, default_value = "repro/data/plans.json")]
    plans: PathBuf,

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
        #[arg(long, default_value_t = 0x5eed_2026)]
        seed: u64,
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    /// Run the full benchmark suite by spawning a fresh isolated subprocess per configuration
    /// so every Peak RSS measurement is unpolluted, and aggregate JSON/CSV/Markdown reports.
    Suite {
        /// Output directory for JSON, CSV, and Markdown reports.
        #[arg(long, default_value = "results")]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 3)]
        reps: usize,
        /// Also measure 1-thread Commit/Open for 1T vs 32T prover comparison.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        include_1t_prover: bool,
        /// Also measure BLAKE3 comparison on all selected configurations at 32T.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        include_blake3: bool,
        /// Optional list of specific config names (defaults to all CORE_CONFIGS).
        #[arg(long)]
        configs: Vec<String>,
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

fn rand_k(rng: &mut ChaCha20Rng) -> K {
    K::new(rand_f(rng), rand_f(rng))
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

fn run_single_typed<H: HashBackend>(
    plans_path: &Path,
    spec: &ConfigSpec,
    prover_threads: usize,
    reps: usize,
    seed: u64,
) -> Result<BenchmarkRecord, Box<dyn std::error::Error>> {
    if reps == 0 {
        return Err("reps must be at least 1".into());
    }
    verify_field_parameters()?;
    let plans = load_all_plans(plans_path)?;
    let plan = select_plan(&plans, spec)?;
    let analytic = plan.analytic_summary()?;

    let prover_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(prover_threads)
        .build()?;
    let verify32_pool = rayon::ThreadPoolBuilder::new().num_threads(32).build()?;
    // Wake worker threads once so one-time OS thread creation does not skew timed sections.
    prover_pool.broadcast(|_| {});
    verify32_pool.broadcast(|_| {});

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

    let mut v1_total = Vec::with_capacity(reps);
    let mut v1_parse = Vec::with_capacity(reps);
    let mut v1_mk = Vec::with_capacity(reps);
    let mut v1_dom = Vec::with_capacity(reps);

    let mut v32_total = Vec::with_capacity(reps);
    let mut v32_parse = Vec::with_capacity(reps);
    let mut v32_mk = Vec::with_capacity(reps);
    let mut v32_dom = Vec::with_capacity(reps);

    let mut commit_bytes_all = Vec::with_capacity(reps);
    let mut open_bytes_all = Vec::with_capacity(reps);
    let mut total_bytes_all = Vec::with_capacity(reps);
    let mut v_mk_nodes = Vec::with_capacity(reps);
    let mut v_mk_perms = Vec::with_capacity(reps);
    let mut v_fs_hashes = Vec::with_capacity(reps);
    let mut v_fs_perms = Vec::with_capacity(reps);
    let mut v_tot_hashes = Vec::with_capacity(reps);
    let mut v_tot_perms = Vec::with_capacity(reps);

    let mut completeness_ok = true;
    let mut transcript_sync_ok = true;
    let mut proof_parse_ok = true;
    let mut peak_rss_after_commit_mib = 0.0f64;

    for rep in 0..reps {
        let mut rng = ChaCha20Rng::seed_from_u64(seed.wrapping_add(rep as u64 * 0x9e37_79b9));
        let msg: Vec<F> = (0..(1usize << plan.d)).map(|_| rand_f(&mut rng)).collect();
        let z: Vec<K> = (0..plan.d).map(|_| rand_k(&mut rng)).collect();
        let y = prover_pool.install(|| mle_f(&msg, &z));

        let (cm, st, cm_m) = prover_pool.install(|| commit::<H>(&plan, msg))?;
        if rep == 0 {
            peak_rss_after_commit_mib = peak_rss_kib() as f64 / 1024.0;
        }
        let cm_bytes = cm.to_bytes();
        let cm_len = cm_bytes.len();
        if cm_len != Commitment::expected_bytes(&plan) || cm_len != analytic.expected_commit_bytes {
            proof_parse_ok = false;
        }

        let (_proof, proof_bytes, op_m) = prover_pool.install(|| open::<H>(&cm, &st, &z, y))?;
        // Free ProverState before verifier timing so memory is clean.
        drop(st);
        if proof_bytes.len() != op_m.proof_bytes
            || cm_len + proof_bytes.len() != op_m.total_comm_bytes
        {
            proof_parse_ok = false;
        }

        let v1_m = verify_bytes::<H>(&plan, &cm_bytes, &z, y, &proof_bytes, false)?;
        let v32_m = verify32_pool
            .install(|| verify_bytes::<H>(&plan, &cm_bytes, &z, y, &proof_bytes, true))?;

        let sync_ok = v1_m.final_link_hex == op_m.final_link_hex
            && v1_m.final_round_index == op_m.final_round_index
            && v1_m.final_link_hex == v32_m.final_link_hex
            && v1_m.fs_requests == cm_m.commit_fs_requests + op_m.open_fs_requests
            && v1_m.total_compressed_draws == plan.field_draws[1];
        if !sync_ok {
            transcript_sync_ok = false;
        }
        if v1_m.merkle_total_nodes != v32_m.merkle_total_nodes {
            completeness_ok = false;
        }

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
        config_name: spec.name.to_string(),
        is_core: spec.is_core,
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

        analytic_total_kib: analytic.expected_total_kib,
        analytic_commit_bytes: analytic.expected_commit_bytes,
        analytic_open_kib: analytic.expected_open_kib,
        analytic_tree_nodes: analytic.expected_tree_nodes,
        analytic_tree_perms: analytic.expected_tree_perms,
        analytic_init_table_mib: analytic.analytic_init_table_bytes as f64 / (1024.0 * 1024.0),
        analytic_peak_ext_table_mib: analytic.analytic_peak_ext_table_bytes as f64
            / (1024.0 * 1024.0),
        analytic_compressed_draws: plan.field_draws[1],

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

fn write_csv(records: &[BenchmarkRecord], path: &Path) -> Result<(), Box<dyn std::error::Error>> {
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
    fs::write(path, csv)?;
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

fn write_markdown(report: &SuiteReport, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let md = render_markdown(report)?;
    fs::write(path, md)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.cmd {
        Cmd::Single {
            config,
            hash,
            prover_threads,
            reps,
            seed,
            out_json,
        } => {
            let spec = find_config_spec(&config)
                .ok_or_else(|| format!("unknown config name '{config}'"))?;
            let record = match hash {
                HashArg::Sha3 => {
                    run_single_typed::<Sha3Backend>(&cli.plans, spec, prover_threads, reps, seed)?
                }
                HashArg::Blake3 => {
                    run_single_typed::<Blake3Backend>(&cli.plans, spec, prover_threads, reps, seed)?
                }
            };
            let json = serde_json::to_string_pretty(&record)?;
            if let Some(path) = out_json {
                if let Some(parent) = path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)?;
                    }
                }
                fs::write(&path, &json)?;
            }
            println!(
                "[{}] hash={} T={} analytic={:.2}KiB meas={:.2}KiB commit={:.1}ms open={:.1}ms v1t={:.2}ms v32t={:.2}ms rss={:.1}/{:.1}MiB v_hashes={:.2}k ok={}/{}/{}",
                record.config_name,
                record.hash_backend,
                record.prover_threads,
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
            configs,
        } => {
            fs::create_dir_all(&out_dir)?;
            let raw_dir = out_dir.join("raw");
            fs::create_dir_all(&raw_dir)?;
            let exe = std::env::current_exe()?;

            let selected_names: Vec<String> = if configs.is_empty() {
                CORE_CONFIGS.iter().map(|c| c.name.to_string()).collect()
            } else {
                configs
            };

            let mut jobs: Vec<(String, &'static str, usize)> = Vec::new();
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

            let mut records = Vec::with_capacity(jobs.len());
            for (name, hash_str, threads) in jobs {
                let raw_path = raw_dir.join(format!("{name}_{hash_str}_{threads}t.json"));
                eprintln!(
                    "==> Running isolated subprocess: config={name}, hash={hash_str}, prover_threads={threads}, reps={reps}"
                );
                let status = Command::new(&exe)
                    .arg("--plans")
                    .arg(&cli.plans)
                    .arg("single")
                    .arg("--config")
                    .arg(&name)
                    .arg("--hash")
                    .arg(hash_str)
                    .arg("--prover-threads")
                    .arg(threads.to_string())
                    .arg("--reps")
                    .arg(reps.to_string())
                    .arg("--out-json")
                    .arg(&raw_path)
                    .status()?;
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
                title: REPORT_TITLE.to_string(),
                git_commit,
                git_tree,
                git_branch,
                provenance_note: DEFAULT_PROVENANCE_NOTE.to_string(),
                rustc_version: capture_cmd_stdout("rustc", &["--version"]),
                cpu_model: cpu_model_name(),
                pow_bits: 0,
                security_target: "Pure interactive RBRKS 100-bit (Q = p^2, 16B extension, target = 106, g = 106, sum(local errors) <= 2^-100, no MCA tail, direct terminal verification)".to_string(),
                whir_comparison_note: "Published WHIR benchmarks (ACFY24b Sec. 6) enable m - log2(rho) - 3 bits of proof-of-work and use BLAKE3 Merkle trees with Keccak/SHA3 transcripts, whereas all measurements in this experiment use PoW=0 (with default SHA3-256 136B rate / 16B header and optional BLAKE3 comparison). No measured soundness is claimed.".to_string(),
                records,
            };

            let summary_json = out_dir.join("benchmark_summary.json");
            let summary_csv = out_dir.join("benchmark_core.csv");
            let summary_md = out_dir.join("benchmark_report.md");

            fs::write(&summary_json, serde_json::to_string_pretty(&report)?)?;
            write_csv(&report.records, &summary_csv)?;
            write_markdown(&report, &summary_md)?;
            eprintln!(
                "Wrote reports:\n  {}\n  {}\n  {}",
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
        let summary_text =
            fs::read_to_string(root.join("results/benchmark_summary.json")).expect("read summary");
        let report: SuiteReport = serde_json::from_str(&summary_text).expect("parse SuiteReport");
        assert_eq!(report.title, REPORT_TITLE);
        assert!(!report.provenance_note.is_empty());
        assert_eq!(report.git_commit.len(), 40);
        assert_eq!(report.git_tree.len(), 40);
        assert!(!report.records.is_empty());
        for rec in &report.records {
            assert_eq!(rec.mode, "RBRKS");
            assert!(rec.security_bits_analytic >= 100.0);
            assert!(rec.completeness_ok && rec.transcript_sync_ok && rec.proof_parse_ok);
        }
        let rendered = render_markdown(&report).expect("render markdown");
        let committed_md =
            fs::read_to_string(root.join("results/benchmark_report.md")).expect("read report md");
        assert_eq!(rendered, committed_md);
    }
}

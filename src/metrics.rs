use serde::{Deserialize, Serialize};
use std::fs;

fn default_ext_degree() -> usize {
    2
}

fn default_target_or_g() -> u32 {
    106
}

/// Read current process peak RSS (VmHWM) in KiB from /proc/self/status, falling back to getrusage.
pub fn peak_rss_kib() -> u64 {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(num) = rest.split_whitespace().next() {
                    if let Ok(v) = num.parse::<u64>() {
                        return v;
                    }
                }
            }
        }
    }
    rusage_maxrss_kib()
}

/// Read current resident set size (VmRSS) in KiB from /proc/self/status.
pub fn current_rss_kib() -> u64 {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(num) = rest.split_whitespace().next() {
                    if let Ok(v) = num.parse::<u64>() {
                        return v;
                    }
                }
            }
        }
    }
    0
}

pub fn rusage_maxrss_kib() -> u64 {
    // SAFETY: `libc::rusage` is a plain C struct where all-zero initialization is valid,
    // and `getrusage` populates it for the calling process.
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
            usage.ru_maxrss.max(0) as u64
        } else {
            0
        }
    }
}

pub fn median_f64(values: &[f64]) -> f64 {
    assert!(!values.is_empty());
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

pub fn median_u64(values: &[u64]) -> u64 {
    assert!(!values.is_empty());
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2
    }
}

/// Per-configuration benchmark record separating analytic expectations from measured values.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkRecord {
    pub config_name: String,
    pub is_core: bool,
    pub hash_backend: String,
    pub prover_threads: usize,
    pub reps: usize,
    pub mode: String,
    pub d: usize,
    pub r0_den: usize,
    pub shrink: usize,
    pub allow_large_lists: bool,
    pub pow_bits: u32,
    pub security_bits_analytic: f64,

    // Extension & schedule metadata (defaulted for backwards compatibility with existing JSON)
    #[serde(default = "default_ext_degree")]
    pub ext_degree: usize,
    #[serde(default = "default_target_or_g")]
    pub target: u32,
    #[serde(default = "default_target_or_g")]
    pub g: u32,
    #[serde(default)]
    pub z: usize,
    #[serde(default)]
    pub policy: Option<String>,
    #[serde(default)]
    pub r_schedule: String,
    #[serde(default)]
    pub b_schedule: String,
    #[serde(default)]
    pub logn_schedule: String,
    #[serde(default)]
    pub first_radius_pct: f64,
    #[serde(default)]
    pub seed: Option<u64>,

    // Analytic expectations (from plans.json / cap128.json — distinct from measured values!)
    pub analytic_total_kib: f64,
    pub analytic_commit_bytes: usize,
    pub analytic_open_kib: f64,
    pub analytic_tree_nodes: f64,
    pub analytic_tree_perms: f64,
    pub analytic_init_table_mib: f64,
    pub analytic_peak_ext_table_mib: f64,
    pub analytic_compressed_draws: u64,

    // Measured proof size & verification checks
    pub measured_commit_bytes: usize,
    pub measured_open_bytes_median: u64,
    pub measured_total_bytes_median: u64,
    pub measured_total_kib_median: f64,
    pub completeness_ok: bool,
    pub transcript_sync_ok: bool,
    pub proof_parse_ok: bool,

    // Measured Commit times (median of reps, ms)
    pub commit_total_ms: f64,
    pub commit_encoding_ms: f64,
    pub commit_merkle_ms: f64,
    pub commit_initial_eval_ms: f64,

    // Measured Open times (median of reps, ms)
    pub open_total_ms: f64,
    pub open_folds_ms: f64,
    pub open_sumcheck_ms: f64,
    pub open_reencoding_ms: f64,
    pub open_reencoding_ntt_ms: f64,
    pub open_reencoding_merkle_ms: f64,
    pub open_reencoding_eval_ms: f64,
    pub open_multiproof_ms: f64,

    // Combined prover time (Commit + Open, ms)
    pub prover_commit_plus_open_ms: f64,

    // Measured Verify 1T times (median of reps, ms)
    pub verify_1t_total_ms: f64,
    pub verify_1t_parse_transcript_ms: f64,
    pub verify_1t_merkle_ms: f64,
    pub verify_1t_domain_ops_ms: f64,

    // Measured Verify 32T comparison times (median of reps, ms)
    pub verify_32t_total_ms: f64,
    pub verify_32t_parse_transcript_ms: f64,
    pub verify_32t_merkle_ms: f64,
    pub verify_32t_domain_ops_ms: f64,

    // Measured verifier hash work
    pub verify_merkle_nodes_median: u64,
    pub verify_merkle_perms_median: u64,
    pub verify_fs_hash_calls_median: u64,
    pub verify_fs_perms_median: u64,
    pub verify_total_hashes_median: u64,
    pub verify_total_perms_median: u64,
    pub verify_hashes_x1e3: f64,
    pub verify_perms_x1e3: f64,

    // Measured Peak RSS in this dedicated process (MiB)
    pub peak_rss_after_commit_mib: f64,
    pub peak_rss_total_mib: f64,

    // Raw per-rep arrays for auditability
    pub raw_commit_ms: Vec<f64>,
    pub raw_open_ms: Vec<f64>,
    pub raw_verify_1t_ms: Vec<f64>,
    pub raw_verify_32t_ms: Vec<f64>,
    pub raw_total_bytes: Vec<u64>,

    // Extended per-rep breakdowns & status (defaulted for backwards compatibility)
    #[serde(default)]
    pub raw_seeds: Vec<u64>,
    #[serde(default)]
    pub raw_commit_bytes: Vec<usize>,
    #[serde(default)]
    pub raw_open_bytes: Vec<u64>,
    #[serde(default)]
    pub raw_commit_encoding_ms: Vec<f64>,
    #[serde(default)]
    pub raw_commit_merkle_ms: Vec<f64>,
    #[serde(default)]
    pub raw_commit_initial_eval_ms: Vec<f64>,
    #[serde(default)]
    pub raw_open_folds_ms: Vec<f64>,
    #[serde(default)]
    pub raw_open_sumcheck_ms: Vec<f64>,
    #[serde(default)]
    pub raw_open_reencoding_ms: Vec<f64>,
    #[serde(default)]
    pub raw_open_reencoding_ntt_ms: Vec<f64>,
    #[serde(default)]
    pub raw_open_reencoding_merkle_ms: Vec<f64>,
    #[serde(default)]
    pub raw_open_reencoding_eval_ms: Vec<f64>,
    #[serde(default)]
    pub raw_open_multiproof_ms: Vec<f64>,
    #[serde(default)]
    pub raw_prover_total_ms: Vec<f64>,
    #[serde(default)]
    pub raw_verify_1t_parse_transcript_ms: Vec<f64>,
    #[serde(default)]
    pub raw_verify_1t_merkle_ms: Vec<f64>,
    #[serde(default)]
    pub raw_verify_1t_domain_ops_ms: Vec<f64>,
    #[serde(default)]
    pub raw_verify_32t_parse_transcript_ms: Vec<f64>,
    #[serde(default)]
    pub raw_verify_32t_merkle_ms: Vec<f64>,
    #[serde(default)]
    pub raw_verify_32t_domain_ops_ms: Vec<f64>,
    #[serde(default)]
    pub raw_peak_rss_after_commit_mib: Vec<f64>,
    #[serde(default)]
    pub raw_peak_rss_total_mib: Vec<f64>,
    #[serde(default)]
    pub raw_completeness_ok: Vec<bool>,
    #[serde(default)]
    pub raw_transcript_sync_ok: Vec<bool>,
    #[serde(default)]
    pub raw_proof_parse_ok: Vec<bool>,
}

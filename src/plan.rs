use crate::field::{CUBIC_EXT_DEGREE, EXT_DEGREE, F, GOLDILOCKS_P, QUADRATIC_NON_RESIDUE};
use num_bigint::BigUint;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::Path;

/// Single-table raw byte cap enforced by policy = "cap128" (128 GiB).
pub const CAP128_TABLE_BYTES_LIMIT: u64 = 128u64 << 30;

fn default_mode() -> String {
    "RBRKS".to_string()
}

fn default_true() -> bool {
    true
}

fn default_ext_2() -> usize {
    EXT_DEGREE
}

fn default_106() -> u32 {
    106
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlockKind {
    /// List-bound fold with fresh evaluations (c > 0).
    D,
    /// List-bound fold with shared evaluations only (c = 0).
    S,
}

impl BlockKind {
    pub const fn as_u8(self) -> u8 {
        match self {
            BlockKind::D => 0,
            BlockKind::S => 1,
        }
    }

    pub const fn has_fresh_evals(self) -> bool {
        matches!(self, BlockKind::D)
    }
}

/// Exact schedule step parsed from repro/data/plans.json.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanStep {
    pub d: usize,
    pub r: usize,
    pub b: usize,
    #[serde(rename = "A")]
    pub agreement: u64,
    pub t: usize,
    pub kind: BlockKind,
    pub h: usize,
    pub c: usize,
    #[serde(rename = "Lbits")]
    pub l_bits: u32,
    #[serde(rename = "E")]
    pub mca_exceptions: u128,
    pub order: i32,
    pub groups: usize,
}

impl PlanStep {
    /// Leaf width B = 2^b.
    pub const fn width(&self) -> usize {
        1usize << self.b
    }

    /// Log2 domain size u = d + r - b.
    pub const fn log_n(&self) -> usize {
        self.d + self.r - self.b
    }

    /// Domain size n = 2^(d + r - b).
    pub const fn domain_size(&self) -> usize {
        1usize << self.log_n()
    }

    /// Row polynomial degree bound k = 2^(d - b).
    pub const fn row_degree_bound(&self) -> usize {
        1usize << (self.d - self.b)
    }

    /// Analytic raw table byte footprint n * 2^b * elem_bytes (8B base F, 8*ext B extension).
    pub const fn analytic_table_bytes_for_ext(&self, is_first: bool, ext: usize) -> u64 {
        let elem_bytes = if is_first {
            F::BYTES as u64
        } else {
            (F::BYTES * ext) as u64
        };
        (1u64 << (self.d + self.r)) * elem_bytes
    }

    /// Analytic raw table byte footprint for the default quadratic extension (8B base F, 16B K2).
    pub const fn analytic_table_bytes(&self, is_first: bool) -> u64 {
        self.analytic_table_bytes_for_ext(is_first, EXT_DEGREE)
    }
}

/// Exact schedule plan parsed from repro/data/plans.json or repro/data/cap128.json.
/// Large derived fields such as JSON `T` and `C` are intentionally ignored and recomputed
/// exactly with `BigUint` from `(ext, g)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(alias = "m")]
    pub d: usize,
    pub r: usize,
    #[serde(rename = "use", default = "default_true")]
    pub allow_large_lists: bool,
    #[serde(default)]
    pub weights: [u64; 2],
    #[serde(default)]
    pub shrink: usize,
    pub z: usize,
    /// Must be 0 (direct terminal verification against explicit g in K^{2^z}; no terminal sumcheck).
    #[serde(default)]
    pub tail: u8,
    /// Extension degree [E : F_p] in {2, 3}; defaults to 2 for legacy plans.json.
    #[serde(default = "default_ext_2")]
    pub ext: usize,
    /// Per-step target security parameter; defaults to 106 for legacy plans.json.
    #[serde(default = "default_106")]
    pub target: u32,
    /// Collinearity/list-size threshold parameter g (T = floor(p^ext / 2^(g+1))); defaults to 106.
    #[serde(default = "default_106")]
    pub g: u32,
    /// Optional schedule policy tag (e.g. Some("cap128")).
    #[serde(default)]
    pub policy: Option<String>,
    /// Optional analytic expected communication bytes recorded in cap128.json.
    #[serde(default)]
    pub expected_bytes: Option<f64>,
    #[serde(default)]
    pub cost: [f64; 3],
    pub steps: Vec<PlanStep>,
    #[serde(default)]
    pub field_draws: [u64; 2],
    pub security: f64,
}

#[derive(Debug, Clone)]
pub struct PlanError(pub String);

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "plan error: {}", self.0)
    }
}

impl std::error::Error for PlanError {}

/// Analytic summary recomputed directly from a Plan (distinct from measured RSS/time).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyticSummary {
    pub expected_total_bytes: f64,
    pub expected_total_kib: f64,
    pub expected_commit_bytes: usize,
    pub expected_open_bytes: f64,
    pub expected_open_kib: f64,
    pub expected_tree_nodes: f64,
    pub expected_tree_perms: f64,
    pub expected_mult: u64,
    pub analytic_init_table_bytes: u64,
    pub analytic_peak_ext_table_bytes: u64,
    pub computed_field_draws: [u64; 2],
    pub security_bits: f64,
}

/// Named configuration selector for the Sift benchmark suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfigSpec {
    pub name: &'static str,
    pub is_core: bool,
    pub mode: &'static str,
    pub d: usize,
    pub r: usize,
    pub allow_large_lists: bool,
    pub shrink: usize,
    pub weights: [u64; 2],
    pub expected_kib_2dp: &'static str,
    pub description: &'static str,
}

/// The 41 core Sift benchmark configurations covering all feasible (m, R0) pairs for
/// m in {18, 20, 22, 24, 26, 28} and R0 in {1/2, 1/4, 1/8, 1/16} (shrink=1, Local & Johnson,
/// plus m24_r16_s0_local; pure interactive RBRKS, Q = p^2, direct terminal, weights=[0,0]).
pub const CORE_CONFIGS: [ConfigSpec; 41] = [
    ConfigSpec {
        name: "m18_r2_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 18,
        r: 1,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "90.98",
        description: "m=18, R0=1/2, shrink=1, Local, init table 4 MiB, peak K 4 MiB",
    },
    ConfigSpec {
        name: "m18_r2_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 18,
        r: 1,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "108.47",
        description: "m=18, R0=1/2, shrink=1, Johnson, init table 4 MiB, peak K 4 MiB",
    },
    ConfigSpec {
        name: "m18_r4_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 18,
        r: 2,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "68.42",
        description: "m=18, R0=1/4, shrink=1, Local, init table 8 MiB, peak K 4 MiB",
    },
    ConfigSpec {
        name: "m18_r4_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 18,
        r: 2,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "77.92",
        description: "m=18, R0=1/4, shrink=1, Johnson, init table 8 MiB, peak K 8 MiB",
    },
    ConfigSpec {
        name: "m18_r8_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 18,
        r: 3,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "57.03",
        description: "m=18, R0=1/8, shrink=1, Local, init table 16 MiB, peak K 16 MiB",
    },
    ConfigSpec {
        name: "m18_r8_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 18,
        r: 3,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "64.90",
        description: "m=18, R0=1/8, shrink=1, Johnson, init table 16 MiB, peak K 16 MiB",
    },
    ConfigSpec {
        name: "m18_r16_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 18,
        r: 4,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "50.52",
        description: "m=18, R0=1/16, shrink=1, Local, init table 32 MiB, peak K 32 MiB",
    },
    ConfigSpec {
        name: "m18_r16_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 18,
        r: 4,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "56.46",
        description: "m=18, R0=1/16, shrink=1, Johnson, init table 32 MiB, peak K 32 MiB",
    },
    ConfigSpec {
        name: "m20_r2_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 20,
        r: 1,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "110.88",
        description: "m=20, R0=1/2, shrink=1, Local, init table 16 MiB, peak K 16 MiB",
    },
    ConfigSpec {
        name: "m20_r2_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 20,
        r: 1,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "133.61",
        description: "m=20, R0=1/2, shrink=1, Johnson, init table 16 MiB, peak K 16 MiB",
    },
    ConfigSpec {
        name: "m20_r4_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 20,
        r: 2,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "83.30",
        description: "m=20, R0=1/4, shrink=1, Local, init table 32 MiB, peak K 16 MiB",
    },
    ConfigSpec {
        name: "m20_r4_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 20,
        r: 2,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "94.41",
        description: "m=20, R0=1/4, shrink=1, Johnson, init table 32 MiB, peak K 32 MiB",
    },
    ConfigSpec {
        name: "m20_r8_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 20,
        r: 3,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "70.38",
        description: "m=20, R0=1/8, shrink=1, Local, init table 64 MiB, peak K 64 MiB",
    },
    ConfigSpec {
        name: "m20_r8_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 20,
        r: 3,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "78.66",
        description: "m=20, R0=1/8, shrink=1, Johnson, init table 64 MiB, peak K 64 MiB",
    },
    ConfigSpec {
        name: "m20_r16_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 20,
        r: 4,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "62.38",
        description: "m=20, R0=1/16, shrink=1, Local, init table 128 MiB, peak K 128 MiB",
    },
    ConfigSpec {
        name: "m20_r16_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 20,
        r: 4,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "69.10",
        description: "m=20, R0=1/16, shrink=1, Johnson, init table 128 MiB, peak K 128 MiB",
    },
    ConfigSpec {
        name: "m22_r2_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 22,
        r: 1,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "134.24",
        description: "m=22, R0=1/2, shrink=1, Local, init table 64 MiB, peak K 64 MiB",
    },
    ConfigSpec {
        name: "m22_r2_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 22,
        r: 1,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "161.17",
        description: "m=22, R0=1/2, shrink=1, Johnson, init table 64 MiB, peak K 64 MiB",
    },
    ConfigSpec {
        name: "m22_r4_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 22,
        r: 2,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "99.30",
        description: "m=22, R0=1/4, shrink=1, Local, init table 128 MiB, peak K 128 MiB",
    },
    ConfigSpec {
        name: "m22_r4_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 22,
        r: 2,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "113.56",
        description: "m=22, R0=1/4, shrink=1, Johnson, init table 128 MiB, peak K 128 MiB",
    },
    ConfigSpec {
        name: "m22_r8_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 22,
        r: 3,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "83.30",
        description: "m=22, R0=1/8, shrink=1, Local, init table 256 MiB, peak K 256 MiB",
    },
    ConfigSpec {
        name: "m22_r8_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 22,
        r: 3,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "93.26",
        description: "m=22, R0=1/8, shrink=1, Johnson, init table 256 MiB, peak K 256 MiB",
    },
    ConfigSpec {
        name: "m22_r16_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 22,
        r: 4,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "73.93",
        description: "m=22, R0=1/16, shrink=1, Local, init table 512 MiB, peak K 512 MiB",
    },
    ConfigSpec {
        name: "m22_r16_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 22,
        r: 4,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "81.43",
        description: "m=22, R0=1/16, shrink=1, Johnson, init table 512 MiB, peak K 512 MiB",
    },
    ConfigSpec {
        name: "m24_r2_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 24,
        r: 1,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "154.56",
        description: "m=24, R0=1/2, shrink=1, Local, init table 256 MiB, peak K 256 MiB",
    },
    ConfigSpec {
        name: "m24_r2_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 24,
        r: 1,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "185.54",
        description: "m=24, R0=1/2, shrink=1, Johnson, init table 256 MiB, peak K 256 MiB",
    },
    ConfigSpec {
        name: "m24_r4_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 24,
        r: 2,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "114.99",
        description: "m=24, R0=1/4, shrink=1, Local, init table 512 MiB, peak K 512 MiB",
    },
    ConfigSpec {
        name: "m24_r4_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 24,
        r: 2,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "131.01",
        description: "m=24, R0=1/4, shrink=1, Johnson, init table 512 MiB, peak K 512 MiB",
    },
    ConfigSpec {
        name: "m24_r8_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 24,
        r: 3,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "102.28",
        description: "m=24, R0=1/8, shrink=1, Local, init table 1024 MiB, peak K 1024 MiB",
    },
    ConfigSpec {
        name: "m24_r8_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 24,
        r: 3,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "117.31",
        description: "m=24, R0=1/8, shrink=1, Johnson, init table 1024 MiB, peak K 1024 MiB",
    },
    ConfigSpec {
        name: "m24_r16_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 24,
        r: 4,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "102.51",
        description: "m=24, R0=1/16, shrink=1, Local, init table 2048 MiB, peak K 1024 MiB",
    },
    ConfigSpec {
        name: "m24_r16_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 24,
        r: 4,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "120.43",
        description: "m=24, R0=1/16, shrink=1, Johnson, init table 2048 MiB, peak K 1024 MiB",
    },
    ConfigSpec {
        name: "m26_r2_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 26,
        r: 1,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "186.75",
        description: "m=26, R0=1/2, shrink=1, Local, init table 1024 MiB, peak K 512 MiB",
    },
    ConfigSpec {
        name: "m26_r2_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 26,
        r: 1,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "220.81",
        description: "m=26, R0=1/2, shrink=1, Johnson, init table 1024 MiB, peak K 1024 MiB",
    },
    ConfigSpec {
        name: "m26_r4_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 26,
        r: 2,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "173.03",
        description: "m=26, R0=1/4, shrink=1, Local, init table 2048 MiB, peak K 512 MiB",
    },
    ConfigSpec {
        name: "m26_r4_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 26,
        r: 2,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "211.07",
        description: "m=26, R0=1/4, shrink=1, Johnson, init table 2048 MiB, peak K 512 MiB",
    },
    ConfigSpec {
        name: "m26_r8_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 26,
        r: 3,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "178.56",
        description: "m=26, R0=1/8, shrink=1, Local, init table 4096 MiB, peak K 1024 MiB",
    },
    ConfigSpec {
        name: "m26_r8_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 26,
        r: 3,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "224.43",
        description: "m=26, R0=1/8, shrink=1, Johnson, init table 4096 MiB, peak K 1024 MiB",
    },
    ConfigSpec {
        name: "m28_r2_s1_local",
        is_core: true,
        mode: "RBRKS",
        d: 28,
        r: 1,
        allow_large_lists: true,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "303.85",
        description: "m=28, R0=1/2, shrink=1, Local, init table 4096 MiB, peak K 512 MiB",
    },
    ConfigSpec {
        name: "m28_r2_s1_johnson",
        is_core: true,
        mode: "RBRKS",
        d: 28,
        r: 1,
        allow_large_lists: false,
        shrink: 1,
        weights: [0, 0],
        expected_kib_2dp: "380.36",
        description: "m=28, R0=1/2, shrink=1, Johnson, init table 4096 MiB, peak K 1024 MiB",
    },
    ConfigSpec {
        name: "m24_r16_s0_local",
        is_core: true,
        mode: "RBRKS",
        d: 24,
        r: 4,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "102.51",
        description: "m=24, R0=1/16, shrink=0, Local relaxed no-halving (coincides with s1 under F_p2 T > e+1)",
    },
];

/// Optional non-core configurations (remaining feasible shrink=0 schedules across m in
/// {18, 20, 22, 24, 26, 28} and R0 in {1/2, 1/4, 1/8, 1/16}) present in repro/data/plans.json.
pub const OPTIONAL_CONFIGS: [ConfigSpec; 39] = [
    ConfigSpec {
        name: "m18_r2_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 18,
        r: 1,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "89.48",
        description: "Optional: m=18, R0=1/2, shrink=0, Local",
    },
    ConfigSpec {
        name: "m18_r2_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 18,
        r: 1,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "105.03",
        description: "Optional: m=18, R0=1/2, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m18_r4_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 18,
        r: 2,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "66.87",
        description: "Optional: m=18, R0=1/4, shrink=0, Local",
    },
    ConfigSpec {
        name: "m18_r4_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 18,
        r: 2,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "75.23",
        description: "Optional: m=18, R0=1/4, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m18_r8_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 18,
        r: 3,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "55.77",
        description: "Optional: m=18, R0=1/8, shrink=0, Local",
    },
    ConfigSpec {
        name: "m18_r8_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 18,
        r: 3,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "63.64",
        description: "Optional: m=18, R0=1/8, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m18_r16_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 18,
        r: 4,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "49.58",
        description: "Optional: m=18, R0=1/16, shrink=0, Local",
    },
    ConfigSpec {
        name: "m18_r16_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 18,
        r: 4,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "55.52",
        description: "Optional: m=18, R0=1/16, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m20_r2_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 20,
        r: 1,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "109.75",
        description: "Optional: m=20, R0=1/2, shrink=0, Local",
    },
    ConfigSpec {
        name: "m20_r2_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 20,
        r: 1,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "127.95",
        description: "Optional: m=20, R0=1/2, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m20_r4_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 20,
        r: 2,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "80.35",
        description: "Optional: m=20, R0=1/4, shrink=0, Local",
    },
    ConfigSpec {
        name: "m20_r4_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 20,
        r: 2,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "90.45",
        description: "Optional: m=20, R0=1/4, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m20_r8_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 20,
        r: 3,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "67.97",
        description: "Optional: m=20, R0=1/8, shrink=0, Local",
    },
    ConfigSpec {
        name: "m20_r8_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 20,
        r: 3,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "75.70",
        description: "Optional: m=20, R0=1/8, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m20_r16_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 20,
        r: 4,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "60.57",
        description: "Optional: m=20, R0=1/16, shrink=0, Local",
    },
    ConfigSpec {
        name: "m20_r16_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 20,
        r: 4,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "66.73",
        description: "Optional: m=20, R0=1/16, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m22_r2_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 22,
        r: 1,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "131.38",
        description: "Optional: m=22, R0=1/2, shrink=0, Local",
    },
    ConfigSpec {
        name: "m22_r2_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 22,
        r: 1,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "154.01",
        description: "Optional: m=22, R0=1/2, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m22_r4_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 22,
        r: 2,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "96.06",
        description: "Optional: m=22, R0=1/4, shrink=0, Local",
    },
    ConfigSpec {
        name: "m22_r4_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 22,
        r: 2,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "109.35",
        description: "Optional: m=22, R0=1/4, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m22_r8_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 22,
        r: 3,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "80.12",
        description: "Optional: m=22, R0=1/8, shrink=0, Local",
    },
    ConfigSpec {
        name: "m22_r8_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 22,
        r: 3,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "90.09",
        description: "Optional: m=22, R0=1/8, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m22_r16_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 22,
        r: 4,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "72.62",
        description: "Optional: m=22, R0=1/16, shrink=0, Local",
    },
    ConfigSpec {
        name: "m22_r16_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 22,
        r: 4,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "80.12",
        description: "Optional: m=22, R0=1/16, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m24_r2_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 24,
        r: 1,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "151.63",
        description: "Optional: m=24, R0=1/2, shrink=0, Local",
    },
    ConfigSpec {
        name: "m24_r2_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 24,
        r: 1,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "176.32",
        description: "Optional: m=24, R0=1/2, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m24_r4_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 24,
        r: 2,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "113.84",
        description: "Optional: m=24, R0=1/4, shrink=0, Local",
    },
    ConfigSpec {
        name: "m24_r4_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 24,
        r: 2,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "129.86",
        description: "Optional: m=24, R0=1/4, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m24_r8_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 24,
        r: 3,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "102.06",
        description: "Optional: m=24, R0=1/8, shrink=0, Local",
    },
    ConfigSpec {
        name: "m24_r8_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 24,
        r: 3,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "117.09",
        description: "Optional: m=24, R0=1/8, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m24_r16_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 24,
        r: 4,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "120.43",
        description: "Optional: m=24, R0=1/16, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m26_r2_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 26,
        r: 1,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "183.58",
        description: "Optional: m=26, R0=1/2, shrink=0, Local",
    },
    ConfigSpec {
        name: "m26_r2_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 26,
        r: 1,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "220.66",
        description: "Optional: m=26, R0=1/2, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m26_r4_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 26,
        r: 2,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "171.87",
        description: "Optional: m=26, R0=1/4, shrink=0, Local",
    },
    ConfigSpec {
        name: "m26_r4_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 26,
        r: 2,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "209.92",
        description: "Optional: m=26, R0=1/4, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m26_r8_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 26,
        r: 3,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "178.34",
        description: "Optional: m=26, R0=1/8, shrink=0, Local",
    },
    ConfigSpec {
        name: "m26_r8_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 26,
        r: 3,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "224.21",
        description: "Optional: m=26, R0=1/8, shrink=0, Johnson",
    },
    ConfigSpec {
        name: "m28_r2_s0_local",
        is_core: false,
        mode: "RBRKS",
        d: 28,
        r: 1,
        allow_large_lists: true,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "300.68",
        description: "Optional: m=28, R0=1/2, shrink=0, Local",
    },
    ConfigSpec {
        name: "m28_r2_s0_johnson",
        is_core: false,
        mode: "RBRKS",
        d: 28,
        r: 1,
        allow_large_lists: false,
        shrink: 0,
        weights: [0, 0],
        expected_kib_2dp: "380.22",
        description: "Optional: m=28, R0=1/2, shrink=0, Johnson",
    },
];

pub fn find_config_spec(name: &str) -> Option<&'static ConfigSpec> {
    CORE_CONFIGS
        .iter()
        .chain(OPTIONAL_CONFIGS.iter())
        .find(|c| c.name == name)
}

pub fn load_all_plans(path: impl AsRef<Path>) -> Result<Vec<Plan>, PlanError> {
    let text = fs::read_to_string(path.as_ref())
        .map_err(|e| PlanError(format!("failed to read {}: {e}", path.as_ref().display())))?;
    let plans: Vec<Plan> = serde_json::from_str(&text)
        .map_err(|e| PlanError(format!("failed to parse plans.json: {e}")))?;
    Ok(plans)
}

pub fn select_plan(plans: &[Plan], spec: &ConfigSpec) -> Result<Plan, PlanError> {
    let mut matches = plans.iter().filter(|p| {
        p.mode == spec.mode
            && p.d == spec.d
            && p.r == spec.r
            && p.allow_large_lists == spec.allow_large_lists
            && p.shrink == spec.shrink
            && p.weights == spec.weights
    });
    let plan = matches
        .next()
        .ok_or_else(|| PlanError(format!("no plan matched spec {}", spec.name)))?
        .clone();
    if matches.next().is_some() {
        return Err(PlanError(format!(
            "multiple plans matched spec {}",
            spec.name
        )));
    }
    plan.validate()?;
    Ok(plan)
}

/// Canonical config name for a policy="cap128" plan: `cap128_m{d}_r{1<<r}_e{ext}`.
pub fn cap128_config_name(plan: &Plan) -> String {
    format!("cap128_m{}_r{}_e{}", plan.d, 1usize << plan.r, plan.ext)
}

/// Select a unique validated cap128 plan by its canonical config name.
pub fn select_cap128_plan(plans: &[Plan], config_name: &str) -> Result<Plan, PlanError> {
    let mut matches = plans
        .iter()
        .filter(|p| cap128_config_name(p) == config_name);
    let plan = matches
        .next()
        .ok_or_else(|| PlanError(format!("no cap128 plan matched '{config_name}'")))?
        .clone();
    if matches.next().is_some() {
        return Err(PlanError(format!(
            "multiple cap128 plans matched '{config_name}'"
        )));
    }
    plan.validate()?;
    Ok(plan)
}

/// Filter cap128 plans with initial rate parameter `r <= max_r`, preserving input order.
pub fn select_cap128_plans_max_r(plans: &[Plan], max_r: usize) -> Result<Vec<Plan>, PlanError> {
    let mut selected = Vec::new();
    for p in plans {
        if p.r <= max_r {
            p.validate()?;
            selected.push(p.clone());
        }
    }
    if selected.is_empty() {
        return Err(PlanError(format!(
            "no cap128 plans matched max_r <= {max_r}"
        )));
    }
    Ok(selected)
}

/// Pure interactive RBRKS default per-step budgets (target = 106, g = 106) with sum(local errors) <= 2^-100.
pub fn mode_budgets(mode: &str) -> Result<(u32, u32), PlanError> {
    match mode {
        "RBRKS" => Ok((106, 106)),
        other => Err(PlanError(format!(
            "unsupported security mode '{other}' (expected 'RBRKS')"
        ))),
    }
}

/// Partition `dim` coordinates into `groups` consecutive balanced groups whose lengths differ by <= 1.
pub fn balanced_group_sizes(dim: usize, groups: usize) -> Result<Vec<usize>, PlanError> {
    if groups == 0 || groups > dim {
        return Err(PlanError(format!(
            "invalid group count {groups} for dimension {dim}"
        )));
    }
    let base = dim / groups;
    let extra = dim % groups;
    let mut out = Vec::with_capacity(groups);
    for i in 0..groups {
        out.push(base + usize::from(i < extra));
    }
    Ok(out)
}

/// Exact fresh-point group count using exact `BigUint` arithmetic for Q = p^ext and parameter `g`.
pub fn fresh_groups_for_dim_ext(
    mode: &str,
    ext: usize,
    g: u32,
    step: &PlanStep,
    remaining_dim: usize,
) -> Result<usize, PlanError> {
    if step.kind != BlockKind::D || step.c == 0 {
        return Err(PlanError(
            "fresh_groups_for_dim called for non-D step or c == 0".into(),
        ));
    }
    let _ = mode_budgets(mode)?;
    if ext != EXT_DEGREE && ext != CUBIC_EXT_DEGREE {
        return Err(PlanError(format!(
            "unsupported extension degree {ext} (expected 2 or 3)"
        )));
    }
    if remaining_dim == 0 {
        return Err(PlanError("remaining_dim must be >= 1".into()));
    }
    let p_big = BigUint::from(GOLDILOCKS_P);
    let q_big = p_big.pow(ext as u32);
    let q3 = q_big.pow(3);
    let q_pow_c = q_big.pow(step.c as u32);
    let n = 1u64 << step.log_n();
    let e = n - step.agreement;
    let t_thresh: BigUint = &q_big >> ((g + 1) as usize);
    if t_thresh <= BigUint::from(e + 1) {
        return Err(PlanError(format!(
            "collinearity cap violated: T={t_thresh} <= e+1={}",
            e + 1
        )));
    }
    let den = &t_thresh * (&t_thresh - 1u32) * (&t_thresh - BigUint::from(e + 1));
    let rhs = &den * &q_pow_c;

    for j in 1..=remaining_dim {
        let size = remaining_dim / j;
        let extra = remaining_dim % j;
        let deg = (BigUint::from(j + extra) << size) - BigUint::from(j);
        let deg_pow_c = deg.pow(step.c as u32);
        let lhs = (&q3 * &deg_pow_c) << (g as usize);
        if lhs < rhs {
            return Ok(j);
        }
    }
    Err(PlanError(format!(
        "no valid fresh group count for remaining_dim={remaining_dim}, c={}",
        step.c
    )))
}

/// Exact fresh-point group count matching repro/data/search.py and hashwork.py for Q = p^2, g = 106.
pub fn fresh_groups_for_dim(
    mode: &str,
    step: &PlanStep,
    remaining_dim: usize,
) -> Result<usize, PlanError> {
    let (_, g) = mode_budgets(mode)?;
    fresh_groups_for_dim_ext(mode, EXT_DEGREE, g, step, remaining_dim)
}

/// Analytic expected occupied leaves, sibling hashes, and total authenticated nodes in a depth-u binary tree.
pub fn analytic_auth(u: usize, t: usize) -> (f64, f64, f64) {
    let nodes = |i: usize| -> f64 {
        if i == 0 {
            1.0
        } else {
            let two_pow_i = (1u64 << i) as f64;
            -two_pow_i * ((t as f64) * (-2.0_f64.powi(-(i as i32))).ln_1p()).exp_m1()
        }
    };
    let v = nodes(u);
    let internal: f64 = (0..u).map(nodes).sum();
    (v, internal + 1.0 - v, internal + v)
}

impl Plan {
    /// Extension element byte size (16B for ext=2, 24B for ext=3).
    pub const fn ext_elem_bytes(&self) -> usize {
        F::BYTES * self.ext
    }

    /// Exact Q = p^ext computed via `BigUint`.
    pub fn field_size_biguint(&self) -> BigUint {
        BigUint::from(GOLDILOCKS_P).pow(self.ext as u32)
    }

    /// Exact collinearity threshold T = floor(p^ext / 2^(g + 1)) computed via `BigUint`.
    pub fn threshold_t_biguint(&self) -> BigUint {
        self.field_size_biguint() >> ((self.g + 1) as usize)
    }

    /// Exact fresh-point group count for this plan's `(mode, ext, g)`.
    pub fn fresh_groups_for_dim(
        &self,
        step: &PlanStep,
        remaining_dim: usize,
    ) -> Result<usize, PlanError> {
        fresh_groups_for_dim_ext(&self.mode, self.ext, self.g, step, remaining_dim)
    }

    /// Format per-block rate exponents as a comma-separated string (e.g. `"1,13,17,21"`).
    pub fn r_schedule_string(&self) -> String {
        self.steps
            .iter()
            .map(|s| s.r.to_string())
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Format per-block fold widths `b` as a comma-separated string (e.g. `"3,4,4,4"`).
    pub fn b_schedule_string(&self) -> String {
        self.steps
            .iter()
            .map(|s| s.b.to_string())
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Format per-block `log_n` values as a comma-separated string (e.g. `"20,28,28,28"`).
    pub fn logn_schedule_string(&self) -> String {
        self.steps
            .iter()
            .map(|s| s.log_n().to_string())
            .collect::<Vec<_>>()
            .join(",")
    }

    /// First-block decoding radius percentage `100 * (n - A) / n`.
    pub fn first_radius_pct(&self) -> f64 {
        let s0 = &self.steps[0];
        let n = 1u64 << s0.log_n();
        100.0 * (n - s0.agreement) as f64 / n as f64
    }

    /// Whether this plan uses the legacy `FP2_DIRECT_V2` canonical encoding.
    pub fn is_legacy_fp2_v2(&self) -> bool {
        self.policy.is_none() && self.ext == EXT_DEGREE && self.target == 106 && self.g == 106
    }

    /// Validate structural and RBRKS invariants matching repro/data/search.py::verify and cap128.json.
    pub fn validate(&self) -> Result<(), PlanError> {
        let _ = mode_budgets(&self.mode)?;
        if self.ext != EXT_DEGREE && self.ext != CUBIC_EXT_DEGREE {
            return Err(PlanError(format!(
                "unsupported extension degree ext={} (expected 2 or 3)",
                self.ext
            )));
        }
        if self.target == 0 || self.g == 0 {
            return Err(PlanError(format!(
                "invalid security parameters target={}, g={}",
                self.target, self.g
            )));
        }
        if self.steps.is_empty() || self.steps.len() > 16 {
            return Err(PlanError(format!(
                "invalid step count: {}",
                self.steps.len()
            )));
        }
        if self.steps[0].d != self.d || self.steps[0].r != self.r {
            return Err(PlanError(
                "first step (d, r) does not match plan (d, r)".into(),
            ));
        }
        if self.tail != 0 {
            return Err(PlanError(format!(
                "terminal sumcheck disabled: expected tail == 0 (direct terminal mode), got {}",
                self.tail
            )));
        }
        let t_thresh = self.threshold_t_biguint();
        let is_cap128 = self.policy.as_deref() == Some("cap128");

        for (i, step) in self.steps.iter().enumerate() {
            if step.b == 0 || step.b > 8 {
                return Err(PlanError(format!("step {i}: invalid b={}", step.b)));
            }
            if step.d <= step.b {
                return Err(PlanError(format!(
                    "step {i}: d={} must exceed b={}",
                    step.d, step.b
                )));
            }
            let u = step.log_n();
            if u > 32 {
                return Err(PlanError(format!("step {i}: log_n={u} exceeds 32")));
            }
            if step.d + step.r >= usize::BITS as usize {
                return Err(PlanError(format!(
                    "step {i}: table exponent d+r={} overflows usize",
                    step.d + step.r
                )));
            }
            let n = 1u64 << u;
            let k = 1u64 << (step.d - step.b);
            if (GOLDILOCKS_P - 1) % n != 0 {
                return Err(PlanError(format!("step {i}: n={n} does not divide p-1")));
            }
            if step.agreement < k || step.agreement >= n {
                return Err(PlanError(format!(
                    "step {i}: agreement A={} outside [k={k}, n={n})",
                    step.agreement
                )));
            }
            let e = n - step.agreement;
            if t_thresh <= BigUint::from(e + 1) {
                return Err(PlanError(format!(
                    "step {i}: collinearity cap violated (T={t_thresh} <= e+1={})",
                    e + 1
                )));
            }
            if step.mca_exceptions != 0 {
                return Err(PlanError(format!(
                    "step {i}: MCA tail disabled, expected E == 0, got {}",
                    step.mca_exceptions
                )));
            }
            if step.t == 0 || step.t >= 65536 || step.h == 0 || step.h >= 65536 {
                return Err(PlanError(format!(
                    "step {i}: invalid t={} or h={}",
                    step.t, step.h
                )));
            }
            match step.kind {
                BlockKind::D => {
                    if step.c == 0 {
                        return Err(PlanError(format!("step {i}: kind D requires c > 0")));
                    }
                }
                BlockKind::S => {
                    if step.c != 0 {
                        return Err(PlanError(format!("step {i}: kind S requires c == 0")));
                    }
                }
            }
            if step.groups == 0 || step.groups > step.d {
                return Err(PlanError(format!(
                    "step {i}: invalid groups={} for d={}",
                    step.groups, step.d
                )));
            }
            if is_cap128 {
                let table_bytes = step.analytic_table_bytes_for_ext(i == 0, self.ext);
                if table_bytes > CAP128_TABLE_BYTES_LIMIT {
                    return Err(PlanError(format!(
                        "step {i}: table size {table_bytes} B exceeds cap128 limit {CAP128_TABLE_BYTES_LIMIT} B"
                    )));
                }
            }
            if i + 1 < self.steps.len() {
                let next = &self.steps[i + 1];
                if next.d != step.d - step.b {
                    return Err(PlanError(format!(
                        "step {i}->{}: next.d={} != d-b={}",
                        i + 1,
                        next.d,
                        step.d - step.b
                    )));
                }
                if self.policy.is_some() {
                    if next.r <= step.r {
                        return Err(PlanError(format!(
                            "step {i}->{}: next.r={} must strictly increase from r={}",
                            i + 1,
                            next.r,
                            step.r
                        )));
                    }
                } else if next.r <= step.r || next.r > step.r + step.b - self.shrink {
                    return Err(PlanError(format!(
                        "step {i}->{}: next.r={} violates shrink={} from r={}, b={}",
                        i + 1,
                        next.r,
                        self.shrink,
                        step.r,
                        step.b
                    )));
                }
            } else if step.d - step.b != self.z {
                return Err(PlanError(format!(
                    "final step d-b={} != z={}",
                    step.d - step.b,
                    self.z
                )));
            }
        }
        Ok(())
    }

    /// Canonical injective byte serialization binding all protocol and schedule parameters.
    /// Legacy quadratic `plans.json` plans (`policy=None, ext=2, target=106, g=106`) keep the
    /// exact `V2` byte layout; `cap128` / `ext=3` / custom `(target, g)` plans use the domain-
    /// separated `V3` layout binding `ext`, non-residue `7`, `target`, `g`, and `policy`.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(288);
        if self.is_legacy_fp2_v2() {
            out.extend_from_slice(b"SIFT_RS_PCS_PLAN_FP2_DIRECT_V2");
            out.extend_from_slice(&GOLDILOCKS_P.to_le_bytes());
            out.extend_from_slice(&(EXT_DEGREE as u32).to_le_bytes());
            out.extend_from_slice(&QUADRATIC_NON_RESIDUE.to_le_bytes());
        } else {
            out.extend_from_slice(b"SIFT_RS_PCS_PLAN_DIRECT_V3");
            out.extend_from_slice(&GOLDILOCKS_P.to_le_bytes());
            out.extend_from_slice(&(self.ext as u32).to_le_bytes());
            out.extend_from_slice(&QUADRATIC_NON_RESIDUE.to_le_bytes());
            out.extend_from_slice(&self.target.to_le_bytes());
            out.extend_from_slice(&self.g.to_le_bytes());
            match &self.policy {
                None => out.push(0),
                Some(policy) => {
                    out.push(1);
                    out.extend_from_slice(&(policy.len() as u32).to_le_bytes());
                    out.extend_from_slice(policy.as_bytes());
                }
            }
        }
        out.extend_from_slice(&(self.mode.len() as u32).to_le_bytes());
        out.extend_from_slice(self.mode.as_bytes());
        out.extend_from_slice(&(self.d as u32).to_le_bytes());
        out.extend_from_slice(&(self.r as u32).to_le_bytes());
        out.push(u8::from(self.allow_large_lists));
        out.extend_from_slice(&self.weights[0].to_le_bytes());
        out.extend_from_slice(&self.weights[1].to_le_bytes());
        out.extend_from_slice(&(self.shrink as u32).to_le_bytes());
        out.extend_from_slice(&(self.z as u32).to_le_bytes());
        out.push(self.tail);
        out.extend_from_slice(&(self.steps.len() as u32).to_le_bytes());
        for s in &self.steps {
            out.extend_from_slice(&(s.d as u32).to_le_bytes());
            out.extend_from_slice(&(s.r as u32).to_le_bytes());
            out.extend_from_slice(&(s.b as u32).to_le_bytes());
            out.extend_from_slice(&s.agreement.to_le_bytes());
            out.extend_from_slice(&(s.t as u32).to_le_bytes());
            out.push(s.kind.as_u8());
            out.extend_from_slice(&(s.h as u32).to_le_bytes());
            out.extend_from_slice(&(s.c as u32).to_le_bytes());
            out.extend_from_slice(&s.l_bits.to_le_bytes());
            out.extend_from_slice(&s.mca_exceptions.to_le_bytes());
            out.extend_from_slice(&s.order.to_le_bytes());
            out.extend_from_slice(&(s.groups as u32).to_le_bytes());
        }
        out
    }

    /// Recompute analytic expected communication, tree nodes, Keccak-f perms, mult proxy,
    /// analytical table footprints, and [coins, small] draws under direct terminal verification
    /// (8*ext-byte extension elements, no MCA tail, no terminal sumcheck bytes or cost).
    pub fn analytic_summary(&self) -> Result<AnalyticSummary, PlanError> {
        self.validate()?;
        let z = self.z;
        let k_res = 1u64 << z;
        let eq_mult = |w: usize| -> u64 { 2 * ((w - z) as u64) + k_res - 1 };
        let ext_bytes = self.ext_elem_bytes();

        // Explicit terminal vector g in E^{2^z} only (zero terminal sumcheck bytes or mults).
        let mut total_bytes = (ext_bytes * (1usize << z)) as f64;
        let mut total_nodes = 0.0f64;
        let mut total_perms = 0.0f64;
        let mut total_mult = 0u64;
        let mut coins = 0u64;
        let mut small = 0u64;
        let mut peak_ext_bytes = 0u64;

        for (i, a) in self.steps.iter().enumerate() {
            let first = i == 0;
            let big_b = 1usize << a.b;
            let (v, side, nodes) = analytic_auth(a.log_n(), a.t);
            let plain = a.h * (a.b + 1) + (2 + 2 * a.c) * a.b;
            let elem_bytes = if first { F::BYTES } else { ext_bytes };
            total_bytes +=
                32.0 * (1.0 + side) + (elem_bytes * big_b) as f64 * v + (ext_bytes * plain) as f64;
            total_nodes += nodes;

            let extra_perms = (16 + elem_bytes * big_b) / 136;
            total_perms += nodes + (extra_perms as f64) * v;

            let mut mult = (big_b as u64 - 1)
                + (big_b as u64) * (a.t as u64)
                + 2 * (a.b as u64)
                + (a.h * a.b) as u64
                + (a.c * a.b) as u64;
            if first {
                mult += eq_mult(a.d);
            }
            mult += (a.h as u64) * eq_mult(a.d - a.b);
            for fold_i in 0..a.b {
                mult += (a.c as u64) * eq_mult(a.d - fold_i - 1);
            }
            mult += (a.t as u64) * (3 * ((a.d - a.b - z) as u64) + k_res - 1);
            mult += 3 * ((a.h + a.b * a.c + a.t + 1) as u64);
            total_mult += mult;

            if a.kind == BlockKind::D {
                for fold_i in 0..a.b {
                    let w = a.d - 1 - fold_i;
                    let ng = self.fresh_groups_for_dim(a, w)?;
                    coins += (a.c * w + a.c) as u64;
                    small += (ng * a.c + 1) as u64;
                }
            }
            let batch = if i > 0 {
                let prev = &self.steps[i - 1];
                prev.t + prev.h
            } else {
                0
            };
            coins += (a.h * a.d + a.b + batch) as u64;
            small += (a.h * a.groups + a.b + usize::from(batch > 0)) as u64;

            if !first {
                peak_ext_bytes =
                    peak_ext_bytes.max(a.analytic_table_bytes_for_ext(false, self.ext));
            }
        }

        let commit_bytes = 32 + ext_bytes * self.steps[0].h;
        let open_bytes = total_bytes - commit_bytes as f64;
        Ok(AnalyticSummary {
            expected_total_bytes: total_bytes,
            expected_total_kib: total_bytes / 1024.0,
            expected_commit_bytes: commit_bytes,
            expected_open_bytes: open_bytes,
            expected_open_kib: open_bytes / 1024.0,
            expected_tree_nodes: total_nodes,
            expected_tree_perms: total_perms,
            expected_mult: total_mult,
            analytic_init_table_bytes: self.steps[0].analytic_table_bytes_for_ext(true, self.ext),
            analytic_peak_ext_table_bytes: peak_ext_bytes,
            computed_field_draws: [coins, small],
            security_bits: self.security,
        })
    }
}

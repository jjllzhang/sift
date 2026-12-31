//! Sift protocol parameter selection, validation, and exact RBRKS soundness analysis.
//!
//! Start from [`Params`] and call [`Plan::derive`] (or [`crate::ProtocolConfig::derive`]) to
//! synthesize an optimal, verified folding schedule natively in Rust.

pub mod certificates;
mod derive;
pub mod profiles;
mod request;
pub mod security;

use crate::algebra::field::{
    BASE_BYTES, CUBIC_EXT_DEGREE, CUBIC_TRINOMIAL_TAG, EXT_DEGREE, GOLDILOCKS_P,
    QUADRATIC_NON_RESIDUE,
};
use num_bigint::BigUint;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::Path;

pub use certificates::{CERTIFICATES, Certificate, certificates_for, contains_certificate};
pub use derive::{derive_plan, derive_plan_with_prover_weight};
pub use profiles::{
    FrozenCertificate, ProfileBlockRecord, ProfileRecord, ProfileVariant, load_profile_plan,
    load_profile_records, select_profile_record,
};
pub use request::{DecodingRegime, MEM_128G_BYTES, Params, RateSchedule};
pub use security::{
    analytic_auth, analytic_auth_cut, balanced_group_sizes, exact_security_bits,
    fresh_groups_for_dim_ext, mode_budgets,
};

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

fn default_trees() -> usize {
    1
}

/// Folding-block route kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlockKind {
    /// List-bound fold with fresh evaluations (`c > 0`).
    D,
    /// List-bound fold with shared evaluations only (`c == 0`).
    S,
}

impl BlockKind {
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::D => 0,
            Self::S => 1,
        }
    }

    pub const fn has_fresh_evals(self) -> bool {
        matches!(self, Self::D)
    }
}

/// Single folding block inside a Sift schedule [`Plan`].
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
    /// Per-fold agreement loss `d_i` (0 for zero-loss schedules).
    #[serde(default)]
    pub loss: u64,
    /// Physical single-tree leaf log2-width (`0` defaults to `self.b`).
    #[serde(default)]
    pub physical_b: usize,
    /// Number of physical Merkle trees opened at this block (`1` normally, `2` for Canopy block 1).
    #[serde(default = "default_trees")]
    pub trees: usize,
    /// Whether this block authenticates via a truncated subtree-root forest (Canopy block 0).
    #[serde(default)]
    pub subtrees: bool,
    /// Block-level `log2(C_i)` (`0` inherits from `plan.g`).
    #[serde(default)]
    pub log2_c: u32,
    /// Block-level collinearity threshold `T_i` (`0` derives from `plan.g`).
    #[serde(default)]
    pub collinearity_t: u64,
    /// Explicit per-fold fresh power-group counts (overrides `plan.fresh_groups_for_dim` when non-empty).
    #[serde(default)]
    pub fresh_groups: Vec<usize>,
}

impl PlanStep {
    /// Logical leaf width `B = 2^b`.
    pub const fn width(&self) -> usize {
        1usize << self.b
    }

    /// Physical single-tree leaf log2-width (`self.b` when `physical_b == 0`).
    pub const fn physical_b(&self) -> usize {
        if self.physical_b == 0 {
            self.b
        } else {
            self.physical_b
        }
    }

    /// Physical single-tree leaf width `2^{physical_b()}`.
    pub const fn physical_width(&self) -> usize {
        1usize << self.physical_b()
    }

    /// Number of physical Merkle trees for this block (`1` when unset).
    pub const fn num_trees(&self) -> usize {
        if self.trees == 0 { 1 } else { self.trees }
    }

    /// Log2 domain size `u = d + r - b`.
    pub const fn log_n(&self) -> usize {
        self.d + self.r - self.b
    }

    /// Domain size `n = 2^(d + r - b)`.
    pub const fn domain_size(&self) -> usize {
        1usize << self.log_n()
    }

    /// Row polynomial degree bound `k = 2^(d - b)`.
    pub const fn row_degree_bound(&self) -> usize {
        1usize << (self.d - self.b)
    }

    /// Analytic raw table byte footprint `n * 2^b * elem_bytes` (`8 B` base `F`, `8 * ext B` ext).
    pub const fn analytic_table_bytes_for_ext(&self, is_first: bool, ext: usize) -> u64 {
        let elem_bytes = if is_first {
            BASE_BYTES as u64
        } else {
            (BASE_BYTES * ext) as u64
        };
        (1u64 << (self.d + self.r)) * elem_bytes
    }

    /// Physical single-tree raw table byte footprint `2^(log_n + physical_b) * elem_bytes`.
    pub const fn physical_table_bytes_for_ext(&self, is_first: bool, ext: usize) -> u64 {
        let elem_bytes = if is_first {
            BASE_BYTES as u64
        } else {
            (BASE_BYTES * ext) as u64
        };
        (1u64 << (self.log_n() + self.physical_b())) * elem_bytes
    }

    /// Per-fold fresh evaluation power-group count: uses explicit `self.fresh_groups[fold_idx]`
    /// when populated, otherwise falls back to `plan.fresh_groups_for_dim`.
    pub fn fresh_groups_for_fold(&self, plan: &Plan, fold_idx: usize) -> Result<usize, PlanError> {
        if !self.fresh_groups.is_empty() {
            return self.fresh_groups.get(fold_idx).copied().ok_or_else(|| {
                PlanError(format!(
                    "fold_idx {fold_idx} out of bounds for fresh_groups (len {})",
                    self.fresh_groups.len()
                ))
            });
        }
        let remaining_dim = self.d.checked_sub(fold_idx + 1).ok_or_else(|| {
            PlanError(format!(
                "invalid fold_idx {fold_idx} for step dimension {}",
                self.d
            ))
        })?;
        plan.fresh_groups_for_dim(self, remaining_dim)
    }

    /// Normalized prover work in GiB-equivalents (`table_GiB * max(d - b, 8) / 16`), capturing
    /// both RS table size (NTT + Merkle volume) and NTT butterfly depth `log2(k) = d - b`.
    pub fn prover_work_gib_for_ext(&self, is_first: bool, ext: usize) -> f64 {
        let gib = self.analytic_table_bytes_for_ext(is_first, ext) as f64 / (1u64 << 30) as f64;
        let log_k = (self.d - self.b).max(8) as f64;
        gib * (log_k / 16.0)
    }

    /// Decoding radius percentage `100 * (n - A) / n`.
    pub fn radius_pct(&self) -> f64 {
        let n = 1u64 << self.log_n();
        100.0 * (n - self.agreement) as f64 / n as f64
    }
}

/// Configuration for `Sift* with Canopy` subtree-forest commitment and dual-tree block 1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanopyPlan {
    /// Number of early out-of-domain evaluation points on `Z` during commitment.
    pub h_z: usize,
    /// Number of balanced compressed power groups for early `Z` points.
    pub z_groups: usize,
    /// Height of each Merkle subtree in the block-0 forest (`r_0 + 2`).
    pub subtree_height: usize,
    /// Number of `K2` limbs per 256-bit subtree root digest (fixed at `4`).
    pub limbs_per_digest: usize,
}

/// Complete, validated Sift folding schedule derived from [`Params`] or loaded from JSON.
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
    /// Must be 0 (direct terminal verification against explicit `g in E^{2^z}`; no terminal sumcheck).
    #[serde(default)]
    pub tail: u8,
    /// Extension degree `[E : F_p]` in `{2, 3}`.
    #[serde(default = "default_ext_2")]
    pub ext: usize,
    /// Per-step shift-query target security parameter.
    #[serde(default = "default_106")]
    pub target: u32,
    /// Collinearity / list-size threshold parameter `g` (`T = floor(p^ext / 2^(g+1))`).
    #[serde(default = "default_106")]
    pub g: u32,
    /// Optional schedule policy tag (e.g., `Some("mem:128g")`).
    #[serde(default)]
    pub policy: Option<String>,
    /// Optional analytic expected communication bytes.
    #[serde(default)]
    pub expected_bytes: Option<f64>,
    #[serde(default)]
    pub cost: [f64; 3],
    pub steps: Vec<PlanStep>,
    #[serde(default)]
    pub field_draws: [u64; 2],
    pub security: f64,
    /// Optional profile variant name (`"Sift"`, `"Sift*"`, or `"Sift* with Canopy"`).
    #[serde(default)]
    pub variant_name: Option<String>,
    /// Whether non-final rate-switch openings are absorbed into the transcript before `ShiftBatch`.
    #[serde(default)]
    pub authenticated_shift_fs: bool,
    /// Optional Canopy subtree-forest configuration.
    #[serde(default)]
    pub canopy: Option<CanopyPlan>,
}

/// Error returned during schedule derivation, loading, or validation.
#[derive(Debug, Clone)]
pub struct PlanError(pub String);

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "plan error: {}", self.0)
    }
}

impl std::error::Error for PlanError {}

/// Analytic expectations recomputed directly from a [`Plan`].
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

impl Plan {
    /// Derive an optimal, verified Sift schedule for `params` over extension degree `ext` (`2` or `3`).
    pub fn derive(params: &Params, ext: usize) -> Result<Self, PlanError> {
        derive_plan(params, ext)
    }

    /// Derive an optimal, verified Sift schedule minimizing
    /// `bytes + weights[0] * nodes + weights[1] * mult + prover_weight * prover_work_gib`.
    ///
    /// Setting `prover_weight = 0.0` matches [`Plan::derive`] (pure minimum proof size); small
    /// positive values (e.g., `16.0..=64.0` bytes per GiB-equivalent of prover work) trade a
    /// modest proof-size margin to prevent pathological K2/K3 and multi-tree prover cliffs.
    pub fn derive_with_prover_weight(
        params: &Params,
        ext: usize,
        prover_weight: f64,
    ) -> Result<Self, PlanError> {
        derive_plan_with_prover_weight(params, ext, prover_weight)
    }

    /// Derive across both `K2` and `K3` and pick the extension minimizing the joint objective
    /// `joint_score(prover_weight)`.
    pub fn derive_auto(params: &Params, prover_weight: f64) -> Result<Self, PlanError> {
        let p2 = Self::derive_with_prover_weight(params, EXT_DEGREE, prover_weight).ok();
        let p3 = Self::derive_with_prover_weight(params, CUBIC_EXT_DEGREE, prover_weight).ok();
        match (p2, p3) {
            (Some(a), Some(b)) => {
                if a.joint_score(prover_weight) <= b.joint_score(prover_weight) {
                    Ok(a)
                } else {
                    Ok(b)
                }
            }
            (Some(a), None) => Ok(a),
            (None, Some(b)) => Ok(b),
            (None, None) => Err(PlanError(format!(
                "no feasible schedule found over K2 or K3 for {params:?}"
            ))),
        }
    }

    /// Total normalized prover work in GiB-equivalents across all folding blocks.
    pub fn prover_work_gib(&self) -> f64 {
        self.steps
            .iter()
            .enumerate()
            .map(|(i, st)| st.prover_work_gib_for_ext(i == 0, self.ext))
            .sum()
    }

    /// Joint optimization score in byte-equivalents used for comparing schedules and K2 vs K3.
    pub fn joint_score(&self, prover_weight: f64) -> f64 {
        self.cost[0]
            + self.cost[1] * (self.weights[0] as f64)
            + self.cost[2] * (self.weights[1] as f64)
            + self.prover_work_gib() * prover_weight
    }

    /// Parse and validate a single [`Plan`] from a JSON string.
    pub fn from_json(json: &str) -> Result<Self, PlanError> {
        let plan: Self = serde_json::from_str(json)
            .map_err(|e| PlanError(format!("failed to parse plan JSON: {e}")))?;
        plan.validate()?;
        Ok(plan)
    }

    /// Load and validate a single [`Plan`] from a JSON file.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, PlanError> {
        let text = fs::read_to_string(path.as_ref()).map_err(|e| {
            PlanError(format!(
                "failed to read plan file {}: {e}",
                path.as_ref().display()
            ))
        })?;
        Self::from_json(&text)
    }

    /// Load a JSON array of [`Plan`]s from disk (useful for batch schedule files).
    pub fn load_all_json(path: impl AsRef<Path>) -> Result<Vec<Self>, PlanError> {
        let text = fs::read_to_string(path.as_ref()).map_err(|e| {
            PlanError(format!(
                "failed to read plans file {}: {e}",
                path.as_ref().display()
            ))
        })?;
        serde_json::from_str(&text)
            .map_err(|e| PlanError(format!("failed to parse plans JSON: {e}")))
    }

    /// Extension element byte size (`16 B` for `ext = 2`, `24 B` for `ext = 3`).
    pub const fn ext_elem_bytes(&self) -> usize {
        BASE_BYTES * self.ext
    }

    /// Exact `Q = p^ext` computed via `BigUint`.
    pub fn field_size_biguint(&self) -> BigUint {
        BigUint::from(GOLDILOCKS_P).pow(self.ext as u32)
    }

    /// Exact collinearity threshold `T = floor(p^ext / 2^(g + 1))` computed via `BigUint`.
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

    /// Whether this plan uses the `AUTH_V4` canonical parameter serialization.
    pub const fn is_v4_auth(&self) -> bool {
        self.authenticated_shift_fs || self.canopy.is_some() || self.variant_name.is_some()
    }

    /// Whether this plan uses the legacy `FP2_DIRECT_V2` canonical encoding.
    pub fn is_legacy_fp2_v2(&self) -> bool {
        !self.is_v4_auth()
            && self.policy.is_none()
            && self.ext == EXT_DEGREE
            && self.target == 106
            && self.g == 106
    }

    /// Largest single physical raw RS table footprint in bytes across all blocks.
    pub fn largest_raw_table_bytes(&self) -> u64 {
        self.steps
            .iter()
            .enumerate()
            .map(|(i, st)| st.physical_table_bytes_for_ext(i == 0, self.ext))
            .max()
            .unwrap_or(0)
    }

    /// Validate structural and interactive RBRKS invariants.
    pub fn validate(&self) -> Result<(), PlanError> {
        let _ = mode_budgets(&self.mode)?;
        if self.ext != EXT_DEGREE && self.ext != CUBIC_EXT_DEGREE {
            return Err(PlanError(format!(
                "unsupported extension degree ext={} (expected 2 or 3)",
                self.ext
            )));
        }
        if !self.is_v4_auth() && (self.target == 0 || self.g == 0) {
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
        let policy_limit_bytes: Option<u64> = match self.variant_name.as_deref() {
            Some("Sift*" | "Sift* with Canopy") => Some(MEM_128G_BYTES),
            Some("Sift") => None,
            _ => match self.policy.as_deref() {
                Some("cap128" | "mem:128g") => Some(MEM_128G_BYTES),
                Some(tag) => tag.parse::<RateSchedule>().ok().and_then(|s| match s {
                    RateSchedule::Mem { max_table_bytes } => Some(max_table_bytes),
                    RateSchedule::Stepping { .. } => None,
                }),
                None => None,
            },
        };

        if let Some(can) = &self.canopy {
            if !self.authenticated_shift_fs {
                return Err(PlanError(
                    "Canopy plans require authenticated_shift_fs == true".into(),
                ));
            }
            if self.ext != EXT_DEGREE {
                return Err(PlanError(format!(
                    "Canopy requires ext == 2, got {}",
                    self.ext
                )));
            }
            if self.steps.len() < 2 {
                return Err(PlanError("Canopy requires at least 2 blocks".into()));
            }
            if can.limbs_per_digest != 4 {
                return Err(PlanError(format!(
                    "Canopy requires limbs_per_digest == 4, got {}",
                    can.limbs_per_digest
                )));
            }
            let s0 = &self.steps[0];
            let s1 = &self.steps[1];
            if s0.d < s0.b + 2 {
                return Err(PlanError(format!(
                    "Canopy requires a = s0.d - s0.b >= 2, got d={}, b={}",
                    s0.d, s0.b
                )));
            }
            let a = s0.d - s0.b;
            if can.h_z == 0 {
                return Err(PlanError("Canopy requires h_z >= 1".into()));
            }
            if can.z_groups == 0 || can.z_groups > a {
                return Err(PlanError(format!(
                    "Canopy z_groups={} outside 1..={a}",
                    can.z_groups
                )));
            }
            if can.subtree_height != s0.r + 2 {
                return Err(PlanError(format!(
                    "Canopy subtree_height={} != r_0 + 2 ({})",
                    can.subtree_height,
                    s0.r + 2
                )));
            }
            if s0.log_n() < can.subtree_height || s0.log_n() - can.subtree_height != a - 2 {
                return Err(PlanError(format!(
                    "Canopy block 0 log_n={} - subtree_height={} != a - 2 ({})",
                    s0.log_n(),
                    can.subtree_height,
                    a - 2
                )));
            }
            if !s0.subtrees || s0.num_trees() != 1 || s0.physical_b() != s0.b {
                return Err(PlanError(
                    "Canopy block 0 must have subtrees=true, trees=1, physical_b=b".into(),
                ));
            }
            if s1.subtrees
                || s1.num_trees() != 2
                || s1.d != a + 1
                || s1.b < 2
                || s1.physical_b() != s1.b - 1
            {
                return Err(PlanError(format!(
                    "Canopy block 1 invalid: subtrees={}, trees={}, d={} (expected {}), b={}, physical_b={}",
                    s1.subtrees,
                    s1.num_trees(),
                    s1.d,
                    a + 1,
                    s1.b,
                    s1.physical_b()
                )));
            }
        }

        for (i, step) in self.steps.iter().enumerate() {
            if step.b == 0 || step.b > 8 {
                return Err(PlanError(format!("step {i}: invalid b={}", step.b)));
            }
            let phys_b = step.physical_b();
            if phys_b == 0 || phys_b > 8 || phys_b > step.b {
                return Err(PlanError(format!(
                    "step {i}: invalid physical_b={phys_b} for b={}",
                    step.b
                )));
            }
            if self.canopy.is_none() {
                if step.subtrees || step.num_trees() != 1 || phys_b != step.b {
                    return Err(PlanError(format!(
                        "step {i}: non-Canopy plan cannot set subtrees/trees/physical_b"
                    )));
                }
            } else if i >= 2 && (step.subtrees || step.num_trees() != 1 || phys_b != step.b) {
                return Err(PlanError(format!(
                    "step {i}: Canopy blocks >= 2 must have subtrees=false, trees=1, physical_b=b"
                )));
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
            if step.d + step.r >= usize::BITS as usize || u + phys_b >= 64 {
                return Err(PlanError(format!(
                    "step {i}: table exponent d+r={} overflows",
                    step.d + step.r
                )));
            }
            let n = 1u64 << u;
            let k = 1u64 << (step.d - step.b);
            if !(GOLDILOCKS_P - 1).is_multiple_of(n) {
                return Err(PlanError(format!("step {i}: n={n} does not divide p-1")));
            }
            if step.agreement < k || step.agreement >= n {
                return Err(PlanError(format!(
                    "step {i}: agreement A={} outside [k={k}, n={n})",
                    step.agreement
                )));
            }
            if step.collinearity_t > 0 {
                if step.loss > step.agreement - k {
                    return Err(PlanError(format!(
                        "step {i}: loss d={} exceeds A - k = {}",
                        step.loss,
                        step.agreement - k
                    )));
                }
                if u128::from(step.agreement) + u128::from(step.b as u64) * u128::from(step.loss)
                    >= u128::from(n)
                {
                    return Err(PlanError(format!(
                        "step {i}: A + kappa * d >= n ({} + {} * {} >= {n})",
                        step.agreement, step.b, step.loss
                    )));
                }
                let bucket_b = (u128::from(n - step.agreement) + 1) / (u128::from(step.loss) + 1);
                if bucket_b >= u128::from(step.collinearity_t) {
                    return Err(PlanError(format!(
                        "step {i}: lossy collinearity cap violated (B={bucket_b} >= T={})",
                        step.collinearity_t
                    )));
                }
            } else {
                if step.loss != 0 {
                    return Err(PlanError(format!(
                        "step {i}: loss d={} requires explicit collinearity_t > 0",
                        step.loss
                    )));
                }
                let e = n - step.agreement;
                if t_thresh <= BigUint::from(e + 1) {
                    return Err(PlanError(format!(
                        "step {i}: collinearity cap violated (T={t_thresh} <= e+1={})",
                        e + 1
                    )));
                }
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
                    if !step.fresh_groups.is_empty() {
                        if step.fresh_groups.len() != step.b {
                            return Err(PlanError(format!(
                                "step {i}: fresh_groups len {} != b={}",
                                step.fresh_groups.len(),
                                step.b
                            )));
                        }
                        for (fold_idx, &fg) in step.fresh_groups.iter().enumerate() {
                            let rem = step.d - 1 - fold_idx;
                            if fg == 0 || fg > rem {
                                return Err(PlanError(format!(
                                    "step {i} fold {fold_idx}: invalid fresh_groups={fg} for dim={rem}"
                                )));
                            }
                        }
                    }
                }
                BlockKind::S => {
                    if step.c != 0 {
                        return Err(PlanError(format!("step {i}: kind S requires c == 0")));
                    }
                    if !step.fresh_groups.is_empty() {
                        return Err(PlanError(format!(
                            "step {i}: kind S requires empty fresh_groups"
                        )));
                    }
                }
            }
            if step.groups == 0 || step.groups > step.d {
                return Err(PlanError(format!(
                    "step {i}: invalid groups={} for d={}",
                    step.groups, step.d
                )));
            }
            if let Some(limit_bytes) = policy_limit_bytes {
                let table_bytes = step.physical_table_bytes_for_ext(i == 0, self.ext);
                if table_bytes > limit_bytes {
                    return Err(PlanError(format!(
                        "step {i}: physical table size {table_bytes} B exceeds memory budget {limit_bytes} B"
                    )));
                }
            }
            if i + 1 < self.steps.len() {
                let next = &self.steps[i + 1];
                let expected_next_d = if i == 0 && self.canopy.is_some() {
                    step.d - step.b + 1
                } else {
                    step.d - step.b
                };
                if next.d != expected_next_d {
                    return Err(PlanError(format!(
                        "step {i}->{}: next.d={} != expected {expected_next_d}",
                        i + 1,
                        next.d
                    )));
                }
                match self.variant_name.as_deref() {
                    Some("Sift") => {
                        if next.r <= step.r || next.r > step.r + step.b - 1 {
                            return Err(PlanError(format!(
                                "step {i}->{}: Sift requires 1 <= next.r - r <= b - 1 (r={}, next.r={}, b={})",
                                i + 1,
                                step.r,
                                next.r,
                                step.b
                            )));
                        }
                    }
                    Some("Sift*" | "Sift* with Canopy") => {
                        if next.r <= step.r {
                            return Err(PlanError(format!(
                                "step {i}->{}: next.r={} must strictly increase from r={}",
                                i + 1,
                                next.r,
                                step.r
                            )));
                        }
                    }
                    _ => {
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
                    }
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
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(384);
        if self.is_v4_auth() {
            out.extend_from_slice(b"SIFT_RS_PCS_PLAN_AUTH_V4");
            out.extend_from_slice(&GOLDILOCKS_P.to_le_bytes());
            out.extend_from_slice(&(self.ext as u32).to_le_bytes());
            if self.ext == CUBIC_EXT_DEGREE {
                out.extend_from_slice(&(CUBIC_TRINOMIAL_TAG.len() as u32).to_le_bytes());
                out.extend_from_slice(CUBIC_TRINOMIAL_TAG);
            } else {
                out.extend_from_slice(&QUADRATIC_NON_RESIDUE.to_le_bytes());
            }
            match &self.variant_name {
                None => out.push(0),
                Some(name) => {
                    out.push(1);
                    out.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    out.extend_from_slice(name.as_bytes());
                }
            }
            out.push(u8::from(self.authenticated_shift_fs));
            match &self.canopy {
                None => out.push(0),
                Some(can) => {
                    out.push(1);
                    out.extend_from_slice(&(can.h_z as u32).to_le_bytes());
                    out.extend_from_slice(&(can.z_groups as u32).to_le_bytes());
                    out.extend_from_slice(&(can.subtree_height as u32).to_le_bytes());
                    out.extend_from_slice(&(can.limbs_per_digest as u32).to_le_bytes());
                }
            }
            out.extend_from_slice(&(self.d as u32).to_le_bytes());
            out.extend_from_slice(&(self.r as u32).to_le_bytes());
            out.extend_from_slice(&(self.z as u32).to_le_bytes());
            out.push(self.tail);
            out.extend_from_slice(&(self.steps.len() as u32).to_le_bytes());
            for s in &self.steps {
                out.extend_from_slice(&(s.d as u32).to_le_bytes());
                out.extend_from_slice(&(s.r as u32).to_le_bytes());
                out.extend_from_slice(&(s.b as u32).to_le_bytes());
                out.extend_from_slice(&(s.physical_b() as u32).to_le_bytes());
                out.extend_from_slice(&(s.num_trees() as u32).to_le_bytes());
                out.push(u8::from(s.subtrees));
                out.extend_from_slice(&s.agreement.to_le_bytes());
                out.extend_from_slice(&s.loss.to_le_bytes());
                out.extend_from_slice(&(s.t as u32).to_le_bytes());
                out.push(s.kind.as_u8());
                out.extend_from_slice(&(s.h as u32).to_le_bytes());
                out.extend_from_slice(&(s.c as u32).to_le_bytes());
                out.extend_from_slice(&s.l_bits.to_le_bytes());
                out.extend_from_slice(&s.log2_c.to_le_bytes());
                out.extend_from_slice(&s.collinearity_t.to_le_bytes());
                out.extend_from_slice(&(s.groups as u32).to_le_bytes());
                out.extend_from_slice(&(s.fresh_groups.len() as u32).to_le_bytes());
                for &fg in &s.fresh_groups {
                    out.extend_from_slice(&(fg as u32).to_le_bytes());
                }
            }
            return out;
        }
        if self.is_legacy_fp2_v2() {
            out.extend_from_slice(b"SIFT_RS_PCS_PLAN_FP2_DIRECT_V2");
            out.extend_from_slice(&GOLDILOCKS_P.to_le_bytes());
            out.extend_from_slice(&(EXT_DEGREE as u32).to_le_bytes());
            out.extend_from_slice(&QUADRATIC_NON_RESIDUE.to_le_bytes());
        } else {
            out.extend_from_slice(b"SIFT_RS_PCS_PLAN_DIRECT_V3");
            out.extend_from_slice(&GOLDILOCKS_P.to_le_bytes());
            out.extend_from_slice(&(self.ext as u32).to_le_bytes());
            if self.ext == CUBIC_EXT_DEGREE {
                out.extend_from_slice(&(CUBIC_TRINOMIAL_TAG.len() as u32).to_le_bytes());
                out.extend_from_slice(CUBIC_TRINOMIAL_TAG);
            } else {
                out.extend_from_slice(&QUADRATIC_NON_RESIDUE.to_le_bytes());
            }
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
    /// table footprints, and `[coins, compressed_draws]` under direct terminal verification.
    pub fn analytic_summary(&self) -> Result<AnalyticSummary, PlanError> {
        self.validate()?;
        let ext_bytes = self.ext_elem_bytes();
        let mut total_bytes = (ext_bytes * (1usize << self.z)) as f64;
        let mut total_nodes = 0.0f64;
        let mut total_perms = 0.0f64;
        let mut total_mult = 0u64;
        let mut coins = 0u64;
        let mut small = 0u64;
        let mut peak_ext_bytes = 0u64;

        if let Some(can) = &self.canopy {
            // Commitment holds `root_Y` (32 B) and `h_Z` early evaluations on `Z`.
            total_bytes += 32.0 + (ext_bytes * can.h_z) as f64;
            let a = self.steps[0].d - self.steps[0].b;
            coins += (can.h_z * a) as u64;
            small += (can.h_z * can.z_groups) as u64;
        }

        for (i, a) in self.steps.iter().enumerate() {
            let first = i == 0;
            let cut = if a.subtrees {
                let can = self
                    .canopy
                    .as_ref()
                    .expect("validated Canopy plan has canopy config");
                a.log_n() - can.subtree_height
            } else {
                0
            };
            let trees = a.num_trees();
            let phys_width = a.physical_width();
            let (v, side, nodes_per_tree) = analytic_auth_cut(a.log_n(), a.t, cut);
            let nodes = (trees as f64) * nodes_per_tree;
            let plain = a.h * (a.b + 1) + (2 + 2 * a.c) * a.b;
            let elem_bytes = if first { BASE_BYTES } else { ext_bytes };
            let merkle_bytes = if a.subtrees {
                32.0 * side
            } else {
                32.0 * (1.0 + (trees as f64) * side)
            };
            let size = merkle_bytes
                + (elem_bytes * trees * phys_width) as f64 * v
                + (ext_bytes * plain) as f64;
            let (_, _, mult) = security::step_local_cost(a, first, self.ext, self.z);
            let extra_perms = (16 + elem_bytes * phys_width) / 136;

            total_bytes += size;
            total_nodes += nodes;
            total_perms += nodes + (trees as f64) * (extra_perms as f64) * v;
            total_mult += mult;

            if a.kind == BlockKind::D {
                for fold_i in 0..a.b {
                    let w = a.d - 1 - fold_i;
                    let ng = a.fresh_groups_for_fold(self, fold_i)?;
                    coins += (a.c * w + a.c) as u64;
                    small += (ng * a.c + 1) as u64;
                }
            }
            let batch = if i > 0 {
                let prev = &self.steps[i - 1];
                if i == 1
                    && let Some(can) = &self.canopy
                {
                    prev.h + 5 * prev.t + can.h_z
                } else {
                    prev.t + prev.h
                }
            } else {
                0
            };
            coins += (a.h * a.d + a.b + batch) as u64;
            small += (a.h * a.groups + a.b + usize::from(batch > 0)) as u64;

            if !first {
                peak_ext_bytes =
                    peak_ext_bytes.max(a.physical_table_bytes_for_ext(false, self.ext));
            }
        }

        let h_z = self.canopy.as_ref().map_or(0, |c| c.h_z);
        let commit_bytes = 32 + ext_bytes * (h_z + self.steps[0].h);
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
            analytic_init_table_bytes: self.steps[0].physical_table_bytes_for_ext(true, self.ext),
            analytic_peak_ext_table_bytes: peak_ext_bytes,
            computed_field_draws: [coins, small],
            security_bits: self.security,
        })
    }
}

impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(variant) = &self.variant_name {
            writeln!(
                f,
                "Profile: {variant} (AUTH_V4, {:.2} bits, Goldilocks{}, PoW=0)",
                self.security, self.ext
            )?;
            if let Some(can) = &self.canopy {
                writeln!(
                    f,
                    "Canopy:  h_Z={}, z_groups={}, subtree_height={}, limbs_per_digest={}",
                    can.h_z, can.z_groups, can.subtree_height, can.limbs_per_digest
                )?;
            }
        } else {
            let regime = if self.allow_large_lists {
                "Sift"
            } else {
                "Johnson"
            };
            let policy = self.policy.as_deref().unwrap_or("stepping");
            writeln!(
                f,
                "RBRKS ({policy}), {regime}, {:.2} bits (target={}, g={}), Goldilocks{}, PoW=0",
                self.security, self.target, self.g, self.ext
            )?;
        }
        for (i, step) in self.steps.iter().enumerate() {
            let cert = if step.order > 0 {
                format!("Sift(ord={})", step.order)
            } else {
                "Johnson".to_string()
            };
            let extra = if step.subtrees {
                " [forest]".to_string()
            } else if step.num_trees() > 1 {
                format!(
                    " [trees={}, phys_b={}]",
                    step.num_trees(),
                    step.physical_b()
                )
            } else {
                String::new()
            };
            writeln!(
                f,
                "Block {i}: d={:<2} r={:<2} b={} log_n={:<2} queries={:<3} kind={:?} h={:<2} c={} loss={} {cert} (radius={:.2}%){extra}",
                step.d,
                step.r,
                step.b,
                step.log_n(),
                step.t,
                step.kind,
                step.h,
                step.c,
                step.loss,
                step.radius_pct()
            )?;
        }
        writeln!(
            f,
            "Terminal: direct g in K_{}^{{2^{}}} ({} elements)",
            self.ext,
            self.z,
            1usize << self.z
        )?;
        if let Ok(summary) = self.analytic_summary() {
            writeln!(
                f,
                "Analytic: {:.2} KiB total ({} B commit + {:.2} KiB open), {:.0} tree nodes",
                summary.expected_total_kib,
                summary.expected_commit_bytes,
                summary.expected_open_kib,
                summary.expected_tree_nodes
            )?;
        }
        Ok(())
    }
}

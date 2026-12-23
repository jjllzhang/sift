//! Sift protocol parameter selection, validation, and exact RBRKS soundness analysis.
//!
//! Start from [`Params`] and call [`Plan::derive`] (or [`crate::ProtocolConfig::derive`]) to
//! synthesize an optimal, verified folding schedule natively in Rust.

pub mod certificates;
mod derive;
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
pub use request::{DecodingRegime, MEM_128G_BYTES, Params, RateSchedule};
pub use security::{
    analytic_auth, balanced_group_sizes, exact_security_bits, fresh_groups_for_dim_ext,
    mode_budgets,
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
}

impl PlanStep {
    /// Leaf width `B = 2^b`.
    pub const fn width(&self) -> usize {
        1usize << self.b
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

    /// Whether this plan uses the legacy `FP2_DIRECT_V2` canonical encoding.
    pub fn is_legacy_fp2_v2(&self) -> bool {
        self.policy.is_none() && self.ext == EXT_DEGREE && self.target == 106 && self.g == 106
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
        let policy_limit_bytes: Option<u64> = match self.policy.as_deref() {
            Some("cap128" | "mem:128g") => Some(MEM_128G_BYTES),
            Some(tag) => tag.parse::<RateSchedule>().ok().and_then(|s| match s {
                RateSchedule::Mem { max_table_bytes } => Some(max_table_bytes),
                RateSchedule::Stepping { .. } => None,
            }),
            None => None,
        };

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
            if !(GOLDILOCKS_P - 1).is_multiple_of(n) {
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
            if let Some(limit_bytes) = policy_limit_bytes {
                let table_bytes = step.analytic_table_bytes_for_ext(i == 0, self.ext);
                if table_bytes > limit_bytes {
                    return Err(PlanError(format!(
                        "step {i}: table size {table_bytes} B exceeds memory budget {limit_bytes} B"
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

        for (i, a) in self.steps.iter().enumerate() {
            let first = i == 0;
            let (size, nodes, mult) = security::step_local_cost(a, first, self.ext, self.z);
            let (v, _, _) = analytic_auth(a.log_n(), a.t);
            let elem_bytes = if first { BASE_BYTES } else { ext_bytes };
            let extra_perms = (16 + elem_bytes * a.width()) / 136;

            total_bytes += size;
            total_nodes += nodes;
            total_perms += nodes + (extra_perms as f64) * v;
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

impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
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
        for (i, step) in self.steps.iter().enumerate() {
            let cert = if step.order > 0 {
                format!("Sift(ord={})", step.order)
            } else {
                "Johnson".to_string()
            };
            writeln!(
                f,
                "Block {i}: d={:<2} r={:<2} b={} log_n={:<2} queries={:<3} kind={:?} h={:<2} c={} {cert} (radius={:.2}%)",
                step.d,
                step.r,
                step.b,
                step.log_n(),
                step.t,
                step.kind,
                step.h,
                step.c,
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

//! Frozen three-profile (`Sift`, `Sift*`, `Sift* with Canopy`) JSON schedule loader.

use crate::algebra::field::EXT_DEGREE;
use crate::sift::params::{BlockKind, CanopyPlan, Plan, PlanError, PlanStep};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::Path;
use std::str::FromStr;

/// Profile variant in a three-profile parameter table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProfileVariant {
    /// Standard bounded-growth Sift (`1 <= r_{i+1} - r_i <= kappa_i - 1`).
    Sift,
    /// Unconstrained rate-jump Sift* under the 128 GiB single-table cap.
    SiftStar,
    /// Sift* with Canopy subtree-forest commitment and dual-tree block 1.
    Canopy,
}

impl ProfileVariant {
    /// Canonical `name` field in the JSON parameter table.
    pub const fn as_json_name(self) -> &'static str {
        match self {
            Self::Sift => "Sift",
            Self::SiftStar => "Sift*",
            Self::Canopy => "Sift* with Canopy",
        }
    }

    /// Short CLI slug for this variant.
    pub const fn as_slug(self) -> &'static str {
        match self {
            Self::Sift => "sift",
            Self::SiftStar => "sift-star",
            Self::Canopy => "canopy",
        }
    }
}

impl fmt::Display for ProfileVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_json_name())
    }
}

impl FromStr for ProfileVariant {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sift" => Ok(Self::Sift),
            "sift-star" | "sift*" | "siftstar" => Ok(Self::SiftStar),
            "canopy" | "sift* with canopy" | "sift-star-canopy" | "sift-canopy" => Ok(Self::Canopy),
            _ => Err(format!(
                "invalid variant '{s}', options are: sift, sift-star, canopy"
            )),
        }
    }
}

/// Frozen local-intersection certificate representation in a profile JSON block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FrozenCertificate {
    Scalar(u64),
    Tuple(Vec<u64>),
}

/// Single folding block inside a frozen [`ProfileRecord`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileBlockRecord {
    pub m: usize,
    pub kappa: usize,
    pub rate_exponent: usize,
    pub log2_n: usize,
    pub physical_log2_width: usize,
    pub trees: usize,
    pub subtrees: bool,
    #[serde(rename = "A")]
    pub agreement: u64,
    #[serde(rename = "d")]
    pub loss: u64,
    #[serde(rename = "s")]
    pub h: usize,
    pub c: usize,
    pub t: usize,
    #[serde(rename = "log2_C")]
    pub log2_c: u32,
    #[serde(rename = "T")]
    pub collinearity_t: u64,
    pub log2_list_bound: u32,
    pub persistent_groups: usize,
    pub fresh_groups: Vec<usize>,
    pub certificate: FrozenCertificate,
}

/// One frozen profile entry from a multi-profile JSON parameter table (`parameters.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileRecord {
    pub name: String,
    pub m: usize,
    pub rate_exponent: usize,
    pub terminal_elements: usize,
    pub commitment_bytes: usize,
    #[serde(rename = "expected_total_KiB")]
    pub expected_total_kib: f64,
    #[serde(rename = "largest_raw_table_MiB")]
    pub largest_raw_table_mib: f64,
    pub fold_and_query_rounds_including_commit: usize,
    pub normalized_error_upper_rounded_up: f64,
    #[serde(rename = "h_Z")]
    pub h_z: usize,
    #[serde(rename = "Z_groups")]
    pub z_groups: usize,
    pub blocks: Vec<ProfileBlockRecord>,
    #[serde(default)]
    pub subtree_height: Option<usize>,
    #[serde(default)]
    pub limbs_per_digest: Option<usize>,
}

impl ProfileRecord {
    /// Convert this frozen JSON profile into a validated [`Plan`] without running legacy
    /// security formulas or parameter optimizers.
    pub fn to_plan(&self) -> Result<Plan, PlanError> {
        if self.blocks.is_empty() {
            return Err(PlanError(format!("profile '{}' has no blocks", self.name)));
        }
        if !self.terminal_elements.is_power_of_two() || self.terminal_elements == 0 {
            return Err(PlanError(format!(
                "profile '{}': terminal_elements={} is not a power of two",
                self.name, self.terminal_elements
            )));
        }
        let z = self.terminal_elements.trailing_zeros() as usize;

        let canopy = if self.name == ProfileVariant::Canopy.as_json_name() {
            let subtree_height = self.subtree_height.ok_or_else(|| {
                PlanError("Canopy profile missing required subtree_height".into())
            })?;
            let limbs_per_digest = self.limbs_per_digest.ok_or_else(|| {
                PlanError("Canopy profile missing required limbs_per_digest".into())
            })?;
            Some(CanopyPlan {
                h_z: self.h_z,
                z_groups: self.z_groups,
                subtree_height,
                limbs_per_digest,
            })
        } else {
            if self.h_z != 0
                || self.z_groups != 0
                || self.subtree_height.is_some()
                || self.limbs_per_digest.is_some()
            {
                return Err(PlanError(format!(
                    "non-Canopy profile '{}' has unexpected Canopy fields",
                    self.name
                )));
            }
            None
        };

        let mut steps = Vec::with_capacity(self.blocks.len());
        for (idx, blk) in self.blocks.iter().enumerate() {
            let expected_log_n = blk.m + blk.rate_exponent - blk.kappa;
            if blk.log2_n != expected_log_n {
                return Err(PlanError(format!(
                    "profile '{}' block {idx}: log2_n={} != m+r-kappa={expected_log_n}",
                    self.name, blk.log2_n
                )));
            }
            let kind = if blk.c > 0 {
                BlockKind::D
            } else {
                BlockKind::S
            };
            let order = match &blk.certificate {
                FrozenCertificate::Scalar(v) => *v as i32,
                FrozenCertificate::Tuple(vals) => vals.get(1).copied().unwrap_or(1) as i32,
            };
            steps.push(PlanStep {
                d: blk.m,
                r: blk.rate_exponent,
                b: blk.kappa,
                agreement: blk.agreement,
                t: blk.t,
                kind,
                h: blk.h,
                c: blk.c,
                l_bits: blk.log2_list_bound,
                mca_exceptions: 0,
                order,
                groups: blk.persistent_groups,
                loss: blk.loss,
                physical_b: blk.physical_log2_width,
                trees: blk.trees,
                subtrees: blk.subtrees,
                log2_c: blk.log2_c,
                collinearity_t: blk.collinearity_t,
                fresh_groups: blk.fresh_groups.clone(),
            });
        }

        let is_sift = self.name == ProfileVariant::Sift.as_json_name();
        let security = if self.normalized_error_upper_rounded_up > 0.0
            && self.normalized_error_upper_rounded_up.is_finite()
        {
            100.0 - self.normalized_error_upper_rounded_up.log2()
        } else {
            100.0
        };

        let mut plan = Plan {
            mode: "RBRKS".to_string(),
            d: self.m,
            r: self.rate_exponent,
            allow_large_lists: true,
            weights: [0, 0],
            shrink: usize::from(is_sift),
            z,
            tail: 0,
            ext: EXT_DEGREE,
            target: 100,
            g: 100,
            policy: (!is_sift).then(|| "mem:128g".to_string()),
            expected_bytes: Some(self.expected_total_kib * 1024.0),
            cost: [0.0; 3],
            steps,
            field_draws: [0, 0],
            security,
            variant_name: Some(self.name.clone()),
            authenticated_shift_fs: true,
            canopy,
        };

        plan.validate()?;
        let summary = plan.analytic_summary()?;
        plan.cost = [
            summary.expected_total_bytes,
            summary.expected_tree_nodes,
            summary.expected_mult as f64,
        ];
        plan.field_draws = summary.computed_field_draws;
        Ok(plan)
    }
}

/// Load all frozen profile records from a JSON file.
pub fn load_profile_records(path: impl AsRef<Path>) -> Result<Vec<ProfileRecord>, PlanError> {
    let text = fs::read_to_string(path.as_ref()).map_err(|e| {
        PlanError(format!(
            "failed to read profiles file {}: {e}",
            path.as_ref().display()
        ))
    })?;
    serde_json::from_str(&text).map_err(|e| {
        PlanError(format!(
            "failed to parse profiles JSON {}: {e}",
            path.as_ref().display()
        ))
    })
}

/// Select the unique frozen [`ProfileRecord`] matching `(variant, m, rate_exponent)`.
pub fn select_profile_record(
    path: impl AsRef<Path>,
    variant: ProfileVariant,
    m: usize,
    rate_exponent: usize,
) -> Result<ProfileRecord, PlanError> {
    let records = load_profile_records(&path)?;
    let target_name = variant.as_json_name();
    let mut matches = records
        .into_iter()
        .filter(|r| r.name == target_name && r.m == m && r.rate_exponent == rate_exponent);
    let first = matches.next().ok_or_else(|| {
        PlanError(format!(
            "no profile matching variant='{target_name}', m={m}, rate_exponent={rate_exponent} in {}",
            path.as_ref().display()
        ))
    })?;
    if matches.next().is_some() {
        return Err(PlanError(format!(
            "multiple profiles match variant='{target_name}', m={m}, rate_exponent={rate_exponent} in {}",
            path.as_ref().display()
        )));
    }
    Ok(first)
}

/// Load and validate the unique [`Plan`] matching `(variant, m, rate_exponent)` from a profile JSON file.
pub fn load_profile_plan(
    path: impl AsRef<Path>,
    variant: ProfileVariant,
    m: usize,
    rate_exponent: usize,
) -> Result<Plan, PlanError> {
    select_profile_record(path, variant, m, rate_exponent)?.to_plan()
}

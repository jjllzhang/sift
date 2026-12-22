//! User-facing parameter requests for deriving Sift schedules.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Single-table raw byte budget for the 128 GiB memory-budget schedule (`mem:128g`).
pub const MEM_128G_BYTES: u64 = 128u64 << 30;

/// Reed-Solomon list-decoding bound regime used by the schedule planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DecodingRegime {
    /// Sift finite-length local-intersection list-decoding certificates combined with Johnson bounds.
    Sift,
    /// Johnson list-decoding bound only.
    Johnson,
}

impl fmt::Display for DecodingRegime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sift => f.write_str("Sift"),
            Self::Johnson => f.write_str("Johnson"),
        }
    }
}

impl FromStr for DecodingRegime {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "sift" => Ok(Self::Sift),
            "johnson" | "jb" => Ok(Self::Johnson),
            _ => Err(format!(
                "invalid decoding regime '{s}', options are: Sift, Johnson"
            )),
        }
    }
}

/// Rate transition schedule controlling how the code rate evolves across folding blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RateSchedule {
    /// Bounded rate growth: `r < r_next <= r + b - min_shrink`.
    ///
    /// With `min_shrink = 1` (the default), every folding block strictly shrinks the RS table
    /// dimension by at least one bit while increasing the rate parameter `r`.
    Stepping { min_shrink: usize },
    /// Free rate jumps `r_next > r` subject to a per-table raw byte budget `max_table_bytes`
    /// (and the Goldilocks 2-adicity bound `d + r <= 32`).
    Mem { max_table_bytes: u64 },
}

impl RateSchedule {
    /// Default bounded-growth stepping schedule (`min_shrink = 1`).
    pub const STEPPING: Self = Self::Stepping { min_shrink: 1 };

    /// Standard 128 GiB single-table memory-budget schedule (`mem:128g`).
    pub const MEM_128G: Self = Self::Mem {
        max_table_bytes: MEM_128G_BYTES,
    };

    /// Construct a memory-budget schedule whose single-table limit is `gib` GiB.
    pub const fn mem_gib(gib: u64) -> Self {
        Self::Mem {
            max_table_bytes: gib << 30,
        }
    }

    /// Construct a memory-budget schedule whose single-table limit is `mib` MiB.
    pub const fn mem_mib(mib: u64) -> Self {
        Self::Mem {
            max_table_bytes: mib << 20,
        }
    }

    /// Optional policy tag bound into the transcript parameters hash.
    pub fn policy_tag(self) -> Option<String> {
        match self {
            Self::Stepping { .. } => None,
            Self::Mem { max_table_bytes } => {
                if max_table_bytes.is_multiple_of(1u64 << 30) {
                    Some(format!("mem:{}g", max_table_bytes >> 30))
                } else if max_table_bytes.is_multiple_of(1u64 << 20) {
                    Some(format!("mem:{}m", max_table_bytes >> 20))
                } else {
                    Some(format!("mem:{max_table_bytes}b"))
                }
            }
        }
    }
}

impl fmt::Display for RateSchedule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Stepping { min_shrink } => write!(f, "stepping:{min_shrink}"),
            Self::Mem { max_table_bytes } => {
                if max_table_bytes.is_multiple_of(1u64 << 30) {
                    write!(f, "mem:{}g", max_table_bytes >> 30)
                } else if max_table_bytes.is_multiple_of(1u64 << 20) {
                    write!(f, "mem:{}m", max_table_bytes >> 20)
                } else {
                    write!(f, "mem:{max_table_bytes}b")
                }
            }
        }
    }
}

impl FromStr for RateSchedule {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let lower = s.trim().to_ascii_lowercase();
        if lower == "stepping" {
            return Ok(Self::STEPPING);
        }
        if let Some(rest) = lower.strip_prefix("stepping:") {
            let min_shrink = rest
                .parse::<usize>()
                .map_err(|e| format!("invalid stepping min_shrink '{rest}': {e}"))?;
            return Ok(Self::Stepping { min_shrink });
        }
        if let Some(rest) = lower.strip_prefix("mem:") {
            if let Some(num) = rest.strip_suffix("mib").or_else(|| rest.strip_suffix('m')) {
                let mib = num
                    .parse::<u64>()
                    .map_err(|e| format!("invalid MiB budget '{rest}': {e}"))?;
                if mib == 0 {
                    return Err("memory budget must be > 0".to_string());
                }
                return Ok(Self::mem_mib(mib));
            }
            let num = rest
                .strip_suffix("gib")
                .or_else(|| rest.strip_suffix('g'))
                .unwrap_or(rest);
            let gib = num
                .parse::<u64>()
                .map_err(|e| format!("invalid GiB budget '{rest}': {e}"))?;
            if gib == 0 {
                return Err("memory budget must be > 0".to_string());
            }
            return Ok(Self::mem_gib(gib));
        }
        Err(format!(
            "invalid schedule '{s}', options are: stepping, stepping:<min_shrink>, mem:<GiB>g, mem:<MiB>m"
        ))
    }
}

/// High-level protocol request passed to [`crate::ProtocolConfig::derive`] or [`crate::Plan::derive`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Params {
    /// Target pure interactive RBRKS security in bits (`sum(local errors) <= 2^-security_bits`, PoW = 0).
    pub security_bits: u32,
    /// Number of multilinear variables `d` (committed witness length is `2^d`).
    pub num_variables: usize,
    /// Log2 inverse starting code rate `r` (initial rate `R_0 = 2^-r`).
    pub rate: usize,
    /// List-decoding bound regime.
    pub regime: DecodingRegime,
    /// Rate transition schedule across folding blocks.
    pub schedule: RateSchedule,
    /// Optional objective weights `[merkle_node_weight, field_mult_weight]`; `[0, 0]` minimizes
    /// total serialized communication bytes.
    pub weights: [u64; 2],
}

impl Params {
    /// Create a default 100-bit RBRKS parameter request using Sift certificates and
    /// the bounded-memory stepping schedule (`min_shrink = 1`).
    pub const fn new(num_variables: usize, rate: usize) -> Self {
        Self {
            security_bits: 100,
            num_variables,
            rate,
            regime: DecodingRegime::Sift,
            schedule: RateSchedule::STEPPING,
            weights: [0, 0],
        }
    }

    /// Convenience builder setting a single-table memory budget of `gib` GiB (`mem:<gib>g`).
    pub const fn mem_gib(num_variables: usize, rate: usize, gib: u64) -> Self {
        Self {
            schedule: RateSchedule::mem_gib(gib),
            ..Self::new(num_variables, rate)
        }
    }

    /// Convenience builder setting the 128 GiB single-table memory budget (`mem:128g`).
    pub const fn mem_128g(num_variables: usize, rate: usize) -> Self {
        Self {
            schedule: RateSchedule::MEM_128G,
            ..Self::new(num_variables, rate)
        }
    }
}

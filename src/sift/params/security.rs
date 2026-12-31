//! Exact `BigUint` interactive RBRKS soundness analysis and analytic cost model.

use crate::algebra::field::{BASE_BYTES, CUBIC_EXT_DEGREE, EXT_DEGREE, GOLDILOCKS_P};
use crate::sift::params::{BlockKind, Plan, PlanError, PlanStep};
use num_bigint::BigUint;

/// Pure interactive RBRKS default per-step budgets (`target = 106, g = 106`) with
/// `sum(local errors) <= 2^-100`.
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

/// Compressed power-group polynomial degree `((groups + extra) << size) - groups`.
#[inline]
pub(crate) fn power_group_degree(dim: usize, groups: usize) -> BigUint {
    let size = dim / groups;
    let extra = dim % groups;
    (BigUint::from(groups + extra) << size) - BigUint::from(groups)
}

/// Approximate `log2(x)` to full `f64` precision for a positive `BigUint`.
#[inline]
pub(crate) fn biguint_log2(x: &BigUint) -> f64 {
    let bits = x.bits();
    debug_assert!(bits > 0, "log2 of zero");
    if bits <= 53 {
        let digits = x.to_u64_digits();
        let v = digits.first().copied().unwrap_or(0);
        (v as f64).log2()
    } else {
        let shift = (bits - 53) as usize;
        let top: BigUint = x >> shift;
        let v = top.to_u64_digits().first().copied().unwrap_or(1);
        (v as f64).log2() + shift as f64
    }
}

/// Exact `ceil(num * 2^scale / den)` as a `BigUint` (strict rational upper bound).
#[inline]
pub(crate) fn scaled_ceil(num: &BigUint, den: &BigUint, scale: usize) -> BigUint {
    if num.bits() == 0 {
        return BigUint::ZERO;
    }
    let shifted = num << scale;
    let one = BigUint::from(1u8);
    (shifted + den - &one) / den
}

/// Smallest integer `t >= 1` such that `(num / den)^t < 2^-lam`, checked with exact `BigUint`.
pub(crate) fn power_count(num: u64, den: u64, lam: u32) -> usize {
    debug_assert!(num < den);
    if num == 0 {
        return 1;
    }
    let ratio = (num as f64) / (den as f64);
    let mut t = ((f64::from(lam) / -ratio.log2()).floor() as usize).max(1);
    let num_b = BigUint::from(num);
    let den_b = BigUint::from(den);
    while (&num_b.pow(t as u32) << (lam as usize)) >= den_b.pow(t as u32) {
        t += 1;
    }
    while t > 1 && (&num_b.pow((t - 1) as u32) << (lam as usize)) < den_b.pow((t - 1) as u32) {
        t -= 1;
    }
    t
}

/// Smallest integer `s >= 1` such that `(a / b) * (d / q)^s < 2^-g`, checked with exact `BigUint`.
pub(crate) fn need_samples(a: &BigUint, b: &BigUint, d: u64, g: u32, q: &BigUint) -> usize {
    if a.bits() == 0 {
        return 1;
    }
    let est =
        (biguint_log2(a) - biguint_log2(b) + f64::from(g)) / (biguint_log2(q) - (d as f64).log2());
    let mut s = if est.is_finite() && est >= 1.0 {
        est.floor() as usize
    } else {
        1
    };
    let d_b = BigUint::from(d);
    while ((a * d_b.pow(s as u32)) << (g as usize)) >= b * q.pow(s as u32) {
        s += 1;
    }
    while s > 1 && ((a * d_b.pow((s - 1) as u32)) << (g as usize)) < b * q.pow((s - 1) as u32) {
        s -= 1;
    }
    s
}

/// Compute `comb(2^l_bits, 2) = 2^(2*l_bits - 1) - 2^(l_bits - 1)` cleanly without overflow.
#[inline]
pub(crate) fn comb_pow2_choose2(l_bits: u32) -> BigUint {
    if l_bits == 0 {
        return BigUint::ZERO;
    }
    let l = l_bits as usize;
    let hi = BigUint::from(1u8) << (2 * l - 1);
    let lo = BigUint::from(1u8) << (l - 1);
    hi - lo
}

/// Compute `U = sum_{i=0}^{b-1} C^i` where `C = 1 << (g + 2)`.
#[inline]
pub(crate) fn geometric_c_sum(b: usize, g: u32) -> BigUint {
    let shift = (g + 2) as usize;
    let mut u = BigUint::ZERO;
    let one = BigUint::from(1u8);
    for i in 0..b {
        u += &one << (i * shift);
    }
    u
}

/// Exact `Q = p^ext`.
#[inline]
pub(crate) fn field_size_for_ext(ext: usize) -> BigUint {
    BigUint::from(GOLDILOCKS_P).pow(ext as u32)
}

/// Exact fresh-point group count using exact `BigUint` arithmetic for `Q = p^ext` and parameter `g`.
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
    let q_big = field_size_for_ext(ext);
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
        let deg = power_group_degree(remaining_dim, j);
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

/// Exact minimal compressed power-group count `pin` for a block's persistent OOD samples.
pub(crate) fn pin_groups_for_step(
    ext: usize,
    g: u32,
    step: &PlanStep,
) -> Result<(usize, BigUint, BigUint), PlanError> {
    let q = field_size_for_ext(ext);
    let n = 1u64 << step.log_n();
    let e = n - step.agreement;
    let t_thresh: BigUint = &q >> ((g + 1) as usize);
    if t_thresh <= BigUint::from(e + 1) {
        return Err(PlanError(format!(
            "collinearity cap violated: T={t_thresh} <= e+1={}",
            e + 1
        )));
    }
    let den = &t_thresh * (&t_thresh - 1u32) * (&t_thresh - BigUint::from(e + 1));
    let u_sum = geometric_c_sum(step.b, g);
    let c_pow_b = BigUint::from(1u8) << (step.b * (g + 2) as usize);
    let comb_l2 = comb_pow2_choose2(step.l_bits);
    let q_pow_h = q.pow(step.h as u32);

    // seed(deg) = (base_num * deg^h) / base_den
    let (base_num, base_den) = match step.kind {
        BlockKind::D => (comb_l2 * (&u_sum + &c_pow_b), q_pow_h),
        BlockKind::S => {
            let ql3 = (&q << (step.l_bits as usize)).pow(3);
            let num = comb_l2 * (&u_sum + &c_pow_b) * &den + &u_sum * ql3;
            (num, &den * q_pow_h)
        }
    };

    for pin in 1..=step.d {
        let deg = power_group_degree(step.d, pin);
        let deg_h = deg.pow(step.h as u32);
        let seed_num = &base_num * &deg_h;
        if (&seed_num << (g as usize)) < base_den {
            return Ok((pin, seed_num, base_den));
        }
    }
    Err(PlanError(format!(
        "no valid pin group count for step d={}, h={}",
        step.d, step.h
    )))
}

/// Rigorous lower bound on the pure interactive RBRKS security in bits, computed with exact
/// ceiling-scaled `BigUint` arithmetic (`scale = max(g, target) + 256` bits of precision).
///
/// Because every individual rational error term is rounded **upward** to `2^-scale`, any plan
/// returning `sec >= target_bits` strictly satisfies `sum(local_errors) <= 2^-target_bits`.
pub fn exact_security_bits(plan: &Plan) -> Result<f64, PlanError> {
    plan.validate()?;
    if plan.is_v4_auth()
        || plan
            .steps
            .iter()
            .any(|s| s.loss > 0 || s.collinearity_t > 0)
    {
        return Err(PlanError(
            "exact_security_bits applies only to legacy zero-loss derived schedules".into(),
        ));
    }
    let q = field_size_for_ext(plan.ext);
    let g = plan.g;
    let t_thresh: BigUint = &q >> ((g + 1) as usize);
    let c_const = BigUint::from(1u8) << ((g + 2) as usize);
    let scale = (g.max(plan.target) as usize) + 256;

    let mut total_scaled = BigUint::ZERO;
    let q3 = q.pow(3);

    for (i, step) in plan.steps.iter().enumerate() {
        let n = 1u64 << step.log_n();
        let e = n - step.agreement;
        let den = &t_thresh * (&t_thresh - 1u32) * (&t_thresh - BigUint::from(e + 1));

        // 1. Persistent OOD seed error (exact).
        let (min_pin, seed_num, seed_den) = pin_groups_for_step(plan.ext, g, step)?;
        // If step.groups differs from min_pin (e.g. loaded from custom JSON), evaluate at step.groups.
        let (eff_num, eff_den) = if step.groups == min_pin {
            (seed_num, seed_den)
        } else {
            let u_sum = geometric_c_sum(step.b, g);
            let c_pow_b = BigUint::from(1u8) << (step.b * (g + 2) as usize);
            let comb_l2 = comb_pow2_choose2(step.l_bits);
            let q_pow_h = q.pow(step.h as u32);
            let deg_h = power_group_degree(step.d, step.groups).pow(step.h as u32);
            match step.kind {
                BlockKind::D => (comb_l2 * (&u_sum + &c_pow_b) * deg_h, q_pow_h),
                BlockKind::S => {
                    let ql3 = (&q << (step.l_bits as usize)).pow(3);
                    (
                        (comb_l2 * (&u_sum + &c_pow_b) * &den + &u_sum * ql3) * deg_h,
                        &den * q_pow_h,
                    )
                }
            }
        };
        if (&eff_num << (g as usize)) >= eff_den {
            return Err(PlanError(format!(
                "step {i}: seed error does not satisfy < 2^-g for groups={}",
                step.groups
            )));
        }
        total_scaled += scaled_ceil(&eff_num, &eff_den, scale);

        // 2. Fresh evaluation errors for D-blocks.
        if step.kind == BlockKind::D {
            let q_pow_c = q.pow(step.c as u32);
            let fresh_den = &den * &q_pow_c;
            for fold_i in 0..step.b {
                let w = step.d - 1 - fold_i;
                let ng = fresh_groups_for_dim_ext(&plan.mode, plan.ext, g, step, w)?;
                let deg_c = power_group_degree(w, ng).pow(step.c as u32);
                let fresh_num = &q3 * &deg_c;
                total_scaled += scaled_ceil(&fresh_num, &fresh_den, scale);
                total_scaled += scaled_ceil(&BigUint::from(step.c), &q, scale);
            }
        }

        // 3. Per-fold collinearity/bucket error: b * ((T + 1) / Q + 1 / C).
        let fold_t = scaled_ceil(&(&t_thresh + 1u32), &q, scale);
        let fold_c = scaled_ceil(&BigUint::from(1u8), &c_const, scale);
        total_scaled += (fold_t + fold_c) * (step.b as u64);

        // 4. Rate-switch batching error for previous block's pins and queries.
        if i > 0 {
            let prev = &plan.steps[i - 1];
            let batch = prev.t + prev.h;
            if batch > 0 {
                total_scaled += scaled_ceil(&BigUint::from(batch), &q, scale);
            }
        }

        // 5. Shift-query proximity error: ((A - 1) / n)^t.
        let shift_num = BigUint::from(step.agreement - 1).pow(step.t as u32);
        let shift_den = BigUint::from(n).pow(step.t as u32);
        if (&shift_num << (plan.target as usize)) >= shift_den {
            return Err(PlanError(format!(
                "step {i}: shift query error does not satisfy < 2^-target ({})",
                plan.target
            )));
        }
        total_scaled += scaled_ceil(&shift_num, &shift_den, scale);
    }

    if total_scaled.bits() == 0 {
        return Ok(f64::INFINITY);
    }
    Ok(scale as f64 - biguint_log2(&total_scaled))
}

/// Analytic expected `(occupied_leaves, sibling_hashes, total_hashed_nodes)` in a depth-`u`
/// binary Merkle forest truncated at depth `cut` (`0 <= cut <= u`, subtree height `u - cut`)
/// with `t` uniformly sampled queries (deduplicated).
///
/// For `cut == 0`, this is strictly identical to [`analytic_auth`].
pub fn analytic_auth_cut(u: usize, t: usize, cut: usize) -> (f64, f64, f64) {
    debug_assert!(cut <= u);
    let nodes = |i: usize| -> f64 {
        if i == 0 {
            1.0
        } else {
            let two_pow_i = (1u64 << i) as f64;
            -two_pow_i * ((t as f64) * (-2.0_f64.powi(-(i as i32))).ln_1p()).exp_m1()
        }
    };
    let v = nodes(u);
    let v_cut = nodes(cut);
    let internal: f64 = (cut..u).map(nodes).sum();
    (v, internal + v_cut - v, internal + v)
}

/// Analytic expected occupied leaves, sibling hashes, and total authenticated nodes in a
/// depth-`u` binary Merkle tree with `t` uniformly sampled queries (deduplicated).
pub fn analytic_auth(u: usize, t: usize) -> (f64, f64, f64) {
    analytic_auth_cut(u, t, 0)
}

/// Analytic `(bytes, merkle_nodes, field_mults)` cost of one block step under direct terminal
/// verification (`tail == 0`).
pub(crate) fn step_local_cost(
    step: &PlanStep,
    is_first: bool,
    ext: usize,
    z: usize,
) -> (f64, f64, u64) {
    let ext_bytes = BASE_BYTES * ext;
    let big_b = 1usize << step.b;
    let (v, side, nodes) = analytic_auth(step.log_n(), step.t);
    let plain = step.h * (step.b + 1) + (2 + 2 * step.c) * step.b;
    let elem_bytes = if is_first { BASE_BYTES } else { ext_bytes };
    let size = 32.0 * (1.0 + side) + (elem_bytes * big_b) as f64 * v + (ext_bytes * plain) as f64;

    let k_res = 1u64 << z;
    let eq_mult = |w: usize| -> u64 { 2 * ((w - z) as u64) + k_res - 1 };

    let mut mult = (big_b as u64 - 1)
        + (big_b as u64) * (step.t as u64)
        + 2 * (step.b as u64)
        + (step.h * step.b) as u64
        + (step.c * step.b) as u64;
    if is_first {
        mult += eq_mult(step.d);
    }
    mult += (step.h as u64) * eq_mult(step.d - step.b);
    for fold_i in 0..step.b {
        mult += (step.c as u64) * eq_mult(step.d - fold_i - 1);
    }
    mult += (step.t as u64) * (3 * ((step.d - step.b - z) as u64) + k_res - 1);
    mult += 3 * ((step.h + step.b * step.c + step.t + 1) as u64);

    (size, nodes, mult)
}

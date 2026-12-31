//! Dynamic-programming schedule derivation for Sift (`Params -> Plan`).
//!
//! Supports both bounded-growth stepping schedules (`RateSchedule::Stepping`) and
//! memory-budgeted free-rate-jump schedules (`RateSchedule::Mem`, e.g. `mem:128g`), over
//! either `DecodingRegime::Sift` (408 embedded certificates + Johnson) or
//! `DecodingRegime::Johnson` (Johnson bound only), with exact `BigUint` interactive RBRKS
//! soundness verification (`sum(local_errors) <= 2^-security_bits`).

use crate::algebra::field::{BASE_BYTES, CUBIC_EXT_DEGREE, EXT_DEGREE};
use crate::sift::params::certificates::certificates_for;
use crate::sift::params::security::{
    analytic_auth, biguint_log2, comb_pow2_choose2, exact_security_bits, field_size_for_ext,
    geometric_c_sum, need_samples, pin_groups_for_step, power_count, power_group_degree,
    step_local_cost,
};
use crate::sift::params::{
    BlockKind, DecodingRegime, Params, Plan, PlanError, PlanStep, RateSchedule,
};
use num_bigint::BigUint;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::collections::HashMap;

#[inline]
fn isqrt_u128(x: u128) -> u128 {
    if x < 2 {
        return x;
    }
    let mut r = (x as f64).sqrt() as u128;
    // Newton correction for exact floor(sqrt(x)) across full u128 range.
    if r == 0 {
        r = 1;
    }
    loop {
        let next = u128::midpoint(r, x / r);
        if next >= r {
            break;
        }
        r = next;
    }
    while (r + 1).saturating_mul(r + 1) <= x {
        r += 1;
    }
    while r.saturating_mul(r) > x {
        r -= 1;
    }
    r
}

#[derive(Debug, Clone, Copy)]
struct Cost3 {
    bytes: f64,
    nodes: f64,
    mult: u64,
    prover_work: f64,
}

impl Cost3 {
    const fn terminal(ext: usize, z: usize) -> Self {
        Self {
            bytes: (BASE_BYTES * ext * (1usize << z)) as f64,
            nodes: 0.0,
            mult: 0,
            prover_work: 0.0,
        }
    }

    fn add(self, other: Self) -> Self {
        Self {
            bytes: self.bytes + other.bytes,
            nodes: self.nodes + other.nodes,
            mult: self.mult + other.mult,
            prover_work: self.prover_work + other.prover_work,
        }
    }

    fn score(self, weights: [u64; 2], prover_weight: f64) -> f64 {
        self.bytes
            + self.nodes * (weights[0] as f64)
            + (self.mult as f64) * (weights[1] as f64)
            + self.prover_work * prover_weight
    }
}

/// Candidate `(A, l_bits, order)` options for a single `(d, r, b)` layer.
fn candidate_bounds(d: usize, r: usize, b: usize, regime: DecodingRegime) -> Vec<(u64, u32, i32)> {
    let u = d + r - b;
    if u > 32 || d <= b {
        return Vec::new();
    }
    let n = 1u128 << u;
    let k = 1u128 << (d - b);
    let deg_bound = k - 1;
    let mut out = Vec::with_capacity(8);

    // 1. Johnson bound option (order == 0).
    if deg_bound >= 1 && deg_bound < n - 1 {
        let nd = n * deg_bound;
        let a = isqrt_u128(nd) + 1;
        if a < n {
            let num = n * (a - deg_bound);
            let den = a * a - nd;
            let list_bound = num / den;
            let l_bits = 128 - list_bound.leading_zeros();
            out.push((a as u64, l_bits, 0));
        }
    }

    // 2. Sift local-intersection certificates (order > 0).
    if regime == DecodingRegime::Sift {
        for cert in certificates_for(r, u) {
            if u128::from(cert.agreement) >= k && u128::from(cert.agreement) < n {
                out.push((
                    cert.agreement,
                    u32::from(cert.l_bits),
                    i32::from(cert.order),
                ));
            }
        }
    }
    out
}

/// Precomputed per-`(d, r, b)` step options (both `S` and `D` when cheaper) for fixed `(ext, g)`.
/// Notice `h`, `c`, and `non_shift_err` are independent of `target` / `t`.
#[derive(Debug, Clone)]
struct AssistedTemplate {
    d: usize,
    r: usize,
    b: usize,
    agreement: u64,
    kind: BlockKind,
    h: usize,
    c: usize,
    l_bits: u32,
    order: i32,
    /// Approximate non-shift error of this block scaled by `2^security_bits` (for Pareto DP).
    non_shift_err_ratio: f64,
}

impl AssistedTemplate {
    fn instantiate(&self, t: usize) -> PlanStep {
        PlanStep {
            d: self.d,
            r: self.r,
            b: self.b,
            agreement: self.agreement,
            t,
            kind: self.kind,
            h: self.h,
            c: self.c,
            l_bits: self.l_bits,
            mca_exceptions: 0,
            order: self.order,
            groups: 1, // populated with exact `pin_groups_for_step` after DP finishes
            loss: 0,
            physical_b: 0,
            trees: 1,
            subtrees: false,
            log2_c: 0,
            collinearity_t: 0,
            fresh_groups: Vec::new(),
        }
    }
}

/// Context holding precomputed field / security constants for fixed `(ext, g)`.
struct BudgetContext {
    ext: usize,
    g: u32,
    security_bits: u32,
    q: BigUint,
    q3: BigUint,
    log_q: f64,
    t_thresh: BigUint,
    fold_err_each_ratio: f64,
    /// Cached `U_b = sum_{i=0}^{b-1} C^i` and `C^b` for `b in 1..=8`.
    u_sums: [BigUint; 9],
    c_pows: [BigUint; 9],
}

impl BudgetContext {
    fn new(ext: usize, g: u32, security_bits: u32) -> Self {
        let q = field_size_for_ext(ext);
        let q3 = q.pow(3);
        let log_q = biguint_log2(&q);
        let t_thresh: BigUint = &q >> ((g + 1) as usize);
        let fold_t_ratio =
            2.0_f64.powf(biguint_log2(&(&t_thresh + 1u32)) - log_q + f64::from(security_bits));
        let fold_c_ratio = 2.0_f64.powi(security_bits as i32 - (g + 2) as i32);
        let fold_err_each_ratio = fold_t_ratio + fold_c_ratio;

        let u_sums = std::array::from_fn(|b| {
            if b == 0 {
                BigUint::ZERO
            } else {
                geometric_c_sum(b, g)
            }
        });
        let c_pows = std::array::from_fn(|b| BigUint::from(1u8) << (b * (g + 2) as usize));

        Self {
            ext,
            g,
            security_bits,
            q,
            q3,
            log_q,
            t_thresh,
            fold_err_each_ratio,
            u_sums,
            c_pows,
        }
    }

    fn assisted_templates(
        &self,
        d: usize,
        r: usize,
        b: usize,
        regime: DecodingRegime,
        compute_err_ratio: bool,
    ) -> Vec<AssistedTemplate> {
        let u = d + r - b;
        let n = 1u64 << u;
        let bounds = candidate_bounds(d, r, b, regime);
        if bounds.is_empty() {
            return Vec::new();
        }
        let u_sum = &self.u_sums[b];
        let u_plus_cb = u_sum + &self.c_pows[b];
        let one = BigUint::from(1u8);
        let fold_err = (b as f64) * self.fold_err_each_ratio;

        let mut out = Vec::with_capacity(bounds.len() * 2);
        for (agreement, l_bits, order) in bounds {
            let e = n - agreement;
            let e_plus_1 = BigUint::from(e + 1);
            if self.t_thresh <= e_plus_1 {
                continue;
            }
            let den = &self.t_thresh * (&self.t_thresh - 1u32) * (&self.t_thresh - e_plus_1);
            let comb_l2 = comb_pow2_choose2(l_bits);
            let a_h0 = &comb_l2 * &u_plus_cb;
            let ql3 = (&self.q << (l_bits as usize)).pow(3);
            let u_ql3 = u_sum * &ql3;

            // S-route (shared only, c == 0)
            let h0 = need_samples(&a_h0, &one, d as u64, self.g + 1, &self.q);
            let h_s = h0.max(need_samples(&u_ql3, &den, d as u64, self.g + 1, &self.q));

            let err_s = if compute_err_ratio {
                let seed_base_num = &a_h0 * &den + &u_ql3;
                let log_base = biguint_log2(&seed_base_num) - biguint_log2(&den);
                let seed_err = self.approx_seed_err_ratio(log_base, d, h_s);
                fold_err + seed_err
            } else {
                0.0
            };
            out.push(AssistedTemplate {
                d,
                r,
                b,
                agreement,
                kind: BlockKind::S,
                h: h_s,
                c: 0,
                l_bits,
                order,
                non_shift_err_ratio: err_s,
            });

            // D-route (fresh evaluations, c > 0) when strictly cheaper in field elements
            let h_d = need_samples(&a_h0, &one, d as u64, self.g, &self.q);
            let c_d = need_samples(&self.q3, &den, (d - 1) as u64, self.g, &self.q);
            if (b + 1) * h_d + 2 * c_d * b < (b + 1) * h_s {
                let err_d = if compute_err_ratio {
                    let seed_err = if a_h0.bits() == 0 {
                        0.0
                    } else {
                        self.approx_seed_err_ratio(biguint_log2(&a_h0), d, h_d)
                    };
                    let log_den = biguint_log2(&den);
                    let mut fresh_err = 0.0;
                    for fold_i in 0..b {
                        let w = d - 1 - fold_i;
                        fresh_err += self.approx_fresh_err_ratio(log_den, w, c_d);
                        fresh_err +=
                            (c_d as f64) * 2.0_f64.powf(f64::from(self.security_bits) - self.log_q);
                    }
                    fold_err + seed_err + fresh_err
                } else {
                    0.0
                };
                out.push(AssistedTemplate {
                    d,
                    r,
                    b,
                    agreement,
                    kind: BlockKind::D,
                    h: h_d,
                    c: c_d,
                    l_bits,
                    order,
                    non_shift_err_ratio: err_d,
                });
            }
        }
        out
    }

    fn approx_seed_err_ratio(&self, log_base: f64, d: usize, h: usize) -> f64 {
        let limit = -(f64::from(self.g));
        for pin in 1..=d {
            let deg = power_group_degree(d, pin);
            let log_err = log_base + (h as f64) * (biguint_log2(&deg) - self.log_q);
            if log_err < limit {
                return 2.0_f64.powf(log_err + f64::from(self.security_bits));
            }
        }
        2.0_f64.powi(self.security_bits as i32 - self.g as i32)
    }

    fn approx_fresh_err_ratio(&self, log_den: f64, w: usize, c: usize) -> f64 {
        let limit = -(f64::from(self.g));
        let base = 3.0 * self.log_q - log_den;
        for ng in 1..=w {
            let deg = power_group_degree(w, ng);
            let log_err = base + (c as f64) * (biguint_log2(&deg) - self.log_q);
            if log_err < limit {
                return 2.0_f64.powf(log_err + f64::from(self.security_bits));
            }
        }
        2.0_f64.powi(self.security_bits as i32 - self.g as i32)
    }
}

/// Finalize a candidate step sequence into a fully verified `Plan` with exact pin group counts,
/// exact `BigUint` soundness bits, and exact analytic cost / draw counts.
fn finalize_plan(
    params: &Params,
    ext: usize,
    target: u32,
    g: u32,
    z: usize,
    mut steps: Vec<PlanStep>,
) -> Result<Plan, PlanError> {
    for step in &mut steps {
        let (pin, _, _) = pin_groups_for_step(ext, g, step)?;
        step.groups = pin;
    }

    let shrink = match params.schedule {
        RateSchedule::Stepping { min_shrink } => min_shrink,
        RateSchedule::Mem { .. } => 0,
    };
    let policy = params.schedule.policy_tag();

    let mut plan = Plan {
        mode: "RBRKS".to_string(),
        d: params.num_variables,
        r: params.rate,
        allow_large_lists: params.regime == DecodingRegime::Sift,
        weights: params.weights,
        shrink,
        z,
        tail: 0,
        ext,
        target,
        g,
        policy,
        expected_bytes: None,
        cost: [0.0; 3],
        steps,
        field_draws: [0, 0],
        security: 0.0,
        variant_name: None,
        authenticated_shift_fs: false,
        canopy: None,
    };

    let security = exact_security_bits(&plan)?;
    plan.security = security;
    let summary = plan.analytic_summary()?;
    plan.cost = [
        summary.expected_total_bytes,
        summary.expected_tree_nodes,
        summary.expected_mult as f64,
    ];
    plan.field_draws = summary.computed_field_draws;
    if plan.policy.is_some() {
        plan.expected_bytes = Some(summary.expected_total_bytes);
    }
    Ok(plan)
}

/// Exact Stepping DP (`RateSchedule::Stepping { min_shrink }`), matching `search.py`.
fn derive_stepping(
    params: &Params,
    ext: usize,
    min_shrink: usize,
    prover_weight: f64,
) -> Result<Plan, PlanError> {
    let base_target = params.security_bits + 6;
    let base_g = params.security_bits + 6;

    // Normally (bits + 6, bits + 6) succeeds on the first try; if a very large schedule
    // exceeds 2^-security_bits after summing all local errors, tighten budgets slightly.
    for bump in 0..=4u32 {
        let target = base_target + bump;
        let g = base_g + bump;
        let ctx = BudgetContext::new(ext, g, params.security_bits);
        let mut layer_cache: HashMap<(usize, usize, usize), Vec<PlanStep>> = HashMap::new();

        let mut best_all: Option<(Cost3, Vec<PlanStep>, usize)> = None;
        let max_z = 9usize.min(params.num_variables.saturating_sub(1));

        for z in 1..=max_z {
            let mut memo: HashMap<(usize, usize, bool), Option<(Cost3, Vec<PlanStep>)>> =
                HashMap::new();

            #[allow(clippy::too_many_arguments)]
            fn dp_step(
                d: usize,
                r: usize,
                first: bool,
                z: usize,
                min_shrink: usize,
                target: u32,
                prover_weight: f64,
                params: &Params,
                ctx: &BudgetContext,
                layer_cache: &mut HashMap<(usize, usize, usize), Vec<PlanStep>>,
                memo: &mut HashMap<(usize, usize, bool), Option<(Cost3, Vec<PlanStep>)>>,
            ) -> Option<(Cost3, Vec<PlanStep>)> {
                if let Some(cached) = memo.get(&(d, r, first)) {
                    return cached.clone();
                }
                let mut best_sol: Option<(Cost3, Vec<PlanStep>)> = None;
                let mut best_score = f64::INFINITY;
                let max_b = 8usize.min(d.saturating_sub(z));

                for b in 1..=max_b {
                    let nxt = if d - b == z {
                        Some((Cost3::terminal(ctx.ext, z), Vec::new()))
                    } else {
                        if b <= min_shrink {
                            continue;
                        }
                        let mut best_nxt: Option<(Cost3, Vec<PlanStep>)> = None;
                        let mut best_nxt_score = f64::INFINITY;
                        for dr in 1..=(b - min_shrink) {
                            if let Some(cand) = dp_step(
                                d - b,
                                r + dr,
                                false,
                                z,
                                min_shrink,
                                target,
                                prover_weight,
                                params,
                                ctx,
                                layer_cache,
                                memo,
                            ) {
                                let sc = cand.0.score(params.weights, prover_weight);
                                if sc < best_nxt_score {
                                    best_nxt_score = sc;
                                    best_nxt = Some(cand);
                                }
                            }
                        }
                        best_nxt
                    };
                    let Some((nxt_cost, nxt_steps)) = nxt else {
                        continue;
                    };

                    let steps_at_layer = layer_cache.entry((d, r, b)).or_insert_with(|| {
                        let u = d + r - b;
                        if u > 32 || d + r >= usize::BITS as usize {
                            return Vec::new();
                        }
                        let n = 1u64 << u;
                        ctx.assisted_templates(d, r, b, params.regime, false)
                            .into_iter()
                            .map(|tmpl| {
                                let t = power_count(tmpl.agreement - 1, n, target);
                                tmpl.instantiate(t)
                            })
                            .collect()
                    });

                    for step in steps_at_layer.iter() {
                        let (bytes, nodes, mult) = step_local_cost(step, first, ctx.ext, z);
                        let prover_work = step.prover_work_gib_for_ext(first, ctx.ext);
                        let total = Cost3 {
                            bytes,
                            nodes,
                            mult,
                            prover_work,
                        }
                        .add(nxt_cost);
                        let sc = total.score(params.weights, prover_weight);
                        if sc < best_score {
                            best_score = sc;
                            let mut seq = Vec::with_capacity(1 + nxt_steps.len());
                            seq.push(step.clone());
                            seq.extend(nxt_steps.iter().cloned());
                            best_sol = Some((total, seq));
                        }
                    }
                }

                memo.insert((d, r, first), best_sol.clone());
                best_sol
            }

            if let Some((cost, steps)) = dp_step(
                params.num_variables,
                params.rate,
                true,
                z,
                min_shrink,
                target,
                prover_weight,
                params,
                &ctx,
                &mut layer_cache,
                &mut memo,
            ) {
                let sc = cost.score(params.weights, prover_weight);
                let replace = best_all
                    .as_ref()
                    .is_none_or(|(best_c, _, _)| sc < best_c.score(params.weights, prover_weight));
                if replace {
                    best_all = Some((cost, steps, z));
                }
            }
        }

        if let Some((_, steps, z)) = best_all
            && let Ok(plan) = finalize_plan(params, ext, target, g, z, steps)
            && plan.security >= f64::from(params.security_bits)
        {
            return Ok(plan);
        }
    }

    Err(PlanError(format!(
        "no feasible stepping schedule for d={}, r={}, ext={}, security_bits={}",
        params.num_variables, params.rate, ext, params.security_bits
    )))
}

#[derive(Clone)]
struct ParetoEntry {
    cost: Cost3,
    score: f64,
    err_ratio: f64,
    steps: Vec<PlanStep>,
}

/// Keep strictly Pareto-optimal entries (increasing score, strictly decreasing error ratio)
/// with `err_ratio <= max_err`.
fn pareto_prune(mut entries: Vec<ParetoEntry>, max_err: f64) -> Vec<ParetoEntry> {
    entries.retain(|e| e.err_ratio <= max_err);
    entries.sort_by(|a, b| {
        a.score
            .total_cmp(&b.score)
            .then_with(|| a.err_ratio.total_cmp(&b.err_ratio))
    });
    let mut out: Vec<ParetoEntry> = Vec::with_capacity(entries.len().min(8));
    let mut best_err = f64::INFINITY;
    for entry in entries {
        if entry.err_ratio < best_err - 1e-6 {
            best_err = entry.err_ratio;
            out.push(entry);
        }
    }
    out
}

/// Fast cached local cost using a precomputed `(u, t) -> (v, side, nodes)` table.
#[inline]
fn step_local_cost_cached(
    step: &PlanStep,
    is_first: bool,
    ext: usize,
    z: usize,
    auth_cache: &mut HashMap<(usize, usize), (f64, f64, f64)>,
) -> Cost3 {
    let ext_bytes = BASE_BYTES * ext;
    let big_b = 1usize << step.b;
    let u = step.log_n();
    let (v, side, nodes) = *auth_cache
        .entry((u, step.t))
        .or_insert_with(|| analytic_auth(u, step.t));
    let plain = step.h * (step.b + 1) + (2 + 2 * step.c) * step.b;
    let elem_bytes = if is_first { BASE_BYTES } else { ext_bytes };
    let bytes = 32.0 * (1.0 + side) + (elem_bytes * big_b) as f64 * v + (ext_bytes * plain) as f64;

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

    let prover_work = step.prover_work_gib_for_ext(is_first, ext);
    Cost3 {
        bytes,
        nodes,
        mult,
        prover_work,
    }
}

/// Evaluate all `target` budgets for a single `g` under `RateSchedule::Mem`.
fn derive_mem_for_g(
    params: &Params,
    ext: usize,
    max_table_bytes: u64,
    g: u32,
    target_candidates: &[u32],
    prover_weight: f64,
) -> Option<(f64, Plan)> {
    let ext_bytes = (BASE_BYTES * ext) as u64;
    let max_z = 9usize.min(params.num_variables.saturating_sub(1));
    let ctx = BudgetContext::new(ext, g, params.security_bits);
    let mut tmpl_cache: HashMap<(usize, usize, usize), Vec<AssistedTemplate>> = HashMap::new();
    let mut pow_cache: HashMap<(u64, usize, u32), (usize, f64)> = HashMap::new();
    let mut auth_cache: HashMap<(usize, usize), (f64, f64, f64)> = HashMap::new();

    let mut best_plan: Option<(f64, Plan)> = None;

    for &target in target_candidates {
        let mut best_for_budget: Option<f64> = None;

        for z in 1..=max_z {
            let mut memo: HashMap<(usize, usize, bool), Vec<ParetoEntry>> = HashMap::new();

            #[allow(clippy::too_many_arguments)]
            fn dp_capped(
                d: usize,
                r: usize,
                first: bool,
                z: usize,
                max_table_bytes: u64,
                ext_bytes: u64,
                target: u32,
                prover_weight: f64,
                params: &Params,
                ctx: &BudgetContext,
                tmpl_cache: &mut HashMap<(usize, usize, usize), Vec<AssistedTemplate>>,
                pow_cache: &mut HashMap<(u64, usize, u32), (usize, f64)>,
                auth_cache: &mut HashMap<(usize, usize), (f64, f64, f64)>,
                memo: &mut HashMap<(usize, usize, bool), Vec<ParetoEntry>>,
            ) -> Vec<ParetoEntry> {
                if let Some(cached) = memo.get(&(d, r, first)) {
                    return cached.clone();
                }
                let elem_bytes = if first { BASE_BYTES as u64 } else { ext_bytes };
                if d + r > 32 || ((1u64 << (d + r)) * elem_bytes) > max_table_bytes {
                    memo.insert((d, r, first), Vec::new());
                    return Vec::new();
                }

                let mut candidates: Vec<ParetoEntry> = Vec::new();
                let max_b = 8usize.min(d.saturating_sub(z));

                for b in 1..=max_b {
                    let u = d + r - b;
                    if u > 32 {
                        continue;
                    }
                    let nxt_list = if d - b == z {
                        let tc = Cost3::terminal(ctx.ext, z);
                        vec![ParetoEntry {
                            cost: tc,
                            score: tc.score(params.weights, prover_weight),
                            err_ratio: 0.0,
                            steps: Vec::new(),
                        }]
                    } else {
                        let d_next = d - b;
                        let mut max_r_next = 32usize.saturating_sub(d_next);
                        while max_r_next > r
                            && ((1u64 << (d_next + max_r_next)) * ext_bytes) > max_table_bytes
                        {
                            max_r_next -= 1;
                        }
                        if max_r_next <= r {
                            continue;
                        }
                        let mut raw_nxt = Vec::new();
                        for r_next in (r + 1)..=max_r_next {
                            raw_nxt.extend(dp_capped(
                                d_next,
                                r_next,
                                false,
                                z,
                                max_table_bytes,
                                ext_bytes,
                                target,
                                prover_weight,
                                params,
                                ctx,
                                tmpl_cache,
                                pow_cache,
                                auth_cache,
                                memo,
                            ));
                        }
                        pareto_prune(raw_nxt, 1.0)
                    };
                    if nxt_list.is_empty() {
                        continue;
                    }

                    let tmpls = tmpl_cache
                        .entry((d, r, b))
                        .or_insert_with(|| ctx.assisted_templates(d, r, b, params.regime, true));
                    if tmpls.is_empty() {
                        continue;
                    }

                    let n = 1u64 << u;
                    for tmpl in tmpls.iter() {
                        let (t, shift_err_ratio) = *pow_cache
                            .entry((tmpl.agreement, u, target))
                            .or_insert_with(|| {
                                let t = power_count(tmpl.agreement - 1, n, target);
                                let shift_log = (t as f64)
                                    * (((tmpl.agreement - 1) as f64).log2() - (u as f64));
                                let ratio = 2.0_f64.powf(shift_log + f64::from(ctx.security_bits));
                                (t, ratio)
                            });
                        let batch_err_ratio = if first {
                            0.0
                        } else {
                            ((t + tmpl.h) as f64)
                                * 2.0_f64.powf(f64::from(ctx.security_bits) - ctx.log_q)
                        };
                        let step_err = tmpl.non_shift_err_ratio + shift_err_ratio + batch_err_ratio;
                        if step_err >= 1.0 {
                            continue;
                        }
                        let step = tmpl.instantiate(t);
                        let step_cost =
                            step_local_cost_cached(&step, first, ctx.ext, z, auth_cache);

                        for nxt in &nxt_list {
                            let tot_err = step_err + nxt.err_ratio;
                            if tot_err <= 0.999_95 {
                                let tot_cost = step_cost.add(nxt.cost);
                                let mut seq = Vec::with_capacity(1 + nxt.steps.len());
                                seq.push(step.clone());
                                seq.extend(nxt.steps.iter().cloned());
                                candidates.push(ParetoEntry {
                                    cost: tot_cost,
                                    score: tot_cost.score(params.weights, prover_weight),
                                    err_ratio: tot_err,
                                    steps: seq,
                                });
                            }
                        }
                    }
                }

                let pruned = pareto_prune(candidates, 0.999_95);
                memo.insert((d, r, first), pruned.clone());
                pruned
            }

            let frontier = dp_capped(
                params.num_variables,
                params.rate,
                true,
                z,
                max_table_bytes,
                ext_bytes,
                target,
                prover_weight,
                params,
                &ctx,
                &mut tmpl_cache,
                &mut pow_cache,
                &mut auth_cache,
                &mut memo,
            );
            for entry in frontier {
                let better_than_global = best_plan
                    .as_ref()
                    .is_none_or(|(best_sc, _)| entry.score < *best_sc);
                let better_than_budget =
                    best_for_budget.is_none_or(|best_sc| entry.score < best_sc);
                if !better_than_global || !better_than_budget {
                    break;
                }
                if let Ok(plan) = finalize_plan(params, ext, target, g, z, entry.steps)
                    && plan.security >= f64::from(params.security_bits)
                {
                    best_for_budget = Some(entry.score);
                    best_plan = Some((entry.score, plan));
                    break;
                }
            }
        }
    }

    best_plan
}

/// Free-rate-jump DP with single-table memory budget (`RateSchedule::Mem { max_table_bytes }`).
///
/// Uses a Pareto frontier of `(cost, summed_error_ratio)` across `(target, g)` budgets and
/// validates every winning candidate with exact ceiling-scaled `BigUint` soundness arithmetic.
fn derive_mem(
    params: &Params,
    ext: usize,
    max_table_bytes: u64,
    prover_weight: f64,
) -> Result<Plan, PlanError> {
    let init_bytes = (1u64 << (params.num_variables + params.rate)) * (BASE_BYTES as u64);
    if init_bytes > max_table_bytes {
        return Err(PlanError(format!(
            "initial base table ({init_bytes} B) already exceeds memory budget ({max_table_bytes} B)"
        )));
    }

    let g_candidates: Vec<u32> = if ext == EXT_DEGREE {
        vec![
            params.security_bits + 4,
            params.security_bits + 5,
            params.security_bits + 6,
        ]
    } else {
        (params.security_bits + 5..=params.security_bits + 10).collect()
    };

    let primary_targets: [u32; 3] = [
        params.security_bits,
        params.security_bits + 1,
        params.security_bits + 2,
    ];

    let eval_g = |&g: &u32| {
        derive_mem_for_g(
            params,
            ext,
            max_table_bytes,
            g,
            &primary_targets,
            prover_weight,
        )
    };

    #[cfg(feature = "parallel")]
    let results: Vec<Option<(f64, Plan)>> = g_candidates.par_iter().map(eval_g).collect();
    #[cfg(not(feature = "parallel"))]
    let results: Vec<Option<(f64, Plan)>> = g_candidates.iter().map(eval_g).collect();

    let best = results
        .into_iter()
        .flatten()
        .min_by(|(a, _), (b, _)| a.total_cmp(b));

    if let Some((_, plan)) = best {
        return Ok(plan);
    }

    // Fallback with wider per-step target budget if primary targets were too tight.
    let fallback_targets: [u32; 3] = [
        params.security_bits + 3,
        params.security_bits + 4,
        params.security_bits + 6,
    ];
    let eval_fb = |&g: &u32| {
        derive_mem_for_g(
            params,
            ext,
            max_table_bytes,
            g,
            &fallback_targets,
            prover_weight,
        )
    };
    #[cfg(feature = "parallel")]
    let fb_results: Vec<Option<(f64, Plan)>> = g_candidates.par_iter().map(eval_fb).collect();
    #[cfg(not(feature = "parallel"))]
    let fb_results: Vec<Option<(f64, Plan)>> = g_candidates.iter().map(eval_fb).collect();

    fb_results
        .into_iter()
        .flatten()
        .min_by(|(a, _), (b, _)| a.total_cmp(b))
        .map(|(_, p)| p)
        .ok_or_else(|| {
            PlanError(format!(
                "no feasible mem schedule for d={}, r={}, ext={}, security_bits={}, budget={} B",
                params.num_variables, params.rate, ext, params.security_bits, max_table_bytes
            ))
        })
}

/// Derive an optimal, verified interactive RBRKS [`Plan`] for the requested [`Params`] and
/// extension field degree `ext` (`2` for `K2`, `3` for `K3`), minimizing proof size when
/// `params.weights == [0, 0]`.
pub fn derive_plan(params: &Params, ext: usize) -> Result<Plan, PlanError> {
    derive_plan_with_prover_weight(params, ext, 0.0)
}

/// Derive an optimal, verified interactive RBRKS [`Plan`] with an optional prover-work weight
/// (`prover_weight` in bytes per GiB-equivalent of prover RS table work).
pub fn derive_plan_with_prover_weight(
    params: &Params,
    ext: usize,
    prover_weight: f64,
) -> Result<Plan, PlanError> {
    if ext != EXT_DEGREE && ext != CUBIC_EXT_DEGREE {
        return Err(PlanError(format!(
            "unsupported extension degree {ext} (expected 2 or 3)"
        )));
    }
    if params.security_bits == 0 {
        return Err(PlanError("security_bits must be >= 1".into()));
    }
    if params.num_variables < 2 {
        return Err(PlanError("num_variables must be >= 2".into()));
    }
    if params.rate == 0 {
        return Err(PlanError("rate exponent r must be >= 1".into()));
    }
    if params.num_variables + params.rate > 32 {
        return Err(PlanError(format!(
            "initial domain exponent d + r = {} exceeds Goldilocks 2-adicity 32",
            params.num_variables + params.rate
        )));
    }
    if !prover_weight.is_finite() || prover_weight < 0.0 {
        return Err(PlanError(format!(
            "prover_weight must be finite and non-negative, got {prover_weight}"
        )));
    }

    match params.schedule {
        RateSchedule::Stepping { min_shrink } => {
            derive_stepping(params, ext, min_shrink, prover_weight)
        }
        RateSchedule::Mem { max_table_bytes } => {
            derive_mem(params, ext, max_table_bytes, prover_weight)
        }
    }
}

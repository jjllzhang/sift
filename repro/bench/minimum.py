"""Lower bounds on expected transcript bytes for the specified first-order counts.

Call python3 -B minimum.py to regenerate minimum.csv.  Only the threshold
envelope is imported.  A state has 2^d coefficients and rate 2^(-r).
Any 1..8 bits can be folded.  Nonterminal steps increase r by an integer
from 1 to b-shrink.  At any z_f in 1..9 one can reveal all coefficients
explicitly in K^{2^{z_f}} (direct terminal verification, no terminal sumcheck).
We give away candidate checks, keep two extension symbols per folded bit,
enforce the F_{p^2} collinearity cap T > (n - A) + 1 (T = floor(P^2 / 2^107)),
and impose no limit on the number of layers.  This relaxes the comparator.

Every expectation is an exact dyadic rational.  We apply directed rounding
only to the final KiB value.  The minimizing traces describe the relaxation
and need not be achievable protocols.
"""
import csv
from functools import lru_cache
from pathlib import Path
from floor import lower_A

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

P = 2**64 - 2**32 + 1
SHIFT = 106
G = 106
T_BOUND = (P**2) >> (G + 1)
MAX_LOG_N, MAX_T = 30, 512
UNIT_BITS = MAX_LOG_N * MAX_T
UNIT = 1 << UNIT_BITS             # units per byte
DIGEST, EXT = 32, 16


def repetitions(A, u):
    """Least t >= 1 for which ((A-1)/2^u)^t < 2^-SHIFT."""
    x = A - 1
    def enough(t):
        return (x**t << SHIFT) < (1 << (u * t))
    lo, hi = 0, MAX_T
    assert 0 <= x < 1 << u and enough(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if enough(mid):
            hi = mid
        else:
            lo = mid
    assert enough(hi) and not enough(hi - 1)
    return hi


@lru_cache(None)
def occupancy(j, t):
    """2^j (1 - (1-2^-j)^t), scaled exactly by UNIT."""
    assert 0 <= j <= MAX_LOG_N and 1 <= t <= MAX_T
    return (UNIT - (((1 << j) - 1) ** t << (UNIT_BITS - j * t))) << j


@lru_cache(None)
def tree(u, t, leaf):
    """Minimize the expected root, frontier and leaves over all t' >= t.

    At depth j write O_j(t) for expected occupancy.  The frontier has
    sum_{j<u}(2 O_j - O_{j+1}) nodes, or 1 + sum_{j<u} O_j - O_u.
    When a leaf costs less than one digest, extra draws might reduce cost.
    Divide each forward difference in bytes by (1 - 2^-u)^t.  This gives

      leaf - 32 + 32 sum_{j<u} ((1 - 2^-j)/(1 - 2^-u))^t,

    nonincreasing in t, so the infimum is at t or the full-tree limit.
    """
    v = occupancy(u, t)
    side = UNIT + sum(occupancy(j, t) for j in range(u)) - v
    partial = DIGEST * (UNIT + side) + leaf * v
    full = (DIGEST + (leaf << u)) * UNIT
    assert 0 <= side and 0 < v <= (1 << u) * UNIT
    return min(partial, full)


@lru_cache(None)
def layer(d, r, b, first, enforce_t=True):
    u, w = d + r - b, d - b
    assert 1 <= w < u <= MAX_LOG_N
    n = 1 << u
    A = lower_A(n, 1 << w)
    if enforce_t and T_BOUND <= (n - A) + 1:
        return None
    t = repetitions(A, u)
    leaf = (8 if first else EXT) << b
    cost = tree(u, t, leaf) + 2 * b * EXT * UNIT
    return cost, (d, r, b, A, t)


@lru_cache(None)
def minimum(d, r, first, shrink, enforce_t=True):
    """Exact integer shortest path.  Each edge strictly decreases d."""
    candidates = []
    for b in range(1, min(8, d - 1) + 1):
        z = d - b
        lay = layer(d, r, b, first, enforce_t)
        if lay is None:
            continue
        local, entry = lay
        if z <= 9:
            candidates.append((local + (EXT << z) * UNIT, (entry,)))
        if z >= 2:
            for i in range(1, b - shrink + 1):
                sub = minimum(z, r + i, False, shrink, enforce_t)
                if sub is not None:
                    tail, trace = sub
                    candidates.append((local + tail, (entry,) + trace))
    return min(candidates) if candidates else None


def row(m, rate, shrink):
    res = minimum(m, rate, True, shrink, True)
    if res is None:
        return None
    value, trace = res
    d0, r0, b0 = m, rate, None
    check = 0
    for d, r, b, A, t in trace:
        assert d == d0 and 1 <= b <= min(8, d - 1)
        assert (r == rate if b0 is None else 1 <= r - r0 <= b0 - shrink)
        u = d + r - b
        n = 1 << u
        assert A == lower_A(n, 1 << (d - b))
        assert T_BOUND > (n - A) + 1
        assert ((A - 1) ** t << SHIFT) < 1 << (u * t)
        assert ((A - 1) ** (t - 1) << SHIFT) >= 1 << (u * (t - 1))
        # Reconstruct from the frontier at each depth, including the root.
        frontier = sum(2 * occupancy(j, t) - occupancy(j + 1, t) for j in range(u))
        leaf = (8 if b0 is None else EXT) << b
        proof = DIGEST * (UNIT + frontier) + leaf * occupancy(u, t)
        assert proof == tree(u, t, leaf)
        check += proof + 2 * b * EXT * UNIT
        d0, r0, b0 = d - b, r, b
    assert 1 <= d0 <= 9 and value == check + (EXT << d0) * UNIT
    milli = (1000 * value) // (1024 * UNIT)
    assert milli * 1024 * UNIT <= 1000 * value < (milli + 1) * 1024 * UNIT
    return (
        m,
        rate,
        shrink,
        f"{milli // 1000}.{milli % 1000:03}",
        d0,
        " ".join("/".join(map(str, step)) for step in trace),
    )


if __name__ == "__main__":
    rows = []
    for shrink in (1, 0):
        for m in (20, 24, 28):
            for rate in (1, 2):
                r_out = row(m, rate, shrink)
                if r_out is not None:
                    rows.append(r_out)
    for m in (20, 24, 28):
        for r in (1, 2):
            s0 = minimum(m, r, True, 0, True)
            s1 = minimum(m, r, True, 1, True)
            if s0 is not None and s1 is not None:
                assert s0[0] <= s1[0]
    header = ("m", "r", "min_shrink_log", "lower_KiB", "z_f", "steps_d/r/b/A/t")
    with Path(__file__).with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    for x in rows:
        print(*x)

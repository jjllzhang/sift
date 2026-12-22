"""DKT Lemmas 3.14 and 5.5 applied to lists. Feasible finite certificates.
Ablation on the second set of evaluations. Results use the same search.py
(pure interactive RBRKS, Q = P^2, 16B extension, target = g = 106, direct terminal).
"""
import csv, json, sys
from pathlib import Path
from functools import lru_cache
from math import sqrt, acos, cos, ceil
base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent / 'data'))
import search as s


def a1(r):
    if r >= 11 - 3 * sqrt(13):
        return (3 * r + 2 * sqrt(r * (5 - r) * (2 - r))) / (8 - r)
    return sqrt(2 * r) * cos(acos(sqrt(r / 8) - 1) / 3)


def count(n, k, A, m, M, B):
    D = k - 1
    assert 1 <= M <= m // 2 and M <= B and max(D, M) < s.P
    R = (3 * m * (m + 1 - M) + M * (2 * M + 1)) * (M + 1) // 6
    t = min((m * A - 1) // D, B)
    v = min(M, t)
    N = (
        m * A * (v + 1) * (v + 2) // 2
        - D * v * (v + 1) * (v + 2) // 3
        + (M + 1) * (m * A * (t - v) - D * (t - v) * (t + v + 1) // 2)
    )
    if N <= n * R:
        return None
    tau = max(0, 2 * D - 3)
    u = 1 + tau * (B - 1)
    v = min(u, tau * (M - 1) + D)
    return (n - D) * (B * v + M * (u - v)) // (A - D) + max(B, (2 * M - 1) * B - M * M)


@lru_cache(None)
def first(d, r, b, mode, use):
    opts = s.layers_original(d, r, b, mode, False).copy()
    target, g = s.bits(mode)
    n, k = 1 << (d + r - b), 1 << (d - b)
    D = k - 1
    R = k / n
    x = a1(R)
    for delta in [0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032]:
        A = max(k, ceil(n * (x + delta)))
        if A * A >= n * D:
            continue
        lam = (x - sqrt(R / 2)) / R if R < 11 - 3 * sqrt(13) else 3 * (1 - A / n) / (2 * (2 - R))
        best = None
        for m in (12, 24, 48, 96, 192, 384, 768, 1536, 3072, 6144, 12288):
            B = (m * A - 1) // D
            for j in (-1, 0, 1):
                M = max(1, min(m // 2, round(m * lam) + j))
                L = count(n, k, A, m, M, B)
                if L and (best is None or best[0] > L):
                    best = L, m, M, B
        if best:
            for opt in s.assisted(d, r, b, A, best[0].bit_length(), -1, g, target):
                opt['cert'] = best
                opts.append(opt)
    return opts


def one(d, r, b, mode, use):
    return [a for a in s.layers_original(d, r, b, mode, use) if a['c'] == 0]


def test(o):
    for a in o['steps']:
        if a['order'] != -1:
            continue
        n = 1 << (a['d'] + a['r'] - a['b'])
        k = n >> a['r']
        L, m, M, B = a['cert']
        assert L == count(n, k, a['A'], m, M, B) < 1 << a['Lbits']
        # Independently sum the dimension, rank and confirm the strict inequality.
        assert sum((min(i, M) + 1) * max(0, m * a['A'] - (k - 1) * i) for i in range(B + 1)) > n * sum(
            (i + 1) * (M + 1) - max(0, 2 * i - m + 1) * max(0, i + M - m + 1) for i in range(m)
        )
        # Register this validated list with the generic verifier.
        s.grid[a['r'], n.bit_length() - 1].append((a['A'], a['Lbits'], -1))
    try:
        return s.verify(o)
    finally:
        for key, v in s.grid.items():
            v[:] = [row for row in v if row[2] != -1]


if __name__ == '__main__':
    s.layers_original = s.layers
    saved = []
    for name, func in [('Single', one), ('First', first)]:
        s.layers = func
        s.best.cache_clear()
        for d in (20, 24, 28):
            for r in (1, 2, 3, 4):
                for weights in [(0, 0), (16, 1)]:
                    cand = s.choose(d, r, 'RBRKS', True, weights, 1)
                    if cand is None:
                        continue
                    o = test(cand)
                    o['method'] = name
                    saved.append(o)
                    if weights == (0, 0):
                        print(name, s.brief(o), o['field_draws'], flush=True)
        s.layers = s.layers_original
    (base / 'matched.json').write_text(json.dumps(saved, indent=1) + '\n')

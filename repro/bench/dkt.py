"""Compare an optimistic C.2 relaxation and a feasible higher-order list grid
under pure interactive RBRKS (Q = P^2, 16B extension, target = g = 106, direct terminal).
Run floor.py and higher.py first for the two integer certificate checks.
"""
from pathlib import Path
from functools import lru_cache
from math import prod
import sys, json
from floor import lower_A
import higher
import compare

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / 'data'))
import search as s

if not __debug__:
    raise RuntimeError('Enable assertions')
s.layers_original = s.layers
profiles = tuple(higher.read())

TARGET, G = s.bits('RBRKS')
T_BOUND = s.Q >> (G + 1)

# Independent dyadic DP for a lower bound on expected proof size.
# Extra shifted equations, pins and MCA transmission are free.
bits = 10000
Q_DYADIC = 1 << bits


@lru_cache(None)
def mass(u, t):
    assert u * t <= bits
    return (1 << u) * (Q_DYADIC - (((1 << u) - 1) ** t << (bits - u * t)))


@lru_cache(None)
def optimistic(d, r, first, shrink):
    opts = []
    for b in range(1, min(8, d - 1) + 1):
        u = d + r - b
        n, k = 1 << u, 1 << (d - b)
        A = lower_A(n, k)
        if T_BOUND <= (n - A) + 1:
            continue
        t = s.power_count(A - 1, n, TARGET)
        assert (A - 1) ** t << TARGET < n**t and ((A - 1) ** (t - 1) << TARGET) >= n ** (t - 1)
        assert 1 <= t <= 300 and 1 <= u <= 32
        leaves = mass(u, t)
        siblings = sum(mass(i, t) for i in range(u)) + Q_DYADIC - leaves
        leaf_bytes = (8 if first else s.EXT) << b
        cost = 32 * (Q_DYADIC + siblings) + leaf_bytes * leaves + 2 * s.EXT * b * Q_DYADIC
        if leaf_bytes < 32:
            # As t increases the expected marginal cost can change sign
            # at most once, from positive to negative. Test the limit too.
            assert cost <= (32 + leaf_bytes * n + 2 * s.EXT * b) * Q_DYADIC
        choices = []
        if d - b <= 9:
            choices.append((s.EXT * k * Q_DYADIC, d - b, ()))
        if d - b >= 2:
            for j in range(1, b - shrink + 1):
                y = optimistic(d - b, r + j, False, shrink)
                if y:
                    choices.append(y)
        if choices:
            val, z, path = min(choices)
            opts.append((cost + val, z, ((d, r, b, A, t),) + path))
    return min(opts) if opts else None


@lru_cache(None)
def jets(k, h, B):
    return sum(j * (1 + 2 * k * (j - 1)) ** h for j in range(1, B + 1))


@lru_cache(None)
def higher_A(n, k, row):
    h, m, c, w, B, J, H, U = row
    assert k * c == n and h < k and s.P > max(k - 1, B, h)
    # Rounding up this rational is safe since (k-1)<k and H>0.
    A = (n * U + k * H + m * J - 1) // (m * J)
    assert m * A * J - (k - 1) * H > n * U and k < A <= n
    L = (jets(k, h, B) * prod(n - k + j for j in range(1, h + 1))) // prod(
        A - k + j for j in range(1, h + 1)
    )
    assert L > 0
    return A, L.bit_length()


@lru_cache(None)
def combined(d, r, b, mode, use):
    opts = compare.first(d, r, b, mode, use).copy()
    target, g = s.bits(mode)
    n, k = 1 << (d + r - b), 1 << (d - b)
    D = k - 1
    for row in profiles:
        h, _, c, *_ = row
        if c != 1 << r or h >= k:
            continue
        A, l = higher_A(n, k, row)
        if A >= n or A * A >= n * D:
            continue
        opts.extend(s.assisted(d, r, b, A, l, -h, g, target))
    return opts


def test(out):
    try:
        for a in out['steps']:
            h = -a['order']
            if h < 2:
                continue
            u = a['d'] + a['r'] - a['b']
            k = 1 << (a['d'] - a['b'])
            (row,) = [row for row in profiles if row[0] == h and row[2] == 1 << a['r']]
            A, l = higher_A(1 << u, k, row)
            assert (A, l) == (a['A'], a['Lbits'])
            s.grid[a['r'], u].append((A, l, -h))
        return compare.test(out)
    finally:
        for v in s.grid.values():
            v[:] = [row for row in v if row[2] >= -1]


def main():
    saved = []
    for shrink in (1, 0):
        for r in (1, 2):
            for d in (20, 24, 28):
                res = optimistic(d, r, True, shrink)
                if res is None:
                    print('Floor', shrink, r, d, 'INFEASIBLE (T <= e + 1)', flush=True)
                    continue
                v, z, path = res
                print('Floor', shrink, r, d, '%.6f KiB' % (v / (1024 * Q_DYADIC)), z, path, flush=True)
                saved.append(dict(
                    method='Floor',
                    d=d,
                    r=r,
                    shrink=shrink,
                    z=z,
                    path=path,
                    bytes=v / Q_DYADIC,
                    bytes_dyadic=[hex(v), bits],
                ))
    s.layers = combined
    s.best.cache_clear()
    for shrink in (1, 0):
        for r in (1, 2):
            for d in (20, 24, 28):
                for weights in [(0, 0), (16, 1)]:
                    cand = s.choose(d, r, 'RBRKS', True, weights, shrink)
                    if cand is None:
                        continue
                    out = test(cand)
                    out['method'] = 'Higher'
                    print('Higher', shrink, weights, s.brief(out), flush=True)
                    saved.append(out)
    (root / 'dkt.json').write_text(json.dumps(saved, indent=1) + '\n')


if __name__ == '__main__':
    main()

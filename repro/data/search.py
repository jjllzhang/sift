"""Arithmetic certificates and dynamic programming for variable-rate, interleaved RS.
Pure interactive RBRKS over Goldilocks F_p and quadratic extension K = F_p[u]/(u^2 - 7)
(Q = P^2, 16-byte extension elements), target = 106, g = 106, sum(local errors) <= 2^-100,
no MCA tail, and direct terminal verification (no terminal sumcheck).
No cryptographic benchmarks. All error comparisons use exact integers/rationals.
"""
import csv, math, sys, json
from functools import lru_cache
from pathlib import Path
from math import comb, isqrt, log2
from collections import defaultdict
from fractions import Fraction as F

if not __debug__:
    raise RuntimeError("run with assertions enabled")

P = 2**64 - 2**32 + 1
Q = P**2
EXT = 16
assert (P - 1) % 2 == 0 and pow(7, (P - 1) // 2, P) == P - 1

root = Path(__file__).resolve().parent
grid = defaultdict(list)
for folder in ('half', 'short'):
    for x in csv.DictReader((root / folder / 'table.csv').open()):
        den, b, u, A, H = map(lambda k: int(x[k]), ['den', 'b', 'logn', 'A', 'B'])
        assert A == math.ceil(F(x['alpha']) * (1 << u)) and 1 << u <= P
        grid[den.bit_length() - 1, u].append((A, H, b))
assert sum(map(len, grid.values())) == 408


def bits(mode):
    # Pure interactive RBRKS: per-step shift and non-shift target 2^-106,
    # with summed local error <= 2^-100.
    return dict(RBRKS=(106, 106))[mode]


def power_count(num, den, lam):
    assert 0 <= num < den
    if num == 0:
        return 1
    t = max(1, int(lam / -log2(num / den)))
    while (num**t << lam) >= den**t:
        t += 1
    while t > 1 and (num**(t - 1) << lam) < den**(t - 1):
        t -= 1
    return t


def need(a, b, d, g):
    # a/b * (d/Q)^s < 2^-g
    s = max(1, int((log2(a) - log2(b) + g) / (log2(Q) - log2(d))))
    while (a * d**s << g) >= b * Q**s:
        s += 1
    while s > 1 and (a * d**(s - 1) << g) < b * Q**(s - 1):
        s -= 1
    return s


@lru_cache(None)
def auth(u, t):
    # A single partial binary Merkle tree, with repeated draws deduplicated.
    def nodes(i):
        return 1.0 if not i else -2**i * math.expm1(t * math.log1p(-2.0**(-i)))
    v = nodes(u)
    internal = sum(nodes(i) for i in range(u))
    return v, internal + 1 - v, internal + v


def packaged(d, r, b, a, t, f, h, c, L, E, index):
    return dict(d=d, r=r, b=b, A=a, t=t, kind=f, h=h, c=c, Lbits=L, E=E, order=index)


def johnson(d, r, b, g, target):
    # Johnson list-only option via IOR_fold (no MCA tail).
    u = d + r - b
    n, k = 1 << u, 1 << (d - b)
    D = k - 1
    assert 1 <= D < n - 1 and u <= 32
    a = isqrt(n * D) + 1
    L = n * (a - D) // (a * a - n * D)
    yield from assisted(d, r, b, a, L.bit_length(), 0, g, target)


def assisted(d, r, b, A, l, idx, g, target):
    n = 1 << (d + r - b)
    e = n - A
    L = 1 << l
    T = Q >> (g + 1)
    if T <= e + 1:
        return
    t = power_count(A - 1, n, target)
    den = T * (T - 1) * (T - e - 1)
    C = 1 << (g + 2)
    U = sum(C**i for i in range(b))
    h0 = need(comb(L, 2) * (U + C**b), 1, d, g + 1)
    h = max(h0, need(U * (Q * L)**3, den, d, g + 1))
    yield packaged(d, r, b, A, t, 'S', h, 0, l, 0, idx)
    h2 = need(comb(L, 2) * (U + C**b), 1, d, g)
    c = need(Q**3, den, d - 1, g)
    if (b + 1) * h2 + 2 * c * b < (b + 1) * h:
        yield packaged(d, r, b, A, t, 'D', h2, c, l, 0, idx)


@lru_cache(None)
def layers(d, r, b, mode, use):
    target, g = bits(mode)
    opts = list(johnson(d, r, b, g, target))
    if use:
        for A, l, idx in grid[r, d + r - b]:
            opts.extend(assisted(d, r, b, A, l, idx, g, target))
    return opts


# V counts a reproducible upper estimate in units of field multiplications.
# Base squares and mixed multiplications count one each. Addition, random
# sampling, address generation and hashing excluded. K = 2^z final coefficients
# verified directly (no terminal sumcheck).
def local(a, first, z, tail=0):
    assert tail == 0
    d, r, b, h, c, t, u = [a[k] for k in ('d', 'r', 'b', 'h', 'c', 't', 'kind')]
    assert u in ('D', 'S')
    B = 2**b
    v, side, nodes = auth(d + r - b, t)
    plain = h * (b + 1) + (2 + 2 * c) * b
    size = 32 * (1 + side) + (8 if first else EXT) * B * v + EXT * plain
    # Direct terminal verification against explicit g in K^{2^z}.
    K = 1 << z
    def eq(w):
        # up to 2 products per fixed argument and K - 1 for direct terminal MLE
        return 2 * (w - z) + K - 1
    mult = (B - 1) + B * t + 2 * b + h * b + c * b
    mult += (eq(d) if first else 0) + h * eq(d - b)
    mult += c * sum(eq(d - i - 1) for i in range(b))
    # shift power weights: repeated squaring + factors + product + direct Horner
    mult += t * (3 * (d - b - z) + K - 1)
    # Independent coefficients (or Horner): target, weight, and final product.
    mult += 3 * (h + b * c + t + 1)
    return size, nodes, mult


def last(z, tail=0):
    # Explicit terminal vector g in K^{2^z}; direct verification (no terminal sumcheck).
    assert tail == 0
    return (EXT * (1 << z), 0.0, 0)


def add(c, v):
    return tuple(i + j for i, j in zip(c, v))


def score(c, weights):
    return c[0] + c[1] * weights[0] + c[2] * weights[1]


@lru_cache(None)
def best(d, r, mode, use, first, z, weights, shrink):
    # A fixed terminal size makes the verifier cost additive.
    sol = None
    optimum = math.inf
    for b in range(1, min(8, d - z) + 1):
        if d - b == z:
            nxt = (last(z), [])
        else:
            if b <= shrink:
                continue
            choices = [
                best(d - b, r + i, mode, use, False, z, weights, shrink)
                for i in range(1, b - shrink + 1)
            ]
            nxt = min((x for x in choices if x), key=lambda x: score(x[0], weights), default=None)
            if not nxt:
                continue
        for a in layers(d, r, b, mode, use):
            w = add(local(a, first, z), nxt[0])
            val = score(w, weights)
            if val < optimum:
                sol = w, [a] + nxt[1]
                optimum = val
    return sol


def choose(d, r, mode, use=True, weights=(0, 0), shrink=1):
    options = []
    for z in range(1, min(9, d - 1) + 1):
        x = best(d, r, mode, use, True, z, weights, shrink)
        if x:
            options.append((x[0], x[1], z))
    if not options:
        return None
    cost, s, z = min(options, key=lambda x: score(x[0], weights))
    return dict(
        mode=mode,
        d=d,
        r=r,
        use=use,
        weights=weights,
        shrink=shrink,
        z=z,
        tail=0,
        cost=cost,
        steps=s,
    )


def verify(out):
    mode = out['mode']
    assert mode == 'RBRKS'
    target, g = bits(mode)
    z = out['z']
    tail = out['tail']
    assert tail == 0, 'terminal sumcheck disabled: direct terminal verification only'
    steps = out['steps']
    errs = []
    cost = last(z)
    assert len(steps) <= 16 and steps[0]['d'] == out['d'] and steps[0]['r'] == out['r']
    coins = small = 0

    def groups(d, ok):
        for j in range(1, d + 1):
            size, extra = divmod(d, j)
            deg = ((j + extra) << size) - j
            if ok(deg):
                return j
        raise ArithmeticError('not enough samples')

    for i, a in enumerate(steps):
        d, r, b, h, c, t, A, l, kind, order = [
            a[k] for k in ('d', 'r', 'b', 'h', 'c', 't', 'A', 'Lbits', 'kind', 'order')
        ]
        assert kind in ('D', 'S') and a['E'] == 0, 'MCA tail J disabled in RBRKS mode'
        k = 1 << (d - b)
        u = d + r - b
        n = 1 << u
        e = n - A
        L = 1 << l
        assert 1 < b + 1 <= 9 and (P - 1) % n == 0 and k <= A < n and 1 <= t < 65536 and h < 65536
        if i + 1 < len(steps):
            y = steps[i + 1]
            assert y['d'] == d - b and r < y['r'] <= r + b - out['shrink']
        else:
            assert d - b == z
        cost = add(cost, local(a, i == 0, z))
        if order:
            assert (A, l, order) in grid[r, u]
        else:
            D = k - 1
            assert D >= 1 and A * A > n * D
            J = (A - D) * n // (A * A - n * D)
            assert J < L

        T = Q >> (g + 1)
        assert T > e + 1, f'collinearity cap violated: T={T} <= e+1={e+1}'
        den = T * (T - 1) * (T - e - 1)
        C = 1 << (g + 2)
        seed = comb(L, 2) * sum(C**j for j in range(b + 1)) * F(d, Q)**h
        if kind == 'S':
            assert c == 0
            seed += F(sum(C**j for j in range(b)) * (Q * L)**3, den) * F(d, Q)**h
        else:
            assert kind == 'D' and c > 0
            for w in range(d - 1, d - b - 1, -1):
                ng = groups(w, lambda deg: (Q**3 * deg**c << g) < den * Q**c)
                errs.extend([
                    F(Q**3, den) * F(((ng + w % ng) << (w // ng)) - ng, Q)**c,
                    F(c, Q),
                ])
                coins += c * w + c
                small += ng * c + 1
        pin = groups(d, lambda deg: (seed.numerator * deg**h << g) < seed.denominator * d**h)
        seed *= F(((pin + d % pin) << (d // pin)) - pin, d)**h
        errs += [seed] + [F(T + 1, Q) + F(1, C)] * b

        # Previous block's persistent pins and shift queries are batched at IOR_shift.
        batch = 0
        if i:
            prev = steps[i - 1]
            batch += prev['t'] + prev['h']
        if batch:
            errs += [F(batch, Q)]
        a['groups'] = pin
        coins += h * d + b + batch
        small += h * pin + b + int(batch > 0)
        delta = F(A - 1, n)**t
        assert delta < F(1, 1 << target)

    assert max(errs) < F(1, 1 << g)
    errs.extend(F(a['A'] - 1, 1 << (a['d'] + a['r'] - a['b']))**a['t'] for a in steps)
    # Direct terminal verification adds zero terminal batching or 2/Q sumcheck error terms.
    out['field_draws'] = [coins, small]
    e = sum(errs)
    assert e <= F(1, 2**100)
    assert all(abs(a - b) < 1e-5 for a, b in zip(cost, out['cost']))
    out['security'] = log2(e.denominator) - log2(e.numerator)
    return out


def brief(o):
    size, h, v = o['cost']
    steps = ' '.join(
        '%s%d.%d.%d/%d/%d+%d/%d'
        % (a['kind'], a['r'], a['b'], a['order'], a['t'], a['h'], a['c'], a['d'] - a['b'] + a['r'])
        for a in o['steps']
    )
    return (
        '%s %s m%d R=1/%d %7.3f KiB %5.0f H %6d M %.4f bits z%d- '
        % (o['mode'], 'mix' if o['use'] else 'JB ', o['d'], 1 << o['r'], size / 1024, h, v, o['security'], o['z'])
        + steps
    )


def run():
    answers = []
    for mode in ['RBRKS']:
        for d in (18, 20, 22, 24, 26, 28):
            for r in (1, 2, 3, 4):
                for use in (False, True):
                    for shrink in (1, 0):
                        for weights in ((0, 0), (16, 1), (1, 4)):
                            cand = choose(d, r, mode, use, weights, shrink)
                            if cand is None:
                                print(
                                    f'INFEASIBLE shrink={shrink} weights={weights} {mode} '
                                    f'{"mix" if use else "JB "} m{d} R=1/{1<<r} (T <= e + 1)',
                                    flush=True,
                                )
                                continue
                            x = verify(cand)
                            print(shrink, weights, brief(x), 'coins', *x['field_draws'], flush=True)
                            answers.append(x)
    (root / 'plans.json').write_text(json.dumps(answers, indent=1) + '\n')


if __name__ == '__main__':
    run()

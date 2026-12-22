"""Honest-transcript algebra check over a toy field, not a security estimate.
The low bit is folded first. Dense weights and deferred kernels are independent
implementations. Tests list-bound routes (D/S, no MCA tail) and direct terminal
verification (explicit terminal vector g, no terminal sumcheck).
No hashes, Fiat-Shamir encoding or timing are tested here.
"""
from random import Random
from math import prod

P = 65537
assert pow(3, (P - 1) // 2, P) == P - 1


def dot(a, b):
    assert len(a) == len(b)
    return sum(x * y for x, y in zip(a, b)) % P


def lerp(x, y, t):
    return (x + t * (y - x)) % P


def fold(a, t):
    assert len(a) > 1 and len(a) % 2 == 0
    return [lerp(x, y, t) for x, y in zip(a[::2], a[1::2])]


def mle(a, z):
    assert len(a) == 1 << len(z)
    for t in z:
        a = fold(a, t)
    return a[0]


def eq(z):
    return [prod(x if i >> j & 1 else 1 - x for j, x in enumerate(z)) % P
            for i in range(1 << len(z))]


def horner(a, x):
    y = 0
    for v in reversed(a):
        y = (y * x + v) % P
    return y


def encode(a, width, n):
    assert (P - 1) % n == 0 and width * n > len(a)
    g = pow(3, (P - 1) // n, P)
    xs = [pow(g, j, P) for j in range(n)]
    assert len(set(xs)) == n
    return [(x, [horner(a[i::width], x) for i in range(width)]) for x in xs]


def recover(columns, k):
    # Interpolate the scalar folded row and every parent row on the same k columns.
    rows = [[0] * k for _ in columns[0][1]]
    for j, (x, v) in enumerate(columns[:k]):
        basis = [1]
        for i, (u, _) in enumerate(columns[:k]):
            if i != j:
                basis = [(b - u * c) % P for b, c in zip([0] + basis, basis + [0])]
        inv = pow(horner(basis, x), -1, P)
        for row, y in zip(rows, v):
            for i, b in enumerate(basis):
                row[i] = (row[i] + b * y * inv) % P
    return [v for column in zip(*rows) for v in column]


def deferred(terms, challenges, final):
    acc = 0
    for coeff, start, kind, z in terms:
        prefix = challenges[start:]
        if kind == 'eq':
            weight = prod(lerp(1 - x, x, r) for x, r in zip(z, prefix)) % P
            value = mle(final, z[len(prefix):])
        else:
            weight = 1
            for r in prefix:
                weight = weight * lerp(1, z, r) % P
                z = z * z % P
            value = horner(final, z)
        acc += coeff * weight * value
    return acc % P


def run(seed, modes, compressed):
    rng = Random(seed)
    field = lambda: rng.randrange(P)

    def point(d):
        if not compressed:
            return [field() for _ in range(d)]
        out = []
        for i in range(d):
            out.append(field() if i % 3 == 0 else out[-1] ** 2 % P)
        return out

    d = 8
    a = point(1 << d)
    original = a[:]
    z = point(d)
    W = eq(z)
    claim = mle(a, z)
    terms = [(1, 0, 'eq', z)]
    challenges = []
    assert dot(a, W) == claim

    def batch(equations):
        nonlocal W, claim
        gamma = field() if compressed else None
        for ix, (kind, z, y) in enumerate(equations, 1):
            vec = eq(z) if kind == 'eq' else [pow(z, i, P) for i in range(len(a))]
            assert dot(a, vec) == y
            c = pow(gamma, ix, P) if compressed else field()
            W = [(v + c * x) % P for v, x in zip(W, vec)]
            claim = (claim + c * y) % P
            terms.append((c, len(challenges), kind, z))
        assert dot(a, W) == claim == deferred(terms, challenges, a)

    def polynomial():
        h0 = dot(a[::2], W[::2])
        h2 = dot([v - u for u, v in zip(a[::2], a[1::2])],
                 [v - u for u, v in zip(W[::2], W[1::2])])
        return h0, h2

    def advance(h):
        nonlocal a, W, claim, d
        h0, h2 = h
        h1 = (claim - 2 * h0 - h2) % P
        r = field()
        challenges.append(r)
        claim = (h0 + r * (h1 + r * h2)) % P
        a, W, d = fold(a, r), fold(W, r), d - 1
        assert dot(a, W) == claim == deferred(terms, challenges, a)
        return r

    old = None
    pending = []
    for i, mode in enumerate(modes):
        assert mode in ('D', 'S')
        # Two bits per block. Code rates 1/2, 1/4, 1/8.
        b = 2
        n = 1 << (d + i + 1 - b)
        cols = encode(a, 1 << b, n)
        pins = []
        for _ in range(3):
            z = point(d)
            pins.append(('eq', z, mle(a, z)))
        # The next table and its pins precede the old-domain shift draws.
        if old:
            pending += rng.choices(old, k=7)
        else:
            pending = []
        batch(pending)
        before = a
        rs = []
        for j in range(b):
            slopes = [(mle(a[1::2], z[1:]) - mle(a[::2], z[1:])) % P
                      for _, z, _ in pins]
            h = polynomial()
            fresh = []
            if mode == 'D':
                for _ in range(2):
                    z = point(d - 1)
                    fresh.append((z, mle(a[::2], z), mle(a[1::2], z)))
            r = advance(h)
            rs.append(r)
            pins = [('eq', z[1:], (v + (r - z[0]) * s) % P)
                    for (_, z, v), s in zip(pins, slopes)]
            assert all(mle(a, z) == v for _, z, v in pins)
            if fresh:
                batch([('eq', z, lerp(y0, y1, r)) for z, y0, y1 in fresh])
        pending = pins[:]
        old = []
        for x, v in cols:
            y = dot(eq(rs), v)
            assert y == horner(a, x)
            old.append(('pow', x, y))
        k = len(a)
        shared = rng.sample(range(n), k)
        scalar = [(cols[j][0], [old[j][2]]) for j in shared]
        assert recover(scalar, k) == a
        assert recover([cols[j] for j in shared], k) == before

    # Send explicit terminal vector before final shift queries; verify directly (no sumcheck).
    terminal = a[:]
    pending += rng.choices(old, k=7)
    reduced = original[:]
    for t in challenges:
        reduced = fold(reduced, t)
    assert terminal == reduced
    for kind, z, value in pending:
        assert value == (mle(terminal, z) if kind == 'eq' else horner(terminal, z))
    assert claim == deferred(terms, challenges, terminal) == dot(terminal, W)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    count = 0
    for modes in ('DDD', 'DDS', 'DSD', 'DSS', 'SDD', 'SDS', 'SSD', 'SSS'):
        for compressed in (False, True):
            for seed in range(7):
                run(seed, modes, compressed)
                count += 1
    print(f"Passed {count} honest algebra checks over F_{P} with 3 blocks and direct terminal verification.")

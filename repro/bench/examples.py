"""Exact arithmetic for the worked examples, using only Python's standard library."""
from fractions import Fraction as F
import sys, json, csv
from pathlib import Path
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / 'data'))
import search as s

if not __debug__:
    raise RuntimeError("Enable assertions")

# FTYZ Lemmas 3.2 and 3.3, two words, no loss (KoalaBear q = p^6 local check).
p = 2**31 - 2**24 + 1
q = p**6
n, k = 2**24, 2**20
assert p > 2**30 and not (p - 1) % n
assert n == 16 * k
for a, B, t in [(F(15, 100), 2156, 24), (F(147, 1000), 1002, 12), (F(1405, 10000), 1508, 18)]:
    w = s.math.ceil(n * a)
    if B != 2156:
        assert any(
            row['den'] == '16' and row['logn'] == '24' and int(row['B']) == B and int(row['A']) == w
            for row in csv.DictReader((root.parent / 'data' / 'short' / 'table.csv').open())
        )
    average = 1 + 2 ** (65 + B) * F(20, q) ** (t // 2)
    left = F(1, 2**130) - F(n - w, q)  # A = w + 1, zero agreement loss
    assert 0 < left and 2**130 * average**3 * F(20, q) ** 4 < left**3
    print('Two words:', a, B, t, 4, 'one independent sampling index count', s.power_count(w, n, 141))


def selected(name):
    cases = {
        'First': 'matched.json',
        'Single': 'matched.json',
        'Higher': 'dkt.json',
        'Local': '../data/plans.json',
        'Johnson': '../data/plans.json',
    }
    for o in json.loads((root / cases[name]).read_text()):
        if o.get('method', ('Local' if o.get('use') else 'Johnson')) != name:
            continue
        if o['mode'] == 'RBRKS' and o['weights'] == [0, 0] and o['shrink'] == 1 and o['d'] == 24 and o['r'] == 1:
            return o
    raise LookupError(f'missing selected plan for {name}')


def info(o):
    assert o['tail'] == 0
    h = o['steps'][0]['h']
    summand = 0
    for i, a in enumerate(o['steps']):
        u = a['d'] - a['b'] + a['r']
        v, side, nodes = s.auth(u, a['t'])
        summand += nodes + v * ((16 + (8 if not i else s.EXT) * 2 ** a['b']) // 136)
    commit_bytes = 32 + h * s.EXT
    print(
        commit_bytes,
        round((o['cost'][0] - commit_bytes) / 1024, 3),
        'KiB open',
        round(o['cost'][0] / 1024, 3),
        'KiB total',
        round(o['cost'][1]),
        'nodes',
        round(summand),
        'perms',
        o['cost'][2],
        'mult',
        o['field_draws'],
        'draws',
    )


for name in ['Johnson', 'First', 'Higher', 'Single', 'Local']:
    print(name, end=' ')
    info(selected(name))

o = selected('Local')
for i, a in enumerate(o['steps']):
    print(
        '%d: A %d t %d h %d c %d group %d, bytes %.4f'
        % (i, a['A'], a['t'], a['h'], a['c'], a['groups'], s.local(a, i == 0, o['z'])[0])
    )
print('Terminal g bytes', s.EXT * (1 << o['z']), 'terminal_sumcheck_bytes 0')
print('End direct mult', sum(s.local(a, i == 0, o['z'])[2] for i, a in enumerate(o['steps'])))
print('Security', o['security'], 'bits (sum of all local errors <= 2^-100)')
print(
    'Threshold halving: ideal shift exponent for comparison only',
    s.power_count(3, 4, 106),
    s.power_count(5, 8, 106),
)

"""Tie each finite separation and table entry to an exact rational cost."""
from fractions import Fraction as F
from pathlib import Path
import json, csv, minimum

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Enable assertions")


def load(f):
    return json.loads((root / f).read_text())


cost = {}


def price(o):
    assert o['mode'] == 'RBRKS' and o['tail'] == 0
    assert all(a['kind'] in ('D', 'S') and a['E'] == 0 for a in o['steps'])
    size = minimum.EXT * (2 ** o['z'])
    for i, a in enumerate(o['steps']):
        u = a['d'] - a['b'] + a['r']
        v = [2**j * (1 - F(2**j - 1, 2**j) ** a['t']) for j in range(u + 1)]
        siblings = sum(2 * x - y for x, y in zip(v, v[1:]))
        size += 32 * (1 + siblings) + (minimum.EXT if i else 8) * 2 ** a['b'] * v[u]
        size += minimum.EXT * (a['h'] * (1 + a['b']) + (2 + 2 * a['c']) * a['b'])
    assert abs(float(size) - o['cost'][0]) < 1e-6
    return size / 1024


floor_count = 0
for o in load('../data/plans.json') + load('matched.json') + load('dkt.json'):
    if o.get('method') == 'Floor':
        x, k = o['bytes_dyadic']
        v, path = minimum.minimum(o['d'], o['r'], True, o['shrink'], True)
        assert int(x, 16) * minimum.UNIT == v << k and list(map(list, path)) == o['path']
        cost[o['d'], o['r'], o['shrink'], 'Floor'] = F(v, minimum.UNIT * 1024)
        floor_count += 1
    elif o['mode'] == 'RBRKS' and o['weights'] == [0, 0] and o['r'] in (1, 2):
        cost[o['d'], o['r'], o['shrink'], o.get('method', 'Local' if o['use'] else 'Johnson')] = price(o)

out = []
feasible_pairs = [(20, 1), (24, 1), (28, 1), (20, 2), (24, 2)]
for m, r in feasible_pairs:
    a, b, c, d, e = [cost[m, r, 1, kind] for kind in ['Johnson', 'First', 'Higher', 'Local', 'Floor']]
    assert d < e and d < min(a, b, c), (m, r, float(d), float(e))
    if m in (20, 24):
        v_uncon, _ = minimum.minimum(m, r, True, 1, False)
        assert d < F(v_uncon, minimum.UNIT * 1024), 'Local must also beat unconstrained Floor for m in (20, 24)'
    parts = [m, 2**r] + [f"{float(x):.2f}" for x in (a, b, c, d)] + [f"{int(e * 1000) / 1000:.3f}"]
    out.append(parts)
    print(*parts)

assert minimum.minimum(28, 2, True, 1, True) is None
with (root / 'table.csv').open('w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['logN', 'rate_denominator', 'Johnson', 'First', 'Higher', 'Local', 'First_order_lower_KiB'])
    w.writerows(out)
print(
    f'{floor_count} exact relaxed optima and paths agree. '
    f'All {len(feasible_pairs)} feasible F_p2 strict separations hold '
    '(m=28, R0=1/4 hits T <= e+1 boundary).'
)

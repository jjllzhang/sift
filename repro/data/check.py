"""Recompute certificates, local errors and multiproof paths from saved plans."""
from pathlib import Path
import json, subprocess, sys
from decimal import Decimal as D, getcontext
import search

if not __debug__:
    raise RuntimeError('Enable assertions')
here = Path(__file__).resolve().parent
getcontext().prec = 70
assert (search.P - 1) % 2 == 0 and pow(7, (search.P - 1) // 2, search.P) == search.P - 1
assert search.Q == search.P**2 and search.EXT == 16

for folder in ('short', 'half'):
    home = here / folder
    data = subprocess.check_output([sys.executable, '-B', 'verify.py'], cwd=home)
    assert data.splitlines() == (home / 'table.csv').read_bytes().splitlines()
    print(folder, len(data.splitlines()) - 1, 'entries match', flush=True)

subprocess.run([sys.executable, '-B', 'test185.py'], check=True, cwd=here)
plans = json.loads((here / 'plans.json').read_text())
for o in plans:
    assert o['mode'] == 'RBRKS' and o['tail'] == 0
    assert all(a['kind'] in ('D', 'S') and a['E'] == 0 for a in o['steps'])
    old = json.dumps(o, sort_keys=True)
    x = search.verify(o)
    assert abs(x['security'] - json.loads(old)['security']) < 1e-6
    cost = D(search.EXT) * (1 << o['z'])
    H = D(0)
    for i, a in enumerate(o['steps']):
        b, d, r, h, c, t = [a[key] for key in ('b', 'd', 'r', 'h', 'c', 't')]
        u = d + r - b
        # Count needed sibling hashes by Pr[node empty] - Pr[parent empty].
        empty = [(1 - D(2) ** -j) ** t for j in range(u + 1)]
        siblings = sum(2**j * (empty[j] - empty[j - 1]) for j in range(1, u + 1))
        H += sum(2**j * (1 - empty[j]) for j in range(u + 1))
        values = h * (1 + b) + (2 + 2 * c) * b
        cost += (
            32 * (1 + siblings)
            + (8 if not i else search.EXT) * (2 ** (b + u)) * (1 - empty[u])
            + search.EXT * values
        )
    assert abs(float(cost) - o['cost'][0]) < 1e-6 and abs(float(H) - o['cost'][1]) < 1e-6
print(len(plans), 'plans passed; independent sibling expectations agree.')

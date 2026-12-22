"""Keccak-f counts for *tree authentication only* using a 16-byte node header
and a 136-byte rate with padding. Does not model Fiat-Shamir, actual timings
or the quantum random oracle model.
"""
import search
from pathlib import Path
import csv, json


def extra(x):
    squeeze = 0
    tree = 0
    shiftbits = 0
    for i, a in enumerate(x['steps']):
        leaves, _, v = search.auth(a['d'] + a['r'] - a['b'], a['t'])
        extra_perms = (16 + (8 if i == 0 else search.EXT) * (1 << a['b'])) // 136
        tree += v + extra_perms * leaves
        squeeze += a['h'] * (a['d'] - a['groups'])
        if a['kind'] == 'D':
            g = search.bits(x['mode'])[1]
            n = 1 << (a['d'] - a['b'] + a['r'])
            T = search.Q >> (g + 1)
            den = T * (T - 1) * (T - n + a['A'] - 1)
            for w in range(a['d'] - 1, a['d'] - a['b'] - 1, -1):
                j = 1
                while True:
                    D = ((j + w % j) << (w // j)) - j
                    if search.Q**3 * D ** a['c'] * 2**g < den * search.Q ** a['c']:
                        break
                    j += 1
                    assert j <= w
                squeeze += a['c'] * (w - j)
        shiftbits += (a['d'] + a['r'] - a['b']) * a['t']
    return tree, squeeze, shiftbits


base = Path(__file__).resolve().parent
with (base / 'cost.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow([
        'mode', 'm', 'den', 'allow_large_lists', 'min_shrink_log', 'weights',
        'KiB', 'tree_nodes', 'tree_perms', 'mult', 'extra_squares',
        'field_draws', 'short_draws', 'shift_bits', 'error_bits',
    ])
    for x in json.loads((base / 'plans.json').read_text()):
        tree, sq, bits_cnt = extra(x)
        p, h, m = x['cost']
        writer.writerow([
            x['mode'], x['d'], 1 << x['r'], int(x['use']), x['shrink'],
            '/'.join(map(str, x['weights'])), round(p / 1024, 4), round(h, 1),
            round(tree, 1), m, sq, *x['field_draws'], bits_cnt, round(x['security'], 6),
        ])

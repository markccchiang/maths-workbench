"""Scores tests/outside-vector.txt against its reference values.   run_vector.py dev|final [first few]"""
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def same(want, v, letters, xs):
    """The reference against the answer, with numbers."""
    import sympy as sp
    from gr.reader import plain
    from gr.types.vector import components
    if want == 'none':
        return v == sp.EmptySet
    if want.startswith('[['):
        from gr.types.matrix import literal
        W = list(literal(want))
        V = list(v) if isinstance(v, sp.MatrixBase) else []
    else:
        W = components(want) or [plain.read(want)]
        V = list(v) if isinstance(v, sp.Tuple) else [v]
    at = {s.name: sp.Rational(7 + 4 * k, 5) for k, s in enumerate(sorted(set(letters) | set(xs), key=str))}
    num = lambda e: complex(sp.N(sp.sympify(e).subs({s: at[s.name] for s in sp.sympify(e).free_symbols}), 20))
    return len(W) == len(V) and all(abs(num(a) - num(b)) < 1e-11 for a, b in zip(W, V))


def one(job):
    """(outcome, problem, what came out, seconds, check, number of worked steps)"""
    warnings.filterwarnings('ignore')
    import sympy as sp
    from gr.present import KEEP, cost, result, tidy
    from gr.reader import read
    from gr.solve import solve
    text, want = job.split(' => ')
    t0 = time.time()
    try:
        p = read(text)
        q = p.data.get('inner', p)
        r = solve(p, 30, patience=2, cost=lambda a: cost(a, q.type, q))
        if r['verdict'] and r['verdict'].level in ('yes', 'twice') and q.type not in KEEP:
            r['answer'] = tidy(r['answer'], r['checker'])
        out = result(p, r)
    except Exception as e:
        return 'missed', text, repr(e), time.time() - t0, '', 0
    took = time.time() - t0
    if out['state'] != 'solved':
        return 'missed', text, '%s %s' % (out['state'], out.get('reason', '')), took, '', 0
    v = r['answer'].value
    if p.type == 'extrema':
        ok = extremes(want, p, r['answer'])
    elif p.data['op'] == 'potential' and want != 'none' and v != sp.EmptySet:        # up to a constant
        from gr.reader import plain
        ok = all(sp.simplify(sp.diff(plain.read(want) - v, x)) == 0 for x in p.data['xs'])
    else:
        ok = same(want, v, p.letters, p.data['xs'])
    return 'right' if ok else 'WRONG', text, out['plain'] + ('   NOTE ' + out['note'] if out.get('note') else ''), took, out['level'], len(out.get('worked') or [])


def extremes(want, p, a):
    """The same points with the same kinds and values, whatever the order."""
    import sympy as sp
    from gr.extrema import listed
    W = []
    for q in want.split(';'):
        k, v, at = re.fullmatch(r'\s*(\w+) (\S+) \((.*)\)\s*', q).groups()
        W.append((k, complex(sp.N(sp.sympify(v))), [complex(sp.N(sp.sympify(z))) for z in at.split(',')]))
    V = [(k, complex(sp.N(v)), [complex(sp.N(z)) for z in at]) for k, v, at in listed(a.value)]
    near = lambda s, t: s[0] == t[0] and abs(s[1] - t[1]) < 1e-9 and all(abs(x - y) < 1e-9 for x, y in zip(s[2], t[2]))
    return len(V) == len(W) and all(any(near(s, t) for t in V) for s in W)


def main(which='dev', first=None):
    L = [l[len(which) + 1:].strip() for l in (HERE / 'outside-vector.txt').read_text(encoding='utf-8').splitlines() if l.startswith(which + ' ')][:first and int(first)]
    with ProcessPoolExecutor(3) as ex:
        R = list(ex.map(one, L))
    for o, t, s, sec, lev, n in R:
        print('%-7s %-6s %d steps %5.1fs  %-55s %s' % (o, lev, n, sec, t, s[:170]), flush=True)
    print({k: sum(r[0] == k for r in R) for k in ('right', 'missed', 'WRONG')}, 'twice', sum(r[4] == 'twice' for r in R), 'with steps', sum(r[5] > 0 for r in R))


if __name__ == '__main__':
    main(*sys.argv[1:])

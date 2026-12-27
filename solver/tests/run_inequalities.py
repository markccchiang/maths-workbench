"""Scores tests/outside-inequalities.txt: the same intervals, ends included?   run_inequalities.py [engine ...]"""
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def reference(r):
    """[(lo, hi, lo in?, hi in?)], period."""
    import sympy as sp
    T = None
    if ' every ' in r:
        r, T = r.split(' every ')
        T = sp.sympify(T)
    if r == 'none':
        return [], None
    out = []
    for s in r.split(' U '):
        a, b = (sp.sympify(z) for z in s[1:-1].rsplit(',', 1))
        out.append((a, b, s[0] == '[', s[-1] == ']'))
    return out, T


def one(job):
    """(checked, right, steps, text, answer, seconds)"""
    warnings.filterwarnings('ignore')
    import sympy as sp
    from gr.inequality import parts, words
    from gr.reader import read
    from gr.solve import solve
    from gr.worked import worked
    (text, ref), engines = job
    t0 = time.time()
    try:
        p = read(text)
        r = solve(p, 30, engines or None)
        a, v = r['answer'], r['verdict']
        if not v or v.level not in ('yes', 'twice'):
            return False, False, False, text, '%s %s' % (a and a.value, v and v.reason), time.time() - t0
        (I, T), (J, U) = parts(a.value), reference(ref)
        near = lambda s, t: s == t or not (s.is_infinite or t.is_infinite) and abs(sp.N(s - t, 20)) < 1e-12
        ok = len(I) == len(J) and (T is None) == (U is None) and (T is None or near(T, U)) and all(near(i[0], j[0]) and near(i[1], j[1]) and i[2:] == j[2:] for i, j in zip(sorted(I, key=lambda s: float(s[0])), J))
        return True, ok, bool(worked(p, a)), text, words(a.value, p.data['x'], False), time.time() - t0
    except Exception as e:
        return False, False, False, text, repr(e), time.time() - t0


def main(engines=()):
    L = [l[6:].strip().split(' => ') for l in (HERE / 'outside-inequalities.txt').read_text(encoding='utf-8').splitlines() if l.startswith('final ')]
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(one, [(q, list(engines)) for q in L]))
    for c, ok, st, t, a, s in R:
        print('%-8s %-6s %-6s %4.1fs  %-44s %s' % ('checked' if c else '-', 'right' if ok else 'WRONG' if c else '-', 'steps' if st else '-', s, t, a), flush=True)
    print('%d problems: %d checked, %d right, %d with steps' % (len(R), sum(r[0] for r in R), sum(r[1] for r in R), sum(r[2] for r in R)))
    return R


if __name__ == '__main__':
    main(sys.argv[1:])

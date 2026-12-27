"""Scores tests/outside-double.txt, or with "regions" tests/outside-regions.txt, against the reference values.\nrun_double.py dev|final [regions] [first few]"""
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def one(job):
    """(outcome, problem, what came out, seconds, check, number of worked steps)"""
    warnings.filterwarnings('ignore')
    import sympy as sp
    from gr.present import cost, result, tidy
    from gr.reader import read
    from gr.solve import solve
    text, want = job.split(' => ')
    t0 = time.time()
    try:
        p = read(text)
        r = solve(p, 30, patience=2, cost=lambda a: cost(a, p.type, p))
        if r['verdict'] and r['verdict'].level in ('yes', 'twice'):
            r['answer'] = tidy(r['answer'], r['checker'])
        out = result(p, r)
    except Exception as e:
        return 'missed', text, repr(e), time.time() - t0, '', 0
    took = time.time() - t0
    if out['state'] != 'solved':
        return 'right' if out['state'] == want == 'diverges' else 'WRONG' if out['state'] == 'diverges' else 'missed', text, '%s %s' % (out['state'], out.get('reason', '')), took, '', 0
    if want == 'diverges':
        return 'WRONG', text, out['plain'], took, out['level'], 0
    if want == 'empty':
        return 'right' if out['plain'] == '0' and 'empty' in out.get('note', '') else 'WRONG', text, out['plain'] + ' ' + out.get('note', ''), took, out['level'], len(out.get('worked') or [])
    ref = sp.sympify(want, locals={s.name: s for s in p.letters})
    at = {s: sp.Rational(7 + 4 * k, 5) if not s.is_integer else sp.Integer(k + 2) for k, s in enumerate(p.letters)}
    same = abs(sp.N((ref - r['answer'].value).subs(at), 20)) < 1e-12
    return 'right' if same else 'WRONG', text, out['plain'] + ('   NOTE ' + out['note'] if out.get('note') else ''), took, out['level'], len(out.get('worked') or [])


def main(which='dev', *more):
    name = 'outside-%s.txt' % ('regions' if 'regions' in more else 'double')
    k = next((int(z) for z in more if z.isdigit()), None)
    L = [l[len(which) + 1:].strip() for l in (HERE / name).read_text(encoding='utf-8').splitlines() if l.startswith(which + ' ')][:k]
    with ProcessPoolExecutor(3) as ex:
        R = list(ex.map(one, L))
    for o, t, s, sec, lev, n in R:
        print('%-7s %-6s %d steps %5.1fs  %-55s %s' % (o, lev, n, sec, t, s[:150]), flush=True)
    c = [r[0] for r in R]
    print('%d problems: %d right, %d wrong, %d missed; %d checked twice, %d with steps' % (len(R), c.count('right'), c.count('WRONG'), c.count('missed'), sum(r[4] == 'twice' for r in R), sum(r[5] > 0 for r in R)))
    return R


if __name__ == '__main__':
    main(*(sys.argv[1:] or ['dev']))

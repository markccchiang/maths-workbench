"""Scores tests/outside-integration.txt against its reference values.

    run_integration.py dev|final
    run_integration.py --references        checks the references with mpmath alone, without the solver

A problem is right when the answer passes the solver's check and agrees with the reference: an indefinite integral by its change over
intervals, a divergent one when the solver says that it diverges."""
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def lines(which):
    return [l.split(None, 1)[1].split(' => ') for l in (HERE / 'outside-integration.txt').read_text(encoding='utf-8').splitlines() if l.startswith(which + ' ')]


def one(job):
    """(outcome, problem, what came out, seconds, level, number of worked steps)"""
    warnings.filterwarnings('ignore')
    import sympy as sp
    from gr.present import cost, result, tidy
    from gr.reader import read
    from gr.solve import solve
    text, want = job
    t0 = time.time()
    try:
        p = read(text)
        r = solve(p, 30, patience=2, cost=lambda a: cost(a, p.type, p))
        if r['verdict'] and r['verdict'].level in ('yes', 'twice'):
            r['answer'] = tidy(r['answer'], r['checker'])
        out = result(p, r)
    except Exception as e:
        return 'missed', text, repr(e)[:150], time.time() - t0, '', 0
    took = time.time() - t0
    if out['state'] != 'solved':
        good = out['state'] == want == 'diverges'
        return 'right' if good else 'WRONG' if out['state'] == 'diverges' else 'missed', text, '%s %s' % (out['state'], out.get('reason', '')), took, '', len(out.get('worked') or [])
    if want == 'diverges':
        return 'WRONG', text, out['plain'], took, out['level'], 0
    own = {s.name.rstrip('_'): s for s in p.letters}
    x = p.data.get('x') if p.type == 'indefinite' else None
    if x is not None:
        own[x.name.rstrip('_')] = x
    d = sp.sympify(want.replace('^', '**'), locals=own) - r['answer'].value
    at = {s: sp.Rational(7 + 4 * k, 5) if not s.is_integer else sp.Integer(k + 2) for k, s in enumerate(p.letters)}
    if x is None:
        same = abs(sp.N(d.subs(at), 20)) < 1e-12
    else:
        v = [sp.N(d.subs(at).subs(x, sp.Rational(q, 10)), 20) for q in (2, 5, 8)]
        same = max(abs(v[0] - v[1]), abs(v[1] - v[2])) < 1e-12
    return 'right' if same else 'WRONG', text, out['plain'], took, out['level'], len(out.get('worked') or [])


def main(which='dev'):
    with ProcessPoolExecutor(3) as ex:
        R = list(ex.map(one, lines(which)))
    for o, t, s, sec, lev, n in R:
        print('%-7s %-6s %d steps %5.1fs  %-60s %s' % (o, lev, n, sec, t, s[:130]), flush=True)
    c = [r[0] for r in R]
    print('%d problems: %d right, %d wrong, %d missed; %d checked twice, %d with steps' % (len(R), c.count('right'), c.count('WRONG'), c.count('missed'), sum(r[4] == 'twice' for r in R), sum(r[5] > 0 for r in R)))


def references():
    """Each reference against numbers from mpmath, written out again here by hand where the problem is not a plain integral in x."""
    import re
    import mpmath as mp
    import sympy as sp
    mp.mp.dps = 20
    pi, inf, q = mp.pi, mp.inf, mp.quad
    # integrals over regions and endless or kinked ones, set up by hand
    own = {
        'int(abs(x^2-3*x+2), x, 0, 3)': lambda: q(lambda x: abs(x * x - 3 * x + 2), [0, 1, 2, 3]),
        'int(abs(sin(x)-cos(x)), x, 0, pi)': lambda: q(lambda x: abs(mp.sin(x) - mp.cos(x)), [0, pi / 4, pi]),
        'int(int(x*y^2, y, x^2, x), x, 0, 1)': lambda: q(lambda x: q(lambda y: x * y * y, [x * x, x]), [0, 1]),
        'int(int(exp(x^2), x, y, 1), y, 0, 1)': lambda: q(lambda y: q(lambda x: mp.exp(x * x), [y, 1]), [0, 1]),
        'int(int(sin(x)/x, x, y, pi), y, 0, pi)': lambda: q(lambda y: q(mp.sinc, [y, pi]), [0, pi]),
        'int(int(1/(1+x^2+y^2)^2, x, -oo, oo), y, -oo, oo)': lambda: 4 * q(lambda y: q(lambda x: 1 / (1 + x * x + y * y)**2, [0, 1, inf]), [0, 1, inf]),
        'int(x^2, x^2+y^2<a^2) for a>0': lambda: q(lambda r: q(lambda t: r**3 * mp.cos(t)**2, [0, 2 * pi]), [0, 2]),
        'int(x*y, x>0, y>0, x^2+y^2<4)': lambda: q(lambda x: q(lambda y: x * y, [0, mp.sqrt(4 - x * x)]), [0, 2]),
        'int(1, x^2+y^2<1, 0<z, z<1-x^2-y^2)': lambda: 2 * pi * q(lambda r: r * (1 - r * r), [0, 1]),
        'int(z, x^2+y^2+z^2<a^2, z>0) for a>0': lambda: q(lambda z: z * pi * (4 - z * z), [0, 2]),
        'int(x+y+z, x>0, y>0, z>0, x+y+z<1)': lambda: q(lambda s: s * s * s / 2, [0, 1]),
        'int(sqrt(x^2+y^2), x^2+y^2<z^2, 0<z, z<1)': lambda: q(lambda z: 2 * pi * q(lambda r: r * r, [0, z]), [0, 1]),
        'int(exp(-(x^2+y^2)), x>0, y>0)': lambda: q(lambda x: mp.exp(-x * x), [0, inf])**2,
        'int(1/sqrt(x^2+y^2), 1<x^2+y^2, x^2+y^2<9)': lambda: 2 * pi * q(lambda r: mp.mpf(1), [1, 3]),
        'int(1/(x-1)^(2/3), x, 1, 9)': lambda: q(lambda u: 3 * u**2 / u**2, [0, 2]),
        'int(1/(x*ln(x)^2), x, 2, oo)': lambda: q(lambda u: 1 / u**2, [mp.log(2), 1, inf]),
        'int(sin(x)^2/x^2, x, -oo, oo)': lambda: 2 * mp.quadosc(lambda x: mp.sin(x) / x, [0, inf], omega=1),            # by parts, with 2x for x
        'int((1-cos(x))/x^2, x, 0, oo)': lambda: mp.quadosc(lambda x: mp.sin(x) / x, [0, inf], omega=1),               # by parts
        'int(sqrt(tan(x)), x, 0, pi/2)': lambda: q(lambda u: 2 * u**2 / (1 + u**4), [0, 1, inf]),
    }
    at = dict(a=2, p=3, n=3)
    f = lambda t: sp.sympify(re.sub(r'\bln\b', 'log', t).replace('^', '**')).subs({k: v for k, v in at.items()})
    bad = skipped = 0
    for text, want in lines('dev') + lines('final'):
        if want == 'diverges':
            skipped += 1
            continue
        body = text.split(' for ')[0]
        if text in own:
            got, ref = own[text](), mp.mpf(sp.N(f(want), 20))
        else:
            parts = [s.strip() for s in body[4:-1].rsplit(', x', 1)]
            g, ends = sp.lambdify(sp.Symbol('x'), f(parts[0]), 'mpmath'), [e for e in parts[1].split(',') if e.strip()]
            if ends:
                a, b = (mp.mpf(sp.N(f(e), 25)) if 'oo' not in e else inf * (-1 if '-' in e else 1) for e in ends)
                got, ref = q(g, [a, 0, b] if (a, b) == (-inf, inf) else [a, b] if b != inf else [a, a + 1, a + 5, b]), mp.mpf(sp.N(f(want), 20))
            else:
                w = sp.lambdify(sp.Symbol('x'), f(want), 'mpmath')
                got, ref = q(g, [.2, .7]), w(mp.mpf(.7)) - w(mp.mpf(.2))
        if abs(got - ref) > 1e-9 * max(1, abs(ref)):
            bad += 1
            print('DIFFERENT', text, got, ref)
    print('%d references agree with mpmath, %d differ; %d divergent ones by hand' % (48 - bad - skipped, bad, skipped))


if __name__ == '__main__':
    references() if '--references' in sys.argv else main(*sys.argv[1:2])

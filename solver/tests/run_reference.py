"""Score a set whose lines hold reference answers.   run_reference.py [SET] [ENGINES] [--dev]     (SET is outside-second)

Only the lines marked final are scored, or with --dev those marked dev.

Four things are counted for each problem, as on the solver's page:
  solved     the answer passes the solver's own check ("Checked" or "Checked twice")
  right      it agrees with the reference, compared here with mpmath at values the check does not use
  steps      it comes with worked steps
  readable   none of the functions in HEAVY that the reference does not have itself, and no more than half as many
             operations again as the reference, plus 6 (sets of solutions: the same rule for each solution)
The rule for "readable" was fixed before the first run."""
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mpmath as mp
import sympy as sp
from gr.paths import DATA
from gr.numeric import value
from gr.reader import read

HERE = Path(__file__).resolve().parent
HEAVY = (sp.floor, sp.ceiling, sp.atan2, sp.arg, sp.re, sp.im, sp.hyper, sp.meijerg, sp.Piecewise, sp.Sum, sp.Integral, sp.lerchphi, sp.polygamma,
         sp.uppergamma, sp.lowergamma, sp.expint, sp.Heaviside, sp.sign, sp.harmonic)
POINT = dict(a=sp.Rational(17, 10), b=sp.Rational(3, 5), c=sp.Rational(23, 10), m=3, n=7, s=sp.Rational(9, 10), t=sp.Rational(13, 10), x=sp.Rational(2, 5), k=sp.Rational(4, 5), y=sp.Rational(7, 10), z=sp.Rational(11, 10))


def lines(which, half='final'):
    for l in (HERE / (which + '.txt')).read_text(encoding='utf-8').splitlines():
        if l.startswith(half + ' '):
            yield l[len(half):].strip().split(' => ')


def flat(v):
    """The answer as a list of solutions, each a tuple of expressions."""
    if isinstance(v, (sp.FiniteSet, sp.Set)):
        return [tuple(s) if isinstance(s, (sp.Tuple, tuple)) else (s,) for s in v.args]
    if isinstance(v, (list, tuple, sp.Tuple)):
        return [tuple(s) if isinstance(s, (sp.Tuple, tuple, list)) else (s,) for s in v]
    return [(v,)]


def reference(text, p):
    from sympy.parsing.sympy_parser import convert_xor, factorial_notation, parse_expr, standard_transformations
    names = {n: sp.Symbol(n) for n in POINT}
    names.update(ln=sp.log, e=sp.E, W=sp.LambertW, **{'C%d' % i: sp.Symbol('C%d' % i) for i in range(1, 7)})
    return flat(parse_expr(text, local_dict=names, transformations=standard_transformations + (factorial_notation, convert_xor)) if not text.startswith('{') else
                [parse_expr(q if q.count('(') == q.count(')') else '(' + q, local_dict=names, transformations=standard_transformations + (convert_xor,)) for q in split(text[1:-1])])


def split(s):
    out, deep, now = [], 0, ''
    for c in s:
        deep += (c == '(') - (c == ')')
        if c == ',' and not deep:
            out, now = out + [now], ''
        else:
            now += c
    return out + [now]


def number(e, at):
    with mp.workdps(30):
        return value(e, {s: at[s.name] for s in e.free_symbols})


def right(got, want, p, text):
    at = dict(POINT)
    if 'b>a' in text:
        at['b'] = sp.Rational(29, 10)
    near = lambda u, v: abs(u - v) < 1e-9 * max(1, abs(v))
    if p.type == 'indefinite':                               # equal up to a constant: compare the change between two points
        (g,), (w,) = got[0], want[0]
        at2 = {**at, 'x': sp.Rational(11, 10)}
        return near(number(g, at2) - number(g, at), number(w, at2) - number(w, at))
    G, W = ([[number(sp.sympify(e), at) for e in s] for s in z] for z in (got, want))
    return len(G) == len(W) and all(any(len(g) == len(w) and all(map(near, g, w)) for g in G) for w in W)


def same_family(got, want):
    """Systems of differential equations: the functions in order; with constants, every sampled solution of the first is one of the second."""
    const = lambda z: sorted({s for (e,) in z for s in sp.sympify(e).free_symbols if s.name[:1] == 'C' and s.name[1:].isdigit()}, key=str)
    G, W = const(got), const(want)
    if len(got) != len(want) or len(G) != len(W):
        return False
    times = [sp.Rational(k, 10) for k in (3, 7, 11, 14)]
    row = lambda z, at, t: [number(sp.sympify(e), {**at, 't': t}) for (e,) in z]
    at = {**POINT, **{c.name: sp.Rational(3 * i + 2, 7) * (-1)**i for i, c in enumerate(G)}}
    with mp.workdps(30):
        left = [v for t in times for v in row(got, at, t)]
        if not W:
            return all(abs(u - v) < 1e-9 * max(1, abs(v)) for u, v in zip(left, [v for t in times for v in row(want, at, t)]))
        zero = {**POINT, **{c.name: 0 for c in W}}
        base = [v for t in times for v in row(want, zero, t)]
        cols = [[v - b for v, b in zip([v for t in times for v in row(want, {**zero, c.name: 1}, t)], base)] for c in W]
        A = mp.matrix([[c[i] for c in cols] for i in range(len(base))])
        b = mp.matrix([u - v for u, v in zip(left, base)])
        x = mp.lu_solve(A, b)                                # least squares: more equations than constants
        return mp.norm(A * x - b, mp.inf) < 1e-9 * max(1, mp.norm(b, mp.inf))


def same_solutions(got, want):
    """Solutions of one equation, with a whole number n or without: the same real numbers between -20 and 20."""
    def numbers(z):
        out = []
        for (e,) in z:
            e = sp.sympify(e)
            whole = [s for s in e.free_symbols]
            for k in (range(-60, 61) if whole else [0]):
                v = number(e, {s.name: k for s in whole})
                if abs(v) < 20 and not any(abs(v - w) < 1e-9 for w in out):
                    out.append(v)
        return out
    G, W = numbers(got), numbers(want)
    return len(G) == len(W) and all(any(abs(g - w) < 1e-9 * max(1, abs(w)) for g in G) for w in W)


def size(e):
    return sp.sympify(e).count_ops()


def readable(got, want):
    heavy = lambda z: {h for s in z for e in s for h in HEAVY if sp.sympify(e).has(h)} | ({'i'} if any(sp.sympify(e).has(sp.I) for s in z for e in s) else set())
    return not heavy(got) - heavy(want) and max(size(e) for s in got for e in s) <= 1.5 * max(size(e) for s in want for e in s) + 6


def one(a):
    warnings.filterwarnings('ignore')
    from gr.present import KEEP, cost, tidy
    from gr.solve import solve
    from gr.worked import worked
    text, ref, engines, which = a
    out = dict(text=text, reference=ref, solved=False, right=False, steps=False, readable=False, engine='', answer='', note='')
    t0 = time.time()
    try:
        p = read(text)
        r = solve(p, 30, engines, patience=2, cost=lambda q: cost(q, p.type, p))
        ans = r['answer']
        out['level'] = r['verdict'].level if r['verdict'] else ''
        out['solved'] = out['level'] in ('yes', 'twice')
        if out['solved']:
            if p.type not in KEEP:
                ans = tidy(ans, r['checker'])
            out.update(answer=str(ans.value), engine=ans.engine, conditions=str(ans.conditions))
            out['steps'] = bool(worked(p, ans))
            got, want = flat(ans.value), reference(ref, p)
            out['readable'] = bool(readable(got, want))
            out['right'] = bool(same_family(got, want) if p.type == 'odes' else same_solutions(got, want) if which == 'outside-equations' else right(got, want, p, text))
        else:
            out['note'] = '; '.join(map(str, r['trouble'][:1])) or (r['verdict'].reason if r['verdict'] else 'no answer found')
    except Exception as e:
        out['note'] = '%s: %s' % (type(e).__name__, e)
    return {**out, 'seconds': round(time.time() - t0, 1)}


def main():
    half = 'dev' if '--dev' in sys.argv else 'final'
    argv = [q for q in sys.argv if q != '--dev']
    which = argv[1] if len(argv) > 1 else 'outside-second'
    engines = argv[2].split(',') if len(argv) > 2 else None
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(one, [(t, r, engines, which) for t, r in lines(which, half)]))
    for r in rows:
        print('%s %s %s %s  %-8s %4.1fs  %s\n        %s%s' % (*('%-8s' % (k if r[k] else '-') for k in ('solved', 'right', 'steps', 'readable')), r['engine'], r['seconds'], r['text'], r['answer'],
                                                        '  [%s]' % r['note'] if r['note'] else ''))
    print('%d problems: ' % len(rows) + ', '.join('%d %s' % (sum(r[k] for r in rows), k) for k in ('solved', 'right', 'steps', 'readable')))
    (DATA / ('results/%s-%s%s.json' % (which, argv[2] if engines else 'all', '-dev' if half == 'dev' else ''))).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()

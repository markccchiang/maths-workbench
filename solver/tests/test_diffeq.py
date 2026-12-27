"""Step-by-step methods against plain fractions, their order, pictures of differential equations against quantities that stay constant along
a solution, equilibria of known kinds, and solutions written for the side on which they start."""
import math
import random
import re
import sys
from fractions import Fraction
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp  # noqa: E402
from gr.latex import Bad  # noqa: E402
from gr.reader import read  # noqa: E402
from gr.types import maps, stepwise  # noqa: E402

BAD = ["euler(y'=y, y(0)=1)", "euler(y'=y, 1/4, 8)", "rk4(y'=y, y(0)=1, 0, 8)", "euler(y'=y, y(0)=1, 1/4, 5/2)", "euler(y'=y, y(0)=1, 1/4, 0)", "euler(y'=a*y, y(0)=1, 1/4, 8)", "rk4(y''=y, y(0)=1, 1/4, 8)",
       "euler(y'=y, y(0)=1, 1/4, 99999)", "field(y'=a*y)", "field([x'=t, y'=x])", "field(y'''=y)", "field([x'=y, y'=z, z'=x])", "field([x''=y, y'=x])", "field([x'=y, y'=x], x(0)=1)",
       "field(y'=x, [y,2,1])", "field(y'=x, 3)", "field((y')^2=x)"]


def test_steps(n=40, seed=5):
    """y' = a x + b y + c and 2 x 2 systems, worked out again with fractions."""
    rng = random.Random(seed)
    for k in range(n):
        a, b, c, d, e = (rng.randint(-3, 3) for _ in range(5))
        h, m, y0, z0 = Fraction(rng.choice([-1, 1]), rng.randint(3, 9)), rng.randint(1, 12), rng.randint(-2, 3), rng.randint(-2, 3)
        how, two = rng.choice(['euler', 'rk4']), k % 2
        if two:
            t = "%s([x' = %d*x + %d*y + t, y' = %d*x + %d*y], [x(t), y(t)], x(0)=%d, y(0)=%d, %s, %d)" % (how, a, b, c, d, y0, z0, h, m)
            f = lambda t, y: [a * y[0] + b * y[1] + t, c * y[0] + d * y[1]]
        else:
            t = "%s(y' = %d*x + %d*y + %d, y(x), y(1)=%d, %s, %d)" % (how, a, b, e, y0, h, m)
            f = lambda x, y: [a * x + b * y[0] + e]
        y, x = [Fraction(v) for v in ([y0, z0] if two else [y0])], Fraction(0 if two else 1)
        for _ in range(m):
            K = [f(x, y)]
            for w, j in ((h / 2, 0), (h / 2, 1), (h, 2)) if how == 'rk4' else ():
                K.append(f(x + w, [v + w * k for v, k in zip(y, K[j])]))
            y = [v + h * (K[0][i] if how == 'euler' else (K[0][i] + 2 * K[1][i] + 2 * K[2][i] + K[3][i]) / 6) for i, v in enumerate(y)]
            x += h
        r = stepwise.result(read(t))
        got = sp.sympify(r['plain'])
        got = [float(v) for v in got] if two else [float(got)]
        assert r['state'] == 'solved' and all(abs(g - w) < 1e-8 * (1 + abs(w)) for g, w in zip(got, y)), (t, got, y)
        assert len(r['tables'][0]['rows']) == m + 1 and r['worked'] and r['plot']['series']
    for t in BAD:
        try:
            p = read(t)
        except Bad:
            continue
        raise AssertionError('%s was read as %s' % (t, p.latex()))
    print(n, 'tables of Euler and Runge-Kutta steps agree with fractions;', len(BAD), 'unclear inputs refused')


def test_order():
    for eq, start in (("y' = x - y", 'y(0)=1'), ("y' = cos(x)*y", 'y(0)=1'), ("y'' = -sin(y)", "y(0)=1, y'(0)=0")):
        for how, want in (('euler', 2), ('rk4', 16)):
            T = stepwise.result(read('%s(%s, %s, 1/20, 20)' % (how, eq, start)))['tables'][1]['rows']
            assert abs(T[-1][-1] / want - 1) < .12, (eq, how, T)
    r = stepwise.result(read("euler(y' = -50*(y-cos(x)), y(0)=0, 1/10, 20)"))
    assert any('run away' in m for m in r['more'])
    r = stepwise.result(read("euler(y' = y^2, y(0)=1, 1/4, 12)"))
    assert any('could not be followed' in m for m in r['more'])
    assert stepwise.result(read("euler(y' = 1/x, y(0)=1, 1/4, 12)"))['state'] == 'none'
    # a slope that is not the one of the equation is noticed
    p = read("euler(y' = x - y, y(0)=1, 1/10, 10)")
    old = stepwise.precise
    try:
        stepwise.precise = lambda s: (lambda g: lambda x, y: [v * (1 + 1e-5) for v in g(x, y)])(old(s))
        assert stepwise.result(p)['state'] == 'none'
    finally:
        stepwise.precise = old
    print('the methods have their orders; steps that are too long, infinity and wrong slopes are noticed')


CONSTANT = [("y' = x - y", lambda x, y: (y - x + 1) * math.exp(x)), ("y' = -x/y", lambda x, y: x * x + y * y), ("y' = y^2", lambda x, y: x + 1 / y), ("y' = 1/y", lambda x, y: y * y / 2 - x),
            ("[x' = -y, y' = x]", lambda x, y: math.hypot(x, y)), ("[x' = y, y' = -sin(x)]", lambda x, y: y * y / 2 - math.cos(x)), ("y'' = -y^3", lambda x, y: y * y / 2 + x**4 / 4),
            ("[x' = x*(1-y/2), y' = y*(x/4-1/2)], [x,1/10,6], [y,1/10,5]", lambda x, y: x / 4 - math.log(x) / 2 + y / 2 - math.log(y))]
KINDS = [('[-x+y, -2*y]', 'stable node'), ('[x, 3*y+x]', 'unstable node'), ('[-x-2*y, 2*x-y]', 'stable spiral'), ('[x-2*y, 2*x+y]', 'unstable spiral'), ('[y, x]', 'saddle'), ('[-2*y, x]', 'centre'),
         ('[y+x*(x^2+y^2), -x+y*(x^2+y^2)]', 'centre or spiral'), ('[x^2, -y]', 'equilibrium')]


def test_fields():
    n = 0
    for t, g in CONSTANT:
        P = maps.result(read('field(%s)' % t))['plot']
        assert len(P['path']) > 5, t
        for run in P['path']:
            V = [g(x, y) for x, y in run if abs(y) > .02 and abs(x) + abs(y) < 9]
            if len(V) > 3:
                n += 1
                assert max(V) - min(V) < 2e-3 * (1 + max(map(abs, V))), (t, run[0], min(V), max(V))
    for F, kind in KINDS:
        a, b = F[1:-1].split(', ')
        P = maps.result(read("field([x' = %s, y' = %s])" % (a, b)))['plot']
        assert [(m['k'], m['x'], m['y']) for m in P['marks']] == [(kind, 0, 0)], (F, P['marks'])
    P = maps.result(read("field([x' = y, y' = -sin(x)-y/5], [x,-7,7], [y,-3,3])"))['plot']
    assert sorted((round(m['x'], 3), m['k']) for m in P['marks']) == [(-6.283, 'stable spiral'), (-3.142, 'saddle'), (0, 'stable spiral'), (3.142, 'saddle'), (6.283, 'stable spiral')]
    P = maps.result(read("field(y' = x - y, y(0)=1, [0,-2])"))['plot']
    assert len(P['path']) == 2 and P['slopes'] and all(any(abs(x - a) + abs(y - b) < 1e-5 for x, y in run) for run, (a, b) in zip(P['path'], P['starts']))
    assert maps.result(read("field([-y, x])"))['plot']['path'] == []
    print(n, 'solution curves keep what stays constant;', len(KINDS), 'kinds of equilibria named')


def test_worked():
    """The explanation does not depend on the side of the equals sign on which a term was typed."""
    from concurrent.futures import ThreadPoolExecutor
    from gr.topics import solved
    SAME = [("x*y' = x + y", "x*y' - y = x", r'P = - \frac{1}{x}'), ("y' = 2*y + x", "y' - 2*y - x = 0", 'P = -2'), ("y'' = -4*y", "y'' + 4*y = 0", r'r^{2} + 4 = 0'),
            ("y'' + y - 1 = 0", "y'' + y = 1", r'r^{2} + 1 = 0'), ("4*x - 2*y = y'' + 3*y'", "y'' + 3*y' + 2*y = 4*x", 'y_p = 2 x - 3'), ("y'' - 2*y' + y = exp(x)", "y'' = 2*y' - y + exp(x)", 'multiplied by $x^{2}$'),
            ("y'' + y = x*cos(x)", "y'' = x*cos(x) - y", 'multiplied by $x$'), ("y'' + y = 1/cos(x)", "y'' = 1/cos(x) - y", r'\int \tan{\left(x \right)}')]
    T = ['dsolve(%s, y(x))' % e for a, b, _ in SAME for e in (a, b)]
    with ThreadPoolExecutor(4) as E:
        R = list(E.map(solved, T))
    # the steps have a time limit; on a slow machine with four at once they can miss it, so those are solved again alone
    R = [r if r.get('worked') else solved(t) for r, t in zip(R, T)]
    flat = lambda N: [t for n in N or [] for t in [n['t']] + flat(n['s'])]
    for (a, b, part), i in zip(SAME, range(0, len(T), 2)):
        u, v = (flat(r.get('worked')) for r in R[i:i + 2])
        what = [{k: r.get(k) for k in ('state', 'error', 'engine', 'missing')} for r in R[i:i + 2]]
        assert any(part in t for t in u) and any(part in t for t in v), (a, part, u, v, what)
        assert u[1:] == v[1:], (a, u, v)
        assert not re.search(r'_\{\d{3,}\}', ' '.join(u + v)), u
    print(len(SAME), 'equations give the same steps however their terms are ordered')


def test_sides():
    """No i and no |x| in a real solution that starts at a point."""
    from gr.topics import solved
    for t, want in (("dsolve(y'' + y = tan(x), y(x), y(0)=0, y'(0)=0)", lambda x: math.sin(x) - math.cos(x) * math.log((1 + math.sin(x)) / math.cos(x))),
                    ("dsolve(y' = y/x + x/y, y(x), y(1)=2)", lambda x: x * math.sqrt(4 + 2 * math.log(x))),
                    ("dsolve(y' = 1/(x-1), y(x), y(0)=0)", lambda x: math.log(1 - x) if x < 1 else 0),
                    ("dsolve(y'' - y = 1/(exp(x)-2), y(x), y(0)=0, y'(0)=0)", None)):
        r = solved(t)
        assert r['level'] == 'twice' and 'I' not in r['plain'] and 'Abs' not in r['plain'] and 'log(sqrt' not in r['plain'], r['plain']
        assert not any('i \\pi' in n['t'] for n in r['worked'] or []), t
        for x in (.2, .6, .9) if want else ():
            assert abs(sp.sympify(r['plain']).subs('x', x) - want(x)) < 1e-12, (t, r['plain'])
    print('4 solutions are written for the side on which they start')


if __name__ == '__main__':
    test_steps()
    test_order()
    test_fields()
    test_sides()
    test_worked()

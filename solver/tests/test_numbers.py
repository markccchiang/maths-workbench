"""Every real solution of an equation (gr/roots.py, gr/trig.py), and differential equations calculated from starting values (gr/numsolve.py)."""
import math
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mpmath as mp
import sympy as sp
from gr import numsolve
from gr.fns import to_sympy
from gr.problem import Answer
from gr.reader import read
from gr.roots import Line, scan, solve, system
from gr.types.everyday import Solve
from gr.worked import worked

warnings.filterwarnings('ignore')
pi, W, E, log = sp.pi, sp.LambertW, sp.E, sp.log
n = sp.Symbol('n', integer=True)
Q = sp.Rational
# equation, all its real solutions
ALL = [('sin(x)=1/2', [pi / 6 + 2 * pi * n, 5 * pi / 6 + 2 * pi * n]), ('cos(x)=0', [pi / 2 + pi * n]), ('tan(x)=1', [pi / 4 + pi * n]), ('sin(x)^2=1/4', [pi / 6 + pi * n, 5 * pi / 6 + pi * n]),
       ('sin(2*x)=cos(x)', [pi / 2 + pi * n, pi / 6 + 2 * pi * n, 5 * pi / 6 + 2 * pi * n]), ('sin(x)+cos(x)=1', [2 * pi * n, pi / 2 + 2 * pi * n]), ('2*cos(x)^2-cos(x)-1=0', [2 * pi * n / 3]),
       ('tan(x)=sin(x)', [pi * n]), ('sin(x)*cos(x)=1/4', [pi / 12 + pi * n, 5 * pi / 12 + pi * n]), ('cos(3*x)=cos(x)', [pi * n / 2]), ('sin(x)*exp(x)=0', [pi * n]), ('x*sin(x)=0', [pi * n]),
       ('x*exp(x)=-1/5', [W(-Q(1, 5)), W(-Q(1, 5), -1)]), ('exp(x)=3*x', [-W(-Q(1, 3)), -W(-Q(1, 3), -1)]), ('exp(x)=x+2', [-2 - W(-sp.exp(-2)), -2 - W(-sp.exp(-2), -1)]), ('ln(x^2)=2', [E, -E]),
       ('2^x=x^2', [2, 4, -2 * W(log(2) / 2) / log(2)]), ('cosh(x)=2', [log(2 + sp.sqrt(3)), log(2 - sp.sqrt(3))]), ('abs(x)+abs(x-1)=3', [-1, 2]), ('x^2*ln(x)=0', [1]), ('sqrt(x-1)*(x-3)=0', [1, 3]),
       ('x*ln(x)=1', [sp.exp(W(1))]), ('ln(x)=1/x', [sp.exp(W(1))]), ('ln(x)+ln(x+3)=ln(10)', [2]), ('abs(x^2-5)=4', [-3, -1, 1, 3]), ('sqrt(x+7)-sqrt(x)=1', [9])]
# equation, how many real solutions there are
COUNT = [('cos(x)=x', 1), ('sin(x)=x/2', 3), ('arctan(x)=x/2', 3), ('exp(x)=-1', 0), ('sqrt(x)=-1', 0), ('exp(x)=x', 0), ('x^2=cos(x)', 2), ('(x-1)^2*(x-2)=0', 2), ('1/x=0', 0), ('tanh(x)=1/2', 1),
         ('exp(-x^2)=1/2', 2), ('exp(x)=x^3', 2), ('1/(x-1)=1000000', 1), ('abs(x)=0', 1), ('x^(1/3)=2', 1), ('(x^2-2)^2=0', 2), ('floor(x)=1/2', 0)]


def eq(t):
    p = read('solve(%s, x)' % t)
    return p, to_sympy(p.data['eqs'][0]), p.data['xs'][0]


def fit(A, B):
    """The same solutions?"""
    A, B = ([Line(sp.sympify(e), {}, ()) for e in S] for S in (A, B))
    return len(A) == len(B) and all(any(bool(a.b) == bool(b.b) and b.has(a.a) for b in B) for a in A)


def test_equations():
    bad = 0
    for t, want in ALL:
        p, f, x = eq(t)
        C = Solve(p)
        got = [v for v, _ in solve(p)]
        assert got and fit(list(got[0].args), want), (t, got)
        a = Answer(got[0], 'roots')
        v = C.check(a)
        assert v.level == 'yes' and C.confirm(v).level == 'twice', (t, v)
        assert worked(p, a), t
        S = list(got[0].args)
        for i in range(len(S)):                            # one solution left out, or the repeats, or a solution moved
            for w in ([S[:i] + S[i + 1:]] if len(S) > 1 else []) + ([S[:i] + [S[i].subs(next(iter(S[i].free_symbols)), 0)] + S[i + 1:]] if S[i].free_symbols else []) + [S[:i] + [S[i] + Q(1, 10**6)] + S[i + 1:]]:
                w = sp.FiniteSet(*w)
                assert C.check(Answer(w, 'roots')).level in ('no', 'wrong'), (t, w)
                assert not worked(p, Answer(w, 'roots')), (t, w)
                bad += 1
    for t, k in COUNT:
        p, f, x = eq(t)
        R = scan(f, x)
        assert R is not None and len(R) == k, (t, R)
    print('%d equations with every real solution, %d incomplete or damaged lists refused, %d counts' % (len(ALL), bad, len(COUNT)))


def test_systems():
    p = read('solve([x^2+y^2=5, x*y=2], [x, y])')
    full = [(1, 2), (2, 1), (-1, -2), (-2, -1)]
    S = lambda q: Answer(sp.FiniteSet(*[sp.Tuple(*map(sp.Integer, z)) for z in q]), 'sympy')
    C = Solve(p)
    assert C.confirm(C.check(S(full))).level == 'twice'
    assert C.check(S(full[:3])).level == 'no' and 'missing' in C.check(S(full[:3])).reason
    p = read('solve([x^2+y^2=4, y=exp(x)], [x, y])')
    s, why = system(p)
    assert len(s.args) == 2 and why
    v = Solve(p).check(Answer(s, 'roots'))
    assert v.level == 'yes' and v.note
    assert Solve(p).check(Answer(sp.FiniteSet(s.args[0]), 'roots')).level == 'no'


EXACT = [("dsolve(y'=y^2, y(x), y(0)=1)", lambda t: 1 / (1 - t)), ("dsolve(y''=-y, y(x), y(0)=0, y'(0)=1) for -4<x<20", math.sin), ("dsolve(y'=2*x*y, y(x), y(0)=1) for 0<x<3", lambda t: math.exp(t * t)),
         ("dsolve(y'=-y+a, y(x), y(1)=0) for a=3", lambda t: 3 * (1 - math.exp(1 - t))), ("dsolve([x'=-3*y, y'=3*x], [x(t), y(t)], x(0)=1, y(0)=0)", lambda t: math.cos(3 * t)),
         ("dsolve(y'=besselj(0,x), y(x), y(0)=0) for 0<x<5", lambda t: float(mp.quad(mp.j0, [0, t])))]


def test_differential():
    for t, f in EXACT:
        r = numsolve.solve(read(t))
        for row in r['plot']['table']:
            assert abs(row[1] - f(row[0])) < 3e-5 * max(1, abs(row[1])) * (1 + abs(row[1])), (t, row)     # the table has six digits, in x as well
    say = lambda t: ' '.join(numsolve.solve(read(t))['words'])
    assert 'reaches infinity near x = 1,' in say("dsolve(y'=y^2, y(x), y(0)=1)")
    assert 'infinity' not in say("dsolve(y'=3*y, y(x), y(0)=1)") and 'grows fast' in say("dsolve(y'=3*y, y(x), y(0)=1)")
    assert 'no longer agree' in say("dsolve([x'=10*(y-x), y'=x*(28-z)-y, z'=x*y-8*z/3], [x(t),y(t),z(t)], x(0)=1,y(0)=1,z(0)=1) for 0<t<40")
    for t in ("dsolve(y''=-sin(y), y(x))", "dsolve(y''=-sin(y), y(x), y(0)=0, y(1)=1)", "dsolve(y'=a*sin(x*y), y(x), y(0)=1)", "dsolve(y'=1/x+y^2, y(x), y(0)=1)"):
        try:
            numsolve.solve(read(t))
        except numsolve.Cannot:
            continue
        raise AssertionError('should not be calculated: ' + t)
    x, y = [r for r in [numsolve.solve(read("dsolve([x'=x*(1-y), y'=y*(x-1)], [x(t),y(t)], x(0)=2, y(0)=1)"))['plot']['table']]][0][-1][1:]
    assert abs(x - math.log(x) + y - math.log(y) - (3 - math.log(2))) < 1e-4       # what the predator-prey equations keep constant
    print('%d differential equations calculated and compared with their formulas' % len(EXACT))


if __name__ == '__main__':
    test_equations()
    test_systems()
    test_differential()

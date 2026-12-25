"""Worked steps: shown for the usual problems, each one ending where the checked answer is, and never shown for a wrong answer."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp

from gr.engines import sympy_engine
from gr.problem import Answer
from gr.reader import read
from gr.worked import worked

SHOWN = ['int(x*exp(x), x)', 'int(x*cosh(x), x)', 'int(sinh(x)^3, x)', 'int(x*asin(x), x)', 'int(1/(1+x^3), x)', 'int(sin(x)^3, x)', 'int(x*cos(x^2), x)', 'int(exp(x)*cos(x), x)', 'int(x^2*exp(-x), x, 0, oo)',
         'int(x*sin(x), x, 0, pi)', 'diff(x^x, x)', 'diff(sin(x)^2*exp(3*x), x, 2)', 'diff(ln(x)/(1+x^2), x)', 'limit(sin(x)/x, x, 0)',
         'limit((1+a/x)^x, x, oo)', 'limit((1-cos(x))/x^2, x, 0)', 'limit(x^2*exp(-x), x, oo)', 'solve(x^3-6*x^2+11*x-6, x)',
         'solve(x^2+2*x+5, x)', 'solve(2*x+3=7, x)', 'solve([x+y=10, x-y=2], [x, y])', "dsolve(y''+2*y'+5*y=0, y(x), y(0)=1, y'(0)=0)",
         "dsolve(u' = -u/tau, u(t), u(0)=V)", "dsolve(y' + y = exp(x), y(x))", 'eigenvectors([[2,1],[1,2]])', 'eigenvalues([[4,-2],[1,1]])',
         'solve(exp(x)=5, x)', 'solve(ln(x)=2, x)', 'solve(sqrt(x+3)=x-3, x)', 'solve(x/(x-1)=2, x)', 'solve(1/x+1/(x+1)=1, x)',
         'solve([x*y=6, x+y=5], [x, y])', 'solve([y=x^2, y=2*x+3], [x, y])', 'rank([[1,2,3],[2,4,6],[1,1,1]])', 'rank([[1,a],[a,1]]) for a>1',
         'rref([[1,1,1,6],[0,2,5,-4],[2,5,-1,27]])', 'nullspace([[1,2,3,4],[2,4,6,8]])', 'charpoly([[2,1,0],[1,2,1],[0,1,2]], t)',
         'trace([[a,1,2],[3,b,4],[5,6,c]])', 'transpose([[1,2],[3,4],[5,6]])', 'det([[1,1,1,1],[1,2,3,4],[1,3,6,10],[1,4,10,20]])',
         'inverse([[1,2,0,0],[0,1,2,0],[0,0,1,2],[0,0,0,1]])', '[[1,1],[1,0]]^10', '[[1,1],[0,1]]^(-3)', '3*[[1,2],[3,4]] - [[2,2],[2,2]]',
         '[[a,b],[c,d]]*[[d,-b],[-c,a]]', 'det([[a,b],[c,d]])', 'det([[1,2,3],[4,5,6],[7,8,10]])', 'inverse([[a,1],[1,a]]) for a>1', 'inverse([[1,2,0],[0,1,1],[1,0,1]])',
         'taylor(tan(x), x, 0, 7)', 'taylor(exp(-x^2)*cos(x), x, 0, 6)', 'taylor(sqrt(1+x), x, 0, 4)', 'taylor(ln(cos(x)), x, 0, 6)',
         'taylor(x^(1/3), x, 8, 3)', 'taylor(sin(x), x, pi, 5)', 'sum(1/k^4, k, 1, oo)', 'sum((-1)^(k+1)/k^2, k, 1, oo)',
         'sum(k^2/2^k, k, 1, oo)', 'sum(a^k/k!*k^2, k, 0, oo)', 'sum(1/(k^2*(k+1)), k, 1, oo)', 'sum(1/(k*(k+1)*(k+2)), k, 1, oo)',
         'sum(k*(k+1), k, 1, n)', 'sum(k*binomial(n, k), k, 0, n)', 'sum((-1)^k/(2*k+1), k, 0, oo)', 'sum(1/(k*2^k), k, 1, oo)',
         'laplace(t*sin(w*t), t, s)', 'laplace(sin(t)^3, t, s)', 'laplace((1-exp(-t))/t, t, s)', 'laplace(ln(t), t, s)',
         'ilaplace((s+2)/(s^2+4*s+5), s, t)', 'ilaplace(1/(s^2*(s+1)), s, t)', 'ilaplace(exp(-2*s)/s, s, t)', 'ilaplace(s^2/(s^2+1)^2, s, t)',
         'factor(x^4+4)', 'factor(x^6-1)', 'factor(6*x^2+x-2)', 'factor(a*x+a*y+b*x+b*y)', 'factor(x^2+2*x*y+y^2-1)',
         'factor(x^3-6*x^2+11*x-6)', 'factor(x^4-2*x^2*y^2+y^4)', 'factor(2*x^3-16)', 'expand((x+1)^5)', 'expand((1+x)^3*(1-x)^2)',
         'expand((a+b)*(a-b)*(a^2+b^2))', 'expand((x+y+z)^2)', 'expand(sin(x+y))', 'expand(cos(2*x))', 'expand(ln(x^2*y)) for x>0',
         'simplify((x^2-1)/(x+1))', 'simplify(1/(x-1)-1/(x+1))', 'simplify(tan(x)*cos(x))', 'simplify((1-cos(2*x))/2)',
         'simplify(sin(2*x)/sin(x))', 'simplify(ln(x*y)-ln(x)-ln(y))', 'simplify(factorial(n+1)/factorial(n))',
         'int(1/(1+x^4), x, 0, oo)', 'int(x^2*exp(-x^2/2)/sqrt(2*pi), x, -oo, oo)', 'int(x^4*exp(-x^2), x, -oo, oo)',
         'int(sin(x)^3/(sin(x)^3+cos(x)^3), x, 0, pi/2)', 'int(ln(1+x)/x, x, 0, 1)', 'int(exp(-x)*ln(x)^2, x, 0, oo)',
         'int(1/(2+cos(x)), x, 0, 2*pi)', 'int(cos(x)/(x^2+1), x, -oo, oo)', 'int(1/((x^2+1)*(x^2+4)), x, -oo, oo)',
         'int(1/(1+exp(x)), x)', 'solve(2^x=8, x)', 'simplify(cos(x)^4-sin(x)^4)',
         'fourier(exp(-a*x^2), x, k)', 'fourier(x*exp(-x^2), x, k)', 'fouriercos(exp(-x^2), x, k)', 'fouriersin(exp(-a*x), x, k)',
         'fouriercos(x^2*exp(-x), x, k)', 'fouriersin(1/x, x, k)', 'mellin(exp(-a*x), x, s)', 'mellin(exp(-x^2), x, s)',
         'mellin(exp(-x)*x^2, x, s)',
         'int(sec(x)^3, x)', 'int(exp(a*x)*sin(b*x), x)', 'int(sin(3*x)*cos(5*x), x)', 'int(1/(sin(x)*cos(x)), x)',
         'int(1/(x*sqrt(x^2+1)), x)', 'int(x^n*ln(x), x) for n>0',
         'sum(k^2*binomial(n, k), k, 0, n)', 'sum(1/(k^2+1), k, 0, oo)',
         'sum(1/(k^2*2^k), k, 1, oo)', 'sum(1/binomial(2*k, k), k, 1, oo)', 'sum(x^(3*k)/(3*k)!, k, 0, oo)',
         'int(ln(x)/(1+x^2), x, 0, oo)', 'int(ln(x)^2/(1+x^2), x, 0, oo)', 'int(exp(-x)*sin(x)/x, x, 0, oo)',
         'int(sin(x)^4/x^4, x, 0, oo)', 'int(exp(-s*x)*J(0,x), x, 0, oo) for s>0',
         'fourier(x^2*exp(-x^2), x, k)',
         'simplify((1-cos(2*x))/sin(2*x))', 'simplify(csc(x)^2-cot(x)^2)',
         'limit(1/x, x, 0, -)', 'limit(gamma(x+1/2)/(gamma(x)*sqrt(x)), x, oo)',
         "dsolve(y' = x/y, y(x), y(0)=2)", "dsolve(y' = (x+y)^2, y(x))", "dsolve(y'' - x*y = 0, y(x))", "dsolve(x*y'' - y' = x^2, y(x))"]


def nodes(ns):
    for n in ns:
        yield n
        yield from nodes(n['s'])


def damaged(v):
    if isinstance(v, sp.FiniteSet):
        return sp.FiniteSet(*(list(v.args)[1:] + [sp.Integer(7)]))
    if isinstance(v, sp.MatrixBase):
        return v + sp.ones(*v.shape)
    if isinstance(v, (tuple, list, sp.Tuple)):
        return v[1:]
    return 2 * v + 1


KNOWN = [                                       # answers another engine gives (SymPy alone gives none, or a form not simplified)
    ('sum(cos(k*x), k, 0, n)', lambda S: (sp.sin(S('x') / 2) + sp.sin((2 * S('n') + 1) * S('x') / 2)) / (2 * sp.sin(S('x') / 2))),
    ('sum(k*r^k, k, 0, n) for r>1', lambda S: S('r') * (S('n') * S('r')**(S('n') + 1) - (S('n') + 1) * S('r')**S('n') + 1) / (S('r') - 1)**2),
    ('sum(sin(k*x)/k, k, 1, oo) for 0<x<2*pi', lambda S: (sp.pi - S('x')) / 2),
    ('int(ln(x)/(x^2+a^2), x, 0, oo)', lambda S: sp.pi * sp.log(S('a')) / (2 * S('a'))),
    ('int(exp(cos(x))*cos(sin(x)), x, 0, 2*pi)', lambda S: 2 * sp.pi),
    ('int(x/tan(x), x, 0, pi/2)', lambda S: sp.pi * sp.log(2) / 2),
    ('int(ln(1-x)*ln(x), x, 0, 1)', lambda S: 2 - sp.pi**2 / 6),
    ('simplify((x^3-8)/(x^2-4))', lambda S: (S('x')**2 + 2 * S('x') + 4) / (S('x') + 2)),
]


def test_known():
    for t, value in KNOWN:
        p = read(t)
        letters = {s.name: s for e in p.data.values() if isinstance(e, sp.Basic) for s in e.free_symbols}
        v = value(lambda name: letters[name])
        ns = worked(p, Answer(v, 'maxima', []))
        assert ns, 'no worked steps for %s' % t
        for n in nodes(ns):
            assert n['t'] and n['t'].count('$') % 2 == 0, (t, n['t'])
        assert not worked(p, Answer(damaged(v), 'maxima', [])), 'steps shown for a damaged answer to %s' % t
    print(len(KNOWN), 'more problems with known answers have worked steps')


def test():
    for t in SHOWN:
        p = read(t)
        a = next(iter(sympy_engine.run(p, 20)), None)
        assert a is not None, t
        ns = worked(p, a)
        assert ns, 'no worked steps for %s' % t
        for n in nodes(ns):
            assert n['t'] and n['t'].count('$') % 2 == 0, (t, n['t'])
        if a.value.has(sp.oo, -sp.oo):                  # 2v + 1 is the same infinity: nothing to damage
            continue
        bad = worked(p, Answer(damaged(a.value), a.engine, a.conditions))
        assert not bad, 'steps shown for a damaged answer to %s' % t
    p = read('int(x*exp(x), x)')
    X = sp.Symbol('x', real=True)
    assert worked(p, Answer((X - 1) * sp.exp(X), 'extra', [], 'an entry')), 'an answer that cites an entry gets steps alongside it'
    assert worked(p, Answer(X * sp.exp(X), 'extra', [], 'an entry')) == [], 'but not when they do not reach it'
    p = read('nullspace([[1,2,3,4],[2,4,6,8]])')
    M = lambda *c: sp.ImmutableMatrix(c)
    assert worked(p, Answer(sp.Tuple(M(2, -1, 0, 0), M(3, 0, -1, 0), M(4, 0, 0, -1)), 'maxima')), 'another basis of the same space'
    assert not worked(p, Answer(sp.Tuple(M(2, -1, 0, 0), M(3, 0, -1, 0), M(1, 1, 1, 1)), 'maxima')), 'a basis of another space'
    for t, v in (('int(x^2/(exp(x)+1), x, 0, oo)', 3 * sp.zeta(3) / 2), ('int(x^3/(exp(x)-1), x, 0, oo)', sp.pi**4 / 15),
                 ('int(x/sinh(x), x, 0, oo)', sp.pi**2 / 4)):     # answers SymPy alone does not find
        p = read(t)
        assert worked(p, Answer(v, 'maxima', [])), t
        assert not worked(p, Answer(v + 1, 'maxima', [])), t
    p = read('sum(binomial(n, k)*2^k, k, 0, n)')
    n_ = next(s for s in p.data['f'].free_symbols if s.name == 'n')       # the same letter as in the problem
    assert worked(p, Answer(3**n_, 'maxima', []))
    p = read('fourier(1/(x^2+a^2), x, k)')
    a_, k_ = sorted((s for s in p.data['f'].free_symbols if s.name in 'ak'), key=str)
    assert worked(p, Answer(sp.sqrt(2 * sp.pi) * sp.exp(-a_ * sp.Abs(k_)) / (2 * a_), 'maxima', [])), 'the right transform, for every real k'
    assert not worked(p, Answer(sp.sqrt(2 * sp.pi) * sp.exp(-a_ * k_) / (2 * a_), 'maxima', [])), 'right only for k > 0'
    assert not worked(p, Answer(sp.sqrt(2 * sp.pi) * sp.exp(a_ * sp.Abs(k_)) / (2 * a_), 'sympy', [])), "SymPy's wrong sign gets no steps"
    print(len(SHOWN), 'problems have worked steps; none for damaged answers')
    test_named()


def test_named():
    """Special functions at plain numbers become the numbers they are, and nothing else changes."""
    from gr import fns as F
    from gr.present import named
    h = sp.Rational(1, 2)
    assert named(2 * F.HypU(3, 4, 1)) == 2
    assert named(F.Hyp11(1, 2, 1)) == sp.E - 1
    assert named(F.Hyp21(1, 1, 2, h)) == 2 * sp.log(2)
    a = sp.Symbol('a')
    for e in (F.HypU(1, 1, 1) + 1, F.HypU(3, 4, a), F.Hyp11(h, sp.Rational(3, 2), -1)):
        assert named(e) == e, e                           # no short form, or not a plain number: left alone
    print('special values named')




def test_every_k():
    """A Fourier transform is wanted for every real k: a formula that holds only for k > 0 is refused, and one solve gives it for both signs."""
    from gr.reader import read
    from gr.solve import solve
    from gr.types.transform import TYPE
    p = read('fourier(x/(x^2+1), x, k)')
    k = p.data['s']
    assert k.is_real and not k.is_positive and not p.assumed
    c = TYPE.checker(p)
    half = sp.I * sp.sqrt(sp.pi / 2) * sp.exp(-k)
    assert c.check(Answer(half, 'sympy', [])).level == 'wrong', 'right only for k > 0'
    assert c.check(Answer(half.subs(k, sp.Abs(k)) * sp.sign(k), 'sympy', [])).level == 'yes'
    for t, form in (('fourier(x/(x^2+1), x, k)', sp.sign), ('fourier(1/(x^2+2*x+2), x, k)', sp.Abs), ('fourier(exp(-(x-1)^2), x, k)', None)):
        p = read(t)
        r = solve(p, 30)
        assert r['verdict'].level in ('yes', 'twice') and 'halves' in p.data, t
        assert (form is None or r['answer'].value.has(form)) and not r['answer'].value.has(sp.Piecewise), (t, r['answer'].value)
        assert any(v[p.data['s']] < 0 for v, _, _ in r['verdict'].samples), t
    print('Fourier transforms hold for every real k, and a formula for k > 0 alone is refused')



def test_laplace_rules():
    """Periodic functions with jumps or corners, and inverses with a logarithm, are solved and worked; a damaged answer is refused
    by the check, which integrates past the many jumps itself."""
    from gr.laprules import by_derivative, periodic
    from gr.reader import read
    from gr.solve import solve
    from gr.types.transform import TYPE
    t, s = sp.Symbol('t', real=True), sp.Symbol('s', positive=True)
    assert periodic(sp.floor(t), t, s) is None, 'not periodic'
    assert periodic(sp.sin(t), t, s) is None, 'nothing jumps: the ordinary rules do it'
    for text, want in (('laplace(abs(t-2*floor((t+1)/2)), t, s)', sp.tanh(s / 2) / s**2), ('laplace(sign(sin(t)), t, s)', sp.tanh(sp.pi * s / 2) / s)):
        p = read(text)
        r = solve(p, 40)
        assert r['verdict'].level in ('yes', 'twice'), (text, r['verdict'])
        assert sp.simplify(r['answer'].value - want.subs(s, p.data['s'])) == 0, (text, r['answer'].value)
        assert 'repeats with period' in str(worked_of(p, r)), text
        c = TYPE.checker(p)
        assert c.check(Answer(2 * want.subs(s, p.data['s']), 'sympy', [])).level == 'wrong', text
    T = sp.Symbol('t', positive=True)
    assert by_derivative(sp.log(s), s, T) is None, 'no transform tends to infinity'
    assert sp.simplify(by_derivative(sp.atan(3 / s), s, T)[1] - sp.sin(3 * T) / T) == 0
    p = read('ilaplace(ln((s+3)/(s+1)), s, t)')
    r = solve(p, 40)
    tt = p.data['t']
    assert r['verdict'].level in ('yes', 'twice') and sp.simplify(r['answer'].value - (sp.exp(-tt) - sp.exp(-3 * tt)) / tt) == 0, r['answer'].value
    assert '-F\'(s)' in str(worked_of(p, r)), 'steps'
    print('periodic functions and inverses with a logarithm are solved, checked and worked')


def test_pieces_along_k():
    """A Fourier transform that changes formula with k is found whole for every k; one that holds for small k only, a wrong
    break, and a sum that counts with the problem's own letter are refused."""
    from gr.reader import read
    from gr.solve import solve
    from gr.types.transform import TYPE
    p = read('fourier(sin(2*x)/x, x, k)')
    k = p.data['s']
    c = TYPE.checker(p)
    right = sp.Piecewise((sp.sqrt(sp.pi / 2), sp.Abs(k) < 2), (0, True))
    assert c.check(Answer(sp.sqrt(sp.pi / 2), 'sympy', [])).level == 'wrong', 'holds only for |k| < 2'
    assert TYPE.checker(p).check(Answer(sp.Piecewise((sp.sqrt(sp.pi / 2), sp.Abs(k) < sp.Rational(9, 4)), (0, True)), 'sympy', [])).level == 'wrong', 'a break in the wrong place'
    assert TYPE.checker(p).check(Answer(right, 'sympy', [])).level == 'yes'
    for t, at, want in (('fourier(sin(x)/x, x, k)', '3/2', 0), ('fouriercos(besselj(0,x), x, k)', '1/2', sp.sqrt(2) / sp.sqrt(sp.pi) / sp.sqrt(sp.Rational(3, 4)))):
        p = read(t)
        r = solve(p, 40)
        a = r['answer']
        assert r['verdict'].level in ('yes', 'twice') and not a.conditions, (t, a)
        assert sp.simplify(a.value.subs(p.data['s'], sp.Rational(at)) - want) == 0, (t, a.value)
    print('transforms in pieces along k are found whole and checked on both sides of each break')


def test_transform_routes():
    """Steps for transforms cut off by a step, one-sided Fourier transforms, Gamma integrals with any power, Mellin transforms by a
    geometric series or by parts, fractional powers of s, and sums of delayed terms."""
    from gr.reader import read
    from gr.solve import solve
    for t, word in (('fouriersin(heaviside(2-x), x, k)', 'only that stretch counts'), ('fourier(heaviside(x)*x^2*exp(-x), x, k)', 'makes $f$ zero'),
                    ('fouriercos(exp(-x)/sqrt(x), x, k)', 'polar form'), ('mellin(1/(exp(2*x)-1), x, s) for s>1', 'term by term'),
                    ('mellin(ln(1+x), x, s) for -1<s<0', 'by parts'), ('ilaplace(1/(s+2)^(3/2), s, t)', 'for any $p > 0$'),
                    ('ilaplace((exp(-2*s)-exp(-5*s))/s, s, t)', 'term by term')):
        p = read(t)
        r = solve(p, 40)
        assert r['verdict'].level in ('yes', 'twice'), t
        assert word in str(worked_of(p, r)), (t, worked_of(p, r))
    print('transforms cut off by steps, one-sided, with any power, by series or by parts, and delayed sums are worked')


def worked_of(p, r):
    from gr.worked import worked
    return worked(p, r['answer'])


if __name__ == '__main__':
    test()
    test_known()
    test_every_k()
    test_laplace_rules()
    test_pieces_along_k()
    test_transform_routes()

"""Where answers hold, and what they leave out: conditions and special values (gr/scope.py), lost solutions and loose
starting values of differential equations (gr/odemore.py). Every case was a fault found by a survey in December 2026."""
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from gr import scope
from gr.odemore import any_sign, conditions, lost, others
from gr.problem import TYPES, Answer
from gr.reader import read

warnings.filterwarnings('ignore')
NAMES = {**{c: sp.Symbol(c) for c in 'abcknmxst'}, 'C1': sp.Symbol('C1'), 'C2': sp.Symbol('C2')}


def put(p, t):
    """The text as an expression in the problem's own letters."""
    own = {s.name.rstrip('_'): s for s in p.letters}
    if 'x' in p.data and isinstance(p.data['x'], sp.Symbol):
        own.setdefault(p.data['x'].name, p.data['x'])
    return sp.sympify(t, locals={**NAMES, **own})


# problem, an engine's answer, the condition that must be found ('' when it holds everywhere)
NEEDS = [('int(x^a, x, 0, 1) for a>-5', '1/(a+1)', 'a > -1'), ('int(x^(a-1)/(1+x), x, 0, oo)', 'pi/sin(pi*a)', 'a < 1'), ('sum(sin(k*x)/k, k, 1, oo)', '(pi-x)/2', 'x < 2*pi'),
         ('int(sin(a*x)/x, x, 0, oo) for a real', 'pi/2', 'a > 0'), ('int(exp(-a*x), x, 0, oo)', '1/a', ''), ('int(1/(x^2+a^2), x, 0, oo)', 'pi/(2*a)', ''),
         ('limit(x^a, x, oo) for a real', 'oo', 'a > 0'), ('limit(x^a, x, 0) for a real', '0', 'a > 0'), ('limit(sin(a*x)/x, x, 0) for a real', 'a', ''), ('int(abs(x-a), x, 0, 1)', 'a**2-a+1/2', 'a < 1')]
# problem, answer, the special value that must be named, None where there is none
CASES = [('int(sin(a*x)*sin(b*x), x)', 'sin((a-b)*x)/(2*(a-b))-sin((a+b)*x)/(2*(a+b))', 'a = b'), ('sum(x^k, k, 0, n)', '(x**(n+1)-1)/(x-1)', 'x = 1'), ('int(x^n, x)', 'x**(n+1)/(n+1)', None),
         ('int(1/(a*x+b), x)', 'log(a*x+b)/a', None), ('solve(a*x=b, x) for a real, b real', 'FiniteSet(b/a)', 'a = 0'), ('solve(a*x=b, x)', 'FiniteSet(b/a)', None), ('int(1/(x^2+b*x+c), x)', '2*atan((b+2*x)/sqrt(4*c-b**2))/sqrt(4*c-b**2)', r'c = \frac{b^{2}}{4}'),
         ('rank([[1,a],[1,1]])', '2', 'a = 1'), ('rank([[a,b],[b,a]])', '2', 'a = b'), ("dsolve(y''-a*y'+b*y=0, y(x))", 'C1*exp(x*(a-sqrt(a**2-4*b))/2)+C2*exp(x*(a+sqrt(a**2-4*b))/2)', r'b = \frac{a^{2}}{4}'), ("dsolve(y''+k^2*y=0, y(x))", 'C1*cos(k*x)+C2*sin(k*x)', None)]
# equation, general solution, the solutions it leaves out
LOST = [("dsolve(y'=y^2, y(x))", '1/(C1-x)', ['0']), ("dsolve(y'=y^2-1, y(x))", '(C1+exp(2*x))/(C1-exp(2*x))', ['1']), ("dsolve(y'=1+y^2, y(x))", 'tan(C1+x)', []), ("dsolve(y=x*y'+y'^2, y(x))", 'C1*x+C1**2', ['-x**2/4']),
        ("dsolve(y'=2*x*y, y(x))", 'C1*exp(x**2)', []), ("dsolve(y''=y'^2, y(x))", 'C2-log(C1+x)', ['C1']), ("dsolve(y'=sqrt(y), y(x))", '(C1+x)**2/4', ['0']), ("dsolve(x*y'=y*ln(y), y(x))", 'exp(C1*x)', []), ("dsolve(y'=y*(1-y), y(x))", 'exp(x)/(C1+exp(x))', ['0'])]
# starting value, the solution given, another one through the same point
LOOSE = [("dsolve(y'=y^(2/3), y(x), y(0)=0)", '0', 'x**3/27'), ("dsolve(y'=sqrt(y), y(x), y(1)=0)", '0', '(x-1)**2/4'), ("dsolve(y'=sqrt(1-y^2), y(x), y(0)=1)", '1', 'cos(x)'), ("dsolve(y'=y^2, y(x), y(0)=1)", '1/(1-x)', None), ("dsolve(y'=y, y(x), y(0)=0)", '0', None)]


def test_conditions():
    for t, a, want in NEEDS:
        p = read(t)
        C = TYPES[p.type].checker(p)
        C.prepare()
        more, fails = scope.explore(p, Answer(put(p, a), 'sympy'), C)
        assert fails is None and [str(c) for c in more] == ([want] if want else []), (t, more, fails)
    p = read('int(exp(-a*x), x, 0, oo)')                      # right at some values only, for no simple reason
    C = TYPES[p.type].checker(p)
    a = put(p, '1/a')
    wrong = Answer(sp.Piecewise((a, sp.Abs(sp.sin(7 * p.letters[0])) < sp.Rational(4, 5)), (2 * a, True)), 'sympy')
    from gr.problem import Verdict
    _, v = scope.agreed(p, wrong, Verdict('yes'), C)
    assert v.level == 'partial' and 'fails' in v.note
    print('%d answers with the condition they need' % len(NEEDS))


def test_cases():
    for t, a, want in CASES:
        p = read(t)
        got = scope.special(p, Answer(put(p, a), 'sympy'))
        assert [s['when'] for s in got] == ([want] if want else []), (t, got)
        for s in got:
            q = read(s['text'])                               # the button's text is readable, and the letter is gone
            assert len(q.letters) == len(p.letters) - 1, (t, s)
    p = read('simplify((x^2-1)/(x-1))')
    assert [s['need'] for s in scope.special(p, Answer(put(p, 'x+1'), 'sympy'))] == [r'x \neq 1']
    print('%d answers with their special values' % len(CASES))


def test_lost():
    x = sp.Symbol('x', real=True)
    e = lambda t: sp.sympify(t, locals={**NAMES, 'x': x})
    for t, a, want in LOST:
        got = lost(read(t), e(a))
        assert len(got) == len(want) and all(any(sp.simplify(g - e(w)) == 0 for g in got) for w in want), (t, got)
    for t, a, want in LOOSE:
        loose, got = others(read(t), e(a))
        assert loose == bool(want) and (not want or any(sp.simplify(z - e(want)) == 0 for z, _ in got)), (t, loose, got)
    k = lambda t: conditions(read(t).data)
    assert k("dsolve(y''+y=0, y(x), y(0)=0, y(pi)=1)")['kind'] == 'none'
    for t, f in (("dsolve(y''+y=0, y(x), y(0)=0, y(pi)=0)", 'C1*sin(x)'), ("dsolve(x*y'=2*y, y(x), y(0)=0)", 'C1*x**2')):
        r = k(t)
        p = read(t)
        assert r['kind'] == 'many' and sp.simplify(r['value'] - e(f)) == 0, (t, r)
        C = TYPES['ode'].checker(p)
        assert C.check(Answer(r['value'], 'trial')).level == 'yes' and C.check(Answer(sp.Integer(0), 'trial')).level == 'no'
    assert k("dsolve(y''+y=0, y(x), y(0)=0, y(pi/2)=1)") is None and k("dsolve(y''+y=0, y(x), y(0)=0, y'(0)=1)") is None
    assert any_sign(e('asin(exp(C1+x))')) == e('asin(C1*exp(x))') and any_sign(e('exp(C1*x)')) is None
    print('%d equations with the solutions that are lost, %d starting values' % (len(LOST), len(LOOSE)))


def test_reading():
    p = read('int(exp(-a*x)*cos(b*x), x, 0, oo) for a, b real')
    assert all(s.is_real and s.is_positive is None for s in p.letters)
    assert [s.is_integer for s in read('int(sin(m*x)*sin(q*x), x, 0, pi) for m, q integer').letters] == [True, True]
    p = read('int(sin(a*x)*sin(b*x), x) for a=b')
    assert len(p.letters) == 1 and len(p.fixed) == 1 and p.data['f'] == sp.sin(p.letters[0] * p.data['x'])**2
    assert read(r'\int_0^\infty e^{-a x} dx for a=2').letters == []
    assert len(read("dsolve(y''+a*y=0, y(x), y(0)=1, y'(0)=0) for a=b^2").letters) == 1
    from gr.latex import Bad
    for t in ('int(1/(a-b), x) for a=b', 'int(x^a, x, 0, 1) for a=a+1', 'int(x^a, x, 0, 1) for a'):
        try:
            read(t)
        except Bad:
            continue
        raise AssertionError('should not be readable: ' + t)


GROWING = [('laplace(sinh(4*x/3), x, s)', 's > 4/3'), ('laplace(exp(5*x), x, s)', 's > 5'), ('laplace(exp(7*x)*cos(2*x), x, s)', 's > 7'), ('laplace(x*exp(5*x/2), x, s)', 's > 5/2'),
           ('laplace(sinh(20*x), x, s)', 's > 20'), ('laplace(sinh(3*a*x/4), x, s) for a>0', 'a < 4*s/3'), ('laplace(exp(-x)*sin(3*x), x, s)', '')]
BACK = ['7/(s^2-196)', '1/(s-25)', 's/((s-11)^2+9)', '1/(s^2-4)', '1/(s-a)']


def test_growing():
    """Laplace transforms of growing functions, with the s from which they hold, and back; wrong ones are refused."""
    import sympy as sp
    from gr.problem import Answer
    from gr.reader import read
    from gr.solve import solve
    from gr.types.transform import TransformChecker, _Inverse
    for q, want in GROWING:
        p = read(q)
        r = solve(p, 30)
        assert r['verdict'].level == 'twice', q
        got = [str(c) for c in r['answer'].conditions if not isinstance(c, sp.Ne)]
        assert got == ([want] if want else []), (q, got)
        for wrong in (r['answer'].value * sp.Rational(1001, 1000), r['answer'].value + 1 / p.data['s']**6, r['answer'].value.subs(p.data['s'], p.data['s'] + sp.Rational(1, 50))):
            assert TransformChecker(p).check(Answer(wrong, 'test')).level == 'wrong', (q, wrong)
    for F in BACK:
        p = read('ilaplace(%s, s, t)' % F)
        r, t = solve(p, 30), p.data['t']
        assert r['verdict'].level == 'twice', F
        f = r['answer'].value
        for wrong in (f * sp.Rational(1001, 1000), f + sp.exp(-t), f + t, f.subs(t, t * sp.Rational(101, 100))):
            assert _Inverse(p).check(Answer(wrong, 'test')).level != 'yes', (F, wrong)
    print(len(GROWING), 'transforms of growing functions with the place where they begin to hold,', len(BACK), 'back;', 3 * len(GROWING) + 4 * len(BACK), 'wrong ones refused')


if __name__ == '__main__':
    test_reading()
    test_conditions()
    test_cases()
    test_lost()
    test_growing()

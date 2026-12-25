"""Problems the solver once could not do: equations and inequalities with endless solutions that do not repeat, limits that settle very
slowly, and double integrals of waves that fade slowly. Each with wrong answers that the checks must refuse."""
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402
from gr import inside, roots  # noqa: E402
from gr.inequality import Member, pieces, solve as by_signs  # noqa: E402
from gr.problem import Answer, TYPES  # noqa: E402
from gr.reader import read  # noqa: E402

ALL, NZ, N0, N1 = (sp.Symbol('n', integer=True, **k) for k in ({}, dict(nonzero=True), dict(nonnegative=True), dict(positive=True)))
Z = dict(n=ALL, z=NZ, p=N0, q=N1, pi=sp.pi, sqrt=sp.sqrt, log=sp.log, exp=sp.exp)
# equation, its solutions (n any whole number, z not 0, p from 0, q from 1), and lists that are wrong or not complete
EQUATIONS = [('sin(x)/x=0', ['pi*z'], [['pi*n'], ['2*pi*z'], ['pi*q']]),
             ('cos(1/x)=0', ['1/(pi/2+pi*n)'], [['1/(pi/2+pi*p)'], ['1/(pi/2+2*pi*n)'], ['1/(pi/3+pi*n)']]),
             ('sin(1/x)=0', ['1/(pi*z)'], [['1/(pi*q)'], ['1/(2*pi*z)']]),
             ('sin(x^2)=0', ['sqrt(pi*p)', '-sqrt(pi*p)'], [['sqrt(pi*p)'], ['sqrt(pi*q)', '-sqrt(pi*q)'], ['sqrt(2*pi*p)', '-sqrt(2*pi*p)']]),
             ('cos(sqrt(x))=0', ['(pi/2+pi*p)^2'], [['(pi/2+2*pi*p)^2'], ['pi^2/4']]),
             ('sin(exp(x))=0', ['log(pi*q)'], [['log(2*pi*q)'], ['log(pi)']]),
             ('sin(ln(x))=0', ['exp(pi*n)'], [['exp(pi*p)'], ['exp(2*pi*n)'], ['exp(pi)', '1']]),
             ('sin(x^2+2*x)=1', ['-1+sqrt(1+pi/2+2*pi*p)', '-1-sqrt(1+pi/2+2*pi*p)'], [['-1+sqrt(1+pi/2+2*pi*p)']])]
# the limit is e, and rounding makes it look like 1: no answer is better than that one
BLIND = ['limit((1+exp(-exp(x)))^(exp(exp(x))),x,oo)', 'limit(cosh(exp(-exp(x)))^(exp(2*exp(x))),x,oo)']
NUMBERS = [('sin(50*x)=2*x', 15, None), ('sin(1/x)=x', 14, 20), ('tan(1/x)=x', 14, 20), ('tan(x)=x', 11, 20), ('x*tan(x)=1', 14, 20)]
LIMITS = [('limit(ln(x)/x^(1/100),x,oo)', '0', ['1', '100', 'oo']), ('limit(x^(1/100)/ln(x),x,oo)', 'oo', ['0', '1']), ('limit(x^(1/100)*ln(x),x,0,+)', '0', ['1', '-oo']),
          ('limit((1+1/x)^x,x,oo)', 'E', ['1', 'oo']), ('limit(x*ln(1+2/x),x,oo)', '2', ['0', '1']), ('limit(cosh(1/x)^(x^2),x,oo)', 'sqrt(E)', ['1']),
          ('limit((1+x)^(1/x),x,0)', 'E', ['1']), ('limit(x*(exp(1/x)-1),x,oo)', '1', ['0']), ('limit((1+1/ln(x))^ln(x),x,oo)', 'E', ['1']),
          ('limit(x^2*exp(-x),x,oo)', '0', ['1']), ('limit(exp(x)/x^5,x,oo)', 'oo', ['0']), ('limit(x^x,x,0,+)', '1', ['0']),
          ('limit(x*exp(-exp(x)),x,oo)', '0', ['1', 'oo']), ('limit(exp(exp(x))/x,x,oo)', 'oo', ['0']), ('limit(exp(exp(x))/exp(x^5),x,oo)', 'oo', ['0', '1']), ('limit(exp(exp(x)+exp(-x))/exp(exp(x)),x,oo)', '1', ['0', 'E']),
          ('limit(ln(x+1)-ln(x),x,oo)', '0', ['1']), ('limit((x+1)-x,x,oo)', '1', ['0']), ('limit(x*(sqrt(x^2+1)-x),x,oo)', '1/2', ['0', '1'])]
SETS = ['x*sin(x)>0', 'x*sin(x)>=0', 'sin(x)/x>0', 'x^2*sin(x)>0', '(x-1)*cos(x)<0', 'x*(x-10)*sin(x)>=0', 'sin(x)*(x^2-4)*x<=0', 'cos(2*x)/(x-1)>0']
WAVES = [('int(int(sin(x)*exp(-x*y), y, 0, oo), x, 0, oo)', 'pi/2'), ('int(int(sin(x)*sin(y)/(x*y), y, 0, oo), x, 0, oo)', 'pi^2/4')]


def test_equations():
    refused = 0
    for t, want, wrong in EQUATIONS:
        p = read('solve(%s, x)' % t)
        S = roots.solve(p)[0][0]
        W = sp.FiniteSet(*[sp.sympify(w.replace('^', '**'), locals=Z) for w in want])
        x = p.data['xs'][0]
        L = [roots.Line(s, {}, {x}) for s in S.args]
        for w in W.args:                                         # the same solutions, and no more
            for k in (1, 2, 7):
                assert any(l.has(roots.Line(w, {}, {x}).at(k)) for l in L), (t, S)
        for s in S.args:
            for k in (1, 2, 7):
                assert any(roots.Line(w, {}, {x}).has(roots.Line(s, {}, {x}).at(k)) for w in W.args), (t, S)
        c = TYPES['solve'].checker(p)
        v = c.confirm(c.check(Answer(S, 'roots')))
        assert v.level == 'twice', (t, v.level, v.reason)
        for bad in wrong:
            B = sp.FiniteSet(*[sp.sympify(w.replace('^', '**'), locals=Z) for w in bad])
            v = c.check(Answer(B, 'roots'))
            v = c.confirm(v) if v.level == 'yes' else v
            assert v.level != 'twice', (t, bad)
            refused += 1
    for t, n, reach in NUMBERS:
        p = read('solve(%s, x)' % t)
        S, why = roots.solve(p)[0]
        assert len(S.args) == n and any('are listed' in w for w in why) == bool(reach), (t, S, why)
        c = TYPES['solve'].checker(p)
        assert c.check(Answer(S, 'roots', steps=why)).level == 'yes'
        assert c.check(Answer(sp.FiniteSet(*list(S.args)[1:]), 'roots', steps=why)).level != 'yes', t      # one left out
        if reach:
            assert c.check(Answer(S, 'roots')).level != 'yes', t                                           # it must say that there are more
    assert len(read('solve(x^2=4)').data['xs']) == 1
    print('gaps: %d equations, %d wrong lists refused' % (len(EQUATIONS) + len(NUMBERS), refused + 5))


def test_limits():
    for t, want, wrong in LIMITS:
        p = read(t)
        c = TYPES['limit'].checker(p)
        assert c.check(Answer(sp.sympify(want), 'sympy')).level == 'yes', t
        for w in wrong:
            assert c.check(Answer(sp.sympify(w), 'sympy')).level != 'yes', (t, w)
    for t in BLIND:
        p = read(t)
        assert TYPES['limit'].checker(p).check(Answer(sp.Integer(1), 'sympy')).level != 'yes', t
    print('gaps: %d slow limits' % len(LIMITS))


def test_sets():
    """Against plain arithmetic at many places, the ends included."""
    import math
    tried = 0
    for t in SETS:
        p = read(t)
        d = p.data
        v = by_signs(d['rels'], d['x'], cut=d['gone'])['value']
        assert bool(pieces(v)) == (t != 'x^2*sin(x)>0'), t
        m, f = Member(v), compile(t.replace('^', '**'), 't', 'eval')
        env = dict(sin=math.sin, cos=math.cos)
        for k in range(-1500, 1500):
            x = k / 31 + .0013
            assert m(mp.mpf(x)) == eval(f, env, dict(x=x)), (t, x)
            tried += 1
        c = TYPES['inequality'].checker(p)
        assert c.check(Answer(v, 'signs')).level == 'yes', t
        if not pieces(v):
            continue
        (a, s), (b, r) = v[0], v[-1]
        for bad in (sp.Tuple(*v[1:]), sp.Tuple((a, sp.Tuple(sp.Interval(s[0].start + 1, s[0].end + 1), s[1])), *v[1:]), sp.Tuple((a, s), *v[1:-1], (b, sp.Tuple(r[0], 2 * r[1])))):
            assert c.check(Answer(bad, 'signs')).level != 'yes', (t, bad)
    print('gaps: %d inequalities at %d places' % (len(SETS), tried))


def test_waves():
    warnings.filterwarnings('ignore')
    for t, want in WAVES:
        p = read(t)
        c = TYPES['multiple'].checker(p)
        w = sp.sympify(want.replace('^', '**'))
        v = c.check(Answer(w, 'layers'))
        assert v.level == 'yes' and c.confirm(v).level == 'twice', t
        assert c.check(Answer(w * sp.Rational(1001, 1000), 'layers')).level != 'yes', t
    print('gaps: %d integrals of fading waves' % len(WAVES))


if __name__ == '__main__':
    test_equations()
    test_limits()
    test_sets()
    test_waves()

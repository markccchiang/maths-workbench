"""Inequalities: random ones against plain arithmetic that shares no code with the solver, answers that depend on letters, places
where a side has no value, and a check that must refuse wrong ends.   test_inequalities.py [how many random ones]"""
import math
import random
import re
import sys
import warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings('ignore')

from gr.inequality import Member, cases, solve, words, worked  # noqa: E402
from gr.problem import Answer  # noqa: E402
from gr.reader import read  # noqa: E402
from gr.types.inequality import Checker  # noqa: E402

R = random.Random(1)
PLAIN = {'abs': abs, 'sqrt': math.sqrt, 'sin': math.sin, 'exp': math.exp}


def poly(d):
    return '+'.join('(%d)*x^%d' % (R.randint(-5, 5), k) for k in range(d + 1))


def factor():
    return '(x-(%s))' % R.choice(['1', '2', '-3', '1/2', '0', '-1', '3'])


KINDS = [lambda op: poly(2) + op + poly(1),
         lambda op: '%s*%s/(%s*%s)%s0' % (factor(), factor(), factor(), factor(), op),
         lambda op: 'abs(%s)%sabs(%s)' % (poly(1), op, poly(1)),
         lambda op: 'sqrt(x+%d)%s%s' % (R.randint(0, 5), op, poly(1)),
         lambda op: '%d*sin(%d*x)+%d%s0' % (R.randint(1, 3), R.randint(1, 3), R.randint(-2, 2), op),
         lambda op: poly(3) + op + '0',
         lambda op: factor() + '/' + factor() + op + factor(),
         lambda op: 'exp(2*x)%+d*exp(x)%+d%s0' % (R.randint(-4, 4), R.randint(-4, 4), op)]


def value(t):
    p = read('solve(%s, x)' % t)
    return p, solve(p.data['rels'], p.data['x'], cut=p.data['gone'])['value']


def test_random(n=160):
    for i in range(n):
        t = KINDS[i % len(KINDS)](R.choice(['<', '>', '<=', '>=']))
        p, v = value(t)
        f, inside = eval('lambda x:' + t.replace('^', '**'), PLAIN), Member(v)
        for x in [k / 2 for k in range(-12, 13)] + [R.uniform(-6, 6) for _ in range(200)]:
            try:
                true = f(x)
            except (ValueError, ZeroDivisionError):
                true = False
            assert true == inside(x), (t, x, true, words(v, p.data['x'], False))
        assert worked(p, Answer(v, 'signs')), 'no steps for ' + t


def test_letters():
    for t, want in (('x^2-(a+b)*x+a*b<0', {'a < x < b': 'a < b', 'b < x < a': 'b < a'}),
                    ('x^2-2*a*x+1>0', {'x < a - sqrt(a^2 - 1) or x > a + sqrt(a^2 - 1)': 'a > 1', 'every real number': 'a < 1'}),
                    ('abs(x-a)<b', {'a - b < x < a + b': ''}),
                    ('a*x^2+b*x+c>0', {'every real number': 'b**2 < 4*a*c', 'x < (-b - sqrt(-4*a*c + b^2))/(2*a) or x > (-b + sqrt(-4*a*c + b^2))/(2*a)': 'b**2 > 4*a*c'})):
        p = read('solve(%s, x)' % t)
        got = {words(v, p.data['x'], False): ', '.join(map(str, c)) for v, c in cases(p)}
        assert got == want, (t, got)
    p = read('solve(x^2-2*a*x+1>0, x) for a<=1')                # at a = 1 the answer is another one
    assert [list(map(str, c)) for _, c in cases(p)] == [['a < 1']], cases(p)


def test_holes():
    for t, want in (('(x-1)/(x-1)>0', 'x != 1'), ('x^2/x>=0', 'x > 0'), ('x^x<2', None), ('exp(-x)>0', 'every real number'), ('1/x^2>0', 'x != 0')):
        p, v = value(t)
        assert want is None or words(v, p.data['x'], False) == want, (t, v)


def test_refused():
    """A wrong end, a missing part or a wrong sign must not pass."""
    import sympy as sp
    I, U, T = sp.Interval, sp.Union, sp.Tuple
    for t, wrong in (('cos(x)<=0', T(I.open(sp.pi / 2, 3 * sp.pi / 2), 2 * sp.pi)), ('cos(x)<0', T(I(sp.pi / 2, 3 * sp.pi / 2), 2 * sp.pi)),
                     ('x^2<4', I(-2, 2)), ('x^2<=4', I.open(-2, 2)), ('x^2<4', I.open(-2, sp.Rational(1999, 1000))), ('x^2>4', I.open(2, sp.oo)),
                     ('(x-1)*(x+2)^2*(x-3)<=0', I(1, 3)), ('1/x<2', U(I(-sp.oo, 0), I.open(sp.Rational(1, 2), sp.oo))),
                     ('ln(x)<1', I.open(-sp.oo, sp.E)), ('sin(x)>1/2', T(I.open(sp.pi / 6, 5 * sp.pi / 6), sp.pi)), ('x>sin(x)', sp.S.Reals)):
        c = Checker(read('solve(%s, x)' % t))
        v = c.check(Answer(wrong, 'test'))
        if v.level == 'yes':
            v = c.confirm(v)
        assert v.level in ('no', 'wrong'), (t, wrong)


if __name__ == '__main__':
    test_random(int(sys.argv[1]) if len(sys.argv) > 1 else 160)
    test_letters()
    test_holes()
    test_refused()
    print('inequalities: all passed')

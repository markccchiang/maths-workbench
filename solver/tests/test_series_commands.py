"""converges(...) and fourierseries(...): random problems whose answer is known beforehand, and changed answers, which the checks must refuse."""
import random
import sys
from pathlib import Path

import sympy as sp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gr.convergence import ABS, COND, DIV, Open, brackets, decide, interval, measure
from gr.latex import Bad
from gr.problem import TYPES, Answer
from gr.reader import read

k = sp.Symbol('k', integer=True)
x = sp.Symbol('x', real=True)
R = sp.Rational


def test_tests(n=60, seed=1):
    """r^k k^-p (ln k)^-q with and without changing signs, dressed up with factors that tend to a number."""
    rng = random.Random(seed)
    for _ in range(n):
        r = rng.choice([1] * 6 + [R(1, 2), R(4, 3)])
        p, q, flip = rng.choice([0, R(1, 2), R(3, 4), 1, 1, 1, R(5, 4), 2]), rng.choice([0, 0, R(1, 2), 1, 2, -1]), rng.random() < .5
        dress = rng.choice([1, 3, (k + 5) / (2 * k + 1), sp.atan(k), k * sp.sin(1 / k), sp.exp(1 / k)])
        a = r**k * k**-p * sp.log(k)**-q * dress * ((-1)**k if flip else 1)
        small = r < 1 or r == 1 and (p > 1 or p == 1 and q > 1)
        gone = r < 1 or r == 1 and (p > 0 or p == 0 and q > 0)
        want = ABS if small else COND if flip and gone else DIV
        try:
            got = decide(a, k)
        except Open:
            got = ('open', 1)
        assert got[0] == want and got[1], (a, got[0], want)
        m = measure(a, k)
        assert m in (want, None), ('measured', a, m, want)
    print(n, 'series: the verdict is the known one')


def test_products():
    f, b = sp.factorial, sp.binomial
    for a, want in ((f(k) / k**k, ABS), (f(k)**2 / f(2 * k), ABS), (f(k)**2 * 5**k / f(2 * k), DIV), (b(2 * k, k) / 4**k, DIV), ((-1)**k * b(2 * k, k) / 4**k, COND), ((-1)**k * sp.log(k) / k, COND), (b(2 * k, k) / 4**k / k, ABS),
                    ((1 + 1 / k)**(k**2) / 3**k, ABS), ((1 + 1 / k)**(k**2) / 2**k, DIV), (sp.sin(k) / k, COND), (sp.cos(k / 2) / sp.sqrt(k), COND), (sp.sin(k), DIV), (sp.sin(k) / k**2, ABS),
                    (1 - sp.cos(1 / k), ABS), (sp.sqrt(k + 1) - sp.sqrt(k), DIV), (sp.exp(-sp.sqrt(k)), ABS), (sp.sin(sp.pi * k) / k, ABS), (sp.cos(sp.pi * k) / k, COND)):
        try:
            got = decide(a, k)[0]
        except Open:
            got = 'open'
        assert got == want or a.has(sp.sin) and got == 'open' and want == DIV, (a, got, want)
    for a in (1 / (k * sp.log(k) * sp.log(sp.log(k))), (-1)**k / (k + sp.sin(k)), (-1)**k / (sp.sqrt(k) + (-1)**k)):      # open, or right: the first and the last diverge
        try:
            got = decide(a, k)[0]
        except Open:
            got = None
        assert got is None, (a, got)
        assert measure(a, k) in (None, COND) if a.has(sp.sin) else measure(a, k) in (None, DIV), (a, measure(a, k))
    for a, want in ((sp.sin(k) / k, COND), (sp.cos(k / 2) / sp.sqrt(k), COND), ((-1)**k / sp.log(k), COND), ((-1)**k / k + 1 / k**2, COND), ((-1)**k / sp.sqrt(k) + 1 / k, DIV), (sp.sin(k) / k + 1 / (k * sp.log(k)), DIV)):
        assert measure(a, k) in (want, None), (a, measure(a, k), want)
    print('products, roots and waves: verdicts right')


def test_intervals(n=40, seed=2):
    rng = random.Random(seed)
    T = TYPES['converges']
    from gr.problem import Problem
    for i in range(n):
        c, r, m, p, flip = rng.randint(-3, 3), rng.choice([R(1, 2), 1, 2, 3, sp.sqrt(2)]), rng.choice([1, 1, 1, 2]), rng.choice([-1, 0, R(1, 2), 1, 2]), rng.random() < .5
        a = (x - c)**(m * k) / r**(m * k) * k**-p * ((-1)**k if flip else 1)
        good = {1: p > 1 or p > 0 and flip, -1: p > 1 or p > 0 and (flip == (m % 2 == 0))}
        want = sp.Interval(c - r, c + r, not good[-1], not good[1])
        got = interval(a, k, x)
        assert got[0] == want and got[2] == r and got[3] == c, (a, got[0], want)
        if i < 12:
            C = T.checker(Problem('converges', '', dict(f=a, k=k, a=sp.Integer(1), x=x)))
            assert C.check(Answer(want, 'closed')).level == 'yes', a
            for w in (sp.Interval(want.start, want.end, not want.left_open, want.right_open), sp.Interval(want.start, want.end, want.left_open, not want.right_open),
                      sp.Interval(want.start, want.end + r / 10, want.left_open, want.right_open), sp.Interval(want.start + r / 10, want.end, want.left_open, want.right_open)):
                assert C.check(Answer(w, 'closed')).level == 'wrong', (a, w)
    for a, want in ((x**k / sp.factorial(k), '(-oo, oo)'), (sp.factorial(k) * (x - 2)**k, '{2}'), (sp.factorial(k) / k**k * x**k, '(-E, E)'), (sp.binomial(2 * k, k) * x**k, '[-1/4, 1/4)')):
        assert brackets(interval(a, k, x)[0], False) == want, a
    print(n, 'power series: the intervals are the known ones; changed ends are refused')


def test_first_terms():
    """A sum from k = -1 or -2: where a first term such as x^(-1) has no value, the series has none, so that x is left out."""
    from gr.problem import Problem
    from gr.types.converges import find, steps
    T = TYPES['converges']
    for t, lo, want in (('converges(x^k, k, -1, oo, x)', -1, sp.Union(sp.Interval.open(-1, 0), sp.Interval.open(0, 1))),
                        ('converges((x-2)^k, k, -2, oo, x)', -2, sp.Union(sp.Interval.open(1, 2), sp.Interval.open(2, 3))),
                        ('converges(x^k/k, k, 1, oo, x)', 1, sp.Interval.Ropen(-1, 1))):
        p = read(t)
        got = find(p)
        assert got == want, (t, got)
        C = T.checker(p)
        assert C.check(Answer(want, 'closed')).level == 'yes', t
        if lo < 0:                                       # the whole interval, with the point where a term has no value, is wrong
            whole = sp.Interval(want.args[0].start, want.args[-1].end, True, True)
            assert C.check(Answer(whole, 'closed')).level == 'wrong', t
            assert 'no value' in steps(p, Answer(want, 'closed'))[-1]['t'], t
            assert ' U ' in brackets(want, False) and '\\cup' in brackets(want)
    print('sums from k = -1 and -2: the x where a first term has no value are left out, and the whole interval is refused')


def test_series_in_x():
    """Series in x that are not power series in x - c: 1/k^s(x) as a p-series, a bound by |sin|, |cos| <= 1 or |sin u| <= |u|,
    a power series in 1/x, 1/(x + 1) or e^(-2 x), beside cos(k x), powers x^(k^2), and a sum of two series. Each set is the one
    the solver's check accepts, and a changed set is refused."""
    from gr.types.converges import find, steps
    T = TYPES['converges']
    I, U, oo = sp.Interval, sp.Union, sp.oo
    cases = (('1/k^(2*x)', I.open(sp.Rational(1, 2), oo), I(sp.Rational(1, 2), oo)),
             ('(-1)^k/k^(x-1)', I.open(1, oo), I.open(2, oo)),
             ('cos(k*x)/k^3', sp.Reals, I.open(-1, 1)),
             ('3^k*sin(x/4^k)', sp.Reals, sp.EmptySet),
             ('cos(k*x)*exp(-2*k*x)', I.open(0, oo), I(0, oo)),
             ('1/(k*x^k)', U(I(-oo, -1), I.open(1, oo)), U(I.open(-oo, -1), I.open(1, oo))),
             ('k/(x+1)^k', U(I.open(-oo, -2), I.open(0, oo)), U(I(-oo, -2), I.open(0, oo))),
             ('factorial(k)/(x-1)^k', sp.EmptySet, I.open(0, 2)),
             ('x^k+1/(3^k*x^k)', U(I.open(-1, -sp.Rational(1, 3)), I.open(sp.Rational(1, 3), 1)), I.open(-1, 1)),
             ('2^(k^2)*x^(k^2)', I.open(-sp.Rational(1, 2), sp.Rational(1, 2)), I(-sp.Rational(1, 2), sp.Rational(1, 2))))
    for t, want, wrong in cases:
        p = read('converges(%s, k, 1, oo, x)' % t)
        got = find(p)
        assert got == want, (t, got)
        assert steps(p, Answer(want, 'closed')), t
        C = T.checker(p)
        assert C.check(Answer(want, 'closed')).level == 'yes', t
        assert C.check(Answer(wrong, 'closed')).level == 'wrong', (t, wrong)
    print(len(cases), 'series in x that are not power series in x - c: each set found, with steps, and a changed set refused')


def test_complex():
    """Series of complex terms: absolutely by the sizes |a_k|, diverging when the sizes do not tend to 0, otherwise by the
    real and imaginary parts; each verdict also the one the sizes of the terms give, and a changed verdict refused."""
    from gr.problem import Problem
    T = TYPES['converges']
    cases = (('k*(2+i)^k/2^k', DIV), ('k*(2*i-1)^k/3^k', ABS), ('i^k/k', COND), ('1/(k*(3+i)^k)', ABS), ('i^k/sqrt(k)', COND),
             ('((k*(2-i)+1)/(k*(3-2*i)-3*i))^k', ABS), ('1/(sqrt(k)+i)', DIV), ('1/((k+i)*sqrt(k))', ABS), ('1/(k+(2*k-1)*i)^2', ABS),
             ('exp(i*k)/k', COND), ('(1+i)^k/k^2', DIV))
    for t, want in cases:
        p = read('converges(%s, k, 1, oo)' % t)
        d = p.data
        v, steps = decide(d['f'], d['k'])
        assert v == want and measure(d['f'], d['k']) == want and steps, (t, v)
        C = T.checker(p)
        assert C.check(Answer(sp.Symbol(want), 'closed')).level == 'yes', t
        for other in {ABS, COND, DIV} - {want}:
            assert C.check(Answer(sp.Symbol(other), 'closed')).level == 'wrong', (t, other)
    print(len(cases), 'complex series: verdicts by the sizes and by the real and imaginary parts, as the numbers say')


def test_powerseries():
    """powerseries(f, x, a): the whole series from known ones, with the x where it equals f; each answer passes the check,
    and the answer with one coefficient changed, or with the set changed, is refused."""
    from gr.types.powerseries import find, steps
    T = TYPES['powerseries']
    I, R, oo = sp.Interval, sp.Rational, sp.oo
    cases = (('exp(3*x)', 0, sp.Reals, I(-1, 1)),
             ('1/(1+x^2)', 0, I.open(-1, 1), I(-1, 1)),
             ('log(1-x)', 0, I.Ropen(-1, 1), I.open(-1, 1)),
             ('x*sin(x)', 0, sp.Reals, I.open(-2, 2)),
             ('atan(2*x)', 0, I(-R(1, 2), R(1, 2)), I.open(-R(1, 2), R(1, 2))),
             ('1/(x+2)', 1, I.open(-2, 4), I(-2, 4)),
             ('sqrt(1+x)', 0, I(-1, 1), I.Lopen(-1, 1)),
             ('cosh(2*x)', 0, sp.Reals, I.open(-3, 3)),
             ('integrate(cos(t^2), t, 0, x)', 0, sp.Reals, I.open(-1, 1)),
             ('log(x)', 2, I.Lopen(0, 4), I.open(0, 4)),
             ('1/((1-x)*(2-x))', 0, I.open(-1, 1), I.open(-2, 2)))
    for t, a, want, other in cases:
        p = read('powerseries(%s, x, %s)' % (t, a))
        got = find(p)
        assert got is not None and got[1] == want, (t, got)
        assert steps(p, Answer(got, 'closed')), t
        C = T.checker(p)
        assert C.check(Answer(got, 'closed')).level == 'yes', (t, C.check(Answer(got, 'closed')).reason)
        assert C.check(Answer(sp.Tuple(got[0], other), 'closed')).level == 'wrong', (t, other)
        x = p.data['x']
        changed = got[0] + (x - p.data['a'])**3 / 7
        assert C.check(Answer(sp.Tuple(changed, want), 'closed')).level == 'wrong', t
    print(len(cases), 'power series: each found with steps and passes the check; a changed coefficient or set is refused')


def test_fourier_nested():
    """Fourier series of functions with a piece that ends inside the interval, written with sign or max of |x|: the
    interval is cut where the inner argument is 0 too. Each passes the check and has steps."""
    from gr.types.fourierseries import find, steps
    T = TYPES['fourierseries']
    for t in ('fourierseries(1/2 - sign(abs(x) - 1)/2, x, -pi, pi)', 'fourierseries(sign(x)*(1 - sign(abs(x) - pi/3))/2, x, -pi, pi)',
              'fourierseries(max(0, 1 - abs(x)), x, -2, 2)'):
        p = read(t)
        v = find(p)
        assert v is not None, t
        assert T.checker(p).check(Answer(v, 'closed')).level == 'yes', t
        assert steps(p, Answer(v, 'closed')), t
    print('3 Fourier series with sign(|x| - c) or max(0, 1 - |x|): each found, checked, with steps')


def test_fourier(n=10, seed=3):
    from gr.types import fourierseries as F
    rng = random.Random(seed)
    P = ['x', 'x^2', 'x^3-x', 'abs(x)', 'sign(x)', 'max(x, 0)', 'exp(x/2)', 'sin(x)', 'cos(2*x)', 'x*sin(x)', 'abs(x-1)', 'cos(x/3)', 'sin(x)^2', 'cosh(x)', 'min(x, x^2)']
    I = [('-pi', 'pi'), ('0', '2*pi'), ('-1', '1'), ('0', '3'), ('-2', '1')]
    said = 0
    for _ in range(n):
        f, (a, b) = '%d*%s + %d*%s' % (rng.choice([1, 2, -3]), rng.choice(P), rng.choice([0, 1, -2]), rng.choice(P)), rng.choice(I)
        p = read('fourierseries(%s, x, %s, %s)' % (f, a, b))
        v = F.find(p)
        assert v is not None, p.text
        C = F.Checker(p)
        g = C.check(Answer(v, 'closed'))
        assert g.level == 'yes' and C.confirm(g).level == 'twice', (p.text, v, g)
        assert F.steps(p, Answer(v, 'closed')), p.text
        m = p.data['n']
        for j, w in enumerate((v[0] + R(1, 1000), v[1] + R(1, 100) / m**2, v[2] * R(101, 100) + (R(1, 100) / m if v[2] == 0 else 0))):
            bad = sp.Tuple(*[w if i == j else q for i, q in enumerate(v)])
            assert C.check(Answer(bad, 'closed')).level == 'wrong', (p.text, j)
            said += 1
    print(n, 'Fourier series pass both checks;', said, 'changed ones are refused')


def test_read():
    assert read('converges(sum(1/k^2, k, 1, oo))').data['x'] is None and read('converges(sum(x^k, k, 0, oo), x)').data['x'] is not None
    assert read('converges(1/k^p, k, 1, oo) for p=2').data['f'] == k**-2
    assert [s.name for s in read('fourierseries(x, x, -L, L)').letters] == ['L'] and read('fourierseries(n*x, x, 0, 1)').data['n'].name == 'k'
    for t, why in (('converges(1/k^2, k, 1, 10)', 'infinity'), ('converges(1/k^p, k, 1, oo)', 'give p a number'), ('converges(1/ln(k), k, 1, oo)', 'no value'), ('converges(1/k^2)', 'please type'),
                   ('fourierseries(x, x, 0, oo)', 'finite'), ('fourierseries(x, x, 1, 0)', 'larger'), ('fourierseries(x, x)', 'please type')):
        try:
            read(t)
        except Bad as e:
            assert why in str(e), (t, e)
            continue
        raise AssertionError(t)
    print('converges and fourierseries are read as they should be')


def test_approx():
    """approx, approxerror, approxwhere: the first terms of a series, with a bound for the error. Each answer is known
    beforehand, has steps and passes the check; one term fewer, a sum changed, a bound below the error, or a wider
    interval, is refused."""
    from gr.types.approx import find, steps
    T = TYPES['approx']
    cases = (('approx(exp(x), x, 0, 1/2, 0.000001)', 8),                       # after 7 terms (1/2)^7/7! = 1.55e-6 is left out
             ('approx(cos(x), x, 0, 1, 0.00001)', 5),                         # 1 - 1/2 + 1/24 - 1/720 + 1/40320, next 1/3628800
             ('approx(atan(x), x, 0, 1/3, 0.0001)', 3),                       # (1/3)^7/7 = 6.5e-5 left out
             ('approx(integrate(exp(-t^2), t, 0, x), x, 0, 1/2, 0.00001)', 4),
             ('approx(integrate(cos(t)/sqrt(t), t, 0, x), x, 0, 1, 0.001)', 3),     # 2 - 1/5 + 1/108, next 1/4680
             ('approx(sqrt(1+x), x, 0, 1/10, 0.00001)', 4))
    for t, N in cases:
        p = read(t)
        got = find(p)
        assert got is not None and got[0] == N, (t, got)
        assert steps(p, Answer(got, 'closed')), t
        C = T.checker(p)
        assert C.check(Answer(got, 'closed')).level == 'yes', (t, C.check(Answer(got, 'closed')).reason)
        assert C.check(Answer(sp.Tuple(got[0], got[1] + R(1, 100), got[2]), 'closed')).level == 'wrong', t
        assert C.check(Answer(sp.Tuple(got[0], got[1], 2 * p.data['eps']), 'closed')).level == 'wrong', t
    p = read('approxerror(log(1+x), x, 0, 1/2, 4)')
    got = find(p)
    assert got == sp.Tuple(R(1, 2) - R(1, 8) + R(1, 24) - R(1, 64), R(1, 160)), got
    C = T.checker(p)
    assert C.check(Answer(got, 'closed')).level == 'yes'
    assert C.check(Answer(sp.Tuple(got[0], R(1, 1000)), 'closed')).level == 'wrong'
    p = read('approxwhere(cos(x), x, 0, 3, 0.001)')                          # x^6/720 <= 1/1000
    got = find(p)
    e = R(18, 25)**R(1, 6)
    assert got == sp.Interval(-e, e), got
    assert steps(p, Answer(got, 'closed'))
    C = T.checker(p)
    assert C.check(Answer(got, 'closed')).level == 'yes'
    assert C.check(Answer(sp.Interval(-1, 1), 'closed')).level == 'wrong'
    for bad in ('approx(exp(x), x, 0, 1, 0)', 'approxerror(exp(x), x, 0, 1, 1/2)', 'approx(exp(x), x, 0, 1)'):
        try:
            read(bad)
        except Bad:
            continue
        raise AssertionError(bad)
    print(len(cases) + 2, 'approximations: each found with steps and passes the check; a changed sum, bound or interval is refused')


def test_series2():
    """powerseries(f, x, a, y, b) and taylor(f, x, a, y, b, n): series in two variables. Each answer is known beforehand,
    has steps and passes the check; the answer with a coefficient changed, or with a wrong region, is refused."""
    from gr.types.series2 import find, steps
    T = TYPES['series2']
    X, Y = sp.Symbol('x', real=True), sp.Symbol('y', real=True)
    n = sp.Symbol('n', integer=True, nonnegative=True)
    cases = (('powerseries(cos(x+2*y), x, 0, y, 0)', sp.true, abs(X + 2 * Y) < 1),
             ('powerseries(1/(1-x-y), x, 0, y, 0)', abs(X + Y) < 1, sp.true),
             ('powerseries(log(1+x+y), x, 0, y, 0)', sp.Interval.Lopen(-1, 1).as_relational(X + Y), sp.Interval.Lopen(-2, 1).as_relational(X + Y)),
             ('powerseries(sinh(x*y), x, 0, y, 0)', sp.true, abs(X) < 2),
             ('powerseries(exp(x-y), x, 1, y, 1)', sp.true, abs(X - Y) < 1),
             ('powerseries(1/(3-x+y), x, 1, y, 0)', abs(X - Y - 1) < 2, abs(X - Y - 1) < 1))
    for t, want, other in cases:
        p = read(t)
        got = find(p)
        assert got is not None and got[1] == want, (t, got)
        assert steps(p, Answer(got, 'closed')), t
        C = T.checker(p)
        assert C.check(Answer(got, 'closed')).level == 'yes', (t, C.check(Answer(got, 'closed')).reason)
        assert C.check(Answer(sp.Tuple(got[0], other), 'closed')).level == 'wrong', (t, other)
        changed = got[0] + (X - p.data['a'])**2 * (Y - p.data['b']) / 7
        assert C.check(Answer(sp.Tuple(changed, want), 'closed')).level == 'wrong', t
    for t, want in (('taylor(sin(x)*exp(y), x, 0, y, 0, 3)', X + X * Y + X * Y**2 / 2 - X**3 / 6),
                    ('taylor(sqrt(1+x+2*y), x, 0, y, 0, 2)', 1 + X / 2 + Y - (X + 2 * Y)**2 / 8)):
        p = read(t)
        got = find(p)
        assert got is not None and sp.expand(got - want) == 0, (t, got)
        assert steps(p, Answer(got, 'closed')), t
        C = T.checker(p)
        assert C.check(Answer(got, 'closed')).level == 'yes', t
        assert C.check(Answer(got + X * Y / 5, 'closed')).level == 'wrong', t
        assert C.check(Answer(got + X**4, 'closed')).level == 'wrong', t
    assert read('powerseries(log(x), x, 1)').type == 'powerseries' and read('taylor(sin(x), x, 0, 5)').type == 'taylor'
    print(len(cases) + 2, 'series in two variables: each found with steps and passes the check; a changed coefficient or region is refused')


def test_fouriervalue():
    """fouriervalue(f, x, a, b, p): the sum of the Fourier series at a point, the mean of the limits from the two sides
    (at an end, from the other end too). Each answer is known beforehand, has steps and passes the check; a changed
    value is refused."""
    from gr.types.fouriervalue import find, steps
    T = TYPES['fouriervalue']
    cases = (('fouriervalue(x, x, 0, 2*pi, 0)', sp.pi), ('fouriervalue(x^3, x, -1, 1, 1)', 0), ('fouriervalue(exp(x), x, 0, 1, 0)', (1 + sp.E) / 2),
             ('fouriervalue(abs(x), x, -1, 1, 3/2)', R(1, 2)), ('fouriervalue(sign(x - 1), x, -2, 2, 5)', 0), ('fouriervalue(x^2 + x, x, -pi, pi, 1)', 2),
             ('fouriervalue(c*sign(x), x, -pi, pi, pi)', 0))
    for t, want in cases:
        p = read(t)
        got = find(p)
        assert got is not None and sp.simplify(got - want) == 0, (t, got)
        assert steps(p, Answer(got, 'closed')), t
        C = T.checker(p)
        assert C.check(Answer(got, 'closed')).level == 'yes', (t, C.check(Answer(got, 'closed')).reason)
        assert C.check(Answer(got + R(1, 3), 'closed')).level == 'wrong', t
    print(len(cases), 'sums of Fourier series at a point: each found with steps and passes the check; a changed value is refused')


if __name__ == '__main__':
    for t in (test_read, test_tests, test_products, test_intervals, test_first_terms, test_series_in_x, test_complex, test_powerseries, test_approx, test_series2, test_fourier_nested, test_fouriervalue, test_fourier):
        t()

"""Exact values from the Beta function and from sums taken to N, and the numbers for sums whose terms fall off slowly."""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mpmath as mp
import sympy as sp
from gr import series
from gr.closed import NotThisKind, integral_value, sum_value
from gr.problem import Answer
from gr.reader import read
from gr.solve import TYPES
from gr.worked import worked

Z3, PI, G, LN2 = sp.zeta(3), sp.pi, sp.EulerGamma, sp.log(2)
VALUES = [
    ('int(ln(sin(x))*ln(cos(x)), x, 0, pi/2)', PI * LN2**2 / 2 - PI**3 / 48),
    ('int(ln(sin(x))^2, x, 0, pi/2)', PI * LN2**2 / 2 + PI**3 / 24),
    ('int(ln(sin(x))^2*ln(cos(x)), x, 0, pi/2)', PI * Z3 / 8 - PI * LN2**3 / 2),
    ('int(ln(sin(x))*ln(cos(x))*tan(x), x, 0, pi/2)', Z3 / 8),
    ('int(ln(x)*ln(1-x)/x, x, 0, 1)', Z3),
    ('int(ln(x)/sqrt(x*(1-x)), x, 0, 1)', -2 * PI * LN2),
    ('sum(log(1+1/k)-1/(k+1), k, 1, oo)', 1 - G),
    ('sum(log(1+1/k^2), k, 1, oo)', sp.log(sp.sinh(PI) / PI)),
    ('sum(log(1-1/k^2), k, 2, oo)', -LN2),
    ('sum(log((2*k+1)/(2*k-1))-1/k, k, 1, oo)', LN2 - G),
    ('sum(1/k-log(1+1/k)+1/k^2, k, 1, oo)', G + PI**2 / 6),
    ('sum(H(k)/k^2, k, 1, oo)', 2 * Z3), ('sum(H_k/k^3, k, 1, oo)', PI**4 / 72), ('sum(H(k)/(k+1)^2, k, 1, oo)', Z3),
    ('sum(harmonic(k)/(k*(k+1)), k, 1, oo)', PI**2 / 6), ('sum(H(k)/(k*(k+2)), k, 1, oo)', sp.Rational(1, 2) + PI**2 / 12),
    ('sum(H(k)/2^k, k, 1, oo)', 2 * LN2), ('sum(H(k)/(k*2^k), k, 1, oo)', PI**2 / 12), ('sum((-1)^(k+1)*H(k)/k, k, 1, oo)', PI**2 / 12 - LN2**2 / 2),
    ('sum((-1)^(k+1)*H(k)/k^2, k, 1, oo)', 5 * Z3 / 8), ('sum(H(k)^2/k^2, k, 1, oo)', 17 * PI**4 / 360), ('sum(harmonic(k,2)/k^2, k, 1, oo)', 7 * PI**4 / 360),
]
DIVERGENT = ['sum(H(k)/k, k, 1, oo)', 'sum(H(k)/(k+1), k, 1, oo)', 'sum(H(k)*2^k, k, 1, oo)', 'sum(log(1+1/k), k, 1, oo)', 'sum(log(1+1/k)+1/k, k, 1, oo)', 'sum(log(2+1/k)-1/k, k, 1, oo)', 'int(ln(x)/(x*(1-x)), x, 0, 1)', 'int(ln(sin(x))/sin(x), x, 0, pi/2)']


def test():
    for text, want in VALUES:
        p = read(text)
        _, v = (integral_value if p.type == 'integral' else sum_value)(p)
        assert abs(sp.N(v - want, 30)) < 1e-25, (text, v)
        c = TYPES[p.type].checker(p)
        c.prepare()
        assert c.check(Answer(v, 'closed')).level == 'yes', text
        for bad in (v + sp.Rational(1, 10**6), 2 * v, -v):
            assert c.check(Answer(bad, 'closed')).level == 'wrong', (text, bad)
        assert worked(p, Answer(v, 'closed')), text
    print(len(VALUES), 'integrals and sums by the Beta function and by sums to N, all with steps')


def test_waves():
    """cos(kx)/k^2 and its relatives: the value, the steps, the range, and wrong ones refused."""
    T = ['sum(cos(k*x)/k^2, k, 1, oo) for 0<x<2*pi', 'sum(sin(k*x)/k, k, 1, oo) for 0<x<2*pi', 'sum(sin(k*x)/k^3, k, 1, oo) for 0<x<2*pi', 'sum(cos(k*x)/k^4, k, 1, oo) for 0<x<2*pi',
         'sum((-1)^k*cos(k*x)/k^2, k, 1, oo) for 0<x<pi', 'sum((-1)^(k+1)*sin(k*x)/k, k, 1, oo) for 0<x<pi', 'sum(3*cos(2*k*x)/k^2, k, 1, oo) for 0<x<pi']
    for text in T:
        p = read(text)
        steps, v, _ = sum_value(p)
        c = TYPES[p.type].checker(p)
        c.prepare()
        assert steps and c.check(Answer(v, 'closed')).level == 'yes', (text, v)
        for bad in (v + sp.Rational(1, 10**5), v * sp.Rational(1001, 1000), v.subs(p.letters[0], p.letters[0] + sp.Rational(1, 100))):
            assert c.check(Answer(bad, 'closed')).level == 'wrong', (text, bad)
    for text in ('sum(sin(k*x)/k^2, k, 1, oo)', 'sum(cos(k*x)/k, k, 1, oo)', 'sum(cos(k*x)/k^2, k, 2, oo)', 'sum(cos(k^2*x)/k^2, k, 1, oo)'):
        try:
            sum_value(read(text))
        except NotThisKind:
            continue
        raise AssertionError(text)
    print(len(T), 'sums of waves by Bernoulli\'s polynomials')


def test_routes():
    """Values the routes of the worked steps reach, proposed by the solver's own engine without a table: Frullani's
    integral for any G with limits at 0 and oo, symmetry after x = tan t, residues with a case for each side of a pole,
    and a Mellin transform by series. A G without a limit at oo, as cos, is declined."""
    from gr.worked_definite import route_values
    from gr.worked_more import frullani_general
    from gr.fns import to_sympy
    for text, want in (('int((arctan(p*x)-arctan(q*x))/x, x, 0, oo) for p>0, q>0', 'pi*log(p/q)/2'),
                       ('int((tanh(3*x)-tanh(x))/x, x, 0, oo)', 'log(3)'),
                       ('int(ln(1+x)/(1+x^2), x, 0, 1)', 'pi*log(2)/8'),
                       ('int(x*sin(x)/(1+cos(x)^2), x, 0, pi)', 'pi**2/4'),
                       ('int(1/(1 - 2*a*cos(x) + a^2), x, 0, 2*pi) for a>0', None),
                       ('mellin(1/(exp(2*x)-1), x, s) for s>1', 'gamma(s)*zeta(s)/2**s'),
                       ('int(x^2/sinh(x)^2, x, 0, oo)', 'pi**2/6'),
                       ('int(x^3/sinh(2*x)^2, x, 0, oo)', '3*zeta(3)/32'),
                       ('int(cos(a*x)/cosh(x), x, -oo, oo)', 'pi/cosh(pi*a/2)'),
                       ('fourier(1/cosh(x), x, k)', 'sqrt(2)*sqrt(pi)/(2*cosh(pi*k/2))')):
        p = read(text)
        got = list(route_values(p))
        if want is None:                                 # 2 pi/(1 - a^2) for a < 1, 2 pi/(a^2 - 1) for a > 1
            a = p.letters[0]
            assert {(sp.simplify(v * (1 - a**2) / (2 * sp.pi)), tuple(cs)) for v, cs in got[:2]} == {(1, (a < 1,)), (-1, (a > 1,))}, (text, got)
            continue
        w = sp.sympify(want, locals={s.name: s for s in p.letters})
        assert any(sp.simplify(v - w) == 0 and not cs for v, cs in got), (text, got)
    p = read('int((cos(a*x)-cos(b*x))/x, x, 0, oo) for a>0, b>0')
    d = p.data
    assert frullani_general(to_sympy(d['f']), d['x'], d['a'], d['b']) is None
    p = read('int(x/sinh(x)^2, x, 0, oo)')                 # diverges at 0
    assert not list(route_values(p))
    from gr.closed import sum_value
    for text, want in (('sum((-1)^(k+1)/k^s, k, 1, oo) for s>0', '(1-2**(1-s))*zeta(s)'), ('sum(3*(-1)^(k-1)*k^(-s), k, 2, oo) for s>0', '3*(1-2**(1-s))*zeta(s)-3')):
        p = read(text)
        _, v, cs = sum_value(p)
        s = p.letters[0]
        assert sp.simplify(v - sp.sympify(want, locals={'s': s})) == 0 and cs == [sp.Ne(s, 1)], (text, v, cs)
    print('values of 10 integrals and transforms by the routes of the worked steps, and the alternating zeta series')


def test_powers():
    """P(k) r^k for a polynomial P, from any start: the value, its range |r| < 1, the steps, wrong ones refused, and
    the ones that diverge declined. Also: a problem keeps its conditions on the way to the engines' processes."""
    import pickle
    T = ['sum((k+1)*x^k, k, 0, oo) for 0<x<1', 'sum(k*x^k, k, 1, oo) for 0<x<1', 'sum(k^2/2^k, k, 1, oo)', 'sum(k^5/3^k, k, 0, oo)',
         'sum((-1)^k*(k^2+1)/4^k, k, 0, oo)', 'sum((k+2)*(k+1)*x^k/2, k, 0, oo) for -1<x<1', 'sum(k*x^(2*k), k, 3, oo) for 0<x<1',
         'sum(7*k^3*exp(-k), k, 2, oo)', 'sum((k-1)*(-x)^k, k, 0, oo) for 0<x<1']
    for text in T:
        p = read(text)
        steps, v, cs = sum_value(p)
        c = TYPES[p.type].checker(p)
        c.prepare()
        assert steps and c.check(Answer(v, 'closed', cs)).level == 'yes', (text, v)
        for bad in (v * sp.Rational(1001, 1000), v + sp.Rational(1, 10**5)):
            assert c.check(Answer(bad, 'closed', cs)).level == 'wrong', (text, bad)
        assert worked(p, Answer(v, 'closed', cs)), text
    x = sp.Symbol('x', positive=True)
    assert sum_value(read('sum((k+1)*x^k, k, 0, oo)'))[2] == [x < 1], 'the range, when the problem does not give one'
    for text in ('sum(k*2^k, k, 0, oo)', 'sum(k, k, 1, oo)', 'sum(k*(-1)^k, k, 0, oo)', 'sum(k^13*x^k, k, 0, oo) for 0<x<1'):
        try:
            sum_value(read(text))
        except NotThisKind:
            continue
        raise AssertionError(text)
    p = read('sum((k+1)*x^k, k, 0, oo) for 0<x<1')
    assert pickle.loads(pickle.dumps(p)).conditions == p.conditions, 'unpickled, 0 < x for a positive x must not become True'
    print(len(T), 'sums of a polynomial times a power, from the geometric series')


def test_finite():
    n = 12
    T = [('sum(H(k), k, 1, n)', lambda k, H: H), ('sum(k^2*H(k), k, 1, n)', lambda k, H: k * k * H), ('sum((2*k+1)*H(k)+k, k, 0, n)', lambda k, H: (2 * k + 1) * H + k),
         ('sum(H(k)/k, k, 1, n)', lambda k, H: H / k), ('sum(1/(k+2), k, 1, n)', lambda k, H: sp.Rational(1, k + 2)),
         ('sum(k/(k+1), k, 1, n)', lambda k, H: sp.Rational(k, k + 1)), ('sum(1/(k^2*(k+1)), k, 1, n)', lambda k, H: sp.Rational(1, k**2 * (k + 1)))]
    for text, g in T:
        p = read(text)
        v = sum_value(p)[1]
        assert sp.simplify(v.subs(p.letters[0], n) - sum(g(k, sp.harmonic(k)) for k in range(1, n + 1))) == 0, (text, v)
        assert worked(p, Answer(v, 'closed')), text
    assert 'harmonic' not in sp.latex(sp.harmonic(sp.Symbol('n')))
    print(len(T), 'finite sums with harmonic numbers')


def test_declined():
    for text in DIVERGENT:
        p = read(text)
        try:
            v = (integral_value if p.type == 'integral' else sum_value)(p)[1]
        except NotThisKind:
            continue
        raise AssertionError((text, v))
    print(len(DIVERGENT), 'that diverge are declined')


def test_slow_sums():
    """Terms like k^(-3/2): accurate, confirmed by a second method, and quick."""
    k = sp.Symbol('k', integer=True)
    q = sp.Rational
    with mp.workdps(30):
        T = [(sp.binomial(2 * k, k) / 4**k / (2 * k - 1), 1, mp.mpf(1)), (k**-q(3, 2), 1, mp.zeta(mp.mpf(3) / 2)),
             (sp.binomial(2 * k, k)**2 / 16**k / (2 * k - 1), 0, -2 / mp.pi), (sp.binomial(3 * k, k) * q(4, 27)**k / (k + 1), 0, mp.mpf(15) / 8),
             (sp.log(k) / k**2, 1, -mp.zeta(2, 1, 1)), (1 / (k**2 + 400), 0, (1 + 20 * mp.pi / mp.tanh(20 * mp.pi)) / 800)]
        for f, a, want in T:
            t0 = time.time()
            y, e = series.total(f, k, a, sp.oo)
            z = series.again(f, k, a, sp.oo)
            assert abs(y - want) < mp.mpf(10)**-20 * abs(want) and abs(z - want) < mp.mpf(10)**-15 * abs(want), (f, y, z)
            assert time.time() - t0 < 6, f
        g = series._terms(sp.log(k) / k**q(3, 2), k, {})     # logarithms in the terms: the quick method must say no
        assert series.levin_u(g, 2) is None
        H = sp.harmonic(k)
        for f, a, want in [(H / k**2, 1, 2 * mp.zeta(3)), (H**2 / k**2, 1, 17 * mp.pi**4 / 360), (sp.log(k) / k**q(3, 2), 1, -mp.zeta(mp.mpf(3) / 2, 1, 1)),
                           (sp.log(k)**2 / k**2, 1, mp.zeta(2, 1, 2)), (sp.log(k) / k**q(5, 4), 1, -mp.zeta(mp.mpf(5) / 4, 1, 1))]:
            t0 = time.time()
            assert abs(series.total(f, k, a, sp.oo)[0] - want) < mp.mpf(10)**-14 * abs(want) and time.time() - t0 < 6, f
            assert abs(series.tail(series._terms(f, k, {}), a) - want) < mp.mpf(10)**-20 * abs(want), f
    print(len(T), 'slowly converging sums added up twice')


if __name__ == '__main__':
    test()
    test_finite()
    test_waves()
    test_declined()
    test_slow_sums()

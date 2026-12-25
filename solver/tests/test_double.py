"""Double and triple integrals: how they are read, the two numerical methods against exact values, the regions, and wrong answers."""
import random
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402
from gr import nested, quad  # noqa: E402
from gr.latex import Bad  # noqa: E402
from gr.problem import Answer  # noqa: E402
from gr.reader import read  # noqa: E402
from gr.types.multiple import Checker  # noqa: E402

SAME = ['int(int(x*y, y, 0, x), x, 0, 1)', 'int(x*y, (y,0,x), (x,0,1))', 'int(x*y, y=0..x, x=0..1)', 'int(x*y, y, 0, x, x, 0, 1)', 'int_0^1 int_0^x x*y dy dx',
        '∫_0^1 ∫_0^x x*y dy dx', r'\int_0^1\int_0^x xy\,dy\,dx', r'\int_{0}^{1}\left(\int_{0}^{x} xy\,\mathrm{d}y\right)\mathrm{d}x', 'integrate(x*y, (y, 0, x), (x, 0, 1))']
REFUSED = [('int(int(x*y,y),x)', 'both limits'), ('int(int(x*y,y,0,x),x)', 'both limits'), ('int(int(x*y, x, 0, y), x, 0, 1)', 'of its own'),
           ('int(int(x*y, x, 0, 1), y, 0, x)', 'wrong order'), (r'\iint xy\,dx\,dy', 'limits of each'), ('int(int(x*y,y,0,x),x,0,1) for x>0', 'given by the limits')]
DIVERGE = ['int(int(1/(x+y)^2, y, 0, 1), x, 0, 1)', 'int(int(1/(x*y), y, 0, 1), x, 0, 1)', 'int(int(1/(x^2+y^2), y, 0, 1), x, 0, 1)', 'int(int(1/(x+y), y, 0, oo), x, 0, 1)',
           'int(int(1/(1+x^2+y^2), y, -oo, oo), x, -oo, oo)', 'int(int(1/(x-y)^2, y, 0, 1), x, 0, 1)', 'int(int(int(1/(x+y+z)^3, z, 0, 1), y, 0, 1), x, 0, 1)']
CONVERGE = [('int(int(1/(x+y), y, 0, 1), x, 0, 1)', '2*log(2)'), ('int(int(1/(1+x^2+y^2)^2, y, -oo, oo), x, -oo, oo)', 'pi'), ('int(int(1/(x^2+y^2)^(1/2), y, 0, 1), x, 0, 1)', '2*log(1+sqrt(2))'),
            ('int(int(abs(x-y)^(-1/2), y, 0, 1), x, 0, 1)', '8/3'), ('int(int((x-y)/(x+y)^3, y, 0, 1), x, 0, 1)', '1/2'), ('int(int((x-y)/(x+y)^3, x, 0, 1), y, 0, 1)', '-1/2'),
            ('int(int(sign(x-y)*x, y, 0, 1), x, 0, 1)', '1/6'), ('int(int(max(x, y)^2, y, 0, 1), x, 0, 1)', '1/2'), ('int(int(abs(x+y-1/2), y, 0, 1), x, 0, 1)', '13/24'),
            ('int(int(abs(sin(x+y)), y, 0, pi), x, 0, pi)', '2*pi'), ('int(int(int(1, z, 0, sqrt(1-x^2-y^2)), y, 0, sqrt(1-x^2)), x, 0, 1)', 'pi/6')]


def test_read():
    want = read(SAME[0])
    for t in SAME:
        p = read(t)
        assert p.type == 'multiple' and p.latex() == want.latex(), (t, p.latex())
    for t, say in REFUSED:
        try:
            read(t)
        except Bad as e:
            assert say in str(e), (t, e)
        else:
            raise AssertionError(t)
    assert read('int_0^1 x dx').latex() == read('int(x, x, 0, 1)').latex()
    for t in ('int(x^2, x, 0, 1)', 'int(x^2, (x, 0, 1))', 'int(x^2, x)', r'\int_0^1 x\,dx'):
        assert read(t).type in ('integral', 'indefinite'), t
    print('double: read in %d ways' % len(SAME))


def test_numbers(n=40):
    """Random integrands over random regions, with exact values from SymPy's polynomials: both methods, to 10 and 7 digits."""
    warnings.filterwarnings('ignore')
    rng = random.Random(20)
    x, y, z = sp.symbols('x y z', real=True)
    Q = lambda a, b: sp.Rational(rng.randint(a, b), rng.choice((1, 2, 3)))
    for k in range(n):
        xs = (x, y, z)[:3 if k % 5 == 4 else 2]
        f = sum(Q(-4, 4) * sp.prod(v**rng.randint(0, 3) for v in xs) for _ in range(3)) + sp.Rational(1, 7) * x
        L = []
        for j, v in enumerate(xs):
            a = Q(-3, 2) + (Q(-2, 2) * xs[j - 1]**rng.randint(1, 2) if j else 0)
            L.append((v, a, a + Q(1, 4) + (xs[j - 1]**2 * Q(0, 2) if j else 0)))
            if k % 4 == 3 and j:                              # limits the wrong way round, or crossing inside
                L[-1] = (v, L[-1][2], L[-1][1]) if k % 8 == 3 else (v, a, sp.Rational(1, 3))
        e = f
        for v, a, b in L[::-1]:
            F = sp.integrate(sp.expand(e), v)
            e = sp.expand(F.subs(v, b) - F.subs(v, a))
        want = mp.mpf(int(e.p)) / int(e.q)
        r, err, size = nested.first(f, L, {})
        assert abs(r - want) <= 1e-10 * max(abs(want), size), (f, L, r, want)
        for turned in (True, False):
            r, err = nested.second(f, L, {}, turned)
            assert abs(r - want) <= 1e-7 * max(abs(want), size), (f, L, r, want, turned)
    print('double: %d random integrals calculated both ways' % n)


def test_hard():
    """Corners, kinks and infinite ranges; and the integrals that have no value."""
    warnings.filterwarnings('ignore')
    for t, want in CONVERGE:
        p = read(t)
        w = mp.mpf(str(sp.N(sp.sympify(want), 25)))
        r, e, _ = nested.first(p.data['f'], p.data['lims'], {})
        assert abs(r - w) < 1e-9 * max(1, abs(w)), (t, r, w)
        try:
            r, e = nested.second(p.data['f'], p.data['lims'], {}, False)
        except quad.Unsure:
            continue
        assert abs(r - w) < max(1e-7, 3 * e), (t, r, w, e)
    for t in DIVERGE:
        p = read(t)
        try:
            r = nested.first(p.data['f'], p.data['lims'], {})
        except quad.Diverges:
            continue
        except quad.Unsure as e:
            raise AssertionError((t, str(e)))
        raise AssertionError((t, r))
    # the errors of a symmetric grid cancel here; the value is 1/2 one way round and -1/2 the other
    p = read('int(int((x-y)/(x+y)^3, y, 0, 1), x, 0, 1)')
    assert abs(nested.second(p.data['f'], p.data['lims'], {})[0] + .5) < 1e-6 and Checker(p).check(Answer(sp.Integer(0), 'x')).level == 'wrong'
    print('double: %d hard ones, %d without a value' % (len(CONVERGE), len(DIVERGE)))


def test_regions():
    """The order turned round: the same number for integrands that have no symmetry."""
    warnings.filterwarnings('ignore')
    from gr.regions import NoRoute, Work, other_way
    for t in ('int(int(F, y, x^2, x), x, 0, 1)', 'int(int(F, y, 0, sin(x)), x, 0, pi)', 'int(int(F, y, -sqrt(4-x^2), sqrt(4-x^2)), x, -2, 2)',
              'int(int(F, y, x, 2*x), x, 1, 2)', 'int(int(F, y, 0, exp(x)), x, 0, 1)', 'int(int(F, y, ln(x), 1), x, 1, e)', 'int(int(F, y, 0, 3-x), x, 0, 3)', 'int(int(F, y, x^2-1, 3), x, -2, 2)'):
        p = read(t.replace('F', 'exp(x/3)*cos(y)+x*y^2+y'))
        f, L = p.data['f'], p.data['lims']
        r = nested.first(f, L, {})[0]
        s = sum(nested.first(f, M, {})[0] for M in other_way(Work(p, 20), L))
        assert abs(r - s) < 1e-8 * max(1, abs(r)), (t, r, s, other_way(Work(p, 20), L))
    p = read('int(int(x*y, y, x^3-3*x, 4), x, -2, 2)')           # the cubic has no real formula for x
    try:
        other_way(Work(p, 20), p.data['lims'])
    except NoRoute:
        pass
    else:
        raise AssertionError('a region turned round without its boundary')
    print('double: 8 regions turned round')


def test_wrong():
    """Damaged answers are refused, true ones accepted."""
    warnings.filterwarnings('ignore')
    n = 0
    for t, right in (('int(int(x^2*y, y, 0, b), x, 0, a)', 'a**3*b**2/6'), ('int(int(exp(-a*x-b*y), y, 0, oo), x, 0, oo)', '1/(a*b)'), ('int(int(abs(x-y), y, 0, a), x, 0, a)', 'a**3/3'),
                     ('int(int(sin(x-y), y, 0, 1), x, 0, 1)', '0'), ('int(int(exp(y^2), y, x, 1), x, 0, 1)', '(E-1)/2'), ('int(int(x^m*y^n, y, 0, 1), x, 0, 1)', '1/((m+1)*(n+1))')):
        p = read(t)
        e = sp.sympify(right, locals={s.name: s for s in p.letters})
        c = Checker(p)
        assert c.check(Answer(e, 'x')).level == 'yes', t
        bad = [e + sp.Rational(1, 10**6), -e, e * (1 + sp.Rational(1, 10**7)), 2 * e, e + sp.Rational(1, 100)] if e != 0 else [sp.Rational(1, 10**9), sp.Integer(1)]
        for s in p.letters:
            bad += [e.subs(s, s + 1), e * s, e / s, e.subs(s, sp.Min(s, sp.Rational(6, 5))), e.subs(s, sp.Max(s, sp.Rational(2, 5)))]
        for w in bad:
            if sp.simplify(w - e) != 0:
                n += 1
                assert c.check(Answer(w, 'x')).level == 'wrong', (t, w)
    print('double: %d wrong answers refused' % n)


if __name__ == '__main__':
    for h in (test_read, test_numbers, test_hard, test_regions, test_wrong):
        h()

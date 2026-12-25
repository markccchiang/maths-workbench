"""The check meets every part of the range the conditions allow: both signs where a letter may be negative, and the far part of
a bounded range. Near misses (right on part of the range only) from the dev half of tests/outside-check.txt and new ones."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp  # noqa: E402
from gr.problem import TYPES, Answer  # noqa: E402
from gr.reader import read  # noqa: E402


def verdict(text, answer, conditions=()):
    p = read(text)
    syms = {s.name: s for s in p.letters}
    for v in p.data.values():
        if isinstance(v, sp.Basic):
            syms.update({s.name: s for s in v.free_symbols})
    e = sp.sympify(answer, locals=dict(syms, Heaviside=sp.Heaviside))
    c = TYPES[p.type].checker(p)
    v = c.check(Answer(e, 'test', [sp.sympify(q, locals=syms) for q in conditions]))
    return v.level


MISSES = [('int(exp(-abs(x-a)), x, 0, oo) for a real', '2 - exp(-a)'),                       # right for a >= 0 only
          ('int(1/(x^2+a), x, 2, 3) for a>-4', '(atan(3/sqrt(Abs(a))) - atan(2/sqrt(Abs(a))))/sqrt(Abs(a))'),
          ('sum(cos(k*a)/k^2, k, 1, oo) for 0<a<4*pi', 'pi**2/6 - pi*a/2 + a**2/4'),        # right for a <= 2 pi only
          ('sum(cos(k*a)/k, k, 1, oo) for 0<a<4*pi', '-log(2*sin(a/2))'),
          ('limit(atan(a*x), x, oo) for a real', 'pi/2'),
          ('int(min(x, a), x, 0, 1) for 0<a<3', 'a - a**2/2'),                              # right for a <= 1 only
          ('int(1/(a+cos(x)), x, 0, pi) for abs(a)>1', 'pi/sqrt(a**2 - 1)')]                # right for a > 1 only
RIGHT = [('int(exp(-abs(x-a)), x, 0, oo) for a real', 'Piecewise((exp(a), a < 0), (2 - exp(-a), True))', ()),
         ('sum(cos(k*a)/k, k, 1, oo) for 0<a<4*pi', '-log(2*Abs(sin(a/2)))', ()),
         ('limit(atan(a*x), x, oo) for a real', 'pi/2', ('a > 0',)),
         ('int(min(x, a), x, 0, 1) for 0<a<3', 'Piecewise((a - a**2/2, a <= 1), (1/2, True))', ()),
         ('int(1/(a+cos(x)), x, 0, pi) for abs(a)>1', 'pi*sign(a)/sqrt(a**2 - 1)', ())]


def test():
    for text, miss in MISSES:
        assert verdict(text, miss) not in ('yes', 'twice'), (text, miss)
    for text, right, conds in RIGHT:
        assert verdict(text, right, conds) in ('yes', 'twice'), (text, right)
    print('ranges: %d near misses refused, %d right answers accepted' % (len(MISSES), len(RIGHT)))


def test_reading():
    """A condition that is the same for a and -a lets a be negative: |a| > 1 is not a > 1."""
    for t in ('int(1/(a+cos(x)), x, 0, pi) for abs(a)>1', 'int(1/(a+cos(x)), x, 0, pi) for a^2>1', 'int(exp(a*x^2)*x, x, 0, 1) for abs(a)<1'):
        p = read(t)
        a = [s for s in p.letters if s.name == 'a'][0]
        assert a.is_positive is None and not p.assumed, (t, p.conditions, p.assumed)
        assert any(c.has(sp.Abs) or c.has(sp.Pow) for c in p.conditions), (t, p.conditions)
    from gr.scope import plainer
    b = sp.Symbol('a', real=True)
    assert plainer(sp.Eq(sp.Abs(sp.arg(b)), 0)) == sp.Gt(b, 0) and plainer(sp.Eq(sp.arg(b), 0)) == sp.Gt(b, 0)      # as engines write a > 0
    print('ranges: conditions on |a| or a^2 allow a negative a')


def test_jumps():
    """A jump that comes up to 0 from one side is no root: floor(x) - 2x + 3 tends to 0 just left of 2 but is 1 there.
    Points where the graph touches 0 are still found."""
    from gr.roots import scan
    x = sp.Symbol('x', real=True)
    for f, want in ((sp.floor(x) - 2 * x + 3, [2.5, 3]), ((x - 1)**2 * (x + 3), [-3, 1]), (sp.Abs(x - 2), [2]), (sp.ceiling(x) - 2 * x, [0, 0.5])):
        got = [float(r) for r, _ in scan(f, x)]
        assert len(got) == len(want) and all(abs(u - v) < 1e-9 for u, v in zip(got, want)), (f, got)
    assert verdict('solve(floor(x)=2*x-3, x)', 'FiniteSet(Rational(5, 2), 3)') in ('yes', 'twice')
    assert verdict('solve(floor(x)=2*x-3, x)', 'FiniteSet(3)') not in ('yes', 'twice')
    print('ranges: a jump up to 0 is not taken for a root')



JOINED = [('limit(atan(a*x), x, oo) for a real', 'pi*sign(a)/2'),
          ('int(1/(1 - 2*a*cos(x) + a^2), x, 0, 2*pi) for a>0', '2*pi/Abs(a**2 - 1)'),
          ('int(exp(-abs(x-a)), x, 0, oo) for a real', 'Piecewise((exp(a), a < 0), (2 - exp(-a), True))'),
          ('int(exp(-abs(x-a)), x, 0, oo) for a>0', '2 - exp(-a)'),           # |x - a| split at x = a
          ('sum(cos(k*a)/k^2, k, 1, oo) for 0<a<4*pi', 'Piecewise((pi**2/6 - pi*a/2 + a**2/4, a <= 2*pi), (pi**2/6 - pi*(a - 2*pi)/2 + (a - 2*pi)**2/4, True))'),
          ('sum((-1)^k*cos(k*a)/k^2, k, 1, oo) for 0<a<3*pi', 'Piecewise((a**2/4 - pi**2/12, a <= pi), ((a - 2*pi)**2/4 - pi**2/12, True))'),
          ('sum(cos(k*a)/k^2, k, 1, oo) for a real', 'pi**2/6 - pi*(a - 2*pi*floor(a/(2*pi)))/2 + (a - 2*pi*floor(a/(2*pi)))**2/4')]     # carried over by period


def test_joined():
    """An answer that holds on part of the range only is joined with the answer for the rest: pi sign(a)/2, not pi/2 for a > 0."""
    from gr.solve import solve
    for text, want in JOINED:
        p = read(text)
        r = solve(p, 30, patience=2)
        from gr.present import tidy
        a = r['answer'] and tidy(r['answer'], r['checker'])                     # as the server shows it
        assert r['verdict'] is not None and r['verdict'].level in ('yes', 'twice'), (text, a and a.value)
        syms = {s.name: s for s in p.letters}
        w = sp.sympify(want, locals=syms)
        assert not [c for c in a.conditions if c not in p.conditions + p.assumed and not isinstance(c, sp.Ne)], (text, a.value, a.conditions)
        s0 = p.letters[0]
        for z in ('-17.3', '-2.2', '0.4', '1.9', '3.6', '5.1', '7.7', '9.9', '12.1', '23.5'):
            v = {s0: sp.Rational(z)}
            if all(bool(c.subs(v)) for c in p.conditions + p.assumed):
                assert abs(complex(sp.N((a.value - w).subs(v), 20))) < 1e-15, (text, a.value, z)
    print('ranges: %d answers joined with the answer for the rest of the range' % len(JOINED))


def test_pieces_indefinite():
    """Antiderivatives of |u|, sign u, max and min: one on each piece, continuous across the cuts."""
    from gr.closed import pieces_indefinite
    x = sp.Symbol('x', real=True)
    for f, want in ((sp.sign(x) * sp.exp(-sp.Abs(x)), -sp.exp(-sp.Abs(x))), (sp.Abs(x), x**2 * sp.sign(x) / 2),
                    (sp.Max(1, x**2), sp.Piecewise((x**3 / 3 - sp.Rational(2, 3), x < -1), (x, x <= 1), (x**3 / 3 + sp.Rational(2, 3), True)))):
        assert pieces_indefinite(f, x) == want, (f, pieces_indefinite(f, x))
    for f in (sp.Abs(x**2 - 1), sp.Min(x, 2 - x), sp.Abs(x - 2) * sp.exp(-sp.Abs(x)), sp.Max(sp.sin(x), x / 2)):
        try:
            G = pieces_indefinite(f, x)
        except Exception:
            continue
        for t in ('-3.3', '-1.0000001', '-0.2', '0.7', '0.9999999', '1.0000001', '2.5'):
            t = sp.Rational(t)
            h = sp.Rational(1, 10**6)
            d = (G.subs(x, t + h) - G.subs(x, t - h)) / (2 * h) - f.subs(x, t)
            assert abs(float(d)) < 1e-4, (f, t, float(d))                 # its derivative is the integrand, also next to a cut
    print('ranges: antiderivatives by pieces, continuous across the cuts')



STEPPED = [('int(x*floor(x), x, 0, 3)', 'Rational(13, 2)'),
           ('int(floor(a*x), x, 0, 1) for 0<a<3', 'Piecewise((0, a < 1), (1 - 1/a, a < 2), (2 - 3/a, True))'),
           ('int(abs(x^2-a), x, 0, 1) for 0<a<2', 'Piecewise((4*a**Rational(3, 2)/3 + Rational(1, 3) - a, a < 1), (a - Rational(1, 3), True))')]
ENDLESS = [('int(floor(x), x)', 'x*floor(x) - floor(x)*(floor(x) + 1)/2'), ('int(abs(sin(x)), x)', '2*floor(x/pi) + 1 - cos(x - pi*floor(x/pi))'),
           ('int(x*floor(x), x)', None), ('int(abs(cos(x)), x)', None)]


def test_steps_and_periods():
    """Integrals of floor and |u| whose cuts depend on a letter become cases; antiderivatives that change formula endlessly
    count whole steps or periods with floor."""
    from gr.solve import solve
    for text, want in STEPPED + ENDLESS:
        p = read(text)
        r = solve(p, 30, patience=2)
        assert r['verdict'] is not None and r['verdict'].level in ('yes', 'twice'), (text, r['answer'] and r['answer'].value)
        e = r['answer'].value
        if want is None:
            continue
        syms = {q.name: q for q in p.letters} or {'x': p.data['x']}
        w = sp.sympify(want, locals=syms)
        pts = ('0.3', '0.7', '1.4', '1.9', '2.6') if p.letters else ('-7.3', '-2.2', '-0.4', '0.6', '1.999', '3.1', '8.8')
        s0 = (p.letters or [p.data['x']])[0]
        d = [complex(sp.N((e - w).subs(s0, sp.Rational(z)), 20)) for z in pts]
        assert max(abs(z - d[0]) for z in d) < 1e-12 and (p.type == 'indefinite' or abs(d[0]) < 1e-12), (text, e)
    print('ranges: %d integrals of floor and |u| with cases, %d antiderivatives over endless steps' % (len(STEPPED), len(ENDLESS)))


if __name__ == '__main__':
    test()
    test_reading()
    test_jumps()
    test_joined()
    test_pieces_indefinite()
    test_steps_and_periods()

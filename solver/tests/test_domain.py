"""The domain of a function (gr/types/domain.py, solved as an inequality): domains known beforehand, each found by the
solver with steps and passing both checks; changed answers refused (an end included or left out, a point left out, an end
moved); and the messages."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sympy as sp  # noqa: E402
from gr.latex import Bad  # noqa: E402
from gr.problem import TYPES, Answer  # noqa: E402
from gr.reader import read  # noqa: E402

I, oo, pi = sp.Interval, sp.oo, sp.pi
KNOWN = [('domain(sqrt(3 - x), x)', I(-oo, 3)),
         ('domain(1/(x^2 - 9), x)', sp.Union(I.open(-oo, -3), I.open(-3, 3), I.open(3, oo))),
         ('domain(sqrt(x^2 - 5), x)', sp.Union(I(-oo, -sp.sqrt(5)), I(sp.sqrt(5), oo))),
         ('domain(sqrt(x - 1) + 1/sqrt(4 - x), x)', I.Ropen(1, 4)),
         ('domain(sqrt(x^3 - 4*x), x)', sp.Union(I(-2, 0), I(2, oo))),
         ('domain(log((x - 1)/(x + 3)))', sp.Union(I.open(-oo, -3), I.open(1, oo))),
         ('domain(asin(x/3 - 1), x)', I(0, 6)),
         ('domain(acos(log(x)), x)', I(sp.exp(-1), sp.E)),
         ('domain(1/log(x), x)', sp.Union(I.open(0, 1), I.open(1, oo))),
         ('domain(sqrt(x) + sqrt(-x))', sp.FiniteSet(0)),
         ('domain(x^2/x, x)', sp.Union(I.open(-oo, 0), I.open(0, oo))),
         ('domain(exp(x)*sin(x))', I(-oo, oo)),
         ('domain(tan(2*x), x)', sp.Tuple(I.open(-pi / 4, pi / 4), pi / 2)),
         ('domain(sqrt(cos(x)), x)', sp.Tuple(I(-pi / 2, pi / 2), 2 * pi))]
WRONG = [('domain(sqrt(3 - x), x)', I.open(-oo, 3)),           # the end left out
         ('domain(1/(x^2 - 9), x)', sp.Union(I.open(-oo, -3), I.Lopen(-3, 3), I.open(3, oo))),     # a pole let in
         ('domain(sqrt(x^2 - 5), x)', sp.Union(I.open(-oo, -sp.sqrt(5)), I(sp.sqrt(5), oo))),
         ('domain(sqrt(x - 1) + 1/sqrt(4 - x), x)', I(1, 4)),
         ('domain(sqrt(x^3 - 4*x), x)', I(2, oo)),                # a piece left out
         ('domain(asin(x/3 - 1), x)', I(0, 3)),                  # an end moved
         ('domain(acos(log(x)), x)', I(0, sp.E)),
         ('domain(sqrt(x) + sqrt(-x))', sp.EmptySet),
         ('domain(x^2/x, x)', I(-oo, oo)),                       # the divisor that cancels
         ('domain(tan(2*x), x)', sp.Tuple(I.open(-pi / 2, pi / 2), pi))]


def solved(text):
    from gr.present import cost, tidy
    from gr.solve import solve
    p = read(text)
    r = solve(p, 30, None, patience=2, cost=lambda q: cost(q, p.type, p))
    return p, r


def test_values():
    from gr.worked import worked
    from gr.present import tidy
    for text, want in KNOWN:
        p, r = solved(text)
        assert p.type == 'inequality' and p.data.get('domain') is not None, text
        assert r['verdict'] and r['verdict'].level == 'twice', (text, r['verdict'] and r['verdict'].reason)
        a = tidy(r['answer'], r['checker'])
        got = a.value
        assert got == want or (isinstance(got, sp.Set) and sp.simplify(got.symmetric_difference(want)) == sp.EmptySet), (text, got)
        assert worked(p, a), text
    print(len(KNOWN), 'domains found, with steps, and checked twice')


def test_wrong_refused():
    for text, bad in WRONG:
        p = read(text)
        C = TYPES['inequality'].checker(p)
        v = C.check(Answer(bad, 'test'))
        if v.level in ('yes', 'twice'):
            v = C.confirm(v)
        assert v.level not in ('yes', 'twice'), (text, bad)
    print(len(WRONG), 'wrong domains refused')


def test_letters():
    p, r = solved('domain(sqrt(a^2 - x^2), x) for a > 0')
    assert r['verdict'] and r['verdict'].level in ('yes', 'twice'), r['verdict'] and r['verdict'].reason
    a = sp.Symbol('a', positive=True)
    assert r['answer'].value.subs(p.letters[0], 2) == I(-2, 2), r['answer'].value


PLANE = [('domain(sqrt(4 - x^2 - y^2))', 'x^2 + y^2 <= 4'),
         ('domain(log(x - y), [x, y])', 'x > y'),
         ('domain(sqrt(9 - x^2) + asin(y/2))', '-3 <= x <= 3, -2 <= y <= 2'),
         ('domain(1/sqrt(x - y^2))', 'x > y^2'),
         ('domain(sqrt((x^2 + y^2 - 1)*(4 - x^2 - y^2)))', '1 <= x^2 + y^2 <= 4'),
         ('domain(1/(x + 1) + 1/(y - 2))', 'x != -1, y != 2'),
         ('domain(sqrt(-(x + y)^2), [x, y])', 'x + y = 0'),
         ('domain(acos(x/y))', '-1 <= x/y <= 1, y != 0'),
         ('domain(exp(x*y) + atan(x/(1 + y^2)))', 'every point'),
         ('domain(log(x*y*z))', 'x*y*z > 0'),
         ('domain(sqrt(z - x^2 - y^2))', 'z >= x^2 + y^2'),
         ('domain(sqrt(x^2 + y^2 - a^2), [x, y]) for a > 0', 'x^2 + y^2 >= a^2')]
PLANE_WRONG = [('domain(sqrt(4 - x^2 - y^2))', '(Contains(x**2 + y**2, Interval.open(-oo, 4)),)'),       # the edge left out
               ('domain(log(x - y), [x, y])', '(x >= y,)'),
               ('domain(sqrt(9 - x^2) + asin(y/2))', '(Contains(x, Interval(-3, 3)),)'),                # a part left out
               ('domain(1/(x + 1) + 1/(y - 2))', '(Ne(x, -1),)'),
               ('domain(sqrt((x^2 + y^2 - 1)*(4 - x^2 - y^2)))', '(Contains(x**2 + y**2, Interval(1, 2)),)'),
               ('domain(sqrt(-(x + y)^2), [x, y])', '(Eq(x, y),)'),
               ('domain(log(x*y*z))', '(x*y > 0, z > 0)')]


def test_plane():
    from gr.types.domains import text
    for t, want in PLANE:
        p, r = solved(t)
        assert p.type == 'domains', t
        assert r['verdict'] and r['verdict'].level == 'twice', (t, r['verdict'] and r['verdict'].reason)
        assert text(r['answer'].value, False) == want, (t, text(r['answer'].value, False))
        from gr.worked import worked
        assert worked(p, r['answer']), t
    print(len(PLANE), 'domains in two and three variables found, with steps, and checked twice')


def test_plane_wrong():
    from gr.types.domains import Checker
    X = {s: sp.Symbol(s, real=True) for s in 'xyz'}
    for t, bad in PLANE_WRONG:
        p = read(t)
        C = Checker(p)
        v = C.check(Answer(sp.Tuple(*sp.sympify(bad, locals=X)), 'test'))
        if v.level in ('yes', 'twice'):
            v = C.confirm(v)
        assert v.level not in ('yes', 'twice'), (t, bad)
    print(len(PLANE_WRONG), 'wrong domains in the plane and in space refused')


def test_messages():
    for text, part in [('domain(sqrt(x), [x, x])', 'two or three different letters'), ('domain(sqrt(a - x))', 'which letter'),
                       ('domain(x, x, 1)', 'domain(f, x)')]:
        try:
            read(text)
        except Bad as e:
            assert part in str(e), (text, str(e))
        else:
            raise AssertionError(text)


if __name__ == '__main__':
    test_values()
    test_wrong_refused()
    test_letters()
    test_plane()
    test_plane_wrong()
    test_messages()
    print('ok')

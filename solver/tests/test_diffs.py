"""Derivatives at a point, of curves by a parameter or by an equation, for every n, mixed partial derivatives and total
differentials (gr/types/diffs.py): answers known beforehand, worked steps, the check refusing changed answers, the plain
diff(f, x, n) left as it was, and the messages."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sympy as sp  # noqa: E402
from gr.latex import Bad  # noqa: E402
from gr.problem import TYPES, Answer  # noqa: E402
from gr.reader import read  # noqa: E402

x, y, z, t = sp.symbols('x y z t', real=True)
dx, dy, dz = sp.symbols('dx dy dz', real=True)
a = sp.Symbol('a', positive=True)
r = sp.Symbol('r', positive=True)
n = sp.Symbol('n', integer=True, positive=True)
R = sp.Rational
KNOWN = [('diff(x^4 - 3*x, x, 2, -1)', 12),
         ('diff(x*log(x), x, 2) for x = 2', R(1, 2)),
         ('diff(cos(3*x), x, 4, pi/3)', -81),
         ('diff([t^2, t^3], t)', 3 * t / 2),
         ('diff([t^2, t^3], t, 2)', R(3, 4) / t),
         ('diff([cos(t), sin(t)], t, 2)', -1 / sp.sin(t)**3),
         ('diff([t, t^2], t, 2, 5)', 2),
         ('diff([t^2, t^4], t, 2, 0)', 2),                      # x' = 0 at t = 0: the limit
         ('diff(x^2 + y^2 = r^2, x)', -x / y),
         ('diff(x^2 + y^2 = r^2, x, 2)', -r**2 / y**3),
         ('diff(x*y = 1, x, 2, [2, 1/2])', R(1, 4)),
         ('diff(x = y^3, y)', 3 * y**2),
         ('diff(exp(3*x), x, n)', 3**n * sp.exp(3 * x)),
         ('diff(1/x, x, n)', (-1)**n * sp.factorial(n) / x**(n + 1)),
         ('diff(cos(2*x + 1), x, n)', 2**n * sp.cos(2 * x + 1 + n * sp.pi / 2)),
         ('diff(x*exp(x), x, n)', (x + n) * sp.exp(x)),
         ('diff(log(2*x + 1), x, n)', (-1)**(n - 1) * sp.factorial(n - 1) * 2**n / (2 * x + 1)**n),
         ('diff(2^x, x, n)', sp.log(2)**n * 2**x),
         ('diff(1/(x^2 - 1), x, n)', (-1)**n * sp.factorial(n) / 2 * (1 / (x - 1)**(n + 1) - 1 / (x + 1)**(n + 1))),
         ('diff(x^3*y^2, x, y)', 6 * x**2 * y),                                 # mixed partial derivatives
         ('diff(cos(x + 2*y), y, y, x)', 4 * sp.sin(x + 2 * y)),
         ('diff(exp(a*x*y*z), x, y, z)', (a + 3 * a**2 * x * y * z + a**3 * x**2 * y**2 * z**2) * sp.exp(a * x * y * z)),
         ('diff(x^2*log(y), x, y) for x = 3, y = 2', 3),
         ('diff(x^2*y - y^3, [x, y])', 2 * x * y * dx + (x**2 - 3 * y**2) * dy),  # total differentials
         ('diff(x*y^2*z^3, [x, y, z])', y**2 * z**3 * dx + 2 * x * y * z**3 * dy + 3 * x * y**2 * z**2 * dz),
         ('diff(sin(x)*y, [x, y], 2)', -y * sp.sin(x) * dx**2 + 2 * sp.cos(x) * dx * dy),
         ('diff(x^3 + x*y^2, [x, y], 3)', 6 * dx**3 + 6 * dx * dy**2),
         ('diff(y/x, [x, y], 1, [2, 4])', -dx + dy / 2),
         ('diff(x^2*y^2, [x, y], 2) for x = 1, y = -1', 2 * dx**2 - 8 * dx * dy + 2 * dy**2)]


def same(a, b, p):
    """Equal, on the curve for an equation: at points (x, y) with y from the equation."""
    d = p.data
    e = sp.sympify(a) - sp.sympify(b)
    if d['kind'] == 'implicit':
        e = e.subs(d['y'], sp.sqrt(r**2 - x**2)) if d['y'].name == 'y' and e.has(r) else e
    if d['kind'] == 'general':
        return all(abs(sp.N(e.subs({n: k, x: R(3, 7)}))) < 1e-12 for k in range(1, 8))
    return sp.simplify(e) == 0


def test_values():
    from gr.types.diffs import find, steps
    T = TYPES['diffs']
    for text, want in KNOWN:
        p = read(text)
        assert p.type == 'diffs', text
        got = find(p)
        got = got.value if isinstance(got, Answer) else got
        assert got is not None and same(got, want, p), (text, got)
        A = Answer(got, 'closed')
        assert steps(p, A), text
        C = T.checker(p)
        v = C.check(A)
        assert v.level == 'yes', (text, v.reason)
        assert C.check(Answer(got + R(1, 3), 'closed')).level == 'wrong', text
    print(len(KNOWN), 'derivatives at a point, by a parameter, by an equation, for every n, mixed partials and differentials: each found with steps and passes the check; a changed one is refused')


def test_plain_kept():
    """diff(f, x) and diff(f, x, 3) are still the plain derivative."""
    for text in ('diff(x^3, x)', 'diff(sin(x), x, 3)', 'diff(a*x^2, x) for a = 2'):
        assert read(text).type == 'derivative', text


def test_several():
    """The kinds of several variables, and values put in for letters that are not variables."""
    for text, kind in (('diff(x*y, x, y)', 'mixed'), ('diff(x*y, [x, y])', 'total'), ('diff(x^n*y, x, y)', 'mixed'),
                       ('diff(x^n, x, n)', 'general')):
        assert read(text).data['kind'] == kind, text
    from gr.types.diffs import find
    assert find(read('diff(a*x^2*y, x, y) for a = 5, x = 1')) == 10       # a is a value; x is the point
    assert sp.simplify(find(read('diff(a*x*y^2, [x, y]) for a = 2')) - (2 * y**2 * dx + 4 * x * y * dy)) == 0


def test_messages():
    for text, part in (('diff(x^2, x, 0, 1)', 'whole number'), ('diff([t, t^2, t^3], t)', '[x(t), y(t)]'),
                       ('diff(x^2 + y^2 = 1, t)', 'differentiate by x'), ('diff(x^2 + y^2 = 1, x, 1, [1, 1])', 'not on the curve'),
                       ('diff(x^2 + y^2 = 1, x, 1, 1)', '[x0, y0]'), ('diff(sin(x), x, p)', 'letter n'),
                       ('diff(x*y, [x, y], 5)', 'from 1 to 4'), ('diff(x*y, [x, y], 1, [1])', 'one number for each'),
                       ('diff(x*y, [x, y]) for x = 1', 'a value for each'), ('diff(x*y, [x, x])', 'each variable once'),
                       ('diff(x*y, x, y) for x = y + 1', 'contains a variable')):
        try:
            read(text)
        except Bad as e:
            assert part in str(e), (text, str(e))
        else:
            raise AssertionError(text)


if __name__ == '__main__':
    test_plain_kept()
    test_several()
    test_messages()
    test_values()

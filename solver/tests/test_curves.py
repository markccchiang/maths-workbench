"""Curves (gr/curves.py): curvature, radius of curvature, torsion, T, N, B and arc length. Known values, the check refusing wrong
answers, worked steps, words, and the messages for what cannot be done."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sympy as sp  # noqa: E402
from gr.latex import Bad  # noqa: E402
from gr.phrases import phrase  # noqa: E402
from gr.problem import Answer  # noqa: E402
from gr.reader import read  # noqa: E402
from gr.types.vector import Checker  # noqa: E402

t, x, y = sp.symbols('t x y', real=True)
a, b = sp.symbols('a b', positive=True)
KNOWN = [('curvature([cos(t), sin(t), t], t)', sp.Rational(1, 2)),
         ('curvature(x^4-4*x^3-18*x^2, x, 0)', 36),
         ('curvature(x^2/a^2 + y^2/b^2 = 1, [a, 0])', a / b**2),
         ('curvatureradius(x^3, x)', (1 + 9 * x**4)**sp.Rational(3, 2) / (6 * sp.Abs(x))),
         ('torsion([t, t^2, t^3], t)', 3 / (9 * t**4 + 9 * t**2 + 1)),
         ('torsion([a*cos(t), a*sin(t), b*t], t)', b / (a**2 + b**2)),
         ('tangent([cos(t), sin(t)], t)', sp.Tuple(-sp.sin(t), sp.cos(t))),
         ('normal([cos(t), sin(t)], t)', sp.Tuple(-sp.cos(t), -sp.sin(t))),
         ('binormal([1-cos(t), sin(t), t], t, pi/2)', sp.Tuple(sp.sqrt(2) / 2, 0, -sp.sqrt(2) / 2)),
         ('curvature([t, 2*t, 3*t], t)', 0)]


def problem(text):
    p = read(text)
    names = {s.name: s for s in p.letters + p.data['xs']}
    return p, names


def test_values():
    from gr.engines.vector import value
    for text, want in KNOWN:
        p, names = problem(text)
        got = value(p.data)
        want = sp.sympify(want).xreplace({s: names[s.name] for s in sp.sympify(want).free_symbols if s.name in names})
        same = all(sp.simplify(u - v) == 0 for u, v in zip(got, want)) if isinstance(want, sp.Tuple) else sp.simplify(got - want) == 0
        assert same, (text, got, want)
        assert Checker(p).check(Answer(got, 'test')).level == 'yes', text


def test_wrong_refused():
    for text, wrong in [('curvature([cos(t), sin(t), t], t)', sp.Rational(1, 3)),
                        ('curvature(x^4-4*x^3-18*x^2, x, 0)', 18),
                        ('torsion([t, t^2, t^3], t)', 'T'),
                        ('normal([cos(t), sin(t)], t)', 'N'),
                        ('curvature(x^2/a^2 + y^2/b^2 = 1)', 'K')]:
        p, names = problem(text)
        T = names.get('t')
        X, Y = names.get('x'), names.get('y')
        A, B = names.get('a'), names.get('b')
        wrong = {'T': lambda: 3 / (9 * T**4 + 4 * T**2 + 1), 'N': lambda: sp.Tuple(sp.cos(T), sp.sin(T)),
                 'K': lambda: A * B / (A**2 * Y**2 + B**2 * X**2)}.get(wrong, lambda: wrong)()
        assert Checker(p).check(Answer(sp.sympify(wrong), 'test')).level == 'wrong', text


def test_messages():
    for text in ['torsion([t, t^2], t)', 'normal([t, 2*t, 3*t], t)', 'curvature(x^2 + y^2 = 4, [1, 1])', 'tangent(x^2 + y^2 = 4)']:
        try:
            read(text)
        except Bad:
            continue
        raise AssertionError('not refused: ' + text)


def test_words():
    for words, command in [('curvature of y = x^3 at x = 1', 'curvature(x^3, x, 1)'),
                           ('torsion of the helix x = cos t, y = sin t, z = t', 'torsion([cos t, sin t, t], t)'),
                           ('radius of curvature of y = x^3', 'curvatureradius(x^3, x)'),
                           ('curvature of x^2/a^2 + y^2/b^2 = 1 at (a, 0)', 'curvature(x^2/a^2 + y^2/b^2 = 1, [a, 0])'),
                           ('arc length of y = cosh x from x = 0 to x = 1', 'arclength(cosh x, x, 0, 1)')]:
        assert phrase(words) == command, (words, phrase(words))


def test_pages():
    """Through the whole solver: checked twice, with worked steps."""
    from gr.present import result
    from gr.solve import solve
    for text in ['curvature([cos(t), sin(t), t], t)', 'frenet([1-cos(t), sin(t), t], t, pi/2)', 'curvature(x^2/a^2 + y^2/b^2 = 1, [0, b])', 'arclength(cosh(x), x, 0, 1)']:
        p = read(text)
        r = solve(p, 40, None, patience=2)
        out = result(p, r)
        assert out['state'] == 'solved' and out['level'] == 'twice' and out['worked'], (text, out.get('state'), out.get('level'))


if __name__ == '__main__':
    test_values()
    test_wrong_refused()
    test_messages()
    test_words()
    test_pages()
    print('ok')

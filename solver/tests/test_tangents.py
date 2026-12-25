"""Lines, planes and circles of curves and surfaces (gr/tangents.py): known answers, the check refusing wrong ones and taking
any multiple of a right one, worked steps, words, and the messages for what cannot be done."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sympy as sp  # noqa: E402
from gr.latex import Bad  # noqa: E402
from gr.phrases import phrase  # noqa: E402
from gr.problem import Answer  # noqa: E402
from gr.reader import read  # noqa: E402
from gr.types.vector import Checker  # noqa: E402

x, y, z, t = sp.symbols('x y z t', real=True)
a, b, p = sp.symbols('a b p', positive=True)
R3 = sp.sqrt(3)
# an equation (any multiple of it is right), a line in space by a point and a direction, or a point
KNOWN = [('tangentline(x^3, x, 1)', 3 * x - y - 2),
         ('normalline(x^3, x, 1)', x + 3 * y - 4),
         ('tangentline(x^3+y^2+2*x-6=0, [-1, 3])', 5 * x + 6 * y - 13),
         ('normalline(x^3+y^2+2*x-6=0, [-1, 3])', 6 * x - 5 * y + 21),
         ('tangentline(y^3 = x - 1, [1, 0])', x - 1),                      # straight up: y = (x - 1)^(1/3) has no slope there
         ('tangentline([(1+t)/t^3, 3/(2*t^2)+1/(2*t)], t, [2, 2])', 7 * x - 10 * y + 6),
         ('tangentline([t, t^2, t^3], t, [2, 4, 8])', ([2, 4, 8], [1, 4, 12])),
         ('normalplane([t, t^2, t^3], t, 2)', x + 4 * y + 12 * z - 114),
         ('osculatingplane([t, t^2, t^3], t, 2)', 12 * x - 6 * y + z - 8),
         ('normalline([t, -t, t^2/2], t, 2)', ([2, -2, 2], [1, -1, -1])),
         ('binormalline([t, -t, t^2/2], t, 2)', ([2, -2, 2], [1, 1, 0])),
         ('rectifyingplane([t, -t, t^2/2], t, 2)', x - y - z - 2),
         ('tangentline([a*cos(t), a*sin(t), b*t], t)', ([a * sp.cos(t), a * sp.sin(t), b * t], [-a * sp.sin(t), a * sp.cos(t), b])),
         ('tangentplane(z = x^2 + y^2, [1, -2, 5])', 2 * x - 4 * y - z - 5),
         ('normalline(x^2/16+y^2/9-z^2/8=0, [4, 3, 4])', ([4, 3, 4], [3, 4, -6])),
         ('tangentline([z = x^2 + y^2, x = y], [1, 1, 2])', ([1, 1, 2], [1, 1, 4])),
         ('normalplane([x^2+y^2+z^2=25, x+z=5], [2, 2*sqrt(3), 3])', 2 * R3 * x + y - 2 * R3 * z),
         ('osculatingplane([x^2+y^2+z^2=9, x^2-y^2=3], [2, 1, 2])', 4 * x - y + z - 9),
         ('osculatingplane([y^2=x, x^2=z], [1, 1, 1])', 6 * x - 8 * y - z + 3),
         ('curvaturecentre(x*y=1, [1, 1])', sp.Tuple(2, 2)),
         ('curvaturecentre(a*y^2=x^3, [a, a])', sp.Tuple(-11 * a / 2, 16 * a / 3)),
         ('curvaturecentre([cos(t), sin(t), t], t, 0)', sp.Tuple(-1, 0, 0)),
         ('osculatingcircle(x^2-6*x+10, x, 3)', (x - 3)**2 + (y - sp.Rational(3, 2))**2 - sp.Rational(1, 4)),
         ('osculatingcircle(exp(x), x, 0)', (x + 2)**2 + (y - 3)**2 - 8),
         ('evolute([a*cos(t), b*sin(t)], t)', sp.Tuple((a**2 - b**2) * sp.cos(t)**3 / a, (b**2 - a**2) * sp.sin(t)**3 / b)),
         ('evolute(y^2 = 2*p*x)', 27 * p * y**2 - 8 * (x - p)**3)]


def problem(text):
    q = read(text)
    names = {s.name: s for s in q.letters + q.data['xs']}
    return q, names


def mine(e, names):
    e = sp.sympify(e)
    return e.xreplace({s: names[s.name] for s in e.free_symbols if s.name in names})


def same(got, want, names):
    if isinstance(want, tuple):                                   # a line: both equations hold all along it
        P, D = ([mine(q, names) for q in w] for w in want)
        s = sp.Dummy('s')
        on = {v: P[i] + s * D[i] for i, v in enumerate((x, y, z))}
        return isinstance(got, sp.Tuple) and len(got) == 2 and all(sp.simplify((e.lhs - e.rhs).subs(on)) == 0 for e in got)
    if isinstance(want, sp.Tuple):
        return isinstance(got, sp.Tuple) and all(sp.simplify(u - mine(v, names)) == 0 for u, v in zip(got, want))
    r = sp.simplify((got.lhs - got.rhs) / mine(want, names))
    return r.is_number and r != 0


def test_values():
    from gr.engines.vector import value
    for text, want in KNOWN:
        q, names = problem(text)
        got = value(q.data)
        assert same(got, want, names), (text, got)
        assert Checker(q).check(Answer(got, 'test')).level == 'yes', text


def test_multiples():
    """A plane multiplied by -2, and a line written by other planes through it, are still right."""
    q, _ = problem('normalplane([t, t^2, t^3], t, 2)')
    assert Checker(q).check(Answer(sp.Eq(-2 * x - 8 * y - 24 * z, -228), 'test')).level == 'yes'
    q, _ = problem('tangentline([t, t^2, t^3], t, 2)')
    line = sp.Tuple(sp.Eq(4 * x - y, 4), sp.Eq(12 * x - z, 16))
    assert Checker(q).check(Answer(line, 'test')).level == 'yes'


def test_wrong_refused():
    for text, wrong in [('normalplane([t, t^2, t^3], t, 2)', sp.Eq(x + 4 * y + 12 * z, 113)),
                        ('tangentline([t, t^2, t^3], t, 2)', sp.Tuple(sp.Eq(x - 2, (y - 4) / 4), sp.Eq((y - 4) / 4, (z - 8) / 11))),
                        ('tangentline([t, t^2, t^3], t, 2)', sp.Tuple(sp.Eq(x - 3, (y - 4) / 4), sp.Eq((y - 4) / 4, (z - 8) / 12))),
                        ('tangentline(x^3, x, 1)', sp.Eq(y, 3 * x - 3)),
                        ('osculatingplane([x^2+y^2+z^2=9, x^2-y^2=3], [2, 1, 2])', sp.Eq(4 * x - y - z - 9, 0)),   # a sign changed: the plane misses the point
                        ('osculatingcircle(exp(x), x, 0)', sp.Eq((x + 2)**2 + (y - 3)**2, 9)),
                        ('curvaturecentre(x*y=1, [1, 1])', sp.Tuple(2, 3)),
                        ('evolute(y^2 = 2*p*x)', 'E')]:
        q, names = problem(text)
        if wrong == 'E':
            P, X, Y = names['p'], names['x'], names['y']
            wrong = sp.Eq(27 * P * Y**2, 8 * (X - 2 * P)**3)
        assert Checker(q).check(Answer(wrong, 'test')).level == 'wrong', text


def test_messages():
    for text in ['tangentplane([t, t^2], t, 1)', 'osculatingplane([t, t^2], t, 1)', 'evolute([t, t^2, t^3], t)', 'tangentline(x^2 + y^2 = 25, [3, 3])',
                 'tangentline(x^3, x)', 'normalplane([2*t, 3*t, t], t, 1) ', 'osculatingplane([2*t, 3*t, t], t, 1)', 'evolute(x^2, x, 1)',
                 'tangentplane(x^2 + y^2 + z^2 = 1, [1, 1, 1])', 'tangentline([t, t^2, t^3], t, [1, 2, 3])']:
        try:
            v = read(text)
        except Bad:
            continue
        if 'normalplane([2*t' in text:                            # a straight line has a normal plane
            continue
        raise AssertionError('not refused: ' + text + ' ' + str(v.data))


def test_words():
    for words, command in [('tangent line to y = x^3 at x = 1', 'tangentline(x^3, x, 1)'),
                           ('the tangent to y = sqrt(x) at x = 4', 'tangentline(sqrt(x), x, 4)'),
                           ('normal to the curve x^3 + y^2 + 2x - 6 = 0 at (-1, 3)', 'normalline(x^3 + y^2 + 2x - 6 = 0, [-1, 3])'),
                           ('equation of the tangent plane to z = x^2 + y^2 at (1, -2, 5)', 'tangentplane(z = x^2 + y^2, [1, -2, 5])'),
                           ('osculating plane of x = t, y = t^2, z = t^3 at t = 2', 'osculatingplane([t, t^2, t^3], t, 2)'),
                           ('normal plane of the curve x = t, y = t^2, z = t^3 at the point M(2, 4, 8)', 'normalplane([t, t^2, t^3], t, [2, 4, 8])'),
                           ('tangent line to the curve z = x^2 + y^2, x = y at (1, 1, 2)', 'tangentline([z = x^2 + y^2, x = y], [1, 1, 2])'),
                           ('principal normal of the helix x = cos t, y = sin t, z = t', 'normalline([cos t, sin t, t], t)'),
                           ('unit tangent vector of the helix x = cos t, y = sin t, z = t', 'tangent([cos t, sin t, t], t)'),
                           ('centre of curvature of y = e^x at x = 0', 'curvaturecentre(e^x, x, 0)'),
                           ('circle of curvature of y = x^2 - 6x + 10 at x = 3', 'osculatingcircle(x^2 - 6x + 10, x, 3)'),
                           ('evolute of the parabola y^2 = 2px', 'evolute(y^2 = 2px)')]:
        assert phrase(words) == command, (words, phrase(words))


def test_pages():
    """Through the whole solver: checked twice, with worked steps, the line shown as (x - x0)/a = (y - y0)/b = (z - z0)/c."""
    from gr.present import result
    from gr.solve import solve
    for text in ['tangentline([t, t^2, t^3], t, [2, 4, 8])', 'osculatingplane([x^2+y^2+z^2=9, x^2-y^2=3], [2, 1, 2])',
                 'tangentplane(z = x^2 + y^2, [1, -2, 5])', 'osculatingcircle(exp(x), x, 0)', 'evolute(y^2 = 2*p*x)']:
        q = read(text)
        r = solve(q, 40, None, patience=2)
        out = result(q, r)
        assert out['state'] == 'solved' and out['level'] == 'twice' and out['worked'], (text, out.get('state'), out.get('level'))
        if text.startswith('tangentline'):
            assert r'x - 2 = \frac{y - 4}{4} = \frac{z - 8}{12}' in out['statement'] and out['answer'].startswith('x - 2 = '), out.get('answer')


if __name__ == '__main__':
    test_values()
    test_multiples()
    test_wrong_refused()
    test_messages()
    test_words()
    test_pages()
    print('ok')

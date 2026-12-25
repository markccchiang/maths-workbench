"""Regions given by inequalities: how they are read, the limits against exact areas, damaged limits, wrong answers, and the pictures."""
import random
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sympy as sp  # noqa: E402
from gr import areas  # noqa: E402
from gr.latex import Bad  # noqa: E402
from gr.problem import Answer  # noqa: E402
from gr.reader import read  # noqa: E402
from gr.types import shaded  # noqa: E402
from gr.types.region import Checker  # noqa: E402

SAME = ['int(x*y, [x,y], x>0, y>0, x+y<1)', 'int(x*y, (x,y), x>0, y>0, x+y<1)', 'int(x*y, [x,y]) for x>0, y>0, x+y<1', 'integrate(x*y, [x,y], x>0, y>0, x+y<1)',
        r'\iint_{x>0,\ y>0,\ x+y<1} xy\,dy\,dx', r'\iint_{\substack{x>0 \\ y>0 \\ x+y<1}} xy\,dA', r'\iint\limits_{x>0,y>0,x+y<1} xy\,\mathrm{d}y\,\mathrm{d}x']
REFUSED = [('int(x*y, [x,y])', 'region'), ('int(x*y, [x,x], x>0)', 'different letters'), ('int(x*y, [x,y], x=1)', 'inequality'), ('int(x, [x], x>0)', 'two or three'),
           ('int(x, [x,y,z,w], x>0)', 'two or three'), ('int(x*y, [x,y], x>)', 'empty'), ('plot(x+y<z*w)', 'two unknowns'), ('plot(x+y<4, x)', 'inequalities'), ('plot(x+y<4, [x,3,1])', 'smaller number')]
SHADED = ['x+y<4, y>x^2', 'plot(x+y<4, y>x^2)', 'plot([x+y<4, y>x^2])', 'solve([x+y<4, y>x^2], [x,y])', r'x+y<4,\quad y>x^{2}']
ONE = ['solve(x+y<4, x)', 'x^2<4', 'a*x<3', 'solve([x^2<9, x>1], x)']
# area, or None when it is infinite
AREAS = [('x^2+y^2<1', 'pi'), ('1<x^2+y^2<4', '3*pi'), ('abs(x)+abs(y)<1', '2'), ('x+y<4, y>x^2', '17*sqrt(17)/6'), ('x^2<=y, y<=4', '32/3'), ('y<sin(x), y>0, 0<x<10', '4'),
         ('x*y>1, x+y<3, x>0', '3*sqrt(5)/2-2*log((3+sqrt(5))/2)'), ('(x^2+y^2)^2<2*(x^2-y^2)', '2'), ('x^2+y^2<1, (x-1)^2+y^2<1', '2*pi/3-sqrt(3)/2'), ('sqrt(x)+sqrt(y)<1', '1/6'), ('y>x^2', None), ('x<1', None)]
NUMBERS = [('int(1/sqrt(x^2+y^2), [x,y], x^2+y^2<1)', '2*pi'), ('int(1, [x,y,z], x^2+y^2+z^2<4, x^2+y^2<1)', '4*pi*(8-3*sqrt(3))/3'), ('int(x^2, [x,y,z], x^2+y^2+z^2<1)', '4*pi/15'),
           ('int(exp(-x-y), [x,y], 0<x<y)', '1/2'), ('int(abs(x), [x,y], x^2+y^2<1)', '4/3'), ('int(1, [x,y,z], x^2+y^2<1, x^2+z^2<1)', '16/3')]
DIVERGE = ['int(1/(x^2+y^2), [x,y], x^2+y^2<1)', 'int(1, [x,y], x<1)', 'int(1, [x,y], x^2+y^2>1)', 'int(1/(x^2+y^2), [x,y], x^2+y^2>1)']


def test_read():
    want = {sp.simplify(c.subs({s: sp.Symbol(s.name) for s in c.free_symbols})) for c in read(SAME[0]).data['conds']}
    for t in SAME:
        p = read(t)
        assert p.type == 'region' and sorted(map(str, p.data['xs'])) == ['x', 'y'], (t, p.type)
        assert {sp.simplify(c.subs({s: sp.Symbol(s.name) for s in c.free_symbols})) for c in p.data['conds']} == want, t
    for t, say in REFUSED:
        try:
            p = read(t)
        except Bad as e:
            assert say in str(e), (t, e)
        else:
            raise AssertionError((t, p.type))
    for t in SHADED:
        assert read(t).type == 'shaded' and len(read(t).data['shown']) == 2, t
    for t in ONE:
        assert read(t).type == 'inequality', t
    assert read('int(x*y, (y,0,x), (x,0,1))').type == 'multiple' and read('int(x^2, x, 0, 1)').type == 'integral' and read('plot(sin(x), x, 0, 3)').type == 'plot'
    print('regions: read in %d ways' % (len(SAME) + len(SHADED)))


def clip(P, a, b, c):
    """The part of the polygon P where a*x + b*y < c."""
    out = []
    for p, q in zip(P, P[1:] + P[:1]):
        u, v = c - a * p[0] - b * p[1], c - a * q[0] - b * q[1]
        if u >= 0:
            out.append(p)
        if u * v < 0:
            t = u / (u - v)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def shoelace(P):
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(P, P[1:] + P[:1]))) / 2


def exact(parts):
    s = 0
    for f, M in parts:
        for v, a, b in M[::-1]:
            F = sp.integrate(sp.expand(f), v)
            f = F.subs(v, b) - F.subs(v, a)
        s += f
    return sp.nsimplify(sp.simplify(s))


def test_random(n=30):
    """Random polygons: the limits, in both orders, against exact clipping; then the same limits with one of them changed."""
    warnings.filterwarnings('ignore')
    rng = random.Random(31)
    x, y = sp.symbols('x y', real=True)
    Q = lambda a, b: sp.Rational(rng.randint(a, b), rng.choice((1, 2, 3)))
    empty = damaged = 0
    for _ in range(n):
        P, G = [(sp.Integer(i), sp.Integer(j)) for i, j in ((-3, -3), (3, -3), (3, 3), (-3, 3))], [3 - x, x + 3, 3 - y, y + 3]
        for _ in range(rng.randint(1, 3)):
            a, b, c = Q(-4, 4), Q(-4, 4), Q(-3, 6)
            if a == b == 0:
                continue
            P = clip(P, a, b, c) if P else P
            G.append(c - a * x - b * y)
        want = shoelace(P) if P else 0
        R = areas.Region(sp.Integer(1), G, [x, y])
        for o in ((x, y), (y, x)):
            parts = R.describe(o, 12)
            assert exact(parts) == want, (G, o, exact(parts), want)
        empty += not want
        for k, (f, M) in enumerate(parts):                     # a limit moved by a twentieth must be noticed
            for j in (0, 1):
                v, a, b = M[j]
                bad = parts[:k] + [(f, M[:j] + [(v, a, b + sp.Rational(1, 20) * rng.choice((1, -1)))] + M[j + 1:])] + parts[k + 1:]
                if want > sp.Rational(1, 2):
                    assert not R.fits(bad), (G, bad)
                    damaged += 1
        if want > sp.Rational(1, 2) and len(parts) > 1:
            assert not R.fits(parts[1:]) or exact(parts[:1]) < sp.Rational(1, 50), (G, parts)
    print('regions: %d random polygons exact in both orders (%d empty), %d damaged limits refused' % (n, empty, damaged))


def test_numbers():
    """Both calculations against exact values, divergent integrals, and wrong answers."""
    warnings.filterwarnings('ignore')
    wrong = 0
    for t, want in NUMBERS:
        p = read(t)
        c = Checker(p)
        w = sp.sympify(want)
        v = c.check(Answer(w, '', []))
        assert v.level == 'yes', (t, v.level, v.reason)
        assert c.confirm(v).level == 'twice', t
        for bad in (w * sp.Rational(1001, 1000), -w, w + sp.Rational(1, 10**5), w / 2, w * 2):
            assert Checker.check(c, Answer(bad, '', [])).level != 'yes', (t, bad)
            wrong += 1
    for t in DIVERGE:
        c = Checker(read(t))
        assert not c.prepare() and c.divergent, t
    c = Checker(read('int((x^2-y^2)/(x^2+y^2)^2, [x,y], 0<x<1, 0<y<1)'))         # no value of its own: pi/4 or -pi/4
    assert not c.last(c.prepare()) and c.divergent
    c = Checker(read('int(1, [x,y], x>1, y>1, x+y<1)'))
    v = c.check(Answer(sp.Integer(0), '', []))
    assert v.level == 'yes' and 'empty' in v.note and c.check(Answer(sp.Integer(1), '', [])).level != 'yes'
    print('regions: %d values by two calculations, %d wrong answers refused, %d divergent' % (len(NUMBERS), wrong, len(DIVERGE) + 1))


def test_shaded():
    """The picture is drawn without the limits, so its area is a check on both."""
    for t, want in AREAS:
        r = shaded.result(read('plot(%s)' % t))
        assert r['state'] == 'region' and r['parts'] and r['plot']['shade'], (t, r)
        if want is None:
            assert r['area'] == 'infinite', (t, r['area'])
            continue
        w = float(sp.N(sp.sympify(want)))
        got = sum(shoelace([tuple(q) for q in o]) for o in r['plot']['shade'])
        assert abs(float(r['area']) - w) < 1e-6 * w and abs(got - w) < .01 * w, (t, w, r['area'], got)
    r = shaded.result(read('plot(1<x^2+y^2<=4, x<1)'))
    s = r['plot']['series'][0]
    far = lambda runs: {round((a * a + b * b) ** .5, 3) for q in runs for a, b in q}
    assert far(s['runs']) == {1.0} and far(s['solid']) == {2.0}
    r = shaded.result(read('plot(y<tan(x), [x,-3,3], [y,-5,5])'))                  # no line drawn down the poles
    assert len(r['plot']['series'][0]['runs']) == 3 and r['plot']['x'] == [-3, 3]
    r = shaded.result(read('plot(sin(x*y)>0)'))
    assert r['state'] == 'region' and not r['parts'] and 'only the picture' in r['words']
    assert 'No point' in shaded.result(read('x^2+y^2<-1'))['words']
    assert shaded.result(read('x+2*y<6, 3*x+y<9, x>0, y>0'))['plot']['corners'] == [[0, 0], [0, 3], [2.4, 1.8], [3, 0]]
    print('regions: %d pictures' % (len(AREAS) + 5))


if __name__ == '__main__':
    test_read()
    test_random()
    test_numbers()
    test_shaded()

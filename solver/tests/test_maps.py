"""Pictures in two variables: contour lines lie where the function has their value, arrows are the field, edges have the region on the
left, marked points belong to the answer, and unclear input is refused."""
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp  # noqa: E402
from gr import extrema  # noqa: E402
from gr.engines import vector  # noqa: E402
from gr.latex import Bad  # noqa: E402
from gr.problem import Answer  # noqa: E402
from gr.reader import read  # noqa: E402
from gr.types import maps, plot  # noqa: E402

BAD = ['contour([x,y])', 'field(x*y)', 'field([x,y,z])', 'contour(a*x*y)', 'contour(x*y, [x,2,1])', 'contour(x*y*z)', 'contour(x*y, 3)', 'contour()']


def answer(t):
    p = read(t)
    a = next(iter(extrema.answers(p))) if p.type == 'extrema' else Answer(0 if 'inner' in p.data else vector.value(p.data), 'vector')
    return plot.attach(p, a)


def test_read():
    for t in BAD:
        try:
            p = read(t)
        except Bad:
            continue
        raise AssertionError('%s was read as %s' % (t, p.latex()))
    assert read('plot([sin(x), cos(x)], x, 0, 3)').type == 'plot' and read('plot([-y, x], [x,y])').type == 'map' and read('plot(x+y<1)').type == 'shaded'
    P = maps.result(read('contour(a*x*y, [x,-1,1], [y,0,2]) for a=2'))['plot']
    assert P['x'] == [-1, 1] and P['y'] == [0, 2] and P['grid']['f'][-1][-1] == 4
    print('maps: %d unclear inputs refused' % len(BAD))


def test_contours():
    n = 0
    for t, f in (('x^2-y^2', lambda x, y: x * x - y * y), ('sin(x)*cos(y)', lambda x, y: math.sin(x) * math.cos(y)), ('exp(-x^2-y^2)', lambda x, y: math.exp(-x * x - y * y)),
                 ('ln(x)+y', lambda x, y: math.log(x) + y), ('1/(x^2+y^2)', lambda x, y: 1 / (x * x + y * y)), ('1/(x-y)', lambda x, y: 1 / (x - y))):
        P = maps.result(read('contour(%s)' % t))['plot']
        assert len(P['levels']) > 4, (t, len(P['levels']))
        for l in P['levels']:
            for r in l['runs']:
                for x, y in r:
                    h = 1e-5                                 # the points are rounded, so allow for the slope
                    s = abs(f(x + h, y) - f(x - h, y)) / h + abs(f(x, y + h) - f(x, y - h)) / h
                    assert abs(f(x, y) - l['v']) < 1e-4 * (1 + abs(l['v'])) + 1e-4 * s, (t, l['v'], x, y)
                    n += 1
    P = maps.result(read('field([-y, x])'))['plot']
    assert len(P['arrows']['list']) == maps.AX * maps.AY and all(abs(u + y) < 1e-5 and abs(v - x) < 1e-5 for x, y, u, v in P['arrows']['list'])
    print('maps: %d points of contour lines' % n)


def inside(t):
    c = [compile(q.replace('^', '**'), 'c', 'eval') for q in t.split(',')]
    return lambda x, y: all(eval(q, {}, dict(x=x, y=y)) for q in c)


def test_edges():
    for D, size in (('x^2+y^2<1', 2 * math.pi), ('x>0,y>0,x+y<2', 4 + 8 ** .5), ('1<x^2+y^2,x^2+y^2<4', 6 * math.pi), ('y>x^2,y<x+2', None)):
        S = inside(D)
        for op in ('flux', 'circulation'):
            P = answer('%s([x-y, x*y], %s)' % (op, D))
            total = 0
            for e in P['edge']:
                for p, q in zip(e['run'], e['run'][1:]):
                    w = math.dist(p, q)
                    total += w
                    if w > 1e-3:
                        m, k = [(a + b) / 2 for a, b in zip(p, q)], .01 / w
                        l, r = (m[0] - (q[1] - p[1]) * k, m[1] + (q[0] - p[0]) * k), (m[0] + (q[1] - p[1]) * k, m[1] - (q[0] - p[0]) * k)
                        assert S(*l) and not S(*r) or min(math.dist(m, c) for c in ((0, 0), (2, 0), (0, 2), (-1, 1), (2, 4))) < .05, (D, m)
            assert size is None or abs(total - size) < .03 * size, (D, total, size)
            for x, y, u, v in P['heads']:
                assert abs(math.hypot(u, v) - 1) < 1e-4
                n = (u, v) if op == 'flux' else (v, -u)      # out of the region
                assert not S(x + .02 * n[0], y + .02 * n[1]) and S(x - .02 * n[0], y - .02 * n[1]), (D, op, x, y)
    print('maps: edges of 4 regions, both ways')


def test_answers():
    P = answer('extrema(x^4+y^4-4*x*y)')
    assert sorted((m['k'], m['x'], m['y'], m['v']) for m in P['marks']) == [('min', -1, -1, -2), ('min', 1, 1, -2), ('saddle', 0, 0, 0)]
    P = answer('extrema(x^3-3*x)')
    assert [(m['k'], m['x'], m['y']) for m in P['marks']] == [('max', -1, 2), ('min', 1, -2)]
    P = answer('extrema(x^2*y^2)')
    assert len(P['lines']) == 2 and all(l['runs'] and all(abs(x * y) < 1e-6 for r in l['runs'] for x, y in r) for l in P['lines'])
    P = answer('extrema(x+y, [x,y], x^2+y^2=1)')
    assert P['lines'][0]['k'] == '' and all(abs(x * x + y * y - 1) < 1e-4 for r in P['lines'][0]['runs'] for x, y in r)
    P = answer('extrema(x*y, [x,y], x>=0, y>=0, x+y<=1)')
    assert all(-1e-4 < x < 1.0001 and -1e-4 < y < 1.0001 for l in P['lines'] for r in l['runs'] for x, y in r) and all(0 <= l['v'] <= .25 for l in P['levels'])
    P = answer('grad(x^2*y)')
    assert P['levels'] and all(abs(u - 2 * x * y) < 1e-3 and abs(v - x * x) < 1e-3 for x, y, u, v in P['arrows']['list'])
    P = answer('lineint([-y, x], [cos(t), sin(t)], t, pi, 0)')
    assert all(x * v - y * u < 0 for x, y, u, v in P['heads'])  # followed clockwise, as typed
    P = answer('directional(x^2*y, [x,y], [3,4], [1,2])')
    assert P['heads'] == [[1, 2, .6, .8]]
    assert answer('div([x*y, y*z, z*x])') is None and answer('grad(a*x*y, [x,y])') is None
    assert answer('flux([x/(x^2+y^2), y/(x^2+y^2)], x^2+y^2<a^2) for a=2')['shade']
    print('maps: pictures of 12 answers')


if __name__ == '__main__':
    test_read()
    test_contours()
    test_edges()
    test_answers()

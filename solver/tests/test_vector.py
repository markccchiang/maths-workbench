"""Vector calculus (gr/types/vector.py) and largest and smallest values (gr/types/extrema.py): reading, answers against results known
beforehand, and damaged answers, which the checks must refuse."""
import random
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sympy as sp  # noqa: E402
from gr import extrema as X  # noqa: E402
from gr.engines import vector as engine  # noqa: E402
from gr.latex import Bad  # noqa: E402
from gr.problem import Answer, TYPES  # noqa: E402
from gr.reader import read  # noqa: E402
from gr.solve import solve  # noqa: E402
from gr.types import vector  # noqa: E402

x, y, z = sp.symbols('x y z')
BAD = ['div(x^2)', 'curl([x,y,z,w])', 'grad([x,y])', 'grad(u*v)', 'directional(x*y, [0,0])', 'directional(x*y, [x,y], [1,2,3])', 'lineint([x,y], [t], t, 0, 1)',
       'lineint([x,y], [x, x^2], x, 0, 1)', 'lineint([x,y], [t, t^2])', 'lineint([x*t, y], [t, t^2], t, 0, 1)', 'surfint(1, z=z^2, x^2+y^2<1)', 'surfint([x,y], z=x, x^2+y^2<1)', 'flux([x,y,z], 3)',
       'circulation([x,y,z], x^2+y^2<1)', 'potential([x,y], [x,y,z])', 'extrema(5)', 'extrema(sign(x))', 'extrema(abs(abs(x)-1))', 'extrema(x, [x,y], abs(x)=1)', 'extrema(x, [x,y], abs(x)+abs(y)>=1)', 'extrema([x,y])', 'extrema(x*y, [x,y], 5)',
       'circulation([-y/(x^2+y^2), x/(x^2+y^2)], abs(x)+abs(y)<1)', 'grad(x*y, [x,y], [1])', 'grad(x*y, [x,y]) for x=1', 'grad(x*y, [x,y], [y,1])']
FIELDS = ['grad(x^2*sin(y))', 'div([x*y, y^2*z, exp(z)])', 'curl([y*z^2, x*z, x*y^3])', 'curl([x*y, x^2*y^2])', 'laplacian(x^3*y+z^4)', 'hessian(x^2*y^3)', 'jacobian([x*y, x+y^2, 3*x])',
          'directional(x^2*y, [x,y], [1,2], [3,4])', 'potential([2*x*y+1, x^2+3*y^2])', 'grad(a*x*y, [x,y])', 'grad(x^2*sin(y)+y^3, [x,y], [3,4])',
          'grad(x*y^2/(1+x), [x,y]) for x=3, y=4']
# problem and the answer as (kind, value, point)
POINTS = [('(y-x^2)*(y-3*x^2)', 'saddle 0 0,0'), ('x^4+y^4', 'min 0 0,0'), ('x^4-y^4', 'saddle 0 0,0'), ('x^3+y^2', 'saddle 0 0,0'), ('x^2*y+y^4', 'saddle 0 0,0'), ('x^3', 'inflection 0 0'),
          ('x^3-3*x', 'max 2 -1; min -2 1'), ('sqrt(x^2+y^2)', 'min 0 0,0'), ('x-y', ''), ('exp(x)*cos(y)', ''),
          ('x*y, [x,y], x+y=s', 'max s^2/4 s/2,s/2'), ('x*y*z, [x,y,z], x+y+z=3, x*y*z<=0, x>=0, y>=0, z>=0, x<=1, y<=1', None),
          ('x, [x,y], y^2=x^3, x<=4', 'max 4 4,8; max 4 4,-8; min 0 0,0'), ('sin(x), x, 0<=x<=9', 'max 1 pi/2; max 1 5*pi/2; min -1 3*pi/2'),
          ('abs(x)+abs(y)', 'min 0 0,0'), ('abs(x^2-1)', 'max 1 0; min 0 -1; min 0 1'), ('x*abs(x)', ''), ('x^2+abs(x-1)', 'min 3/4 1/2'), ('max(x,y), [x,y], x^2+y^2<=1', 'max 1 1,0; max 1 0,1; min -sqrt(2)/2 -sqrt(2)/2,-sqrt(2)/2'),
          ('x+2*y, [x,y], abs(x)+abs(y)<=1', 'max 2 0,1; min -2 0,-1'), ('3*x^2-3*y^2-abs(x-y-1), [x,y], x>=0, y>=0, 3*x+3*y<=4', 'max 5 4/3,0; min -23/3 0,4/3'),
          ('x+y, [x,y], x^2+y^2<1', ''), ('x^2+y^2, [x,y], x+y>=2', 'min 2 1,1'), ('x+y+z, [x,y,z], x^2+y^2=1, x+z=1', 'max 2 0,1,1; min 0 0,-1,1'),
          ('sin(x)^2+sin(y)^2, [x,y], x-y=pi/3', 'max 3/2 pi*k+2*pi/3,pi*k+pi/3; min 1/2 pi*k+pi/6,pi*k-pi/6'),   # for every k: both in a period
          ('x^2*y*z, [x,y,z], x+y+z=8, x>0, y>0, z>0', 'max 64 4,2,2'),      # the lines y = 0 and z = 0 are not in the region
          ('x+1/x+y^2, [x,y], x>0', 'min 2 1,0'),                            # no smaller value just past x = 0
          ('x*y*sqrt(2-x^2-y^2), [x,y]', 'max 2*sqrt(6)/9 sqrt(6)/3,sqrt(6)/3; max 2*sqrt(6)/9 -sqrt(6)/3,-sqrt(6)/3; min -2*sqrt(6)/9 sqrt(6)/3,-sqrt(6)/3; '
           'min -2*sqrt(6)/9 -sqrt(6)/3,sqrt(6)/3; saddle 0 0,0')]          # no saddles on the rim, where f stops being real
CURVES = [('x*y, [x,y], 0<=x<=1, 0<=y<=1', 1, ['x', 'y']), ('x^2+y^2, [x,y], 1<=x^2+y^2<=4', 0, ['x^2+y^2-4', 'x^2+y^2-1']), ('x^2, [x,y]', 0, ['x']), ('x*y*z, [x,y,z], x+y+z=3, x>=0, y>=0, z>=0', 1, ['x', 'y', 'z'])]
INNER = [('lineint([y^2, x], [t^2, t], t, 1, 0)', '-5/6'), ('flux([x/(x^2+y^2), y/(x^2+y^2)], x^2+y^2<a^2)', '2*pi'), ('circulation([-y/(x^2+y^2), x/(x^2+y^2)], x^2+y^2<4)', '2*pi'),
         ('surfint([0,y,0], y=x^2+z^2, x^2+z^2<1)', 'pi/2'), ('flux([x/(x^2+y^2+z^2)^(3/2), y/(x^2+y^2+z^2)^(3/2), z/(x^2+y^2+z^2)^(3/2)], (x-1)^2+y^2+z^2<4)', None)]


def test_read():
    for t in BAD:
        try:
            p = read(t)
        except Bad:
            continue
        raise AssertionError('%s was read as %s' % (t, p.latex()))
    for a, b in ((r'\nabla \cdot (x^2, y^2, z^2)', 'div([x^2,y^2,z^2])'), (r'\nabla \times (yz, xz, xy)', 'curl([y*z,x*z,x*y])'), (r'\nabla (x^2 y)', 'grad(x^2*y)'), (r'\nabla^2 (x^2 y^2)', 'laplacian(x^2*y^2)')):
        assert read(a).latex() == read(b).latex(), a
    for a, b in (('flux([x,y], x^2+y^2<a^2) for a=2', 'flux([x,y], x^2+y^2<4)'), ('surfint(1, z=x*0, x^2+y^2<a^2) for a=2', 'surfint(1, z=x*0, x^2+y^2<4)'), ('flux([x/sqrt(x^2+y^2), y/sqrt(x^2+y^2)], x^2+y^2<a^2) for a=2', 'flux([x/sqrt(x^2+y^2), y/sqrt(x^2+y^2)], x^2+y^2<4)')):
        p, q = read(a), read(b)
        assert not p.letters and p.data['inner'].latex() == q.data['inner'].latex(), (a, p.data['inner'].latex())
    print('vector: %d unclear inputs refused' % len(BAD))


def test_fields():
    rng, refused = random.Random(2), 0
    for t in FIELDS:
        p = read(t)
        v = engine.value(p.data)
        c = TYPES['vector'].checker(p)
        w = c.check(Answer(v, 'vector'))
        assert w.level == 'yes' and c.confirm(w).level == 'twice', (t, w)
        parts = list(v) if isinstance(v, (sp.Tuple, sp.MatrixBase)) else [v]
        for k in range(8):
            q = list(parts)
            i = rng.randrange(len(q))
            q[i] = [q[i] + sp.Rational(1, 10**6) * x * y, -q[i] if q[i] != 0 else x, q[i] + y, q[i] * sp.Rational(1001, 1000) + sp.Rational(1, 999) * x][k % 4]
            bad = sp.Tuple(*q) if isinstance(v, sp.Tuple) else sp.ImmutableMatrix(*v.shape, q) if isinstance(v, sp.MatrixBase) else q[0]
            if p.data.get('at'):
                bad = bad.subs({x: 3, y: 4})
            assert c.check(Answer(bad, 'vector')).level != 'yes', (t, bad)
            refused += 1
    p = read('potential([y, -x])')
    c = TYPES['vector'].checker(p)
    assert c.check(Answer(sp.EmptySet, 'vector')).level == 'yes' and c.check(Answer(x * y, 'vector')).level != 'yes'
    assert TYPES['vector'].checker(read('potential([y, x])')).check(Answer(sp.EmptySet, 'vector')).level != 'yes'
    for t, good, bad in (('potential([1/(x-y), -1/(x-y)])', sp.log(x - y), sp.log(x - y) + x / 10**6),     # a log with its cut, poles
                         ('potential([2*x*y/(1+x^2*y), x^2/(1+x^2*y)])', sp.log(1 + x**2 * y), sp.log(1 + x**2 * y) + y / 1000),
                         ('potential([1/y-y/x^2, 1/x-x/y^2])', x / y + y / x, x / y + 2 * y / x)):
        c = TYPES['vector'].checker(read(t))                 # the circle of Cauchy's integral may meet a pole or a cut: such places are skipped
        assert c.check(Answer(good, 'vector')).level == 'yes' and c.check(Answer(bad, 'vector')).level != 'yes', t
        assert solve(read(t), 30)['verdict'].level in ('yes', 'twice'), t
    p = read('potential([-y/(x^2+y^2), x/(x^2+y^2)])')
    assert 'no potential on the whole plane' in TYPES['vector'].checker(p).check(Answer(engine.value(p.data), 'vector')).note
    print('vector: %d wrong answers refused' % refused)


# letters: every case with its condition
LETTERS = [('a*x^2+b*y^2, [x,y], x^2+y^2=1', {'a > b', 'a < b', 'a = b'}), ('x^2-a*x, x, 0<=x<=1', {'a < 1', 'a > 1, a < 2', 'a > 2', 'a = 1'}), ('a*x^2+y^2) for (a real', {'a > 0', 'a < 0', 'a = 0'}), ('a*x+b*y, [x,y], x^2+y^2=1', {''})]


# answers worked out by hand: with the scale factors, or by writing the field with x, y, z
COORDS = [('grad(r^2*cos(phi), cylindrical)', '[2*r*cos(phi), -r*sin(phi), 0]'), ('grad(z*r, cylindrical)', '[z, 0, r]'), ('div([r,0,0], cylindrical)', '2'), ('div([r^2,0,0], spherical)', '4*r'),
          ('div([1/r^2,0,0], spherical)', '0'), ('div([1/r,0,0], cylindrical)', '0'), ('div([0,sin(theta),0], spherical)', '2*cos(theta)/r'), ('curl([0,r,0], cylindrical)', '[0,0,2]'), ('curl([0,1/r,0], cylindrical)', '[0,0,0]'),
          ('curl([0,0,r*sin(theta)], spherical)', '[2*cos(theta), -2*sin(theta), 0]'), ('curl([0,0,r], cylindrical)', '[0,-1,0]'), ('laplacian(1/r, spherical)', '0'), ('laplacian(log(r), cylindrical)', '0'),
          ('laplacian(r^n*cos(n*phi), polar)', '0'), ('laplacian(r*cos(theta), spherical)', '0'), ('laplacian(r^2, spherical)', '6'), ('laplacian(r^2, cylindrical)', '4'), ('laplacian(exp(-k*r)/r, spherical)', 'k^2*exp(-k*r)/r'),
          ('curl([0, r^2], polar)', '3*r'), ('grad(cos(theta)/r^2, spherical)', '[-2*cos(theta)/r^3, -sin(theta)/r^3, 0]'), ('grad(R*cos(u), [R,u,w], spherical in spherical)', None), ('grad(s*sin(t), [s,t], polar coordinates)', '[sin(t), cos(t)]')]


def test_coordinates():
    from gr import plain
    from gr.worked import worked
    refused = n = 0
    for t, want in COORDS:
        if want is None:
            try:
                read(t)
            except Bad:
                continue
            raise AssertionError(t)
        p = read(t)
        v, c = engine.value(p.data), TYPES['vector'].checker(p)
        own = {s.name: s for s in p.letters + p.data['xs']}
        W = vector.components(want) or [plain.read(want)]
        W = [w.xreplace({s: own.get(s.name, s) for s in w.free_symbols}) for w in W]
        G = list(v) if isinstance(v, sp.Tuple) else [v]
        assert len(G) == len(W) and all(sp.simplify(a - b) == 0 for a, b in zip(G, W)), (t, v)
        w = c.check(Answer(v, 'vector'))
        assert w.level == 'yes' and c.confirm(w).level == 'twice', (t, w)
        assert worked(p, Answer(v, 'vector')), t
        n += 1
        flat = engine.value({k: q for k, q in p.data.items() if k != 'coords'})       # as if the coordinates were x, y, z
        bad = [flat] if sp.simplify(sp.Matrix(flat if isinstance(flat, sp.Tuple) else [flat]) - sp.Matrix(G)) != sp.zeros(len(G), 1) else []
        bad += [sp.Tuple(*[-z for z in v]) if isinstance(v, sp.Tuple) else -v] if any(z != 0 for z in G) else []
        bad += [sp.Tuple(*[z + p.data['xs'][0] / 1000 for z in v]) if isinstance(v, sp.Tuple) else v + p.data['xs'][0] / 1000]
        for b in bad:
            assert c.check(Answer(b, 'vector')).level != 'yes', (t, b)
            refused += 1
    for t in ('potential([r, 0], polar)', 'grad(r, [r, phi], spherical)', 'div([r,0], spherical)', 'hessian(r, polar)'):
        try:
            read(t)
        except Bad:
            continue
        raise AssertionError(t)
    print('vector: %d answers in other coordinates, %d wrong ones refused' % (n, refused))


def test_letters():
    from gr import scope
    from gr.extrema import answers
    n = 0
    for t, want in LETTERS:
        todo, seen = ['extrema(%s)' % t if ') for (' not in t else 'extrema(' + t.replace(') for (', ') for ')], set()
        while todo:
            p = read(todo.pop())
            A = list(answers(p))
            c = TYPES['extrema'].checker(p)
            assert A and c.check(A[0]).level == 'yes', (p.latex(), c.trouble)
            name = ', '.join(sp.sstr(q) for q in A[0].conditions)
            if not n or not seen:
                O = scope.outside(p, A[0])
                seen |= {name} | {o['when'].replace(',\\ ', ', ') for o in O}
                todo += [o['text'] for o in O]
                for o in O:                                  # the answer of one case is wrong in another
                    q = read(o['text'])
                    assert TYPES['extrema'].checker(q).check(Answer(A[0].value, 'critical')).level != 'yes', o
            n += 1
        assert seen == want, (t, seen)
    print('vector: %d cases for letters' % n)


def wanted(t, env):
    out = []
    for q in filter(None, (s.split() for s in t.split(';'))):
        out.append((q[0], sp.sympify(q[1].replace('^', '**'), env), tuple(sp.sympify(s, env) for s in q[2].split(','))))
    return out


def test_extrema():
    refused = 0
    for t, want in POINTS:
        p = read('extrema(%s)' % t)
        A = list(X.answers(p))
        if want is None:
            continue
        rows = X.listed(A[0].value)
        W = wanted(want, {**{s.name: s for s in p.letters}, 'k': X.EVERY})
        eq = lambda a, b: a[0] == b[0] and sp.simplify(a[1] - b[1]) == 0 and all(sp.simplify(i - j) == 0 for i, j in zip(a[2], b[2]))
        assert len(rows) == len(W) and all(any(eq(a, b) for b in rows) for a in W), (t, rows)
        c = TYPES['extrema'].checker(p)
        assert c.check(A[0]).level == 'yes', (t, c.check(A[0]).reason)
        T = list(A[0].value)
        damaged = [sp.Tuple(*(T[:i] + T[i + 1:])) for i in range(len(T))]
        damaged += [sp.Tuple(*(T[:i] + [sp.Tuple(q[0], q[1] + sp.Rational(1, 1000), q[2])] + T[i + 1:])) for i, q in enumerate(T)]
        damaged += [sp.Tuple(*(T[:i] + [sp.Tuple(sp.Symbol('min' if str(q[0]) != 'min' else 'max'), q[1], q[2])] + T[i + 1:])) for i, q in enumerate(T)]
        damaged += [sp.Tuple(*(T[:i] + [sp.Tuple(q[0], q[1], sp.Tuple(q[2][0] + sp.Rational(1, 100), *q[2][1:]))] + T[i + 1:])) for i, q in enumerate(T)]
        for k, b in enumerate(damaged):
            if k < len(T) and (A[0].steps or p.data['eqs'] and not p.data['ins'] and not X.Place(p, X.samples(p, 1)[0]).bounded()):
                continue                                     # a missing point cannot be noticed there
            assert c.check(Answer(b, 'critical', steps=A[0].steps)).level != 'yes', (t, b)
            refused += 1
    for t, points, curves in CURVES:
        p = read('extrema(%s)' % t)
        A = next(X.answers(p))
        rows = X.listed(A.value)
        have = [sp.expand(at.lhs - at.rhs) for _, _, at in rows if isinstance(at, sp.Eq)]
        real = {s: r for s in (x, y, z) for r in p.data['xs'] if r.name == s.name}
        need = [sp.sympify(q.replace('^', '**')).xreplace(real) for q in curves]
        assert len(rows) - len(have) == points and len(have) == len(need) and all(q in have for q in need), (t, rows)
        c = TYPES['extrema'].checker(p)
        assert c.check(A).level == 'yes', t
        if p.data['ins']:
            for q in A.value:
                assert c.check(Answer(sp.Tuple(*[s for s in A.value if s != q]), 'critical')).level != 'yes', (t, q)
                refused += 1
    print('vector: %d problems with extrema, %d wrong answers refused' % (len(POINTS) + len(CURVES), refused))


def test_integrals():
    """The integrand handed on agrees with the field, and a changed one is refused."""
    warnings.filterwarnings('ignore')
    for t, want in INNER:
        if want is None:
            p = read(t)
            assert p.data.get('edge'), t
            continue
        p = read(t)
        q = p.data['inner']
        assert vector.agrees(p) == '', t
        c = TYPES[q.type].checker(q)
        v = c.check(Answer(sp.sympify(want), 'sympy'))
        assert v.level == 'yes', (t, v)
        assert c.check(Answer(-sp.sympify(want), 'sympy')).level != 'yes', t
        p.data['G'] = p.data['G'] + sp.Rational(1, 1000)
        assert vector.agrees(p), t
    print('vector: %d line and surface integrals' % len(INNER))


if __name__ == '__main__':
    test_read()
    test_fields()
    test_extrema()
    test_letters()
    test_integrals()

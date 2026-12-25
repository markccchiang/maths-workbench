"""Random problems for vector calculus and for largest and smallest values, against results that do not come from the solver:
a brute-force search with ordinary decimals for extrema, and fields made from a known potential; flux and circulation are compared with
the integral over the edge, piece by piece.   test_random_vector.py [how many] [seed]"""
import itertools
import math
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sympy as sp  # noqa: E402
from gr import extrema as X  # noqa: E402
from gr.clock import TimeUp, limit  # noqa: E402
from gr.engines.vector import value  # noqa: E402
from gr.problem import Answer, TYPES  # noqa: E402
from gr.reader import read  # noqa: E402

ENV = dict(abs=abs, sin=math.sin, cos=math.cos, exp=math.exp, sqrt=math.sqrt)


def poly(rng, n=2, deg=3, terms=4, corner=False):
    out = []
    for _ in range(terms):
        e = [rng.randint(0, deg) for _ in range(n)]
        while not 0 < sum(e) <= deg:
            e = [rng.randint(0, deg) for _ in range(n)]
        m = '*'.join('%s^%d' % (v, k) for v, k in zip('xyz', e) if k)
        out.append('%+d*%s' % (rng.choice([-3, -2, -1, 1, 2, 3]), m))
    if corner:
        out.append('%+d*abs(%s%+d)' % (rng.choice([-2, -1, 1, 2, 3]), rng.choice(['x', 'y', 'x+y', 'x-y', '2*x-y'][:5 if n > 1 else 1]), rng.randint(-1, 1)))
    return ''.join(out).lstrip('+')


def region(rng):
    """(text of the conditions, a test, a box)"""
    k = rng.randrange(4)
    if k == 0:
        a, b, c, d = rng.randint(-2, 0), rng.randint(1, 2), rng.randint(-2, 0), rng.randint(1, 3)
        return '%d<=x<=%d, %d<=y<=%d' % (a, b, c, d)
    if k == 1:
        return 'x^2+y^2<=%d' % rng.choice([1, 2, 4])
    if k == 2:
        return 'x>=0, y>=0, %d*x+%d*y<=%d' % (rng.randint(1, 3), rng.randint(1, 3), rng.randint(2, 6))
    return 'x^2<=y, y<=%d' % rng.choice([1, 2, 4])


def brute(f, cond):
    """The largest and smallest value over a grid, then over finer and finer grids around the best places."""
    F = compile(f.replace('^', '**'), 'f', 'eval')
    C = [compile(c.strip().replace('^', '**'), 'c', 'eval') for c in cond.split(',')]
    g = lambda x, y: eval(F, ENV, dict(x=x, y=y))
    # points of the edges: each condition as an equation is reached by halving towards the edge
    ok = lambda x, y: all(eval(c, ENV, dict(x=x, y=y)) for c in C)
    inside = [(i / 20, j / 20) for i in range(-50, 131) for j in range(-50, 131) if ok(i / 20, j / 20)]      # every region lies in here
    out = []
    for s in (1, -1):
        order = sorted(inside, key=lambda t: -s * g(*t))
        best = order[:1] + order[10:100:15]
        top = -math.inf
        for t in best:
            y, w = s * g(*t), .06
            for _ in range(400):
                if w < 1e-10:
                    break
                moved, old = False, y
                for k in range(48):
                    a = 2 * math.pi * k / 48 + w
                    for r in (w, w / 3):
                        q = (t[0] + r * math.cos(a), t[1] + r * math.sin(a))
                        if ok(*q) and s * g(*q) > y:
                            y, t, moved = s * g(*q), q, True
                if not moved or y - old < w * 1e-2:              # tiny steps along an edge would never end
                    w /= 2.2
            top = max(top, y)
        out.append(s * top)
    return out


def belongs(f, cond, y, at):
    if isinstance(at, sp.Eq):
        return True                                          # a whole curve: its value is compared with the search only
    E = dict(x=float(at[0]), y=float(at[1]))
    ok = all(all(eval('%s - (%s)' % ((b, a) if '<' in c else (a, b)), ENV, E) > -1e-9 for a, b in zip(q, q[1:]))
             for c in cond.replace('^', '**').split(',') for q in [c.strip().replace('>=', '<=').split('<=')] for c in [c])
    return ok and abs(eval(f.replace('^', '**'), ENV, E) - float(y)) < 1e-9 * (1 + abs(float(y)))


def get(t, seconds=40):
    p = read(t)
    try:
        with limit(seconds):
            A = X.work(p)[0]
    except X.Cannot as z:
        return p, None, str(z)
    except TimeUp:
        return p, None, 'time'
    return p, Answer(X.value(A[0]), 'critical', steps=[X.Note(z) for z in A[1]]), ''


def test_regions(n=12, seed=1, show=False):
    rng, right, none = random.Random(seed), 0, []
    for i in range(n):
        f, cond = poly(rng, terms=rng.randint(2, 4), corner=rng.random() < .35), region(rng)
        t = 'extrema(%s, [x,y], %s)' % (f, cond)
        p, a, z = get(t)
        if a is None:
            none.append((t, z))
            continue
        v = TYPES['extrema'].checker(p).check(a)
        big, small = brute(f, cond)
        mine = {k: float(y) for k, y, _ in X.listed(a.value)}
        # each point lies in the region and has the value given, and nothing the search found is better
        same = {'max', 'min'} <= set(mine) and mine['max'] > big - 1e-6 * (1 + abs(big)) and mine['min'] < small + 1e-6 * (1 + abs(small)) and all(belongs(f, cond, y, at) for _, y, at in X.listed(a.value))
        assert same or v.level != 'yes', ('WRONG but accepted', t, mine, big, small)
        assert v.level != 'yes' or same
        if same and v.level == 'yes':
            right += 1
        else:
            none.append((t, 'right' if same else 'wrong', v.reason, mine, big, small))
    print('random: %d of %d regions right, %d without an answer, none wrong' % (right, n, len(none)))
    if show:
        print(*none, sep='\n')
    return right


def local(f, n):
    """Strict local maxima and minima of f on -4 <= x, y <= 4 by a grid and by walking."""
    F = compile(f.replace('^', '**'), 'f', 'eval')
    g = (lambda x, y=0.: eval(F, ENV, dict(x=x, y=y)))
    N = 80
    G = {(i, j): g(i / 20 + .0013, j / 20 + .0017) for i in range(-N, N + 1) for j in (range(-N, N + 1) if n > 1 else (0,))}
    step = [q for q in itertools.product((-1, 0, 1), (-1, 0, 1) if n > 1 else (0,)) if any(q)]
    out = []
    for (i, j), v in G.items():
        V = [G.get((i + a, j + b)) for a, b in step]
        if None in V:
            continue
        for k, s in (('max', 1), ('min', -1)):
            if all(s * v > s * u for u in V):
                t, w, y = (i / 20 + .0013, j / 20 + .0017), .03, s * v
                while w > 1e-9 and max(map(abs, t)) < 5:
                    moved = False
                    for m in range(40 if n > 1 else 2):
                        q = (t[0] + w * math.cos(math.pi * m / (20 if n > 1 else 1) + w), t[1] + w * math.sin(math.pi * m / 20 + w) * (n > 1))
                        if s * g(*q) > y:
                            y, t, moved = s * g(*q), q, True
                    if not moved:
                        w /= 2
                if max(map(abs, t)) < 4 and not any(k == q[0] and max(abs(a - b) for a, b in zip(t, q[2])) < 1e-2 for q in out):
                    out.append((k, s * y, t[:n]))
    return out


def test_points(n=12, seed=2, show=False):
    rng, right, none = random.Random(seed), 0, []
    for i in range(n):
        m = rng.choice([1, 2, 2])
        f = poly(rng, m, rng.choice([2, 3, 4]), rng.randint(2, 4), rng.random() < .35)
        t = 'extrema(%s, [%s])' % (f, 'x,y'[:2 * m - 1])
        p, a, z = get(t)
        if a is None:
            none.append((t, z))
            continue
        v = TYPES['extrema'].checker(p).check(a)
        rows = [(k, float(y), at if isinstance(at, sp.Eq) else tuple(float(q) for q in at)) for k, y, at in X.listed(a.value)]
        L = local(f, m)
        curve = any(isinstance(r[2], sp.Eq) for r in rows)
        near = lambda q, r: q[0] == r[0] and abs(q[1] - r[1]) < 1e-5 * (1 + abs(q[1])) and max(abs(a - b) for a, b in zip(q[2], r[2])) < 2e-2
        # on a ridge the walk can stop a little too early: an answer close by that is better still is the same place
        better = lambda q, r: q[0] == r[0] and (r[1] - q[1]) * (1 if q[0] == 'max' else -1) >= 0 and abs(q[1] - r[1]) < 1e-2 and max(abs(a - b) for a, b in zip(q[2], r[2])) < .1
        lost = [q for q in L if not any(near(q, r) or better(q, r) for r in rows if not isinstance(r[2], sp.Eq))] if not curve else []
        more = [r for r in rows if r[0] in ('max', 'min') and not isinstance(r[2], sp.Eq) and max(map(abs, r[2])) < 3.9 and not any(near(q, r) or better(q, r) for q in L)]
        assert not (lost or more) or v.level != 'yes' or len(more) == 1 and flat(f, more[0]), ('WRONG but accepted', t, rows, lost, more)
        if v.level == 'yes':
            right += 1
        else:
            none.append((t, v.reason, rows, L))
    print('random: %d of %d functions right, %d without an answer, none wrong' % (right, n, len(none)))
    if show:
        print(*none, sep='\n')
    return right


def flat(f, r):
    """A very flat extremum may hide between the points of the grid: is it higher or lower than everything around it?"""
    F = compile(f.replace('^', '**'), 'f', 'eval')
    g = (lambda x, y=0.: eval(F, ENV, dict(x=x, y=y)))
    s, n = 1 if r[0] == 'max' else -1, len(r[2])
    for w in (.05, .02, .005):
        for k in range(720 if n > 1 else 2):
            a = math.pi * k / (360 if n > 1 else 1)
            q = (r[2][0] + w * math.cos(a),) + ((r[2][1] + w * math.sin(a),) if n > 1 else ())
            if s * g(*q) > s * r[1] + 1e-13:
                return False
    return True


def test_fields(n=20, seed=3):
    """A field made from a potential gives it back; changed in one term it has none; curl grad = 0 and div curl = 0."""
    rng = random.Random(seed)
    xs = sp.symbols('x y z')
    for i in range(n):
        k = rng.choice([2, 3])
        phi = sp.sympify(poly(rng, k, 4, 3).replace('^', '**')) + rng.choice([0, 1, 2]) * sp.sin(xs[0] * xs[1]) + rng.choice([0, 1]) * sp.exp(xs[k - 1])
        F = [sp.diff(phi, v) for v in xs[:k]]
        w = lambda G: '[%s]' % ', '.join(sp.sstr(g).replace('**', '^') for g in G)
        p = read('potential(%s)' % w(F))
        v = value(p.data)
        assert v != sp.EmptySet and all(sp.simplify(sp.diff(v - phi, s)) == 0 for s in xs[:k]), (F, v)
        c = TYPES['vector'].checker(p)
        assert c.check(Answer(v, 'vector')).level == 'yes', F
        G = [F[0] + xs[1] ** 2 * xs[0] + xs[1]] + F[1:]
        p = read('potential(%s)' % w(G))
        assert value(p.data) == sp.EmptySet and TYPES['vector'].checker(p).check(Answer(sp.EmptySet, 'vector')).level == 'yes', G
        if k == 3:
            H = [sp.sympify(poly(rng, 3, 3, 3).replace('^', '**')) for _ in range(3)]
            C = value(read('curl(%s)' % w(H)).data)
            assert sp.expand(value(read('div(%s)' % w(C)).data)) == 0
            assert all(sp.expand(q) == 0 for q in value(read('curl(%s)' % w(F)).data))
    print('random: %d fields' % n)


def test_edges(n=6, seed=4):
    """Flux out of a box and circulation round a triangle: the integrand the solver makes, against the sum over the faces or sides."""
    rng = random.Random(seed)
    x, y, z, t = sp.symbols('x y z t')
    for i in range(n):
        F = [sp.sympify(poly(rng, 3, 3, 3).replace('^', '**')) for _ in range(3)]
        a, b, c = (rng.randint(1, 3) for _ in range(3))
        p = read('flux([%s], 0<x<%d, 0<y<%d, 0<z<%d)' % (', '.join(sp.sstr(f).replace('**', '^') for f in F), a, b, c))
        back = lambda e: e.xreplace({s: sp.Symbol(s.name) for s in e.free_symbols})
        mine = sp.integrate(back(p.data['G']), (x, 0, a), (y, 0, b), (z, 0, c))
        faces = sum(sp.integrate(f.subs(v, top) - f.subs(v, 0), *[(s, 0, m) for s, m in ((x, a), (y, b), (z, c)) if s != v]) for f, v, top in zip(F, (x, y, z), (a, b, c)))
        assert sp.simplify(mine - faces) == 0, F
        P = [sp.sympify(poly(rng, 2, 3, 3).replace('^', '**')) for _ in range(2)]
        p = read('circulation([%s], x>0, y>0, %d*x+%d*y<%d)' % (', '.join(sp.sstr(f).replace('**', '^') for f in P), b, a, a * b))
        mine = sp.integrate(back(p.data['G']), (y, 0, b - sp.Rational(b, a) * x), (x, 0, a))
        sides = 0
        for q, r in (((0, 0), (a, 0)), ((a, 0), (0, b)), ((0, b), (0, 0))):
            C = [u + t * (v - u) for u, v in zip(q, r)]
            L = read('lineint([%s], [%s], t, 0, 1)' % (', '.join(sp.sstr(f).replace('**', '^') for f in P), ', '.join(map(str, C))))
            sides += sp.integrate(back(L.data['G']), (t, 0, 1))
        assert sp.simplify(mine - sides) == 0, P
    print('random: %d boxes and triangles' % n)


if __name__ == '__main__':
    n, seed = int(sys.argv[1]) if len(sys.argv) > 1 else 12, int(sys.argv[2]) if len(sys.argv) > 2 else 1
    which = sys.argv[3:] or ['regions', 'points', 'fields', 'edges']
    for w in which:
        globals()['test_' + w](*((n, seed, True) if w in ('regions', 'points') else (n, seed)))

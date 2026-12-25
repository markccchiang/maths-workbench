"""Tests for formulas with integrals over curves, surfaces and bodies, and for statements about largest and smallest values.

    integral: surface(F, edge(V)) = volume(div(F), V)
        The fields are random, and so are the curve, the surface, the body and the plane region: bent images of an interval, a square and a cube.
        line, length, surface and area are added up as their definitions say, over ever smaller pieces, without any derivative of the place. volume, plane and the
        integrals over the parameters, overt(...) and overuv(...), use Gauss's rule. So both sides are never the same calculation.

    rule: CONDITION, CONDITION => minimum                          (or maximum, or saddle)
        for random functions of x and y that have a flat point: wherever the conditions hold, the function is looked at all round the point.

    extremum: grad(f) = 0            extremum: grad(f) = l*grad(g) with g = 0
        at the lowest point of a random function, or the lowest on a random closed surface g = 0, found by trying points only.
"""
import ast
import math
import random

import sympy as sp

from .formulas import COMPARE, MEETS, SCALARS, VECTORS, X, Wrong, World, sides, tex, tree, walk

H = 2e-3
GAUSS = None
NEAR = 1e-6


def nodes(n=10):
    """Gauss's rule on 0..1."""
    global GAUSS
    if GAUSS is None:
        out = []
        for x in sp.Poly(sp.legendre(n, sp.Symbol('x'))).nroots(n=25):
            d = sp.legendre(n - 1, x) * n / (1 - x * x)        # the derivative at a root
            out.append((float((1 + x) / 2), float(1 / ((1 - x * x) * d * d))))
        GAUSS = out
    return GAUSS


def bent(rng, inputs, size):
    """A smooth, slightly bent copy of the unit interval, square or cube in space."""
    A = [[(1.6 if i == j else 0) + rng.uniform(-.35, .35) for j in range(inputs)] for i in range(3)]
    W = [[rng.uniform(-2, 2) for _ in range(inputs)] + [rng.uniform(0, 6), size * rng.uniform(.08, .2)] for _ in range(3)]
    O = [rng.uniform(-.8, .2) for _ in range(3)]

    def at(*u):
        return [o + sum(a * b for a, b in zip(row, u)) + w[-1] * math.sin(sum(a * b for a, b in zip(w, u)) + w[-2]) for o, row, w in zip(O, A, W)]
    return at


def slope(g, u, i):
    """Derivative of the place g(*u) in its i-th parameter."""
    def p(k):
        v = list(u)
        v[i] += k * H
        return g(*v)
    return [(8 * (b - c) - (a - d)) / (12 * H) for a, b, c, d in zip(p(2), p(1), p(-1), p(-2))]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def limit(f, start, levels):
    """The limit of f(n) for n = start, 2 start, ...; its error is a series in 1/n^2."""
    T = []
    for k in range(levels):
        row = [f(start * 2**k)]
        for j in range(1, k + 1):
            row.append(row[-1] + (row[-1] - T[-1][j - 1]) / (4**j - 1))
        T.append(row)
    return T[-1][-1]


class Scene(World):
    """Random fields and places, worked out with ordinary numbers."""

    def __init__(s, seed):
        super().__init__(seed)
        s.num = {k: float(v) for k, v in s.num.items()}
        s.c = [float(v) for v in s.c]
        s.curve, s.patch, s.body = bent(s.rng, 1, 1.5), bent(s.rng, 2, 1), bent(s.rng, 3, .6)
        flat = bent(s.rng, 2, 1)
        s.flat = lambda u, v: flat(u, v)[:2] + [0.0]
        s.param = None

    def look(s, e, p):
        if e not in s.fast:
            s.fast[e] = sp.lambdify(X, e, 'math')
        return s.fast[e](*p)

    def value(s, t, p):
        k, P = t[1], t[2:]
        if k == 'number':
            return float(P[0])
        if k == 'along it':
            g, u = s.param
            return slope(g, u, {'rt': 0, 'ru': 0, 'rv': 1}[P[0]])
        if k == 'end':
            return s.look(s.at[P[0]], s.curve(0.0 if P[1] == 'A' else 1.0))
        if k == 'over':
            return s.over(*P)
        if k == 'overt':
            return sum(w * s.on(P[0], s.curve, (u,)) for u, w in s.fine(1))
        if k == 'overuv':
            return sum(w * z * s.on(P[0], s.patch, (u, v)) for u, w in s.fine(1) for v, z in s.fine(1))
        if k in ('grad', 'div', 'curl', 'along', 'laplacian'):
            def step(i):
                def q(n):
                    v = list(p)
                    v[i] += n * H
                    r = s.value(P[-1], v)
                    return r if isinstance(r, list) else [r]
                return [(8 * (b - c) - (a - d)) / (12 * H) for a, b, c, d in zip(q(2), q(1), q(-1), q(-2))]
            if k == 'laplacian':
                def q(i, n):
                    v = list(p)
                    v[i] += n * 5 * H
                    return s.value(P[0], v)
                if P[0][0] != 's':
                    raise Wrong('the Laplacian of a vector field is not used in integrals here')
                return sum((-q(i, 2) + 16 * q(i, 1) - 30 * q(i, 0) + 16 * q(i, -1) - q(i, -2)) / (12 * (5 * H)**2) for i in range(3))
            D = [step(i) for i in range(3)]
            if k == 'grad':
                return [d[0] for d in D]
            if k == 'div':
                return sum(D[i][i] for i in range(3))
            if k == 'curl':
                return [D[1][2] - D[2][1], D[2][0] - D[0][2], D[0][1] - D[1][0]]
            A = s.value(P[0], p)
            out = [sum(A[i] * D[i][j] for i in range(3)) for j in range(len(D[0]))]
            return out if len(out) > 1 else out[0]
        if k == 'norm':
            return math.sqrt(sum(u * u for u in s.value(P[0], p)))
        return super().value(t, p)

    def on(s, t, g, u):
        s.param = (g, u)
        return s.value(t, g(*u))

    def fine(s, parts):
        return [((j + x) / parts, w / parts) for j in range(parts) for x, w in nodes()]

    # sums over small pieces, as in the definitions
    def along(s, a, op, g):
        def total(n):
            P, out = [g(k / n) for k in range(n + 1)], 0.0
            for k in range(n):
                d = [v - u for u, v in zip(P[k], P[k + 1])]
                f = s.value(a, g((k + .5) / n))
                out += sum(u * v for u, v in zip(f, d)) if op == 'line' else f * math.sqrt(sum(u * u for u in d))
            return out
        return limit(total, 8, 6)

    def across(s, a, op, g):
        def total(n):
            P, out = [[g(i / n, j / n) for j in range(n + 1)] for i in range(n + 1)], 0.0
            for i in range(n):
                for j in range(n):
                    x, y, z, w = P[i][j], P[i + 1][j], P[i + 1][j + 1], P[i][j + 1]
                    N = cross([p - q for p, q in zip(z, x)], [p - q for p, q in zip(w, y)])       # twice the area, from the diagonals
                    f = s.value(a, g((i + .5) / n, (j + .5) / n))
                    out += (sum(p * q for p, q in zip(f, N)) if op == 'surface' else f * math.sqrt(sum(p * p for p in N))) / 2
            return out
        return limit(total, 4, 4)

    def over(s, op, a, where):
        kind, name, edge = where
        if op == 'volume':
            J = lambda *u: (lambda A, B, C: sum(p * q for p, q in zip(A, cross(B, C))))(*[slope(s.body, u, i) for i in range(3)])
            F = s.fine(1)
            return sum(w1 * w2 * w3 * s.value(a, s.body(u, v, w)) * J(u, v, w) for u, w1 in F for v, w2 in F for w, w3 in F)
        if op == 'plane':
            return sum(p * q * s.value(a, s.flat(u, v)) * cross(slope(s.flat, (u, v), 0), slope(s.flat, (u, v), 1))[2] for u, p in s.fine(1) for v, q in s.fine(1))
        if op in ('line', 'length'):
            if not edge:
                return s.along(a, op, s.curve)
            g = s.patch if name == 'S' else s.flat
            return sum(s.along(a, op, h) for h in (lambda t: g(t, 0.0), lambda t: g(1.0, t), lambda t: g(1 - t, 1.0), lambda t: g(0.0, 1 - t)))
        if not edge:
            return s.across(a, op, s.patch)
        b = s.body
        return sum(s.across(a, op, h) for h in (lambda u, v: b(v, u, 0.0), lambda u, v: b(u, v, 1.0), lambda u, v: b(u, 0.0, v), lambda u, v: b(v, 1.0, u), lambda u, v: b(0.0, v, u), lambda u, v: b(1.0, u, v)))


def integral(text, fails=None, seed=1, scenes=2):
    """Test a formula with integrals; returns its LaTeX and no conditions."""
    l, r, when = sides(text)
    if when or fails:
        raise Wrong('a formula with integrals takes no conditions here; say them in the note:  %s' % text)
    A, B = tree(l), tree(r)
    if A[0] != 's' or B[0] != 's':
        raise Wrong('both sides must be numbers:  %s' % text)
    for k in range(scenes):
        W = Scene('%s %d' % (seed, k))
        a, b = W.value(A, [0.0] * 3), W.value(B, [0.0] * 3)
        if not abs(a - b) < NEAR * (1 + abs(a) + abs(b)):
            raise Wrong('the two sides are %.8g and %.8g:  %s' % (a, b, text))
    return '%s = %s' % (tex(A), tex(B)), []


# --- largest and smallest values

KINDS = {'minimum': 'local minimum', 'maximum': 'local maximum', 'saddle': 'saddle point'}


def rule(text, fails=None, seed=1, wanted=12):
    """Conditions at a flat point, and what it must then be."""
    left, arrow, what = text.partition('=>')
    what = what.strip()
    if not arrow or what not in KINDS or fails:
        raise Wrong('a rule is written  condition, condition => minimum, maximum or saddle:  %s' % text)
    C, depth, last = [], 0, 0
    for i, ch in enumerate(left + ','):
        depth += (ch in '([') - (ch in ')]')
        if ch == ',' and not depth:
            n = ast.parse(left[last:i].strip().replace('^', '**'), mode='eval').body
            if not isinstance(n, ast.Compare) or len(n.ops) != 1 or type(n.ops[0]) not in COMPARE:
                raise Wrong('cannot read the condition %s' % left[last:i])
            C.append((walk(n.left, text), type(n.ops[0]), walk(n.comparators[0], text)))
            last = i + 1
    rng, met = random.Random('rule %s' % seed), 0
    x, y, z = X
    for _ in range(400):
        q = [sp.Rational(rng.randint(-30, 30), 10) for _ in range(7)]
        f = q[0] * x**2 + q[1] * x * y + q[2] * y**2 + (q[3] * x**3 + q[4] * x**2 * y + q[5] * x * y**2 + q[6] * y**3) / 5
        W = World('rule')
        W.at = {'f': f}
        if abs(4 * q[0] * q[2] - q[1]**2) < sp.Rational(1, 2):
            continue
        at = [0, 0, 0]
        if not all(MEETS[how](W.value(a, at), W.value(b, at)) for a, how, b in C):
            continue
        met += 1
        R = [float(f.subs({x: sp.Float(math.cos(t / 20 * math.pi) * 1e-3), y: sp.Float(math.sin(t / 20 * math.pi) * 1e-3)})) for t in range(40)]
        real = 'minimum' if min(R) > 0 else 'maximum' if max(R) < 0 else 'saddle' if min(R) < 0 < max(R) else ''
        if real != what:
            raise Wrong('for %s the conditions hold, but the point is a %s:  %s' % (f, real or 'flat place', text))
        if met == wanted:
            break
    if met < wanted:
        raise Wrong('the conditions are met too rarely to test:  %s' % text)
    return r'%s \;\Rightarrow\; \text{%s}' % (r',\quad '.join('%s %s %s' % (tex(a), COMPARE[how], tex(b)) for a, how, b in C), KINDS[what]), []


def extremum(text, fails=None, seed=1, tries=3):
    """An equation that holds where a function is smallest, freely or on g = 0."""
    body, _, side = text.partition(' with ')
    if side.strip() not in ('', 'g = 0') or fails:
        raise Wrong('the only side condition here is  with g = 0:  %s' % text)
    l, r, when = sides(body)
    A, B = tree(l), tree(r)
    if not side and 'l*' in body:
        raise Wrong('a multiplier needs the side condition  with g = 0:  %s' % text)
    x, y, z = X
    for k in range(tries):
        rng = random.Random('%s %d' % (seed, k))
        q = lambda a=.3, b=1.5: sp.Rational(rng.randint(int(a * 100), int(b * 100)), 100)
        W = World('low %d' % k)
        W.at['f'] = q(1, 2) * (x - q())**2 + q(1, 2) * (y + q())**2 + q(1, 2) * (z - q())**2 + sp.sin(q() * x + q() * y - q() * z) / 3
        W.at['g'] = (x / q(.6, 1.4))**2 + (y / q(.6, 1.4))**2 + (z / q(.6, 1.4))**2 + x * y / 9 - 1
        f, g = (sp.lambdify(X, W.at[n], 'math') for n in 'fg')

        def out(p):                                           # the point of the surface g = 0 in the direction p
            a = math.sqrt(sum(u * u for u in p))
            v = [u / a for u in p]
            return [u / math.sqrt(g(*v) + 1) for u in v]
        best = out([rng.gauss(0, 1) for _ in X]) if side else [0.0] * 3
        low, step = f(*best), 1.0
        while step > 1e-10:                                   # only values are compared, no derivatives
            for _ in range(30):
                p = [u + step * rng.gauss(0, 1) for u in best]
                p = out(p) if side else p
                if f(*p) < low:
                    best, low = p, f(*p)
                    break
            else:
                step /= 1.6
        W.look = lambda e, p, _c={}: float(_c.setdefault(e, sp.lambdify(X, e, 'mpmath'))(*p))
        S = Scene('x')
        S.at, p = W.at, best
        u, v = (S.value(tree('grad(%s)' % n), p) for n in 'fg')
        S.num['l'] = sum(a * b for a, b in zip(u, v)) / sum(b * b for b in v)
        try:
            a, b = S.value(A, p), S.value(B, p)
        except KeyError as e:
            raise Wrong('the letter %s has no meaning here:  %s' % (e, text))
        a, b = (t if isinstance(t, list) else [t] * (len(a) if isinstance(a, list) else 1) for t in (a, b))
        if not max(abs(i - j) for i, j in zip(a, b)) < 1e-4:
            raise Wrong('at the lowest point the sides are %s and %s:  %s' % (['%.5g' % t for t in a], ['%.5g' % t for t in b], text))
    right = r'\mathbf{0}' if A[0] == 'v' and B[0] == 's' else tex(B)
    return '%s = %s%s' % (tex(A), right, r',\qquad g = 0' if side else ''), []

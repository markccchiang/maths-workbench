"""Pictures of differential equations: the direction field with solution curves, and the phase portrait with equilibria.

    field(y' = x - y)                        short lines with the slope at each place, and solutions
    field(y' = x - y, y(0)=1, y(0)=-2)       only the solutions through these points; [0,1] names a point too
    field([x' = y, y' = -sin(x)])            the plane of x and y: arrows, orbits with their direction, equilibria and their kinds
    field(y'' = -sin(y))                     the same with y and v = y'

The curves are followed along their length on the drawing, so a steep one is no harder than a flat one.
"""
import math
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numsolve import BAD
from ..problem import Problem
from .integral import _commas, _conditions
from .ode import equation, holder, translate

PX, PY = 644, 352                                            # as in maps.py
USE = "please type  field(y' = x - y)  or  field([x' = y, y' = -x]),  with points for solutions if you like, as in  field(y' = x - y, [0,1], [0,2])"
STEP, LONGEST, APART = 4., 2600., 46.                        # on the drawing


def read(t, body, words):
    P = [q.strip() for q in _commas(re.match(r'\s*\w+\s*\((.*)\)\s*$', body, re.S)[1]) if q.strip()]
    strip = lambda q: [z.strip() for z in _commas(q[1:-1])] if q[:1] == '[' and q[-1:] == ']' else None
    texts = strip(P[0]) or [P[0]]
    if any('=' not in q for q in texts):
        raise Bad(USE)
    names = list(dict.fromkeys(re.findall(r"(?<![A-Za-z])([A-Za-z])\s*'", ' '.join(texts))))
    if len(texts) != len(names) or len(names) > 2:
        raise Bad('the picture needs one equation, or two equations for two functions')
    letters = set(re.findall(r'(?<![A-Za-z])([A-Za-z])(?![A-Za-z(])', ' '.join(texts)))
    var = 't' if 'x' in names or 't' in letters and 'x' not in letters else 'x'
    for q in P[1:]:                                          # y(x) may be named
        g = re.fullmatch(r'([A-Za-z])\s*\(\s*([A-Za-z])\s*\)', q)
        if g and g[1] in names:
            var = g[2]
    if var in names:
        raise Bad('the function and its variable must be different letters')
    cs, _ = _conditions(words)
    given = {c.lhs: c.rhs for c in cs if isinstance(c, sp.Eq) and c.lhs.is_Symbol}
    E = []
    for q in texts:
        for f in names:
            q = translate(q, f, var)
        L, R = equation(q)
        E.append((L - R).subs(given))
    H = {(f, k): sp.Symbol(holder(f, k)) for f in names for k in range(4)}
    free = set().union(*(e.free_symbols for e in E))
    order = max(k for (f, k), s in H.items() if s in free)
    X = sp.Symbol(var)
    if order > 2 or order == 2 and len(names) == 2:
        raise Bad('the picture needs two equations with first derivatives, or one with the second derivative')
    tops = [H[f, order] for f in names]
    try:
        with limit(4):
            S = sp.solve(E, tops, dict=True)
    except (TimeUp, Exception):
        S = []
    if len(S) != 1 or set(S[0]) != set(tops):
        raise Bad("the derivatives could not be found from the equation; please type it as  y' = …")
    S = [sp.simplify(S[0][s]) if len(str(S[0][s])) > 60 else S[0][s] for s in tops]
    slopes = order == 1 and len(names) == 1
    if slopes:
        axes, keys = [X, sp.Symbol(names[0])], [None, (names[0], 0)]
        F = [sp.Integer(1), S[0].subs(H[names[0], 0], axes[1])]
    else:
        if any(e.has(X) for e in S):
            raise Bad('the picture of a system needs equations without %s' % var)
        if order == 2:
            v = next(c for c in 'vwpq' if c != names[0] and sp.Symbol(c) not in free)
            keys, axes = [(names[0], 0), (names[0], 1)], [sp.Symbol(names[0]), sp.Symbol(v)]
            S = [H[names[0], 1], S[0]]
        else:
            keys, axes = [(f, 0) for f in names], [sp.Symbol(f) for f in names]
        F = [e.subs({H[k]: a for k, a in zip(keys, axes)}) for e in S]
    other = sorted(set().union(*(e.free_symbols for e in F)) - set(axes), key=str)
    if other:
        raise Bad('the picture needs a number for %s; add it after for, as in  for %s=2' % (other[0], other[0]))

    def number(z):
        try:
            v = float(plain.read(z).subs(given))
        except (TypeError, ValueError):
            raise Bad('%s is not a number' % z)
        if not math.isfinite(v):
            raise Bad('%s is not a number' % z)
        return v
    ranges, points, half = {}, [], {}
    for q in P[1:]:
        l = strip(q)
        c = re.fullmatch(r"([A-Za-z])\s*('*)\s*\(([^()]*)\)\s*=\s*(.+)", q)
        if l and len(l) == 2:
            points.append((number(l[0]), number(l[1])))
        elif l and len(l) == 3 and sp.Symbol(l[0]) in axes:
            a, b = number(l[1]), number(l[2])
            if a >= b:
                raise Bad('the range must go from a smaller number to a larger one')
            ranges[sp.Symbol(l[0])] = (a, b)
        elif c and (c[1], len(c[2])) in keys:
            k = (c[1], len(c[2]))
            if slopes:
                points.append((number(c[3]), number(c[4])))
            else:                                            # x(0)=1, y(0)=2 make one point
                half[k] = number(c[4])
                if len(half) == 2:
                    points.append(tuple(half[j] for j in keys))
                    half = {}
        elif re.fullmatch(r'[A-Za-z]\s*\(\s*[A-Za-z]\s*\)', q) or l and all(re.fullmatch(r'[A-Za-z]\s*\(\s*[A-Za-z]\s*\)', z) for z in l):
            continue
        else:
            raise Bad(USE)
    if half:
        raise Bad('a starting point needs values for both functions')
    if len(points) > 12:
        raise Bad('at most 12 solutions, please')
    R = {a: sp.Symbol(a.name, real=True) for a in axes}
    return Problem('map', t, dict(E=[sp.sympify(e).xreplace(R) for e in F], xs=[R[a] for a in axes], ranges={R[a]: r for a, r in ranges.items()}, field=True,
                                  flow=dict(slopes=slopes, points=points, speed=order == 2, of=names[0])), [], [], [])


def show(p):
    d, w = p.data, p.data['flow']
    L = lambda e: sp.latex(e, ln_notation=True, inv_trig_style='full')
    x, y = d['xs']
    if w['slopes']:
        return "%s' = %s" % (L(y), L(d['E'][1]))
    if w['speed']:
        return r"%s'' = %s,\quad %s = %s'" % (L(x), L(d['E'][1]), L(y), L(x))
    return r"%s' = %s,\quad %s' = %s" % (L(x), L(d['E'][0]), L(y), L(d['E'][1]))


# --- curves

class Plane:
    """The field in the units of the drawing, with length 1."""

    def __init__(self, U, V, X, Y):
        self.U, self.V, self.X, self.Y = U, V, X, Y
        self.a, self.b = PX / (X[1] - X[0]), PY / (Y[1] - Y[0])

    def place(self, q):
        return (q[0] - self.X[0]) * self.a, (q[1] - self.Y[0]) * self.b

    def back(self, q):
        return q[0] / self.a + self.X[0], q[1] / self.b + self.Y[0]

    def slope(self, way):
        def f(s, q):
            x, y = self.back(q)
            u, v = self.U(x, y), self.V(x, y)
            if u is None or v is None:
                raise ValueError('no value')
            u, v = u * self.a, v * self.b
            n = math.hypot(u, v)
            if n < 1e-9:
                raise ValueError('it stands still')
            return [way * u / n, way * v / n]
        return f

    def go(self, f, q, h, deep=0):
        """h further along the curve: one step of Runge and Kutta against two half ones, cut up where they differ."""
        def one(q, h):
            add = lambda k, s: [q[0] + s * k[0], q[1] + s * k[1]]
            k1 = f(0, q)
            k2 = f(0, add(k1, h / 2))
            k3 = f(0, add(k2, h / 2))
            k4 = f(0, add(k3, h))
            if min(k1[0] * k[0] + k1[1] * k[1] for k in (k2, k3, k4)) < 0:
                return None                                  # it turns round at once: no way through
            return [c + h * (a + 2 * b + 2 * d + e) / 6 for c, a, b, d, e in zip(q, k1, k2, k3, k4)]
        a, b = one(q, h), one(q, h / 2)
        b = b and one(b, h / 2)
        if a and b and math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-4 * h:
            return [v + (v - u) / 15 for u, v in zip(a, b)]
        if deep > 5:
            raise ValueError('no way through')
        return self.go(f, self.go(f, q, h / 2, deep + 1), h / 2, deep + 1)

    def inside(self, q, more=0.):
        return -more <= q[0] <= PX + more and -more <= q[1] <= PY + more

    def half(self, start, way, still):
        """The curve from a point in one direction: (points on the drawing, did it come back?)"""
        f, q, out, far, been = self.slope(way), list(start), [tuple(start)], False, {}
        for k in range(int(LONGEST / STEP)):
            try:
                q = self.go(f, q, STEP)
                u, v = f(0, q)
            except BAD:
                break
            out.append(tuple(q))
            if not self.inside(q) or any(math.hypot(q[0] - a, q[1] - b) < 3 for a, b in still):
                break
            d = math.hypot(q[0] - start[0], q[1] - start[1])
            far = far or d > 4 * STEP
            if far and d < .75 * STEP:                       # an orbit that closes, to within its own step
                # a spiral comes back beside its start, a closed orbit to it: measure across the direction of travel
                if abs((q[0] - start[0]) * v - (q[1] - start[1]) * u) < .05:
                    return out[:-1] + [tuple(start)], True
            c = (int(q[0] // 2), int(q[1] // 2))             # a path that it has drawn before, as on the way to a closed orbit
            if c in been and k - been[c][0] > 12 and u * been[c][1] + v * been[c][2] > .99:
                break
            been.setdefault(c, (k, u, v))
        return out, False

    def curve(self, start, still):
        ahead, closed = self.half(start, 1, still)
        return ahead if closed else self.half(start, -1, still)[0][:0:-1] + ahead


def equilibria(E, xs, X, Y, F):
    """[(kind, x, y)] inside the window: zeros found by Newton's method from a grid, named by the eigenvalues there. None when they are not single points."""
    J = [[sp.diff(e, x) for x in xs] for e in E]
    try:
        D = [[sp.lambdify(xs, e, 'math') for e in row] for row in J]
    except Exception:
        return []
    U, V = F
    w, h = X[1] - X[0], Y[1] - Y[0]
    found = []
    for i in range(15):
        for j in range(9):
            x, y = X[0] + w * (i + .52) / 15, Y[0] + h * (j + .47) / 9
            try:
                for _ in range(40):
                    u, v = U(x, y), V(x, y)
                    (a, b), (c, d) = ([g(x, y) for g in row] for row in D)
                    k = a * d - b * c
                    dx, dy = (u * d - v * b) / k, (a * v - c * u) / k
                    x, y = x - dx, y - dy
                    if not (abs(x - X[0]) < 3 * w and abs(y - Y[0]) < 3 * h):
                        break
                    if abs(dx) < 1e-13 * w and abs(dy) < 1e-13 * h:
                        break
                else:
                    if abs(dx) > 1e-6 * w or abs(dy) > 1e-6 * h:
                        continue
            except (TypeError, NameError) + BAD:
                continue
            u, v = U(x, y), V(x, y)
            if u is None or v is None or not (X[0] <= x <= X[1] and Y[0] <= y <= Y[1]) or abs(u) + abs(v) > 1e-6:
                continue
            if all(math.hypot((x - q[1]) / w, (y - q[2]) / h) > 1e-5 for q in found):
                found.append((None, x, y))
                if len(found) > 24:
                    return None
    out = []
    linear = all(sp.diff(e, a, b) == 0 for e in E for a in xs for b in xs)
    for _, x, y in found:
        x, y = (0. if abs(z) < 1e-9 * s else z for z, s in ((x, w), (y, h)))
        try:
            (a, b), (c, d) = ([g(x, y) for g in row] for row in D)
        except (TypeError, NameError) + BAD:
            continue
        tr, det, big = a + d, a * d - b * c, (abs(a) + abs(b) + abs(c) + abs(d)) or 1
        side = 'stable' if tr < 0 else 'unstable'
        if abs(det) < 1e-5 * big**2:
            k = 'equilibrium'
        elif det < 0:
            k = 'saddle'
        elif abs(tr) < 1e-9 * big:
            k = 'centre' if linear else 'centre or spiral'    # the linear part alone does not settle it
        else:
            k = '%s %s' % (side, 'spiral' if tr * tr < 4 * det - 1e-9 * big**2 else 'node')
        out.append((k, x, y))
    return out


def why(E, xs, marks):
    """For each equilibrium its eigenvalues, as steps."""
    from ..worked import node
    from .stepwise import num
    L = lambda e: sp.latex(e, ln_notation=True)
    J = sp.Matrix([[sp.diff(e, x) for x in xs] for e in E])
    flat = not J.free_symbols
    out = [node(('The equations are linear, with the matrix' if flat else 'Close to an equilibrium the matrix of the partial derivatives decides:') + ' $A = %s$' % L(J))]
    word = dict(saddle='saddle point')
    for k, x, y in marks[:6]:
        A = [[float(e.subs(dict(zip(xs, (x, y))))) for e in J.row(i)] for i in (0, 1)]
        T, D = A[0][0] + A[1][1], A[0][0] * A[1][1] - A[0][1] * A[1][0]
        T, D = (0. if abs(z) < 1e-9 else z for z in (T, D))
        q = T * T / 4 - D
        l = (r'%s \pm %s\,i' % (num(T / 2, 4), num(math.sqrt(-q), 4)) if T else r'\pm %s\,i' % num(math.sqrt(-q), 4)) if q < -1e-12 else ',\\ '.join(num(0. if abs(z) < 1e-9 else z, 4) for z in (T / 2 + math.sqrt(max(q, 0)), T / 2 - math.sqrt(max(q, 0))))
        note = {'saddle': 'one is positive and one negative', 'centre': 'they are purely imaginary', 'centre or spiral': 'they are purely imaginary, and then the neglected terms decide', 'equilibrium': 'one of them is 0, and then the neglected terms decide'}.get(k)
        note = note or ('the real parts are ' + ('negative' if k.startswith('stable') else 'positive') + (', and they are not real: the orbits turn' if 'spiral' in k else ', and both are real'))
        out.append(node('At $(%s, %s)$: $\\operatorname{tr} A = %s$ and $\\det A = %s$, so $\\lambda = %s$. %s' % (num(x, 5), num(y, 5), num(T, 4), num(D, 4), l, note[0].upper() + note[1:]) + ('' if k == 'equilibrium' else ', so this is a %s' % word.get(k, k).replace('an unstable', 'unstable'))))
        out[-1]['t'] = out[-1]['t'].replace('is a unstable', 'is an unstable')
    return out


def spread(plane, still):
    """Solutions that fill the window evenly: the next one starts where there is most room."""
    grid = [(PX * (i + .5) / 23, PY * (j + .5) / 13) for i in range(23) for j in range(13)]
    room = {q: min([math.hypot(q[0] - a, q[1] - b) for a, b in still] + [60.]) for q in grid}
    out = []
    while len(out) < 16:
        q = max(room, key=lambda z: room[z])
        if room[q] < APART:
            break
        c = plane.curve(q, still)
        room[q] = 0
        if sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(c, c[1:])) < 30:
            continue
        out.append(c)
        for z in room:
            room[z] = min(room[z], min(math.hypot(z[0] - a, z[1] - b) for a, b in c[::3] + [c[-1]]))
    return out


def result(p, base):
    from .maps import Values, equal, picture
    d, w = p.data, p.data['flow']
    (x, y), R = d['xs'], d['ranges']
    far = 1.25 * max([2.4] + [abs(z) for q in w['points'] for z in q])
    X, Y = equal((-far, far), (-far, far)) if not w['slopes'] else ((-far, far), (-far, far))
    X, Y = R.get(x, X), R.get(y, Y)
    if any(not (X[0] <= a <= X[1] and Y[0] <= b <= Y[1]) for a, b in w['points']):
        return dict(base, state='none', reason='a starting point lies outside the part shown')
    U, V = (Values(e, d['xs']) for e in d['E'])
    try:
        with limit(20):
            marks = [] if w['slopes'] else equilibria(d['E'], d['xs'], X, Y, (U, V))
            plane = Plane(U, V, X, Y)
            still = [plane.place(q[1:]) for q in marks or []]
            C = [plane.curve(plane.place(q), still) for q in w['points']] if w['points'] else spread(plane, still)
            C = [[plane.back(q) for q in c] for c in C if len(c) > 1]
            P = picture(d['xs'], X, Y, F=d['E'], path=C, marks=[(k, a, b, None) for k, a, b in marks or []], seconds=15,
                        labels=dict(F=r"\text{slope}" if w['slopes'] else r"\left(%s',\ %s'\right)" % tuple(map(sp.latex, d['xs'])), path=r'\text{solutions}'))
    except TimeUp:
        return dict(base, state='none', reason='the picture took too long')
    if not P['arrows']['list'] and not C:
        return dict(base, state='none', reason='no slope could be worked out in this part')
    if w['slopes']:
        P['slopes'], P['heads'] = True, []
    P['starts'] = [[float('%.6g' % z) for z in q] for q in w['points']]
    if marks is None:
        P['note'] = 'There are too many equilibria to mark, or they fill a whole line.'
    more = {}
    if marks:
        try:
            more['worked'] = why(d['E'], d['xs'], marks)
        except (TypeError, ValueError):                      # a derivative with no plain number
            pass
        if len(marks) == 1:
            more['statement'] = r'%s\quad\Longrightarrow\quad \text{%s at }(%s, %s)' % (p.latex(), {'saddle': 'saddle point'}.get(marks[0][0], marks[0][0]), *('%.5g' % z for z in marks[0][1:]))
    return dict(base, state='plot', plot=P, **more)

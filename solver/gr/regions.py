"""Formulas for double and triple integrals, and the route that led to each.

in order     the inner integral first, then the outer one; each is an ordinary integral, so every engine helps
pieces       the region cut along curves where |...| changes sign
turned       the other order of integration, with the limits worked out from the region
polar        x = r cos t, y = r sin t, when the region is a disc, a sector or the plane

A route is a list of steps, each a dict: {'do': 'int', f, x, a, b, value, level} or {'do': 'turn' | 'cut' | 'polar' | 'add', ...}.
Nothing here is trusted: the answer is compared with the integral computed numerically.
"""
import itertools
import random
import time

import mpmath as mp
import sympy as sp

from .clock import TimeUp, limit
from .fns import to_sympy
from . import extras
from .problem import Problem
from .sample import values

oo = sp.oo
BAD = (sp.nan, sp.zoo, sp.Integral, sp.Limit, sp.Subs)


class NoRoute(Exception):
    pass


class Work:
    """One problem: its letters, a set of values for them, and the time left."""

    def __init__(self, p, seconds, turned=False):
        self.p, self.turned = p, turned
        self.end = time.time() + seconds
        self.conds = p.conditions + p.assumed
        self.at = {}
        if p.letters:
            self.at = values(p.letters, self.conds, random.Random(3), whole={s for s in p.letters if s.is_integer}) or {}
        self.known = {}

    def left(self):
        return self.end - time.time()

    def num(self, e, **more):
        """e as a float at the chosen values of the letters."""
        z = complex(sp.N(sp.sympify(e).subs(self.at)))
        if abs(z.imag) > 1e-9 * (1 + abs(z)):
            raise NoRoute('not real')
        return z.real

    def sign_of(self, x, a, b):
        """x with what its range says about its sign."""
        try:
            lo, hi = self.num(a), self.num(b)
        except (TypeError, ValueError, NoRoute):
            return x
        if min(lo, hi) >= 0:
            return sp.Symbol(x.name, positive=True)
        return sp.Symbol(x.name, real=True)


# --- one integral

def quick(F, x, e, side):
    """F at an end of the range."""
    if e not in (oo, -oo):
        v = F.subs(x, e)
        if not v.has(*BAD, oo, -oo):
            return v
    return sp.limit(F, x, e, side)


def by_parts(f, x, a, b):
    F = sp.integrate(f, x)
    if F.has(*BAD, sp.Piecewise) or F.has(sp.Integral):
        raise NoRoute
    return quick(F, x, b, '-') - quick(F, x, a, '+')


def one(W, f, x, a, b, outer, seconds):
    """Values for one integral, the simplest way first. `outer` holds (variable, from, to) of those still to come."""
    from .types.integral import Checker
    key = (f, x, a, b)
    if key in W.known:
        yield from W.known[key]
        return
    W.known[key] = out = []
    if a == b or f == 0:
        out.append(sp.Integer(0))
        yield out[0]
        return
    letters = list(W.p.letters) + [o for o, _, _ in outer]
    conds = list(W.conds)
    for o, lo, hi in outer:                                   # the outer variables lie in their ranges
        conds += [c for c in (sp.Gt(o, lo, evaluate=False) if lo != -oo else None, sp.Lt(o, hi, evaluate=False) if hi != oo else None) if c is not None]
    letters = [s for s in letters if any(s in e.free_symbols for e in (f, a, b, *conds))]
    q = Problem('integral', '', dict(f=f, x=x, a=a, b=b), letters, conds, [])
    stop = time.time() + min(seconds, W.left())
    check = Checker(q, seconds=3)
    prepared = [False]

    def right(v):
        if v.has(*BAD) or x in v.free_symbols:
            return False
        if not prepared[0]:
            with limit(max(1, min(6, stop - time.time() + 1))):
                check.prepare(2)
            prepared[0] = True
        from .problem import Answer
        return check.check(Answer(v, 'sympy', []), True).level == 'yes'

    def offers():
        g = to_sympy(f)
        yield 2, lambda: [by_parts(g, x, a, b)]
        yield 2, lambda: [by_parts(sp.expand(g), x, a, b)] if sp.expand(g) != g else []
        from .closed import integral_value
        yield 2, lambda: [integral_value(q)[1]]
        yield 5, lambda: [sp.integrate(g, (x, a, b), conds='none')]
        for h in extras.hooks('values'):           # the extra engines' own proposals
            yield 6, lambda h=h: h(q)
        yield 4, lambda: maxima_(q)
    seen = set()
    for most, h in offers():
        most = min(most, stop - time.time())
        if most < .3:
            return
        try:
            with limit(most):
                V = h()
        except (TimeUp, Exception):
            continue
        for v in V:
            if isinstance(v, sp.Piecewise):
                v = next((e for e, _ in v.args if not e.has(*BAD)), sp.nan)
            try:
                if v in seen:
                    continue
                seen.add(v)
                if not right(v):
                    continue
                v = real(q, neat(real(q, v)))
            except (TimeUp, Exception):
                continue
            if v not in out:
                out.append(v)
                yield v


def maxima_(q):
    from .engines import maxima_engine
    return [a.value for a in maxima_engine.run(q, 4)]


def real(q, v):
    """Without i: ln u + i pi is ln(-u) where u < 0."""
    if not v.has(sp.I, sp.log):
        return v
    at = values(q.letters, q.conditions, random.Random(6), whole={s for s in q.letters if s.is_integer}) or {}

    def turn_(u):
        z = complex(sp.N(u.subs(at)))
        return sp.log(-u) + sp.I * sp.pi if abs(z.imag) < 1e-12 and z.real < 0 else sp.log(u)
    w = v.replace(sp.log, turn_)
    if w == v:
        return v
    w = sp.simplify(sp.expand(w))
    return w if not w.has(sp.I) else v


def neat(v):
    best = v
    for h in (sp.simplify, sp.factor, lambda z: sp.simplify(sp.expand_log(sp.expand(z), force=True))):
        try:
            with limit(1.5):
                w = h(v)
            if sp.count_ops(w) < sp.count_ops(best) and not w.has(*BAD):
                best = w
        except (TimeUp, Exception):
            pass
    return best


# --- the whole problem

def solutions(W, f, L, depth=0):
    """(value, route) for the integral over L = [(variable, from, to)], outermost first."""
    S = {x: W.sign_of(x, *reach(W, L, k)) for k, (x, _, _) in enumerate(L)}
    f = f.xreplace(S)
    L = [(S[x], a.xreplace(S), b.xreplace(S)) for x, a, b in L]
    if len(L) == 1:
        x, a, b = L[0]
        for v in one(W, f, x, a, b, [], 14 if depth else 20):
            yield v, [step(f, x, a, b, v, [])]
        return
    ways = [cut] if len(L) == 2 and f.has(sp.Abs, sp.Max, sp.Min, sp.sign) else [polar, turn, inside] if W.turned and not depth else [inside, polar, turn] if len(L) == 2 else [inside]
    for h in ways:
        if W.left() < .5:
            return
        try:
            yield from h(W, f, L, depth)
        except (NoRoute, TimeUp):
            continue
        except (ValueError, TypeError, NotImplementedError, ZeroDivisionError, AttributeError, KeyError, RecursionError, sp.PolynomialError):
            continue


def reach(W, L, k):
    """Numbers between which the k-th variable stays, from its limits at sample points of the outer ones."""
    _, a, b = L[k]
    outer = [x for x, _, _ in L[:k]]
    if not (a.free_symbols | b.free_symbols) & set(outer):
        return a, b
    lo, hi = [], []
    for at in inner_points(W, L[:k], 40):
        try:
            lo.append(W.num(a.subs(at)))
            hi.append(W.num(b.subs(at)))
        except (NoRoute, TypeError, ValueError):
            return -oo, oo
    if not lo:
        return -oo, oo
    z = min(lo + hi)
    return (sp.Integer(0) if z >= -1e-12 else -oo), oo


def inner_points(W, L, n, seed=4):
    """Sample points {variable: number} of the region L."""
    rng, out = random.Random(seed), []
    for _ in range(n * 3):
        at = {}
        try:
            for x, a, b in L:
                lo, hi = W.num(a.subs(at)), W.num(b.subs(at))
                s = rng.uniform(.01, .99)
                at[x] = sp.Float((2 * s - 1) / (s * (1 - s)) if lo == -float('inf') and hi == float('inf') else lo + s / (1 - s) if hi == float('inf') else hi - s / (1 - s) if lo == -float('inf') else lo + s * (hi - lo))
        except (NoRoute, TypeError, ValueError):
            continue
        out.append(at)
        if len(out) == n:
            break
    return out


def step(f, x, a, b, v, outer):
    return dict(do='int', f=f, x=x, a=a, b=b, value=v, outer=outer)


def inside(W, f, L, depth):
    """The innermost integral, then the rest."""
    x, a, b = L[-1]
    tried = 0
    for v in one(W, f, x, a, b, L[:-1], min(12, W.left() * .5)):
        for r, route in solutions(W, v, L[:-1], depth + 1):
            yield r, [step(f, x, a, b, v, L[:-1])] + route
            if len(L) > 2:
                break
        tried += 1
        if tried == 2:
            return


# --- a region given by inequalities

def over_region(W):
    """Limits for each order of the variables, or other coordinates first when that is this engine's part."""
    from . import areas
    d = W.p.data
    names = [s.name for s in W.p.letters]
    ways = []
    for k, o in enumerate(areas.orders(d['xs'])):
        ways.append((1 if W.turned else 0, 'limits', o, lambda o=o: areas.Region(d['f'], d['conds'], d['xs'], W.at).describe(o)))
    try:
        for w in areas.other_coordinates(d['f'], d['conds'], d['xs'], names):
            ways.append((0 if W.turned else 1, 'change', w, lambda w=w: areas.Round(w, W.at).describe()))
    except (TimeUp, Exception):
        pass
    for part in (0, 1):
        found = []
        for rank, do, what, h in ways:
            if rank != part or do == 'limits' and len(found) > 2:
                continue
            try:
                with limit(min(8, max(.5, W.left()))):
                    parts = h()
            except (areas.NoLimits, TimeUp, Exception):
                continue
            head = dict(do='limits', parts=parts) if do == 'limits' else dict(do='change', how='change to %s coordinates' % what['name'], way=what, parts=parts)
            found.append((areas.size(parts), len(found), parts, head))
        for _, _, parts, head in sorted(found, key=lambda q: q[:2]):
            if not parts:
                yield sp.Integer(0), [dict(do='empty')]
                return
            if W.left() < .5:
                return
            try:
                yield from add(W, parts, head, 0)
            except NoRoute:
                continue


# --- two variables: the region between curves

def roots(W, g, x):
    """Real solutions x of g = 0 as formulas."""
    try:
        with limit(3):
            R = sp.solve(g, x)
    except (TimeUp, Exception):
        return []
    out = []
    for r in R:
        try:
            W.num(r.subs({s: sp.Float('.7312') for s in r.free_symbols - set(W.at)}))
        except (NoRoute, TypeError, ValueError):
            pass
        if not r.has(sp.I) and not isinstance(r, dict):
            out.append(r)
    return out


def between(W, E):
    """Expressions without variables, in order of size, each once: [(number, expression)]."""
    out = []
    for e in E:
        try:
            z = W.num(e)
        except (NoRoute, TypeError, ValueError):
            continue
        if not any(z == w or abs(z - w) < 1e-9 * max(1, abs(z)) for w, _ in out):
            out.append((z, e))
    return sorted(out, key=lambda q: q[0])


def middle(lo, hi):
    inf = float('inf')
    return .377 if (lo, hi) == (-inf, inf) else lo + 1.377 if hi == inf else hi - 1.377 if lo == -inf else lo + .47713 * (hi - lo)


def cut(W, f, L, depth):
    """Pieces on which nothing inside |...| changes sign."""
    (x, a, b), (y, lo, hi) = L
    H = []
    for t in f.atoms(sp.Abs, sp.sign, sp.Max, sp.Min):
        G = [t.args[0] - q for q in t.args[1:]] if isinstance(t, (sp.Max, sp.Min)) else [t.args[0]]
        for g in G:
            H += [q for q, _ in sp.factor_list(g)[1] if q.has(x, y) and q not in H]
    curves = [r for h in H for r in (roots(W, h, y) if h.has(y) else [])]
    walls = [r for h in H if not h.has(y) for r in roots(W, h, x)]
    C = [lo, hi] + curves
    for p, q in itertools.combinations(C, 2):
        walls += roots(W, p - q, x)
    A, B = W.num(a), W.num(b)
    xs = [(A, a)] + [(z, e) for z, e in between(W, walls) if A + 1e-9 < z < B - 1e-9] + [(B, b)]
    parts = []
    for (z0, e0), (z1, e1) in zip(xs, xs[1:]):
        m = {x: sp.Float(middle(z0, z1))}
        l, h = W.num(lo.subs(m)), W.num(hi.subs(m))
        ys = [(l, lo)]
        for c in curves:
            try:
                z = W.num(c.subs(m))
            except NoRoute:
                continue
            if l < z < h and all(abs(z - w) > 1e-9 for w, _ in ys):
                ys.append((z, c))
        ys = sorted(ys, key=lambda q: q[0]) + [(h, hi)]
        for (w0, d0), (w1, d1) in zip(ys, ys[1:]):
            at = {**m, y: sp.Float(middle(w0, w1))}
            parts.append((smooth(W, f, at), [(x, e0, e1), (y, d0, d1)]))
    if not parts or len(parts) > 8 or any(g.has(sp.Abs, sp.sign, sp.Max, sp.Min) for g, _ in parts):
        raise NoRoute
    parts = [q for q in parts if q[0] != 0]
    yield from add(W, parts, dict(do='cut', parts=parts), depth)


def smooth(W, f, at):
    """f with |u|, sign u, max and min replaced by what they are near this point."""
    n = lambda e: W.num(e.subs(at))
    f = f.replace(sp.Abs, lambda u: u if n(u) > 0 else -u)
    f = f.replace(sp.sign, lambda u: sp.Integer(1 if n(u) > 0 else -1))
    f = f.replace(lambda t: isinstance(t, sp.Max), lambda t: max(t.args, key=n))
    return f.replace(lambda t: isinstance(t, sp.Min), lambda t: min(t.args, key=n))


def add(W, parts, head, depth):
    """The sum over pieces [(integrand, limits)]."""
    if not parts:
        yield sp.Integer(0), [head]
        return
    total, route = sp.Integer(0), [head]
    for k, (g, M) in enumerate(parts):
        for v, r in solutions(W, g, M, depth + 1):
            total += v
            route += [dict(do='part', k=k + 1, of=len(parts), f=g, lims=M, value=v, route=r)] if len(parts) > 1 else r
            break
        else:
            raise NoRoute
    if len(parts) > 1:
        total = neat(total)
        route.append(dict(do='add', value=total))
    yield total, route


def other_way(W, L):
    """The same region with the order turned: [[(y, from, to), (x, left, right)]]."""
    (x, a, b), (y, lo, hi) = L
    if not (lo.free_symbols | hi.free_symbols) & {x}:
        return [[(y, lo, hi), (x, a, b)]]
    E = []
    for c in (lo, hi):
        if c in (oo, -oo):
            E.append(c)
            continue
        for e in (a, b):
            with limit(3):
                E.append(quick(c, x, e, '+' if e == a else '-'))
        if c.has(x):
            E += [c.subs(x, r) for r in roots(W, sp.diff(c, x), x) if W.num(a) < W.num(r) < W.num(b)]
    Y = between(W, [sp.simplify(e) for e in E])
    out = []
    n = lambda e, at: W.num(e.subs(at))
    for (z0, e0), (z1, e1) in zip(Y, Y[1:]):
        m = {y: sp.Float(middle(z0, z1))}
        X = [(W.num(a), a), (W.num(b), b)]
        for c in (lo, hi):
            if c.has(x):
                squared = roots(W, sp.expand(c**2 - y**2), x) if any(q.exp.is_Rational and q.exp.q == 2 for q in c.atoms(sp.Pow)) else []
                for r in roots(W, c - y, x) + squared:         # those that do not fit are dropped below
                    try:
                        z = n(r, m)
                    except NoRoute:
                        continue
                    if X[0][0] < z < X[1][0] and abs(n(c, {x: sp.Float(z, 20)}) - float(m[y])) < 1e-7 and all(abs(z - w) > 1e-9 for w, _ in X):
                        X.append((z, r))
        X.sort(key=lambda q: q[0])
        runs = []
        for (w0, d0), (w1, d1) in zip(X, X[1:]):
            t = {x: sp.Float(middle(w0, w1))}
            if n(lo, t) < float(m[y]) < n(hi, t):
                if runs and runs[-1][1] == d0:
                    runs[-1][1] = d1
                else:
                    runs.append([d0, d1])
        out += [[(y, e0, e1), (x, p, q)] for p, q in runs]
    if not out or len(out) > 6 or not covers(W, L, out):
        raise NoRoute
    return out


def covers(W, L, parts):
    """Is every sample point of the region in exactly one of the parts, and every sample point of a part in the region?"""
    def holds(M, at):
        try:
            return all(W.num(a.subs(at)) < float(at[v]) < W.num(b.subs(at)) for v, a, b in M)
        except (NoRoute, TypeError, ValueError):
            return False
    return all(sum(holds(M, at) for M in parts) == 1 for at in inner_points(W, L, 25)) and \
        all(holds(L, at) for M in parts for at in inner_points(W, M, 12))


def turn(W, f, L, depth):
    if len(L) == 3:
        if any((a.free_symbols | b.free_symbols) & {x for x, _, _ in L} for _, a, b in L):
            raise NoRoute
        for M in ([L[1], L[2], L[0]], [L[0], L[2], L[1]]):
            for v, r in inside(W, f, M, depth + 1):
                yield v, [dict(do='turn', f=f, parts=[(f, M)])] + r
        return
    if upward(W, f, L) < 0:
        raise NoRoute
    R = other_way(W, L)
    parts = [(f, M) for M in R]
    head = dict(do='turn', f=f, parts=parts)
    total, route = sp.Integer(0), [head]
    for k, (g, M) in enumerate(parts):
        S = {x: W.sign_of(x, *reach(W, M, j)) for j, (x, _, _) in enumerate(M)}
        M = [(S[x], p.xreplace(S), q.xreplace(S)) for x, p, q in M]
        for v, r in inside(W, g.xreplace(S), M, depth + 1):
            total += v
            route += [dict(do='part', k=k + 1, of=len(parts), f=g, lims=M, value=v, route=r)] if len(parts) > 1 else r
            break
        else:
            raise NoRoute
    if len(parts) > 1:
        total = neat(total)
        route.append(dict(do='add', value=total))
    yield total, route


def upward(W, f, L):
    """1 when the first limit lies below the second everywhere; -1 otherwise (then the region is not read off)."""
    (x, a, b), (y, lo, hi) = L
    if not W.num(a) < W.num(b):
        return -1
    for at in inner_points(W, L[:1], 12):
        try:
            if not W.num(lo.subs(at)) <= W.num(hi.subs(at)):
                return -1
        except NoRoute:
            return -1
    return 1


def polar(W, f, L, depth):
    """x = r cos t, y = r sin t over the plane, a disc around 0, or a sector of one."""
    if len(L) != 2 or upward(W, f, L) < 0:
        raise NoRoute
    (x, a, b), (y, lo, hi) = L
    r, t = sp.Symbol('r', positive=True), sp.Symbol('theta', real=True)
    if {'r', 'theta'} & {s.name for s in f.free_symbols | set(W.p.letters)}:
        r, t = sp.Symbol('rho', positive=True), sp.Symbol('phi', real=True)
    if not (f.has(x, y) and (f.has(x**2) or f.has(y**2) or lo.has(sp.Pow) or hi.has(sp.Pow))):
        raise NoRoute
    R = oo if (a == -oo or b == oo) and (lo == -oo or hi == oo) else None
    for c in (lo, hi):
        if R is None and c.has(x):
            s = sp.simplify(c**2 + x**2)
            if x not in s.free_symbols:
                R = sp.sqrt(s)
    if R is None:
        raise NoRoute
    R = sp.simplify(R)
    rays = [0, sp.pi / 2, sp.pi, 3 * sp.pi / 2, 2 * sp.pi]
    for c in (lo, hi):
        k = sp.simplify(c / x) if c not in (oo, -oo) and c.has(x) else None
        if k is not None and k.is_number:
            rays += [sp.atan(k) % (2 * sp.pi), sp.atan(k) + sp.pi]
    P, Z = [], []
    rng = random.Random(8)
    size = 4.0 if R == oo else W.num(R)
    n = lambda e, at: W.num(e.subs(at))
    for _ in range(160):
        w, u = rng.uniform(0, 2 * sp.pi.evalf()), size * rng.uniform(.02, .98 if R != oo else 1)
        at = {x: sp.Float(float(u * sp.cos(w)))}
        yy = float(u * sp.sin(w))
        inside_ = W.num(a) < float(at[x]) < W.num(b) and n(lo, at) < yy < n(hi, at)
        P.append((float(w), inside_))
    for _ in range(60 if R != oo else 0):                     # nothing of the region outside the circle
        at = inner_points(W, L, 1, rng.randint(0, 10**6))
        if at and float(at[0][x])**2 + float(at[0][y])**2 > (size * 1.0000001)**2:
            raise NoRoute
    A = [(float(q), q) for q in sorted(set(map(sp.sympify, rays)), key=float)]
    sectors = []
    for (u0, q0), (u1, q1) in zip(A, A[1:]):
        hit = {i for w, i in P if u0 < w < u1}
        if len(hit) != 1:
            if u1 - u0 < 1e-9:
                continue
            raise NoRoute
        if hit == {True}:
            if sectors and sectors[-1][1] == q0:
                sectors[-1][1] = q1
            else:
                sectors.append([q0, q1])
    if len(sectors) == 2 and sectors[0][0] == 0 and sectors[1][1] == 2 * sp.pi:          # through the positive x axis
        sectors = [[sectors[1][0] - 2 * sp.pi, sectors[0][1]]]
    if len(sectors) != 1:
        raise NoRoute
    g = sp.simplify(f.subs({x: r * sp.cos(t), y: r * sp.sin(t)}, simultaneous=True)) * r
    g = sp.simplify(g)
    if R == oo and t in g.free_symbols:
        raise NoRoute
    M = [(t, sectors[0][0], sectors[0][1]), (r, sp.Integer(0), R)]
    for v, route in inside(W, g, M, depth + 1):
        yield v, [dict(do='polar', f=f, x=x, y=y, r=r, t=t, g=g, parts=[(g, M)])] + route


# --- the steps for the page

def variables(p):
    return p.data['xs'] if p.type == 'region' else [x for x, _, _ in p.data['lims']]


def plain_names(e, p):
    """The problem's own symbols again (the work used copies that know their sign)."""
    own = {s.name: s for s in list(p.letters) + variables(p)}
    return e.xreplace({s: own[s.name] for s in e.free_symbols if s.name in own})


def steps(route, p):
    from .types.multiple import written
    from .worked import L as T, node
    from .worked import worked
    out = []
    for r in route:
        if r['do'] == 'int':
            f, x, a, b, v = (r[k] for k in ('f', 'x', 'a', 'b', 'value'))
            conds = p.conditions + p.assumed
            q = Problem('integral', '', dict(f=f, x=x, a=a, b=b), list(p.letters) + [o for o, _, _ in r['outer']], conds, [])
            from .problem import Answer
            try:
                sub = worked(q, Answer(v, 'sympy'), 3)
            except (TimeUp, Exception):
                sub = []
            rest = ', with $%s$ held fixed' % ', '.join(T(o) for o, _, _ in r['outer']) if r['outer'] else ''
            word = 'The outer integral' if not r['outer'] else 'The integral inside' if out and len(variables(p)) == 3 else 'The inner integral'
            out.append(node('%s%s: $%s = %s$' % (word, rest, written(f, [(x, a, b)]), T(v)), sub))
        elif r['do'] == 'empty':
            out.append(node('No point meets all the inequalities: the region is empty, and the integral is 0'))
        elif r['do'] == 'limits':
            out.append(node('Describe the region by limits: $%s$' % ' + '.join(written(g, M) for g, M in r['parts'])))
        elif r['do'] == 'change':
            w = r['way']
            out.append(node('Use %s coordinates %s, where %s: $%s$' % (
                w['name'], ', '.join('$%s = %s$' % (T(x), T(e)) for x, e in w['map'].items() if x != e),
                '$%s = %s\\,%s$' % ('\\,'.join('\\mathrm{d}%s' % T(x) for x in w['map']), T(w['jac']), '\\,'.join('\\mathrm{d}%s' % T(x) for x in w['xs'][::-1])),
                ' + '.join(written(g, M) for g, M in r['parts']))))
        elif r['do'] == 'turn':
            out.append(node('Change the order of integration. The same region, described the other way round: $%s$' % ' + '.join(written(g, M) for g, M in r['parts'])))
        elif r['do'] == 'cut':
            out.append(node('Cut the region where the expression inside $|\\ldots|$ changes sign: $%s$' % ' + '.join(written(g, M) for g, M in r['parts'])))
        elif r['do'] == 'polar':
            out.append(node('Use polar coordinates $%s = %s\\cos %s$, $%s = %s\\sin %s$, $\\mathrm{d}%s\\,\\mathrm{d}%s = %s\\,\\mathrm{d}%s\\,\\mathrm{d}%s$: $%s$' % (
                T(r['x']), T(r['r']), T(r['t']), T(r['y']), T(r['r']), T(r['t']), T(r['x']), T(r['y']), T(r['r']), T(r['r']), T(r['t']), written(*r['parts'][0]))))
        elif r['do'] == 'part':
            out.append(node('Part %d of %d: $%s = %s$' % (r['k'], r['of'], written(r['f'], r['lims']), T(r['value'])), steps(r['route'], p)))
        elif r['do'] == 'add':
            out.append(node('Add the parts: $%s$' % T(r['value'])))
    return out

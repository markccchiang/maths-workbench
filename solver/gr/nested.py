"""Double and triple integrals calculated numerically, in two ways that share only the integrand.

first    the order as typed, a tanh-sinh rule in every variable (its points crowd at the ends of each range)
second   the region is mapped to the unit square or cube and the variables are taken in the opposite order, with Gauss's rule

Both work in double precision, where a point costs a microsecond; the first repeats with more digits when that was not
enough. The integrand as compiled for speed is compared with the solver's own evaluation first.
"""
import math
import random

import mpmath as mp
import sympy as sp

from . import quad
from .numeric import CannotEvaluate, build
from .quad import Diverges, Unsure

TROUBLE = (ZeroDivisionError, OverflowError, ValueError, TypeError, ArithmeticError)


class Flat(Exception):
    """The terms of the rule do not fade at an end of the range: a divergent integral, or a slow one."""

    def __init__(self, side):
        self.side = side


# --- the integrand as a fast function

def compiled(e, xs, env):
    """e as a function of floats, or None when Python's own mathematics cannot do it."""
    e = e.subs({k: sp.Float(z, 25) if isinstance(z, mp.mpf) else z for k, z in env.items()}) if env else e
    e = e.evalf(25, subs={}) if e.is_number and not e.has(sp.oo) else e
    try:
        f = sp.lambdify(xs, e, modules=['math'])
        g = slow(e, xs)
    except Exception:
        return None
    rng, same = random.Random(5), 0
    for _ in range(60):
        at = [rng.uniform(.02, .98) * rng.choice((1, 1, 3, -1)) for _ in xs]
        try:
            y, z = f(*at), g(*map(mp.mpf, at))
        except NameError:
            return None
        except TROUBLE:
            continue
        if isinstance(y, complex) or abs(mp.im(z)) > 0 or not mp.isfinite(z):
            continue
        if abs(y - z) > 1e-9 * max(1, abs(z)):
            return None
        same += 1
    return f


def slow(e, xs, env=None):
    F, env = build(e), env or {}
    return lambda *t: F({**env, **dict(zip(xs, t))})


def edges_in(f, xs):
    """Expressions at whose zeros f may jump, bend or be infinite, as simple factors."""
    out = []
    for h in quad.critical(f, xs[-1]) + [h for x in xs[:-1] for h in quad.critical(f, x)]:
        try:
            parts = [q for q, _ in sp.factor_list(h)[1]]
        except Exception:
            parts = [h]
        out += [q for q in parts if q.has(*xs) and q not in out]
    for c in f.atoms(sp.core.relational.Relational):
        if c.lhs - c.rhs not in out:
            out.append(c.lhs - c.rhs)
    return out


class Region:
    """f over the region, outermost variable first. L holds (variable, from, to)."""

    def __init__(self, f, L, env, exact=False):
        xs = [x for x, _, _ in L]
        self.n, self.exact, self.M = len(L), exact, mp if exact else math
        make = (lambda e, ys: slow(e, ys, env)) if exact else (lambda e, ys: compiled(e, ys, env))
        self.f = make(f, xs)
        self.lims = [(self.end(a, xs[:k], make), self.end(b, xs[:k], make)) for k, (_, a, b) in enumerate(L)]
        H = [make(h, xs) for h in edges_in(f, xs)]
        if self.f is None or any(z is None for ab in self.lims for z in ab):
            raise CannotEvaluate('not a function that can be calculated quickly')
        self.H = self.active([h for h in H if h])

    def end(self, e, ys, make):
        if e in (sp.oo, -sp.oo):
            z = self.M.inf if e == sp.oo else -self.M.inf
            return lambda *t: z
        g = make(sp.sympify(e), ys)
        if g is None:
            return None

        def at(*t):
            y = g(*t)
            if isinstance(y, (complex, mp.mpc)):
                if abs(y.imag) > 1e-7:
                    raise Unsure('a limit is not real')
                y = y.real
            return y if self.exact else float(y)
        return at

    def value(self, *t):
        y = self.f(*t)
        if isinstance(y, (complex, mp.mpc)):
            if abs(y.imag) > 1e-7 * (1 + abs(y)):
                raise Unsure('the integrand is not real everywhere in the region')
            y = y.real
        return y

    def range(self, pre):
        a, b = self.lims[len(pre)]
        return a(*pre), b(*pre)

    def square(self, u):
        """The point of the region for a point of the unit square or cube, and the factor for the volume."""
        pre, w = (), 1
        for s in u:
            a, b = self.range(pre)
            if b == self.M.inf and a == -b:
                q = s * (1 - s)
                x, w = (2 * s - 1) / q, w * (1 - 2 * q) / (q * q)
            elif b == self.M.inf:
                x, w = a + s / (1 - s), w / (1 - s)**2
            elif a == -self.M.inf:
                x, w = b - s / (1 - s), w / (1 - s)**2
            else:
                x, w = a + s * (b - a), w * (b - a)
            pre += (x,)
        return pre, w

    def active(self, H):
        """Only those that take both signs inside the region."""
        rng, seen = random.Random(3), [set() for _ in H]
        for _ in range(400):
            u = [rng.random() if rng.random() < .8 else rng.choice((1, 0)) + (rng.random() * .02 - .01) for _ in range(self.n)]
            u = [min(max(s, 1e-4), 1 - 1e-4) for s in u]
            try:
                t, _ = self.square(u)
            except TROUBLE + (Unsure,):
                continue
            for h, s in zip(H, seen):
                try:
                    y = h(*t)
                    if not isinstance(y, (complex, mp.mpc)) and y:
                        s.add(y > 0)
                except TROUBLE:
                    pass
        return [h for h, s in zip(H, seen) if len(s) == 2]


# --- integrating over one variable after the other

class Nest:
    """total(pre): the integral over the remaining variables, as (value, error, size); size has |...| around the next integrand."""

    def __init__(self, f, rng, H, n, rule, M=math):
        self.f, self.rng, self.H, self.n, self.rule, self.M = f, rng, H, n, rule, M

    def points(self, a, b, n=31):
        inf = self.M.inf
        S = [(k + .5 + .13 * math.sin(k)) / n for k in range(n)]
        S = [1e-10, 1e-7, 1e-5, 1e-4, 1e-3] + S + [1 - 1e-3, 1 - 1e-4, 1 - 1e-5, 1 - 1e-7, 1 - 1e-10]
        if a == -inf and b == inf:
            return [(2 * s - 1) / (s * (1 - s)) for s in S]
        return [a + s / (1 - s) if b == inf else b - (1 - s) / s if a == -inf else a + s * (b - a) for s in S]

    def pattern(self, pre):
        """How the signs of the edge expressions run along the next variable."""
        if len(pre) == self.n:
            out = []
            for h in self.H:
                try:
                    y = h(*pre)
                    out.append(None if isinstance(y, (complex, mp.mpc)) else y > 0)
                except TROUBLE:
                    out.append(None)
            return tuple(out)
        try:
            a, b = self.rng(pre)
        except TROUBLE:
            return ()
        out = []
        for t in self.points(a, b, 15 if self.n == 3 else 31):
            q = self.pattern(pre + (t,))
            if not out or q != out[-1]:
                out.append(q)
        return tuple(out)

    def breaks(self, pre, a, b):
        if not self.H:
            return []
        T = self.points(a, b)
        P = [self.pattern(pre + (t,)) for t in T]
        out = []
        for lo, hi, p, q in zip(T, T[1:], P, P[1:]):
            if p != q:
                for _ in range(100 if self.M is mp else 60):
                    m = (lo + hi) / 2
                    if m in (lo, hi):
                        break
                    if self.pattern(pre + (m,)) == p:
                        lo = m
                    else:
                        hi = m
                out.append(quad._neat(mp.mpf(lo)) if self.M is mp else lo)
        if len(out) > 12:
            raise Unsure('too many edges inside the region')
        return out

    def total(self, pre=()):
        a, b = self.rng(pre)
        if a == b:
            return 0, 0, 0
        if a > b:
            r, e, s = self.over(pre, b, a)
            return -r, e, s
        return self.over(pre, a, b)

    def over(self, pre, a, b):
        P = [a] + self.breaks(pre, a, b) + [b]
        if a == -self.M.inf and b == self.M.inf and len(P) == 2:
            P.insert(1, 0 if self.M is math else mp.mpf(0))
        if len(pre) == self.n - 1:
            f = self.f
            g = lambda t: (f(*pre, t), 0, 0)
        else:
            g = lambda t: self.total(pre + (t,))
        R = [self.rule(g, p, q, len(pre)) for p, q in zip(P, P[1:])]
        return sum(r[0] for r in R), sum(r[1] for r in R), sum(r[2] for r in R)


NODES = {}


def nodes(M, level):
    """New points of the tanh-sinh rule at this level: (t, fraction of the range from the nearer end, weight); t > 0."""
    k = (M is mp and mp.mp.prec, level)
    if k not in NODES:
        h, out = (mp.mpf(1) if M is mp else 1.0) / 2**level, []
        j = 1
        while j * h < 5.6:
            if level < 2 or j % 2:
                t = j * h
                z = M.exp(M.pi * M.sinh(t))
                q = 1 / (1 + z)
                out.append((t, q, M.pi * M.cosh(t) * q * (1 - q)))
            j += 1
        NODES[k] = out
    return NODES[k]


def tanh_sinh(M, tol, most, inner=None):
    """Halves the step up to `most` times; in the variable numbered `inner`, whose integrand can be steep, three times more."""
    eps = float(mp.mp.eps) if M is mp else 2.3e-16

    def rule(g, a, b, depth):
        inf = M.inf
        if a == -inf or b == inf:                            # x = end ± e^(pi/2 sinh t)
            c, s = (b, -1) if a == -inf else (a, 1)
            half = M.pi / 2

            def term(side, n):
                t = side * n[0]
                y = M.exp(half * M.sinh(t))
                v, e = g(c + s * y)[:2]
                w = half * M.cosh(t) * y
                return v * w, e * w, abs(v) * w
        else:
            d = b - a

            def term(side, n):
                _, q, w = n
                v, e = g(a + d * q if side < 0 else b - d * q)[:2]
                w = w * d
                return v * w, e * w, abs(v) * w
        S = E = Z = 0
        zero = (0, (mp.mpf(1) if M is mp else 1.0) / 2, M.pi / 4)
        try:
            S, E, Z = term(1, zero)
        except TROUBLE:
            pass                                             # a hole in the very middle: the other points decide
        far, old, lost = {1: 9, -1: 9}, None, 0
        for level in range(1, most + 1 + 3 * (depth == inner)):
            for side in (1, -1):
                small, last = 0, None
                for n in nodes(M, level):
                    if n[0] > far[side]:
                        break
                    try:
                        v, e, z = term(side, n)
                        if not v - v == 0:
                            raise ValueError
                    except TROUBLE + (Flat, Unsure) as q:
                        if n[0] < 2 and not isinstance(q, TROUBLE):
                            raise
                        if last is not None and abs(last) > 1e-6 * max(Z, 1e-300) and n[0] < 2:
                            raise Unsure('the integrand could not be evaluated')
                        if last is not None and level == 1 and abs(last) > 1e-5 * Z:
                            raise Flat(side)
                        far[side] = min(far[side], n[0] - 1e-9)
                        break
                    if level == 1 and n[0] >= 2 and e > 1e-2 * z and last is not None and abs(last) < 1e-5 * Z:
                        far[side] = n[0] - 1e-9              # closer to the end the inner value is all rounding error
                        lost += abs(last)
                        break
                    S, E, Z, last = S + v, E + e, Z + z, v
                    small = small + 1 if z <= eps * Z / 8 else 0
                    if level == 1 and small >= 2 and n[0] >= 2:
                        far[side] = n[0]
                        break
                else:
                    if level == 1 and last is not None and abs(last) > 1e-7 * Z:
                        raise Flat(side)
            h = .5**level
            now = (S * h, E * h + lost, Z * h)
            if old is not None:
                gap = abs(now[0] - old[0])
                if level > 2 and gap <= max(tol * abs(now[0]), 30 * eps * now[2], now[1]):
                    return now[0], now[1] + gap * .1 + eps * now[2], now[2]
            old = now
        return now[0], now[1] + gap, now[2]
    return rule


GAUSS = {}


def gauss(n):
    if n not in GAUSS:
        with mp.workdps(25):
            GAUSS[n] = [(float((1 + z) / 2), float(w / 2)) for z, w in quad.gauss(n)]
    return GAUSS[n]


def graded(n, m, r):
    """Gauss's rule with n points on panels that shrink towards both ends: m of them on each side, each r times the next."""
    k = ('graded', n, m, r)
    if k not in GAUSS:
        E = [0.0] + [.5 * r**j for j in range(m - 1, -1, -1)]
        half = [(p + (q - p) * z, (q - p) * w) for p, q in zip(E, E[1:]) for z, w in gauss(n)]
        GAUSS[k] = half + [(-z, w) for z, w in half]                       # negative: distance from the far end
    return GAUSS[k]


def gauss_rule(sets):
    """sets[k]: the points for the k-th variable. They differ: on a grid that is symmetric in x and y, the errors of
    (x - y)/(x + y)^3 cancel and the sum is 0 at once."""
    def rule(g, a, b, depth):
        points = sets[depth]
        S = Z = 0.0
        d = b - a
        for z, w in points:
            try:
                v = g(a + d * z if z > 0 else b + d * z)[0]
            except TROUBLE:
                if w > 1e-5:
                    raise Unsure('the integrand could not be evaluated')
                continue
            S += v * w
            Z += abs(v) * w
        return S * d, 0.0, Z * d
    return rule


# --- what the checker calls

def diverges(nest):
    """Raise Diverges when the integral over the inner variables behaves like 1/distance, or worse, at an end."""
    a, b = nest.rng(())
    powers(lambda t: abs(nest.total((t,))[0]), a, b, nest.M, 'the integral over the inner variable%s' % ('s' if nest.n > 2 else ''))


def powers(G, a, b, M, what):
    for c, s in ((a, 1), (b, -1)):
        try:
            if c in (M.inf, -M.inf):
                Y = [(d, G(d if c > 0 else -d)) for d in (1e3, 1e4, 1e5, 1e6)]
                P = [math.log(float(y / z)) / math.log(10) for (_, y), (_, z) in zip(Y, Y[1:])]
                if P[-1] < .97 and abs(P[-1] - P[-2]) < .02 or abs(P[-1] - 1) < 1e-4 and abs(P[-2] - 1) < 1e-3:
                    raise Diverges('%s decays too slowly far out' % what)
            else:
                size = min(1, float(b - a)) if b - a < 1e9 else 1
                Y = [G(c + s * size * d) for d in (1e-3, 1e-4, 1e-5, 1e-6)]
                P = [math.log(float(z / y)) / math.log(10) for y, z in zip(Y, Y[1:])]
                if P[-1] > 1.03 and abs(P[-1] - P[-2]) < .02 or abs(P[-1] - 1) < 1e-3 and abs(P[-2] - 1) < 1e-2:
                    raise Diverges('%s grows too fast near an end of its range' % what)
        except TROUBLE + (Unsure, Flat):
            continue


def inner_diverges(f, L, env):
    """The innermost integral, at a point inside, by the solver's one-variable routine."""
    with mp.workdps(20):
        R = Region(f, L, env, True)
        pre, _ = R.square([mp.mpf('0.41'), mp.mpf('0.37'), mp.mpf('.5')][:len(L) - 1]) if len(L) > 1 else ((), 1)
        v = {**env, **{x: t for (x, _, _), t in zip(L, pre)}}
    x, a, b = L[-1]
    try:
        quad.integrate(f, x, a, b, v)
    except (Unsure, CannotEvaluate) + TROUBLE:
        with mp.workdps(20):
            lo, hi = R.range(pre)
            if lo < hi:
                powers(lambda t: abs(R.value(*pre, t)), lo, hi, mp, 'the integrand')


def first(f, L, env):
    """(value, absolute error, size), in the order as typed. L is outermost first."""
    why = None
    for dps in (0, 24):
        if dps and len(L) > 2 and why is None:
            break
        try:
            with mp.workdps(dps or 15):
                R = Region(f, L, env, bool(dps))
                rule = tanh_sinh(R.M, 1e-11 if len(L) < 3 else 1e-10, 6, len(L) - 1)
                nest = Nest(R.value, R.range, R.H, len(L), rule, R.M)
                try:
                    r, e, z = nest.total()
                except Flat:
                    diverges(nest)
                    inner_diverges(f, L, env)
                    raise Unsure('the integrand does not fade fast enough for the numerical rule')
                if not abs(r) < 1e290:
                    raise Unsure('no finite value')
                if e <= 1e-10 * max(abs(r), 1e-3 * z):
                    return mp.mpf(r), mp.mpf(e), mp.mpf(z)
                if why is None or not str(why).endswith('settle'):
                    inner_diverges(f, L, env)
                why = Unsure('the numerical rule did not settle')
                best = r, e, z
        except CannotEvaluate as q:
            why = Unsure(str(q))
        except Unsure as q:
            why = q
    if 'best' in locals() and best[1] <= 1e-7 * max(abs(best[0]), 1e-3 * best[2]):
        return tuple(map(mp.mpf, best))
    raise why


def second(f, L, env, turned=True):
    """(value, absolute error), from the unit square or cube; with turned, in the opposite order of the variables."""
    with mp.workdps(15):
        R = Region(f, L, env)
    n = len(L)

    def whole(u):
        return tuple(reversed(u)) if turned else u

    def F(*u):
        t, w = R.square(whole(u))
        return R.value(*t) * w if w else 0.0
    H = [lambda *u, h=h: h(*R.square(whole(u))[0]) for h in R.H]
    stages = [[gauss(k), gauss(k + 3)] for k in (16, 24, 36)] + [[graded(k, m, .3), graded(k + 1, m + 2, .27)] for k, m in ((10, 5), (12, 10), (16, 16))]
    if n == 3:
        stages = [[gauss(k), gauss(k + 2), gauss(k + 3)] for k in (12, 18, 24)] + [[graded(k, m, .3), graded(k, m + 1, .28), graded(k + 1, m, .25)] for k, m in ((6, 5), (8, 7))]
    old, best = None, None
    for P in stages:
        r, _, z = Nest(F, lambda pre: (0.0, 1.0), H, n, gauss_rule(P)).total()
        if old is not None:
            e = abs(r - old) + 1e-15 * z
            if best is None or e < best[1]:
                best = r, e
            if e <= 1e-10 * max(abs(r), 1e-2 * z):
                break
        old = r
    if best[1] > 1e-6 * max(abs(best[0]), 1e-3 * z):
        raise Unsure('the second rule did not settle')
    return mp.mpf(best[0]), mp.mpf(best[1])

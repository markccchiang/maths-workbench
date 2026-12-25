"""A region given by inequalities, described by limits: x^2 + y^2 < 1 becomes -1 < x < 1, -sqrt(1-x^2) < y < sqrt(1-x^2).

The boundary of every inequality is solved for the last variable. Where two boundaries meet, or one of them ends, the remaining
variables get a boundary of their own, and so on down to one variable. Between neighbouring boundaries lies a cell in which
nothing changes, so one point of it tells whether it belongs to the region. Cells side by side are joined again.

The result is compared with the inequalities at random points. A region is [(integrand, [(variable, from, to), ...])].
"""
import itertools
import random

import mpmath as mp
import sympy as sp

from .clock import TimeUp, limit
from .numeric import CannotEvaluate, build

oo = sp.oo
INF = float('inf')
FOLD = (sp.Abs, sp.sign, sp.Max, sp.Min)
MOST = 400                                       # cells looked at


class NoLimits(Exception):
    """The region could not be described."""


class Region:
    def __init__(self, f, conds, xs, at=None, numeric=False):
        """conds: expressions that must be positive; at: values of the letters; numeric: boundaries that no formula gives may be decimals."""
        self.f, self.conds, self.xs = f, conds, list(xs)
        self.at = {k: mp.mpf(int(z.p)) / int(z.q) if isinstance(z, sp.Rational) else mp.mpf(z) for k, z in (at or {}).items()}
        self.fast, self.numeric = {}, numeric
        self.cells = 0

    def val(self, e, point):
        """e as a float, or None where it has no real value."""
        if e not in self.fast:
            try:
                self.fast[e] = build(e)
            except CannotEvaluate:
                raise NoLimits('a function in the region is not known')
        try:
            y = self.fast[e]({**self.at, **point})
            if abs(mp.im(y)) > 1e-9 * (1 + abs(y)) or mp.isnan(y):
                return None
            return float(mp.re(y))
        except (ValueError, ZeroDivisionError, TypeError, OverflowError, ArithmeticError):
            return None

    def inside(self, point, slack=0):
        for g in self.conds:
            y = self.val(g, point)
            if y is None or y <= slack:
                return False
        return True

    # --- boundaries

    def unfolded(self, e):
        """e with each |u| written as u and as -u (and so on): every boundary is among the zeros of these."""
        F = sorted((t for t in e.atoms(*FOLD)), key=sp.count_ops, reverse=True)
        if len(F) > 5:
            raise NoLimits('too many absolute values')
        out = {e}
        for t in F:
            ways = [t.args[0], -t.args[0]] if isinstance(t, sp.Abs) else [sp.Integer(1), sp.Integer(-1)] if isinstance(t, sp.sign) else list(t.args)
            out = {w.subs(t, z) for w in out for z in ways}
        return out

    def inner(self, e):
        """What changes sign or ends inside e: arguments of |...|, of logarithms and of roots."""
        out = []
        for t in sp.preorder_traversal(e):
            if isinstance(t, (sp.Abs, sp.sign, sp.log)):
                out.append(t.args[0])
            elif isinstance(t, (sp.Max, sp.Min)):
                out += [a - b for a, b in itertools.combinations(t.args, 2)]
            elif t.is_Pow and t.exp.is_Rational and (t.exp.q % 2 == 0 or t.exp < 0):
                out.append(t.base)
        return out

    def bounds(self):
        out = []
        for g in self.conds:
            for h in self.unfolded(g):
                out.append(h)
            out += [u for q in self.inner(g) for u in self.unfolded(q)]
        out += [u for t in self.f.atoms(*FOLD) for q in self.inner(t) for u in self.unfolded(q)]
        return self.simple(out)

    def simple(self, E):
        """Factors that hold a variable of integration, each once."""
        out = []
        for e in E:
            try:
                with limit(2):
                    num = sp.fraction(sp.together(e))
                    parts = [q for z in num for q, _ in sp.factor_list(z)[1]]
            except (TimeUp, Exception):
                parts = [e]
            for q in parts:
                if q.has(*self.xs) and q not in out and -q not in out:
                    out.append(q)
        return out

    def solved(self, g, v):
        """v from g = 0: formulas that may be real."""
        if v.is_positive:                                     # r = 0 is a boundary too
            w = sp.Dummy(v.name, real=True)
            return [r for r in self.solved(g.xreplace({v: w}), w)]
        try:
            with limit(4):
                R = sp.solve(g, v)
        except (TimeUp, Exception):
            return []
        out = []
        for r in R:
            if isinstance(r, sp.Piecewise):
                r = r.args[0][0]
            if not isinstance(r, sp.Expr) or r.has(sp.I, sp.Piecewise) or v in r.free_symbols:
                continue
            out.append(r)
        if not out and g.has(v) and g.has(sp.Pow):           # -sqrt(1 - x^2) = y: SymPy wants y < 0 first
            for r in self.squared(g, v):
                out.append(r)
        return out

    def all_turns(self, g, v, R, far=19):
        """The zeros of a function with sines, repeated along the line."""
        n = max([0] + [int(c) for t in g.atoms(sp.sin, sp.cos, sp.tan) for c in [abs(t.args[0].coeff(v))] if c.is_Integer and t.args[0].is_polynomial(v)])
        if not n or n > 12:
            return R
        out = {}
        for q in R:
            for k in range(-6 * n, 6 * n + 1):
                z = q + sp.pi * k / n
                at = self.val(z, {})
                if at is not None and abs(at) < far and abs(self.val(g, {v: mp.mpf(at)}) or 0) < 1e-9:
                    out.setdefault(round(at, 8), z)
        return [sp.simplify(out[k]) for k in sorted(out)]

    def decimals(self, g, v, far=20, n=900):
        f = lambda t: self.val(g, {v: mp.mpf(t)})
        T = [far * (2 * i / n - 1 + .00037) for i in range(n + 1)]
        Y = [f(t) for t in T]
        out = []
        for a, b, p, q in zip(T, T[1:], Y, Y[1:]):
            if p is None or q is None or p * q > 0:
                continue
            for _ in range(60):
                c = (a + b) / 2
                y = f(c)
                if y is None:
                    break
                a, b, p = (c, b, y) if p * y > 0 else (a, c, p)
            else:
                if abs(f(a) or 0) < 1e-6:
                    out.append(sp.Float((a + b) / 2, 17))
        return out

    def squared(self, g, v):
        R = [t for t in g.atoms(sp.Pow) if t.exp == sp.Rational(1, 2) and t.has(v)]
        if len(R) != 1:
            return []
        a, b = sp.Poly(sp.expand(g), R[0]).all_coeffs() if sp.expand(g).is_polynomial(R[0]) and sp.degree(sp.expand(g), R[0]) == 1 else (None, None)
        if a is None:
            return []
        try:
            with limit(3):
                return [r for r in sp.solve(sp.expand(a**2 * R[0].base - b**2), v) if not r.has(sp.I)]
        except (TimeUp, Exception):
            return []

    def shadow(self, G, C, v):
        """Boundaries for the variables before v: where two surfaces meet, and where one ends."""
        out = [g for g in G if not g.has(v)]
        H = [g for g in G if g.has(v)]
        polys = {}
        for g in H:
            if g.is_polynomial(v):
                P = sp.Poly(g, v)
                polys[g] = P
                out += P.all_coeffs()[:1]
                if P.degree() > 1:
                    out.append(P.discriminant())
        for g, h in itertools.combinations(H, 2):
            if g in polys and h in polys and polys[g].degree() + polys[h].degree() <= 6:
                try:
                    with limit(3):
                        out.append(sp.resultant(g, h, v))
                        continue
                except (TimeUp, Exception):
                    pass
            out += [a - b for a in C[g] for b in C[h]]
        for g in H:
            if g not in polys:
                out += [a - b for a, b in itertools.combinations(C[g], 2)]
                for c in C[g]:
                    out += self.inner(c)
        return self.simple([e for e in out if e.has(*self.xs)])

    # --- cells

    def split(self, xs, G):
        """Every cell of the space of xs: [(limits, point)]."""
        v = xs[-1]
        C = {g: self.solved(g, v) for g in G if g.has(v)}
        if len(xs) == 1:
            C = {g: self.all_turns(g, v, R) or (self.decimals(g, v) if self.numeric else R) for g, R in C.items()}
        base = self.split(xs[:-1], self.shadow(G, C, v)) if len(xs) > 1 else [([], {})]
        early = [g for g in self.conds if g.has(v) and not g.free_symbols & (set(self.xs) - set(xs))]      # can be decided already
        curves = list(dict.fromkeys(c for R in C.values() for c in R))
        out = []
        for lims, at in base:
            Y = []
            for c in sorted(curves, key=sp.count_ops):
                z = self.val(c, at)
                if z is not None and abs(z) < 1e15 and all(abs(z - w) > 1e-9 * max(1, abs(z)) for w, _ in Y):
                    Y.append((z, c))
            Y = [(-INF, -oo)] + sorted(Y, key=lambda q: q[0]) + [(INF, oo)]
            for (a, p), (b, q) in zip(Y, Y[1:]):
                point = {**at, v: mp.mpf(middle(a, b))}
                if any(not (self.val(g, point) or 0) > 0 for g in early):
                    continue
                out.append((lims + [(v, p, q)], point))
                self.cells += 1
                if self.cells > MOST:
                    raise NoLimits('the region has too many pieces')
        return out

    def describe(self, xs=None, most=8, cut=False):
        """[(integrand, limits)] with the variables in the order xs, outermost first. With cut, also cut along the axes,
        where an integrand such as 1/(x^2 + y^2)^(1/2) may be infinite at the corner."""
        xs = list(xs or self.xs)
        self.cells = 0
        parts = []
        for lims, at in self.split(xs, self.bounds() + (self.xs if cut else [])):
            if self.inside(at):
                parts.append((self.flat(at), lims))
        parts = parts if cut else joined(parts)
        if not self.fits(parts):
            raise NoLimits('the limits do not match the region')
        if len(parts) > most:
            raise NoLimits('the region has too many pieces')
        return parts

    def flat(self, at):
        """The integrand without |...|, as it is in the cell around this point."""
        f, n = self.f, lambda e: self.val(e, at) or 0
        for _ in range(4):
            T = [t for t in f.atoms(*FOLD) if not any(a.has(*FOLD) for a in t.args) and t.has(*self.xs)]
            if not T:
                break
            f = f.xreplace({t: (t.args[0] if n(t.args[0]) > 0 else -t.args[0]) if isinstance(t, sp.Abs) else sp.Integer(1 if n(t.args[0]) > 0 else -1) if isinstance(t, sp.sign)
                            else (max if isinstance(t, sp.Max) else min)(t.args, key=n) for t in T})
        return f

    # --- the test

    def holds(self, M, at):
        for v, a, b in M:
            lo, hi = (-INF if a == -oo else self.val(a, at)), (INF if b == oo else self.val(b, at))
            if lo is None or hi is None or not lo < at[v] < hi:
                return False
        return True

    def fits(self, parts, n=700, seed=9):
        """Do the limits and the inequalities agree at random points, near and far, and close to each limit?"""
        rng = random.Random(seed)
        size = [max([1.0] + [float(abs(z)) for z in self.at.values()])]
        P = [{v: mp.mpf(rng.uniform(-1, 1) * size[0] * rng.choice((.3, 1, 1.2, 2, 4, 15))) for v in self.xs} for _ in range(n)]
        for _, M in parts:
            for _ in range(160):
                at, left = {}, False
                for v, a, b in M:
                    lo, hi = (-INF if a == -oo else self.val(a, at)), (INF if b == oo else self.val(b, at))
                    if lo is None or hi is None or not lo < hi:
                        if not left:
                            return False
                        break
                    s, t = rng.random(), rng.choice((0, 0, 0, .003, -.003))        # a little outside now and then
                    s = rng.choice((s, s, s**5, 1 - s**5))                         # and often close to the ends
                    at[v] = mp.mpf(between(lo, hi, s) if not t or INF in (hi, -lo) else (lo if t < 0 else hi) + t * (hi - lo))
                    left = left or bool(t)
                else:
                    P.append(at)
        for at in P:
            k = sum(self.holds(M, at) for _, M in parts)
            if k > 1 or k != self.inside(at):
                return False
        return True


def between(lo, hi, s):
    s = min(max(s, 1e-6), 1 - 1e-6)
    return (2 * s - 1) / (s * (1 - s)) if hi == INF and lo == -INF else lo + s / (1 - s) if hi == INF else hi - s / (1 - s) if lo == -INF else lo + s * (hi - lo)


def middle(lo, hi):
    return .377 if (lo, hi) == (-INF, INF) else lo + 1.377 if hi == INF else hi - 1.377 if lo == -INF else lo + .47713 * (hi - lo)


def joined(parts):
    """Parts that differ in one variable only, where one ends as the other begins, made into one."""
    parts = list(parts)
    again = True
    while again:
        again = False
        for (i, (f, L)), (j, (g, M)) in itertools.permutations(enumerate(parts), 2):
            if f != g:
                continue
            D = [k for k in range(len(L)) if L[k] != M[k]]
            if len(D) == 1 and L[D[0]][2] == M[D[0]][1]:
                k = D[0]
                new = (f, L[:k] + [(L[k][0], L[k][1], M[k][2])] + L[k + 1:])
                parts = [q for n, q in enumerate(parts) if n not in (i, j)]
                parts.insert(min(i, j), new)
                again = True
                break
    return parts


def size(parts):
    """Fewer and simpler parts first."""
    return 12 * len(parts) + sum(sp.count_ops(a) + sp.count_ops(b) for _, M in parts for _, a, b in M)


def orders(xs):
    """The order as typed, its reverse, then the others."""
    P = list(itertools.permutations(xs))
    return [P[0], P[-1]] + [q for q in P[1:-1]]


# --- other coordinates

def other_coordinates(f, conds, xs, taken=()):
    """Polar, cylindrical and spherical coordinates, where x^2 + y^2 (+ z^2) in the problem makes them useful:
    [dict(name, text pieces, f, conds, xs)], the new integrand with its factor."""
    out = []
    names = ('rho', 'phi', 'psi') if {'r', 'theta'} & set(taken) else ('r', 'theta', 'phi')
    r, t, u = sp.Symbol(names[0], positive=True), sp.Symbol(names[1], real=True), sp.Symbol(names[2], real=True)
    c, s = sp.cos, sp.sin
    ways = []
    if len(xs) == 2:
        ways.append(('polar', dict(zip(xs, (r * c(t), r * s(t)))), r, (t, r), {t}))
    else:
        for k in (2, 0, 1):                                   # the axis: z first
            x, y = [v for i, v in enumerate(xs) if i != k]
            ways.append(('cylindrical', {x: r * c(t), y: r * s(t), xs[k]: xs[k]}, r, (t, r, xs[k]), {t}))
        ways.insert(0, ('spherical', dict(zip(xs, (r * s(u) * c(t), r * s(u) * s(t), r * c(u)))), r**2 * s(u), (t, u, r), {t, u}))
    for name, M, jac, new, angles in ways:
        def to(e):
            e = sp.trigsimp(sp.expand(e.subs(M, simultaneous=True)) if not e.has(sp.Function) else e.subs(M, simultaneous=True))
            e = sp.simplify(e)
            return e.replace(sp.Abs, lambda w: w if w == s(u) else sp.Abs(w))
        try:
            with limit(8):
                E = [to(e) for e in [f] + conds]
        except (TimeUp, Exception):
            continue
        round_ = [v for v in xs if M[v].has(*angles)]
        useful = False
        for old, e in zip([f] + conds, E):
            if sum(old.has(v) for v in round_) == len(round_):
                try:
                    K = [c for (n,), c in sp.Poly(sp.expand(e), r).terms() if n > 1]
                except Exception:
                    K = []
                useful = useful or not e.has(*angles) or any(not k.has(*angles) for k in K)
        if useful:
            out.append(dict(name=name, map=M, f=sp.simplify(E[0] * jac), conds=E[1:], jac=jac, xs=new, r=r, t=t, u=u if u in new else None))
    return out


class Round(Region):
    """A region in polar, cylindrical or spherical coordinates."""

    def __init__(self, way, at=None):
        super().__init__(way['f'], way['conds'], way['xs'], at)
        self.way, self.angle = way, way['t']

    def solved(self, g, v):
        R = super().solved(g, v)
        if v == self.angle or v == self.way['u']:                 # every turn
            near = [q for q in R if not q.free_symbols & set(self.xs)]
            R = [q for q in R if q not in near] + self.all_turns(g, v, near, 6.3)
        return R

    def describe(self, xs=None, most=8, cut=False):
        best = None
        base = list(self.conds)
        for lo in (sp.Integer(0), -sp.pi, -sp.pi / 2):
            self.conds = base + [self.angle - lo, lo + 2 * sp.pi - self.angle, self.way['r']] + ([self.way['u'], sp.pi - self.way['u']] if self.way['u'] is not None else [])
            try:
                P = super().describe(self.xs, most, cut)
            except NoLimits:
                continue
            finally:
                self.conds = base
            if best is None or size(P) < size(best) - 1:
                best = P
        if best is None:
            raise NoLimits('no limits in these coordinates')
        return best

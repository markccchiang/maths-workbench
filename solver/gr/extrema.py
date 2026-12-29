"""Largest and smallest values of a function of one or more variables, also under equations and inequalities.

Without conditions: the points where every derivative is 0, sorted by the second derivatives. With conditions: for every choice of
conditions that hold with '=', the points where the gradient of f is a combination of their gradients (Lagrange). Written as
determinants that must be 0, this needs no multipliers and includes the points where the conditions themselves have a corner.
A factor that a strict condition keeps from 0 (x for x > 0) is left out. When f and the equations repeat together (every variable
grown by pi), the points of one period are found and given for every whole number k.
"""
import itertools
import random

import mpmath as mp
import sympy as sp
from flint import arb, ctx

from .clock import TimeUp, limit
from .numeric import build
from .problem import Answer, Problem

KINDS = ('max', 'min', 'saddle', 'inflection')


NEAR = 'For at least one point the second derivatives do not decide. Its kind was judged from values close by.'


class Note(str):
    """Told under the answer, not in the list of how it was found."""

    def __bool__(self):
        return False


class Cannot(Exception):
    pass


def listed(v):
    """[(kind, value, point)]; the point is a tuple, or an equation when the value is taken all along a curve."""
    return [(str(k), y, at if isinstance(at, sp.Eq) else tuple(at)) for k, y, at in v]


# --- the points that can be extrema

POSITIVE = []                                                # e > 0 holds on the region (strict conditions): such a factor is never 0 there


def factors(e, skip=()):
    """The factors of which one must be 0, without those that never are (and those in skip, which are not 0 on the region)."""
    n, d = sp.fraction(sp.together(e))
    out = []
    for q in sp.Mul.make_args(sp.factor(n)):
        b = q.base if q.is_Pow and not isinstance(q, sp.exp) and q.exp.is_positive else q
        if b.is_number and b != 0 or isinstance(b, sp.exp) or b.is_Pow and (b.base == sp.E or b.exp.is_negative):
            continue
        if any(sp.expand(b - z) == 0 or sp.expand(b + z) == 0 for z in skip):
            continue
        out.append(b)
    return out


def products(e, skip=()):
    """sin 2x + sin 2y as 2 sin(x + y) cos(x - y), when that splits it into more factors: SymPy solves the factors one at a time,
    and finds no solution of the sum together with x - y = pi/3."""
    if not e.has(sp.sin, sp.cos):
        return e
    from sympy.simplify.fu import TR9
    try:
        with limit(4):
            q = sp.factor(TR9(e))
    except (TimeUp, Exception):
        return e
    return q if len(factors(q, skip)) > len(factors(e, skip)) else e


def zeros(E, xs, n_, skip=()):
    """Real solutions of the equations E: exact points, ('all', None) parts apart. Raises Cannot for families or no method."""
    E = [products(e, skip) for e in (sp.simplify(e) for e in E) if e != 0]
    if any(e.is_number for e in E):
        return []
    if not E:
        raise Cannot('every point qualifies')
    F = [[q for q in factors(e, skip) if q.free_symbols & set(xs)] for e in E]  # a factor such as a - b is taken not to be 0
    if any(not f for f in F):
        return []
    n = 1
    for f in F:
        n *= len(f)
    if n > 200:
        F = [[sp.Mul(*f)] for f in F]
    out = []
    P = {x: sp.Dummy(x.name) for x in xs}
    back = {v: k for k, v in P.items()}
    for pick in itertools.product(*F):
        pick = list(dict.fromkeys(q.xreplace(P) for q in pick))
        try:
            with limit(8):
                S = sp.solve(pick, list(P.values()), dict=True)
        except (NotImplementedError, TimeUp):                # formulas too long to be of use: the decimals below, if there are any
            if unnamed([q.xreplace(back) for q in pick], xs, [], None) is None:
                raise Cannot('no formula')
            continue
        for s in S:
            at = tuple(s.get(P[x], P[x]) for x in xs)
            if any(z.free_symbols & set(back) for z in at):
                if all(not _real(z.subs({q: sp.Rational(7, 10) for q in back}), n_) for z in at if not z.is_Symbol) and any(not z.is_Symbol for z in at):
                    continue                                 # x = i y: no real points beyond those found otherwise
                raise Cannot('endless points')
            if all(_real(z, n_) for z in at):
                at = tuple(tidy(z) for z in at)
                if any(z.has(sp.Float) for z in at):         # not one coordinate as a formula and one as a decimal
                    at = tuple(decimal(z) if z.is_number and z.has(sp.Pow) else z for z in at)
                if at not in out:
                    out.append(at)
    for at in unnamed(E, xs, out):                           # the others have no formula
        out.append(at)
    return out


def unnamed(E, xs, have, fail=()):
    """Real solutions of polynomial equations that SymPy did not give, as decimals."""
    from .rootsystem import eliminate
    if len(E) < len(xs) or any(e.free_symbols - set(xs) for e in E):
        return fail
    q = [sp.fraction(sp.together(e)) for e in E]
    P = [sp.expand(a) for a, _ in q]
    if not all(p.is_polynomial(*xs) and all(c.is_Rational for c in sp.Poly(p, *xs).coeffs()) for p in P):
        return fail
    try:
        with limit(6), mp.workdps(40):
            if len(xs) == 1:
                g = sp.Poly(sp.gcd_list(P), xs[0])
                g = sp.Poly(sp.quo(g, sp.gcd(g, g.diff(xs[0]))), xs[0])
                R = [(r,) for r in mp.polyroots([mp.mpf(int(c.p)) / int(c.q) for c in g.all_coeffs()], maxsteps=300, extraprec=200)] if g.degree() > 0 else []
            else:
                R = eliminate(P, xs, [build(e) for e in E], [build(d) for _, d in q])
                if R is None:
                    return fail
    except (TimeUp, Exception):
        return fail
    with mp.workdps(40):
        known = [[mp.re(mp.mpmathify(build(sp.sympify(z))({}))) for z in at] for at in have]
    out = []
    for r in R:
        if all(abs(mp.im(z)) < mp.mpf('1e-25') * (1 + abs(z)) for z in r) and not any(all(abs(mp.re(a) - b) < mp.mpf('1e-15') * (1 + abs(b)) for a, b in zip(r, k)) for k in known):
            out.append(tuple(sp.Integer(0) if abs(z) < mp.mpf('1e-30') else sp.Float(mp.nstr(mp.re(z), 32), 32) for z in r))
    return out


def decimal(z):
    """A real number as a decimal: root formulas can leave 1e-60 i behind."""
    return sp.re(z.evalf(32))


def tidy(z):
    z = sp.sympify(z)
    if z.has(sp.Float):
        return decimal(z) if z.is_number else z
    if z.is_number and sp.count_ops(z) > 45:                 # a root formula that fills the page
        return decimal(z)
    if z.has(sp.I):
        z = sp.re(z.expand(complex=True)) if z.is_number else z
    try:
        with limit(4):
            q = sp.radsimp(sp.simplify(z))
    except TimeUp:
        return decimal(z) if z.is_number else z
    return min((z, q), key=sp.count_ops)


def _real(z, n_):
    try:
        with mp.workdps(40):
            y = mp.mpmathify(build(sp.sympify(z))(n_))
            return bool(mp.isfinite(y) and abs(mp.im(y)) < mp.mpf('1e-25') * (1 + abs(y)))
    except Exception:
        return False


def written(e):
    """e = 0 with the constant on the right: x^2 + y^2 = 4."""
    e = sp.expand(e)
    if e.could_extract_minus_sign():
        e = -e
    if len(e.free_symbols) == 1:
        x = next(iter(e.free_symbols))
        if e.is_polynomial(x) and sp.degree(e, x) == 1:
            return sp.Eq(x, sp.radsimp(-e.coeff(x, 0) / e.coeff(x, 1)), evaluate=False)
    c = e.as_independent(*e.free_symbols, as_Add=True)[0] if e.is_Add else sp.Integer(0)
    if c.could_extract_minus_sign() or e.is_Add and len(e.args) == 2:
        return sp.Eq(e - c, -c, evaluate=False)
    return sp.Eq(e, 0, evaluate=False)


def shared(f, xs):
    """A factor that all the derivatives have: along it f has the same value, as x^2 (y^2 + 1) along x = 0."""
    N = [sp.fraction(sp.together(sp.diff(f, x)))[0] for x in xs]
    N = [z for z in N if sp.expand(z) != 0]
    try:
        g = sp.gcd_list(N) if len(N) > 1 else sp.factor(N[0]) if N else 1
    except sp.PolynomialError:
        return []
    out = []
    for b in factors(g) if sp.sympify(g).free_symbols & set(xs) else []:
        own = b.free_symbols & set(xs)
        if len(own) == 1 and b.free_symbols == own and b.is_polynomial() and sp.degree(b) > 1:
            x = own.pop()                                    # y^2 = 2/3 is two lines, with a value each
            out += [x - z for z, in zeros([b], [x], {})]
        elif own:
            out.append(b)
    return out


def critical(f, G, xs, n_, whole=False):
    """Points where f may be largest or smallest along G = 0. With whole, curves too, as a point followed by the equation."""
    if whole and not G and len(xs) > 1:
        H = shared(f, xs)
        if H:
            W = Place.bare(f, xs, n_)
            out = []
            for h in H:
                if h.free_symbols & set(xs):
                    out += along(W, f, [h], h, xs, n_)
            N = [sp.fraction(sp.together(sp.diff(f, x)))[0] for x in xs]
            g = sp.gcd_list([z for z in N if sp.expand(z) != 0])
            D = [sp.cancel(z / g) for z in N]
            return out + [at for at in zeros(D, xs, n_) if not any(sp.simplify(h.subs(dict(zip(xs, at)))) == 0 for h in H)]
    if len(G) >= len(xs):
        return zeros(G, xs, n_)
    grad = lambda e: [sp.diff(e, x) for x in xs]
    if not G:
        g = grad(f)
        out = zeros(g, xs, n_)
        for b in {q.base for e in g for q in e.atoms(sp.Pow) if q.exp.is_negative and q.base.free_symbols & set(xs)}:      # no derivative there, as for sqrt(x^2+y^2) at 0
            try:
                for at in zeros([b] + grad(b), xs, n_):
                    if at not in out and _real(f.subs(dict(zip(xs, at))), n_):
                        out.append(at)
            except Cannot:
                pass
        return out
    M = sp.Matrix([grad(f)] + [grad(g) for g in G])
    k = len(G) + 1
    minors = [sp.expand(M[:, list(c)].det()) for c in itertools.combinations(range(len(xs)), k)]
    skip = [z for z in POSITIVE if not any(sp.expand(z - g) == 0 or sp.expand(z + g) == 0 for g in G)]   # x > 0: x = 0 only on its own edge
    return zeros(minors + list(G), xs, n_, skip)


# --- corners

def kinks(f, xs):
    """The expressions inside |...| whose sign can change."""
    return sorted((q.args[0] for q in f.atoms(sp.Abs) if q.args[0].free_symbols & set(xs)), key=str)


def smooth(f, K, signs):
    """f with each |k| written as k, -k or 0."""
    return f.xreplace({sp.Abs(k): s * k for k, s in zip(K, signs)})


def patterns(W, K):
    """The signs that the expressions K really take, each on some part of the region."""
    B, out, here = [build(k) for k in K], set(), []
    n, rng = len(W.xs), random.Random(8)
    for i in range(1500 if n > 1 else 600):
        w = (1, 3, 10, 30)[i % 4]
        t = [mp.mpf(rng.uniform(-w, w)) for _ in range(n)]
        if W.E:
            t = W.onto(t) if i < 300 else None
        if t is not None and W.allowed(t):
            here.append(t)
    for i in range(1200 if W.ins and not W.E and here else 0):     # and from there up to the edges, where a piece can be small
        t = here[rng.randrange(len(here))]
        q = [a + mp.mpf(rng.gauss(0, 1)) * 2 ** -rng.randrange(7) for a in t]
        if W.allowed(q):
            here.append(q)
    for t in here:
        y = [mp.re(mp.mpmathify(b(W.env(t)))) for b in B]
        if all(abs(z) > 1e-12 for z in y):
            out.add(tuple(1 if z > 0 else -1 for z in y))
    return out


def gather(W, f, G, xs, n_, K, seen):
    """[(point or point + equation, is f smooth there?)] along G = 0, with corners: in each piece where no |...| changes its sign, and
    along every choice of places where some |...| is 0."""
    if not K:
        return [(at, True) for at in critical(f, G, xs, n_, True)]
    B, out = [build(k) for k in K], []
    for r in range(0, len(xs) - len(G) + 1):
        for T in itertools.combinations(range(len(K)), r):
            rest = [i for i in range(len(K)) if i not in T]
            for pick in itertools.product((1, -1), repeat=len(rest)):
                s = [0] * len(K)
                for i, z in zip(rest, pick):
                    s[i] = z
                if not any(all(a == 0 or a == b for a, b in zip(s, q)) for q in seen):
                    continue
                g, H = smooth(f, K, s), list(G) + [K[i] for i in T]
                try:
                    found = critical(g, H, xs, n_, True)
                except Cannot as z:
                    if 'formula' in str(z):
                        raise
                    if not T:
                        if not G:
                            raise Cannot('the function has the same value on a whole stretch, where $%s$' % sp.latex(g) if 'qualifies' in str(z) else 'endless points')
                        try:
                            out += [(at, False) for at in along(W, f, G, G[0], xs, n_) if not any(at == o for o, _ in out)]
                        except Cannot:
                            W.partly(G, G[0], B, s)
                        continue
                    found = along(W, f, H, K[T[0]], xs, n_)
                for at in found:
                    pt = at[:-1] if isinstance(at[-1], sp.Eq) else at
                    y = [mp.re(mp.mpmathify(b(W.env(W.num(pt))))) for b in B]
                    if any(a * b < -mp.mpf('1e-20') for a, b in zip(s, y)) or not T and any(abs(b) < mp.mpf('1e-20') for b in y):
                        continue
                    if pt is not at and not T:
                        e = at[-1].lhs - at[-1].rhs
                        try:
                            along(W, f, list(G) + [e], e, xs, n_)
                        except Cannot:                       # it holds on a part only
                            W.partly(list(G) + [e], e, B, s)
                            continue
                    if not any(at == o for o, _ in out):
                        out.append((at, not T))
    return out


# --- numbers

SPANS = {}                                                   # is the set bounded? It depends only on the conditions and their letters


class Place:
    """The problem at one set of values of the letters."""

    def __init__(self, p, n_):
        d = p.data
        self.f, self.xs, self.eqs, self.ins, self.n = d['f'], d['xs'], d['eqs'], d['ins'], n_
        self.F, self.E, self.I = build(d['f']), [build(e) for e in d['eqs']], [(build(e), s) for e, s in d['ins']]
        self.rng = random.Random(17)
        self.span, self.flat = None, None                    # flat: stretches of an edge with one value, set when there is a region
        self.K = [build(k) for k in kinks(d['f'], d['xs'])]

    @classmethod
    def bare(cls, f, xs, n_):
        return cls(Problem('extrema', '', dict(f=f, xs=xs, eqs=[], ins=[])), n_)

    def num(self, at):
        return [mp.re(mp.mpmathify(build(sp.sympify(z))(self.n))) for z in at]

    def env(self, t):
        return {**self.n, **dict(zip(self.xs, t))}

    def value(self, t):
        try:
            y = mp.mpmathify(self.F(self.env(t)))
            return mp.re(y) if mp.isfinite(y) and abs(mp.im(y)) < mp.mpf('1e-12') * (1 + abs(y)) else None
        except Exception:
            return None

    def allowed(self, t, strict=False, tol=mp.mpf('1e-12')):
        e = self.env(t)
        try:
            size = tol * (1 + max(abs(z) for z in t))**2
            return all(abs(g(e)) <= size for g in self.E) and all(mp.re(g(e)) > size if strict and s else mp.re(g(e)) >= -size for g, s in self.I)
        except Exception:
            return False

    def onto(self, t, G=None):
        """The closest place on the equations, by Newton's steps."""
        G = self.E if G is None else G
        for _ in range(30):
            e = self.env(t)
            y = mp.matrix([mp.re(g(e)) for g in G])
            if max(abs(z) for z in y) < mp.mpf(10)**(-mp.mp.dps + 6) * (1 + max(abs(z) for z in t))**2:
                return t
            h = mp.mpf(10)**(-mp.mp.dps // 3)
            if len(G) == 1:                         # one equation, as on a curve or a surface: the same step without mpmath's matrices, which took most of the time
                g = G[0]
                d = [(mp.re(g(self.env(t[:i] + [t[i] + h] + t[i + 1:]))) - mp.re(g(self.env(t[:i] + [t[i] - h] + t[i + 1:])))) / (2 * h) for i in range(len(t))]
                s = mp.fsum(z * z for z in d)
                if not s:
                    return None
                c = y[0] / s
                t = [a - z * c for a, z in zip(t, d)]
                continue
            J = mp.matrix([[(mp.re(g(self.env(t[:i] + [t[i] + h] + t[i + 1:]))) - mp.re(g(self.env(t[:i] + [t[i] - h] + t[i + 1:])))) / (2 * h) for i in range(len(t))] for g in G])
            try:
                w = J.T * mp.lu_solve(J * J.T, y)
            except (ZeroDivisionError, ValueError):
                return None
            t = [a - b for a, b in zip(t, w)]
        return None

    def near(self, t, r, k):
        """Allowed places at a distance of about r from t."""
        out = []
        for _ in range(k):
            u = [mp.mpf(self.rng.gauss(0, 1)) for _ in t]
            s = mp.sqrt(sum(z * z for z in u))
            q = [a + r * z / s for a, z in zip(t, u)]
            if self.E:
                q = self.onto(q)
                if q is None or max(abs(a - b) for a, b in zip(q, t)) > 3 * r:
                    continue
            if self.allowed(q, tol=mp.mpf('1e-13')):
                out.append(q)
        return out

    def partly(self, G, e, B, s):
        """f keeps its value on the part of G = 0 where the corners have the signs s: note the value, for it may be the best one."""
        if self.flat is None:
            raise Cannot('endless points')
        H, Y = [build(g) for g in G], []
        for _ in range(150):
            t = self.onto([mp.mpf(self.rng.uniform(-4, 4)) for _ in self.xs], H)
            if t is not None and self.allowed(t) and all(z == 0 or z * mp.re(mp.mpmathify(b(self.env(t)))) > 1e-12 for z, b in zip(s, B)):
                Y.append(self.value(t))
        Y = [y for y in Y if y is not None]
        if Y and max(Y) - min(Y) > mp.mpf('1e-20') * (1 + abs(Y[0])):
            raise Cannot('endless points')
        if Y:
            self.flat.append((written(e), Y[0]))

    def along(self, where):
        """The equations of a curve, with the conditions: each only once, or Newton's method fails."""
        e = sp.expand(where.lhs - where.rhs)
        return self.E if any(sp.expand(g - s * e) == 0 for g in self.eqs for s in (1, -1)) else [build(e)] + self.E

    def meets(self, at, where, strict=False):
        """Does the curve run through the region? A point where it only touches is listed as a point."""
        t, G = self.num(at), self.along(where)
        for i in range(250):
            r = (3, 1, .2, 8)[i % 4]
            q = self.onto([mp.mpf(self.rng.uniform(-r, r)) + (a if i % 2 else 0) for a in t], G)
            if q is not None and self.allowed(q, strict) and max(abs(a - b) for a, b in zip(q, t)) > 1e-6:
                return True
        return False

    def ridge(self, q, r):
        """The same place moved onto a corner of f close to it, where the largest and smallest values like to be."""
        k = self.rng.choice(self.K)
        z = self.onto(list(q), self.E + [k]) if len(self.E) < len(q) else None
        return z if z is not None and max(abs(a - b) for a, b in zip(z, q)) < r else None

    def kind(self, t):
        """'min', 'max', 'saddle' or '' from values close by."""
        y = self.value(t)
        sign = lambda v: 0 if abs(v - y) <= mp.mpf(10)**(-mp.mp.dps + 8) * (1 + abs(y)) else 1 if v > y else -1
        size, found = 1 + max(abs(z) for z in t), []
        for r in (mp.mpf('1e-2'), mp.mpf('1e-3')):
            r *= size
            Q = self.near(t, r, 150 if len(t) > 1 else 12)
            if self.K and len(t) > 1:
                Q += [z for q in Q[:60] for z in [self.ridge(q, 2 * r)] if z is not None and r / 3 < max(abs(a - b) for a, b in zip(z, t))]
            V = [(v, q) for q in Q for v in [self.value(q)] if v is not None]
            if not V:
                return ''
            S = {sign(v) for v, _ in V}
            if not {1, -1} <= S and len(t) - len(self.E) > 1:      # the other sign may hold only in a thin wedge, as for (y-x^2)(y-3x^2)
                for s in (1, -1):
                    from_ = []                               # the best ones, not all from the same side
                    for v, q in sorted(V, key=lambda z: -s * z[0]):
                        if len(from_) < 5 and all(max(abs(a - b) for a, b in zip(q, o)) > r / 2 for _, o in from_):
                            from_.append((v, q))
                    for v, q in from_:
                        w = r / 10
                        for _ in range(100):
                            z = [a + w * mp.mpf(self.rng.gauss(0, 1)) for a in q]
                            if self.E:
                                z = self.onto(z)
                            if z is not None and self.K and self.rng.random() < .4:
                                z = self.ridge(z, r) or z
                            if z is None:
                                break
                            d = mp.sqrt(sum((a - b)**2 for a, b in zip(z, t)))
                            if not self.E and not self.K and d:
                                z = [b + (a - b) * r / d for a, b in zip(z, t)]
                            u = self.value(z) if r / 2 < d < 2 * r and self.allowed(z, tol=mp.mpf('1e-13')) else None
                            if u is not None and s * (u - v) > 0:
                                v, q = u, z
                            else:
                                w *= mp.mpf('.85')
                        S.add(sign(v))
            found.append('saddle' if {1, -1} <= S else 'min' if 1 in S else 'max' if -1 in S else '')
        return found[0] if found[0] == found[1] else ''

    def level(self, t):
        """Is the slope 0 at t? Then the change of f over a distance r shrinks faster than r."""
        y, q = self.value(t), []
        for r in (mp.mpf('1e-4'), mp.mpf('1e-7')):
            V = [abs(v - y) for v in map(self.value, self.near(t, r, 30)) if v is not None]
            q.append(max(V or [mp.mpf(1)]) / r)
        return q[1] <= q[0] / 20 + mp.mpf('1e-15')

    def far(self, R):
        """Allowed places at a distance of about R: is the set without end?"""
        n, out = len(self.xs), []
        for _ in range((150 if self.E else 400) if n > 1 else 2):
            u = [mp.mpf(self.rng.gauss(0, 1)) for _ in range(n)] if n > 1 else [mp.mpf((-1)**_)]
            s = mp.sqrt(sum(z * z for z in u))
            q = [R * z / s for z in u]
            if self.E:
                q = self.onto(q)
                if q is None or not R / 5 < mp.sqrt(sum(z * z for z in q)):
                    continue
            if self.allowed(q, tol=mp.mpf('1e-10')):
                out.append(q)
        return out

    def bounded(self):
        if not self.E and not self.I:
            return False
        own = set().union(*[e.free_symbols for e in self.eqs], *[e.free_symbols for e, _ in self.ins])
        mark = (tuple(self.eqs), tuple(self.ins), tuple(sorted((str(k), str(v)) for k, v in self.n.items() if k in own)))
        if self.span is None:
            self.span = SPANS.get(mark)
        if self.span is None:
            with mp.workdps(18):
                self.span = not any(self.far(mp.mpf(R)) for R in (60, 2000))
                if self.span and self.I and not self.E:      # thin strips along the axes
                    self.span = not any(self.allowed([mp.mpf(s * 500) if i == j else mp.mpf(c) for i in range(len(self.xs))])
                                        for j in range(len(self.xs)) for s in (1, -1) for c in (0, .1, 1, -1, -.1))
            SPANS[mark] = self.span
        return self.span


def second_order(f, G, xs, at, n_):
    """The kind from second derivatives, or '' when they do not decide."""
    with mp.workdps(40):
        sub = dict(zip(xs, at))
        num = lambda e: mp.re(mp.mpmathify(build(sp.sympify(e.subs(sub, simultaneous=True)))(n_)))
        n = len(xs)
        try:
            H = mp.matrix([[num(sp.diff(f, x, y)) for y in xs] for x in xs])
            if G:
                J = mp.matrix([[num(sp.diff(g, x)) for x in xs] for g in G])
                g = mp.matrix([num(sp.diff(f, x)) for x in xs])
                A = J * J.T
                if abs(mp.det(A)) < mp.mpf('1e-20'):
                    return ''
                lam = mp.lu_solve(A, J * g)
                for i, q in enumerate(G):
                    H -= lam[i] * mp.matrix([[num(sp.diff(q, x, y)) for y in xs] for x in xs])
                Q = mp.eye(n) - J.T * mp.lu_solve(A, J) if len(G) > 1 else mp.eye(n) - J.T * J / A[0]
                E, V = mp.eigsy(Q)
                T = mp.matrix(n, n - len(G))
                c = 0
                for i in range(n):
                    if E[i] > .5:
                        for r in range(n):
                            T[r, c] = V[r, i]
                        c += 1
                H = T.T * H * T
            E = [e for e in mp.eigsy(H, eigvals_only=True)]
        except Exception:
            return ''
        size = max(abs(e) for e in E)
        if size == 0 or not mp.isfinite(size):
            return ''
        if any(e > mp.mpf('1e-18') * size for e in E) and any(e < -mp.mpf('1e-18') * size for e in E):
            return 'saddle'
        if any(abs(e) <= mp.mpf('1e-18') * size for e in E):
            return ''
        return 'min' if E[0] > 0 else 'max'


# --- the answer

def study(p, n_):
    """(result rows, all the points compared with their values, notes) at the values n_ of the letters; points and values are exact."""
    POSITIVE[:] = [e for e, strict in p.data['ins'] if strict]
    try:
        return _study(p, n_)
    finally:
        POSITIVE[:] = []


def _study(p, n_):
    d = p.data
    f, xs, eqs, ins = d['f'], d['xs'], d['eqs'], d['ins']
    W, K = Place(p, n_), kinks(f, xs)
    with mp.workdps(40):
        val = lambda at: tidy(f.subs(dict(zip(xs, at)), simultaneous=True))
        if not ins and (not eqs or not W.bounded()):
            rows, notes = [], []
            P = repeat(f, eqs, xs) if eqs and not K else None          # f and the equations repeat together: points for every k
            found = gather(W, f, list(eqs), xs, n_, K, patterns(W, K) if K else ())
            if P is not None:
                found = [(at, plain) for at, plain in one_period(W, f, list(eqs), xs, P, [a for a, _ in found if not isinstance(a[-1], sp.Eq)])]
            for at, plain in found:
                where = None
                if isinstance(at[-1], sp.Eq):
                    at, where = at[:-1], at[-1]
                t = W.num(at)
                if W.value(t) is None or not W.allowed(t):
                    continue
                g = smooth(f, K, [1 if z > 0 else -1 for z in W.num([k.subs(dict(zip(xs, at)), simultaneous=True) for k in K])]) if K and plain else f
                k = second_order(g, eqs, xs, at, n_) if plain else ''
                if not k:
                    k = W.kind(t)
                    notes = notes or ([NEAR] if plain else [])
                if not plain and k == 'saddle':
                    continue                                 # on a corner, and neither: the slope is not 0 there
                if k == 'saddle' and not eqs and on_edge(W, t):
                    continue                                 # where f stops being real, as at the rim of sqrt(1 - x^2 - y^2): not a stationary point
                if where is not None:
                    other = [W.kind(q) for q in curve(W, where, t)]
                    if any(o != k for o in other):
                        raise Cannot('all of the curve %s = %s qualifies, and its kind changes along it' % (where.lhs, where.rhs))
                if not k:
                    raise Cannot('the kind of the point (%s) could not be decided' % ', '.join(map(str, at)))
                y = val(at)
                if P is not None and where is None:
                    at = tuple(sp.expand(a + EVERY * q) for a, q in zip(at, P))
                rows.append((k if k != 'saddle' or len(xs) - len(eqs) > 1 else 'inflection', y, at if where is None else where))
            return rows, rows, notes
        C, tags, seen, W.flat = [], {}, patterns(W, K) if K else (), []
        for r in range(0, len(xs) - len(eqs) + 1):
            for S in itertools.combinations([e for e, _ in ins], r):
                try:
                    found = shifted(f, xs, list(eqs) + list(S), [at for at, _ in gather(W, f, list(eqs) + list(S), xs, n_, K, seen)], W)
                except Cannot as z:
                    if 'endless' not in str(z) and 'qualifies' not in str(z) or not (eqs or S):
                        raise
                    if S and any(tags.get(q) is not None for q in tags) and len(S) > 1:
                        continue                             # a part of an edge met before
                    found = along(W, f, list(eqs) + list(S), (S or eqs)[0], xs, n_)
                for at in found:
                    where = None
                    if at and isinstance(at[-1], sp.Eq):
                        at, where = at[:-1], at[-1]
                    t = W.num(at)
                    runs = where is not None and W.meets(at, where)
                    if not runs:
                        where = None
                    one = at if where is None else (at, where)
                    if W.value(t) is not None and (runs or W.allowed(t)) and one not in tags:
                        C.append(one)
                        tags[one] = where
        C = [at for at in C if tags[at] is not None or not any(q is not None and abs((q.lhs - q.rhs).subs(dict(zip(xs, at))).subs(_sub(n_)).evalf(30)) < 1e-20 and abs(W.value(W.num(at)) - W.value(W.num(o[0]))) < 1e-20 for o, q in tags.items())]
        bare = lambda at: at if tags[at] is None else at[0]
        if not C:
            raise Cannot('no point was found that meets the conditions')
        V = [(W.value(W.num(bare(at))), val(bare(at)), at) for at in C]
        notes, rows = [], []
        open_ = not W.bounded()
        outer = [W.value(q) for R in (60, 2000) for q in W.far(mp.mpf(R))] if open_ else []
        outer = [y for y in outer if y is not None]
        for k, best, s in (('max', max(v[0] for v in V), 1), ('min', min(v[0] for v in V), -1)):
            word = 'largest' if k == 'max' else 'smallest'
            if open_ and (not outer or any(s * (y - best) > -mp.mpf('1e-12') * (1 + abs(best)) for y in outer)):
                notes.append('The region has no end, and no %s value was found on it.' % word)
                continue
            top = [v for v in V if abs(v[0] - best) < mp.mpf('1e-25') * (1 + abs(best))]
            part = next((e for e, y in W.flat if abs(y - best) < mp.mpf('1e-20') * (1 + abs(best))), None)
            if part is not None:
                raise Cannot('the function has its %s value, $%s$, on a whole stretch where $%s$' % (word, sp.latex(top[0][1]), sp.latex(part)))
            in_ = [v for v in top if (W.meets(bare(v[2]), tags[v[2]], True) if tags[v[2]] is not None else W.allowed(W.num(bare(v[2])), True))]
            if not in_:
                notes.append('There is no %s value: the values come as close as you like to %s at (%s), which does not belong to the region.' % (word, top[0][1], ', '.join(map(str, bare(top[0][2])))))
            rows += [(k, v[1], tags[v[2]] if tags[v[2]] is not None else v[2]) for v in in_]
        return rows, [('', v[1], tags[v[2]] if tags[v[2]] is not None else v[2]) for v in sorted(V, key=lambda v: -v[0])], notes


EVERY = sp.Symbol('k', integer=True)                        # the points (x0 + k T, y0 + k T, ...) for every whole number k


def repeat(f, eqs, xs):
    """T for which f and the equations do not change when every variable grows by T (pi or 2 pi), else None."""
    if not f.has(sp.sin, sp.cos, sp.tan) or not all(x in f.free_symbols or any(x in e.free_symbols for e in eqs) for x in xs):
        return None
    for T in (sp.pi, 2 * sp.pi):
        S = {x: x + T for x in xs}
        try:
            with limit(6):
                if all(sp.simplify(sp.expand_trig(e.subs(S, simultaneous=True)) - sp.expand_trig(e)) == 0 for e in [f] + list(eqs)):
                    return tuple(T for _ in xs)
        except TimeUp:
            return None
    return None


def one_period(W, f, G, xs, P, found):
    """The points of one period: those found, and those a quarter, a half or three quarters of a period along that still meet the
    equations for a largest or smallest value (SymPy names one solution of tan 2x = -1, not both in a period)."""
    grad = lambda e: [sp.diff(e, x) for x in xs]
    M = sp.Matrix([grad(f)] + [grad(g) for g in G])
    E = [build(e) for e in [M[:, list(c)].det() for c in itertools.combinations(range(len(xs)), len(G) + 1)] + list(G)]
    T = W.num(P)
    out, seen = [], []
    for at in found:
        for j in range(4):
            q = tuple(a + sp.Rational(j, 4) * b for a, b in zip(at, P))
            t = W.num(q)
            try:
                if any(abs(e(W.env(t))) > mp.mpf('1e-20') for e in E):
                    continue
            except Exception:
                continue
            r = [mp.fmod(z, w) for z, w in zip(t, T)]             # the same point a whole period along is the same family
            r = [z + w if z < 0 else z for z, w in zip(r, T)]
            if any(all(abs(a - b) < mp.mpf('1e-15') or abs(abs(a - b) - w) < mp.mpf('1e-15') for a, b, w in zip(r, o, T)) for o in seen):
                continue
            seen.append(r)
            out.append((q, True))
    return out


def on_edge(W, t, r=mp.mpf('1e-6')):
    """f is not real at some places right beside t (its imaginary part not small next to its real part)."""
    for d in itertools.product((-1, 0, 1), repeat=len(t)):
        if not any(d):
            continue
        try:
            y = mp.mpmathify(W.F(W.env([a + r * b for a, b in zip(t, d)])))
        except Exception:
            return True
        if not mp.isfinite(y) or abs(mp.im(y)) > mp.mpf('1e-9') * abs(y):
            return True
    return False


def curve(W, at, t, k=5):
    """A few other points of the curve."""
    G, out = W.along(at), []
    for _ in range(30):
        q = W.onto([mp.mpf(W.rng.uniform(-3, 3)) for _ in t], G)
        if q is not None and len(out) < k:
            out.append(q)
    return out


def _sub(n_):
    return {k: sp.Float(str(v), 30) for k, v in n_.items()}


def shifted(f, xs, G, found, W):
    """sin x repeats, so each point found does too, as far as the region goes."""
    if not found or not f.has(sp.sin, sp.cos, sp.tan):
        return found
    P = []
    for x in xs:
        T = next((T for T in (sp.pi, 2 * sp.pi) if f.has(x) and sp.simplify(sp.expand_trig(f.subs(x, x + T)) - sp.expand_trig(f)) == 0), None)
        P.append([0] if T is None else [k * T for k in range(-12, 13)])
    E, out = [build(g) for g in G], []
    for at in found:
        if isinstance(at[-1], sp.Eq):
            out.append(at)
            continue
        t = W.num(at)
        for s in itertools.product(*P):
            z = [a + W.num([b])[0] if b != 0 else a for a, b in zip(t, s)]
            if W.allowed(z) and all(abs(g(W.env(z))) < 1e-20 for g in E):
                q = tuple(a + b for a, b in zip(at, s))
                if q not in out:
                    out.append(q)
    return out


def along(W, f, G, e, xs, n_):
    """f is the same all along G = 0: one exact point of it, followed by the equation e = 0 that names it."""
    t0 = None
    for _ in range(12):
        t = W.onto([mp.mpf(W.rng.uniform(-3, 3)) for _ in xs], [build(g) for g in G])
        if t is None:
            continue
        y = W.value(t)
        if y is None or t0 is not None and abs(y - t0) > mp.mpf('1e-20') * (1 + abs(y)):
            raise Cannot('endless points')
        t0 = y
    if t0 is None:
        return []                                            # no real points there
    for keep in itertools.combinations(xs, len(G)):
        for rest in (0, 1):
            E = [g.subs({z: rest for z in xs if z not in keep}) for g in G]
            for s in sp.solve([g for g in E if g != 0], list(keep), dict=True) if all(g == 0 or not g.is_number for g in E) else []:
                at = tuple(sp.sympify(s.get(z, rest)) for z in xs)
                if all(not z.free_symbols & set(xs) and _real(z, n_) for z in at) and W.allowed(W.num(at)):
                    return [at + (written(e),)]
    raise Cannot('endless points')


def key(v):
    return (KINDS.index(v[0]), str(v[2]))


def samples(p, n, seed=3, more=()):
    from .sample import values
    from .types.integral import _num
    if not p.letters:
        return [{}]
    rng, out = random.Random(seed), []
    for _ in range(n):
        v = values(p.letters, p.conditions + p.assumed + list(more), rng, whole={s for s in p.letters if s.is_integer})
        if v is not None:
            out.append(_num(v))
    return out


def work(p, n=18):
    """[(rows, notes, conditions)], the case met most often first. More than one when the answer depends on the letters."""
    if 'cases' in p.data:
        return p.data['cases']
    seen, points = [], []
    for n_ in samples(p, n if p.letters else 1):
        rows, C, notes = study(p, n_)
        seen.append((n_, tuple(sorted(rows, key=key)), tuple(notes)))
        points += [(y, at) for _, y, at in C if (y, at) not in points]
    if not seen:
        raise Cannot('no values of the letters meet the conditions')
    kinds = sorted({r[1:] for r in seen}, key=lambda k: -sum(k == r[1:] for r in seen))
    if len(kinds) == 1:
        out = [(*kinds[0], [])]
    else:
        from .numeric import cond
        from .scope import candidates
        own = natural(p, points)
        C = [[c] for c in own + candidates(p.letters)] + [[a, b] for i, a in enumerate(own) for b in own[i + 1:]]
        truth = {}

        def holds(c, i):
            if (c, i) not in truth:
                truth[c, i] = bool(cond(c)(seen[i][0]))
            return truth[c, i]
        out = []
        for k in kinds[:6]:
            c = next((c for c in C if all(all(holds(q, i) for q in c) == (r[1:] == k) for i, r in enumerate(seen))), None)
            if c is not None:
                out.append((*k, c))
        if not out:
            raise Cannot('the answer depends on the values of the letters in a way that could not be separated into simple cases. Please give them values, for example with  for a=2')
    p.data['cases'] = out
    return out


def natural(p, points):
    """Conditions the problem suggests: which of two values is larger, whether a point lies in the region, the signs of second derivatives."""
    d, G = p.data, []
    xs, own = d['xs'], set(p.letters)
    P = [(y, at) for y, at in points if not isinstance(at, sp.Eq)][:12]
    G += [a - b for (a, _), (b, _) in itertools.combinations(points[:12], 2)]
    for _, at in P:
        S = dict(zip(xs, at))
        G += [e.subs(S, simultaneous=True) for e, _ in d['ins']]
        if not kinks(d['f'], xs) and not d['ins']:
            H = sp.hessian(d['f'], xs).subs(S, simultaneous=True)
            G += [H[0, 0], H.det()]
    out = []
    for g in dict.fromkeys(G):
        try:
            F = sp.factor_list(sp.numer(sp.together(sp.simplify(g))))[1]
        except (sp.PolynomialError, AttributeError):
            continue
        for q, _ in F:
            if q.free_symbols and q.free_symbols <= own and not q.is_positive and not q.is_negative:
                parts = sp.Add.make_args(sp.expand(q))
                l = sp.Add(*[t for t in parts if not t.could_extract_minus_sign()])
                r = -sp.Add(*[t for t in parts if t.could_extract_minus_sign()])
                if len(parts) == 2 and len(q.free_symbols) == 1 and l.free_symbols and not r.free_symbols:
                    s = next(iter(q.free_symbols))
                    z = [w for w in sp.solve(q, s) if w.is_real]
                    out += [f(s, w) for w in z for f in (sp.Gt, sp.Lt)]
                out += [c for c in (sp.Gt(l, r), sp.Lt(l, r)) if c not in (sp.true, sp.false)]
    return list(dict.fromkeys(out))


def why(p):
    """Why there is no answer, for the page."""
    d = p.data
    try:
        with limit(8):
            work(p)
    except Cannot as z:
        if 'endless' not in str(z) and 'formula' not in str(z):
            return str(z)
        if 'formula' in str(z):
            return 'the equations for the points have no formula the solver knows'
    except (TimeUp, Exception):
        pass
    if not d['ins'] and d['f'].has(sp.sin, sp.cos, sp.tan):
        return 'a function that repeats can have endless maxima and minima. Please give a region, for example  0<=x<=2*pi'
    return ''


def short(e):
    """Decimals with 12 digits, to show; the checks use all 32."""
    return e.xreplace({z: sp.Float(z, 12) for z in e.atoms(sp.Float)}) if isinstance(e, sp.Basic) else e


def value(rows):
    return sp.Tuple(*[sp.Tuple(sp.Symbol(k), y, at if isinstance(at, sp.Eq) else sp.Tuple(*at)) for k, y, at in rows])


def answers(p, seconds=25):
    try:
        with limit(seconds):
            got = work(p)[0]
            if got:
                yield Answer(value(got[0]), 'critical', conditions=got[2], steps=[Note(z) for z in got[1]])
    except (TimeUp, Cannot, NotImplementedError):
        return


# --- intervals

def ball(e, env):
    """The values of e on a box, as an Arb interval; ValueError where it has none."""
    if e in env:
        return env[e]
    if e.is_Rational:
        return arb(int(e.p)) / int(e.q)
    if e.is_number:
        return arb(str(sp.N(e, 25)))
    if e.is_Add:
        return sum((ball(a, env) for a in e.args), arb(0))
    if e.is_Mul:
        r = arb(1)
        for a in e.args:
            r = r * ball(a, env)
        return r
    if isinstance(e, sp.Abs):
        return abs(ball(e.args[0], env))
    if isinstance(e, sp.sign):                               # every slope that a corner can have
        b = ball(e.args[0], env)
        return arb(0, 1) if b.contains(0) else arb(1 if b > 0 else -1)
    if e.is_Pow or isinstance(e, sp.exp):
        b, k = e.as_base_exp()
        if b == sp.E:
            return ball(k, env).exp()
        b = ball(b, env)
        if k.is_Integer:
            if int(k) % 2 == 0 and b.contains(0) and k > 0:
                return arb(0).union((abs(b).upper())**int(k))
            return b**int(k)
        if k == sp.S.Half:
            return b.sqrt()
        return b**ball(k, env)
    n = {'sin': arb.sin, 'cos': arb.cos, 'tan': arb.tan, 'sinh': arb.sinh, 'cosh': arb.cosh, 'tanh': arb.tanh, 'log': arb.log, 'atan': arb.atan}.get(type(e).__name__)
    if n is None or len(e.args) != 1:
        raise ValueError('not covered')
    return n(ball(e.args[0], env))


def ruled_out(W, rows, seconds=8, reach=10):
    """Interval arithmetic over boxes. Without conditions: every box where all derivatives can be 0 lies at a point of the answer.
    With them: no allowed place has a value beyond the answer's. True, False (cannot say)."""
    import time
    end = time.monotonic() + seconds
    xs = W.xs
    S = {k: sp.Rational(str(mp.nstr(v, 15))) for k, v in W.n.items()}
    sub = lambda e: sp.sympify(e).subs(S)
    before, ctx.prec = ctx.prec, 64
    try:
        box = [(-reach, reach)] * len(xs)
        todo = [box]
        loc = not W.I and (not W.E or not W.bounded())
        if loc and W.E:
            return False
        pts = [[float(z) for z in W.num(at)] for _, _, at in rows if not isinstance(at, sp.Eq)]
        lines = [sub(at.lhs - at.rhs) for _, _, at in rows if isinstance(at, sp.Eq)]
        if loc:
            G = [sub(sp.diff(W.f, x)) for x in xs]
        else:
            G = [sub(e) for e in W.eqs]
            I = [sub(e) for e, _ in W.ins]
            f = sub(W.f)
            y = {k: float(sp.re(sp.N(sub(v)))) for k, v, _ in rows}
            if set(y) != {'max', 'min'}:
                return False
            eps = 1e-3 * max(y['max'] - y['min'], 1e-6)
            todo = [[(-60.1, 60.1)] * len(xs)]
        n = 0
        while todo:
            b = todo.pop()
            n += 1
            if n % 50 == 0 and time.monotonic() > end:
                return False
            env = {x: arb((lo + hi) / 2, (hi - lo) / 2 * 1.0000001) for x, (lo, hi) in zip(xs, b)}
            wide = max(hi - lo for lo, hi in b)

            def at0(e):
                try:
                    q = ball(e, env)
                    return not q.is_finite() or q.contains(0)
                except ZeroDivisionError:
                    return True
            if not all(at0(g) for g in G):
                continue
            if loc:
                if wide < .02 and any(at0(h) for h in lines):
                    continue
                if wide < .02 and any(all(lo - .05 <= t <= hi + .05 for t, (lo, hi) in zip(q, b)) for q in pts):
                    continue
            else:
                if any(q.is_finite() and q < 0 for q in (ball(e, env) for e in I)):
                    continue
                q = ball(f, env)
                if q.is_finite() and q < y['max'] + eps and q > y['min'] - eps:
                    continue
            if wide < 1e-4:
                return False
            i = max(range(len(b)), key=lambda i: b[i][1] - b[i][0])
            lo, hi = b[i]
            m = lo + (hi - lo) * .4987
            todo += [b[:i] + [(lo, m)] + b[i + 1:], b[:i] + [(m, hi)] + b[i + 1:]]
        return True
    finally:
        ctx.prec = before


# --- worked steps

def steps(p, a):
    from .worked import L as tex, node
    L = lambda e: tex(short(e))
    d = p.data
    f, xs, eqs, ins = d['f'], d['xs'], d['eqs'], d['ins']
    n_ = samples(p, 1, more=a.conditions)[0]
    vec = lambda F: r'\left(%s\right)' % r',\ '.join(L(z) for z in F) if len(F) > 1 else L(F[0])
    edge = lambda e: L(written(e))
    rows, C, _ = study(p, n_)
    out = []
    word = {'min': 'a minimum', 'max': 'a maximum', 'saddle': 'a saddle point', 'inflection': 'neither a maximum nor a minimum'}
    show = lambda at: (vec(at) if len(xs) > 1 else '%s = %s' % (L(xs[0]), L(at[0]))) if not isinstance(at, sp.Eq) else L(at)
    at_ = lambda at: ('at $%s$' % show(at)) if not isinstance(at, sp.Eq) else 'all along $%s$' % L(at)
    if kinks(f, xs):
        return corner_steps(p, n_, rows, C, show, at_, edge)
    D = [sp.factor(sp.diff(f, x)) for x in xs]
    if not eqs and not ins:
        out.append(node('At a maximum or minimum inside, every derivative is $0$', [node((r'$\frac{\partial f}{\partial %s} = %s = 0$' if len(xs) > 1 else r'$\frac{df}{d%s} = %s = 0$') % (L(x), L(g))) for x, g in zip(xs, D)]))
        if not C:
            return out + [node('These equations have no real solution together, so there is no maximum or minimum')]
        out.append(node('The solutions are $%s$' % r',\quad '.join(show(at) for _, _, at in C)))
        H = sp.Matrix([[sp.simplify(sp.diff(f, x, y)) for y in xs] for x in xs])
        if len(xs) == 2:
            q = sp.factor(H.det())
            out.append(node(r'Second derivatives: $f_{%s%s} = %s$, $f_{%s%s} = %s$, $f_{%s%s} = %s$, and $D = f_{%s%s} f_{%s%s} - f_{%s%s}^{2} = %s$' % (
                *(L(xs[0]),) * 2, L(H[0, 0]), L(xs[0]), L(xs[1]), L(H[0, 1]), *(L(xs[1]),) * 2, L(H[1, 1]), *(L(xs[0]),) * 2, *(L(xs[1]),) * 2, L(xs[0]), L(xs[1]), L(q))))
        else:
            out.append(node('The second derivatives form the matrix $%s$' % L(H) if len(xs) > 1 else "The second derivative is $f'' = %s$" % L(H[0, 0])))
        own = []
        for k, y, at in C:
            if isinstance(at, sp.Eq):
                own.append(node('All along $%s$ the value is $%s$, and the values close by show %s' % (L(at), L(y), word[k])))
                continue
            S = dict(zip(xs, at))
            h = H.subs(S, simultaneous=True).applyfunc(sp.simplify)
            sure = second_order(f, [], xs, at, n_)
            if not sure:
                why = 'the second derivatives do not decide; the values close by show %s' % word[k]
            elif len(xs) == 2:
                D2 = sp.simplify(h.det())
                why = '$D = %s %s 0$' % (L(D2), '<' if k == 'saddle' else '>') + ('' if k == 'saddle' else ' and $f_{%s%s} = %s %s 0$' % (L(xs[0]), L(xs[0]), L(h[0, 0]), '>' if k == 'min' else '<')) + ': ' + word[k]
            elif len(xs) == 1:
                why = "$f'' = %s %s 0$: %s" % (L(h[0, 0]), '>' if k == 'min' else '<', word[k])
            else:
                m = [sp.simplify(h[:i, :i].det()) for i in range(1, len(xs) + 1)]
                why = 'the determinants of the upper left corners are $%s$, so this is %s' % (r',\ '.join(L(z) for z in m), word[k])
            own.append(node('At $%s$: %s, with the value $%s$' % (show(at), why, L(y))))
        return out + [node('Sort the points by the second derivatives', own)]
    G = list(eqs)
    if eqs and not ins:
        lam = [sp.Symbol('lambda' if len(G) == 1 else 'lambda_%d' % (i + 1)) for i in range(len(G))]
        out.append(node(r'Lagrange: at a largest or smallest value on $%s$, $\nabla f$ is a combination of the gradients of the conditions' % r',\ '.join(edge(g) for g in G),
                        [node(r'$%s = %s$' % (L(g), L(sum(l * sp.factor(sp.diff(q, x)) for l, q in zip(lam, G))))) for x, g in zip(xs, D)]))
        out.append(node('Together with the %s this gives' % ('condition' if len(G) == 1 else 'conditions'), [node('$%s = %s$, where $f = %s$' % (vec(xs), vec(at), L(y)) if not isinstance(at, sp.Eq) else '$%s$, where $f = %s$' % (show(at), L(y))) for _, y, at in C]))
        if W_bounded(p, n_):
            out.append(node('The condition describes a set that is closed and bounded, so a largest and a smallest value exist, and they are among these'))
        else:
            out.append(node('The set has no end, so each point is compared with the places close to it', [node('%s: %s' % (at_(at)[0].upper() + at_(at)[1:], word[k])) for k, _, at in rows]))
    else:
        if eqs:
            out.append(node('The condition $%s$ holds everywhere below' % r',\ '.join(edge(g) for g in G)))
        inner = []
        for r in range(0, len(xs) - len(eqs) + 1):
            for S in itertools.combinations([e for e, _ in ins], r):
                try:
                    P = critical(f, G + list(S), xs, n_)
                    if len(G) + r < len(xs):
                        P = shifted(f, xs, G + list(S), P, Place(p, n_))
                except Cannot:
                    if not S:
                        inner.append(node('Every derivative is $0$ along a whole curve: $%s$' % r',\ '.join(L(at) for _, _, at in C if isinstance(at, sp.Eq))))
                        continue
                    if r > 1:
                        continue
                    inner.append(node('On the edge $%s$ the function has the same value everywhere' % r',\ '.join(edge(e) for e in S)))
                    continue
                W = Place(p, n_)
                with mp.workdps(40):
                    ok = [at for at in P if W.value(W.num(at)) is not None and W.allowed(W.num(at))]
                where = 'Inside, where every derivative is $0$' if not S and not eqs else 'Away from the edges' if not S else 'On the edge $%s$, by Lagrange' % edge(S[0]) if r == 1 and len(xs) > 1 else 'At the end $%s$' % edge(S[0]) if r == 1 else 'Where edges meet, $%s$' % r',\ '.join(edge(e) for e in S)
                if r + len(eqs) == len(xs) and not ok:
                    continue                                 # edges that do not meet in the region
                inner.append(node(where + ': ' + ('$%s$' % r',\ '.join(show(at) for at in ok) if ok else 'no point' + (' of the region' if P else ''))))
        out.append(node('A largest or smallest value lies inside, on an edge or at a corner. Find the candidates' if len(xs) > 1 else 'A largest or smallest value lies inside or at an end. Find the candidates', inner))
        out.append(node('Compare the values', [node('$f = %s$ %s' % (L(y), at_(at))) for _, y, at in C]))
    best = []
    for k in ('max', 'min'):
        T = [(y, at) for q, y, at in rows if q == k]
        if T:
            best.append('the %s value is $%s$, %s' % (('largest' if k == 'max' else 'smallest') if ins or W_bounded(p, n_) else ('local maximum' if k == 'max' else 'local minimum'), L(T[0][0]), ' and '.join(at_(at) for _, at in T)))
    out += [node('So ' + ', and '.join(best))] if best else []
    if any(not isinstance(at, sp.Eq) and EVERY in sp.sympify(at).free_symbols for _, _, at in rows):
        out.append(node(r'Here $k$ is any whole number: $f$ and the condition do not change when every variable grows by $%s$' % tex(repeat(f, eqs, xs)[0])))
    return out


def corner_steps(p, n_, rows, C, show, at_, edge):
    from .worked import L as tex, node
    L = lambda e: tex(short(e))
    d = p.data
    f, xs, K = d['f'], d['xs'], kinks(d['f'], d['xs'])
    W = Place(p, n_)
    whole = bool(d['ins']) or bool(d['eqs']) and W.bounded()
    parts = []
    for s in sorted(patterns(W, K), reverse=True):
        parts.append(node('Where $%s$: $f = %s$' % (r',\ '.join('%s %s 0' % (L(k), '>' if z > 0 else '<') for k, z in zip(K, s)), L(sp.simplify(smooth(f, K, s))))))
    out = [node('Each $|\\dots|$ has a corner where its inside is $0$: $%s$. Between these places the function is smooth' % r',\ '.join(edge(k) for k in K), parts)]
    word = {'min': 'a minimum', 'max': 'a maximum', 'saddle': 'a saddle point', 'inflection': 'neither a maximum nor a minimum'}
    where = 'where every derivative is $0$ inside a piece, or where the function can be largest or smallest along a corner' + (' or an edge, and the places where these meet' if d['ins'] or d['eqs'] else ', and the places where corners meet')
    if not C:
        return out + [node('A maximum or a minimum can only be ' + where + '. There is none at any of these')]
    if whole:
        out.append(node('Only these places can have the largest or smallest value: ' + where, [node('$f = %s$ %s' % (L(y), at_(at))) for _, y, at in C]))
        best = ['the %s value is $%s$, %s' % (w, L(T[0][0]), ' and '.join(at_(at) for _, at in T)) for k, w in (('max', 'largest'), ('min', 'smallest')) for T in [[(y, at) for q, y, at in rows if q == k]] if T]
        return out + ([node('So ' + ', and '.join(best))] if best else [])
    return out + [node('A maximum or a minimum can only be ' + where + '. Comparing with the values close by leaves', [node('%s: %s, with the value $%s$' % (at_(at)[0].upper() + at_(at)[1:], word[k], L(y))) for k, y, at in rows])]


def W_bounded(p, n_):
    return Place(p, n_).bounded()

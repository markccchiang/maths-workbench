"""Approximations by the first terms of a Taylor series, with a bound for the error.

    approx(cos(x), x, 0, pi/8, 0.0001)        the fewest terms of the series of f about a whose sum at x0 is within eps of f
    approxerror(exp(x), x, 0, 1/3, 4)         the sum of the first N terms at x0, and a bound for the error
    approxwhere(cos(x), x, 0, 3, 0.0001)      the x for which the first N terms are within eps of f

The series comes from gr/powerseries.py: a polynomial head and one lane, the sum over n >= lo of c(n) u^(m n + j), u = x - a.
Terms are counted as written, the nonzero ones. The error after the first N terms is the rest of the series, from some
n = i on, and is bounded by the ratio of each term to the one before, R(n) u^m, with R rational in n:

    when the terms alternate in sign and their sizes do not grow from n = i on, and tend to 0:  |error| <= |t_i|
    when every ratio from n = i on has size at most q < 1:                                    |error| <= |t_i| / (1 - q)

q is the largest of |R(n)| |u|^m over the n >= i: at n = i, far out, and where R' = 0 (R has no zero or pole there)."""
import mpmath as mp
import sympy as sp

from .powerseries import Cannot, series_of
from .worked import L, node

oo = sp.oo
MOST = 20000          # terms tried


class Terms:
    """the nonzero terms of the series of f about a, at u = x - a"""

    def __init__(self, f, x, a, n):
        S, built, B = series_of(f, x, a, n, fractional=True)
        self.f, self.x, self.a, self.n, self.said = f, x, a, n, B.said
        u = S.u
        head = [q for q in sp.Add.make_args(sp.expand(S.head)) if q != 0]
        self.head = sorted(((q.as_coeff_exponent(u)[1], q.as_coeff_exponent(u)[0]) for q in head), key=lambda pc: pc[0])
        if any(c.has(u) for p, c in self.head):
            raise Cannot('the head')
        if len(S.lanes) > 1:
            raise Cannot('several lanes')
        self.lane = S.lanes[0] if S.lanes else None
        if self.lane:
            c, m, j, lo = self.lane
            if self.head and self.head[-1][0] >= m * lo + j:
                raise Cannot('the head and the lane overlap')
            R = sp.factor(sp.simplify(sp.expand_func(sp.gammasimp((c.subs(n, n + 1) / c).rewrite(sp.gamma)))))
            if R.has(u) or not R.is_rational_function(n) or R.free_symbols - {n}:
                raise Cannot('the ratio of the coefficients')
            self.R = R
            self.study(R)
        self.u = u

    def study(self, R):
        """the zeros and poles of R(n), and where R' = 0"""
        t = sp.Symbol('t', real=True)
        Rt = R.subs(self.n, t)
        num, den = sp.fraction(sp.together(Rt))
        self.cut = max([float(r) for q in (num, den) if q.has(t) for r in sp.Poly(q, t).real_roots()] + [-oo])
        d = sp.fraction(sp.together(sp.diff(Rt, t)))[0]
        self.crit = [r for r in sp.Poly(d, t).real_roots()] if d.has(t) else []
        self.far = sp.limit(Rt, t, oo)
        if not self.far.is_finite:
            raise Cannot('the ratio grows')
        self.Rt, self.t = Rt, t

    def sup(self, i):
        """the largest |R(n)| for the integers n >= i, exactly"""
        if i <= self.cut:
            raise Cannot('R has a zero or a pole beyond n = %s' % i)
        vals = [sp.Abs(self.R.subs(self.n, i)), sp.Abs(self.far)]
        vals += [sp.Abs(self.Rt.subs(self.t, k)) for r in self.crit if r > i for k in (sp.floor(r), sp.ceiling(r)) if k >= i]
        return max(vals, key=lambda v: float(v))

    def sign(self, i):
        return sp.sign(self.R.subs(self.n, i))

    def count_head(self):
        return len(self.head)

    def term(self, k, w):
        """the k-th nonzero term (from 1) at u = w"""
        H = self.count_head()
        if k <= H:
            p, c = self.head[k - 1]
            return c * w**p
        c, m, j, lo = self.lane
        i = lo + k - H - 1
        return c.subs(self.n, i) * w**(m * i + j)

    def first(self, N, w):
        return sp.Add(*[self.term(k, w) for k in range(1, N + 1)])

    def total(self):
        return self.count_head() if not self.lane else oo

    def bound(self, N, w, exact=True):
        """(a bound for the error after the first N terms at u = w, the reason) or None"""
        H = self.count_head()
        if not self.lane:
            return (sp.Integer(0) if N >= H else sum(sp.Abs(self.term(k, w)) for k in range(N + 1, H + 1))), 'polynomial'
        c, m, j, lo = self.lane
        i = lo + max(N - H, 0)
        extra = sum((sp.Abs(self.term(k, w)) for k in range(N + 1, H + 1)), sp.Integer(0))
        if w == 0:
            return extra, 'zero'
        try:
            A = self.sup(i)
        except Cannot:
            return None
        Q = A * sp.Abs(w)**m
        ti = sp.Abs(c.subs(self.n, i) * w**(m * i + j))
        alternate = (self.sign(i) * sp.sign(w)**m) == -1
        if not exact:
            Q, ti = float(Q), mp.mpf(sp.N(ti, 30)) if ti.is_number else ti
        if alternate and Q <= 1 and (Q < 1 or self.vanishes(w)):
            return extra + ti, 'alternating'
        if Q < 1:
            return extra + ti / (1 - Q), ('geometric', Q)
        return None

    def vanishes(self, w):
        """the terms tend to 0 at u = w (the sizes of the ratios tend to 1)"""
        c, m, j, lo = self.lane
        k = sp.Symbol('k', positive=True, integer=True)
        try:
            return sp.limit(sp.Abs(c.subs(self.n, k)) * sp.Abs(w)**(m * k), k, oo) == 0
        except (NotImplementedError, ValueError, TypeError):
            return False

    def fast(self, w):
        """the bounds after N = 1, 2, ... terms as floats, to find the fewest"""
        c, m, j, lo = self.lane
        H = self.count_head()
        size = sp.lambdify(self.n, sp.log(sp.Abs(c)) + (m * self.n + j) * sp.log(sp.Abs(w)), 'mpmath') if w != 0 else None
        A_far, signs = abs(float(self.far)), {}
        absw = float(sp.Abs(w))
        crit = [float(r) for r in self.crit]
        alt_w = float(sp.sign(w)**m)

        def at(N):
            i = lo + max(N - H, 0)
            if i <= self.cut:
                return None
            extra = sum(float(sp.Abs(self.term(k, w))) for k in range(N + 1, H + 1)) if N < H else 0.0
            vals = [abs(float(self.R.subs(self.n, i))), A_far] + [abs(float(self.Rt.subs(self.t, k))) for r in crit if r > i for k in (mp.floor(r), mp.ceil(r)) if k >= i]
            Q = max(vals) * absw**m
            ti = float(mp.exp(size(i)))
            s = float(sp.sign(self.R.subs(self.n, i))) * alt_w
            if s < 0 and Q <= 1:
                return extra + ti
            if Q < 1:
                return extra + ti / (1 - Q)
            return None
        return at


def fewest(f, x, a, x0, eps, n):
    """(N, the sum of the first N terms, its bound, steps)"""
    T = Terms(f, x, a, n)
    w = sp.simplify(x0 - a)
    if not T.lane:
        N = T.count_head()
        return N, T.first(N, w), sp.Integer(0), T.said + [node('The series ends: its %d terms give $f$ exactly' % N)]
    at = T.fast(w)
    for N in range(1, MOST):
        b = at(N)
        if b is not None and b <= float(eps) * (1 - 1e-12):
            break
    else:
        raise Cannot('more than %d terms' % MOST)
    for N in (N - 1, N, N + 1):                          # the floats near eps, again exactly
        if N < 1:
            continue
        got = T.bound(N, w)
        if got is not None and sp.N(got[0] - eps, 30) <= 0:
            break
    else:
        raise Cannot('the bound near eps')
    B, why = got
    before = T.bound(N - 1, w) if N > 1 else None
    S = T.first(N, w) if N <= 60 else sp.Float(sum(sp.N(T.term(k, w), 30) for k in range(1, N + 1)), 20)
    return N, S, B, T.said + said(T, N, w, B, why, x0) + ([node('With %d terms the bound is $%s > %s$' % (N - 1, L(sp.N(before[0], 4)), L(eps)))] if before else [])


def show_terms(T, N, w):
    out = ''
    for k in range(1, min(N, 5) + 1):
        q = T.term(k, w)
        neg = q.could_extract_minus_sign()
        out += ('-' if neg else '') + L(-q if neg else q) if k == 1 else (' - ' if neg else ' + ') + L(-q if neg else q)
    return out + (' + \\dots' if N > 5 else '')


def said(T, N, w, B, why, x0):
    x = T.x
    out = [node('At $%s = %s$ the first %d term%s: $%s$' % (L(x), L(x0), N, '' if N == 1 else 's', show_terms(T, N, w)))]
    if why == 'alternating':
        out.append(node('The terms after them alternate in sign and do not grow in size: the ratio of each to the one before is $%s$, between $-1$ and $0$. So the error is at most the first term left out: $%s \\approx %s$' % (
            L(T.R * w**T.lane[1]), L(B), L(sp.N(B, 4)))))
    elif isinstance(why, tuple):
        out.append(node('Each term after them is at most $%s$ times the one before (the ratio is $%s$), so the error is at most the first term left out divided by $1 - %s$: $%s \\approx %s$' % (
            L(why[1]), L(T.R * w**T.lane[1]), L(why[1]), L(B), L(sp.N(B, 4)))))
    return out


def error(f, x, a, x0, N, n):
    """(the sum of the first N terms, a bound for the error, steps)"""
    T = Terms(f, x, a, n)
    w = sp.simplify(x0 - a)
    got = T.bound(N, w)
    if got is None:
        raise Cannot('no bound')
    B, why = got
    return T.first(N, w), B, T.said + said(T, N, w, B, why, x0)


def where(f, x, a, N, eps, n):
    """(the interval of x where the bound after N terms is at most eps, steps)"""
    T = Terms(f, x, a, n)
    if not T.lane:
        raise Cannot('a polynomial')
    c, m, j, lo = T.lane
    H = T.count_head()
    if N < H or not j.is_integer:
        raise Cannot('terms left in the head')
    i = lo + N - H
    A = T.sup(i)
    ci, p = sp.Abs(c.subs(T.n, i)), m * i + j
    h = sp.Symbol('h', positive=True)
    ends, said_ = [], []
    for side in (1, -1):
        alternate = T.sign(i) * side**m == -1
        if alternate:
            e = (eps / ci)**(sp.Integer(1) / p)
            if A * e**m > 1:
                raise Cannot('the sizes grow')
            said_.append(('alternating', side, e))
        else:
            P = sp.Poly(sp.expand(ci * h**p - eps * (1 - A * h**m)), h)
            roots = sorted(r for r in P.real_roots() if r > 0)
            if not roots:
                raise Cannot('no end')
            e = roots[0]
            said_.append(('geometric', side, e))
        ends.append(sp.nsimplify(e) if e.is_Float else e)
    I = sp.Interval(a - ends[1], a + ends[0])
    u = x - a
    bar = sp.Symbol('|%s|' % L(u))                       # |x - a|, written so
    t = ci * bar**p
    steps = T.said + [node('The first term left out after %d term%s is $%s$' % (N, '' if N == 1 else 's', L(c.subs(T.n, i) * u**p)))]
    if all(s[0] == 'alternating' for s in said_):
        steps.append(node('Where the terms after it alternate in sign and do not grow, the error is at most its size $%s$; this is at most $%s$ when $|%s| \\le %s \\approx %s$' % (
            L(t), L(eps), L(u), L(ends[0]), L(sp.N(ends[0], 4)))))
        steps.append(node('There the ratio of each term to the one before, $%s$, is between $-1$ and $0$' % L(T.R * u**m)))
    else:
        for kind, side, e in said_:
            steps.append(node('For $%s %s %s$: %s; at most $%s$ for $%s %s %s$' % (
                L(x), '>' if side > 0 else '<', L(a), 'the error is at most the first term left out, $%s$' % L(t) if kind == 'alternating'
                else 'each term is at most $%s$ times the one before, so the error is at most $\\frac{%s}{1 - %s}$' % (L(A * bar**m), L(t), L(A * bar**m)),
                L(eps), L(x), '\\le' if side > 0 else '\\ge', L(sp.N(a + side * e, 4)))))
    shown = I if not I.has(sp.CRootOf) else sp.Interval(sp.N(I.start, 6), sp.N(I.end, 6))
    steps.append(node('So for $%s \\in %s$' % (L(x), L(shown))))
    return I, steps

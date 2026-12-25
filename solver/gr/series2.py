"""Series of a function of two variables, in powers of x - a and y - b.

    powerseries(cos(x + 2*y), x, 0, y, 0)       the whole series, by its terms of each degree, and where it converges
    taylor(exp(x)*sin(y), x, 0, y, 0, 3)         the terms up to degree 3

With X = x - a and Y = y - b, the terms of degree n in X and Y are those of t^n in g(t) = f(a + t X, b + t Y). For the
whole series, g is a function of one variable with X and Y as letters, and its series comes from gr/powerseries.py; the
series of f is that of g at t = 1. Each part the series is built from is a sum of d(n) w^(m n + j) for one expression w
in X and Y, as w = X - Y or w = X: it converges where the series in one variable, the sum of d(n) s^(m n + j), does at
s = w (gr/convergence.py), and the whole series where every part does. The terms up to a degree come from the series of
g by SymPy."""
import sympy as sp

from .clock import TimeUp, limit
from .convergence import Open
from .powerseries import Builder, Cannot, merged, one, prepared
from .worked import L, node

oo = sp.oo


def letters(x, a, y, b):
    """X, Y: x and y themselves about 0, else u = x - a and v = y - b"""
    X = x if a == 0 else sp.Symbol('u', real=True)
    Y = y if b == 0 else sp.Symbol('v', real=True)
    return X, Y


def along(f, x, a, y, b, X, Y, t):
    return sp.simplify(prepared(f, x).subs({x: a + t * X, y: b + t * Y}, simultaneous=True)) if f.has(x) or f.has(y) else f


def opening(f, x, a, y, b, X, Y, t, g):
    out = []
    if a != 0 or b != 0:
        out.append(node('Put $%s = %s$, $%s = %s$' % (L(X), L(x - a), L(Y), L(y - b)) if a != 0 and b != 0 else
                        'Put $%s = %s$' % ((L(X), L(x - a)) if a != 0 else (L(Y), L(y - b)))))
    out.append(node('The terms of degree $n$ in $%s$ and $%s$ are those of $\\lambda^{n}$ in $g(\\lambda) = f(%s, %s) = %s$; the series of $f$ is that of $g$ at $\\lambda = 1$' % (
        L(X), L(Y), L(a + t * X), L(b + t * Y), L(g))))
    return out


def expand(f, x, a, y, b, n):
    """(the series, the condition on x and y where it converges, steps)"""
    X, Y = letters(x, a, y, b)
    t = sp.Symbol('lambda', positive=True)
    g = along(f, x, a, y, b, X, Y, t)
    B = Builder(t, n)
    try:
        built = B.of(g)
        S = merged(built)
    except (NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError, sp.PolynomialError, RecursionError) as e:
        raise Cannot(str(e)) from e
    if S.lowest() < 0:
        raise Cannot('a negative power')
    back = {X: x - a, Y: y - b}
    series = S.head.subs(t, 1)
    for c, m, j, lo in S.lanes:
        series += sp.Sum(neat(c), (n, lo, oo))
    series = series.xreplace(back)
    cond, said = where(built.lanes, n, X, Y, back, x, y)
    steps = opening(f, x, a, y, b, X, Y, t, g) + B.said + [node('At $\\lambda = 1$: $f = %s$' % L(series))] + said
    return series, cond, steps


def neat(c):
    """(-(x - y)^2)^n as (-1)^n (x - y)^(2n)"""
    c = c.replace(lambda q: q.is_Pow and q.base.is_Add, lambda q: sp.factor(q.base)**q.exp)
    return sp.factor_terms(sp.expand_power_base(sp.powsimp(c, force=True), force=True))


def part(c, n, X, Y):
    """c(n) = d(n) w^e(n), with w the one expression in X and Y: (d, w, e), or None"""
    c = sp.powsimp(sp.expand_power_base(sp.powsimp(c, force=True), force=True), force=True)
    found, rest = [], sp.Integer(1)
    for q in sp.Mul.make_args(c):
        if not q.has(X, Y):
            rest *= q
            continue
        w, e = q.as_base_exp()
        found.append((w, e))
    if not found:
        return None
    bases = {w for w, e in found}
    if len(bases) != 1:
        return None
    w = bases.pop()
    e = sum(q for _, q in found)
    if not sp.Poly(e, n).degree() == 1:
        return None
    return rest, w, sp.expand(e)


def where(lanes, n, X, Y, back, x, y):
    """The condition on x and y where every part converges"""
    every = 'every $%s$ and $%s$' % (L(x), L(y))
    if not lanes:
        return sp.true, [node('A polynomial: it equals $f$ for ' + every)]
    conds, said = [], []
    s = sp.Symbol('s', real=True)
    for c, m, j, lo in lanes:
        got = part(c, n, X, Y)
        if got is None:
            raise Cannot('a part not in one expression of x and y')
        d, w, e = got
        mm, jj = sp.Poly(e, n).all_coeffs()
        try:
            I, steps, r = one(d, mm, jj, n, s, s)
        except (Cannot, Open) as z:
            raise Cannot('the region') from z
        cond = inside(I, w.xreplace(back))
        said.append(node('The part $\\sum %s$ is a series in $s = %s$: $\\sum %s$' % (L(c), L(w), L(d * s**e)), steps + [node('So it converges for ' + (every if cond == sp.true else '$%s$' % shown(cond)))]))
        conds.append(cond)
    whole = sp.And(*conds)
    said.append(node('So the series converges for ' + every if whole == sp.true else 'So the series converges where every part does: $%s$' % shown(whole)))
    return whole, said


def shown(cond):
    """-1 <= x < 1, |x - y| < 1 in LaTeX: the bounds on one expression written together"""
    if cond == sp.true:
        return '\\text{every point}'
    rels = list(cond.args) if isinstance(cond, sp.And) else [cond]
    groups = {}
    for r in rels:
        lhs, rhs = r.lhs, r.rhs
        if lhs.is_number:                                 # 2 > x as x < 2
            lhs, rhs, r = rhs, lhs, r.reversed
        op = r.rel_op
        lo, hi = groups.setdefault(lhs, [None, None])
        if op in ('<', '<='):
            groups[lhs][1] = (op, rhs)
        else:
            groups[lhs][0] = ('<' if op == '>' else '<=', rhs)
    out = []
    for e, (lo, hi) in groups.items():
        sym = lambda op: '<' if op == '<' else '\\le'
        out.append((('%s %s ' % (L(lo[1]), sym(lo[0]))) if lo else '') + L(e) + ((' %s %s' % (sym(hi[0]), L(hi[1]))) if hi else ''))
    return ',\\quad '.join(out)


def inside(I, w):
    """w in I, as a condition: |w| < r for (-r, r)"""
    if I == sp.Reals:
        return sp.true
    if isinstance(I, sp.Interval) and I.start == -I.end and I.left_open == I.right_open:
        k, w = sp.expand(w).as_content_primitive()          # |(x - y - 1)/2| < 1 as |x - y - 1| < 2
        if w.could_extract_minus_sign():
            w = -w
        r = I.end / abs(k)
        return (sp.Abs(w) < r) if I.left_open else (sp.Abs(w) <= r)
    return I.as_relational(w)


def polynomial(f, x, a, y, b, N):
    """(the terms of degree up to N, steps)"""
    X, Y = letters(x, a, y, b)
    t = sp.Symbol('lambda', positive=True)
    g = along(f, x, a, y, b, X, Y, t)
    try:
        with limit(20):
            P = sp.series(g, t, 0, N + 1).removeO()
    except (TimeUp, NotImplementedError, ValueError, TypeError, ZeroDivisionError) as e:
        raise Cannot('the series of g') from e
    P = sp.expand(P)
    if P.has(sp.O) or not P.is_polynomial(t):
        raise Cannot('the series of g')
    degrees = [sp.factor(P.coeff(t, k)) for k in range(N + 1)]
    out = sp.Add(*[q.xreplace({X: x - a, Y: y - b}) for q in degrees])
    steps = opening(f, x, a, y, b, X, Y, t, g) + [
        node('$g(t) = %s + O(t^{%d})$' % (' + '.join('\\left(%s\\right) t^{%d}' % (L(q), k) if k else L(q) for k, q in enumerate(degrees) if q != 0), N + 1)),
        node('At $t = 1$, up to degree %d: $%s$' % (N, L(out)))]
    return out, steps

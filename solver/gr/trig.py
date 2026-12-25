"""Trigonometric equations in one unknown, with all their real solutions: x = a + n T for every whole number n.

Every sine, cosine and tangent must have an argument k w x with whole k (or all the same argument w x + c). With s = sin t and
c = cos t the equation becomes a polynomial, which is factored; a factor is solved when it holds s only or c only, or is
linear in both."""
import sympy as sp

from .clock import TimeUp, limit

TRIG = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)
S, C = sp.Symbol('s_', real=True), sp.Symbol('c_', real=True)


class NotThisKind(Exception):
    pass


def angle(f, x):
    """(t as an expression in x, {argument: whole multiple of t})."""
    args = {q.args[0] for q in f.atoms(*TRIG) if q.has(x)}
    if not args or any(sp.diff(a, x, 2) != 0 for a in args):
        raise NotThisKind('arguments')
    if len(args) == 1:
        a = args.pop()
        return (a, {a: 1})
    if any(sp.simplify(a.subs(x, 0)) != 0 for a in args):
        raise NotThisKind('shifted arguments')
    w = {a: sp.simplify(a / x) for a in args}
    first = min(w.values(), key=sp.default_sort_key)
    q = {a: sp.simplify(v / first) for a, v in w.items()}
    if not all(v.is_Rational for v in q.values()):
        raise NotThisKind('periods')
    g = sp.Integer(0)
    for v in q.values():
        g = sp.gcd(g, abs(v))
    return sp.simplify(first * g) * x, {a: int(v / g) for a, v in q.items()}


def reduced(P, keep, other):
    """P with other^2 = 1 - keep^2."""
    r = sp.Integer(0)
    for (m,), c in sp.Poly(sp.expand(P), other).terms():
        r += c * (1 - keep**2)**(m // 2) * other**(m % 2)
    return sp.expand(r)


def base(kind, v):
    """[(a, T)]: all t with sin t = v, cos t = v or tan t = v."""
    if kind == 'tan':
        return [(sp.atan(v), sp.pi)]
    if v.is_number and (v.is_real is False or sp.N(abs(v)) > 1 + 1e-15):
        return []
    if v == 0:
        return [(sp.Integer(0), sp.pi)] if kind == 'sin' else [(sp.pi / 2, sp.pi)]
    a = sp.asin(v) if kind == 'sin' else sp.acos(v)
    if v in (1, -1):
        return [(a, 2 * sp.pi)]
    return [(a, 2 * sp.pi), (sp.pi - a if kind == 'sin' else -a, 2 * sp.pi)]


def equal(a, b, T):
    """a = b + (whole number) T ?"""
    q = sp.simplify((a - b) / T)
    if q.is_number:
        z = sp.N(q, 25)
        return bool(abs(z - round(float(z))) < 1e-18) if z.is_real else False
    return bool(q.is_integer)


def merged(F):
    """Families without repeats; two that lie half a period apart become one."""
    out = []
    for a, T in sorted(F, key=lambda q: (float(sp.N(q[1] / sp.pi)), abs(float(sp.N(q[0]))) if q[0].is_number else 0)):
        if not any(sp.simplify(T / U).is_integer and equal(a, b, U) for b, U in out):
            out.append((a, T))
    again = True
    while again:
        again = False
        for k in (4, 3, 2):
            for a, T in out:
                group = [q for q in out if q[1] == T and equal(q[0], a, T / k)]
                if len(group) == k:
                    best = min((q[0] for q in group), key=lambda z: (abs(float(sp.N(z))) if z.is_number else 0, str(z)))
                    out = [q for q in out if q not in group] + [(best, T / k)]
                    again = True
                    break
            if again:
                break
    return out


def factors(P):
    """A way to write P as factors that can each be solved, or NotThisKind: [(kind, polynomial or coefficients, factor)]."""
    for Q in (P, reduced(P, C, S), reduced(P, S, C)):
        out = []
        try:
            L = [g for g, _ in sp.factor_list(Q, S, C)[1]]
        except sp.PolynomialError:
            continue
        for g in L:
            for h in (g, reduced(g, C, S), reduced(g, S, C)):
                if not h.has(S):
                    out.append(('cos', h, g))
                elif not h.has(C):
                    out.append(('sin', h, g))
                elif sp.Poly(h, S, C).total_degree() == 1:
                    out.append(('both', h, g))
                else:
                    continue
                break
            else:
                break
        else:
            return out
    raise NotThisKind('factors')


def solve(f, x, n, seconds=8):
    """dict(angle, P, parts, families, solutions)."""
    f = sp.sympify(f)
    try:
        return _solve(f, x, n, seconds)
    except NotThisKind:
        from sympy.simplify.fu import TR8
        g = sp.expand(TR8(sp.expand(f)))                  # products to sums: sin x cos x = sin(2 x)/2
        if g == f:
            raise
        return dict(_solve(g, x, n, seconds), turned=g)


def _solve(f, x, n, seconds):
    if not f.has(*TRIG):
        raise NotThisKind('no trigonometric function')
    t, args = angle(f, x)
    g = f
    for q in sorted((q for q in f.atoms(*TRIG) if q.has(x)), key=sp.default_sort_key):
        k = args[q.args[0]]
        c, s = sp.chebyshevt(abs(k), C), sp.chebyshevu(abs(k) - 1, C) * S * (1 if k > 0 else -1)
        g = g.subs(q, {sp.sin: s, sp.cos: c, sp.tan: s / c, sp.cot: c / s, sp.sec: 1 / c, sp.csc: 1 / s}[type(q)])
    if g.has(x):
        raise NotThisKind('the unknown appears outside as well')
    try:
        with limit(seconds):
            num, den = sp.fraction(sp.cancel(sp.together(g)))
            if not num.is_polynomial(S, C) or not num.has(S, C):
                raise NotThisKind('not a polynomial')
            parts, F = [], []
            for kind, h, g_ in factors(num):
                if kind == 'both':
                    a, b, c = h.coeff(S), h.coeff(C), h.subs({S: 0, C: 0})
                    if c == 0:
                        v = sp.simplify(-b / a)
                        here = base('tan', v)
                    else:
                        R = sp.sqrt(a**2 + b**2)
                        if not (a.is_number and b.is_number):
                            raise NotThisKind('letters')
                        phi = sp.simplify(sp.atan(b / a) + (0 if a > 0 else sp.pi))
                        v = sp.simplify(-c / R)
                        here = [(sp.simplify(u - phi), T) for u, T in base('sin', v)]
                    parts.append((kind, h, [v], here))
                else:
                    u = C if kind == 'cos' else S
                    roots = sp.roots(sp.Poly(h, u), cubics=False, quartics=False)
                    if sum(roots.values()) != sp.degree(h, u):
                        raise NotThisKind('roots')
                    vals = [sp.radsimp(sp.simplify(v)) for v in roots]
                    here = [q for v in vals for q in base(kind, v)]
                    parts.append((kind, h, vals, here))
                F += here
            good = []
            for a, T in F:                                # leave out what makes a denominator zero
                z = den.subs({S: sp.sin(a), C: sp.cos(a)})
                if sp.simplify(z) != 0:
                    good.append((tidy_angle(a, T), T))
            F = merged(good)
    except TimeUp:
        raise NotThisKind('time')
    c, w = sp.expand(t).subs(x, 0), sp.diff(t, x)
    sols = [sp.expand(sp.simplify((a - c) / w)) + sp.simplify(T / w) * n for a, T in F]
    return dict(angle=t, polynomial=num, denominator=den, parts=parts, families=F, solutions=sols, w=w, shift=c, dropped=len(good) < len([1 for q in parts for _ in q[3]]))


def tidy_angle(a, T):
    """Multiples of pi brought into [0, T)."""
    a = sp.simplify(a)
    q = a / sp.pi
    if q.is_Rational:
        U = T / sp.pi
        q = q - U * sp.floor(q / U)
        return q * sp.pi
    return a

"""Two rules of the Laplace transform that the other engines lack, each with its worked steps.

periodic       f(t + T) = f(t) for a function with jumps or corners (a sawtooth, a square wave, |sin t|):
               L{f}(s) = 1/(1 - e^{-sT}) * integral of f(t) e^{-st} over one period, worked out piece by piece
by_derivative  the inverse of F(s) with a logarithm or an inverse tangent: -F'(s) is the transform of t f(t),
               and -F'(s) is a rational function, so f(t) = (inverse of -F'(s)) / t
"""
import random

import mpmath as mp
import sympy as sp

JUMPY = (sp.floor, sp.ceiling, sp.frac, sp.Abs, sp.sign, sp.Heaviside, sp.Mod)


def _linear(g, t):
    """(a, b) with g = a t + b, or None."""
    try:
        if g.is_polynomial(t) and sp.degree(g, t) == 1:
            a, b = sp.Poly(g, t).all_coeffs()
            if a.is_number and b.is_number and a != 0:
                return a, b
    except sp.PolynomialError:
        pass
    return None


def _candidates(f, t):
    base = set()
    for g in f.atoms(sp.floor, sp.ceiling, sp.frac):
        ab = _linear(g.args[0], t)
        if ab:
            base.add(1 / abs(ab[0]))
    for g in f.atoms(sp.Mod):
        ab = _linear(g.args[0], t)
        if ab and g.args[1].is_number and g.args[1] > 0:
            base.add(g.args[1] / abs(ab[0]))
    for g in f.atoms(sp.sin, sp.cos, sp.tan):
        ab = _linear(g.args[0], t)
        if ab:
            base.add(2 * sp.pi / abs(ab[0]))
    base = {sp.nsimplify(c) if c.is_Float else c for c in base}
    out = set()
    for c in base:
        out |= {c / n for n in (1, 2, 3, 4)}
    for c in list(base):                                    # a common period of two parts
        for d in base:
            q = sp.nsimplify(c / d)
            if q.is_Rational and q != 1 and q.q <= 12:
                out.add(c * q.q)
    return sorted(out, key=lambda c: float(c))


def _numeric(f, t):
    h = sp.lambdify(t, f.replace(sp.frac, lambda z: z - sp.floor(z)), 'mpmath')
    return lambda z: mp.mpf(mp.re(h(mp.mpf(z))))


def period(f, t):
    """The smallest period among the natural candidates, checked at random points, or None."""
    if not f.has(*JUMPY) or not f.has(t) or f.free_symbols - {t}:
        return None
    try:
        h = _numeric(f, t)
    except Exception:
        return None
    rng = random.Random(5)
    pts = [mp.mpf(rng.uniform(0.05, 6)) for _ in range(8)]
    for T in _candidates(f, t):
        Tn = mp.mpf(sp.N(T, 30))
        try:
            if all(abs(h(z + Tn) - h(z)) < mp.mpf(10)**-9 * (1 + abs(h(z))) for z in pts) and \
               any(abs(h(z) - h(pts[0])) > 1e-6 for z in pts[1:]):
                return T
        except Exception:
            continue
    return None


def _breaks(f, t, lo, T):
    """Points in (lo, T) where an innermost jumping part of f jumps or turns a corner."""
    out = set()
    for g in f.atoms(*JUMPY):
        if g.args[0].has(*JUMPY):
            continue
        arg = g.args[0]
        ab = _linear(arg, t)
        if isinstance(g, (sp.floor, sp.ceiling, sp.frac, sp.Mod)):
            if not ab:
                raise ValueError('not linear')
            a, b = ab
            m = g.args[1] if isinstance(g, sp.Mod) else 1
            ends = sorted([(a * lo + b) / m, (a * T + b) / m], key=float)
            for n in range(int(sp.floor(ends[0])), int(sp.ceiling(ends[1])) + 1):
                z = (n * m - b) / a
                if lo < z < T:
                    out.add(sp.nsimplify(z))
        else:
            zs = sp.solveset(arg, t, sp.Interval.open(lo, T))
            if zs is sp.S.EmptySet:
                continue
            if not isinstance(zs, sp.FiniteSet):
                raise ValueError('zeros not found')
            out |= set(zs)
    return sorted(out, key=float)


def _on(f, t, mid):
    """f with every jumping part replaced by what it is near t = mid."""
    def at(g):
        return sp.N(g.subs(t, mid), 30)
    rules = {sp.floor: lambda g: sp.floor(at(g.args[0])), sp.ceiling: lambda g: sp.ceiling(at(g.args[0])),
             sp.frac: lambda g: g.args[0] - sp.floor(at(g.args[0])), sp.Abs: lambda g: sp.sign(at(g.args[0])) * g.args[0],
             sp.sign: lambda g: sp.sign(at(g.args[0])), sp.Heaviside: lambda g: sp.Integer(1) if at(g.args[0]) > 0 else sp.Integer(0),
             sp.Mod: lambda g: g.args[0] - g.args[1] * sp.floor(at(g.args[0] / g.args[1]))}
    inner = [g for g in f.atoms(*JUMPY) if not g.args[0].has(*JUMPY)]
    return sp.expand(f.xreplace({g: rules[type(g)](g) for g in inner}))


def _pieces(f, t, u, v, depth=0):
    """[(from, to, f there)] with no jumping part left, splitting one level of jumping parts at a time."""
    if not f.has(*JUMPY):
        return [(u, v, f)]
    if depth > 3:
        raise ValueError('too deep')
    pts = [u] + _breaks(f, t, u, v) + [v]
    return [q for a, b in zip(pts, pts[1:]) for q in _pieces(_on(f, t, (a + b) / 2), t, a, b, depth + 1)]


def tidy(one, s, T):
    """one / (1 - e^{-sT}) in its shortest form: times e^{sT} above and below, with common factors cancelled."""
    E = sp.exp(s * T)
    up = sp.factor(sp.expand(sp.powsimp(sp.expand(one * E))))
    ways = [up / (E - 1), sp.factor(up / (E - 1))]
    try:
        ways.append(sp.simplify(sp.factor(up / (E - 1))))
    except Exception:
        pass
    ways.append(sp.factor(up) / (E - 1))
    n, d = sp.fraction(sp.factor(up / (E - 1)))
    if n.could_extract_minus_sign():
        c, rest = n.as_independent(s, as_Add=False)
        ways.append(-c * sp.expand(-rest) / d)
    ways = [w for w in ways if not w.has(sp.nan, sp.zoo)] or [one / (1 - sp.exp(-s * T))]
    return min(ways, key=lambda w: (sp.count_ops(w) + 3 * w.could_extract_minus_sign(), len(str(w))))


def periodic(f, t, s):
    """(nodes, F) for a periodic f with jumps or corners, or None."""
    from .worked import L, node
    T = period(f, t)
    if T is None:
        return None
    try:
        pieces = _pieces(f, t, sp.Integer(0), T)
    except (ValueError, TypeError):
        return None
    rows, total = [], 0
    for u, v, g in pieces:
        part = sp.integrate(g * sp.exp(-s * t), (t, u, v), conds='none')
        if part.has(sp.Integral):
            return None
        total += part
        rows.append(node('For $%s < %s < %s$, $f(%s) = %s$: $\\int_{%s}^{%s} %s\\,dt = %s$' % (
            L(u), L(t), L(v), L(t), L(g), L(u), L(v), L(g * sp.exp(-s * t)), L(sp.simplify(part)))))
    one = sp.simplify(total)
    F = tidy(one, s, T)
    ns = [node('$f$ repeats with period $T = %s$: $f(%s + %s) = f(%s)$. For such a function the integral over $(0, \\infty)$ is a geometric series '
               'of the integral over one period: $\\mathcal{L}\\{f\\}(s) = \\frac{1}{1 - e^{-sT}} \\int_0^T f(t)\\,e^{-st}\\,dt$' % (L(T), L(t), L(T), L(t)))]
    if len(rows) > 1:
        ns.append(node('Over one period $f$ is given by %d pieces' % len(rows), rows))
        ns.append(node('Together: $\\int_0^{%s} f(t)\\,e^{-st}\\,dt = %s$' % (L(T), L(one))))
    else:
        ns.append(rows[0])
    ns.append(node('Divide by $1 - e^{-%s}$: $%s$' % (L(s * T), L(F))))
    return ns, F


def rational_inverse(F, s, t):
    """(nodes, f) for a rational F by partial fractions and the table of transforms, or None."""
    from .worked import L, node
    from .worked_series import ilap_term
    A = sp.apart(sp.factor(F), s, full=False)
    terms = sp.Add.make_args(A)
    rows, total = [], 0
    for T in terms:
        r = ilap_term(T, s, t)
        if r is None:
            return None
        rows.append(node(r[0]))
        total += r[1]
    ns = ([node('Split into partial fractions: $%s = %s$' % (L(F), L(A)))] if len(terms) > 1 else []) + \
         [node('Invert each fraction with the table of transforms', rows) if len(rows) > 1 else rows[0]]
    return ns, sp.simplify(total)


def by_derivative(F, s, t):
    """(nodes, f) for F with a logarithm or an inverse tangent whose derivative is rational, or None."""
    from .worked import L, node
    if F.is_rational_function(s) or not F.has(sp.log, sp.atan, sp.acot):
        return None
    if sp.limit(F, s, sp.oo) != 0:
        return None
    D = sp.factor(sp.cancel(-sp.diff(F, s)))
    if not D.is_rational_function(s):
        return None
    r = rational_inverse(D, s, t)
    if r is None:
        g = sp.inverse_laplace_transform(D, s, t).subs(sp.Heaviside(t), 1)
        if g.has(sp.InverseLaplaceTransform):
            return None
        r = [], sp.simplify(g)
    if r[1].subs(t, 0) != 0 and sp.limit(r[1], t, 0) != 0:
        return None
    f = sp.simplify(r[1] / t)
    ns = [node('Multiplying $f$ by $t$ means $-\\frac{d}{ds}$ of the transform, so $t\\,f(t)$ has the transform $-F\'(s) = %s$, '
               'which has no logarithm or inverse tangent left' % L(D))]
    ns += r[0]
    ns.append(node('So $t\\,f(t) = %s$ and $f(t) = %s$' % (L(r[1]), L(f))))
    return ns, f

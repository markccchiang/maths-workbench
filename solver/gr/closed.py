"""Exact values by two general methods that the other engines leave out. Each returns (steps, value).

  integrals  powers times logarithms of sin x and cos x over (0, pi/2), and of x and 1 - x over (0, 1):
             derivatives of the Beta function with respect to its exponents
             |u|, sign, max and min: the interval is split where an inside changes sign
  sums       waves cos(k x)/k^2, sin(k x)/k and so on by Bernoulli's polynomials; partial fractions and logarithms of linear factors: the sum to N by ln Gamma and psi, then N -> oo
"""
import math

import sympy as sp

from .worked import L, node


class NotThisKind(Exception):
    pass


def ig(f, x, lo, hi):
    return '\\int_{%s}^{%s} %s\\,d%s' % (L(lo), L(hi), '\\left(%s\\right)' % L(f) if f.is_Add else L(f), L(x))


def bad(v):
    return v.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.AccumBounds, sp.Limit, sp.Derivative)


def neat(v):
    """psi and Gamma at simple fractions in terms of pi, logarithms and zeta values."""
    v = sp.expand(sp.expand_func(sp.gammasimp(sp.expand_func(v))))
    return sp.factor_terms(sp.expand(v.replace(lambda t: isinstance(t, sp.polygamma), lambda t: sp.simplify(sp.expand_func(t)))))


def beta_logs(f, x, lo, hi):
    """The integral of a sum of terms c u^a v^b (ln u)^m (ln v)^n, with (u, v) = (sin x, cos x) or (x, 1 - x)."""
    U, V, P, Q = sp.symbols('U V P Q', positive=True)      # P = ln u, Q = ln v
    a, b = sp.symbols('a b')
    trig = (lo, hi) == (0, sp.pi / 2)
    if not trig and (lo, hi) != (0, 1) or not f.has(sp.log):
        raise NotThisKind
    if trig:
        g = f.subs({sp.sin(2 * x): 2 * sp.sin(x) * sp.cos(x)})
        g = g.subs({sp.tan(x): U / V, sp.cot(x): V / U, sp.sin(x): U, sp.cos(x): V, sp.sec(x): 1 / V, sp.csc(x): 1 / U})
        u, v = sp.sin(x), sp.cos(x)
    else:
        g = f.replace(lambda t: t.is_Add and sp.expand(t - 1 + x) == 0, lambda t: V).replace(lambda t: t.is_Add and sp.expand(t + 1 - x) == 0, lambda t: -V).subs(x, U)
        u, v = x, 1 - x
    g = sp.expand_log(g, force=True).subs({sp.log(U): P, sp.log(V): Q})
    g = sp.expand(g)
    if g.has(x) or any(t.args[0].free_symbols & {U, V} for t in g.atoms(sp.log)) or not g.has(P, Q):
        raise NotThisKind
    B0 = sp.gamma((a + 1) / 2) * sp.gamma((b + 1) / 2) / (2 * sp.gamma((a + b) / 2 + 1)) if trig else \
        sp.gamma(a + 1) * sp.gamma(b + 1) / sp.gamma(a + b + 2)
    general = ig(u**a * v**b, x, lo, hi)
    rows, total = [], 0
    for t in sp.Add.make_args(g):
        pw = t.as_powers_dict()
        al, be, m, n = (pw.get(z, sp.Integer(0)) for z in (U, V, P, Q))
        c = sp.simplify(t / (U**al * V**be * P**m * Q**n))
        if c.has(U, V, P, Q) or not all(z.is_Integer and 0 <= z <= 4 for z in (m, n)) or m + n > 5:
            raise NotThisKind
        pole = -1 in (al, be)
        if pole:
            # J is infinite at a = -1. With R = (a + 1) J, d^n J/db^n = h1 + h2 (a + 1) + ... when d^n R/db^n is 0 there
            (A, i), (B, j) = ((al, m), (be, n)) if al == -1 else ((be, n), (al, m))          # J is symmetric in a and b
            R = (sp.gamma((a + 3) / 2) * sp.gamma((b + 1) / 2) / sp.gamma((a + b) / 2 + 1)) if trig else sp.gamma(a + 2) * sp.gamma(b + 1) / sp.gamma(a + b + 2)
            R = sp.diff(R, b, j) if j else R
            if neat(R.subs({a: A, b: B})) != 0:
                raise NotThisKind                            # the integral of this term diverges
            w = sp.diff(R, a, i + 1).subs({a: A, b: B}) / (i + 1)
        else:
            w = (sp.diff(B0, a, m, b, n) if m + n else B0).subs({a: al, b: be})
        w = neat(w)
        if bad(w) or w.has(a, b):
            raise NotThisKind
        total += c * w
        rows.append((c, al, be, m, n, w, pole))
    total = neat(total)
    steps = [node('Start from the Beta integral $J(a, b) = %s = %s$' % (general, L(B0)))]
    if len(rows) > 1:
        steps.append(node('Write the integrand as a sum of powers and powers of logarithms: $%s$' % L(
            g.subs({P: sp.log(u), Q: sp.log(v)}, simultaneous=True).subs({U: u, V: v}, simultaneous=True))))
    steps.append(node('Each derivative with respect to $a$ brings down a factor $\\ln %s$, and each with respect to $b$ a factor $\\ln %s$' % (
        L(u) if not trig else '(\\sin x)'.replace('x', L(x)), '(%s)' % L(v) if not trig else '(\\cos x)'.replace('x', L(x)))))
    steps.append(node('The derivatives of $\\ln \\Gamma$ are $\\psi, \\psi\', \\dots$, with $\\psi(1) = -\\gamma$, $\\psi\\left(\\tfrac{1}{2}\\right) = -\\gamma - 2 \\ln 2$, '
                      '$\\psi\'(1) = \\frac{\\pi^2}{6}$ and $\\psi\'\\left(\\tfrac{1}{2}\\right) = \\frac{\\pi^2}{2}$'))
    for c, al, be, m, n, w, pole in rows:
        d = '' if m + n == 0 else '\\frac{\\partial%s}{%s%s}' % ('' if m + n == 1 else '^{%s}' % (m + n),
                                                                 '' if not m else '\\partial a' + ('^{%s}' % m if m > 1 else ''), '' if not n else '\\partial b' + ('^{%s}' % n if n > 1 else ''))
        piece = u**al * v**be * sp.log(u)**m * sp.log(v)**n
        steps.append(node('At $a = %s$, $b = %s$: $%s = %sJ = %s$' % (L(al), L(be), ig(piece, x, lo, hi), d + '\\,' if d else '', L(w)) + (', as a limit: $J$ itself is infinite there' if pole else '')))
    if len(rows) > 1 or rows[0][0] != 1:
        steps.append(node('With the constants: $%s = %s$' % (ig(f, x, lo, hi), L(total))))
    return steps, total


def to_n(f, k, lo, hi):
    """sum of c_i ln(k + s_i) + r_j / (k + t_j)^m from lo to oo."""
    if hi != sp.oo or not f.has(sp.log) or not sp.sympify(lo).is_Integer:
        raise NotThisKind
    K = sp.Symbol('K', positive=True)
    logs, rest = {}, 0                                       # {s: c} for c ln(k + s)
    free = 0
    for t in sp.Add.make_args(sp.expand(f)):
        c, g = t.as_independent(k, as_Add=False)
        if not isinstance(g, sp.log):
            rest += t
            continue
        lead, fs = sp.factor_list(sp.together(g.args[0]).as_numer_denom()[0], k)
        lead2, gs = sp.factor_list(sp.together(g.args[0]).as_numer_denom()[1], k)
        free += c * sp.log(sp.sympify(lead) / lead2)
        for (q, m), sign in [(z, 1) for z in fs] + [(z, -1) for z in gs]:
            if not q.is_polynomial(k) or sp.degree(q, k) > 2:
                raise NotThisKind
            A = sp.Poly(q, k)
            free += c * sign * m * sp.log(A.LC())
            for r, mult in sp.roots(A).items():
                logs[-r] = logs.get(-r, 0) + c * sign * m * mult
    if not logs:
        raise NotThisKind
    poles = []                                               # (t, m, r) for r/(k + t)^m
    rest = sp.apart(sp.together(rest), k) if rest else sp.Integer(0)
    for t in sp.Add.make_args(rest) if rest else ():
        num, den = sp.fraction(sp.factor(t))
        if num.has(k) or not den.is_polynomial(k):
            raise NotThisKind
        rs = sp.roots(sp.Poly(den, k))
        if len(rs) != 1:
            raise NotThisKind
        (r, m), = rs.items()
        poles.append((-r, m, sp.simplify(t * (k - r)**m)))
    if sp.simplify(sum(logs.values())) != 0 or sp.simplify(sp.expand_log(free, force=True)) != 0:
        raise NotThisKind                                    # N ln N or N would be left
    if sp.simplify(sum(c * s for s, c in logs.items()) + sum(r for _, m, r in poles if m == 1)) != 0:
        raise NotThisKind                                    # ln N would be left
    prod = sp.gammasimp(sp.Mul(*[sp.gamma(lo + s)**(-c) for s, c in logs.items()])) if all(sp.sympify(c).is_Integer for c in logs.values()) else None
    v1 = sp.log(sp.simplify(prod.rewrite(sp.sin)) if prod.has(sp.I) else prod) if prod is not None else sp.Add(*[-c * sp.log(sp.gamma(lo + s)) for s, c in logs.items()])
    v2 = 0
    for t, m, r in poles:
        v2 += -r * sp.digamma(lo + t) if m == 1 else r * sp.zeta(m, lo + t)
    value = sp.expand_log(v1, force=False) + neat(sp.sympify(v2)) if v2 else v1
    value = sp.simplify(value) if sp.count_ops(sp.simplify(value)) < sp.count_ops(value) else value
    if bad(value):
        raise NotThisKind
    n = sp.Symbol('N')
    split = sp.Add(*[c * sp.log(k + s) for s, c in logs.items()], evaluate=False) + rest
    steps = [node('Split the logarithms and the fractions: $%s = %s$' % (L(f), L(split)))]
    nice = all(sp.sympify(s).is_Integer and lo + s >= 1 for s in logs) and len(logs) == 2 and sorted(logs.values(), key=str) in ([-1, 1], [1, -1])
    S1 = sum(c * sp.loggamma(n + 1 + s) for s, c in logs.items())
    if nice:
        up, down = (next(s for s, c in logs.items() if c == j) for j in (1, -1))
        left = sp.Mul(*[(n + 1 + down + j) for j in range(up - down)]) / sp.Mul(*[lo + down + j for j in range(up - down)]) if up > down else \
            sp.Mul(*[lo + up + j for j in range(down - up)]) / sp.Mul(*[(n + 1 + up + j) for j in range(down - up)])
        steps.append(node('Added up from $%s = %s$ to $N$, the logarithms cancel in pairs (they telescope) and leave $\\ln %s$' % (L(k), L(lo), '\\left(%s\\right)' % L(left))))
    else:
        steps.append(node('Added up from $%s = %s$ to $N$, $\\sum \\ln(%s + s) = \\ln\\Gamma(N + 1 + s) - \\ln\\Gamma(%s + s)$, and by Stirling\'s formula '
                          '$\\ln\\Gamma(N + 1 + s) = \\left(N + s + \\frac{1}{2}\\right) \\ln N - N + \\frac{1}{2} \\ln 2\\pi + o(1)$' % (L(k), L(lo), L(k), L(lo))))
    if any(m == 1 for _, m, _ in poles):
        steps.append(node('For the fractions, $\\sum_{%s=%s}^{N} \\frac{1}{%s + t} = \\psi(N + 1 + t) - \\psi(%s + t)$ with $\\psi(N + 1 + t) = \\ln N + o(1)$, and $\\psi(1) = -\\gamma$' % (L(k), L(lo), L(k), L(lo))))
    steps.append(node('As $N \\to \\infty$ all terms that grow cancel, and what is left is $%s$' % L(value)))
    return steps, value


def harmonic_finite(f, k, lo, n):
    """sum of p(k) H_k from lo to n for a polynomial p, by parts."""
    H = sp.harmonic(k)
    p, rest = sp.expand(f).coeff(H), sp.expand(f).coeff(H, 0)
    if p == 0 or not p.is_polynomial(k) or not rest.is_polynomial(k) or rest.has(sp.harmonic) or sp.expand(f - p * H - rest) != 0 or not sp.sympify(lo).is_Integer or lo < 0:
        raise NotThisKind
    j = sp.Symbol('j', integer=True, positive=True)
    P = sp.factor(sp.summation(p, (k, 1, n)))
    Pj = sp.expand(P.subs(n, j - 1) / j)                     # P(j - 1)/j = polynomial + c/j
    c = Pj.coeff(j, -1)
    inner = sp.summation(sp.expand(Pj - c / j), (j, 1, n))
    v = sp.factor(P + 0) * sp.harmonic(n) - c * sp.harmonic(n) - inner
    v = sp.factor(sp.collect(sp.expand(v), sp.harmonic(n)).coeff(sp.harmonic(n))) * sp.harmonic(n) + sp.factor(sp.expand(v).coeff(sp.harmonic(n), 0))
    steps = [node('Write $H_{%s} = \\sum_{j=1}^{%s} \\frac{1}{j}$ and change the order of the two sums: $\\sum_{%s=1}^{%s} %s = \\sum_{j=1}^{%s} \\frac{1}{j} \\sum_{%s=j}^{%s} %s$' % (
                 L(k), L(k), L(k), L(n), L(p * H), L(n), L(k), L(n), L(p))),
             node('The inner sum is $P(%s) - P(j - 1)$ with $P(m) = \\sum_{%s=1}^{m} %s = %s$' % (L(n), L(k), L(p), L(P.subs(n, sp.Symbol('m'))))),
             node('So the sum is $P(%s) H_{%s} - \\sum_{j=1}^{%s} \\left(%s\\right) = %s$' % (L(n), L(n), L(n), L(Pj), L(v)))]
    more = sp.summation(rest, (k, 1, n)) if rest else 0
    less = sum(sp.expand(f).subs(k, i) for i in range(1, int(lo))) if lo > 1 else -rest.subs(k, 0) if lo == 0 else 0
    if more or less:
        v = sp.factor(sp.expand(v + more - less).coeff(sp.harmonic(n))) * sp.harmonic(n) + sp.factor(sp.expand(v + more - less).coeff(sp.harmonic(n), 0))
        steps.append(node('With the other terms the sum is $%s$' % L(v)))
    return steps, v


def arctan_sum(f, k, lo, hi):
    """sum of arctan R(k) with R = (g(k + s) - g(k))/(1 + g(k) g(k + s)) for a linear g: differences of arctangents."""
    c, t = f.as_independent(k, as_Add=False)
    if not isinstance(t, sp.atan) or not sp.sympify(lo).is_Integer or not t.args[0].is_rational_function(k):
        raise NotThisKind
    num, den = sp.fraction(sp.cancel(sp.together(t.args[0])))
    if num.has(k) or sp.degree(den, k) != 2:
        raise NotThisKind
    A, B = sp.symbols('A B')
    for s in (1, 2, 3):
        g = A * k + B
        eqs = sp.Poly(sp.expand(A * s * den - num * (1 + g * g.subs(k, k + s))), k).all_coeffs()
        sols = [q for q in sp.solve(eqs, [A, B], dict=True) if A in q and B in q and all(v.is_real for v in q.values()) and q[A].is_positive]
        for q in sols:
            G = g.subs(q)
            T = lambda n: sp.atan(G.subs(k, n))
            # arctan u - arctan v = arctan((u - v)/(1 + u v)) needs u v > -1; it holds from some k on, and is tested before
            jump = [i for i in range(int(lo), int(lo) + 40) if not G.free_symbols - {k} and G.subs(k, i) * G.subs(k, i + s) <= -1]
            if jump or G.free_symbols - {k}:
                continue
            top = sp.pi / 2 * s if hi == sp.oo else sum(T(hi + 1 + i) for i in range(s))
            first = sum(T(lo + i) for i in range(s))
            v = c * (top - first)
            return [node('Since $\\arctan u - \\arctan v = \\arctan \\frac{u - v}{1 + u v}$ for $u v > -1$, each term is a difference: $%s = %s - %s$' % (
                        L(t), L(T(k + s)), L(T(k)))),
                    node('The sum telescopes: up to $%s$ it is $%s - %s$' % ('N' if hi == sp.oo else L(hi), ' + '.join(L(T((sp.Symbol('N') if hi == sp.oo else hi) + 1 + i)) for i in range(s)),
                                                                            L(first) if s == 1 else '\\left(%s\\right)' % L(first)))] + (
                        [node('As $N \\to \\infty$ each arctangent tends to $\\frac{\\pi}{2}$')] if hi == sp.oo else []) + [node('So the sum is $%s$' % L(v))], v
    raise NotThisKind


def wave_sum(f, k, lo, hi):
    """cos(k t)/k^m for even m and sin(k t)/k^m for odd m, also with (-1)^k: Bernoulli's polynomials, for t between 0 and 2 pi
    (between -pi and pi with (-1)^k). Returns (steps, value, conditions)."""
    c, g = sp.factor_terms(f).as_independent(k, as_Add=False)
    waves = [t for t in sp.Mul.make_args(g) if isinstance(t, (sp.cos, sp.sin))]
    if lo != 1 or hi != sp.oo or len(waves) != 1:
        raise NotThisKind
    w = waves[0]
    t, rest = sp.cancel(w.args[0] / k), sp.powsimp(sp.cancel(g / w) if not g.has(sp.Pow(-1, k)) else sp.simplify(g / w / (-1)**k))
    m = -rest.as_base_exp()[1] if rest != 1 and rest.as_base_exp()[0] == k else 0
    if t.has(k) or not sp.sympify(m).is_Integer or m < 1 or (m % 2 == 0) != isinstance(w, sp.cos):
        raise NotThisKind
    other = g.has(sp.Pow(-1, k))
    m, u = int(m), sp.Symbol('u')
    sign = (-1)**(m // 2 + 1)
    B = sp.bernoulli(m, u)
    v = sp.expand(c * sign * (2 * sp.pi)**m / (2 * sp.factorial(m)) * B.subs(u, (t + sp.pi if other else t) / (2 * sp.pi)))
    name = 'cos' if m % 2 == 0 else 'sin'
    u0 = t + sp.pi if other else t                     # 2 pi u, which must lie between 0 and 2 pi
    edge = sp.Le if m >= 2 else sp.Lt                  # for m >= 2 the series meets the polynomial at the ends too; sin(kt)/k jumps there
    where = [c for c in (sp.simplify(edge(0, u0)), sp.simplify(edge(u0, 2 * sp.pi))) if c is not sp.true]
    steps = [node('Here $(-1)^k \\%s(%s) = \\%s\\left(k\\left(%s + \\pi\\right)\\right)$' % (name, L(w.args[0]), name, L(t)))] if other else []
    return steps + [node('The Fourier series of Bernoulli\'s polynomial $B_{%d}(u) = %s$ is, for $0 < u < 1$: $\\sum_{k=1}^{\\infty} \\frac{\\%s(2\\pi k u)}{k^{%d}} = %s\\,B_{%d}(u)$' % (
                        m, L(B), name, m, L(sp.Integer(sign) * (2 * sp.pi)**m / (2 * sp.factorial(m))), m)),
                    node('With $u = %s$ the sum is $%s$' % (L((t + sp.pi if other else t) / (2 * sp.pi)), L(v)))], v, where


def eta_sum(f, k, lo, hi):
    """c (-1)^k / k^s from a whole start >= 1 to infinity, for s with letters: the alternating zeta series,
    sum_{k>=1} (-1)^(k+1)/k^s = (1 - 2^(1-s)) zeta(s). Holds for s > 0 and s != 1 (at s = 1 the sum is ln 2);
    returns (steps, value, conditions)."""
    if hi != sp.oo or not sp.sympify(lo).is_Integer or lo < 1:
        raise NotThisKind
    g = sp.simplify(f / (-1)**k)
    c, e = g.as_independent(k, as_Add=False)
    if not (e.is_Pow and e.base == k) or e.exp.has(k) or not e.exp.free_symbols:
        raise NotThisKind
    s = -e.exp
    eta = (1 - 2**(1 - s)) * sp.zeta(s)
    v = -c * eta - sum(c * (-1)**j / sp.Integer(j)**s for j in range(1, int(lo)))
    head = node('Write $\\eta(%s) = \\sum_{k \\ge 1} \\frac{(-1)^{k+1}}{k^{%s}}$. Taking the even terms twice from the zeta series, '
                '$\\eta(%s) = \\zeta(%s) - 2 \\cdot 2^{-%s} \\zeta(%s) = \\left(1 - 2^{1-%s}\\right) \\zeta(%s)$, for $%s > 0$ and $%s \\ne 1$' % (
                    L(s), L(s), L(s), L(s), L(s), L(s), L(s), L(s), L(s), L(s)))
    rest = [node('Here the sum is $%s\\,\\eta(%s)%s = %s$' % (L(-c), L(s), ' minus its first %d terms' % (lo - 1) if lo > 1 else '', L(v)))]
    return [head] + rest, v, [sp.Ne(s, 1)]


def poly_geometric(f, k, lo, hi):
    """P(k) r^k from an integer start to infinity, for a polynomial P: r d/dr applied to the geometric series once for
    each power of k. Holds for |r| < 1; returns (steps, value, conditions)."""
    if hi != sp.oo or not sp.sympify(lo).is_Integer or not f.has(k):
        raise NotThisKind
    q = sp.cancel(sp.powsimp(sp.expand_power_exp(f.subs(k, k + 1) / f), force=True))      # r P(k+1)/P(k)
    num, den = sp.fraction(q)
    if not (num.is_polynomial(k) and den.is_polynomial(k)) or sp.degree(num, k) != sp.degree(den, k):
        raise NotThisKind
    r = sp.simplify(sp.Poly(num, k).LC() / sp.Poly(den, k).LC())
    if r.has(k) or r == 0:
        raise NotThisKind
    P = sp.simplify(sp.powsimp(sp.powdenest(f / r**k, force=True), force=True))
    if P.has(k) and not P.is_polynomial(k):
        raise NotThisKind
    deg = sp.degree(P, k) if P.has(k) else 0
    if deg > 12:
        raise NotThisKind
    size = sp.Abs(r)
    if size.is_number:
        if not size < 1:
            raise NotThisKind                       # |r| >= 1: the terms do not go to 0
        conds = []
    else:
        conds = [size < 1]
    lo = int(lo)
    w, j = sp.Symbol('w'), sp.Symbol('j')
    Q = sp.Poly(sp.expand(P.subs(k, j + lo)), j)    # the sum from j = 0 of Q(j) r^j, times r^lo
    S, Ss, rows = 1 / (1 - w), [1 / (1 - w)], []
    for m in range(1, Q.degree() + 1):
        S = sp.factor(w * sp.diff(S, w))
        Ss.append(S)
    kk = lambda m: '' if m == 0 else 'j' if m == 1 else 'j^{%d}' % m
    for m in range(1, min(Q.degree(), 3) + 1):
        rows.append(node('$\\sum %s w^j = w \\frac{d}{dw} \\sum %s w^j = %s$' % (kk(m), kk(m - 1), L(Ss[m]))))
    if Q.degree() > 3:
        rows.append(node('and so on, up to $\\sum j^{%d} w^j = %s$' % (Q.degree(), L(Ss[-1]))))
    total = sum(c * Ss[m] for (m,), c in Q.terms())
    v = sp.factor(sp.simplify((w**lo * total).subs(w, r)))
    steps = [node('Start from the geometric series $\\sum_{j \\ge 0} w^j = \\frac{1}{1 - w}$ for $|w| < 1$. Multiplying by $w \\frac{d}{dw}$ multiplies each term by $j$', rows)]
    if lo:
        steps.append(node('With $k = j + %s$ the sum is $w^{%s} \\sum_{j \\ge 0} \\left(%s\\right) w^j$' % (lo, lo, L(Q.as_expr()))))
    steps.append(node('Here $%s = \\left(%s\\right) w^k$ with $w = %s$: $%s$' % (L(f), L(P), L(r), L(v))))
    return steps, v, conds


def finite_fractions(f, k, lo, n):
    """A rational function with poles at whole numbers, summed to n: a polynomial, and harmonic numbers."""
    if n == sp.oo or not f.is_rational_function(k) or not sp.sympify(lo).is_Integer:
        return None
    A = sp.apart(sp.together(f), k)
    poly, v = 0, 0
    for t in sp.Add.make_args(A):
        den = sp.fraction(sp.factor(t))[1]
        if not den.has(k):
            poly += t
            continue
        rs = sp.roots(sp.Poly(den, k))
        if len(rs) != 1:
            return None
        (r, q), = rs.items()
        c = sp.simplify(t * (k - r)**q)
        if c.has(k) or not r.is_Integer or lo - r < 1 or abs(r) > 20:
            return None
        Hn = sp.harmonic(n, q) if q > 1 else sp.harmonic(n)
        v += c * (Hn + sum(1 / (n + i)**q for i in range(1, int(-r) + 1)) - sum(1 / (n - i)**q for i in range(0, int(r))) - sp.harmonic(lo - r - 1, q))
    if not v:
        return None
    v = sp.expand(v)
    hs = sorted(v.atoms(sp.harmonic), key=str)
    rest = v.subs({h: 0 for h in hs}) + (sp.summation(poly, (k, lo, n)) if poly else 0)
    v = sum(v.coeff(h) * h for h in hs) + sp.factor(rest)
    return ([node('Split into a polynomial and partial fractions: $%s = %s$' % (L(f), L(A)))] if A != f else []) + [
        node('By the definition $H_n = 1 + \\frac{1}{2} + \\dots + \\frac{1}{n}$, each fraction adds up to a difference of harmonic numbers, and $H_{n+m} = H_n + \\frac{1}{n+1} + \\dots + \\frac{1}{n+m}$'),
        node('Together the sum is $%s$' % L(v))], v


def harmonic_special(f, k, lo, hi):
    """1/(k + m) to n; H_k^(q)/k^q, finite or not, by symmetry; two known squares."""
    if lo != 1 and not (hi != sp.oo and not f.has(sp.harmonic)):
        return None
    c, g = f.as_independent(k, as_Add=False)
    num, den = sp.fraction(sp.together(g))
    if not f.has(sp.harmonic):
        m = sp.simplify(den - k)
        if hi == sp.oo or num.has(k) or not m.is_Integer or lo + m < 1:
            return finite_fractions(f, k, lo, hi)
        v = c * num * (sp.harmonic(hi + m) - sp.harmonic(lo + m - 1))
        return [node('By the definition $H_n = 1 + \\frac{1}{2} + \\dots + \\frac{1}{n}$ the sum is $%s$' % L(v))], v
    h = [t for t in g.atoms(sp.harmonic) if t.args[0] == k]
    if len(h) != 1:
        return None
    q = h[0].args[1] if len(h[0].args) > 1 else sp.Integer(1)
    if q.is_Integer and q >= 1 and sp.simplify(g * k**q / h[0]) == 1 and (hi != sp.oo or q > 1):
        top = lambda s: sp.zeta(s) if hi == sp.oo else sp.harmonic(hi, s) if s > 1 else sp.harmonic(hi)
        v = c * (top(q)**2 + top(2 * q)) / 2
        return [node('Written out, the sum is $\\sum_{j \\le k} \\frac{1}{j^{%s} k^{%s}}$, over half of the square of all pairs $(j, k)$ with the diagonal' % (q, q)),
                node('Both halves are equal and the diagonal $j = k$ belongs to both, so twice the sum is $%s + %s$' % (L(top(q)**2), L(top(2 * q)))),
                node('The sum is $%s$' % L(v))], v
    if hi == sp.oo and q == 1:
        for r, v in ((1 / k**2, sp.Rational(17, 360)), (1 / (k + 1)**2, sp.Rational(11, 360))):
            if sp.simplify(g / h[0]**2 / r) == 1:
                return [node('A known quadratic Euler sum: $\\sum_{k \\ge 1} %s = %s$' % (L(sp.harmonic(k)**2 * r), L(v * sp.pi**4)))], c * v * sp.pi**4
    return None


def euler_sum(q):
    """sum H_k / k^q for k >= 1 (Euler)."""
    return sp.expand((1 + sp.Rational(q, 2)) * sp.zeta(q + 1) - sp.Rational(1, 2) * sum(sp.zeta(j + 1) * sp.zeta(q - j) for j in range(1, q - 1)))


def harmonic_sum(f, k, lo, hi):
    """Infinite sums of H_k times a rational function, or times z^k, z^k/k, z^k/(k + 1)."""
    H = sp.harmonic(k)
    if r := harmonic_special(f, k, lo, hi):
        return r
    if not f.has(sp.harmonic):
        raise NotThisKind
    if hi != sp.oo:
        return harmonic_finite(f, k, lo, hi)
    if not sp.sympify(lo).is_Integer or lo < 0:
        raise NotThisKind

    def shift(t):                                            # H_(k + m) = H_k + 1/(k + 1) + ...
        m = sp.simplify(t.args[0] - k)
        if len(t.args) > 1 or not m.is_Integer or abs(m) > 6:
            return t
        return H + sum(1 / (k + i) for i in range(1, int(m) + 1)) - sum(1 / (k - i) for i in range(0, -int(m)))
    g = sp.expand(f.replace(lambda t: isinstance(t, sp.harmonic), shift))
    steps = [] if sp.simplify(g - f) == 0 and f.atoms(sp.harmonic) == {H} else [node('Write every harmonic number with $H_{%s}$: $%s$' % (L(k), L(g)))]
    R, rest = sp.factor(g.coeff(H)), g.coeff(H, 0)
    if sp.simplify(g - sp.expand(R * H) - rest) != 0 or R.has(sp.harmonic) or rest.has(sp.harmonic) or R == 0:
        raise NotThisKind
    start = max(int(lo), 1)
    cut = sum(sp.harmonic(i) * R.subs(k, i) for i in range(1, start))
    if R.is_rational_function(k):
        value, more = harmonic_rational(R, rest, k, start, cut)
        return steps + more, value
    if rest != 0:
        raise NotThisKind
    z = sp.simplify(sp.powsimp(R.subs(k, k + 1) / R))        # z^k times a rational function
    z = sp.limit(z, k, sp.oo) if z.has(k) else z
    r = sp.simplify(R / z**k)
    if z.has(k) or not r.is_rational_function(k) or z == 0:
        raise NotThisKind
    c = sp.cancel(r)
    Z = sp.Symbol('z')
    if not c.has(k):
        G, why = -sp.log(1 - Z) / (1 - Z), None
        fact = '\\sum_{k \\ge 1} H_k z^k = -\\frac{\\ln(1 - z)}{1 - z}'
    elif not sp.simplify(c * k).has(k):
        c = sp.simplify(c * k)
        G = sp.polylog(2, Z) + sp.log(1 - Z)**2 / 2
        fact, why = '\\sum_{k \\ge 1} \\frac{H_k}{k} z^k = \\operatorname{Li}_2(z) + \\frac{1}{2} \\ln^2(1 - z)', 'Divide by $z$ and integrate from $0$ to $z$'
    elif not sp.simplify(c * (k + 1)).has(k):
        c = sp.simplify(c * (k + 1))
        G = sp.log(1 - Z)**2 / (2 * Z)
        fact, why = '\\sum_{k \\ge 1} \\frac{H_k}{k + 1} z^k = \\frac{\\ln^2(1 - z)}{2 z}', 'Integrate from $0$ to $z$ and divide by $z$'
    elif z == -1 and not sp.simplify(c * k**2).has(k):
        v = sp.simplify(c * k**2) * -sp.Rational(5, 8) * sp.zeta(3) - cut
        return steps + [node('A known alternating Euler sum: $\\sum_{k \\ge 1} (-1)^{k+1} \\frac{H_k}{k^2} = \\frac{5}{8} \\zeta(3)$')], v
    else:
        raise NotThisKind
    if z == 1 or z.is_number and not (abs(z) < 1 or z == -1 and why):
        raise NotThisKind
    v = sp.expand_func(G.subs(Z, z))
    v = sp.simplify(c * v - cut)
    steps.append(node('Since $H_k = \\sum_{j \\le k} \\frac{1}{j}$, the product of $-\\ln(1 - z) = \\sum \\frac{z^j}{j}$ and $\\frac{1}{1 - z} = \\sum z^i$ is $\\sum_{k \\ge 1} H_k z^k = -\\frac{\\ln(1 - z)}{1 - z}$'))
    if why:
        steps.append(node('%s: $%s$' % (why, fact)))
    steps.append(node('Here $z = %s$%s: the sum is $%s$' % (L(z), '' if not cut else ', and the terms before $k = %s$ are taken off' % L(sp.Integer(start)), L(v))))
    return steps, v


def harmonic_rational(R, rest, k, start, cut):
    A = sp.apart(R, k)
    ones, value, steps = {}, 0, []                           # ones: {m: c} for c H_k/(k + m)
    parts = []
    extra = sp.sympify(rest)
    for t in sp.Add.make_args(A):
        num, den = sp.fraction(sp.factor(t))
        rs = sp.roots(sp.Poly(den, k)) if den.has(k) else {}
        if num.has(k) or len(rs) != 1:
            raise NotThisKind
        (r, q), = rs.items()
        m, c = -r, sp.simplify(t * (k - r)**q)
        if not m.is_Integer or not 0 <= m <= 8:
            raise NotThisKind
        # H_k/(k + m)^q = H_(k+m)/(k + m)^q - sum_(i=1..m) 1/((k + i)(k + m)^q): the first part is the sum for m = 0 from m + 1 on
        extra -= c * sum(1 / ((k + i) * (k + m)**q) for i in range(1, int(m) + 1))
        head = sum(sp.harmonic(i) / sp.Integer(i)**q for i in range(1, int(m) + 1))
        if q >= 2:
            value += c * (euler_sum(q) - head)
            parts.append(q)
        else:
            ones[int(m)] = c
            value -= c * head
    if sp.simplify(sum(ones.values())) != 0:
        raise NotThisKind                                    # ln^2 N would be left
    # sum over k <= N of H_(k+m)/(k+m) = ((H_(N+m))^2 + H^(2)_(N+m))/2: for coefficients that add to 0 nothing is left
    if extra != 0:
        E = sp.apart(sp.together(extra), k)
        s = 0
        residue = 0
        for t in sp.Add.make_args(E):
            if t == 0:
                continue
            num, den = sp.fraction(sp.factor(t))
            rs = sp.roots(sp.Poly(den, k)) if den.has(k) else {}
            if num.has(k) or len(rs) != 1:
                raise NotThisKind
            (r, q), = rs.items()
            c = sp.simplify(t * (k - r)**q)
            if q == 1:
                residue += c
                s -= c * sp.digamma(1 - r)
            else:
                s += c * sp.zeta(q, 1 - r)
        if sp.simplify(residue) != 0:
            raise NotThisKind
        value += neat(sp.sympify(s))
    if start > 1:
        value -= cut + sum(sp.sympify(rest).subs(k, i) for i in range(1, start))
    value = sp.expand(value)
    if len(sp.Add.make_args(A)) > 1:
        steps.append(node('Split into partial fractions: $%s = %s$' % (L(R), L(A))))
    if any(m for m in ones) or sp.sympify(extra - rest) != 0:
        steps.append(node('In a term with $k + m$ write $H_k = H_{k+m} - \\frac{1}{k+1} - \\dots - \\frac{1}{k+m}$ and count from $k + m$: what is added are sums of plain fractions'))
    if ones:
        steps.append(node('$\\sum_{k=1}^{N} \\frac{H_k}{k} = \\frac{1}{2}\\left(H_N^2 + \\sum_{k=1}^{N} \\frac{1}{k^2}\\right)$, so these parts cancel as $N \\to \\infty$ because their coefficients add up to $0$'))
    for q in sorted(set(parts)):
        steps.append(node('Euler\'s formula $\\sum_{k \\ge 1} \\frac{H_k}{k^q} = \\left(1 + \\frac{q}{2}\\right) \\zeta(q + 1) - \\frac{1}{2} \\sum_{j=1}^{q-2} \\zeta(j + 1) \\zeta(q - j)$ with $q = %d$: $%s$' % (q, L(euler_sum(q)))))
    steps.append(node('Together the sum is $%s$' % L(value)))
    return value, steps


FOLDS = (sp.Abs, sp.sign, sp.Max, sp.Min)


def letter_values(p, n=6):
    """A few values of the problem's letters that its conditions allow: [{}] when it has none."""
    import random
    from .scope import tests_of, wide
    if not p.letters:
        return [{}]
    return wide(sorted(p.letters, key=str), tests_of(p.conditions + p.assumed), random.Random(13), n) or None


STEPS = (sp.floor, sp.ceiling)


def by_pieces(f, x, lo, hi, at=({},)):
    """|u|, sign u, max, min, floor and ceiling: split the interval where an inside changes sign or a floor jumps, then an
    antiderivative on each piece. With letters, at holds values of them that the problem allows. The order of the cuts and
    the sign on each piece must be the same for all of them, as for |x - a| on (0, oo) with a > 0; when the cuts that lie
    inside differ, as for floor(a x) on (0, 1), each group of values gets its own answer and the answers become cases."""
    F = [t for t in f.atoms(*FOLDS, *STEPS) if t.has(x)]
    if not F or not at or any(set(v) != f.free_symbols - {x} for v in at) or any(u.args[0].has(*FOLDS, *STEPS) for u in F):
        raise NotThisKind
    N = lambda e, v: float(sp.N(e.subs(v), 30))
    cand = []
    for t in F:
        if isinstance(t, STEPS):                             # floor(alpha x + beta) jumps where alpha x + beta is a whole number
            P = sp.Poly(t.args[0], x)
            if P.degree() != 1 or lo in (-sp.oo, sp.oo) or hi in (-sp.oo, sp.oo):
                raise NotThisKind
            al, be = P.all_coeffs()
            ys = [N(t.args[0].subs(x, e), v) for v in at for e in (lo, hi)]
            ms = range(math.floor(min(ys)) + 1, math.ceil(max(ys)))
            if len(ms) > 40:
                raise NotThisKind
            cand += [(m - be) / al for m in ms]
            continue
        for h in [t.args[0] - q for q in t.args[1:]] if isinstance(t, (sp.Max, sp.Min)) else [t.args[0]]:
            z = sp.solveset(h, x, sp.Interval.open(lo, hi) if at == ({},) else sp.S.Reals)
            if not isinstance(z, sp.FiniteSet) and z != sp.S.EmptySet:
                raise NotThisKind
            cand += list(z)
    cand = list(dict.fromkeys(sp.simplify(c) for c in cand))
    if len(cand) > 40:
        raise NotThisKind
    inside = lambda c, v: (lo == -sp.oo or N(c - lo, v) > 1e-12) and (hi == sp.oo or N(hi - c, v) > 1e-12)
    groups = {}
    for v in at:
        groups.setdefault(tuple(inside(c, v) for c in cand), []).append(v)
    if len(groups) > 4:
        raise NotThisKind
    cases = [(sig, vs) + piece_sum(f, x, lo, hi, [c for c, i in zip(cand, sig) if i], vs) for sig, vs in groups.items()]
    if len(cases) == 1:
        return cases[0][2], cases[0][3]
    letters = sorted(f.free_symbols - {x}, key=str)
    varying = [i for i in range(len(cand)) if len({sig[i] for sig, *_ in cases}) > 1]

    def where(c):
        r = [w for w in ((c > lo) if lo != -sp.oo else None, (c < hi) if hi != sp.oo else None) if w is not None]
        return sp.And(*r)

    def plain(rel):
        if len(letters) == 1:
            try:
                got = sp.solve(rel, letters[0])
                if isinstance(got, sp.Basic) and got not in (sp.true, sp.false):
                    return got
            except Exception:
                pass
        return rel
    if len(letters) == 1:
        cases.sort(key=lambda q: min(N(letters[0], v) for v in q[1]))
    out = []
    for sig, vs, rows, total in cases:
        cond = sp.simplify(sp.And(*[plain(where(cand[i]) if sig[i] else sp.Not(where(cand[i]))) for i in varying]))
        out.append((total, cond, rows))
    value = sp.Piecewise(*[(t, c) for t, c, _ in out[:-1]], (out[-1][0], True))
    steps = [node('Where the cuts lie depends on the letters, so there are %d cases' % len(out))] + \
            [node('Otherwise: $%s$' % L(t) if i == len(out) - 1 else 'When $%s$: $%s$' % (L(c), L(t)), rows) for i, (t, c, rows) in enumerate(out)]
    return steps, value


def piece_sum(f, x, lo, hi, cuts, at):
    """(steps, value) of the integral from lo to hi, the cuts lying inside in the same order for all values in at."""
    from .worked import antiderivative
    N = lambda e, v: float(sp.N(e.subs(v), 30))
    orders = {tuple(sorted(cuts, key=lambda c: N(c, v))) for v in at}
    if len(orders) > 1:
        raise NotThisKind
    ends = [lo, *(orders.pop() if cuts else ()), hi]
    if len(ends) > 42:
        raise NotThisKind
    rows, parts = [], []
    for a, b in zip(ends, ends[1:]):
        mid = b - 1 if a == -sp.oo and b != sp.oo else a + 1 if b == sp.oo and a != -sp.oo else sp.Integer(0) if a == -sp.oo else (a + b) / 2

        def one(got):
            if len(got) > 1:
                raise NotThisKind
            return got.pop()
        n = lambda e: 1 if one({N(e.subs(x, mid), v) > 0 for v in at}) else -1
        whole = lambda e, up: sp.Integer(one({(math.ceil if up else math.floor)(N(e.subs(x, mid), v)) for v in at}))
        g = f.replace(sp.Abs, lambda u: u if n(u) > 0 else -u).replace(sp.sign, lambda u: sp.Integer(n(u)))
        g = g.replace(lambda t: isinstance(t, sp.Max), lambda t: t.args[0] if n(t.args[0] - t.args[1]) > 0 else t.args[1]).replace(lambda t: isinstance(t, sp.Min), lambda t: t.args[0] if n(t.args[0] - t.args[1]) < 0 else t.args[1])
        g = g.replace(sp.floor, lambda u: whole(u, False)).replace(sp.ceiling, lambda u: whole(u, True))
        ns, G = ([], sp.Integer(0)) if g == 0 else antiderivative(g, x)
        if ns is None or bad(G) or G.has(sp.Piecewise, sp.Integral):
            raise NotThisKind
        w = sp.simplify(sp.limit(G, x, b, '-') - sp.limit(G, x, a, '+'))
        if bad(w):
            raise NotThisKind
        parts.append(w)
        rows.append(node('On $(%s, %s)$: $%s = %s$' % (L(a), L(b), ig(g, x, a, b), L(w)), ns))
    total = sp.simplify(sum(parts))
    if len(rows) == 1:
        return [node('The inside does not change sign on the interval')] + rows, total
    return [node('Split the interval where the inside changes sign or a floor jumps: $%s = %s$' % (L(x), ',\\ '.join(L(c) for c in ends[1:-1])))] + rows + \
           [node('Add the pieces: $%s = %s$' % (' + '.join('\\left(%s\\right)' % L(w) if w.is_Add or L(w).startswith('-') else L(w) for w in parts), L(total)))], total


def pieces_indefinite(f, x):
    """An antiderivative of an integrand with |u|, sign u, max or min and no letters: one on each piece between the points
    where an inside changes sign, with constants that make it continuous, the piece around 0 without one. A single cut often
    allows one formula, as -e^(-|x|) for sign(x) e^(-|x|)."""
    from .worked import antiderivative
    F = [t for t in f.atoms(*FOLDS) if t.has(x)]
    if not F or f.free_symbols != {x} or any(u.args[0].has(*FOLDS) for u in F):
        raise NotThisKind
    H = []
    for t in F:
        H += [t.args[0] - q for q in t.args[1:]] if isinstance(t, (sp.Max, sp.Min)) else [t.args[0]]
    cuts = set()
    for h in H:
        z = sp.solveset(h, x, sp.S.Reals)
        if not isinstance(z, sp.FiniteSet) and z != sp.S.EmptySet:
            raise NotThisKind
        cuts |= {sp.simplify(c) for c in z}
    cuts = sorted(cuts, key=float)
    if not cuts or len(cuts) > 8:
        raise NotThisKind
    ends = [-sp.oo] + cuts + [sp.oo]
    G = []
    for a, b in zip(ends, ends[1:]):
        mid = b - 1 if a == -sp.oo else a + 1 if b == sp.oo else (a + b) / 2
        n = lambda u: 1 if float(sp.N(u.subs(x, mid), 30)) > 0 else -1
        g = f.replace(sp.Abs, lambda u: u if n(u) > 0 else -u).replace(sp.sign, lambda u: sp.Integer(n(u)))
        g = g.replace(lambda t: isinstance(t, sp.Max), lambda t: t.args[0] if n(t.args[0] - t.args[1]) > 0 else t.args[1]).replace(lambda t: isinstance(t, sp.Min), lambda t: t.args[0] if n(t.args[0] - t.args[1]) < 0 else t.args[1])
        ns, A = (None, sp.Integer(0)) if g == 0 else antiderivative(g, x)
        if A is None or bad(A) or A.has(sp.Piecewise, sp.Integral):
            raise NotThisKind
        G.append(A)
    home = next((i for i, (a, b) in enumerate(zip(ends, ends[1:])) if (a == -sp.oo or a <= 0) and (b == sp.oo or 0 < b)), 0)
    C = [None] * len(G)
    C[home] = sp.Integer(0)
    for i in range(home + 1, len(G)):                      # the same value on both sides of each cut
        c = ends[i]
        C[i] = sp.simplify(sp.limit(G[i - 1], x, c, '-') + C[i - 1] - sp.limit(G[i], x, c, '+'))
    for i in range(home - 1, -1, -1):
        c = ends[i + 1]
        C[i] = sp.simplify(sp.limit(G[i + 1], x, c, '+') + C[i + 1] - sp.limit(G[i], x, c, '-'))
    if any(bad(c) for c in C):
        raise NotThisKind
    parts = [sp.expand(g + c) for g, c in zip(G, C)]
    whole = sp.Piecewise(*[(q, x < b if i < len(parts) - 2 or len(parts) == 2 else x <= b) for i, (q, b) in enumerate(zip(parts, cuts))], (parts[-1], True))
    if len(cuts) == 1:
        c = cuts[0]
        for one in (parts[1].subs(x, c + sp.Abs(x - c)), parts[0].subs(x, c - sp.Abs(x - c)), sp.sign(x - c) * parts[1].subs(x, c + sp.Abs(x - c))):
            try:
                d = [complex(sp.N((one - whole).subs(x, t), 30)) for t in (c - 3, c - sp.Rational(1, 3), c + sp.Rational(1, 7), c + 2)]
            except (TypeError, ValueError):
                continue
            if max(abs(z - d[0]) for z in d) < 1e-20:
                return min([q for q in (one, sp.simplify(one)) if not q.has(sp.Piecewise)] or [one], key=sp.count_ops)
    return whole


def indefinite_value(p):
    from .fns import to_sympy
    f, x = to_sympy(p.data['f']), p.data['x']
    try:
        return None, pieces_indefinite(f, x)
    except NotThisKind:
        return None, by_periods(f, x) if not f.has(*STEPS) else by_whole_steps(f, x)


def period_of(f, x):
    """The smallest of a few likely periods of f, or None."""
    import random
    rng = random.Random(9)
    for P in (sp.pi, 2 * sp.pi, sp.pi / 2, sp.Integer(1), sp.Integer(2)):
        try:
            if all(abs(complex(sp.N((f.subs(x, x + P) - f).subs(x, sp.Rational(rng.randint(-900, 900), 97)), 30))) < 1e-20 for _ in range(8)):
                return P
        except (TypeError, ValueError):
            return None
    return None


def by_periods(f, x):
    """An antiderivative of a periodic integrand with |u|, sign, max or min, as |sin x|: whole periods counted with floor,
    F(x) = n I + G(x - n P) with n = floor(x/P), I the integral over one period and G the antiderivative from 0 within it."""
    from .worked import antiderivative
    if not f.has(*FOLDS) or f.free_symbols != {x}:
        raise NotThisKind
    P = period_of(f, x)
    if P is None:
        raise NotThisKind
    u = sp.Dummy('u')
    cand = []
    for t in [t for t in f.atoms(*FOLDS) if t.has(x)]:
        for h in [t.args[0] - q for q in t.args[1:]] if isinstance(t, (sp.Max, sp.Min)) else [t.args[0]]:
            z = sp.solveset(h, x, sp.Interval.open(0, P))
            if not isinstance(z, sp.FiniteSet) and z != sp.S.EmptySet:
                raise NotThisKind
            cand += list(z)
    ends = [sp.Integer(0)] + sorted(set(sp.simplify(c) for c in cand), key=float) + [P]
    if len(ends) > 8:
        raise NotThisKind
    pieces, start = [], sp.Integer(0)
    for a, b in zip(ends, ends[1:]):
        mid = (a + b) / 2
        n = lambda e: 1 if float(sp.N(e.subs(x, mid), 30)) > 0 else -1
        g = f.replace(sp.Abs, lambda w: w if n(w) > 0 else -w).replace(sp.sign, lambda w: sp.Integer(n(w)))
        g = g.replace(lambda t: isinstance(t, sp.Max), lambda t: t.args[0] if n(t.args[0] - t.args[1]) > 0 else t.args[1]).replace(lambda t: isinstance(t, sp.Min), lambda t: t.args[0] if n(t.args[0] - t.args[1]) < 0 else t.args[1])
        ns, A = (None, sp.Integer(0)) if g == 0 else antiderivative(g, x)
        if A is None or bad(A) or A.has(sp.Piecewise, sp.Integral):
            raise NotThisKind
        G = sp.expand(A - sp.limit(A, x, a, '+') + start)       # G continues from the piece before
        pieces.append((G.subs(x, u), b))
        start = sp.limit(A, x, b, '-') - sp.limit(A, x, a, '+') + start
    I = sp.simplify(start)
    G = pieces[0][0] if len(pieces) == 1 else sp.Piecewise(*[(g, u < b) for g, b in pieces[:-1]], (pieces[-1][0], True))
    k = sp.floor(x / P)
    return sp.expand(I * k) + G.subs(u, x - P * k)


def by_whole_steps(f, x):
    """An antiderivative of an integrand with floor(x) or ceiling(x), as floor(x) or x floor(x): on [n, n + 1) they are n
    and n + 1, so F = (sum of the whole steps from 0 to n) + (the part of the last step), with n = floor(x)."""
    from .worked import antiderivative
    S = [t for t in f.atoms(*STEPS) if t.has(x)]
    if not S or any(t.args[0] != x for t in S) or f.free_symbols != {x} or f.has(*FOLDS):
        raise NotThisKind
    n, j = sp.Dummy('n', integer=True), sp.Dummy('j', integer=True)
    g = f.replace(sp.floor, lambda w: n).replace(sp.ceiling, lambda w: n + 1)
    ns, A = antiderivative(g, x)
    if A is None or bad(A) or A.has(sp.Piecewise, sp.Integral):
        raise NotThisKind
    step = sp.simplify((A.subs(x, n + 1) - A.subs(x, n)).subs(n, j))
    whole = sp.factor(sp.summation(step, (j, 0, n - 1)))
    if whole.has(sp.Sum, sp.Piecewise):
        raise NotThisKind
    F = whole + A - A.subs(x, n)
    return sp.expand(F).subs(n, sp.floor(x))


def integral_value(p):
    d = p.data
    from .fns import to_sympy
    f = to_sympy(d['f'])
    if f.has(*FOLDS, *STEPS):
        return by_pieces(f, d['x'], d['a'], d['b'], letter_values(p, 24))
    return beta_logs(to_sympy(d['f']), d['x'], d['a'], d['b'])


def sum_value(p):
    d = p.data
    from .fns import to_sympy
    f, rest = to_sympy(d['f']), (d['x'], d['a'], d['b'])
    if f.has(sp.atan):
        return arctan_sum(f, *rest)
    if f.has(sp.cos, sp.sin):
        return wave_sum(f, *rest)
    if f.has(sp.harmonic) or d['b'] != sp.oo:
        return harmonic_sum(f, *rest)
    if f.has(sp.log):
        return to_n(f, *rest)
    try:
        return eta_sum(f, *rest)
    except NotThisKind:
        return poly_geometric(f, *rest)

"""More worked steps. Sums: r^k cos(k t) by a complex geometric series, z^k over linear factors by the logarithm series,
binomial identities, terms that are differences, 1/(2k+1)^odd by the secant. Integrals: ln(A + B x^2)/(C + D x^2) by a
parameter, and Frullani's formula for exponentials over x^m. Each route returns (nodes, value) or None."""
import sympy as sp

from .worked import L, node

oo = sp.oo


def ig(f, x, lo, hi):
    return '\\int_{%s}^{%s} %s\\,d%s' % (L(lo), L(hi), L(f), L(x))


# --- sums

def damped_wave(f, k, lo, hi):
    """c r^k cos(k t) or c r^k sin(k t) with |r| < 1: real or imaginary part of a geometric series."""
    tr = [u for u in sp.Mul.make_args(f) if isinstance(u, (sp.cos, sp.sin))]
    if hi != oo or len(tr) != 1:
        return None
    t = sp.simplify(tr[0].args[0] / k)
    g = sp.simplify(f / tr[0])
    r = sp.simplify(sp.powsimp(g.subs(k, k + 1) / g))
    if t.has(k) or r.has(k) or r == 1 or not sp.sympify(lo).is_Integer:
        return None
    c = sp.simplify(g / r**k)
    if c.has(k):
        return None
    cosine = isinstance(tr[0], sp.cos)
    D = 1 - 2 * r * sp.cos(t) + r**2
    # r^lo e^(i lo t) (1 - r e^(-i t)) / D
    v = c * r**lo * ((sp.cos(lo * t) - r * sp.cos((lo - 1) * t)) if cosine else (sp.sin(lo * t) - r * sp.sin((lo - 1) * t))) / D
    v = sp.simplify(v)
    n, d = sp.fraction(sp.together(v))
    if n.subs(t, sp.Rational(1, 2)).is_negative and d.subs(t, sp.Rational(1, 2)).is_negative:
        v = sp.expand(-n) / sp.expand(-d)
    part = '\\operatorname{Re}' if cosine else '\\operatorname{Im}'
    z = L(r) + ' e^{i %s}' % L(t)
    return [node('Since $%s = %s e^{i %s %s}$, the sum is %sthe %s part of a geometric series with ratio $z = %s$, and $|z| < 1$' % (
                L(tr[0]), part, L(k), L(t), '$%s$ times ' % L(c) if c != 1 else '', 'real' if cosine else 'imaginary', z)),
            node('$\\sum_{k \\ge %s} z^k = \\frac{%s}{1 - z}$. Multiply top and bottom by the conjugate $1 - %s e^{-i %s}$: the denominator becomes $%s$' % (L(lo), L(sp.Symbol('z')**lo), L(r), L(t), L(D))),
            node('The %s part gives $%s$' % ('real' if cosine else 'imaginary', L(v)))], v


def log_terms(f, k, lo, hi):
    """z^k times a rational function with simple poles at whole numbers: sum z^j/j = -ln(1 - z)."""
    from .worked_series import bases
    if hi != oo or not sp.sympify(lo).is_Integer:
        return None
    for z in bases(f, k) - {1}:
        R = sp.simplify(sp.powsimp(f / z**k))
        if R.has(z) and z.free_symbols & R.free_symbols or not R.is_rational_function(k) or not R.has(k) or sp.fraction(R)[1].has(k) is False:
            continue
        A = sp.apart(R, k)
        v, rows = 0, []
        for t in sp.Add.make_args(A):
            den = sp.fraction(sp.factor(t))[1]
            if not den.has(k) or sp.degree(den, k) != 1:
                return None
            a, b = sp.Poly(den, k).all_coeffs()
            m, c = sp.simplify(b / a), sp.simplify(t * (k + b / a))
            if not m.is_Integer or lo + m < 1 or c.has(k):
                return None
            less = sum(z**j / j for j in range(1, int(lo + m)))
            w = sp.simplify((-sp.log(1 - z) - less) / z**m)
            rows.append(node('$\\sum_{k \\ge %s} \\frac{z^k}{%s} = %s\\left(-\\ln(1 - z)%s\\right) = %s$' % (
                L(lo), L(k + m), '' if m == 0 else 'z^{%s}' % L(-m), '' if less == 0 else ' - \\left(%s\\right)' % L(less), L(w)) + ('' if c == 1 else ', taken $%s$ times' % L(c))))
            v += c * w
        v = sp.simplify(v)
        return ([node('Split into partial fractions: $%s = %s$' % (L(R), L(A)))] if A != R and len(rows) > 1 else []) + [
            node('Use the logarithm series $\\sum_{j \\ge 1} \\frac{z^j}{j} = -\\ln(1 - z)$ with $z = %s$, counting from the shifted index' % L(z), rows),
            node('So the sum is $%s$' % L(v))], v
    return None


def binomial_more(f, k, lo, hi):
    n = sp.Wild('n', exclude=[k])
    if lo != 0 or hi == oo:
        return None
    c, g = f.as_independent(k, as_Add=False)
    hit = g.match(sp.binomial(n, k)**2)
    if hit and hi == hit[n]:
        N = L(hit[n])
        v = sp.binomial(2 * hit[n], hit[n])
        return [node('Write $\\binom{%s}{k}^2 = \\binom{%s}{k} \\binom{%s}{%s - k}$' % (N, N, N, N)),
                node('Compare the coefficients of $t^{%s}$ in $(1 + t)^{%s} (1 + t)^{%s} = (1 + t)^{%s}$: on the left it is the sum, on the right $\\binom{%s}{%s}$ (Vandermonde)' % (N, N, N, L(2 * hit[n]), L(2 * hit[n]), N)),
                node('So the sum is $%s$' % L(c * v))], c * v
    for a in (1, -1):
        hit = g.match(a**k * sp.binomial(n, k) / (k + 1))
        if hit and hi == hit[n]:
            N = hit[n]
            v = c * (2**(N + 1) - 1) / (N + 1) if a == 1 else c / (N + 1)
            return [node('Use $\\frac{1}{k+1} \\binom{%s}{k} = \\frac{1}{%s} \\binom{%s}{k+1}$' % (L(N), L(N + 1), L(N + 1))),
                    node('With $j = k + 1$ the sum is $\\frac{1}{%s} \\sum_{j=1}^{%s} %s\\binom{%s}{j}$' % (L(N + 1), L(N + 1), '' if a == 1 else '(-1)^{j-1} ', L(N + 1))),
                    node('By the binomial theorem all $\\binom{%s}{j}$ from $j = 0$ add up to $%s$, and the term $j = 0$ is $1$: the sum is $%s$' % (
                        L(N + 1), L(2**(N + 1)) if a == 1 else '0$ with alternating signs$', L(v)))], v
    return None


def differences(f, k, lo, hi):
    """f(k) = T(k + 1) - T(k): differences of roots, and terms Gosper's method covers, for sums to n."""
    T = None
    c, g = f.as_independent(k, as_Add=False)
    den = 1 / g
    if den.is_Add and len(den.args) == 2 and all(q.is_Pow and q.exp == sp.S.Half for q in den.args):
        p, q = sorted((z.base for z in den.args), key=lambda z: sp.default_sort_key(z - k))
        if sp.expand(p - q).is_negative:
            p, q = q, p
        d = sp.expand(p - q)
        if d.has(k) or sp.expand(q.subs(k, k + 1) - p) != 0:
            return None
        T = c * sp.sqrt(q) / d
        how = 'Multiply top and bottom by $%s$: $%s = %s$' % (L(sp.sqrt(p) - sp.sqrt(q)), L(f), L(c * (sp.sqrt(p) - sp.sqrt(q)) / d))
    elif hi != oo:
        from sympy.concrete.gosper import gosper_term
        R = gosper_term(f, k)
        if R is None:
            return None
        T = sp.simplify(sp.combsimp(sp.factor(R) * f))
        if sp.simplify(sp.combsimp((T.subs(k, k + 1) - T) / f)) != 1:
            return None
        how = 'With $T_{%s} = %s$ each term is a difference: $%s = T_{%s} - T_{%s}$' % (L(k), L(T), L(f), L(k + 1), L(k))
    if T is None or hi == oo:
        return None
    first, last = sp.simplify(T.subs(k, lo)), sp.simplify(T.subs(k, hi + 1))
    v = min(sp.simplify(last - first), last - first, key=sp.count_ops)
    return [node(how), node('Added up from $%s = %s$ to $%s$, everything cancels but the last part minus the first: $%s%s$' % (
                L(k), L(lo), L(hi), L(last), '' if first == 0 else ' - ' + L(first) if not first.could_extract_minus_sign() else ' - \\left(%s\\right)' % L(first))),
            node('So the sum is $%s$' % L(v))], v


def secant(f, k, lo, hi):
    """(-1)^k/(2k + 1)^(2m + 1): a coefficient of the secant's partial fractions."""
    if hi != oo or lo != 0:
        return None
    for m in range(1, 5):
        c = sp.simplify(f * (2 * k + 1)**(2 * m + 1) / (-1)**k)
        if not c.has(k):
            x = sp.Symbol('x')
            co = sp.series(sp.pi / 4 * sp.sec(sp.pi * x / 2), x, 0, 2 * m + 1).removeO().coeff(x, 2 * m)
            return [node('The partial fractions of the secant are $\\frac{\\pi}{4} \\sec\\frac{\\pi x}{2} = \\sum_{k \\ge 0} (-1)^k \\frac{2k + 1}{(2k + 1)^2 - x^2}$'),
                    node('Expand each fraction in powers of $x$: the coefficient of $x^{%d}$ on the right is $\\sum_{k \\ge 0} \\frac{(-1)^k}{(2k + 1)^{%d}}$' % (2 * m, 2 * m + 1)),
                    node('From $\\sec u = 1 + \\frac{u^2}{2} + \\frac{5 u^4}{24} + \\dots$ with $u = \\frac{\\pi x}{2}$, the coefficient on the left is $%s$' % L(co))] + (
                        [node('Times $%s$: $%s$' % (L(c), L(c * co)))] if c != 1 else []), c * co
    return None


SUMS = [binomial_more, differences, damped_wave, log_terms, secant]


# --- integrals over (0, oo)

def log_quadratic(f, x, lo, hi):
    """c ln(A + B x^2)/(C + D x^2): differentiate with respect to a parameter in the logarithm."""
    if (lo, hi) != (0, oo):
        return None
    lg = [u for u in sp.Mul.make_args(f) if isinstance(u, sp.log)]
    if len(lg) != 1:
        return None
    P, (num, Q) = sp.expand(lg[0].args[0]), sp.fraction(sp.together(f / lg[0]))
    Q = sp.expand(Q)
    if num.has(x) or not (P.is_polynomial(x) and Q.is_polynomial(x)) or sp.degree(P, x) != 2 or sp.degree(Q, x) != 2 or P.coeff(x) != 0 or Q.coeff(x) != 0:
        return None
    A, B, C, D = P.subs(x, 0), P.coeff(x, 2), Q.subs(x, 0), Q.coeff(x, 2)
    if not all(z.is_positive for z in (A, B, C, D)):
        return None
    t = sp.Symbol('t', positive=True)
    root = lambda z: sp.sqrt(z)
    dI = sp.simplify(num * sp.pi / (root(D) * (root(A * D) + t * root(C))))
    I0 = sp.simplify(num * sp.pi * sp.log(A) / (2 * root(C * D)))
    v = sp.simplify(num * sp.pi / root(C * D)) * sp.log(sp.simplify(root(A) + root(B * C / D)))
    return [node('Put a parameter in the logarithm: $I(t) = %s$. The integral is $I(%s)$, and $I(0) = %s$' % (ig(num * sp.log(A + t**2 * x**2) / Q, x, 0, oo), L(root(B)), L(I0))),
            node('Differentiate under the integral: $I\'(t) = %s = %s$, by partial fractions and two arctangents' % (ig(num * 2 * t * x**2 / ((A + t**2 * x**2) * Q), x, 0, oo), L(dI))),
            node('Integrate from $0$ to $%s$ and add $I(0)$: $%s$' % (L(root(B)), L(v)))], v


def frullani_general(f, x, lo, hi):
    """(G(a x) - G(b x))/x on (0, oo), with G having limits at 0 and at oo: (G(0) - G(oo)) ln(b/a)."""
    if (lo, hi) != (0, oo):
        return None
    g = sp.expand(sp.cancel(f * x))
    ts = sp.Add.make_args(g)
    if len(ts) != 2 or g.has(sp.exp):              # sums of exponentials: frullani below
        return None
    scales = lambda t: {sp.simplify(u.args[0] / x) for u in sp.preorder_traversal(t) if isinstance(u, sp.Function) and u.args and not sp.simplify(u.args[0] / x).has(x)}
    s1, s2 = scales(ts[0]), scales(ts[1])
    if len(s1) != 1 or len(s2) != 1:
        return None
    a, b = s1.pop(), s2.pop()
    k = sp.simplify(b / a)
    if k == 1 or k.is_positive is False or sp.simplify(ts[0].subs(x, k * x) + ts[1]) != 0:
        return None
    try:
        g0, goo = sp.limit(ts[0], x, 0, '+'), sp.limit(ts[0], x, oo)
    except Exception:                              # no limit, as for cos at oo
        return None
    if not (g0.is_finite and goo.is_finite) or g0.has(sp.Limit, sp.AccumBounds) or goo.has(sp.Limit, sp.AccumBounds):
        return None
    v = sp.simplify(g0 - goo) * sp.log(k)
    G = ts[0]
    return [node('The integrand is $\\frac{G(%s) - G(%s)}{%s}$ with $G(%s) = %s$, which tends to $%s$ at $0$ and to $%s$ at $\\infty$' % (
                L(x), L(k * x), L(x), L(x), L(G), L(g0), L(goo))),
            node('Frullani: $\\int_0^{\\infty} \\frac{G(%s) - G(k %s)}{%s}\\,d%s = (G(0) - G(\\infty)) \\ln k$, here with $k = %s$: the integral is $%s$' % (
                L(x), L(x), L(x), L(x), L(k), L(v)))], v


def frullani(f, x, lo, hi):
    """(c_1 e^(-a_1 x) + ...)/x^m, convergent: by parts down to Frullani's integral."""
    if (lo, hi) != (0, oo):
        return None
    for m in (1, 2, 3):
        g = sp.powsimp(sp.expand(f * x**m))
        g = sp.Add(*[sp.powsimp(t) for t in sp.Add.make_args(g)])
        if g.subs(x, 1).has(sp.zoo) or any(q.is_Pow and q.base == x for q in sp.preorder_traversal(g)):
            continue
        E = {}
        for t in sp.Add.make_args(g):
            c, e = t.as_independent(x, as_Add=False)
            a = sp.simplify(-sp.log(e) / x) if e == 1 else sp.simplify(-e.args[0] / x) if isinstance(e, sp.exp) else None
            if a is None or a.has(x) or not a.is_positive:
                E = {}
                break
            E[a] = E.get(a, 0) + c
        if len(E) < 2:
            continue
        if any(sp.expand(sum(c * a**j for a, c in E.items())) != 0 for j in range(m)):
            return None
        v = -sum(c * (-a)**(m - 1) * sp.log(a) for a, c in E.items()) / sp.factorial(m - 1)
        flat = sp.Add(*[c * sp.exp(-a * x) for a, c in E.items()])
        ns = [node('Multiply out: the integral is $%s$' % ig(flat / x**m, x, 0, oo))] if sp.simplify(flat - sp.numer(f)) != 0 or f.atoms(sp.Pow) else []
        if m > 1:
            h = sp.Add(*[c * (-a)**(m - 1) * sp.exp(-a * x) for a, c in E.items()]) / sp.factorial(m - 1)
            ns.append(node('Integrate by parts %s, differentiating the exponentials. The boundary terms vanish, because near $0$ the top is of order $x^{%d}$: what is left is $%s$' % (
                'once' if m == 2 else 'twice', m, ig(h / x, x, 0, oo))))
        ns.append(node('Frullani: when $\\sum c_i = 0$, $\\int_0^{\\infty} \\sum c_i e^{-a_i x} \\frac{dx}{x} = -\\sum c_i \\ln a_i$. So the integral is $%s$' % L(v)))
        return ns, v
    return None

"""Worked steps for definite integrals without an elementary antiderivative.

Routes: the Gamma and Beta integrals by substitution, series integrated term by term, residues (rational functions
on the real line, and rational functions of cos and sin over a period by z = e^{ix}), and the symmetry
x -> a + b - x. Each is shown only when its result is the checked answer.
"""
import random

import mpmath as mp
import sympy as sp

from .fns import to_sympy
from .worked import L, node, ptext
from .worked_series import close, zeta_even

oo = sp.oo


def ig(f, x, lo, hi):
    return '\\int_{%s}^{%s} %s\\,d%s' % (L(lo), L(hi), '\\left(%s\\right)' % L(f) if f.is_Add else L(f), L(x))


def even(f, x):
    try:
        return sp.simplify(f - f.subs(x, -x)) == 0
    except Exception:
        return False


def halves(f, x, lo, hi, route):
    """Run a route over (0, oo); over the whole line, use it for an even integrand and double."""
    if lo == 0 and hi == oo:
        return route(f, x)
    if lo == -oo and hi == oo and even(f, x):
        r = route(f, x)
        if r:
            return [node('The integrand is even, so the integral is twice the one over $(0, \\infty)$')] + r[0] + \
                   [node('Double it: $%s$' % L(sp.simplify(2 * r[1])))], sp.simplify(2 * r[1])
    return None


def zeta_value(s):
    return zeta_even(int(s)) if s.is_Integer and s > 0 and s % 2 == 0 else sp.zeta(s)


# --- Gamma: x^m e^{-a x^n}

def gamma_form(f, x):
    c, g = f.as_independent(x, as_Add=False)
    m, ex = sp.Integer(0), None
    for u in sp.Mul.make_args(g):
        if isinstance(u, sp.exp):
            if ex is not None:
                return None
            ex = u.args[0]
        elif u == x:
            m += 1
        elif u.is_Pow and u.base == x and not u.exp.has(x):
            m += u.exp
        else:
            return None
    if ex is None:
        return None
    A, N = sp.Wild('A', exclude=[x]), sp.Wild('N', exclude=[x])
    hit = sp.expand(-ex).match(A * x**N)
    if not hit or hit[N] == 0 or not hit[N].is_positive or hit[A].is_positive is False:
        return None
    return c, m, hit[A], hit[N]


def gamma_route(f, x):
    g = gamma_form(f, x)
    if not g:
        return None
    c, m, a, n = g
    z = sp.simplify((m + 1) / n)
    if not z.is_positive:
        return None
    G = sp.gamma(z)
    v = sp.simplify(c * G / (n * a**z))
    u = sp.Symbol('u', positive=True)
    if z == 1:                                               # e^(-u) alone needs no Gamma function
        return [node('Substitute $u = %s$: $%s = %s \\int_0^{\\infty} e^{-u}\\,du = %s$' % (L(a * x**n), ig(f, x, 0, oo), L(sp.simplify(c / (n * a**z))), L(v)))], v
    back = '%s = %s' % (L(x), L(sp.Symbol('u') / a)) if n == 1 else '%s = (u/%s)^{1/%s}' % (L(x), L(a), L(n))
    rows = [node('Substitute $u = %s$, so $%s$: $%s = \\frac{%s}{%s} \\int_0^{\\infty} u^{%s - 1} e^{-u}\\,du$' % (
        L(a * x**n), back, ig(f, x, 0, oo), L(c), L(n * a**z), L(z)))]
    rows.append(node('That integral is $\\Gamma(%s) = %s$, from $\\Gamma(z) = \\int_0^{\\infty} u^{z-1} e^{-u}\\,du$, so the integral is $%s$' % (
        L(z), L(sp.simplify(G)), L(v)), cite=('int(u^(%s - 1)*exp(-u), u, 0, oo)' % ptext(z), sp.simplify(G))))
    return rows, v


# --- Beta: x^m / (1 + x^n) on (0, oo), x^m (1 - x^n)^p on (0, 1)

def beta_route(f, x):
    c, g = f.as_independent(x, as_Add=False)
    num, den = sp.fraction(sp.together(g))
    m = sp.Integer(0) if num == 1 else (sp.Integer(1) if num == x else num.exp if num.is_Pow and num.base == x else None)
    if m is None or not den.is_Add:
        return None
    N = sp.Wild('N', exclude=[x])
    hit = den.match(1 + x**N)
    if not hit or not hit[N].is_Integer or hit[N] < 2:
        return None
    n, s = hit[N], m + 1
    if not (0 < s < n):
        return None
    v = sp.simplify(c * sp.pi / (n * sp.sin(sp.pi * s / n)))
    q = sp.Rational(s, n)
    return [node('Substitute $t = %s^{%s}$: $%s = \\frac{%s}{%s} \\int_0^{\\infty} \\frac{t^{%s - 1}}{1 + t}\\,dt$' % (L(x), L(n), ig(f, x, 0, oo), L(c), L(n), L(q))),
            node('That is the Beta integral $B(%s, 1 - %s) = \\Gamma(%s)\\,\\Gamma(1 - %s) = \\frac{\\pi}{\\sin(%s\\pi)}$ (the reflection formula)' % (L(q), L(q), L(q), L(q), L(q)),
                 cite=('int(t^(%s - 1)/(1 + t), t, 0, oo)' % ptext(q), sp.pi / sp.sin(q * sp.pi))),
            node('So the integral is $%s$' % L(v))], v


def beta01(f, x):
    c, g = f.as_independent(x, as_Add=False)
    m, base, p = sp.Integer(0), None, None
    for u in sp.Mul.make_args(g):
        if u == x:
            m += 1
        elif u.is_Pow and u.base == x:
            m += u.exp
        elif u.is_Pow and u.base.is_Add and not u.exp.has(x):
            base, p = u.base, u.exp
        else:
            return None
    if base is None:
        return None
    N = sp.Wild('N', exclude=[x])
    hit = base.match(1 - x**N)
    if not hit or not hit[N].is_positive:
        return None
    n = hit[N]
    A, B = sp.simplify((m + 1) / n), p + 1
    if not (A.is_positive and B.is_positive):
        return None
    v = sp.simplify(c * sp.gamma(A) * sp.gamma(B) / (n * sp.gamma(A + B)))
    return [node('Substitute $t = %s^{%s}$: $%s = \\frac{%s}{%s} \\int_0^1 t^{%s - 1} (1 - t)^{%s - 1}\\,dt$' % (L(x), L(n), ig(f, x, 0, 1), L(c), L(n), L(A), L(B))),
            node('That is the Beta integral $B(%s, %s) = \\frac{\\Gamma(%s)\\,\\Gamma(%s)}{\\Gamma(%s)}$, so the integral is $%s$' % (
                L(A), L(B), L(A), L(B), L(A + B), L(v)),
                 cite=('int(t^(%s - 1)*(1 - t)^(%s - 1), t, 0, 1)' % (ptext(A), ptext(B)), sp.gamma(A) * sp.gamma(B) / sp.gamma(A + B)))], v


# --- series term by term

def bose(f, x):
    """x^m / (e^{bx} - 1) and x^m / (e^{bx} + 1) on (0, oo)."""
    c, g = f.as_independent(x, as_Add=False)
    num, den = sp.fraction(sp.together(g))
    m = sp.Integer(0) if num == 1 else (sp.Integer(1) if num == x else num.exp if num.is_Pow and num.base == x else None)
    if m is None:
        return None
    B, S = sp.Wild('B', exclude=[x]), sp.Wild('S', exclude=[x])
    hit = den.match(sp.exp(B * x) + S)
    if not hit or hit[S] not in (1, -1) or hit[B].is_positive is False or m.is_positive is False:
        return None
    b, s = hit[B], hit[S]
    G, Z = sp.gamma(m + 1), zeta_value(m + 1)
    n = next(sp.Symbol(ch) for ch in 'kjnmr' if ch not in {str(u) for u in f.free_symbols})
    kb = L(n * b * x)
    if s == -1:
        v = sp.simplify(c * G * Z / b**(m + 1))
        rows = [node('Expand $\\frac{1}{e^{%s} - 1} = \\sum_{%s \\ge 1} e^{-%s}$ and integrate term by term' % (L(b * x), L(n), kb)),
                node('Each term gives $\\int_0^{\\infty} %s e^{-%s}\\,d%s = \\frac{\\Gamma(%s)}{%s}$' % (L(x**m), kb, L(x), L(m + 1), L((n * b)**(m + 1)))),
                node('Adding up, $\\sum_{%s} %s^{-%s} = \\zeta(%s)%s$, so the integral is $%s$' % (L(n), L(n), L(m + 1), L(m + 1), '' if Z == sp.zeta(m + 1) else ' = ' + L(Z), L(v)),
                     cite=('sum(1/k^(%s), k, 1, oo)' % ptext(m + 1), Z))]
    else:
        eta = (1 - 2**(-m)) * Z
        v = sp.simplify(c * G * eta / b**(m + 1))
        rows = [node('Expand $\\frac{1}{e^{%s} + 1} = \\sum_{%s \\ge 1} (-1)^{%s+1} e^{-%s}$ and integrate term by term' % (L(b * x), L(n), L(n), kb)),
                node('Each term gives $\\int_0^{\\infty} %s e^{-%s}\\,d%s = \\frac{\\Gamma(%s)}{%s}$' % (L(x**m), kb, L(x), L(m + 1), L((n * b)**(m + 1)))),
                node('Adding up with alternating signs, $\\sum_{%s} (-1)^{%s+1} %s^{-%s} = (1 - 2^{1-%s})\\,\\zeta(%s) = %s$, so the integral is $%s$' % (
                    L(n), L(n), L(n), L(m + 1), L(m + 1), L(m + 1), L(sp.simplify(eta)), L(v)), cite=('sum((-1)^(k+1)/k^(%s), k, 1, oo)' % ptext(m + 1), eta))]
    return rows, v


def log_series(f, x, lo, hi):
    """ln(1 + x)/x, ln(1 - x)/x and arctan(x)/x on (0, 1)."""
    if (lo, hi) != (0, 1):
        return None
    c, g = f.as_independent(x, as_Add=False)
    for sgn, val, name in ((1, sp.pi**2 / 12, '\\eta(2) = \\frac{\\pi^2}{12}'), (-1, -sp.pi**2 / 6, '-\\zeta(2) = -\\frac{\\pi^2}{6}')):
        if sp.simplify(g - sp.log(1 + sgn * x) / x) == 0:
            series = '\\sum_{k \\ge 1} \\frac{(-1)^{k+1} x^{k-1}}{k}' if sgn == 1 else '-\\sum_{k \\ge 1} \\frac{x^{k-1}}{k}'
            total = '\\sum_{k \\ge 1} \\frac{(-1)^{k+1}}{k^2}' if sgn == 1 else '-\\sum_{k \\ge 1} \\frac{1}{k^2}'
            v = c * val
            return [node('Expand: $%s = %s$' % (L(g), series.replace('x', L(x)))),
                    node('Integrate term by term over $(0, 1)$: each $x^{k-1}$ gives $\\frac{1}{k}$, so the integral is $%s = %s$' % (total, name)),
                    node('So the integral is $%s$' % L(v))], v
    if sp.simplify(g - sp.atan(x) / x) == 0:
        v = c * sp.Catalan
        return [node('Expand: $%s = \\sum_{k \\ge 0} \\frac{(-1)^k %s^{2k}}{2k + 1}$' % (L(g), L(x))),
                node('Integrate term by term over $(0, 1)$: each $%s^{2k}$ gives $\\frac{1}{2k + 1}$, so the integral is $\\sum_{k \\ge 0} \\frac{(-1)^k}{(2k + 1)^2} = G$, Catalan\'s constant' % L(x)),
                node('So the integral is $%s$' % L(v))], v
    return None


def gamma_log(f, x):
    """x^m e^{-ax} (ln x)^j on (0, oo): differentiate Gamma(s) = int x^{s-1} e^{-x} dx j times."""
    c, g = f.as_independent(x, as_Add=False)
    m, a, j = sp.Integer(0), None, 0
    for u in sp.Mul.make_args(g):
        if u == x:
            m += 1
        elif u.is_Pow and u.base == x and u.exp.is_number:
            m += u.exp
        elif isinstance(u, sp.exp) and (-u.args[0] / x).is_positive and not (-u.args[0] / x).has(x):
            a = -u.args[0] / x
        elif isinstance(u, sp.log) and u.args[0] == x:
            j += 1
        elif u.is_Pow and isinstance(u.base, sp.log) and u.base.args[0] == x and u.exp.is_Integer and u.exp > 0:
            j += int(u.exp)
        else:
            return None
    if a != 1 or j == 0 or not (m + 1).is_positive:
        return None
    S = sp.Symbol('s')
    v = sp.simplify(sp.expand_func(c * sp.diff(sp.gamma(S), S, j).subs(S, m + 1)))
    v = sp.simplify(sp.expand(sp.expand_func(v.rewrite(sp.polygamma))))
    return [node('Differentiate $\\Gamma(s) = \\int_0^{\\infty} x^{s-1} e^{-x}\\,dx$ %s with respect to $s$: each derivative brings down a factor $\\ln x$, so $\\int_0^{\\infty} x^{s-1} e^{-x} (\\ln x)^{%d}\\,dx = \\Gamma^{(%d)}(s)$' % (
        {1: 'once', 2: 'twice'}.get(j, '%d times' % j), j, j)),
            node('Put $s = %s$, using $\\Gamma\'(1) = -\\gamma$ and $\\Gamma\'\'(1) = \\gamma^2 + \\frac{\\pi^2}{6}$: $%s$' % (L(m + 1), L(v)))], v


def gauss_cos(f, x):
    """e^{-a x^2} cos(c x) over (0, oo) or the whole line: complete the square."""
    c0, g = f.as_independent(x, as_Add=False)
    ex = [u for u in sp.Mul.make_args(g) if isinstance(u, sp.exp)]
    tr = [u for u in sp.Mul.make_args(g) if isinstance(u, sp.cos)]
    if len(ex) != 1 or len(tr) != 1 or sp.Mul(ex[0], tr[0]) != g:
        return None
    a = sp.simplify(-ex[0].args[0] / x**2)
    c = sp.simplify(tr[0].args[0] / x)
    if a.has(x) or c.has(x) or a.is_positive is False:
        return None
    v = sp.simplify(c0 * sp.sqrt(sp.pi / a) * sp.exp(-c**2 / (4 * a)) / 2)
    sh = sp.simplify(sp.I * c / (2 * a))
    return [node('Write $\\cos(%s) = \\operatorname{Re} e^{%s}$ and complete the square: $%s + %s = %s - %s$' % (
        L(c * x), L(sp.I * c * x), L(-a * x**2), L(sp.I * c * x), L(-a * sp.Pow(x - sh, 2, evaluate=False)), L(sp.simplify(c**2 / (4 * a))))),
            node('Shifting the path back to the real line does not change the Gaussian integral, $\\int_{-\\infty}^{\\infty} %s\\,du = %s$, so over the whole line the integral is $%s$; over $(0, \\infty)$ it is half that, $%s$' % (
                L(sp.exp(-a * sp.Symbol('u')**2)), L(sp.sqrt(sp.pi / a)), L(sp.simplify(2 * v)), L(v)), cite=('int(exp(-u^2), u, -oo, oo)', sp.sqrt(sp.pi)))], v


def sinh_series(f, x):
    """x^m / sinh(bx) on (0, oo): 1/sinh = 2 sum e^{-(2k+1)bx}."""
    c, g = f.as_independent(x, as_Add=False)
    num, den = sp.fraction(g)
    m = sp.Integer(1) if num == x else num.exp if num.is_Pow and num.base == x else None
    if m is None or not isinstance(den, sp.sinh):
        return None
    b = sp.simplify(den.args[0] / x)
    if b.has(x) or not m.is_positive:
        return None
    lam = (1 - 2**(-(m + 1))) * zeta_value(m + 1)
    v = sp.simplify(c * 2 * sp.gamma(m + 1) * lam / b**(m + 1))
    return [node('Expand $\\frac{1}{\\sinh %s} = 2 \\sum_{k \\ge 0} e^{-(2k+1) %s}$ and integrate term by term: each gives $\\frac{2\\,\\Gamma(%s)}{%s}$' % (
        L(b * x), L(b * x), L(m + 1), L(((2 * sp.Symbol('k') + 1) * b)**(m + 1)))),
            node('Adding up, $\\sum_{k \\ge 0} \\frac{1}{(2k+1)^{%s}} = \\left(1 - 2^{-%s}\\right)\\zeta(%s) = %s$, so the integral is $%s$' % (
                L(m + 1), L(m + 1), L(m + 1), L(sp.simplify(lam)), L(v)), cite=('sum(1/(2*k+1)^(%s), k, 0, oo)' % ptext(m + 1), lam))], v


def sinh2_series(f, x):
    """x^m / sinh^2(bx) on (0, oo), m > 1: 1/sinh^2 u = 4 sum_{k>=1} k e^{-2ku}."""
    c, g = f.as_independent(x, as_Add=False)
    num, den = sp.fraction(g)
    m = sp.Integer(1) if num == x else num.exp if num.is_Pow and num.base == x else None
    if m is None or not (den.is_Pow and den.exp == 2 and isinstance(den.base, sp.sinh)):
        return None
    b = sp.simplify(den.base.args[0] / x)
    if b.has(x) or not (m - 1).is_positive or b.is_positive is False:
        return None
    v = sp.simplify(c * 4 * sp.gamma(m + 1) * zeta_value(m) / (2 * b)**(m + 1))
    k = sp.Symbol('k')
    return [node('Expand $\\frac{1}{\\sinh^2 %s} = 4 \\sum_{k \\ge 1} k\\, e^{-2k %s}$ and integrate term by term: each gives $\\frac{4k\\,\\Gamma(%s)}{%s}$' % (
        L(b * x), L(b * x), L(m + 1), L((2 * k * b)**(m + 1)))),
            node('Adding up, $\\sum_{k \\ge 1} \\frac{k}{k^{%s}} = \\zeta(%s)%s$, so the integral is $%s$' % (
                L(m + 1), L(m), '' if zeta_value(m) == sp.zeta(m) else ' = ' + L(zeta_value(m)), L(v)), cite=('sum(1/k^(%s), k, 1, oo)' % ptext(m), zeta_value(m)))], v


def cosh_cos(f, x):
    """cos(bx)/cosh(beta x) on (0, oo): 1/cosh u = 2 sum (-1)^n e^{-(2n+1)u}, each term transformed, and the sum is
    the partial fractions of 1/cosh: pi/(2 beta cosh(pi b/(2 beta)))."""
    c, g = f.as_independent(x, as_Add=False)
    num, den = sp.fraction(g)
    if not (isinstance(num, sp.cos) and isinstance(den, sp.cosh)):
        return None
    b, be = sp.simplify(num.args[0] / x), sp.simplify(den.args[0] / x)
    if b.has(x) or be.has(x) or be.is_positive is False:
        return None
    v = sp.simplify(c * sp.pi / (2 * be * sp.cosh(sp.pi * b / (2 * be))))
    n, u = sp.Symbol('n'), be * x
    return [node('Expand $\\frac{1}{\\cosh %s} = 2 \\sum_{n \\ge 0} (-1)^n e^{-(2n+1) %s}$ and integrate term by term: '
                 '$\\int_0^{\\infty} e^{-(2n+1) %s} \\cos %s\\,d%s = %s$' % (
                     L(u), L(u), L(u), L(b * x), L(x), L((2 * n + 1) * be / (((2 * n + 1) * be)**2 + b**2)))),
            node('The sum is the expansion of $\\frac{1}{\\cosh}$ in partial fractions, $\\frac{\\pi}{4 \\cosh(\\pi y / 2)} = \\sum_{n \\ge 0} '
                 '\\frac{(-1)^n (2n+1)}{(2n+1)^2 + y^2}$, with $y = %s$: the integral is $%s$' % (L(b / be), L(v)))], v


# --- residues

def upper_poles(den, z, p):
    """Roots of den in the upper half plane (decided with the problem's conditions where letters appear)."""
    rs = sp.roots(sp.Poly(den, z))
    if not rs or sum(rs.values()) != sp.degree(den, z):
        return None
    up = []
    for r, k in rs.items():
        im = sp.im(r)
        if im.is_positive:
            up.append((r, k))
        elif im.is_nonpositive:
            if im.is_zero:
                return None                                  # a pole on the line
        else:
            v = sample(im, p)
            if v is None:
                return None
            if v > 0:
                up.append((r, k))
    return up


def sample(e, p):
    from .sample import values
    syms = sorted(e.free_symbols, key=str)
    if not syms:
        return complex(sp.N(e)).real
    rng = random.Random(5)
    signs = set()
    for _ in range(4):
        at = values(syms, p.conditions + p.assumed, rng, whole=set())
        if not at:
            continue
        signs.add(complex(sp.N(e.subs(at))).real > 0)
    return None if len(signs) != 1 else (1 if signs.pop() else -1)


def inside_poles(den, z, p):
    rs = sp.roots(sp.Poly(den, z))
    if not rs or sum(rs.values()) != sp.degree(den, z):
        return None
    out = []
    for r, k in rs.items():
        s = sample(1 - sp.Abs(r), p) if r.free_symbols else (1 if abs(complex(sp.N(r))) < 1 else -1 if abs(complex(sp.N(r))) > 1 else None)
        if s is None:
            return None
        if s > 0:
            out.append((r, k))
    return out


def residue_at(g, z, r, k):
    """The residue of g at the pole r of order k: drop the factor (z - r)^k from the denominator and differentiate."""
    num, den = sp.fraction(sp.together(g))
    P = sp.Poly(sp.expand(den), z)
    others = sp.Mul(*[(z - q)**j for q, j in sp.roots(P).items() if sp.simplify(q - r) != 0])
    h = num / (P.LC() * others)
    return sp.simplify(sp.diff(h, z, k - 1).subs(z, r) / sp.factorial(k - 1))


def rational_line(f, x, lo, hi, p):
    """Rational R(x), possibly times cos(bx) or sin(bx), over the whole line (or half of it when even)."""
    if lo == 0 and hi == oo and even(f, x):
        r = rational_line(f, x, -oo, oo, p)
        if not r:
            return None
        v = sp.simplify(r[1] / 2)
        return [node('The integrand is even, so the integral is half the one over the whole line')] + r[0] + [node('Halve it: $%s$' % L(v))], v
    if (lo, hi) != (-oo, oo):
        return None
    c, g = f.as_independent(x, as_Add=False)
    trig = [u for u in sp.Mul.make_args(g) if isinstance(u, (sp.cos, sp.sin))]
    b, kind = 0, None
    if trig:
        if len(trig) > 1:
            return None
        arg = trig[0].args[0]
        b = sp.simplify(arg / x)
        if b.has(x) or b.is_positive is False:
            return None
        kind = type(trig[0])
        g = sp.simplify(g / trig[0])
    if not g.is_rational_function(x):
        return None
    num, den = sp.fraction(sp.together(g))
    if sp.degree(den, x) < sp.degree(num, x) + (1 if trig else 2):
        return None
    z = sp.Symbol('z')
    up = upper_poles(den.subs(x, z), z, p)
    if up is None or not up:
        return None
    G = g.subs(x, z) * (sp.exp(sp.I * b * z) if trig else 1)
    res = [(r, residue_at(G, z, r, k)) for r, k in up]
    total = sp.simplify(2 * sp.pi * sp.I * sum(v for _, v in res))
    if kind is sp.cos:
        v = sp.simplify(c * sp.re(sp.expand_complex(total)) if not total.free_symbols else c * total)
        v = sp.simplify(c * sp.simplify((total + total.conjugate()) / 2)) if v.has(sp.re) else v
    elif kind is sp.sin:
        v = sp.simplify(c * sp.simplify((total - total.conjugate()) / (2 * sp.I)))
    else:
        v = sp.simplify(c * total)
    what = 'R(z)' if not trig else 'R(z)\\,e^{%s}' % L(sp.I * b * z)
    rows = [node('Close the path with a large half circle in the upper half plane; %s' % (
        'the integral over the arc tends to $0$ because the degree of the denominator is at least two more than that of the numerator' if not trig
        else 'use $%s$, whose integral over the arc tends to $0$ (Jordan\'s lemma), and take the %s part at the end' % (what, 'real' if kind is sp.cos else 'imaginary'))),
            node('The poles inside are %s' % ', '.join('$z = %s$%s' % (L(r), '' if k == 1 else ' (of order %d)' % k) for r, k in up)),
            node('Residues: %s' % ', '.join('$%s$ at $%s$' % (L(v), L(r)) for r, v in res)),
            node('So $2\\pi i$ times the sum of the residues is $%s$, and the integral is %s$%s$' % (
                L(total), 'its real part, ' if kind is sp.cos else 'its imaginary part, ' if kind is sp.sin else '', L(v)))]
    return rows, v


def unit_circle(f, x, lo, hi, p):
    """A rational function of cos x and sin x over a full period, by z = e^{ix}."""
    if not (lo == 0 and hi in (2 * sp.pi, sp.pi)):
        return None
    if hi == sp.pi:
        if sp.simplify(f.subs(x, 2 * sp.pi - x) - f) != 0:
            return None
        r = unit_circle(f, x, 0, 2 * sp.pi, p)
        if not r:
            return None
        v = sp.simplify(r[1] / 2)
        return [node('The integrand takes the same values on $(\\pi, 2\\pi)$ as on $(0, \\pi)$ (put $%s \\to 2\\pi - %s$), so the integral is half the one over $(0, 2\\pi)$' % (L(x), L(x)))] + r[0] + \
               [node('Halve it: $%s$' % L(v))], v
    if any(isinstance(u, sp.Function) and not isinstance(u, (sp.cos, sp.sin)) for u in sp.preorder_traversal(f)):
        return None
    if any(isinstance(u, (sp.cos, sp.sin)) and u.args[0] != x for u in sp.preorder_traversal(f)):
        return None
    z = sp.Symbol('z')
    g = sp.together(f.subs({sp.cos(x): (z + 1 / z) / 2, sp.sin(x): (z - 1 / z) / (2 * sp.I)}) / (sp.I * z))
    if g.has(x) or not g.is_rational_function(z):
        return None
    num, den = sp.fraction(sp.factor(g))
    ins = inside_poles(sp.expand(den), z, p)
    if ins is None or not ins:
        return None
    res = [(r, residue_at(g, z, r, k)) for r, k in ins]
    v = sp.simplify(2 * sp.pi * sp.I * sum(w for _, w in res))
    return [node('Put $z = e^{i%s}$: then $\\cos %s = \\frac{z + z^{-1}}{2}$, $\\sin %s = \\frac{z - z^{-1}}{2i}$, $d%s = \\frac{dz}{iz}$, and the integral becomes one around the unit circle of $%s$' % (
        L(x), L(x), L(x), L(x), L(sp.factor(g)))),
            node('The poles inside the circle are %s' % ', '.join('$z = %s$%s' % (L(r), '' if k == 1 else ' (of order %d)' % k) for r, k in ins)),
            node('Residues: %s' % ', '.join('$%s$' % L(w) for _, w in res)),
            node('By the residue theorem the integral is $2\\pi i$ times their sum: $%s$' % L(v))], v


def unit_circle_cases(f, x, lo, hi, p):
    """unit_circle, also when a pole is inside the circle for some values of the letters and outside for others:
    (value, conditions) for each side."""
    from types import SimpleNamespace
    r = unit_circle(f, x, lo, hi, p)
    if r:
        yield r[1], []
        return
    if not (lo == 0 and hi in (2 * sp.pi, sp.pi)) or not f.has(sp.cos, sp.sin):
        return
    z = sp.Symbol('z')
    g = sp.together(f.subs({sp.cos(x): (z + 1 / z) / 2, sp.sin(x): (z - 1 / z) / (2 * sp.I)}) / (sp.I * z))
    if g.has(x) or not g.is_rational_function(z):
        return
    den = sp.expand(sp.fraction(sp.factor(g))[1])
    open_ = [q for q in sp.roots(sp.Poly(den, z)) if q.free_symbols and sample(1 - sp.Abs(q), p) is None]
    if not open_:
        return
    for c in (sp.Abs(open_[0]) < 1, sp.Abs(open_[0]) > 1):
        c = sp.simplify(c)
        if c in (sp.true, sp.false):
            continue
        q = SimpleNamespace(conditions=list(p.conditions) + [c], assumed=list(p.assumed))
        r = unit_circle(f, x, lo, hi, q)
        if r:
            yield r[1], [c]


# --- symmetry

def log_sine(f, x, lo, hi):
    """ln(sin x) or ln(cos x) over (0, pi/2): the double angle gives the integral back."""
    c, g = f.as_independent(x, as_Add=False)
    if (lo, hi) != (0, sp.pi / 2) or g not in (sp.log(sp.sin(x)), sp.log(sp.cos(x))):
        return None
    v = -sp.pi * sp.log(2) / 2
    other = '\\cos' if g.has(sp.sin) else '\\sin'
    return [node('Call the integral $I = %s$. Putting $x \\to \\frac{\\pi}{2} - x$ shows that $\\int_0^{\\pi/2} \\ln(%s x)\\,dx = I$ too' % (ig(g, x, lo, hi), other)),
            node('Add the two: $2I = \\int_0^{\\pi/2} \\ln(\\sin x \\cos x)\\,dx = \\int_0^{\\pi/2} \\ln(\\sin 2x)\\,dx - \\frac{\\pi}{2} \\ln 2$'),
            node('With $u = 2x$, $\\int_0^{\\pi/2} \\ln(\\sin 2x)\\,dx = \\frac{1}{2} \\int_0^{\\pi} \\ln(\\sin u)\\,du = I$, since $\\sin$ is symmetric about $\\frac{\\pi}{2}$'),
            node('So $2I = I - \\frac{\\pi}{2} \\ln 2$, which gives $I = %s$' % L(v))], c * v


def tan_square(f, x, lo, hi):
    """c / (A cos^2 x + B sin^2 x) over (0, pi/2): t = tan x."""
    if (lo, hi) != (0, sp.pi / 2):
        return None
    C, S = sp.Symbol('C'), sp.Symbol('S')
    num, den = sp.fraction(sp.together(f))
    q = sp.expand(den).subs(sp.cos(x)**2, C).subs(sp.sin(x)**2, S)
    if num.has(x) or q.has(x):
        return None
    P = sp.Poly(q, C, S)
    k, A, B = P.coeff_monomial(1), P.coeff_monomial(C), P.coeff_monomial(S)
    if P.total_degree() > 1 or not ((A + k).is_positive and (B + k).is_positive):
        return None
    A, B, t = A + k, B + k, sp.Symbol('t')
    r = sp.sqrt(A * B)
    v = sp.simplify(num * sp.pi / (2 * r))
    return [node('Divide top and bottom by $\\cos^2 x$ and put $t = \\tan x$, so $dt = \\frac{dx}{\\cos^2 x}$: the integral becomes $%s$' % ig(num / (A + B * t**2), t, 0, oo)),
            node('An antiderivative is $%s$, which runs from $0$ to $%s$' % (L(num / r * sp.atan(sp.sqrt(B / A) * t)), L(v)))], v


def gauss_moment(f, x):
    """x^2 e^{-a x^2} cos(c x): minus the derivative of the Gaussian integral with respect to a."""
    c0, g = f.as_independent(x, as_Add=False)
    r = gauss_cos(sp.cancel(g / x**2), x)
    if not r:
        return None
    ex = next(u for u in sp.Mul.make_args(g) if isinstance(u, sp.exp))
    a0, tr = sp.simplify(-ex.args[0] / x**2), next(u for u in sp.Mul.make_args(g) if isinstance(u, sp.cos))
    c = sp.simplify(tr.args[0] / x)
    a = sp.Symbol('a', positive=True)
    J = sp.sqrt(sp.pi / a) * sp.exp(-c**2 / (4 * a)) / 2
    v = sp.simplify(-sp.diff(J, a).subs(a, a0))
    return [node('Start without $%s$: $J(a) = %s = %s$' % (L(x**2), ig(sp.exp(-a * x**2) * tr, x, 0, oo), L(J)), gauss_cos(sp.exp(-a * x**2) * tr, x)[0]),
            node('Differentiating under the integral with respect to $a$ brings down $-%s$, so the integral with $%s$ is $-J\'(a) = %s$' % (
                L(x**2), L(x**2), L(sp.simplify(-sp.diff(J, a)))))] + ([node('Here $a = %s$: $%s$' % (L(a0), L(v)))] if a0 != a else []) + \
        ([node('Multiply by the constant $%s$' % L(c0))] if c0 != 1 else []), c0 * v


def by_tan(e, x):
    """Write cot as 1/tan and simplify with tan x as a positive letter (it is positive inside (0, pi/2))."""
    T = sp.Symbol('T', positive=True)
    t = sp.simplify(sp.together(e.subs(sp.cot(x), 1 / sp.tan(x)).subs(sp.tan(x), T)))
    return t.subs(T, sp.tan(x))


def king(f, x, lo, hi):
    if lo in (-oo, oo) or hi in (-oo, oo):
        return None
    g = f.subs(x, lo + hi - x)
    s = None
    for tidy in (lambda e: sp.simplify(sp.trigsimp(e)), lambda e: sp.simplify(sp.together(e.rewrite(sp.sin).rewrite(sp.cos))),
                 lambda e: sp.simplify(sp.powsimp(sp.together(e.subs({sp.tan(x): sp.sin(x) / sp.cos(x), sp.cot(x): sp.cos(x) / sp.sin(x)})), force=True)),
                 lambda e: by_tan(e, x), lambda e: sp.simplify(sp.together(sp.logcombine(sp.expand_trig(e), force=True)))):      # ln(1 + tan) + ln(1 + tan(pi/4 - t)) = ln 2
        try:
            t = tidy(f + g)
        except Exception:
            continue
        if not t.has(x):
            s = t
            break
        if s is None or sp.count_ops(t) < sp.count_ops(s):
            s = t
    if s is None:
        return None
    if s.has(x):
        if s.has(x) and sp.count_ops(s) > sp.count_ops(f) + 4:
            return None
        try:
            whole = sp.simplify(sp.integrate(s, (x, lo, hi)))
        except Exception:
            return None
        if whole.has(sp.Integral) or not whole.is_finite:
            return None
        v = sp.simplify(whole / 2)
        return [node('Put $%s \\to %s$: the integral is unchanged, and the integrand becomes $%s$' % (L(x), L(lo + hi - x), L(g))),
                node('Adding the two forms, $2I = %s = %s$' % (ig(s, x, lo, hi), L(whole))),
                node('So $I = %s$' % L(v))], v
    v = sp.simplify(s * (hi - lo) / 2)
    return [node('Put $%s \\to %s$: the integral is unchanged, and the integrand becomes $%s$' % (L(x), L(lo + hi - x), L(g))),
            node('Adding the two forms, $2I = %s$, since the two integrands add up to $%s$' % (ig(s, x, lo, hi), L(s))),
            node('So $I = %s$' % L(v))], v


def tan_king(f, x, lo, hi):
    """h(x)/(1 + x^2) on a finite range: x = tan t turns it into the integral of h(tan t) dt, which the symmetry
    t -> a + b - t may then give."""
    if lo.has(oo, -oo) or hi.has(oo, -oo):
        return None
    den = sp.fraction(sp.together(f))[1]
    if not den.is_polynomial(x) or sp.degree(den, x) < 2 or sp.rem(den, 1 + x**2, x) != 0:
        return None
    h = sp.cancel(f * (1 + x**2))
    t = sp.Symbol('t', real=True)
    g, a, b = h.subs(x, sp.tan(t)), sp.atan(lo), sp.atan(hi)
    r = king(g, t, a, b)
    if not r:
        return None
    return [node('Put $%s = \\tan t$: $\\frac{d%s}{1 + %s^2} = dt$, so the integral is $%s$' % (L(x), L(x), L(x), ig(g, t, a, b)))] + r[0], r[1]


def definite_routes(p, closed_first=False):
    """The routes for a definite integral, each a function giving (nodes, value) or None, quick ones first."""
    d = p.data
    f, x, lo, hi = to_sympy(d['f']), d['x'], d['a'], d['b']
    routes = [lambda: log_sine(f, x, lo, hi), lambda: tan_square(f, x, lo, hi), lambda: halves(f, x, lo, hi, gamma_route), lambda: halves(f, x, lo, hi, beta_route), lambda: halves(f, x, lo, hi, bose),
              lambda: gamma_log(f, x) if (lo, hi) == (0, oo) else None, lambda: halves(f, x, lo, hi, gauss_cos), lambda: halves(f, x, lo, hi, gauss_moment), lambda: halves(f, x, lo, hi, sinh_series), lambda: halves(f, x, lo, hi, sinh2_series), lambda: halves(f, x, lo, hi, cosh_cos),
              lambda: beta01(f, x) if (lo, hi) == (0, 1) else None, lambda: log_series(f, x, lo, hi),
              lambda: rational_line(f, x, lo, hi, p), lambda: unit_circle(f, x, lo, hi, p),
              lambda: inversion(f, x, lo, hi), lambda: feynman_damped(f, x, lo, hi), lambda: schlomilch(f, x, lo, hi), lambda: mean_value(f, x, lo, hi),
              lambda: x_cot(f, x, lo, hi), lambda: log_power_series(f, x, lo, hi), lambda: halves(f, x, lo, hi, lambda f, x: sinc_power(f, x, 0, oo)),
              lambda: bessel_series(f, x, lo, hi), lambda: king(f, x, lo, hi), lambda: tan_king(f, x, lo, hi)]      # king can be slow: last
    from .closed import FOLDS, STEPS, beta_logs, by_pieces, letter_values
    if f.has(*FOLDS, *STEPS):
        routes.insert(0, lambda: by_pieces(f, x, lo, hi, letter_values(p, 24)))
    from .worked_more import frullani, frullani_general, log_quadratic
    routes[3:3] = [lambda: log_quadratic(f, x, lo, hi), lambda: frullani(f, x, lo, hi), lambda: frullani_general(f, x, lo, hi)]                # quick, so before the slow ones
    routes += [lambda: halves(f, x, lo, hi, damped), lambda: halves(f, x, lo, hi, beta_sym)]
    (routes.insert if closed_first else lambda _, h: routes.append(h))(0, lambda: beta_logs(f, x, lo, hi))
    return routes


def route_values(p):
    """Values of a definite integral or a transform by the routes of the worked steps, for the solver's own engine to
    propose: each is checked like any other answer."""
    if p.type == 'integral':
        seen = []
        d = p.data
        try:
            for v, cs in unit_circle_cases(to_sympy(d['f']), d['x'], d['a'], d['b'], p):      # with a case for each side of a pole
                seen.append(v)
                yield v, cs
        except Exception:
            pass
        for h in definite_routes(p, True):            # in order: the slow ones come last, within the engine's time
            try:
                r = h()
            except Exception:
                r = None
            if r and r[1] not in seen and not r[1].has(sp.Integral, sp.nan, sp.zoo):
                seen.append(r[1])
                yield r[1], []
        return
    if p.type != 'transform':
        return
    d = p.data
    kind, x, s = d.get('kind'), d['x'], d.get('s')
    f0, full = to_sympy(d['f0']), to_sympy(d['f'])
    if kind == 'mellin':
        r = on_half_line(sp.expand_power_base(x**(s - 1) * f0, force=True), x)
        c = sp.Integer(1)
    elif kind in ('fouriercos', 'fouriersin'):
        fn = sp.cos if kind == 'fouriercos' else sp.sin
        c = sp.simplify(full / (f0 * fn(s * x)))
        r = None if c.has(x) else on_half_line(f0 * fn(s * x), x)
    elif kind == 'fourier':                                # an even f: twice the cosine part, first for k > 0
        c = sp.simplify(full / (f0 * sp.exp(sp.I * s * x)))
        if c.has(x) or not even(f0, x):
            return
        K = s if s.is_positive else sp.Symbol(s.name, positive=True)
        h0 = f0.replace(lambda t: isinstance(t, sp.Abs) and t.args[0] == x, lambda t: x)
        r = on_half_line(h0 * sp.cos(K * x), x)
        if r and not r[1].has(sp.Integral, sp.nan, sp.zoo):
            w = 2 * c * r[1]
            plain = sp.simplify(w.subs(K, s))                # no |k| needed when the value is even in k, as cosh(pi k/2)
            yield (plain if sp.simplify(plain - plain.subs(s, -s)) == 0 else sp.simplify(w.subs(K, sp.Abs(s)))), []
        return
    else:
        return
    if r and not r[1].has(sp.Integral, sp.nan, sp.zoo):
        yield sp.simplify(c * r[1]), []


def definite_steps(p, a):
    d = p.data
    f, x, lo, hi = to_sympy(d['f']), d['x'], d['a'], d['b']
    routes = definite_routes(p, a.engine == 'closed')
    for h in routes:
        try:
            r = h()
        except Exception:
            r = None
        if r and close(r[1], a.value, p):
            last = r[1] if sp.count_ops(r[1]) < sp.count_ops(a.value) else a.value
            return r[0] + [node('So $%s = %s$' % (ig(f, x, lo, hi), L(last)))]
    return None


# --- Fourier, Fourier cosine and sine, and Mellin transforms

def split_trig(g, x):
    """g = h(x) * cos(kx) or h(x) * sin(kx): (h, k, cos or sin), else None."""
    tr = [u for u in sp.Mul.make_args(g) if isinstance(u, (sp.cos, sp.sin)) and u.args[0].has(x)]
    if len(tr) != 1:
        return None
    k = sp.simplify(tr[0].args[0] / x)
    if k.has(x):
        return None
    return sp.simplify(g / tr[0]), k, type(tr[0])


def damped(g, x):
    """x^m e^{-ax} cos/sin(kx) on (0, oo): the real or imaginary part of Gamma(m+1)/(a - ik)^{m+1}."""
    t = split_trig(g, x)
    if not t:
        return None
    h, k, fn = t
    c, rest = h.as_independent(x, as_Add=False)
    m, a = sp.Integer(0), None
    for u in sp.Mul.make_args(rest):
        if u == x:
            m += 1
        elif u.is_Pow and u.base == x and not u.exp.has(x):
            m += u.exp
        elif isinstance(u, sp.exp) and not (u.args[0] / x).has(x) and (-u.args[0] / x).is_positive:
            a = -u.args[0] / x
        else:
            return None
    if a is None or (m + 1).is_positive is False:
        return None
    if not m.is_Integer:                                 # a real power: a - ik in polar form
        return damped_polar(c, m, a, k, fn, x)
    z = sp.gamma(m + 1) / (a - sp.I * k)**(m + 1)
    v = sp.simplify(c * sp.factor(sp.simplify(sp.re(z) if fn is sp.cos else sp.im(z))))
    part = 'real' if fn is sp.cos else 'imaginary'
    gam = '' if m == 0 else '\\frac{\\Gamma(%s)}{%s} = ' % (L(m + 1), L((a - sp.I * k)**(m + 1)))
    return [node('Write $%s(%s) = \\operatorname{%s} e^{%s}$, so the integral is the %s part of $\\int_0^{\\infty} %s\\,d%s = %s%s$' % (
        '\\cos' if fn is sp.cos else '\\sin', L(k * x), 'Re' if fn is sp.cos else 'Im', L(sp.I * k * x), part,
        L(x**m * sp.exp(-(a - sp.I * k) * x)), L(x), gam, L(sp.simplify(z)))),
            node('Taking the %s part: $%s$' % (part, L(v)))], v


def damped_polar(c, m, a, k, fn, x):
    """x^m e^{-ax} cos/sin(kx) for any power m > -1: a - ik = r e^{-i theta} with r = sqrt(a^2 + k^2), theta = atan(k/a)."""
    n = m + 1
    r2, th = a**2 + k**2, sp.atan(k / a)
    v = sp.simplify(c * sp.gamma(n) * (sp.cos if fn is sp.cos else sp.sin)(n * th) / r2**(n / 2))
    part = 'real' if fn is sp.cos else 'imaginary'
    return [node('Write $%s(%s) = \\operatorname{%s} e^{%s}$, so the integral is the %s part of $\\int_0^{\\infty} %s\\,d%s = \\frac{\\Gamma(%s)}{(%s)^{%s}}$' % (
        '\\cos' if fn is sp.cos else '\\sin', L(k * x), 'Re' if fn is sp.cos else 'Im', L(sp.I * k * x), part,
        L(x**m * sp.exp(-(a - sp.I * k) * x)), L(x), L(n), L(a - sp.I * k), L(n))),
            node('In polar form $%s = r e^{-i\\theta}$ with $r = %s$ and $\\theta = %s$, so $(%s)^{-%s} = r^{-%s} e^{i %s \\theta}$' % (
                L(a - sp.I * k), L(sp.sqrt(r2)), L(th), L(a - sp.I * k), L(n), L(n), L(n))),
            node('Taking the %s part: $%s$' % (part, L(v)))], v


def cut_off(g, x, depth=0):
    """Unit steps in g: integrate only where they are all 1."""
    steps = [u for u in sp.Mul.make_args(g) if isinstance(u, sp.Heaviside) and u.args[0].has(x)]
    if not steps or depth > 1:
        return None
    where = sp.Interval(0, oo)
    for u in steps:
        z = sp.Dummy('z', real=True)
        w = sp.solveset(u.args[0].subs(x, z) > 0, z, sp.Interval(0, oo))
        if not isinstance(w, sp.Interval):
            return None
        where = where.intersect(w)
    if not isinstance(where, sp.Interval):
        return None
    lo, hi = where.start, where.end
    body = g.xreplace({u: sp.Integer(1) for u in steps})
    say = ' and '.join('$%s$' % L(u) for u in steps)
    if hi == oo and lo == 0:
        r = on_half_line(body, x, depth + 1)
        if not r:
            return None
        return [node('%s is 1 for every $%s > 0$, so it can be left out' % (say, L(x)))] + r[0], r[1]
    val = sp.simplify(sp.integrate(body, (x, lo, hi)))
    if val.has(sp.Integral):
        return None
    return [node('%s is 1 for $%s < %s < %s$ and 0 beyond, so only that stretch counts: $\\int_{%s}^{%s} %s\\,d%s = %s$' % (
        say, L(lo), L(x), L(hi), L(lo), L(hi), L(body), L(x), L(val)))], val


def log_parts(g, x, depth=0):
    """x^m ln(1 + x) on (0, oo), for -2 < m < -1: by parts, -1/(m+1) times the Beta integral of x^{m+1} / (1 + x)."""
    c, rest = g.as_independent(x, as_Add=False)
    lg = [u for u in sp.Mul.make_args(rest) if isinstance(u, sp.log) and sp.expand(u.args[0] - x) == 1]
    if len(lg) != 1 or depth > 1:
        return None
    pw = sp.powsimp(rest / lg[0])
    m = sp.Integer(1) if pw == x else pw.exp if pw.is_Pow and pw.base == x else None
    if m is None or m.is_Integer:
        return None
    r = beta_sym(x**(m + 1) / (1 + x), x)
    if not r:
        return None
    v = sp.simplify(-c * r[1] / (m + 1))
    return [node('Integrate by parts with $u = \\ln(1 + %s)$ and $dv = %s\\,d%s$: the boundary terms vanish where the integral converges, '
                 'and $\\int_0^{\\infty} %s \\ln(1 + %s)\\,d%s = -\\frac{1}{%s} \\int_0^{\\infty} \\frac{%s}{1 + %s}\\,d%s$' % (
                     L(x), L(x**m), L(x), L(x**m), L(x), L(x), L(m + 1), L(x**(m + 1)), L(x), L(x)), r[0]),
            node('So the integral is $%s$' % L(v))], v


def by_k(g, x, depth=0):
    """x h(x) sin(kx) = -d/dk [h cos(kx)], x h cos(kx) = d/dk [h sin(kx)]: differentiate a simpler transform."""
    t = split_trig(g, x)
    if not t:
        return None
    h, k, fn = t
    rest = sp.simplify(h / x)
    if rest.has(x) is False or sp.simplify(rest * x - h) != 0 or not k.is_Symbol:
        return None
    other = sp.cos if fn is sp.sin else sp.sin
    r = on_half_line(rest * other(k * x), x, depth + 1)
    if not r:
        return None
    v = sp.simplify((-1 if fn is sp.sin else 1) * sp.diff(r[1], k))
    return [node('Multiplying by $%s$ is differentiating with respect to $%s$: $%s = %s\\frac{d}{d%s} \\int_0^{\\infty} %s\\,d%s$' % (
        L(x), L(k), ig(g, x, 0, oo), '-' if fn is sp.sin else '', L(k), L(rest * other(k * x)), L(x)), r[0]),
            node('Differentiate: $%s$' % L(v))], v


def dirichlet(g, x):
    t = split_trig(g, x)
    if not t or t[2] is not sp.sin:
        return None
    h, k, _ = t
    c = sp.simplify(h * x)
    if c.has(x) or k.is_positive is not True:
        return None
    v = c * sp.pi / 2
    return [node('Put $u = %s$: $\\int_0^{\\infty} \\frac{\\sin %s}{%s}\\,d%s = \\int_0^{\\infty} \\frac{\\sin u}{u}\\,du = \\frac{\\pi}{2}$ (the Dirichlet integral), for $%s > 0$' % (
        L(k * x), L(k * x), L(x), L(x), L(k)), cite=('int(sin(u)/u, u, 0, oo)', sp.pi / 2)), node('So the integral is $%s$' % L(v))], v


def gamma_sym(g, x):
    """x^{m} e^{-a x^n} with a symbolic power, as the Gamma integral."""
    G = gamma_form(g, x)
    if not G:
        return None
    c, m, a, n = G
    z = sp.simplify((m + 1) / n)
    if z.is_positive is False:
        return None
    v = sp.simplify(c * sp.gamma(z) / (n * a**z))
    return [node('Substitute $u = %s$: the integral becomes $\\frac{%s}{%s} \\int_0^{\\infty} u^{%s - 1} e^{-u}\\,du = %s$, by the definition of $\\Gamma$' % (
        L(a * x**n), L(c), L(n * a**z), L(z), L(v)), cite=('int(u^(%s - 1)*exp(-u), u, 0, oo)' % ptext(z), sp.gamma(z)))], v


def beta_sym(g, x):
    """x^{s-1} / (1 + x^n)^p on (0, oo): t = x^n gives a Beta integral."""
    c, rest = g.as_independent(x, as_Add=False)
    m, base, p = sp.Integer(0), None, None
    for u in sp.Mul.make_args(rest):
        if u == x:
            m += 1
        elif u.is_Pow and u.base == x:
            m += u.exp
        elif u.is_Pow and u.base.is_Add and u.exp.is_negative:
            base, p = u.base, -u.exp
        else:
            return None
    if base is None:
        return None
    N = sp.Wild('N', exclude=[x])
    hit = base.match(1 + x**N)
    if not hit or not hit[N].is_positive:
        return None
    n = hit[N]
    A = sp.simplify((m + 1) / n)
    B = sp.simplify(p - A)
    v = sp.simplify(c * sp.gamma(A) * sp.gamma(B) / (n * sp.gamma(p)))
    text = 'Substitute $t = %s$: the integral becomes $\\frac{%s}{%s} \\int_0^{\\infty} \\frac{t^{%s - 1}}{%s}\\,dt = \\frac{%s}{%s} B\\left(%s, %s\\right)$' % (
        L(x**n), L(c), L(n), L(A), '1 + t' if p == 1 else '(1 + t)^{%s}' % L(p), L(c), L(n), L(A), L(B))
    w = sp.simplify(v.rewrite(sp.sin)) if p == 1 else v
    if n == 1:
        text = 'This is a Beta integral: $\\int_0^{\\infty} \\frac{t^{a - 1}}{(1 + t)^{a + b}}\\,dt = B(a, b)$, here $%s B\\left(%s, %s\\right)$' % (
            L(c) if c != 1 else '', L(A), L(B))
    w = sp.factor(w)
    return [node(text.replace('\\frac{1}{1} ', '')),
            node('With $B(a, b) = \\frac{\\Gamma(a)\\,\\Gamma(b)}{\\Gamma(a + b)}$%s: $%s$' % (
                '' if p != 1 else ' and the reflection formula $\\Gamma(a)\\Gamma(1 - a) = \\frac{\\pi}{\\sin \\pi a}$', L(w)))], w


def mellin_trig(g, x):
    """x^{s-1} sin(bx) or cos(bx): turn the path to the imaginary axis, int x^{s-1} e^{ibx} dx = Gamma(s) e^{i pi s/2} / b^s."""
    t = split_trig(g, x)
    if not t:
        return None
    h, b, fn = t
    c, rest = h.as_independent(x, as_Add=False)
    if not (rest.is_Pow and rest.base == x) or not b.is_positive:
        return None
    s = rest.exp + 1
    z = sp.gamma(s) * sp.exp(sp.I * sp.pi * s / 2) / b**s
    v = sp.simplify(c * sp.gamma(s) * (sp.cos if fn is sp.cos else sp.sin)(sp.pi * s / 2) / b**s)
    t = sp.Symbol('t')
    return [node('Turn the path of $\\int_0^{\\infty} %s e^{%s}\\,d%s$ onto the imaginary axis ($%s = %s$): it equals $%s$' % (
        L(rest), L(sp.I * b * x), L(x), L(x), L(sp.I * t / b), L(z))),
            node('Its %s part is the integral: $%s$' % ('real' if fn is sp.cos else 'imaginary', L(v)))], v


def products(g, x):
    """A product of cosines or sines: write it as a sum, and transform term by term."""
    if not g.is_Mul or len([u for u in g.args if isinstance(u, (sp.sin, sp.cos))]) < 2:
        return None
    from sympy.simplify.fu import TR8
    h = sp.expand(TR8(g))
    if not h.is_Add:
        return None
    parts = [on_half_line(t, x, 1) for t in h.args]
    if any(q is None for q in parts):
        return None
    v = sp.simplify(sum(q[1] for q in parts))
    return [node('Write the product as a sum: $%s = %s$' % (L(g), L(h)), [m for q in parts for m in q[0]]), node('Add up: $%s$' % L(v))], v


def on_half_line(g, x, depth=0):
    """Nodes and value for int_0^oo g dx, by the routes that suit transforms."""
    if depth > 2:
        return None
    routes = [lambda g, x: cut_off(g, x, depth), gauss_cos, cosh_cos, damped, dirichlet, mellin_trig, gamma_sym, beta_sym, bose, lambda g, x: log_parts(g, x, depth), lambda g, x: by_k(g, x, depth) if depth <= 1 else None,
              lambda g, x: products(g, x) if depth == 0 else None]
    for h in routes:
        try:
            r = h(g, x)
        except Exception:
            r = None
        if r:
            return r
    try:
        t = split_trig(g, x)
        if t and t[0].is_rational_function(x) and even(t[0], x):
            from types import SimpleNamespace
            r = rational_line(g if t[2] is sp.cos else None, x, 0, oo, SimpleNamespace(conditions=[], assumed=[])) if t[2] is sp.cos else None
            if r:
                return r
    except Exception:
        pass
    return None


def const(c):
    """The transform constants as usually written."""
    for v, t in ((1 / sp.sqrt(2 * sp.pi), '\\frac{1}{\\sqrt{2\\pi}}'), (sp.sqrt(2 / sp.pi), '\\sqrt{\\frac{2}{\\pi}}'),
                 (sp.I * sp.sqrt(2 / sp.pi), 'i\\sqrt{\\frac{2}{\\pi}}')):
        if sp.simplify(c - v) == 0:
            return t
    return L(c)


def transform_steps(p, a):
    d = p.data
    kind, x, s = d.get('kind'), d['x'], d.get('s')
    if kind not in ('fourier', 'fouriercos', 'fouriersin', 'mellin'):
        return None
    f0, full = to_sympy(d['f0']), to_sympy(d['f'])
    if kind == 'mellin':
        kernel, c = x**(s - 1), sp.Integer(1)
        r = on_half_line(sp.expand_power_base(x**(s - 1) * f0, force=True), x)
        if not r:
            return None
        head = [node('By the definition, $\\mathcal{M}[f](%s) = \\int_0^{\\infty} %s^{%s - 1} f(%s)\\,d%s = %s$' % (L(s), L(x), L(s), L(x), L(x), ig(sp.powsimp(x**(s - 1) * f0), x, 0, oo)))]
        v = r[1]
    elif kind in ('fouriercos', 'fouriersin'):
        fn = sp.cos if kind == 'fouriercos' else sp.sin
        c = sp.simplify(full / (f0 * fn(s * x)))
        if c.has(x):
            return None
        r = on_half_line(f0 * fn(s * x), x)
        if not r:
            return None
        head = [node('By the definition, the %s transform is $%s \\int_0^{\\infty} f(%s) \\%s(%s %s)\\,d%s$' % (
            'cosine' if fn is sp.cos else 'sine', const(c), L(x), fn.__name__, L(s), L(x), L(x)))]
        v = sp.simplify(c * r[1])
    else:
        c = sp.simplify(full / (f0 * sp.exp(sp.I * s * x)))
        if c.has(x):
            return None
        if even(f0, x):
            part, fn, w = 'even, so only the cosine part of $e^{i %s %s}$ counts' % (L(s), L(x)), sp.cos, 2
        elif sp.simplify(f0 + f0.subs(x, -x)) == 0:
            part, fn, w = 'odd, so only the sine part of $e^{i %s %s}$ counts' % (L(s), L(x)), sp.sin, 2 * sp.I
        else:
            return one_sided(p, a, c) or shifted(p, a, c)
        h0 = f0.replace(lambda t: isinstance(t, sp.Abs) and t.args[0] == x, lambda t: x)      # |x| = x on the half line
        K = s if s.is_positive else sp.Symbol(s.name, positive=True)     # for every real k: first k > 0
        cut = [u for u in sp.Mul.make_args(h0) if isinstance(u, sp.Heaviside) and not (u.args[0] + x).has(x) and (u.args[0] + x).is_positive]
        if cut:                                                          # 1 up to x = c, 0 beyond
            end, body = cut[0].args[0] + x, h0 / cut[0] * fn(K * x)
            val = sp.simplify(sp.integrate(body, (x, 0, end)))
            if val.has(sp.Integral):
                return None
            r = [node('The step is 1 for $%s < %s$ and 0 beyond, so the integral ends there: $\\int_0^{%s} %s\\,d%s = %s$' % (L(x), L(end), L(end), L(body), L(x), L(val)))], val
        else:
            r = on_half_line(h0 * fn(K * x), x)
        if not r:
            return None
        head = [node('By the definition, $F(%s) = %s \\int_{-\\infty}^{\\infty} f(%s) e^{i %s %s}\\,d%s$' % (L(s), const(c), L(x), L(s), L(x), L(x))),
                node('The function is %s: $F(%s) = %s \\int_0^{\\infty} %s\\,d%s$' % (part, L(s), const(c * w), L(h0 * fn(s * x)), L(x)))]
        c = c * w
        v = sp.simplify(c * r[1])
        if K != s:
            odd = fn is sp.sin
            v = sp.simplify(v.subs(K, sp.Abs(s)) * (sp.sign(s) if odd else 1))
            if not close(v, a.value, p):
                return None
            more = [node('This is for $%s > 0$. With $f$ %s, $F(-%s) = %sF(%s)$, so for every real $%s$: $F(%s) = %s$' % (
                L(s), 'odd' if odd else 'even', L(s), '-' if odd else '', L(s), L(s), L(s), L(a.value)))]
            return head + r[0] + more

    if not close(v, a.value, p):
        return None
    last = v if sp.count_ops(v) <= sp.count_ops(a.value) else a.value
    return head + r[0] + [node('So the transform is $%s$' % L(last))]


def one_sided(p, a, c):
    """Fourier: f = theta(x) g(x), zero for x < 0, with g = x^m e^{-bx}: F = c Gamma(m+1) / (b - ik)^{m+1}."""
    d = p.data
    x, s, f0 = d['x'], d['s'], to_sympy(d['f0'])
    on = [u for u in sp.Mul.make_args(f0) if isinstance(u, sp.Heaviside) and u.args[0] == x]
    if not on:
        return None
    g = sp.simplify(f0 / on[0])
    cc, rest = g.as_independent(x, as_Add=False)
    m, b = sp.Integer(0), None
    for u in sp.Mul.make_args(rest):
        if u == x:
            m += 1
        elif u.is_Pow and u.base == x and not u.exp.has(x):
            m += u.exp
        elif isinstance(u, sp.exp) and not (u.args[0] / x).has(x) and (-u.args[0] / x).is_positive:
            b = -u.args[0] / x
        else:
            return None
    if b is None or (m + 1).is_positive is False:
        return None
    v = sp.simplify(c * cc * sp.gamma(m + 1) / (b - sp.I * s)**(m + 1))
    if not close(v, a.value, p):
        return None
    return [node('By the definition, $F(%s) = %s \\int_{-\\infty}^{\\infty} f(%s) e^{i %s %s}\\,d%s$' % (L(s), const(c), L(x), L(s), L(x), L(x))),
            node('The step $\\theta(%s)$ makes $f$ zero for $%s < 0$: $F(%s) = %s \\int_0^{\\infty} %s\\,d%s$' % (
                L(x), L(x), L(s), const(c), L(g * sp.exp(sp.I * s * x)), L(x))),
            node('Together the exponentials are $e^{-(%s) %s}$, and $\\int_0^{\\infty} %s^{m} e^{-z %s}\\,d%s = \\frac{\\Gamma(m + 1)}{z^{m + 1}}$ for $\\operatorname{Re} z > 0$, with $m = %s$: $%s$' % (
                L(b - sp.I * s), L(x), L(x), L(x), L(x), L(m), L(sp.simplify(cc * sp.gamma(m + 1) / (b - sp.I * s)**(m + 1))))),
            node('So the transform is $%s$' % L(a.value))]


def shifted(p, a, c):
    """Fourier: f(x) = g(x - b) with g even or odd, from the centre of a quadratic in f; then F(k) = e^{ikb} G(k)."""
    from dataclasses import replace
    d = p.data
    x, s, f0 = d['x'], d['s'], to_sympy(d['f0'])
    centres = []
    for q in sp.preorder_traversal(f0):
        if q.is_polynomial(x) and q.has(x) and sp.degree(q, x) == 2:
            P = sp.Poly(q, x)
            b = -P.coeff_monomial(x) / (2 * P.coeff_monomial(x**2))
            if b != 0 and not b.has(x) and b not in centres:
                centres.append(b)
    for b in centres:
        g = sp.simplify(sp.expand(f0.subs(x, x + b)))
        if not (even(g, x) or sp.simplify(g + g.subs(x, -x)) == 0):
            continue
        q = type(p)(p.type, p.text, dict(d, f0=g, f=c * g * sp.exp(sp.I * s * x)), p.letters, p.conditions, p.assumed)
        inner = transform_steps(q, replace(a, value=sp.simplify(a.value * sp.exp(-sp.I * b * s))))
        if not inner:
            continue
        u = sp.Symbol('u')
        return [node('Shift: $f(%s) = g(%s)$ with $g(%s) = %s$. Put $%s = %s$: $\\int f(%s) e^{i %s %s}\\,d%s = e^{%s} \\int g(%s) e^{i %s %s}\\,d%s$, so $F(%s) = e^{%s} G(%s)$' % (
                    L(x), L(x - b), L(u), L(g.subs(x, u)), L(x), L(u + b), L(x), L(s), L(x), L(x), L(sp.I * b * s), L(u), L(s), L(u), L(u), L(s), L(sp.I * b * s), L(s))),
                node('The transform $G$ of $g$', inner),
                node('So the transform is $%s$' % L(a.value))]
    return None


# --- more routes for definite integrals

def inversion(f, x, lo, hi):
    """On (0, oo), x -> c/x maps the line to itself: when f(c/x) c/x^2 = -f(x) + g(x), 2I = int g."""
    if (lo, hi) != (0, oo) or not f.has(sp.log):
        return None
    cs = [sp.Integer(1)]
    for u in sp.Mul.make_args(sp.factor(sp.fraction(sp.together(f))[1])):
        b = u.as_base_exp()[0]
        if b.is_polynomial(x) and sp.degree(b, x) == 2 and sp.Poly(b, x).coeff_monomial(x) == 0:
            A, B = sp.Poly(b, x).coeff_monomial(x**2), sp.Poly(b, x).coeff_monomial(1)
            if (B / A).is_positive:
                cs.insert(0, sp.sqrt(B / A))
    for c in cs:
        h = sp.simplify(f.subs(x, c**2 / x) * c**2 / x**2)
        g = sp.simplify(sp.expand_log(h + f, force=True))
        if c == 1 and sp.simplify(sp.expand_log(h - f, force=True)) == 0:
            r = log_series(f, x, 0, 1) or log_power_series(f, x, 0, 1)                 # symmetric: I = 2 int_0^1
            if r:
                v = sp.simplify(2 * r[1])
                return [node('Substitute $%s = \\frac{1}{t}$: the part over $(1, \\infty)$ becomes the part over $(0, 1)$, so $I = 2 %s$' % (L(x), ig(f, x, 0, 1)), r[0]),
                        node('So $I = 2 \\cdot %s = %s$' % (L(r[1]), L(v)))], v
        if g.has(sp.log(x)):
            continue
        J = sp.Integer(0) if g == 0 else sp.integrate(g, (x, 0, oo))
        if J.has(sp.Integral) or J.has(oo, sp.nan):
            continue
        v = sp.simplify(J / 2)
        sub = 'Substitute $%s = \\frac{%s}{t}$, which maps $(0, \\infty)$ onto itself: $d%s = -\\frac{%s}{t^2}\\,dt$' % (L(x), L(c**2), L(x), L(c**2))
        if g == 0:
            return [node(sub + ', and the integral becomes minus itself'), node('So $I = -I$, and $I = 0$')], sp.Integer(0)
        return [node(sub + '; the logarithm becomes $%s - \\ln t$, so the integral becomes $\\int_0^{\\infty} %s\\,dt - I$' % (L(sp.log(c**2)), L(g.subs(x, sp.Symbol('t'))))),
                node('So $2I = %s = %s$, and $I = %s$' % (ig(g, x, 0, oo), L(J), L(v)))], v
    return None


def feynman_damped(f, x, lo, hi):
    """e^{-ax} sin(bx)/x: differentiate with respect to a under the integral."""
    if (lo, hi) != (0, oo):
        return None
    c, rest = f.as_independent(x, as_Add=False)
    e = [u for u in sp.Mul.make_args(rest) if isinstance(u, sp.exp)]
    s = [u for u in sp.Mul.make_args(rest) if isinstance(u, sp.sin)]
    if len(e) != 1 or len(s) != 1 or sp.simplify(e[0] * s[0] / x - rest) != 0:
        return None
    a, b = sp.simplify(-e[0].args[0] / x), sp.simplify(s[0].args[0] / x)
    if a.has(x) or b.has(x) or not a.is_positive or not b.is_positive:
        return None
    A = sp.Symbol('alpha', positive=True)
    v = sp.simplify(c * sp.atan(b / a))
    return [node('Put a parameter in the exponent: $I(\\alpha) = \\int_0^{\\infty} e^{-\\alpha %s} \\frac{%s}{%s}\\,d%s$, so the integral is $I(%s)$, and $I(\\alpha) \\to 0$ as $\\alpha \\to \\infty$' % (
                L(x), L(s[0]), L(x), L(x), L(a))),
            node('Differentiate under the integral: the $%s$ cancels, $I\'(\\alpha) = -\\int_0^{\\infty} e^{-\\alpha %s} %s\\,d%s = -%s$' % (
                L(x), L(x), L(s[0]), L(x), L(b / (A**2 + b**2))), cite=('int(exp(-%s*u)*sin(%s*u), u, 0, oo)' % (ptext(a), ptext(b)), b / (a**2 + b**2))),
            node('Integrate back from $\\infty$: $I(%s) = \\int_{%s}^{\\infty} %s\\,d\\alpha = \\arctan\\frac{%s}{%s}$' % (
                L(a), L(a), L(b / (A**2 + b**2)), L(b), L(a))),
            ] + ([node('Times $%s$: $%s$' % (L(c), L(v)))] if c != 1 else []), v


def schlomilch(f, x, lo, hi):
    """e^{-p x^2 - q/x^2}: complete the square in x - c/x, then the Cauchy-Schlomilch substitution."""
    if (lo, hi) != (0, oo):
        return None
    c, rest = f.as_independent(x, as_Add=False)
    if not isinstance(rest, sp.exp):
        return None
    E = sp.expand(rest.args[0])
    p, q = sp.simplify(-E.coeff(x, 2)), sp.simplify(-E.coeff(x, -2))
    if sp.simplify(E + p * x**2 + q / x**2) != 0 or not p.is_positive or not q.is_positive:
        return None
    r = sp.sqrt(q / p)
    m = 2 * sp.sqrt(p * q)
    v = sp.simplify(c * sp.exp(-m) * sp.sqrt(sp.pi) / (2 * sp.sqrt(p)))
    return [node('Complete the square: $%s = -%s\\left(%s - \\frac{%s}{%s}\\right)^2 - %s$' % (L(E), L(p), L(x), L(r), L(x), L(m))),
            node('With $u = %s - \\frac{%s}{%s}$, which runs from $-\\infty$ to $\\infty$, the pieces of $(0, \\infty)$ on either side add up: '
                 '$\\int_0^{\\infty} F\\left(\\left(%s - \\frac{%s}{%s}\\right)^2\\right) d%s = \\int_0^{\\infty} F(u^2)\\,du$ (Cauchy-Schlömilch)' % (
                     L(x), L(r), L(x), L(x), L(r), L(x), L(x))),
            node('So the integral is $%s e^{-%s} \\int_0^{\\infty} e^{-%s u^2}\\,du = %s$' % (L(c) if c != 1 else '', L(m), L(p), L(v)))], v


def mean_value(f, x, lo, hi):
    """int_0^{2 pi} Re F(e^{ix}) dx = 2 pi F(0) for F analytic in the disc: here F(z) = e^{cz}."""
    if (lo, hi) != (0, 2 * sp.pi):
        return None
    for F, name in ((lambda z: sp.exp(z), 'e^{z}'),):
        g = sp.expand_complex(F(sp.exp(sp.I * x)))
        for part, fn in (('real', sp.re), ('imaginary', sp.im)):
            if sp.simplify(sp.expand_trig(fn(g)) - sp.expand_trig(f)) == 0:
                v = 2 * sp.pi * fn(F(sp.Integer(0)))
                return [node('$%s$ is the %s part of $F(e^{i %s})$ with $F(z) = %s$' % (L(f), part, L(x), name)),
                        node('With $z = e^{i %s}$ the integral runs once round the unit circle, $d%s = \\frac{dz}{i z}$: $\\int_0^{2\\pi} F(e^{i %s})\\,d%s = \\oint \\frac{F(z)}{i z}\\,dz = 2\\pi F(0)$, '
                             'by the residue at $z = 0$' % (L(x), L(x), L(x), L(x))),
                        node('Taking the %s part: $2\\pi \\cdot %s = %s$' % (part, L(fn(F(sp.Integer(0)))), L(v)))], v
    return None


def x_cot(f, x, lo, hi):
    """x cot x on (0, pi/2): by parts it becomes -int ln sin x, which is (pi/2) ln 2."""
    if (lo, hi) != (0, sp.pi / 2):
        return None
    c = sp.simplify(f / (x * sp.cot(x)))
    if c.has(x):
        return None
    v = c * sp.pi * sp.log(2) / 2
    return [node('By parts with $u = %s$, $dv = \\cot %s\\,d%s$, $v = \\ln \\sin %s$: the boundary term $%s \\ln \\sin %s$ is 0 at both ends, so the integral is $-\\int_0^{\\pi/2} \\ln \\sin %s\\,d%s$' % (
                (L(x),) * 8)),
            node('$J = \\int_0^{\\pi/2} \\ln \\sin %s\\,d%s = \\int_0^{\\pi/2} \\ln \\cos %s\\,d%s$ (put $%s \\to \\frac{\\pi}{2} - %s$); adding, with $\\sin %s \\cos %s = \\frac{1}{2} \\sin 2%s$, '
                 '$2J = -\\frac{\\pi}{2} \\ln 2 + \\int_0^{\\pi/2} \\ln \\sin 2%s\\,d%s = -\\frac{\\pi}{2} \\ln 2 + J$' % ((L(x),) * 11)),
            node('So $J = -\\frac{\\pi}{2} \\ln 2$, and the integral is $%s$' % L(v), cite=('int(log(sin(u)), u, 0, pi/2)', -sp.pi * sp.log(2) / 2))], v


def log_power_series(f, x, lo, hi):
    """ln^m x times a known power series on (0, 1): integrate term by term with
    int_0^1 x^j ln^m x dx = (-1)^m m! / (j + 1)^{m+1}, then add up the series."""
    if (lo, hi) != (0, 1):
        return None
    c, g = f.as_independent(x, as_Add=False)
    m, rest = 0, sp.Integer(1)
    for u in sp.Mul.make_args(g):
        b, e = u.as_base_exp()
        if b == sp.log(x) and e.is_Integer and e > 0:
            m += int(e)
        else:
            rest *= u
    if m == 0:
        return None
    k = sp.Symbol('k', integer=True, nonnegative=True)
    P = sp.Wild('P', exclude=[x])
    forms = []
    for sgn in (1, -1):
        hit = rest.match(1 / (1 + sgn * x**P))
        if hit and hit[P].is_positive and (sgn == 1 or m >= 1):
            forms.append(((-sgn)**k, hit[P] * k, 0, '\\frac{1}{1 %s %s} = \\sum_{k \\ge 0} %s%s' % (
                '+' if sgn == 1 else '-', L(x**hit[P]), '(-1)^k ' if sgn == 1 else '', L(x**(hit[P] * k)))))
    if rest == sp.log(1 - x):
        forms.append((-1 / k, k, 1, '\\ln(1 - %s) = -\\sum_{k \\ge 1} \\frac{%s^k}{k}' % (L(x), L(x))))
    if rest == sp.log(1 + x):
        forms.append(((-1)**(k + 1) / k, k, 1, '\\ln(1 + %s) = \\sum_{k \\ge 1} \\frac{(-1)^{k+1} %s^k}{k}' % (L(x), L(x))))
    for coef, power, first, text in forms:
        term = sp.simplify(c * coef * (-1)**m * sp.factorial(m) / (power + 1)**(m + 1))
        S = sp.summation(term, (k, first, oo))
        S = sp.simplify(sp.expand_func(S))
        if S.has(sp.Sum, sp.Piecewise):
            continue
        if S.has(sp.polylog, sp.dirichlet_eta, sp.polygamma, sp.zeta, sp.I):
            from .present import closed, named
            try:
                S2 = named(S)
                if S2.has(sp.polylog, sp.I) and S.is_number:
                    with mp.workdps(95):
                        S3 = closed(mp.mpf(str(sp.N(sp.re(S), 95))))
                    S2 = S3 if S3 is not None else S2
                S = S2
            except Exception:
                pass
        return [node('Expand: $%s$' % text),
                node('Integrate term by term with $\\int_0^1 %s^{j} \\ln^{%d} %s\\,d%s = \\frac{(-1)^{%d}\\,%d!}{(j + 1)^{%d}}$: the integral is $\\sum_{k \\ge %d} %s$' % (
                    L(x), m, L(x), L(x), m, m, m + 1, first, L(term))),
                node('Add up the series: $%s$' % L(S))], S
    return None


def sinc_power(f, x, lo, hi):
    """sin^m(bx) / x^n with m >= n >= 2 on (0, oo): write sin^m as a sum of sines or cosines of multiples,
    integrate by parts n - 1 times (the boundary terms vanish), and finish with the Dirichlet integral."""
    if (lo, hi) != (0, oo):
        return None
    c, g = f.as_independent(x, as_Add=False)
    num, den = sp.fraction(g)
    if not (den.is_Pow and den.base == x and den.exp.is_Integer and den.exp >= 2):
        return None
    n = int(den.exp)
    b_, e_ = num.as_base_exp()
    if not (isinstance(b_, sp.sin) and e_.is_Integer and e_ >= n):
        return None
    from sympy.simplify.fu import TR8
    S = sp.expand(TR8(num))
    for _ in range(4):                                       # until no products or powers are left
        S2 = sp.expand(TR8(S))
        if S2 == S:
            break
        S = S2
    D = sp.diff(S, x, n - 1)
    total, rows = 0, []
    for t in sp.Add.make_args(sp.expand(D)):
        k_, u = t.as_independent(x, as_Add=False)
        if not isinstance(u, sp.sin):
            return None
        w = sp.simplify(u.args[0] / x)
        if w.has(x) or not w.is_positive:
            return None
        total += k_ * sp.pi / 2
    v = sp.simplify(c * total / sp.factorial(n - 1))
    return [node('Write the power as a sum: $%s = %s$' % (L(num), L(S))),
            node('Integrate by parts %s, each time lowering the power of $%s$ in the denominator by one: the numerator $g$ vanishes to order %d at 0, so every boundary term is zero, and '
                 '$\\int_0^{\\infty} \\frac{g(%s)}{%s^{%d}}\\,d%s = \\frac{1}{%d!} \\int_0^{\\infty} \\frac{g^{(%d)}(%s)}{%s}\\,d%s$ with $g^{(%d)} = %s$' % (
                     'once' if n == 2 else '%d times' % (n - 1), L(x), int(e_), L(x), L(x), n, L(x), n - 1, n - 1, L(x), L(x), L(x), n - 1, L(D))),
            node('Each $\\int_0^{\\infty} \\frac{\\sin \\omega %s}{%s}\\,d%s = \\frac{\\pi}{2}$ for $\\omega > 0$ (Dirichlet), so the integral is $%s$' % (L(x), L(x), L(x), L(v)), cite=('int(sin(u)/u, u, 0, oo)', sp.pi / 2))], v


def bessel_series(f, x, lo, hi):
    """x^m e^{-s x^p} J_nu(b x): the power series of J, integrated term by term with the Gamma integral."""
    if (lo, hi) != (0, oo):
        return None
    J = [u for u in sp.Mul.make_args(f) if isinstance(u, sp.besselj)]
    if len(J) != 1:
        return None
    nu, arg = J[0].args
    b = sp.simplify(arg / x)
    if b.has(x) or not nu.is_Integer or nu < 0:
        return None
    rest = sp.simplify(f / J[0])
    G = gamma_form(rest, x)
    if not G:
        return None
    c, m, a, p = G
    k = sp.Symbol('k', integer=True, nonnegative=True)
    j = 2 * k + nu + m                                        # power of x in the k-th term
    term = sp.simplify(c * (-1)**k * (b / 2)**(2 * k + nu) / (sp.factorial(k) * sp.factorial(k + nu)) * sp.gamma((j + 1) / p) / (p * a**((j + 1) / p)))
    S = sp.summation(term, (k, 0, oo))
    note = ''
    pw = [u for u in sp.preorder_traversal(S) if isinstance(u, sp.Piecewise)]
    if pw:
        if pw[0].args[0][1] == False:
            return None
        note = ' (the series converges for $%s$; both sides are analytic, so the result holds wherever the integral converges)' % L(pw[0].args[0][1])
        S = S.subs(pw[0], pw[0].args[0][0])
    S = sp.simplify(sp.combsimp(sp.hyperexpand(S)))
    if S.has(sp.Sum, sp.Piecewise, sp.hyper):
        return None
    kk = 'k!^2' if nu == 0 else 'k!\\,(k + %s)!' % L(nu)
    pw = '2k' if nu == 0 else '2k + %s' % L(nu)
    gam = ('\\frac{j!}{%s^{j + 1}}' % L(a)) if p == 1 else '\\frac{\\Gamma\\left(\\frac{j + 1}{%s}\\right)}{%s\\,%s^{(j + 1)/%s}}' % (L(p), L(p), L(a), L(p))
    gam = gam.replace('\\,1^{(j + 1)/%s}' % L(p), '')
    return [node('Use the series $J_{%s}(%s) = \\sum_{k \\ge 0} \\frac{(-1)^k}{%s} \\left(%s\\right)^{%s}$' % (L(nu), L(arg), kk, L(arg / 2), pw)),
            node('Integrate term by term with $\\int_0^{\\infty} %s^{j} e^{-%s}\\,d%s = %s$: the $k$-th term is $%s$' % (
                L(x), L(a * x**p), L(x), gam, L(term))),
            node('Add up the series: $%s$%s' % (L(S), note))], S

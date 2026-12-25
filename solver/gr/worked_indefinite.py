"""Worked steps for antiderivatives that SymPy's step rules do not reach, or reach the long way.

Each route takes the integrand f and the variable x and returns (nodes, G) with G' = f, or None. A route may
call back into worked.antiderivative for the smaller integral it leaves, one level down."""
import sympy as sp

from .worked import L, node, same, ig


def inner(h, x, depth):
    from .worked import antiderivative
    return antiderivative(h, x, depth + 1)


def trig_of(f, x):
    """The sines and cosines in f, all of whose arguments are multiples of x."""
    return [t for t in f.atoms(sp.sin, sp.cos) if t.args[0].has(x)]


def product_to_sum(f, x, depth):
    """sin(ax) cos(bx) and the like, with a != b: write the product as a sum first."""
    c, rest = f.as_independent(x, as_Add=False)
    fs = [u for u in sp.Mul.make_args(rest)]
    if len(fs) != 2 or not all(isinstance(u, (sp.sin, sp.cos)) for u in fs):
        return None
    a, b = (sp.simplify(u.args[0] / x) for u in fs)
    if a.has(x) or b.has(x) or a == b:
        return None
    from sympy.simplify.fu import TR8
    g = sp.expand(TR8(rest))
    rows, G = [], 0
    for t in sp.Add.make_args(g):
        k, u = t.as_independent(x, as_Add=False)
        a_ = sp.simplify(u.args[0] / x) if isinstance(u, (sp.sin, sp.cos)) else x
        if a_.has(x):
            return None
        T = k * (-sp.cos(a_ * x) if isinstance(u, sp.sin) else sp.sin(a_ * x)) / a_
        rows.append(node('$\\int %s\\,d%s = %s$' % (L(t), L(x), L(T))))
        G += T
    G = sp.expand(c * G)
    name = {(sp.sin, sp.cos): '\\sin A \\cos B = \\tfrac{1}{2}[\\sin(A + B) + \\sin(A - B)]',
            (sp.cos, sp.sin): '\\sin A \\cos B = \\tfrac{1}{2}[\\sin(A + B) + \\sin(A - B)]',
            (sp.sin, sp.sin): '\\sin A \\sin B = \\tfrac{1}{2}[\\cos(A - B) - \\cos(A + B)]',
            (sp.cos, sp.cos): '\\cos A \\cos B = \\tfrac{1}{2}[\\cos(A - B) + \\cos(A + B)]'}[(type(fs[0]), type(fs[1]))]
    return [node('Use $%s$: $%s = %s$' % (name, L(rest), L(g))),
            node('Integrate term by term', rows), node('Together: $%s = %s$' % (ig(f, x), L(G)))], G


def parts_loop(f, x, depth):
    """e^{ax} sin(bx) or e^{ax} cos(bx): by parts twice, the integral comes back, and we solve for it."""
    c, rest = f.as_independent(x, as_Add=False)
    e = [u for u in sp.Mul.make_args(rest) if isinstance(u, sp.exp)]
    t = [u for u in sp.Mul.make_args(rest) if isinstance(u, (sp.sin, sp.cos))]
    if len(e) != 1 or len(t) != 1 or e[0] * t[0] != rest:
        return None
    a, b = sp.simplify(e[0].args[0] / x), sp.simplify(t[0].args[0] / x)
    if a.has(x) or b.has(x):
        return None
    E, S, C = sp.exp(a * x), sp.sin(b * x), sp.cos(b * x)
    if isinstance(t[0], sp.sin):
        G = E * (a * S - b * C) / (a**2 + b**2)
        first, other = S, C
        line1 = '$I = %s - %s \\int %s\\,d%s$' % (L(E * S / a), L(b / a), L(E * C), L(x))
        line2 = '$\\int %s\\,d%s = %s + %s I$' % (L(E * C), L(x), L(E * C / a), L(b / a))
        line3 = '$I = %s - %s I$' % (L(E * S / a - b * E * C / a**2), L(b**2 / a**2))
    else:
        G = E * (a * C + b * S) / (a**2 + b**2)
        first, other = C, S
        line1 = '$I = %s + %s \\int %s\\,d%s$' % (L(E * C / a), L(b / a), L(E * S), L(x))
        line2 = '$\\int %s\\,d%s = %s - %s I$' % (L(E * S), L(x), L(E * S / a), L(b / a))
        line3 = '$I = %s - %s I$' % (L(E * C / a + b * E * S / a**2), L(b**2 / a**2))
    G = c * sp.factor(G)
    if not same(sp.diff(G, x), f):
        return None
    return [node('Call the integral $I = %s$. Integrate by parts with $u = %s$ and $dv = %s\\,d%s$: %s' % (
                ig(rest, x), L(first), L(E), L(x), line1)),
            node('By parts again on the new integral, with $u = %s$: %s' % (L(other), line2)),
            node('The integral we started with has come back: %s. Solve for $I$: $I = %s$' % (line3, L(G / c))),
            ] + ([node('With the constant: $%s = %s$' % (ig(f, x), L(G)))] if c != 1 else []), G


def sec_power(f, x, depth):
    """sec^n x for n >= 3, by the reduction formula, down to sec x or sec^2 x."""
    c, rest = f.as_independent(x, as_Add=False)
    if not (rest.is_Pow and isinstance(rest.base, sp.sec) and rest.base.args[0] == x and rest.exp.is_Integer and rest.exp >= 3):
        return None
    n = int(rest.exp)
    sec, tan = sp.sec(x), sp.tan(x)
    def F(m):
        if m == 1:
            return sp.log(sec + tan)
        if m == 2:
            return tan
        return sec**(m - 2) * tan / (m - 1) + sp.Rational(m - 2, m - 1) * F(m - 2)
    rows = [node('Integrating $\\sec^{n-2} x \\cdot \\sec^2 x$ by parts (with $u = \\sec^{n-2} x$, $dv = \\sec^2 x\\,dx$) and writing '
                 '$\\tan^2 x = \\sec^2 x - 1$ gives the reduction formula $\\int \\sec^n x\\,dx = \\frac{\\sec^{n-2} x \\tan x}{n - 1} + '
                 '\\frac{n - 2}{n - 1} \\int \\sec^{n-2} x\\,dx$')]
    m = n
    while m >= 3:
        rows.append(node('With $n = %d$: $\\int \\sec^{%d} x\\,dx = %s + %s \\int %s\\,dx$' % (
            m, m, L(sec**(m - 2) * tan / (m - 1)), L(sp.Rational(m - 2, m - 1)), L(sec**(m - 2)))))
        m -= 2
    rows.append(node('$\\int \\sec x\\,dx = \\ln\\left|\\sec x + \\tan x\\right|$' if m == 1 else '$\\int \\sec^2 x\\,dx = \\tan x$'))
    G = sp.expand(c * F(n))
    if not same(sp.diff(G, x), f):
        return None
    return rows + [node('Put it together: $%s = %s$' % (ig(f, x), L(G)))], G


def pythagoras(f, x, depth):
    """1 / (sin^m x cos^n x): write 1 = sin^2 x + cos^2 x and split."""
    c, rest = f.as_independent(x, as_Add=False)
    num, den = sp.fraction(rest)
    if num != 1:
        return None
    m = n = 0
    for u in sp.Mul.make_args(den):
        b, e = u.as_base_exp()
        if b == sp.sin(x) and e.is_Integer and e > 0:
            m += int(e)
        elif b == sp.cos(x) and e.is_Integer and e > 0:
            n += int(e)
        else:
            return None
    if not (m and n):
        return None
    g = sp.expand((sp.sin(x)**2 + sp.cos(x)**2) / den)
    rows, G = [], 0
    for t in sp.Add.make_args(g):
        ns, T = inner(sp.powsimp(t), x, depth)
        if ns is None:
            return None
        rows += ns
        G += T
    G = c * G
    return [node('Write $1 = \\sin^2 %s + \\cos^2 %s$ in the numerator: $%s = %s$' % (L(x), L(x), L(rest), L(g))),
            node('Integrate term by term', rows), node('Together: $%s = %s$' % (ig(f, x), L(G)))], G


def weierstrass(f, x, depth):
    """A rational function of sin x and cos x: t = tan(x/2) turns it into a rational function of t."""
    if not f.has(sp.sin, sp.cos) or f.has(sp.tan, sp.exp, sp.log):
        return None
    if any(t.args[0] != x for t in f.atoms(sp.sin, sp.cos)):
        return None
    t = sp.Symbol('t')
    g = f.subs({sp.sin(x): 2 * t / (1 + t**2), sp.cos(x): (1 - t**2) / (1 + t**2)})
    if g.has(x) or not g.is_rational_function(t):
        return None
    h = sp.factor(sp.cancel(g * 2 / (1 + t**2)))
    ns, H = inner(h, t, depth)
    if ns is None:
        return None
    G = H.subs(t, sp.tan(x / 2))
    if not same(sp.diff(G, x), f):
        return None
    return [node('Substitute $t = \\tan\\frac{%s}{2}$, so $\\sin %s = \\frac{2t}{1 + t^2}$, $\\cos %s = \\frac{1 - t^2}{1 + t^2}$ and '
                 '$d%s = \\frac{2\\,dt}{1 + t^2}$: the integral becomes $\\int %s\\,dt$' % (L(x), L(x), L(x), L(x), L(h)), ns),
            node('Put back $t = \\tan\\frac{%s}{2}$: $%s = %s$' % (L(x), ig(f, x), L(G)))], G


def root_sub(f, x, depth):
    """f with one root sqrt(x^2 + c) (or sqrt(c - x^2)) and otherwise only even powers of x besides one x:
    u = the root, so u du = +-x dx."""
    roots = {r.base for r in f.atoms(sp.Pow) if r.exp.is_Rational and r.exp.q == 2 and r.base.has(x)}
    if len(roots) != 1:
        return None
    R = sp.sqrt(roots.pop())
    P = sp.Poly(R.base, x)
    if P.degree() != 2 or P.coeff_monomial(x) != 0:
        return None
    a2, c = P.coeff_monomial(x**2), P.coeff_monomial(1)
    if abs(a2) != 1:
        return None
    u, X2 = sp.Symbol('u', positive=True), sp.Symbol('X2')
    g = sp.simplify(f * R / (a2 * x))                  # dx = R du / (a2 x)
    g = g.subs(R, u)
    g = sp.expand_power_base(g, force=True)
    g = g.replace(lambda e: e.is_Pow and e.base == x and e.exp.is_even, lambda e: X2**(e.exp / 2))
    if g.has(x):
        return None
    h = sp.factor(sp.cancel(g.subs(X2, (u**2 - c) / a2)))
    us = sp.Symbol('u')
    ns, H = inner(h.subs(u, us), us, depth)
    if ns is None:
        return None
    G = H.subs(us, R)
    if not same(sp.diff(G, x), f):
        return None
    return [node('Substitute $u = %s$, so $u\\,du = %s\\,d%s$ and $%s = %s$: the integral becomes $\\int %s\\,du$' % (
                L(R), L(a2 * x), L(x), L(x**2), L((u**2 - c) / a2), L(h.subs(u, us))), ns),
            node('Put back $u = %s$: $%s = %s$' % (L(R), ig(f, x), L(G)))], G


def radicals(f, x, depth):
    """A rational function of fractional powers of one linear expression: u = its n-th root."""
    P = [q for q in f.atoms(sp.Pow) if q.exp.is_Rational and q.exp.q > 1 and q.base.has(x)]
    B = {q.base for q in P}
    if len(B) != 1 or sp.degree(list(B)[0], x) != 1:
        return None
    b = B.pop()
    n = int(sp.ilcm(1, *[q.exp.q for q in P]))
    U, u = sp.Dummy('u', positive=True), sp.Symbol('u')
    m, c = sp.Poly(b, x).all_coeffs()
    X = (U**n - c) / m
    h = f.replace(lambda q: q.is_Pow and q.base == b and q.exp.is_Rational, lambda q: U**(n * q.exp)).subs(x, X) * n * U**(n - 1) / m
    h = sp.cancel(sp.together(sp.expand_power_base(h)))
    if not h.is_rational_function(U) or h.has(x):
        return None
    h = sp.factor(h).subs(U, u)
    ns, H = inner(h, u, depth)
    if ns is None:
        return None
    root = b**sp.Rational(1, n)
    G = H.subs(u, root)
    if not same(sp.diff(G, x), f):
        return None
    return [node('Substitute $u = %s$, so $%s = %s$ and $d%s = %s\\,du$: every root becomes a whole power, and the integral becomes $\\int %s\\,du$' % (
                L(root), L(x), L(X.subs(U, u)), L(x), L(sp.diff(X, U).subs(U, u)), L(h)), ns),
            node('Put back $u = %s$: $%s = %s$' % (L(root), ig(f, x), L(G)))], G


def square_first(f, x, depth):
    """Roots of a x^2 + b x + c: complete the square, u = x + b/(2a)."""
    P = {q.base for q in f.atoms(sp.Pow) if q.exp.is_Rational and q.exp.q == 2 and q.base.has(x)}
    if len(P) != 1 or not list(P)[0].is_polynomial(x) or sp.degree(list(P)[0], x) != 2:
        return None
    R = P.pop()
    a, b, c = sp.Poly(R, x).all_coeffs()
    if b == 0:
        return None
    u, s = sp.Symbol('u'), b / (2 * a)
    Q = a * u**2 + sp.simplify(c - b**2 / (4 * a))
    h = f.replace(lambda q: q.is_Pow and q.base == R, lambda q: Q**q.exp).subs(x, u - s)
    ns, H = inner(h, u, depth)
    if ns is None:
        return None
    G = H.subs(u, x + s)
    if not same(sp.diff(G, x), f):
        return None
    return [node('Complete the square, $%s = %s$, and substitute $u = %s$: the integral becomes $\\int %s\\,du$' % (L(R), L(Q.subs(u, sp.Symbol('u'))), L(x + s), L(h)), ns),
            node('Put back $u = %s$: $%s = %s$' % (L(x + s), ig(f, x), L(G)))], G


def trig_sub(f, x, depth):
    """Half-integer powers of c + s x^2: x = a sin t, a tan t or a sec t."""
    P = [q for q in f.atoms(sp.Pow) if q.exp.is_Rational and q.exp.q == 2 and q.base.has(x)]
    B = {q.base for q in P}
    if len(B) != 1 or not list(B)[0].is_polynomial(x) or sp.degree(list(B)[0], x) != 2:
        return None
    R = B.pop()
    s, m, c = sp.Poly(R, x).all_coeffs()
    if m != 0 or not (s.is_positive or s.is_negative) or not (c.is_positive or c.is_negative) or s.is_negative and c.is_negative:
        return None
    t, a, k = sp.Symbol('t'), sp.sqrt(sp.Abs(c / s)), sp.sqrt(sp.Abs(c))
    if s.is_negative:
        X, root, name, back = a * sp.sin(t), k * sp.cos(t), 'sin', {sp.sin(t): x / a, sp.cos(t): sp.sqrt(R) / k, t: sp.asin(x / a)}
    elif c.is_positive:
        w = sp.sqrt(R) / k
        X, root, name, back = a * sp.tan(t), k / sp.cos(t), 'tan', {sp.sin(t): x / (a * w), sp.cos(t): 1 / w, t: sp.atan(x / a)}
    else:
        X, root, name, back = a / sp.cos(t), k * sp.sin(t) / sp.cos(t), 'sec', {sp.sin(t): sp.sqrt(R) / (sp.sqrt(s) * x), sp.cos(t): a / x, t: sp.acos(a / x)}
    h = f.replace(lambda q: q.is_Pow and q.base == R and q.exp.is_Rational and q.exp.q == 2, lambda q: root**(2 * q.exp)).subs(x, X) * sp.diff(X, t)
    h = sp.simplify(h)
    forms = [h, h.replace(lambda q: q.is_Pow and q.exp.is_negative and isinstance(q.base, (sp.sin, sp.cos)), lambda q: (sp.csc if isinstance(q.base, sp.sin) else sp.sec)(q.base.args[0])**-q.exp)]
    for h in forms:
        ns, H = inner(h, t, depth)
        if ns is not None:
            break
    if ns is None:
        return None
    H = sp.expand_trig(H).rewrite([sp.tan, sp.cot, sp.sec, sp.csc], sp.sin)
    H = sp.expand_trig(H).replace(lambda q: isinstance(q, (sp.tan, sp.cot, sp.sec, sp.csc)), lambda q: q.rewrite(sp.cos).rewrite(sp.sin))
    G = sp.simplify(H.subs({sp.sin(t): back[sp.sin(t)], sp.cos(t): back[sp.cos(t)]}).subs(t, back[t]))
    if G.has(t) or not same(sp.diff(G, x), f):
        return None
    here = ' (for $%s > %s$)' % (L(x), L(a)) if name == 'sec' else ''
    return [node('Substitute $%s = %s$' % (L(x), L(X)) + here + ', so $d%s = %s\\,dt$ and $%s = %s$: the integral becomes $\\int %s\\,dt$' % (
                L(x), L(sp.diff(X, t)), L(sp.sqrt(R)), L(root), L(h)), ns),
            node('Put back $\\sin t = %s$ and $\\cos t = %s$: $%s = %s$' % (L(sp.simplify(back[sp.sin(t)])), L(sp.simplify(back[sp.cos(t)])), ig(f, x), L(G)))], G


def csc_power(f, x, depth):
    """csc^n x for n >= 3, by the reduction formula, down to csc x or csc^2 x."""
    c, rest = f.as_independent(x, as_Add=False)
    if rest.is_Pow and isinstance(rest.base, sp.sin) and rest.exp.is_Integer and rest.exp <= -3:
        rest = sp.csc(rest.base.args[0])**-rest.exp
    if not (rest.is_Pow and isinstance(rest.base, sp.csc) and rest.base.args[0] == x and rest.exp.is_Integer and rest.exp >= 3):
        return None
    n = int(rest.exp)
    csc, cot = sp.csc(x), sp.cot(x)
    def F(m):
        if m == 1:
            return sp.log(sp.Abs(csc - cot))
        if m == 2:
            return -cot
        return -csc**(m - 2) * cot / (m - 1) + sp.Rational(m - 2, m - 1) * F(m - 2)
    rows = [node('Integrating $\\csc^{n-2} x \\cdot \\csc^2 x$ by parts (with $u = \\csc^{n-2} x$, $dv = \\csc^2 x\\,dx$) and writing '
                 '$\\cot^2 x = \\csc^2 x - 1$ gives the reduction formula $\\int \\csc^n x\\,dx = -\\frac{\\csc^{n-2} x \\cot x}{n - 1} + '
                 '\\frac{n - 2}{n - 1} \\int \\csc^{n-2} x\\,dx$')]
    m = n
    while m >= 3:
        rows.append(node('With $n = %d$: $\\int \\csc^{%d} x\\,dx = %s + %s \\int %s\\,dx$' % (
            m, m, L(-csc**(m - 2) * cot / (m - 1)), L(sp.Rational(m - 2, m - 1)), L(csc**(m - 2)))))
        m -= 2
    rows.append(node('$\\int \\csc x\\,dx = \\ln\\left|\\csc x - \\cot x\\right|$' if m == 1 else '$\\int \\csc^2 x\\,dx = -\\cot x$'))
    G = sp.expand(c * F(n))
    if not same(sp.diff(G, x), f):
        return None
    return rows + [node('Put it together: $%s = %s$' % (ig(f, x), L(G)))], G


def tan_sub(f, x, depth):
    """A rational function of sin x and cos x that does not change when both change sign: t = tan x."""
    if not f.has(sp.sin, sp.cos) or any(u.args[0] != x for u in f.atoms(sp.sin, sp.cos)):
        return None
    t, c = sp.Symbol('t'), sp.Symbol('c', positive=True)
    g = sp.cancel(f.subs(sp.sin(x), t * c).subs(sp.cos(x), c))
    if g.has(x) or sp.simplify(g - g.subs(c, -c)) != 0:
        return None
    h = sp.factor(sp.cancel(sp.cancel(g.subs(c, sp.sqrt(1 / (1 + t**2)))) / (1 + t**2)))
    if not h.is_rational_function(t):
        return None
    ns, H = inner(h, t, depth)
    if ns is None:
        return None
    G = H.subs(t, sp.tan(x))
    if not same(sp.diff(G, x), f):
        return None
    return [node('Substitute $t = \\tan %s$, so $\\sin^2 %s = \\frac{t^2}{1 + t^2}$, $\\cos^2 %s = \\frac{1}{1 + t^2}$ and $d%s = \\frac{dt}{1 + t^2}$: '
                 'the integral becomes $\\int %s\\,dt$' % (L(x), L(x), L(x), L(x), L(h)), ns),
            node('Put back $t = \\tan %s$: $%s = %s$' % (L(x), ig(f, x), L(G)))], G


def two_roots(f, x, depth):
    """sqrt((a - x)/(a + x)) and sqrt((a + x)/(a - x)): multiply top and bottom so that only sqrt(a^2 - x^2) is left."""
    c, rest = f.as_independent(x, as_Add=False)
    q = sp.cancel(rest**2)
    num, den = sp.fraction(q)
    a = sp.simplify((num + den) / 2)
    if a.has(x) or sp.expand(num - den) not in (2 * x, -2 * x) or not a.is_positive:
        return None
    s = 1 if sp.expand(num - den) == 2 * x else -1
    R = sp.sqrt(a**2 - x**2)
    G = c * (a * sp.asin(x / a) - s * R)
    if not same(sp.diff(G, x).subs(x, x * a / 4), f.subs(x, x * a / 4)):
        return None
    return [node('For $-%s < %s < %s$, multiply top and bottom by $\\sqrt{%s}$: $%s = \\frac{%s}{%s}$' % (L(a), L(x), L(a), L(num), L(rest), L(num), L(R))),
            node('Integrate the two parts', [node('$\\int \\frac{%s}{%s}\\,d%s = %s$' % (L(a), L(R), L(x), L(a * sp.asin(x / a)))),
                                             node('$\\int \\frac{%s}{%s}\\,d%s = %s$' % (L(s * x), L(R), L(x), L(-s * R)))]),
            node('Together: $%s = %s$' % (ig(f, x), L(G)))], G


def multiple_angle(f, x, depth):
    """Functions of m x only: u = m x."""
    us = {t.args[0] for t in f.atoms(sp.sin, sp.cos, sp.tan)}
    if len(us) != 1 or not (m := us.pop() / x).is_Rational or m == 1:
        return None
    u = sp.Symbol('u')
    g = f.subs(x, u / m) / m
    if len(g.atoms(sp.sin, sp.cos, sp.tan)) == 0:
        return None
    ns, G = inner(g, u, depth)
    if ns is None:
        return None
    G = G.subs(u, m * x)
    return [node('Substitute $u = %s$, so $d%s = \\frac{du}{%s}$: the integral becomes $\\int %s\\,du$' % (L(m * x), L(x), L(m), L(g)), ns),
            node('Put back $u = %s$: $%s = %s$' % (L(m * x), ig(f, x), L(G)))], G


def over_quadratic(f, x, depth):
    """(p x + q)/(a x^2 + b x + c) without real roots: the derivative of the bottom, and an arctangent."""
    k, g = f.as_independent(x, as_Add=False)
    num, den = sp.fraction(sp.together(g))
    if not (num.is_polynomial(x) and den.is_polynomial(x)) or sp.degree(den, x) != 2 or sp.degree(num, x) != 1:
        return None
    a, b, c = sp.Poly(den, x).all_coeffs()
    p, q = sp.Poly(num, x).all_coeffs()
    D = sp.simplify(4 * a * c - b**2)
    if not (D.is_positive and a.is_positive):
        return None
    m, r = p / (2 * a), sp.simplify(q - p * b / (2 * a))
    A = m * sp.log(den)
    B = sp.simplify(2 * r / sp.sqrt(D)) * sp.atan(sp.simplify((2 * a * x + b) / sp.sqrt(D)))
    G = k * (A + B)
    if not same(sp.diff(G, x), f):
        return None
    ns = [node('Write the top with the derivative of the bottom, $%s = %s\\left(%s\\right) %s$' % (
              L(num), '' if m == 1 else L(m), L(2 * a * x + b), ('' if L(r).startswith('-') else '+ ') + L(r) if r != 0 else '')),
          node('$\\int %s\\,d%s = %s$' % (L(m * (2 * a * x + b) / den), L(x), L(A)))]
    if r != 0:
        ns.append(node('Complete the square, $%s = %s$: $\\int %s\\,d%s = %s$' % (L(den), L(a * (x + b / (2 * a))**2 + D / (4 * a)), L(r / den), L(x), L(B))))
    return ns + [node('Together: $%s = %s$' % (ig(f, x), L(G)))], G


def fractions(f, x, depth):
    """A rational function whose denominator factors with whole numbers, as x^4 + 4 = (x^2 - 2x + 2)(x^2 + 2x + 2)."""
    if not f.is_rational_function(x):
        return None
    A, den = sp.apart(sp.together(f), x), sp.fraction(sp.together(f))[1]
    if len(sp.Add.make_args(A)) < 2:
        return None
    rows, G = [], 0
    for t in sp.Add.make_args(A):
        ns, T = inner(t, x, depth)
        if ns is None:
            return None
        rows.append(node('$%s = %s$' % (ig(t, x), L(T)), ns))
        G += T
    by = '' if L(den) == L(sp.factor(den)) else 'The denominator factors, $%s = %s$. ' % (L(den), L(sp.factor(den)))
    return [node(by + 'Split into partial fractions: $%s = %s$' % (L(f), L(A))),
            node('Integrate term by term', rows), node('Together: $%s = %s$' % (ig(f, x), L(G)))], G


def sec_sub(f, x, depth):
    """sqrt(x^2 - a^2): SymPy's steps name the wrong range here."""
    if any(q.exp.is_Rational and q.exp.q == 2 and q.base.is_polynomial(x) and sp.degree(q.base, x) == 2 and q.base.subs(x, 0).is_negative and sp.LC(q.base, x).is_positive for q in f.atoms(sp.Pow) if q.base.has(x)):
        return root_sub(f, x, depth) or trig_sub(f, x, depth)
    return None


def split_first(f, x, depth):
    """Partial fractions as they are written by hand, when the denominator has different factors; SymPy's steps may split off half-way."""
    if not f.is_rational_function(x) or len([q for q, _ in sp.factor_list(sp.fraction(sp.together(f))[1], x)[1] if q.has(x)]) < 2:
        return None
    return fractions(f, x, depth)


BEFORE = [sec_sub, split_first, product_to_sum, sec_power, csc_power, parts_loop]       # tried before SymPy's rules: shorter than what they give
AFTER = [pythagoras, tan_sub, weierstrass, root_sub, two_roots, over_quadratic, fractions, multiple_angle, radicals, square_first, trig_sub]            # tried when SymPy's rules give nothing

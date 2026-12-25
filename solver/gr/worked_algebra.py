"""Worked steps for factor, expand and simplify.

As elsewhere, each route works out its own result and is shown only when that result is the checked answer.
"""
from functools import reduce
from itertools import combinations

import sympy as sp

from .fns import to_sympy
from .worked import L, node


def poly_in(e):
    syms = sorted(e.free_symbols, key=str)
    return syms if syms and e.is_polynomial(*syms) else None


# --- factoring

def mroot(t, n):
    """The n-th root of a monomial c x^a y^b ... when it is one again (c > 0 rational), else None."""
    c, m = t.as_coeff_Mul()
    if not (c.is_Rational and c > 0):
        return None
    p, ok1 = sp.integer_nthroot(int(c.p), n)
    q, ok2 = sp.integer_nthroot(int(c.q), n)
    if not (ok1 and ok2):
        return None
    out = sp.Rational(p, q)
    for b, k in m.as_powers_dict().items():
        if b == 1:
            continue
        if not (b.is_Symbol and k.is_Integer and k % n == 0):
            return None
        out *= b**(k // n)
    return out


def two_terms(Q):
    t = sp.Add.make_args(Q)
    if len(t) != 2:
        return None
    return sorted(t, key=lambda u: u.could_extract_minus_sign())   # positive term first


def squares(Q):
    t = two_terms(Q)
    if not t or not t[1].could_extract_minus_sign() or t[0].could_extract_minus_sign():
        return None
    A, B = mroot(t[0], 2), mroot(-t[1], 2)
    if A is None or B is None:
        return None
    return ('A difference of squares, $A^2 - B^2 = (A - B)(A + B)$ with $A = %s$, $B = %s$' % (L(A), L(B)),
            [sp.expand(A - B), sp.expand(A + B)])


def cubes(Q):
    t = two_terms(Q)
    if not t or t[0].could_extract_minus_sign():
        return None
    A = mroot(t[0], 3)
    neg = t[1].could_extract_minus_sign()
    B = mroot(-t[1] if neg else t[1], 3)
    if A is None or B is None:
        return None
    if neg:
        return ('A difference of cubes, $A^3 - B^3 = (A - B)(A^2 + AB + B^2)$ with $A = %s$, $B = %s$' % (L(A), L(B)),
                [sp.expand(A - B), sp.expand(A**2 + A * B + B**2)])
    return ('A sum of cubes, $A^3 + B^3 = (A + B)(A^2 - AB + B^2)$ with $A = %s$, $B = %s$' % (L(A), L(B)),
            [sp.expand(A + B), sp.expand(A**2 - A * B + B**2)])


def square_trinomial(Q):
    t = Q.as_ordered_terms()
    if len(t) != 3:
        return None
    for i, j in ((0, 1), (0, 2), (1, 2)):
        A, B = mroot(t[i], 2), mroot(t[j], 2)
        if A is None or B is None:
            continue
        mid = t[3 - i - j]
        for s in (1, -1):
            if sp.expand(mid - 2 * s * A * B) == 0:
                S = sp.expand(A + s * B)
                return ('A perfect square, $A^2 %s 2AB + B^2 = (A %s B)^2$ with $A = %s$, $B = %s$' % (
                    '+' if s > 0 else '-', '+' if s > 0 else '-', L(A), L(B)), [S, S])
    return None


def square_minus_square(Q):
    """Three terms that make a perfect square, and a fourth that is minus a square: (A ± B)^2 - C^2."""
    t = sp.Add.make_args(Q)
    if len(t) != 4:
        return None
    for three in combinations(t, 3):
        r = square_trinomial(sp.Add(*three))
        rest = [u for u in t if u not in three]
        if not r or len(rest) != 1 or not rest[0].could_extract_minus_sign():
            continue
        C = mroot(-rest[0], 2)
        if C is None:
            continue
        S = r[1][0]
        return ('Group three terms into a square: $%s = \\left(%s\\right)^2$, so the whole is a difference of squares $\\left(%s\\right)^2 - %s$' % (
            L(sp.Add(*three)), L(S), L(S), L(C**2)), [sp.expand(S - C), sp.expand(S + C)])
    return None


def grouping(Q):
    t = Q.as_ordered_terms()
    if len(t) != 4:
        return None
    for pair in ((t[1],), (t[2],), (t[3],)):
        g1 = (t[0], pair[0])
        g2 = tuple(u for u in t[1:] if u is not pair[0])
        parts = []
        for g in (g1, g2):
            c = reduce(sp.gcd, g)
            if g[0].could_extract_minus_sign() and g is g2:
                c = -c
            parts.append((c, sp.expand(sp.Add(*g) / c)))
        (c1, R1), (c2, R2) = parts
        if R1.is_number or R2.is_number:
            continue
        if sp.expand(R1 - R2) == 0:
            pass
        elif sp.expand(R1 + R2) == 0:
            c2, R2 = -c2, R1
        else:
            continue
        text = 'Group the terms in pairs: $%s = %s\\left(%s\\right) + %s\\left(%s\\right)$, and take out $%s$' % (
            L(Q), L(c1), L(R1), L(c2), L(R1), L(R1))
        text = text.replace('+ -', '- ').replace('+ 1\\left', '+ \\left').replace('- 1\\left', '- \\left').replace('= 1\\left', '= \\left')
        return text, [sp.expand(c1 + c2), R1]
    return None


def biquadratic(Q):
    syms = poly_in(Q)
    if not syms or len(syms) != 1:
        return None
    x = syms[0]
    P = sp.Poly(Q, x)
    if P.degree() != 4 or any(P.coeff_monomial(x**k) != 0 for k in (1, 3)) or P.LC() != 1:
        return None
    p, q = P.coeff_monomial(x**2), P.coeff_monomial(1)
    u = sp.Symbol('u')
    U = sp.factor_list(u**2 + p * u + q)[1]
    if len(U) > 1 or U and U[0][1] > 1:
        fs = [sp.expand(f.subs(u, x**2)) for f, k in U for _ in range(k)]
        return ('Put $u = %s^2$: $u^2 %s u %s = %s$' % (L(x), sp.latex(p) if p.could_extract_minus_sign() else '+ ' + L(p),
                                                       L(q) if q.could_extract_minus_sign() else '+ ' + L(q), L(sp.Mul(*[f for f, k in U for _ in range(k)]))), fs)
    r = mroot(q, 2) if q.is_Rational and q > 0 else None
    if r is None:
        return None
    m2 = 2 * r - p
    m = mroot(m2 * x**2, 2) if m2.is_Rational and m2 > 0 else None
    if m is None:
        return None
    S = x**2 + r
    return ('Add and subtract $%s$ to make a square: $%s = \\left(%s\\right)^2 - %s$, a difference of squares' % (
        L(m**2), L(Q), L(S), L(m**2)), [sp.expand(S - m), sp.expand(S + m)])


def quadratic(Q):
    syms = poly_in(Q)
    if not syms or len(syms) != 1:
        return None
    x = syms[0]
    P = sp.Poly(Q, x)
    if P.degree() != 2:
        return None
    a, b, c = P.all_coeffs()
    D = b**2 - 4 * a * c
    if not D.is_Rational:
        return None
    if D < 0 or mroot(D, 2) is None:
        return None
    d = mroot(D, 2)
    r1, r2 = (-b - d) / (2 * a), (-b + d) / (2 * a)
    fs = [sp.expand(sp.denom(r) * x - sp.numer(r)) for r in (r1, r2)]
    k = sp.simplify(a / (sp.denom(r1) * sp.denom(r2)))
    if k != 1:
        fs = [k] + fs
    return ('A quadratic: $b^2 - 4ac = %s = %s^2$, so the roots $\\frac{-b \\pm %s}{2a}$ are $%s$ and $%s$' % (
        L(D), L(d), L(d), L(r1), L(r2)), fs)


def rational_root(Q):
    syms = poly_in(Q)
    if not syms or len(syms) != 1:
        return None
    x = syms[0]
    P = sp.Poly(Q, x)
    if P.degree() < 3 or not all(c.is_Integer for c in P.all_coeffs()):
        return None
    a0, an = int(P.all_coeffs()[-1]), int(P.LC())
    if a0 == 0:
        return None
    for p in sorted(sp.divisors(abs(a0))):
        for q in sorted(sp.divisors(abs(an))):
            for s in (1, -1):
                r = sp.Rational(s * p, q)
                if P.eval(r) == 0:
                    f = sp.denom(r) * x - sp.numer(r)
                    S, R = sp.div(P, sp.Poly(f, x))
                    if not R.is_zero:
                        continue
                    return ('Try the rational roots $\\pm\\frac{p}{q}$, with $p$ dividing $%s$ and $q$ dividing $%s$: $%s$ is a root, so $%s$ is a factor; dividing by it leaves $%s$' % (
                        L(abs(a0)), L(abs(an)), L(r), L(f), L(S.as_expr())), [f, S.as_expr()])
    return None


PATTERNS = (squares, cubes, square_trinomial, square_minus_square, grouping, biquadratic, quadratic, rational_root)


def irreducible(f):
    syms = poly_in(f)
    if not syms:
        return True
    try:
        return sp.Poly(f, *syms).is_irreducible
    except Exception:
        return False


def split(Q, depth=0):
    """(nodes, factors) for Q, or None when some factor cannot be split by the patterns but is not irreducible."""
    if depth > 8:
        return None
    Q = sp.expand(Q)
    if Q.is_number:
        return [], [Q]
    terms = sp.Add.make_args(Q)
    g = reduce(sp.gcd, terms) if len(terms) > 1 else sp.Integer(1)
    if terms[0].could_extract_minus_sign() and len(terms) > 1 and all(u.could_extract_minus_sign() for u in terms):
        g = -g
    ns, fs = [], []
    if g != 1 and len(terms) > 1:
        rest = sp.expand(Q / g)
        ns.append(node('Take out the common factor $%s$: $%s = %s\\left(%s\\right)$' % (L(g), L(Q), L(g), L(rest))))
        c, m = g.as_coeff_Mul()
        fs += [c] if c != 1 else []
        for b, k in m.as_powers_dict().items():
            if b != 1:
                fs += [b] * int(k)
        Q = rest
    if irreducible(Q):
        return ns, fs + [Q]
    for pat in PATTERNS:
        r = pat(Q)
        if not r:
            continue
        text, parts = r
        if sp.expand(sp.Mul(*parts) - Q) != 0:
            continue
        ns.append(node(text + ': $%s = %s$' % (L(Q), ' '.join('\\left(%s\\right)' % L(u) if not u.is_number else L(u) for u in parts))))
        done = {}
        for u in parts:
            if u.is_number:
                fs.append(u)
                continue
            if u in done:
                fs += done[u]
                continue
            sub = split(u, depth + 1)
            if sub is None:
                return None
            if sub[0]:
                ns.append(node('Then factor $%s$%s' % (L(u), ' (both times)' if parts.count(u) > 1 else ''), sub[0]))
            fs += sub[1]
            done[u] = sub[1]
        return ns, fs
    return None


def tidy_product(fs):
    """Collect equal factors into powers."""
    num = sp.Mul(*[f for f in fs if f.is_number])
    out = {}
    for f in fs:
        if f.is_number:
            continue
        if f.could_extract_minus_sign() and sp.expand(-f) in out:
            num, f = -num, sp.expand(-f)
        out[f] = out.get(f, 0) + 1
    return sp.Mul(num, *[f**k for f, k in out.items()], evaluate=True)


def factor_steps(p, a):
    e = to_sympy(p.data['e'])
    if not poly_in(e):
        return None
    r = split(e)
    if not r or not r[0]:
        return None
    ns, fs = r
    res = tidy_product(fs)
    if sp.expand(res - e) != 0 or sp.expand(res - a.value) != 0:
        return None
    mine = sorted((sp.expand(f) for f, k in sp.factor_list(res)[1]), key=str)
    theirs = sorted((sp.expand(f) for f, k in sp.factor_list(a.value)[1]), key=str)
    if len(mine) != len(theirs):
        return None
    return ns + [node('So $%s = %s$' % (L(e), L(res)))]


# --- expanding

def binom_nodes(base, n):
    t = base.as_ordered_terms()
    if len(t) == 2 and n.is_Integer and 2 <= n <= 8:
        A, B = t
        res = sp.expand(base**n)
        row = ', '.join(str(sp.binomial(n, k)) for k in range(n + 1))
        return [node('By the binomial theorem, $(A + B)^{%s} = \\sum_k \\binom{%s}{k} A^{%s-k} B^k$ with $A = %s$, $B = %s$ and coefficients %s: $%s$' % (
            n, n, n, L(A), L(B), row, L(res)))], res
    if len(t) >= 3 and n == 2:
        res = sp.expand(base**2)
        return [node('The square of a sum is the sum of the squares plus twice each product of two terms: $\\left(%s\\right)^2 = %s$' % (L(base), L(res)))], res
    if len(t) >= 2 and n.is_Integer and 3 <= n <= 4:
        sq = binom_nodes(base, sp.Integer(2))
        res = sp.expand(base**n)
        return sq[0] + [node('Multiply by $\\left(%s\\right)$ %s: $%s$' % (L(base), 'again' if n == 3 else 'twice more', L(res)))], res
    return None


def expand_steps(p, a):
    e = to_sympy(p.data['e'])
    ans = a.value
    ns = []
    if isinstance(e, (sp.sin, sp.cos)) and len(e.args) == 1:
        u = e.args[0]
        res = sp.expand(e, trig=True)
        if u.is_Add:
            rule = '\\sin(a + b) = \\sin a \\cos b + \\cos a \\sin b' if isinstance(e, sp.sin) else '\\cos(a + b) = \\cos a \\cos b - \\sin a \\sin b'
        elif u.as_coeff_Mul()[0] == 2:
            rule = '\\sin 2a = 2 \\sin a \\cos a'
            if isinstance(e, sp.cos):
                v = u / 2
                forms = [('\\cos 2a = \\cos^2 a - \\sin^2 a', sp.cos(v)**2 - sp.sin(v)**2),
                         ('\\cos 2a = 2\\cos^2 a - 1', 2 * sp.cos(v)**2 - 1), ('\\cos 2a = 1 - 2\\sin^2 a', 1 - 2 * sp.sin(v)**2)]
                rule, res = next((f for f in forms if sp.expand(f[1] - ans) == 0), forms[0])
        else:
            return None
        ns.append(node('Use $%s$: $%s$' % (rule, L(res))))
    elif isinstance(e, sp.exp) and e.args[0].is_Add:
        res = sp.Mul(*[sp.exp(t) for t in e.args[0].args], evaluate=False)
        ns.append(node('Use $e^{a + b} = e^a e^b$: $%s$' % L(res)))
        res = sp.Mul(*[sp.exp(t) for t in e.args[0].args])
    elif isinstance(e, sp.log):
        res = sp.expand_log(e, force=True)
        if res == e:
            return None
        ns.append(node('Use $\\ln(ab) = \\ln a + \\ln b$ and $\\ln a^n = n \\ln a$ (for positive values): $%s$' % L(res)))
    else:
        factors = sp.Mul.make_args(e) if e.is_Mul else [e]
        done = []
        for f in factors:
            if f.is_Pow and f.base.is_Add and f.exp.is_Integer and f.exp > 1:
                r = binom_nodes(f.base, f.exp)
                if not r:
                    return None
                ns += r[0] if len(factors) == 1 else [node('Expand $%s$' % L(f), r[0])]
                done.append(r[1])
            else:
                done.append(f)
        res = done[0]
        if len(done) > 1:
            c = [d for d in done if d.is_number]
            rest = [d for d in done if not d.is_number]
            if len(rest) == 3 and rest[0].is_Add and rest[1].is_Add:
                pass
            res = rest[0]
            for d in rest[1:]:
                new = sp.expand(res * d)
                A, B = sp.Add.make_args(res), sp.Add.make_args(d)
                if len(A) == 2 and len(B) == 2 and sp.expand(A[0] - B[0]) == 0 and sp.expand(A[1] + B[1]) == 0 or \
                        len(A) == 2 and len(B) == 2 and sp.expand(A[1] - B[1]) == 0 and sp.expand(A[0] + B[0]) == 0:
                    how = 'a difference of squares'
                else:
                    how = 'each term by each term'
                br = lambda u: '\\left(%s\\right)' % L(u) if u.is_Add else L(u)
                ns.append(node('Multiply $%s%s$, %s: $%s$' % (br(res), br(d), how, L(new))))
                res = new
            for k in c:
                res = sp.expand(k * res)
            if c:
                ns.append(node('Multiply by $%s$: $%s$' % (L(sp.Mul(*c)), L(res))))
        res = sp.expand(res)
    if not ns or sp.expand(res - ans) != 0:
        return None
    return ns


# --- simplifying

def rational(e):
    if e.atoms(sp.Function) or not e.free_symbols or not e.is_rational_function(*e.free_symbols):
        return None
    ns = []
    if e.is_Add and any(sp.fraction(t)[1] != 1 for t in e.args) or any(sp.fraction(t)[1] != 1 for t in sp.preorder_traversal(sp.fraction(e)[0]) if t.is_Pow and t.exp.is_negative) or \
            any(t.is_Pow and t.exp.is_negative for t in sp.preorder_traversal(sp.fraction(e)[1])):
        t = sp.together(e)
        num, den = sp.fraction(t)
        num, den = sp.expand(num), sp.expand(den) if not den.is_Mul else den
        ns.append(node('Put everything over one denominator: $%s$' % L(sp.Mul(num, sp.Pow(den, -1, evaluate=False), evaluate=False))))
    num, den = sp.fraction(e if not e.is_Add else sp.together(e))
    num, den = sp.expand(num), sp.expand(den)
    g = sp.gcd(num, den)
    fn, fd = sp.factor(num), sp.factor(den)
    if g != 1 and not g.is_number:
        ns.append(node('Factor the numerator and the denominator: $\\frac{%s}{%s}$' % (L(fn), L(fd))))
        res = sp.cancel(num / den)
        ns.append(node('Cancel the common factor $%s$ (where it is not zero): $%s$' % (L(sp.factor(g)), L(res))))
    else:
        res = sp.cancel(num / den)
    return ns, res


W = sp.Wild('W')
C = sp.Wild('C', properties=[lambda t: t.is_number])


def rw(e, f, g):
    """Replace every f(arg) pattern: f is a predicate on subexpressions, g builds the replacement."""
    return e.replace(f, g)


def isq(fn):
    return lambda t: t.is_Pow and t.exp == 2 and isinstance(t.base, fn)


RULES = [
    ('Write $\\tan$ and $\\cot$ with $\\sin$ and $\\cos$', lambda e: rw(e, lambda t: isinstance(t, (sp.tan, sp.cot)),
                                                                  lambda t: sp.sin(t.args[0]) / sp.cos(t.args[0]) if isinstance(t, sp.tan) else sp.cos(t.args[0]) / sp.sin(t.args[0]))),
    ('Use $\\sec^2 u = 1 + \\tan^2 u$', lambda e: rw(e, isq(sp.sec), lambda t: 1 + sp.tan(t.base.args[0])**2)),
    ('Use $\\csc^2 u = 1 + \\cot^2 u$', lambda e: rw(e, isq(sp.csc), lambda t: 1 + sp.cot(t.base.args[0])**2)),
    ('Use $\\frac{\\sin u}{\\cos u} = \\tan u$', lambda e: to_tan(e)),
    ('Use $\\sin^2 u + \\cos^2 u = 1$', lambda e: rw(e, isq(sp.sin), lambda t: 1 - sp.cos(t.base.args[0])**2)),
    ('Use $\\sin^2 u + \\cos^2 u = 1$', lambda e: rw(e, isq(sp.cos), lambda t: 1 - sp.sin(t.base.args[0])**2)),
    ('Use $\\cosh^2 u - \\sinh^2 u = 1$', lambda e: rw(e, isq(sp.sinh), lambda t: sp.cosh(t.base.args[0])**2 - 1)),
    ('Use the double-angle formulas $\\sin 2u = 2\\sin u\\cos u$, $\\cos 2u = 1 - 2\\sin^2 u$',
     lambda e: rw(e, lambda t: isinstance(t, (sp.sin, sp.cos)) and t.args[0].as_coeff_Mul()[0] == 2,
                  lambda t: 2 * sp.sin(half(t.args[0])) * sp.cos(half(t.args[0])) if isinstance(t, sp.sin) else 1 - 2 * sp.sin(half(t.args[0]))**2)),
    ('Use $2\\sin u\\cos u = \\sin 2u$', lambda e: twosc(e)),
    ('Write $\\cosh$ and $\\sinh$ with exponentials', lambda e: e.rewrite(sp.exp) if e.has(sp.cosh, sp.sinh) else e),
    ('Use $e^{c \\ln u} = u^c$', lambda e: rw(e, lambda t: isinstance(t, sp.exp) and t.args[0].as_independent(sp.log)[1].func == sp.log,
                                             lambda t: t.args[0].as_independent(sp.log)[1].args[0] ** t.args[0].as_independent(sp.log)[0])),
    ('Use $\\ln(ab) = \\ln a + \\ln b$ (for positive values)', lambda e: rw(e, lambda t: isinstance(t, sp.log) and (t.args[0].is_Mul or t.args[0].is_Pow),
                                                                                 lambda t: logsplit(t.args[0]))),
    ('Use $\\Gamma(u + 1) = u\\,\\Gamma(u)$', lambda e: rw(e, lambda t: isinstance(t, sp.gamma) and t.args[0].as_coeff_Add()[0].is_Integer and t.args[0].as_coeff_Add()[0] > 0,
                                                          lambda t: down(t.args[0]) * sp.gamma(down(t.args[0])))),
    ('Use $(n + 1)! = (n + 1)\\,n!$', lambda e: rw(e, lambda t: isinstance(t, sp.factorial) and t.args[0].as_coeff_Add()[0].is_Integer and t.args[0].as_coeff_Add()[0] > 0,
                                                  lambda t: t.args[0] * sp.factorial(down(t.args[0])))),
    ('Factor', lambda e: sp.factor(e)),
    ('Use $\\sin^2 u + \\cos^2 u = 1$', lambda e: pyth_sum(e)),
    ('Use $\\cos^2 u - \\sin^2 u = \\cos 2u$', lambda e: cos2(e)),
    ('Cancel common factors', lambda e: sp.cancel(e)),
    ('Expand', lambda e: sp.expand(e)),
]


def logsplit(a):
    """ln of a product or power as a sum of logarithms."""
    if a.is_Mul:
        return sp.Add(*[logsplit(u) for u in a.args])
    if a.is_Pow and a.exp.is_number:
        return sp.Mul(a.exp, sp.log(a.base))
    return sp.log(a)


def to_tan(e):
    for u in angles(e):
        e = e.subs(sp.sin(u) / sp.cos(u), sp.tan(u))
    return e


def angles(e):
    return {t.args[0] for t in e.atoms(sp.sin, sp.cos)}


def pyth_sum(e):
    """Replace a whole factor sin^2 u + cos^2 u by 1."""
    for u in angles(e):
        e = e.replace(lambda t: t.is_Add and sp.expand(t - sp.sin(u)**2 - sp.cos(u)**2) == 0, lambda t: sp.Integer(1))
    return e


def cos2(e):
    """cos^2 u - sin^2 u = cos 2u, in a factor (cos u - sin u)(cos u + sin u) or in a sum."""
    for u in angles(e):
        target = sp.cos(u)**2 - sp.sin(u)**2
        e = e.replace(lambda t: (t.is_Mul or t.is_Add) and sp.expand(t - target) == 0, lambda t: sp.cos(2 * u))
        e = e.replace(lambda t: (t.is_Mul or t.is_Add) and sp.expand(t + target) == 0, lambda t: -sp.cos(2 * u))
    return e


def down(a):
    """a - 1, written plainly even when nothing is evaluated."""
    c, m = a.as_coeff_Add()
    return m if c == 1 else sp.Add(m, sp.Integer(int(c) - 1))


def half(a):
    c, m = a.as_coeff_Mul()
    return m if c == 2 else c / 2 * m


PLAIN = {f for t, f in RULES if t in ('Factor', 'Cancel common factors', 'Expand') or f.__code__.co_names[-1:] in (('pyth_sum',), ('cos2',))}


def twosc(e):
    def f(t):
        if not t.is_Mul:
            return False
        s = [u for u in t.args if isinstance(u, sp.sin)]
        c = [u for u in t.args if isinstance(u, sp.cos)]
        return any(a.args[0] == b.args[0] for a in s for b in c) and t.as_coeff_Mul()[0] % 2 == 0

    def g(t):
        k, rest = t.as_coeff_Mul()
        for a in [u for u in t.args if isinstance(u, sp.sin)]:
            b = sp.cos(a.args[0])
            if b in t.args:
                return sp.Integer(k) / 2 * sp.sin(sp.Mul(2, a.args[0])) * (rest / (a * b))
        return t
    return e.replace(f, g)


def goal(c, ans):
    try:
        return c == ans or sp.expand(c - ans) == 0 and sp.count_ops(c) <= sp.count_ops(ans) + 2
    except Exception:
        return False


def search(e, ans, depth=3):
    """Shortest chain of named rules from e to the answer (breadth first)."""
    seen, level = {e}, [(e, [])]
    for _ in range(depth):
        nxt = []
        for x, path in level:
            for text, f in RULES:
                try:
                    y = f(x)
                except Exception:
                    continue
                if y == x or y in seen:
                    continue
                seen.add(y)
                p2 = path + [(text, f, y)]
                if goal(y, ans):
                    return p2
                if sp.count_ops(y) < 60:
                    nxt.append((y, p2))
        level = nxt[:400]
    return None


def simplify_steps(p, a):
    e, ans = to_sympy(p.data['e']), a.value
    if e == ans:
        return None
    r = rational(e)
    if r and r[0] and sp.expand(r[1] - ans) == 0:
        if L(r[1]) != L(ans):
            r[0].append(node('So it equals $%s$' % L(ans)))
        return r[0]
    path = search(e, ans)
    if not path:
        return None
    ns, x = [], e
    for text, f, y in path:
        mid = None
        if f not in PLAIN:                      # show the identity put in, before it cancels
            try:
                with sp.evaluate(False):
                    mid = f(x)
                mid = L(mid) if L(mid) not in (L(x), L(y)) else None
            except Exception:
                mid = None
        ns.append(node('%s: $%s%s$' % (text, mid + ' = ' if mid else '', L(y))))
        x = y
    return ns

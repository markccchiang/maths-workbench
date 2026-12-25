"""Derivatives beyond diff(f, x, n): at a point, of a curve given by a parameter or by an equation, and the n-th
derivative for every n.

    diff(f, x, n, p)  or  diff(f, x, n) for x = p     the n-th derivative at x = p
    diff([x(t), y(t)], t, n)                           d^n y / dx^n of the curve x = x(t), y = y(t), in t
    diff([x(t), y(t)], t, n, t0)                       the same at t = t0
    diff(F = G, x, n)                                  y^(n) where y = y(x) is given by the equation (x and y may swap)
    diff(F = G, x, n, [x0, y0])                        the same at a point of the curve
    diff(f, x, n) with n a letter                      the n-th derivative for every n, from the rules for powers of
                                                       a x + b, e^(a x), c^x, sin, cos and ln, partial fractions,
                                                       products of sines and cosines as sums, and Leibniz's rule for a
                                                       polynomial times one of these
    diff(f, x, y), diff(f, x, y, y), ...               a mixed partial derivative: by x, then by y, ...
    diff(f, x, y) for x = 1, y = 2                     the same at a point
    diff(f, [x, y]), diff(f, [x, y], n)                the total differential df, or d^n f, in dx, dy, ...
    diff(f, [x, y], n, [x0, y0])                       the same at a point (or for x = x0, y = y0)

The check does not use the formulas. At a point it differentiates f numerically. For a curve given by a parameter it
takes the Taylor coefficients of x(t) and y(t) numerically, inverts the series of x and puts it into that of y, so
d^n y/dx^n is n! times a coefficient. A mixed partial derivative is found numerically in every variable at once, and
d^n f as the n-th derivative of f(x + t dx, y + t dy) in t at t = 0. For an equation it finds points of the curve numerically, follows y(x) near them
by solving the equation again, and differentiates that numerically. A formula for every n is compared with numerical
derivatives for seven values of n."""
import random
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import build
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, settle, split_conditions
from ..sample import values
from ..worked import L, node
from .integral import FAIL, _commas, _conditions, _num, tex

USE = ('please type diff(f, x, n, p) for the n-th derivative at x = p, diff([x(t), y(t)], t, n) for a curve given by a '
       'parameter, diff(F = G, x, n) for y(x) given by an equation, or diff(f, x, n) with the letter n for every n')
HEAD = re.compile(r'\s*(?:diff|derivative|differentiate)\s*\((.*)\)\s*$', re.S | re.I)
EQ = re.compile(r'(?<![<>=!])=(?!=)')


class Cannot(Exception):
    pass


def variable(t):
    """The variables of diff(f, x, ...): (x,), (x, y) for diff(f, x, y) and diff(f, [x, y]); () if none."""
    m = HEAD.match(split_conditions(t)[0])
    P = _commas(m[1]) if m else []
    if len(P) < 2:
        return ()
    if P[1].strip().startswith('['):
        return tuple(q.strip() for q in _commas(P[1].strip()[1:-1]))
    if mixed(P):
        return tuple(dict.fromkeys(q.strip() for q in P[1:]))
    return (P[1].strip(),)


NAME = re.compile(r'\s*[A-Za-z]\w*\s*')


def mixed(P):
    """diff(f, x, y, ...): every argument after f a letter in f, and none after the first n, m or k (diff(f, x, n) is
    the n-th derivative for every n)."""
    have = set(re.findall(r'[A-Za-z]\w*', P[0])) if P else set()
    return len(P) >= 3 and all(NAME.fullmatch(q) for q in P[1:]) and all(q.strip() in have and q.strip() not in ('n', 'm', 'k') for q in P[2:])


def points_of(words, names):
    """'x = 1, y = 2, a > 0': ({'x': '1', 'y': '2'}, 'a > 0') for the names x and y."""
    parts = [q for q in re.split(r',|;|\band\b', words or '') if q.strip()]
    got, rest = {}, []
    for q in parts:
        g = re.fullmatch(r'\s*([A-Za-z]\w*)\s*=\s*([^=<>]+?)\s*', q)
        if g and g[1] in names and g[1] not in got:
            got[g[1]] = g[2]
        else:
            rest.append(q)
    return got, ','.join(rest)


def point_of(words, v):
    """'x = 3, a > 1': ('3', 'a > 1') when v is x."""
    parts = [q for q in re.split(r',|;|\band\b', words or '') if q.strip()]
    for q in parts:
        g = re.fullmatch(r'\s*([A-Za-z]\w*)\s*=\s*([^=<>]+?)\s*', q)
        if g and g[1] == v:
            return g[2], ','.join(z for z in parts if z is not q)
    return None, words


def ours(t):
    """True when diff(...) asks for one of the kinds here, so that the plain diff(f, x, n) leaves it alone."""
    body, words = split_conditions(t)
    m = HEAD.match(body)
    if not m or is_latex(body):
        return False
    P = _commas(m[1])
    if len(P) < 2:
        return False
    if P[1].strip().startswith('[') or mixed(P):
        return True
    if P[0].strip().startswith('[') or EQ.search(P[0]) or len(P) == 4:
        return True
    if len(P) == 3 and not re.fullmatch(r'\s*\d+\s*', P[2]):
        return True
    return point_of(words, P[1].strip())[0] is not None


def read(t):
    if not ours(t):
        return None
    body, words = split_conditions(t)
    P = _commas(HEAD.match(body)[1])
    if P[1].strip().startswith('[') or mixed(P):
        return several(P, words, t)
    if len(P) > 4:
        raise Bad(USE)
    point = P[3] if len(P) == 4 else None
    q, rest = point_of(words, P[1].strip())
    if q is not None:
        point, words = q, rest
    x = plain.read(P[1])
    if not x.is_Symbol:
        raise Bad('the variable must be a letter')
    n = plain.read(P[2]) if len(P) > 2 else sp.Integer(1)
    first = P[0].strip()
    cs, whole = _conditions(words)
    if first.startswith('['):
        C = _commas(first[1:-1]) if first.endswith(']') else []
        if len(C) != 2:
            raise Bad('please type the curve as [x(t), y(t)]')
        parts, kind = [plain.read(q) for q in C], 'param'
    elif EQ.search(first):
        lhs, rhs = EQ.split(first, 1)
        parts, kind = [plain.read(lhs) - plain.read(rhs), plain.read(lhs), plain.read(rhs)], 'implicit'
    else:
        parts, kind = [plain.read(first)], 'at' if point is not None else 'general'
    if kind == 'general':
        if not (n.is_Symbol and n.name in 'mnk'):
            raise Bad('for the n-th derivative type the order as the letter n, m or k')
    elif not (n.is_Integer and 1 <= n <= (12 if kind == 'at' else 6)):
        raise Bad('the order must be a whole number from 1 to %d' % (12 if kind == 'at' else 6))
    y = None
    if kind == 'implicit':
        if x.name not in ('x', 'y'):
            raise Bad('for an equation in x and y, differentiate by x (y is the function) or by y (x is the function)')
        y = sp.Symbol('y' if x.name == 'x' else 'x')
    pt = None
    if point is not None:
        if kind == 'implicit':
            Q = _commas(point.strip()[1:-1]) if point.strip().startswith('[') else []
            if len(Q) != 2:
                raise Bad('please type the point of the curve as [x0, y0]')
            pt = [plain.read(q) for q in Q]
            if x.name == 'y':
                pt = pt[::-1]                          # [x0, y0] as written: the variable's value first
        else:
            pt = [plain.read(point)]
    keep = {x} | ({y} if y is not None else set()) | ({n} if kind == 'general' else set())
    everything = parts + (pt or []) + [c.lhs + c.rhs for c in cs]
    new, assumed, _ = settle(everything, list(cs), set(whole), x)
    new = {s: q for s, q in new.items() if s not in keep}
    names = {s.name for s in keep}
    assumed = [c for c in assumed if not any(s.name in names for s in c.free_symbols)]
    X = sp.Symbol(x.name, real=True)
    S = {**new, x: X}
    if y is not None:
        Y = sp.Symbol(y.name, real=True)
        S[y] = Y
        y = Y
    if kind == 'general':
        N = sp.Symbol(n.name, integer=True, positive=True)
        S[n] = N
        n = N
    parts = [e.xreplace(S) for e in parts]
    pt = [e.xreplace(S) for e in pt] if pt else None
    if pt and any(X in e.free_symbols for e in pt):
        raise Bad('the point contains the variable')
    fix = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs]
    letters = [new[s] for s in sorted(new, key=str)]
    data = dict(kind=kind, parts=parts, x=X, n=n, y=y, at=pt)
    if kind == 'implicit' and pt:
        v = values(letters, fix + assumed, random.Random(1), whole={s for s in letters if s.is_integer}) if letters else {}
        on = sp.N(parts[0].subs({X: pt[0], y: pt[1]}).subs(v or {}), 20) if v is not None else 1
        if on.is_number and abs(complex(on)) > 1e-12:
            raise Bad('the point is not on the curve')
    return Problem('diffs', t, data, letters, fix, assumed)


def _d(n, v, f='y', x='x'):
    return (r'\frac{d%s}{d%s}' % (f, x)) if n == 1 else (r'\frac{d^{%s}%s}{d%s^{%s}}' % (L(n), f, x, L(n)))


def show(p):
    d = p.data
    if d['kind'] in ('mixed', 'total'):
        return several_show(d)
    x, n = d['x'], d['n']
    if d['kind'] == 'param':
        X, Y = d['parts']
        s = r'%s \text{ for } x = %s,\ y = %s' % (_d(n, x), tex(X), tex(Y))
        return s + (r' \text{ at } %s = %s' % (L(x), L(d['at'][0])) if d['at'] else '')
    if d['kind'] == 'implicit':
        s = r'%s \text{ for } %s = %s' % (_d(n, x, L(d['y']), L(x)), tex(d['parts'][1]), tex(d['parts'][2]))
        return s + (r' \text{ at } (%s, %s) = (%s, %s)' % (L(x), L(d['y']), L(d['at'][0]), L(d['at'][1])) if d['at'] else '')
    f = d['parts'][0]
    s = r'%s\left[%s\right]' % (_d(n, x, '', L(x)), tex(f))
    return s + (r' \text{ at } %s = %s' % (L(x), L(d['at'][0])) if d['at'] else '')


def neat(e):
    """The shortest of a few simplified forms, without functions that e does not have (no sinh for e^t)."""
    kinds = {type(q) for q in e.atoms(sp.Function)}
    forms = [e]
    for how in (sp.simplify, sp.factor, sp.trigsimp, sp.cancel, lambda q: sp.factor(sp.trigsimp(q)),
                lambda q: sp.fu(q) if q.has(sp.sin, sp.cos, sp.tan) else q):
        try:
            with limit(6):
                forms.append(how(e))
        except (TimeUp, sp.PolynomialError, NotImplementedError, ValueError, TypeError, AttributeError):
            continue
    forms = [q for q in forms if {type(z) for z in q.atoms(sp.Function)} <= kinds] or [e]
    return min(forms, key=lambda q: (sp.count_ops(q), len(str(q))))


def value_at(e, v, x):
    r = sp.simplify(e.subs(x, v))
    if r.has(sp.nan, sp.zoo) or not r.is_finite and r.is_finite is not None:
        try:
            with limit(10):
                r = sp.limit(e, x, v)
        except (TimeUp, NotImplementedError, ValueError):
            raise Cannot('the value at the point')
    if r.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.Limit):
        raise Cannot('the derivative is infinite at the point')
    return r


# --- at a point

def at_point(d):
    f, x, n, p0 = d['parts'][0], d['x'], int(d['n']), d['at'][0]
    D = neat(sp.diff(f, x, n))
    v = value_at(D, p0, x)
    said = [node('Differentiate%s: $%s = %s$' % (' %d times' % n if n > 1 else '', _d(n, x, '', L(x)) + r'\left[%s\right]' % L(f), L(D))),
            node('Put in $%s = %s$: $%s$' % (L(x), L(p0), L(v)))]
    return v, said


# --- by a parameter

def parametric(d):
    (X, Y), t, n = d['parts'], d['x'], int(d['n'])
    Xt, Yt = neat(sp.diff(X, t)), neat(sp.diff(Y, t))
    if Xt == 0:
        raise Cannot('x does not change')
    said = [node(r"Differentiate by $%s$: $x' = %s$, $y' = %s$" % (L(t), L(Xt), L(Yt)))]
    D = neat(Yt / Xt)
    said.append(node(r"$%s = \frac{y'}{x'} = %s$" % (_d(1, t), L(D))))
    for k in range(2, n + 1):
        Dt = sp.diff(D, t)
        D = neat(Dt / Xt)
        said.append(node(r"$%s = \frac{1}{x'}\,\frac{d}{d%s}%s = %s$" % (_d(k, t), L(t), _d(k - 1, t), L(D))))
    if d['at']:
        v = value_at(D, d['at'][0], t)
        said.append(node('Put in $%s = %s$: $%s$' % (L(t), L(d['at'][0]), L(v))))
        return v, said
    return D, said


# --- by an equation

def on_curve(e, F, x, y):
    """e made shorter where the equation F = 0 allows it: for a polynomial F, e reduced by F (ratsimpmodprime)."""
    if not F.is_polynomial(x, y):
        return e
    try:
        with limit(8):
            G = sp.expand(F * sp.denom(sp.together(F)))
            r = neat(sp.ratsimpmodprime(sp.together(e), [G], x, y))
            if sp.count_ops(r) < sp.count_ops(e):
                return r
    except Exception:
        pass
    return e


def implicit(d):
    F, x, y, n = d['parts'][0], d['x'], d['y'], int(d['n'])
    Fx, Fy = sp.diff(F, x), sp.diff(F, y)
    if Fy == 0:
        raise Cannot('the equation does not contain the function')
    yx = '%s\'' % L(y)
    said = [node(r'Differentiate both sides by $%s$, with $%s = %s(%s)$: $%s + %s\,%s = 0$' % (L(x), L(y), L(y), L(x), L(neat(Fx)), L(neat(Fy)), yx))]
    D1 = neat(-Fx / Fy)
    said.append(node('So $%s = %s$' % (yx, L(D1))))
    D = D1
    for k in range(2, n + 1):
        D = sp.cancel(sp.together(sp.diff(D, x) + sp.diff(D, y) * D1))
        if not d['at']:                                 # at a point the value is all that counts
            D = neat(D)
        shorter = on_curve(D, F, x, y) if not d['at'] else D
        prime = L(y) + "'" * k if k <= 3 else '%s^{(%d)}' % (L(y), k)
        said.append(node("Differentiate again, putting in $%s$ for $%s$: $%s = %s$" % (L(D1), yx, prime, L(D))))
        if shorter is not D:
            said.append(node('On the curve $%s = %s$ this is $%s$' % (L(d['parts'][1]), L(d['parts'][2]), L(shorter))))
            D = shorter
    if d['at']:
        x0, y0 = d['at']
        v = sp.simplify(D.subs({x: x0, y: y0}))
        if v.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
            raise Cannot('the derivative is infinite at the point')
        said.append(node('Put in $%s = %s$, $%s = %s$: $%s$' % (L(x), L(x0), L(y), L(y0), L(v))))
        return v, said
    return D, said


# --- the n-th derivative for every n

def linear(u, x):
    """(a, b) when u = a x + b with a != 0, else None."""
    P = sp.Poly(u, x) if u.is_polynomial(x) else None
    if P is None or P.degree() != 1:
        return None
    a, b = P.all_coeffs()
    return a, b


def ff(p, n):
    """p (p - 1) ... (p - n + 1) in a readable form."""
    if p.is_Integer and p < 0:
        q = -p
        return (-1)**n * sp.factorial(n + q - 1) / sp.factorial(q - 1)
    if p.is_Rational and p.q == 2 and p < 1:              # p = 1/2 - h: by 1/2 (1/2 - 1) ... = (-1)^(n-1) (2n - 3)!! / 2^n
        h = sp.Rational(1, 2) - p
        half = lambda m: (-1)**(m - 1) * sp.factorial2(2 * m - 3) / 2**m
        return sp.simplify(half(n + h) / half(h)) if h else half(n)
    if p.is_Rational and not p.is_Integer:
        return sp.gammasimp(sp.gamma(p + 1) / sp.gamma(p - n + 1))
    return sp.ff(p, n)


def one(g, x, n):
    """The n-th derivative of one simple function g: (formula in n, smallest n it holds for, rule) or None."""
    if x not in g.free_symbols:
        return sp.Integer(0), 1, r'$\frac{d^n}{dx^n}\,c = 0$ for a constant'
    c, h = g.as_independent(x, as_Add=False)
    if c != 1:
        r = one(h, x, n)
        return (c * r[0], r[1], r[2]) if r else None
    if h.is_Pow and x not in h.exp.free_symbols:
        ab = linear(h.base, x)
        if ab:
            a, _ = ab
            return ff(h.exp, n) * a**n * h.base**(h.exp - n), 1, r'$\frac{d^n}{dx^n}(ax + b)^p = p(p - 1)\cdots(p - n + 1)\,a^n (ax + b)^{p - n}$'
    if h.is_Pow and x in h.exp.free_symbols and x not in h.base.free_symbols:
        ab = linear(h.exp, x)
        if ab:
            return (ab[0] * sp.log(h.base))**n * h, 1, r'$\frac{d^n}{dx^n} c^{ax + b} = (a \ln c)^n c^{ax + b}$'
    ab = linear(h, x)
    if ab:
        return sp.Piecewise((ab[0], sp.Eq(n, 1)), (0, True)), 1, r'$\frac{d}{dx}(ax + b) = a$, with the higher derivatives 0'
    if isinstance(h, sp.exp):
        ab = linear(h.args[0], x)
        if ab:
            return ab[0]**n * h, 1, r'$\frac{d^n}{dx^n} e^{ax + b} = a^n e^{ax + b}$'
    if isinstance(h, (sp.sin, sp.cos)):
        ab = linear(h.args[0], x)
        if ab:
            return ab[0]**n * h.func(h.args[0] + n * sp.pi / 2), 1, r'$\frac{d^n}{dx^n} \sin(ax + b) = a^n \sin\left(ax + b + \frac{n\pi}{2}\right)$, and the same for $\cos$'
    if isinstance(h, sp.log):
        ab = linear(h.args[0], x)
        if ab:
            return (-1)**(n - 1) * sp.factorial(n - 1) * ab[0]**n / h.args[0]**n, 1, r'$\frac{d^n}{dx^n} \ln(ax + b) = \frac{(-1)^{n-1}(n - 1)!\,a^n}{(ax + b)^n}$'
    return exp_trig(h, x, n)


def exp_trig(h, x, n):
    """e^(a x + c) sin(b x + d) or cos: by e^((a + i b) x), (a^2 + b^2)^(n/2) e^(a x + c) sin(b x + d + n phi)."""
    if not h.is_Mul or len(h.args) != 2:
        return None
    E = [q for q in h.args if isinstance(q, sp.exp)]
    T = [q for q in h.args if isinstance(q, (sp.sin, sp.cos))]
    if len(E) != 1 or len(T) != 1:
        return None
    A, B = linear(E[0].args[0], x), linear(T[0].args[0], x)
    if not A or not B:
        return None
    a, b = A[0], B[0]
    r = sp.trigsimp(sp.sqrt(a**2 + b**2))
    phi = None
    for s in (a / r, b / r):
        if isinstance(s, (sp.cos, sp.sin)):
            q = s.args[0]
            if sp.simplify(sp.cos(q) - a / r) == 0 and sp.simplify(sp.sin(q) - b / r) == 0:
                phi = q
    phi = phi if phi is not None else sp.atan2(b, a)
    return r**n * E[0] * T[0].func(T[0].args[0] + n * phi), 1, r'$e^{ax}\sin bx$ as the imaginary part of $e^{(a + ib)x}$, whose $n$-th derivative is $(a + ib)^n e^{(a + ib)x}$, with $a + ib = \sqrt{a^2 + b^2}\,e^{i\varphi}$'


def terms(f, x):
    """f as a sum of simple functions: partial fractions, sinh and cosh by e^x, products of sines and cosines as sums."""
    from sympy.simplify.fu import TR8
    if f.has(sp.sinh, sp.cosh, sp.tanh):
        f = f.rewrite(sp.exp)
    if f.is_rational_function(x) and not f.is_polynomial(x):
        try:
            with limit(8):
                f = sp.apart(f, x)
        except (TimeUp, NotImplementedError, sp.PolynomialError):
            pass
    if f.has(sp.sin, sp.cos):
        f = TR8(sp.expand(f))
    return sp.Add.make_args(sp.expand(f, deep=False, mul=True, power_exp=False, power_base=False, log=False, multinomial=False))


def general(d):
    f, x, n = d['parts'][0], d['x'], d['n']
    out, said, low = [], [], 1
    T = terms(f, x)
    if len(T) > 1:
        said.append(node('Write the function as a sum of simple ones: $%s$' % L(sp.Add(*T))))
    for g in T:
        r = one(g, x, n)
        if r is None:
            r = leibniz(g, x, n)
        if r is None:
            raise Cannot('no rule for %s' % g)
        D, n0, rule = r
        out.append(D)
        low = max(low, n0)
        if not isinstance(rule, list):
            said.append(node('By the rule %s: $%s%s = %s$' % (rule, _d(n, x, '', L(x)), r'\left[%s\right]' % L(g), L(D))))
        else:
            said.extend(rule)
    D = sp.Add(*out)
    D = sp.Add(*[sp.factor_terms(q) for q in sp.Add.make_args(D)]) if len(out) > 1 else D
    try:
        with limit(10):
            S = neat(sp.combsimp(sp.powsimp(sp.expand_power_base(D, force=True), force=True)))
    except (TimeUp, NotImplementedError, ValueError, TypeError):
        S = D
    if S != D and sp.count_ops(S) < sp.count_ops(D):
        said.append(node('Simplify: $%s$' % L(S)))
        D = S
    return D, low, said


def leibniz(g, x, n):
    """P(x) h(x) with P a polynomial: sum over k of binomial(n, k) P^(k) h^(n - k)."""
    if not g.is_Mul:
        return None
    P = sp.Mul(*[q for q in g.args if q.is_polynomial(x)])
    h = sp.Mul(*[q for q in g.args if not q.is_polynomial(x)])
    if P == 1 or not P.has(x) or h == 1:
        return None
    r = one(h, x, n)
    if r is None:
        return None
    Dh, n0, rule = r
    deg = sp.degree(P, x)
    parts = [sp.binomial(n, k) * sp.diff(P, x, k) * Dh.subs(n, n - k) for k in range(deg + 1)]
    D = sp.Add(*parts)
    said = [node("By Leibniz's rule, $(uv)^{(n)} = \\sum_k \\binom{n}{k} u^{(k)} v^{(n-k)}$ with $u = %s$, whose derivatives after the %s are 0, and $v = %s$, by the rule %s: $%s$" % (
        L(P), {1: 'first', 2: 'second', 3: 'third'}.get(deg, '%dth' % deg), L(h), rule, L(D)))]
    return D, n0 + deg, said


# --- all kinds

def work(p):
    d = p.data
    k = d['kind']
    if k == 'at':
        return at_point(d)
    if k == 'param':
        return parametric(d)
    if k == 'implicit':
        return implicit(d)
    if k == 'mixed':
        return mixed_work(d)
    if k == 'total':
        return total_work(d)
    D, low, said = general(d)
    if low > 1:
        said.append(node('This holds for $%s \\ge %d$' % (L(d['n']), low)))
    return D, said


def find(p):
    try:
        with limit(40):
            v, _ = work(p)
    except (Cannot, TimeUp):
        return None
    if p.data['kind'] == 'general':
        low = general(p.data)[1]
        if low > 1:
            from ..problem import Answer
            return Answer(v, 'closed', [sp.Ge(p.data['n'], low)])
    return v


def steps(p, a):
    try:
        with limit(40):
            v, said = work(p)
    except (Cannot, TimeUp):
        return []
    return said if alike(v, a.value) else []


def alike(u, w):
    """Equal at a few points (the letters and n too)."""
    e = sp.sympify(u) - sp.sympify(w)
    if e == 0:
        return True
    syms = sorted(e.free_symbols, key=str)
    import itertools
    for k, vals in zip(range(4), itertools.product([sp.Rational(3, 7), sp.Rational(5, 4)], repeat=max(1, len(syms)))):
        sub = {s: (k + 2 if s.is_integer else q) for s, q in zip(syms, vals)}
        try:
            z = complex(sp.N(e.subs(sub), 30))
        except (TypeError, ValueError, ZeroDivisionError):
            return False
        if abs(z) > 1e-12:
            return False
    return True


# --- several variables: mixed partial derivatives and total differentials

def several(P, words, t):
    """diff(f, x, y, ...) and diff(f, [x, y], n[, [x0, y0]])."""
    total = P[1].strip().startswith('[')
    if total:
        if not P[1].strip().endswith(']') or len(P) > 4:
            raise Bad('please type diff(f, [x, y]) for df, diff(f, [x, y], n) for d^n f, or diff(f, [x, y], n, [x0, y0]) at a point')
        xs = [plain.read(q) for q in _commas(P[1].strip()[1:-1])]
        n = plain.read(P[2]) if len(P) > 2 else sp.Integer(1)
        if not (n.is_Integer and 1 <= n <= 4):
            raise Bad('the order of the differential must be a whole number from 1 to 4')
    else:
        xs = [plain.read(q) for q in P[1:]]
        n = sp.Integer(len(xs))
        if len(xs) > 6:
            raise Bad('up to six derivatives, please')
    if not all(x.is_Symbol for x in xs) or not xs:
        raise Bad('the variables must be letters')
    names = list(dict.fromkeys(x.name for x in xs))
    if total and len(names) != len(xs):
        raise Bad('each variable once, please')
    if total and len(xs) > 4:
        raise Bad('up to four variables, please')
    f = plain.read(P[0])
    given, words = points_of(words, names)
    if total and len(P) == 4:
        Q = P[3].strip()
        C = _commas(Q[1:-1]) if Q.startswith('[') and Q.endswith(']') else []
        if len(C) != len(xs) or given:
            raise Bad('please type the point as [%s], one number for each variable' % ', '.join(x.name + '0' for x in xs))
        given = {x.name: q for x, q in zip(xs, C)}
    if total and given and set(given) != set(names):
        raise Bad('please give the point with a value for each of %s' % ', '.join(names))
    at = {name: plain.read(q) for name, q in given.items()}
    cs, whole = _conditions(words)
    keep = {sp.Symbol(name) for name in names}
    everything = [f] + list(at.values()) + [c.lhs + c.rhs for c in cs]
    new, assumed, _ = settle(everything, list(cs), set(whole), None)
    new = {s: q for s, q in new.items() if s.name not in names}
    assumed = [c for c in assumed if not any(s.name in names for s in c.free_symbols)]
    R = {s: sp.Symbol(s.name, real=True) for s in set().union(f.free_symbols, *[x.free_symbols for x in xs]) if s.name in names}
    R.update({sp.Symbol(name): sp.Symbol(name, real=True) for name in names})
    S = {**new, **R}
    f = f.xreplace(S)
    X = [sp.Symbol(x.name, real=True) for x in xs]
    pt = {sp.Symbol(name, real=True): e.xreplace(S) for name, e in at.items()}
    if any(s.name in names for e in pt.values() for s in e.free_symbols):
        raise Bad('the point contains a variable')
    fix = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs]
    letters = [new[s] for s in sorted(new, key=str)]
    data = dict(kind='total' if total else 'mixed', parts=[f], x=X[0], xs=X, n=n, y=None, at=pt or None)
    return Problem('diffs', t, data, letters, fix, assumed)


def dname(x):
    return sp.Symbol('d' + x.name, real=True)


def partial_tex(xs, f=''):
    """\\frac{\\partial^3 f}{\\partial x\\,\\partial y^2}, the variables as typed (repeats as powers)."""
    groups = []
    for x in xs:
        if groups and groups[-1][0] == x:
            groups[-1][1] += 1
        else:
            groups.append([x, 1])
    below = r'\,'.join(r'\partial %s%s' % (L(x), '^{%d}' % k if k > 1 else '') for x, k in groups)
    top = r'\partial^{%d}' % len(xs) if len(xs) > 1 else r'\partial'
    return r'\frac{%s}{%s}' % ((top + ' ' + f) if f else top, below)


def point_tex(at):
    return r',\ '.join('%s = %s' % (L(x), L(v)) for x, v in at.items())


def several_show(d):
    f = d['parts'][0]
    if d['kind'] == 'mixed':
        s = r'%s\left[%s\right]' % (partial_tex(d['xs']), tex(f))
    else:
        n = int(d['n'])
        s = r'%s\left[%s\right]' % ('d' if n == 1 else 'd^{%d}' % n, tex(f))
    return s + (r' \text{ at } %s' % point_tex(d['at']) if d['at'] else '')


def put(e, at):
    """e at the point, by a limit when it is 0/0 there."""
    for x, v in at.items():
        e = value_at(e, v, x)
    return e


def mixed_work(d):
    f, xs, at = d['parts'][0], d['xs'], d['at']
    said, D = [], f
    for i, x in enumerate(xs):
        D = neat(sp.diff(D, x))
        what = 'Differentiate by $%s$%s' % (L(x), ', the other variables count as constants' if i == 0 else ' again' if x == xs[i - 1] else '')
        said.append(node('%s: $%s = %s$' % (what, partial_tex(xs[:i + 1], 'f'), L(D))))
    if at:
        D = put(D, at)
        said.append(node('Put in $%s$: $%s$' % (point_tex(at), L(D))))
    return D, said


def orders(k, n):
    """Every way to share n derivatives among k variables."""
    if k == 1:
        yield (n,)
        return
    for i in range(n, -1, -1):
        for rest in orders(k - 1, n - i):
            yield (i,) + rest


def total_work(d):
    f, xs, n, at = d['parts'][0], d['xs'], int(d['n']), d['at']
    dxs = [dname(x) for x in xs]
    said, terms = [], []
    first = [neat(sp.diff(f, x)) for x in xs]
    said.append(node('The first partial derivatives', [node('$%s = %s$' % (partial_tex([x], 'f'), L(g))) for x, g in zip(xs, first)]))
    if n == 1:
        said.append(node('The total differential is $df = %s$' % ' + '.join(r'\frac{\partial f}{\partial %s}\,d%s' % (L(x), L(x)) for x in xs)))
    else:
        said.append(node(r'$d^{%d}f = \left(%s\right)^{%d} f$: each term is a partial derivative of order %d, with $k_{%s}$ derivatives by $%s$ and so on, times $\frac{%d!}{%s}$'
                         % (n, ' + '.join(r'd%s\,\frac{\partial}{\partial %s}' % (L(x), L(x)) for x in xs), n, n, L(xs[0]), L(xs[0]), n,
                            r'\,'.join('k_{%s}!' % L(x) for x in xs))))
    rows = []
    for ks in orders(len(xs), n):
        g = f
        for x, k in zip(xs, ks):
            if k:
                g = sp.diff(g, x, k)
        g = neat(g)
        c = sp.factorial(n) / sp.Mul(*[sp.factorial(k) for k in ks])
        if at:
            g = put(g, at)
        mono = sp.Mul(*[q ** k for q, k in zip(dxs, ks)])
        if n > 1:
            name = partial_tex([x for x, k in zip(xs, ks) for _ in range(k)], 'f')
            rows.append(node('$%s = %s$%s' % (name, L(g), r', coefficient $%s$' % L(c) if c != 1 else '')))
        terms.append(neat(c * g) * mono)
    if rows:
        said.append(node('The partial derivatives of order %d%s' % (n, ' at the point' if at else ''), rows))
    elif at:
        said.append(node('At $%s$ they are %s' % (point_tex(at), ', '.join('$%s$' % L(put(g, at)) for g in first))))
    D = sp.Add(*terms)
    said.append(node('So $%s = %s$' % ('df' if n == 1 else 'd^{%d}f' % n, dtex(D, dxs))))
    return D, said


def dtex(e, dxs):
    """A differential in LaTeX with each coefficient before its dx^2, dx dy, ...: 2 y dx + x dy."""
    try:
        P = sp.Poly(sp.expand(e), *dxs)
    except sp.PolynomialError:
        return L(e)
    if P.is_zero:
        return '0'
    out = []
    for ks, c in P.terms():
        c = neat(c)
        mono = r'\,'.join('%s%s' % (L(q), '^{%d}' % k if k > 1 else '') for q, k in zip(dxs, ks) if k)
        sign = '-' if c.could_extract_minus_sign() else '+'
        c = -c if sign == '-' else c
        coef = '' if c == 1 else (r'\left(%s\right)' % L(c) if c.is_Add else L(c)) + r'\,'
        out.append((sign, coef + mono))
    first = ('-' if out[0][0] == '-' else '') + out[0][1]
    return first + ''.join(' %s %s' % z for z in out[1:])


# --- the check

def series_of(F, t0, n):
    return mp.taylor(F, t0, n)


def mul(a, b, n):
    return [sum(a[i] * b[k - i] for i in range(k + 1)) for k in range(n + 1)]


def compose(c, h, n):
    """sum c[k] h^k, h a series without a constant term, to order n."""
    out, pw = [mp.mpf(0)] * (n + 1), [mp.mpf(1)] + [mp.mpf(0)] * n
    for k in range(n + 1):
        out = [o + c[k] * q for o, q in zip(out, pw)]
        pw = mul(pw, h, n)
    return out


def invert(xs, n):
    """h(u) with x(t0 + h) - x(t0) = u, from the coefficients xs of x: the series of h in u."""
    h = [mp.mpf(0), 1 / xs[1]] + [mp.mpf(0)] * (n - 1)
    for _ in range(n + 1):
        rest = compose([0, 0] + list(xs[2:n + 1]), h, n)
        h = [mp.mpf(0)] + [((1 if k == 1 else 0) - rest[k]) / xs[1] for k in range(1, n + 1)]
    return h


class Checker:
    def __init__(self, p, seed=7, seconds=40):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.done, self.trouble, self.divergent = [], [], 0

    def prepare(self, n=3):
        return []

    def envs(self, n=4):
        p = self.p
        out = []
        for _ in range(n if p.letters else 1):
            v = values(p.letters, p.conditions + p.assumed, self.rng, whole={s for s in p.letters if s.is_integer}) if p.letters else {}
            if v is None:
                raise ValueError('no values for the letters')
            out.append(_num(v))
        return out

    def check(self, ans, quick=False):
        d = self.p.data
        try:
            with limit(self.seconds), mp.workdps(40):
                k = d['kind']
                good = getattr(self, k)(ans)
            if good is True:
                return Verdict('yes')
            return Verdict('wrong' if good is False else 'no', self.why)
        except TimeUp:
            return Verdict('no', 'the check took too long')
        except FAIL as z:
            return Verdict('no', 'the derivative could not be checked: %s' % z)

    def num(self, e, env):
        return mp.re(build(e)(env)) if e.free_symbols else mp.mpf(sp.N(e, 40))

    def at(self, ans):
        d = self.p.data
        f, x, n, p0 = d['parts'][0], d['x'], int(d['n']), d['at'][0]
        F = build(f)
        for e in self.envs():
            q = self.num(p0, e)
            want = mp.diff(lambda z: F({**e, x: z}), q, n)
            got = self.num(ans.value, e)
            if abs(mp.im(want)) > 1e-15 * (1 + abs(want)) or not mp.isfinite(want):
                self.why = 'the function is not real near the point'
                return None
            if abs(mp.re(want) - got) > mp.mpf('1e-10') * (1 + abs(got)):
                self.why = 'the numerical derivative is %s, the answer %s' % (mp.nstr(mp.re(want), 10), mp.nstr(got, 10))
                return False
        return True

    def param(self, ans):
        d = self.p.data
        (X, Y), t, n = d['parts'], d['x'], int(d['n'])
        FX, FY, A = build(X), build(Y), build(ans.value)
        tested = 0
        for e in self.envs():
            ts = [self.num(d['at'][0], e)] if d['at'] else self.real_points(FX, FY, e, t)
            for t0 in ts:
                want, tol = self.series_value(FX, FY, e, t, t0, n), mp.mpf('1e-8')
                if want is None and d['at']:              # x' = 0 at the point: the limit, from values beside it
                    with mp.workdps(80):
                        near = [self.series_value(FX, FY, e, t, t0 + s * mp.mpf(10)**-k, n) for k in (6, 9) for s in (1, -1)]
                    if None in near or max(near) - min(near) > mp.mpf('1e-4') * (1 + abs(near[0])):
                        continue
                    want, tol = near[-1], mp.mpf('1e-5')
                if want is None:
                    continue
                try:
                    got = mp.re(A({**e, t: t0})) if ans.value.free_symbols else mp.mpf(sp.N(ans.value, 40))
                except FAIL:
                    continue
                if abs(want - got) > tol * (1 + abs(want)):
                    self.why = 'at %s = %s the series give %s, the answer %s' % (t, mp.nstr(t0, 8), mp.nstr(want, 10), mp.nstr(got, 10))
                    return False
                tested += 1
        self.why = 'too few points to test'
        return tested >= (1 if d['at'] else 3) or None

    def real_points(self, FX, FY, e, t, want=3):
        out = []
        for _ in range(40):
            t0 = mp.mpf(self.rng.choice([self.rng.uniform(0.15, 2.9), self.rng.uniform(0.02, 0.7), self.rng.uniform(-2.9, -0.15)]))
            try:
                a, b = FX({**e, t: t0}), FY({**e, t: t0})
            except FAIL:
                continue
            if abs(mp.im(a)) + abs(mp.im(b)) < 1e-25 and mp.isfinite(a) and mp.isfinite(b):
                out.append(t0)
            if len(out) >= want:
                break
        return out

    def series_value(self, FX, FY, e, t, t0, n):
        try:
            xs = series_of(lambda z: mp.re(FX({**e, t: z})), t0, n)
            ys = series_of(lambda z: mp.re(FY({**e, t: z})), t0, n)
        except FAIL:
            return None
        if abs(xs[1]) < mp.mpf(10)**-20 or not all(mp.isfinite(q) for q in xs + ys):
            return None
        return compose([0] + list(ys[1:]), invert(xs, n), n)[n] * mp.factorial(n)

    def implicit(self, ans):
        d = self.p.data
        F, x, y, n = d['parts'][0], d['x'], d['y'], int(d['n'])
        G, A = build(F), build(ans.value)
        Gy = build(sp.diff(F, y))
        tested = 0
        for e in self.envs(3):
            if d['at']:
                pts = [(self.num(d['at'][0], e), self.num(d['at'][1], e))]
            else:
                pts = []
                for _ in range(30):
                    x0 = mp.mpf(self.rng.uniform(-2.5, 2.5))
                    try:
                        y0 = mp.findroot(lambda w: G({**e, x: x0, y: w}), mp.mpf(self.rng.uniform(-3, 3)))
                    except (ValueError, ZeroDivisionError) + FAIL:
                        continue
                    if isinstance(y0, mp.mpc) and abs(y0.imag) > 1e-20:
                        continue
                    y0 = mp.re(y0)
                    if abs(G({**e, x: x0, y: y0})) < 1e-25 and abs(Gy({**e, x: x0, y: y0})) > 1e-3:
                        pts.append((x0, y0))
                    if len(pts) >= 3:
                        break
            for x0, y0 in pts:
                def yof(z, y0=y0):
                    return mp.re(mp.findroot(lambda w: G({**e, x: z, y: w}), y0))
                try:
                    want = mp.diff(yof, x0, n)
                    got = mp.re(A({**e, x: x0, y: y0}))
                except (ValueError, ZeroDivisionError) + FAIL:
                    continue
                if abs(want - got) > mp.mpf('1e-7') * (1 + abs(want)):
                    self.why = 'at (%s, %s) on the curve, following the curve gives %s, the answer %s' % (
                        mp.nstr(x0, 8), mp.nstr(y0, 8), mp.nstr(want, 10), mp.nstr(got, 10))
                    return False
                tested += 1
        self.why = 'too few points of the curve to test'
        return tested >= (1 if d['at'] else 3) or None

    def general(self, ans):
        d = self.p.data
        f, x, n = d['parts'][0], d['x'], d['n']
        low = max([int(c.rhs) for c in ans.conditions if isinstance(c, sp.Ge) and c.lhs == n] + [1])
        tested = 0
        for e in self.envs(2):
            for _ in range(2):
                x0 = mp.mpf(self.rng.uniform(0.2, 0.9))
                for k in range(low, low + 7):
                    F = build(f.subs(n, k))                 # n may be in f too, as in (a x + b)^n
                    with mp.workdps(60):
                        want = mp.diff(lambda z: F({**e, x: z}), x0, k)
                    V = ans.value.subs(n, k)
                    try:
                        got = mp.re(build(V)({**e, x: x0})) if V.free_symbols else mp.mpf(sp.N(V, 40))
                    except FAIL:
                        continue
                    if abs(mp.im(want)) > 1e-12 * (1 + abs(want)):
                        continue
                    if abs(mp.re(want) - got) > mp.mpf('1e-8') * (1 + abs(got)):
                        self.why = 'for n = %d the numerical derivative is %s, the formula gives %s' % (k, mp.nstr(mp.re(want), 10), mp.nstr(got, 10))
                        return False
                    tested += 1
        self.why = 'too few values to test'
        return tested >= 10 or None

    def spots(self, F, e, xs, at, want=3):
        """The point, or points where f is real and finite; each gives every variable a value."""
        base = {x: self.num(v, e) for x, v in at.items()} if at else {}
        free = [x for x in dict.fromkeys(xs) if x not in base]
        if not free:
            return [base]
        out = []
        for _ in range(60):
            q = {**base, **{x: mp.mpf(self.rng.choice([self.rng.uniform(0.2, 1.9), self.rng.uniform(-1.9, -0.2)])) for x in free}}
            try:
                y = F({**e, **q})
            except FAIL + (ZeroDivisionError,):
                continue
            if mp.isfinite(y) and abs(mp.im(y)) < 1e-25 * (1 + abs(y)):
                out.append(q)
            if len(out) >= want:
                break
        return out

    def compare(self, want, got, where):
        if not mp.isfinite(want) or abs(mp.im(want)) > 1e-12 * (1 + abs(want)):
            return None
        if abs(mp.re(want) - got) > mp.mpf('1e-8') * (1 + abs(mp.re(want))):
            self.why = '%s the numerical derivative is %s, the answer %s' % (where, mp.nstr(mp.re(want), 10), mp.nstr(got, 10))
            return False
        return True

    def mixed(self, ans):
        d = self.p.data
        f, xs, at = d['parts'][0], d['xs'], d['at']
        F = build(f)
        names = list(dict.fromkeys(xs))
        ks = [xs.count(x) for x in names]
        tested = 0
        for e in self.envs(3):
            for q in self.spots(F, e, xs, at):
                env = {**e, **q}
                try:
                    with mp.workdps(50):
                        want = mp.diff(lambda *z: F({**env, **dict(zip(names, z))}), [q[x] for x in names], ks)
                    got = self.num(ans.value, env)
                except FAIL + (ZeroDivisionError,):
                    continue
                good = self.compare(want, got, 'at (%s)' % ', '.join(mp.nstr(q[x], 6) for x in names))
                if good is False:
                    return False
                tested += good is True
        self.why = 'too few points to test'
        return tested >= (1 if at and len(at) == len(names) else 3) or None

    def total(self, ans):
        d = self.p.data
        f, xs, n, at = d['parts'][0], d['xs'], int(d['n']), d['at']
        F = build(f)
        dxs = [dname(x) for x in xs]
        tested = 0
        for e in self.envs(3):
            for q in self.spots(F, e, xs, at):
                for _ in range(2):
                    h = {dx: mp.mpf(self.rng.uniform(-1.5, 1.5)) for dx in dxs}
                    try:
                        with mp.workdps(50):
                            want = mp.diff(lambda t: F({**e, **{x: q[x] + t * h[dx] for x, dx in zip(xs, dxs)}}), 0, n)
                        got = self.num(ans.value, {**e, **q, **h})
                    except FAIL + (ZeroDivisionError,):
                        continue
                    good = self.compare(want, got, 'at (%s) with (%s) = (%s)' % (
                        ', '.join(mp.nstr(q[x], 6) for x in xs), ', '.join(str(z) for z in dxs), ', '.join(mp.nstr(h[z], 6) for z in dxs)))
                    if good is False:
                        return False
                    tested += good is True
        self.why = 'too few points to test'
        return tested >= (2 if at else 6) or None

    def confirm(self, verdict, seconds=12):
        return verdict


def describe(p, a, v):
    d = p.data
    out = dict(noun='derivative', found='Worked out', columns=['', ''])
    if d['kind'] in ('mixed', 'total'):
        if d['kind'] == 'total':
            out['noun'] = 'differential'
        if a is not None and v and v.level in ('yes', 'twice', 'partial'):
            n = int(d['n'])
            lhs = (partial_tex(d['xs']) if d['kind'] == 'mixed' else 'd' if n == 1 else 'd^{%d}' % n) + r'\left[%s\right]' % tex(d['parts'][0])
            if d['at']:
                lhs = r'\left.%s\right|_{%s}' % (lhs, point_tex(d['at']))
            shown = dtex(a.value, [dname(x) for x in d['xs']]) if d['kind'] == 'total' else sp.latex(a.value)
            out['statement'] = r'%s = %s' % (lhs, shown)
            out['tex'] = shown
            out['text'] = str(a.value).replace('**', '^')
        out['check'] = ('The function was differentiated numerically in all its variables at once.' if d['kind'] == 'mixed' else
                        'The differential was compared with the n-th derivative of f(x + t dx, y + t dy, ...) in t at t = 0, found numerically, for random dx, dy, ....')
        return out
    if a is not None and v and v.level in ('yes', 'twice', 'partial'):
        x, n = d['x'], d['n']
        lhs = _d(n, x, L(d['y']) if d['kind'] == 'implicit' else 'y' if d['kind'] == 'param' else '', L(x))
        if d['kind'] in ('at', 'general'):
            lhs += r'\left[%s\right]' % tex(d['parts'][0])
        if d['at']:
            lhs = r'\left.%s\right|_{%s}' % (lhs, (r'%s = %s' % (L(x), L(d['at'][0]))) if d['kind'] != 'implicit' else
                                              r'(%s,\,%s)' % (L(d['at'][0]), L(d['at'][1])))
        out['statement'] = r'%s = %s' % (lhs, sp.latex(a.value))
        out['tex'] = sp.latex(a.value)
        out['text'] = str(a.value).replace('**', '^')
    out['check'] = {'at': 'The function was differentiated numerically at the point.',
                    'param': 'The Taylor coefficients of x(t) and y(t) were found numerically; the series of x was inverted and put into that of y.',
                    'implicit': 'Points of the curve were found numerically, y followed near them by solving the equation again, and differentiated numerically.',
                    'general': 'The formula was compared with numerical derivatives for seven values of n.'}[d['kind']]
    return out


TYPE = register(ProblemType('diffs', read, show, Checker, ['closed']))

"""Nonlinear differential equations: separating variables, and substitutions that make them linear.

  y' = X(x) g(y)       ->  integral of dy/g(y) = integral of X dx + C, solved for y
  y'' = F(y, y')       ->  with p = y' as a function of y, p dp/dy = F(y, p); then y' = p(y)
  y'' = F(x, y')       ->  with p = y' as a function of x, p' = F(x, p); then y is the integral of p
  y' = P y + Q y^n     ->  Bernoulli: v = y^(1 - n) satisfies a linear equation
  y' = F(ax + by + c)  ->  u = ax + by + c gives a separable equation
  y' = P + Q y + R y^2 ->  Riccati: with one simple solution Y found by trial, y = Y + 1/u makes it linear in u

Where an inverse function is taken (arcsin, a square root), the solution holds only while the other side stays in its
range; that condition is part of the answer. Results go through the usual check.
"""
import re

import sympy as sp

from .clock import limit
from .fns import to_sympy
from .worked import L, node


class NotThisKind(Exception):
    pass


def bad(e):
    return e.has(sp.nan, sp.zoo, sp.oo, sp.Integral, sp.RootSum)


def at(e, v, a):
    r = sp.simplify(e.subs(v, a))
    if bad(r):
        raise NotThisKind('undefined at the condition')
    return r


def log_parts(H, y):
    """{u: c} when H = sum of c ln u with rational c, else None."""
    out = {}
    for t in sp.Add.make_args(sp.expand(H)):
        c, r = t.as_independent(y, as_Add=False)
        if not isinstance(r, sp.log) or not c.is_Rational:
            return None
        out[r.args[0]] = out.get(r.args[0], 0) + c
    return out or None


def span(H, y, T):
    """The values the other side T may take, where H(y) = T involves an inverse function with a limited range."""
    c, r = H.as_independent(y, as_Add=False)
    T = T / c
    if isinstance(r, sp.asin):
        return [sp.Ge(T, -sp.pi / 2), sp.Le(T, sp.pi / 2)]
    if isinstance(r, sp.acos):
        return [sp.Ge(T, 0), sp.Le(T, sp.pi)]
    if isinstance(r, sp.acosh) or r.is_Pow and r.exp.is_Rational and r.exp.q % 2 == 0:
        return [sp.Ge(T, 0)]
    return []


def first(X, g, x, y, K, ic=None):
    """Solutions of y' = X(x) g(y): [(value, conditions)], and the steps. K is the constant's symbol."""
    d = lambda v: '\\,d%s' % L(v)
    still = [z for z in sp.roots(sp.Poly(g, y)) if z.is_real] if g.is_polynomial(y) else []
    if ic and sp.simplify(g.subs(y, ic[1])) == 0:
        return [(ic[1], [])], [node('The right side is $0$ at $%s = %s$, so the constant $%s = %s$ is the solution' % (L(y), L(ic[1]), L(y), L(ic[1])))]
    H, F = sp.integrate(sp.apart(1 / g, y) if g.is_polynomial(y) and not g.free_symbols - {y} else 1 / g, y), sp.integrate(X, x)
    if bad(H) or bad(F):
        raise NotThisKind('integral')
    ns = [node('Separate the variables: $\\int %s%s = \\int %s%s$%s' % (
        L(1 / g), d(y), '\\left(%s\\right)' % L(X) if X.is_Add else L(X), d(x), ' (dividing leaves out the constant solution%s $%s$)' % ('s' if len(still) > 1 else '', ',\\ '.join('%s = %s' % (L(y), L(z)) for z in still)) if still else '')),
          node('Integrate: $%s = %s + C$' % (L(H), L(F)))]
    parts = log_parts(H, y)
    conds = []
    if parts:
        m = sp.ilcm(1, *[c.q for c in parts.values()])
        P = sp.prod([u**(c * m) for u, c in parts.items()])
        E = sp.simplify(sp.exp(m * F))
        k = at(P, y, ic[1]) / at(E, x, ic[0]) if ic else K
        ns.append(node('Take exponentials (the constant becomes a factor%s): $%s = %s$' % (', fixed by the condition' if ic else '', L(P), L(sp.simplify(k * E)))))
        num, den = sp.fraction(sp.together(P))
        Y = sp.solve(num - k * E * den, y)
    else:
        k = at(H, y, ic[1]) - at(F, x, ic[0]) if ic else K
        T = F + k
        if ic:
            ns.append(node('The condition gives $C = %s$' % L(k)))
        conds = span(H, y, T)
        t = sp.Dummy('t')
        Y = [z.subs(t, T) for z in sp.solve(H - t, y)]
    Y = [z for z in Y if not bad(z) and not z.has(y)]
    if ic:
        Y = [z for z in Y if sp.simplify(z.subs(x, ic[0]) - ic[1]) == 0]
    if not Y:
        raise NotThisKind('cannot be solved for y')
    return [(z, conds) for z in Y], ns


def linear(A, B, x, K, ic=None):
    """The solution of v' = A(x) v + B(x): (value, the integral of A)."""
    M = sp.integrate(A, x)
    E = sp.simplify(sp.exp(M))
    N = sp.integrate(sp.simplify(B / E), x)
    if bad(M) or bad(N) or N.has(sp.Piecewise):
        raise NotThisKind('integral')
    k = sp.simplify(at(sp.Integer(1) * ic[1], x, ic[0]) / at(E, x, ic[0]) - at(N, x, ic[0])) if ic else K
    return E * (k + N), k


def bernoulli(f, x, y, K, ic=None):
    """y' = P y + Q y^n with n not 0 or 1."""
    parts = {}
    for t in sp.Add.make_args(sp.expand(f)):
        c, r = t.as_independent(y, as_Add=False)
        e = r.as_base_exp()[1] if r != 1 else sp.Integer(0)
        if r != 1 and r.as_base_exp()[0] != y:
            raise NotThisKind('not Bernoulli')
        parts[e] = parts.get(e, 0) + c
    rest = [e for e in parts if e != 1]
    if len(rest) != 1 or rest[0] == 0 or not rest[0].is_Rational:
        raise NotThisKind('not Bernoulli')
    n, P, Q = rest[0], sp.simplify(parts.get(1, 0)), sp.simplify(parts[rest[0]])
    m = 1 - n
    if not (m in (1, -1) or m.is_Integer and m % 2 == 0 or m == sp.Rational(1, 2)):
        raise NotThisKind('a root with several branches')          # an odd root would need care with signs
    if ic and ic[1] == 0:
        raise NotThisKind('starts at the constant solution')
    v, k = linear(m * P, m * Q, x, K, (ic[0], ic[1]**m) if ic else None)
    v = sp.simplify(v)
    V = sp.Symbol('v')
    ns = [node("This is a Bernoulli equation, $%s' = %s$. Take $v = %s$%s" % (L(y), L(P * y + Q * y**n), L(y**m), ' (dividing leaves out the constant solution $%s = 0$)' % L(y) if n > 0 else '')),
          node("Then $v' = %s$, which is linear" % L(m * P * V + m * Q)),
          node('Its solution%s is $v = %s$' % (' that meets the condition' if ic else '', L(v)))]
    if m in (1, -1):
        return [(sp.simplify(v**m), [])], ns
    if m == sp.Rational(1, 2):
        return [(v**2, [sp.Ge(v, 0)])], ns
    r = sp.simplify(v)**(1 / m)
    R = [r, -r]
    if ic:
        R = [z for z in R if sp.simplify(z.subs(x, ic[0]) - ic[1]) == 0]
        if not R:
            raise NotThisKind('the condition is not met')
    return [(z, []) for z in R], ns


def line(f, x, y, K, ic=None):
    """y' = F(a x + b y + c): u = a x + b y + c."""
    u, c = sp.Symbol('u', real=True), sp.Wild('c', exclude=[x, y])
    for e in sorted((e for e in sp.preorder_traversal(sp.factor(f)) if e.is_Add and e.has(x) and e.has(y)), key=sp.count_ops):
        a, b = sp.diff(e, x), sp.diff(e, y)
        if a.free_symbols & {x, y} or b.free_symbols & {x, y}:
            continue
        g = sp.simplify(sp.factor(f).subs(y, (u - sp.expand(e - b * y)) / b))
        if g.has(x) or g.has(y):
            continue
        R, ns = first(sp.Integer(1), sp.expand(a + b * g), x, u, K, (ic[0], e.subs({x: ic[0], y: ic[1]})) if ic else None)
        back = lambda v: sp.expand((v - (e - b * y)) / b)
        return [(back(v), cs) for v, cs in R], [node("Take $u = %s$: then $u' = %s$, which is separable" % (L(e), L(sp.expand(a + b * g))), ns),
                                               node('So $u = %s$' % ',\\ '.join(L(v) for v, _ in R))]
    raise NotThisKind('not a function of a line')


def reduced(d, e):
    """P y'' + Q y' + R y = 0 with one simple solution Y: y = v Y leaves a first-order equation for v'."""
    x, Y = d['x'], d['Y']
    P, Q, R = (sp.expand(e).coeff(Y[j]) for j in (2, 1, 0))
    if d['ics'] or sp.simplify(e - P * Y[2] - Q * Y[1] - R * Y[0]) != 0 or not all(q.is_polynomial(x) for q in (P, Q, R)):
        raise NotThisKind('linear')
    if all(sp.simplify(q / x**j).has(x) is False for j, q in ((2, P), (1, Q), (0, R))) or not (P.has(x) or Q.has(x) or R.has(x)):
        raise NotThisKind('linear with easier methods')
    for y1 in (x, sp.exp(x), x**2, 1 / x, sp.exp(-x), 1 + x, x - 1, x**2 + 1, x**2 - 1):
        if sp.simplify(P * sp.diff(y1, x, 2) + Q * sp.diff(y1, x) + R * y1) == 0:
            break
    else:
        raise NotThisKind('no simple solution')
    W = sp.simplify(sp.exp(-sp.integrate(sp.cancel(Q / P), x)))
    I = sp.integrate(sp.apart(sp.simplify(W / y1**2), x) if (W / y1**2).is_rational_function(x) else sp.simplify(W / y1**2), x)
    if bad(I) or bad(W):
        raise NotThisKind('integral')
    I = I.replace(lambda t: isinstance(t, sp.log) and t.args[0].has(x), lambda t: sp.log(sp.Abs(t.args[0])))
    logs = [t for t in sp.Add.make_args(sp.expand(I)) if isinstance(t.as_coeff_Mul()[1], sp.log)]
    if len(logs) == 2 and logs[0].as_coeff_Mul()[0] == -logs[1].as_coeff_Mul()[0]:
        up, down = sorted(logs, key=lambda t: -t.as_coeff_Mul()[0])
        I = sp.expand(I) - up - down + up.as_coeff_Mul()[0] * sp.log(sp.Abs(up.as_coeff_Mul()[1].args[0].args[0] / down.as_coeff_Mul()[1].args[0].args[0]))
    y2 = sp.Add(*[sp.simplify(y1 * t) for t in sp.Add.make_args(I)])
    C1, C2 = sp.symbols('C1 C2')
    y = L(sp.Symbol(d['f']))
    ns = [node('Trying simple functions shows that $%s_1 = %s$ is a solution' % (y, L(y1))),
          node("Take $%s = v\\,%s_1$: the terms with $v$ cancel, and $v'$ satisfies a first-order equation, with the solution $v' = \\frac{C}{%s_1^2} \\exp\\left(-\\int %s\\,d%s\\right) = C \\cdot %s$" % (
              y, y, y, L(sp.factor(sp.cancel(Q / P))), L(x), L(sp.factor(sp.simplify(W / y1**2))))),
          node('Integrate: $v = %s$ gives the second solution, $%s_2 = %s$' % (L(I), y, L(y2)))]
    return C1 * y1 + C2 * y2, [], ns


def fresh(vals, conds):
    """The constants written as simply as they can be: 2 C1, -C1 or 1/C1 is again an arbitrary constant."""
    from .present import weight
    from .polish import merge_roots as merged, turned
    merge_roots = lambda v: merged(turned(v))
    C = sp.Symbol('C1')
    if conds or any({s.name for s in v.free_symbols if re.fullmatch(r'C\d', s.name)} != {'C1'} for v in vals):
        return vals, None
    best, how = [sp.simplify(merge_roots(v)) for v in vals], None
    best = [min(a, b, key=weight) for a, b in zip(best, vals)]
    for new, text in ((2 * C, 'C_1/2'), (C / 2, '2 C_1'), (-C, '-C_1'), (1 / C, '1/C_1'), (-1 / C, '-1/C_1'), (C / 3, '3 C_1')):
        w = [sp.simplify(merge_roots(sp.simplify(v.subs(C, new)))) for v in vals]
        if sum(map(weight, w)) < sum(map(weight, best)) - .5 and not any(map(bad, w)):
            best, how = w, text
    return best, how


def simple_solution(f, x, y):
    """A solution a/x + b + c x + d x^2 of y' = f(x, y), a polynomial in y with rational coefficients in x, or None."""
    c = sp.symbols('a_0:4')
    for used in ((1,), (2,), (0,), (1, 2), (0, 2), (0, 1, 2), (3,), (1, 2, 3)):
        Y = sum(c[j] * x**(j - 1) for j in used)
        num = sp.numer(sp.together(sp.diff(Y, x) - f.subs(y, Y)))
        if not num.is_polynomial(x):
            return None
        for s in sp.solve(sp.Poly(num, x).coeffs(), [c[j] for j in used], dict=True):
            Z = Y.subs(s)
            if not Z.free_symbols & set(c) and Z.is_real is not False and not Z.has(sp.I):
                return Z
    return None


def riccati(f, x, y, K, ic=None):
    if not f.is_polynomial(y) or sp.degree(f, y) != 2:
        raise NotThisKind('not Riccati')
    P, Q, R = (sp.simplify(sp.expand(f).coeff(y, j)) for j in range(3))
    if not all(q.is_rational_function(x) for q in (P, Q, R)):
        raise NotThisKind('not Riccati with rational functions')
    Y = simple_solution(f, x, y)
    if Y is None:
        raise NotThisKind('no simple solution')
    ns = [node('This is a Riccati equation. Trying $\\frac{a}{%s} + b + c %s + \\dots$ gives one solution, $%s = %s$' % (L(x), L(x), L(y), L(Y)))]
    if ic and sp.simplify(Y.subs(x, ic[0]) - ic[1]) == 0:
        return [(Y, [])], ns + [node('It meets the condition')]
    A, B = sp.simplify(-(Q + 2 * R * Y)), sp.simplify(-R)
    u, k = linear(A, B, x, K, (ic[0], 1 / (ic[1] - Y.subs(x, ic[0]))) if ic else None)
    U = sp.Symbol('u')
    ns += [node("Take $%s = %s + \\frac{1}{u}$: then $u' = %s$, which is linear" % (L(y), L(Y), L(A * U + B))),
           node('Its solution%s is $u = %s$' % (' that meets the condition' if ic else '', L(u)))]
    return [(Y + 1 / u, [])], ns


def without_y(f, x, p, y, C1, C2, ics):
    """y'' = F(x, y') with p = y' as a function of x."""
    X, g = split(f, x, p)
    V, n1 = first(X, g, x, p, C1, ics.get(1))
    ns = [node("$%s$ itself does not appear, so take $p = %s'$: then $p' = %s$" % (L(y), L(y), L(f)), n1)]
    R = []
    for v, cs in V:
        v = sp.simplify(v)
        if len(ns) > 1:
            raise NotThisKind('several branches')
        G = sp.integrate(v, x)
        if bad(G) or G.has(sp.Piecewise):
            raise NotThisKind('integral')
        for h in (sp.tanh, sp.coth):                        # ln cosh u rather than u - ln(1 + tanh u)
            c, r = v.as_independent(x, as_Add=False)
            if isinstance(r, h) and sp.diff(r.args[0], x, 2) == 0:
                G = c / sp.diff(r.args[0], x) * sp.log((sp.cosh if h is sp.tanh else sp.sinh)(r.args[0]))
        if sp.simplify(sp.diff(G, x) - v) != 0:             # SymPy gives 0 for some integrals with a real constant inside
            raise NotThisKind('integral')
        z = G + (sp.simplify(ics[0][1] - at(G, x, ics[0][0])) if ics else C2)
        ns.append(node("So $%s' = %s$; integrate%s: $%s = %s$" % (L(y), L(v), ', with the condition' if ics else '', L(y), L(z))))
        R.append((z, cs))
    return R, ns


def split(f, x, y):
    """(X, g) with f = X(x) g(y)."""
    s = sp.separatevars(sp.factor(f), symbols=[x, y], dict=True)
    if not s:
        raise NotThisKind('not separable')
    return s['coeff'] * s[x], s[y]


def several(d, e, top, seconds):
    """More than one slope: Clairaut's equation y = x y' + g(y'), or each slope as an equation of its own."""
    x, Y = d['x'], d['Y']
    y = L(sp.Symbol(d['f']))
    C = sp.Symbol('C1')
    c = e.coeff(Y[0]) if e.is_polynomial(Y[0]) else 0
    g = sp.expand(-(e / c) + Y[0] - x * Y[1]) if c != 0 and not c.free_symbols else None
    if g is not None and not g.has(x, Y[0]) and g.has(Y[1]):
        ns = [node("This is Clairaut's equation, $%s = %s %s' + g(%s')$ with $g = %s$" % (y, L(x), y, y, L(g.subs(Y[1], sp.Symbol(d['f'] + "'"))))),
              node("Differentiate: $(%s + g'(%s'))\\,%s'' = 0$. Where $%s'' = 0$ the slope is a constant, $%s' = C$: $%s = %s$" % (L(x), y, y, y, y, y, L(C * x + g.subs(Y[1], C))))]
        if not d['ics']:
            return C * x + g.subs(Y[1], C), [], ns
        _, a, w = d['ics'][0]
        S = [s for s in sp.solve(C * to_sympy(a) + g.subs(Y[1], C) - to_sympy(w), C) if s.is_real is not False]
        if not S:
            raise NotThisKind('no real constant')
        ns.append(node('The condition gives $%s$' % ',\\ '.join('C = %s' % L(s) for s in S)))
        V = [s * x + g.subs(Y[1], s) for s in S]
        return V[0] if len(V) == 1 else sp.FiniteSet(*V), [], ns
    from .trial import NotThisKind as NotLinear
    vals, rows = [], []
    for f in top:
        if f.has(sp.I):
            raise NotThisKind('complex slopes')
        if sp.diff(f, Y[0], 2) == 0:
            from . import trial
            try:
                r = trial.solve({**d, 'eq': Y[1] - f})
            except NotLinear:
                raise NotThisKind('linear')
            v, ns = r['value'], []
            if not f.has(Y[0]):
                ns = [node('Integrate: $%s = %s$' % (y, L(v)))]
        else:
            v, _, ns = solve({**d, 'eq': Y[1] - f}, seconds)
        rows.append(node("$%s' = %s$" % (y, L(f.subs(Y[0], sp.Symbol(d['f'])))), ns))
        vals += [z for z in (v.args if isinstance(v, sp.FiniteSet) else [v]) if z not in vals]
    one = []
    for v in vals:                                        # C1 - x squared and C1 + x squared are the same family
        if not any(v.has(C) and sp.simplify(v.subs(C, -C) - w) == 0 for w in one):
            one.append(v)
    return one[0] if len(one) == 1 else sp.FiniteSet(*one), [], [node("Solve for $%s'$: there are %d slopes, and each gives an equation of its own" % (y, len(top)), rows)]


def solve(d, seconds=12):
    """(value, conditions, steps) of a nonlinear equation of these kinds, or NotThisKind."""
    x, Y, n = d['x'], d['Y'], d['n']
    e = to_sympy(d['eq'])
    if n > 2 or all(not sp.diff(e, a, b).simplify() != 0 for a in Y for b in Y):
        if n != 2:
            raise NotThisKind('linear')
        with limit(seconds):
            return reduced(d, e)
    top = sp.solve(e, Y[n])
    if n == 1 and len(top) > 1:
        with limit(seconds):
            return several(d, e, top, seconds)
    if len(top) != 1:
        raise NotThisKind('not explicit')
    f = top[0]
    ics = {k: (to_sympy(a), to_sympy(v)) for k, a, v in d['ics']}
    y = sp.Symbol(d['f'], real=True) if n == 1 or not ics or 0 not in ics or not ics[0][1].is_positive else sp.Symbol(d['f'], positive=True)
    if d['ics'] and (set(ics) != set(range(n)) or len(d['ics']) != n or len({a for a, _ in ics.values()}) != 1):
        raise NotThisKind('conditions')
    inner = sp.Symbol('C1', positive=True)                # inside an integral; it may still take any value, as the check tests
    C1, C2 = sp.Symbol('C1', real=True), sp.Symbol('C2', real=True)
    plain = {inner: sp.Symbol('C1'), C1: sp.Symbol('C1'), C2: sp.Symbol('C2')}
    with limit(seconds):
        if n == 1:
            f, R = f.subs(Y[0], y), None
            ways = [lambda: first(*split(f, x, y), x, y, C1, ics.get(0)), lambda: bernoulli(f, x, y, C1, ics.get(0)),
                    lambda: line(f, x, y, C1, ics.get(0)), lambda: riccati(f, x, y, C1, ics.get(0))]
            if f.is_Add and any(q.base == y and not q.exp.is_Integer for q in f.atoms(sp.Pow)):
                ways[:2] = ways[1::-1]                # y' = y + sqrt(y): the substitution keeps the sign of the root
            for way in ways:
                try:
                    R, ns = way()
                    break
                except (NotThisKind, NotImplementedError, sp.PolynomialError):
                    continue
            if R is None:
                raise NotThisKind('none of these')
        elif not f.has(Y[0]):
            p = sp.Symbol('p', real=True)
            R, ns = without_y(f.subs(Y[1], p), x, p, y, inner, C2, ics)
        else:
            if f.has(x):
                raise NotThisKind('x appears')
            p = sp.Symbol('p', real=True)
            X, g = split(sp.cancel(f.subs({Y[0]: y, Y[1]: p}) / p), y, p)
            V, ns = first(X, g, y, p, inner, (ics[0][1], ics[1][1]) if ics else None)
            ns = [node("$%s$ does not appear, so take $p = %s'$ as a function of $%s$: then $%s'' = p\\,\\frac{dp}{d%s}$, and $\\frac{dp}{d%s} = %s$" % (
                (L(x),) + (L(y),) * 5 + (L(X * g),)), ns)]
            R = []
            for v, cs in V:
                if cs:
                    raise NotThisKind('a range inside')
                v = sp.simplify(v)
                R2, n2 = first(sp.Integer(1), v, x, y, C2, ics.get(0))
                ns.append(node("So $%s' = %s$, which is separable again" % (L(y), L(v.xreplace(plain))), n2))
                R += R2
    conds = []
    for _, cs in R:
        conds += [type(c)(sp.simplify(c.lhs.xreplace(plain)), c.rhs) for c in cs if c not in conds and c not in (sp.true, sp.false)]
    vals, how = fresh([v.xreplace(plain) for v, _ in R], conds)
    c1, c2 = plain[C1], plain[C2]
    for i, v in enumerate(vals):                         # e^(C1 (x + C2)) is C2 e^(C1 x) with another C2, which may also be negative or 0
        if isinstance(v, sp.exp) and sp.expand(v.args[0] - c1 * x - c1 * c2) == 0:
            vals = vals[:i] + [c2 * sp.exp(c1 * x)] + vals[i + 1:]
            ns.append(node('$e^{C_1 C_2}$ is again an arbitrary constant, so write $C_2$ for it'))
    if how:
        ns.append(node('The constant is arbitrary, so $C_1$ is written for $%s$' % how))
    value = vals[0] if len(vals) == 1 else sp.FiniteSet(*vals)
    return value, list(dict.fromkeys(conds)), ns

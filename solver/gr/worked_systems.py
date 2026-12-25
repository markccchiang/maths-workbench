"""Worked steps for systems of equations beyond elimination with numbers: Cramer's rule with letters, equations that are
linear in x^2 and y^2, products x y = c, symmetric systems (Vieta), and products of powers (logarithms).
Each route returns (nodes, solutions as tuples) or None."""
from itertools import permutations

import sympy as sp

from .worked import L, node

pairs = lambda xs, sols: ',\\ '.join('(%s) = (%s)' % (', '.join(map(L, xs)), ', '.join(map(L, s))) for s in sols)


def cramer(eqs, xs):
    """Linear, with letters in the coefficients."""
    try:
        A, b = sp.linear_eq_to_matrix(eqs, xs)
    except Exception:
        return None
    n = len(xs)
    if A.shape != (n, n) or n > 3 or A.has(*xs) or b.has(*xs):
        return None
    D = sp.factor(A.det())
    if D == 0:
        return None
    from .worked_matrix import show
    det = lambda M: '\\det ' + show(M)
    rows, sol = [], []
    for i, x in enumerate(xs):
        M = A.copy()
        M[:, i] = b
        d = sp.factor(M.det())
        v = sp.factor(sp.cancel(d / D))
        rows.append(node('$%s = \\frac{1}{D} %s = \\frac{%s}{%s}%s$' % (L(x), det(M), L(d), L(D), '' if D == 1 else ' = ' + L(v))))
        sol.append(v)
    return [node('The equations are linear. The determinant of the coefficients is $D = %s = %s$, and there is one solution when $D \\ne 0$' % (det(A), L(D))),
            node("By Cramer's rule, replace the column of each unknown by the right-hand sides", rows)], [tuple(sol)]


def in_squares(eqs, xs):
    """Every unknown only as a square (or another whole power), and linear in those."""
    powers = {}
    for x in xs:
        es = {q.exp for e in eqs for q in sp.expand(e).atoms(sp.Pow) if q.base == x}
        if len(es) != 1 or any(sp.expand(e).coeff(x, 1) != 0 for e in eqs):
            return None
        powers[x] = es.pop()
    if not all(p in (2, 3, 4, -1) for p in powers.values()):
        return None
    us = sp.symbols('u v w')[:len(xs)]
    new = [sp.expand(e).subs({x**powers[x]: u for x, u in zip(xs, us)}) for e in eqs]
    if any(e.has(*xs) for e in new):
        return None
    from .worked import system
    r = system(new, list(us))
    if not r or len(r[1]) != 1:
        return None
    if -1 in powers.values() and any(powers[x] == -1 and v == 0 for x, v in zip(xs, r[1][0])):
        return None
    vals = [{1 / v: 1} if powers[x] == -1 else sp.roots(sp.Symbol('t')**powers[x] - v, sp.Symbol('t')) for x, v in zip(xs, r[1][0])]
    if any(len(q) != abs(powers[x]) and v != 0 for q, x, v in zip(vals, xs, r[1][0])):
        return None
    sols = [()]
    for q in vals:
        sols = [s + (z,) for s in sols for z in q]
    return [node('Only %s appear, and the equations are linear in them: put $%s$' % (', '.join('$%s$' % L(x**powers[x]) for x in xs), ',\\ '.join('%s = %s' % (L(u), L(x**powers[x])) for u, x in zip(us, xs))), r[0]),
            node('So $%s$' % ',\\ '.join('%s = %s' % (L(x**powers[x]), L(v)) for x, v in zip(xs, r[1][0]))),
            node('%s: $%s$' % ('Take the roots; every combination solves the equations' if max(powers.values()) > 1 else 'Turn them over', pairs(xs, sols)))], sols


def symmetric(eqs, xs):
    """x + y + z, xy + yz + zx and xyz given: the unknowns are the roots of one polynomial."""
    n = len(xs)
    if n not in (2, 3) or len(eqs) != n:
        return None
    from sympy.polys.specialpolys import symmetric_poly
    E = [sp.expand(symmetric_poly(i, *xs)) for i in range(1, n + 1)]
    val = {}
    for e in eqs:
        for i, s in enumerate(E):
            e = sp.expand(e)
            c = sp.Poly(e, *xs).coeff_monomial(sp.Poly(s, *xs).monoms()[0]) if e.is_polynomial(*xs) else 0
            if c != 0 and not sp.expand(e - c * s).has(*xs):
                val[i] = sp.simplify(-sp.expand(e - c * s) / c)
                break
    if len(val) != n:
        return None
    t = sp.Symbol('t')
    P = t**n + sum((-1)**(i + 1) * val[i] * t**(n - 1 - i) for i in range(n))
    from .worked import equation
    r = equation(sp.expand(P), t)
    if not r or len(r[1]) != n:
        return None
    sols = list(dict.fromkeys(permutations(r[1])))
    return [node("The equations give the sums $%s$. By Vieta's formulas the unknowns are the roots of $%s = 0$" % (
                ',\\ '.join('%s = %s' % (L(E[i]), L(val[i])) for i in range(n)), L(sp.expand(P))), r[0]),
            node('Any order of the roots is a solution: $%s$' % pairs(xs, sols))], sols


def product(eqs, xs):
    """x y = c and another polynomial equation: put y = c/x into it."""
    if len(eqs) != 2 or len(xs) != 2:
        return None
    from .worked import equation, roots_text
    for i in (0, 1):
        if not all(e.is_polynomial(*xs) for e in eqs):
            return None
        x, y = xs
        c = sp.expand(eqs[i]).coeff(x * y) if sp.degree(eqs[i], y) == 1 else 0
        rest = sp.expand(eqs[i] - c * x * y)
        if c == 0 or sp.sympify(c).has(x, y) or rest.has(x, y) or rest == 0:
            continue
        v = sp.simplify(-rest / c)
        g = sp.expand(sp.fraction(sp.together(eqs[1 - i].subs(y, v / x)))[0])
        r = equation(g, x)
        if not r:
            # a polynomial in x^2
            s = sp.Symbol('s')
            h = g.subs(x**4, s**2).subs(x**2, s)
            r2 = equation(h, s) if not h.has(x) else None
            if not r2:
                return None
            roots = [w for q in r2[1] for w in (-sp.sqrt(q), sp.sqrt(q))]
            r = [node('With $s = %s$ this is $%s = 0$' % (L(x**2), L(h)), r2[0]), node('So $%s$' % roots_text(x, roots))], roots
        sols = [(z, sp.simplify(v / z)) for z in r[1]]
        return [node('From $%s = %s$ neither unknown is zero, so $%s = %s$' % (L(x * y), L(v), L(y), L(v / x))),
                node('Put it into the other equation and multiply by the denominator: $%s = 0$' % L(g), r[0]),
                node('With $%s = %s$ the solutions are $%s$' % (L(y), L(v / x), pairs(xs, sols)))], sols
    return None


def by_logs(eqs, xs):
    """Products of powers with the unknowns in the exponents: logarithms make them linear."""
    new, rows = [], []
    for e in eqs:
        t = sp.Add.make_args(e)
        if e.is_polynomial(*xs):
            new.append(e)
            continue
        if len(t) != 2:
            return None
        A, B = (t[0], -t[1]) if not t[1].has(*xs) or t[1].could_extract_minus_sign() else (t[1], -t[0])
        bases = {q.base for q in A.atoms(sp.Pow) | B.atoms(sp.Pow) if q.exp.has(*xs)} | ({sp.E} if e.has(sp.exp) else set())
        if not bases or not all(b.is_positive and b != 1 for b in bases):
            return None
        b = min(bases, key=sp.default_sort_key)
        g = sp.simplify(sp.expand(sp.expand_log(sp.log(A) - sp.log(B), force=True) / sp.log(b)))
        g = sp.expand(sp.simplify(g))
        if not g.is_polynomial(*xs):
            return None
        new.append(g)
        rows.append(node('Take the logarithm to base $%s$ of $%s = %s$: $%s = 0$' % (L(b), L(A), L(B), L(g))))
    if not rows:
        return None
    from .worked import system
    r = system(new, xs)
    return (rows + r[0], r[1]) if r else None


def cleared(eqs, xs):
    """Unknowns in denominators: multiply up, solve, and keep the solutions that make no denominator zero."""
    if all(e.is_polynomial(*xs) for e in eqs):
        return None
    new, dens, rows = [], [], []
    for e in eqs:
        n, d = sp.fraction(sp.together(e))
        if not (n.is_polynomial(*xs) and d.is_polynomial(*xs)):
            return None
        new.append(sp.expand(n))
        if d.has(*xs):
            dens.append(d)
            rows.append(node('Multiply $%s = 0$ by $%s$, which must not be zero: $%s = 0$' % (L(e), L(d), L(sp.expand(n)))))
    from .worked import system
    r = None
    for h in (system, symmetric, in_squares, product):
        try:
            r = h(new, xs)
        except Exception:
            r = None
        if r:
            break
    if not r:
        return None
    keep = [s for s in r[1] if all(sp.simplify(d.subs(dict(zip(xs, s)), simultaneous=True)) != 0 for d in dens)]
    return rows + r[0] + ([node('Drop the solutions that make a denominator zero; what is left is $%s$' % pairs(xs, keep))] if len(keep) < len(r[1]) else []), keep


ROUTES = [cramer, symmetric, in_squares, product, cleared, by_logs]


def more(eqs, xs):
    for h in ROUTES:
        try:
            r = h(eqs, xs)
        except Exception:
            r = None
        if r:
            yield r

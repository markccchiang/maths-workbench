"""Second-order equations without x, F(y, y', y'') = 0, as in a textbook: y' = p(y) and y'' = p dp/dy give a first-order
equation for p(y). Then dx = dy / p(y), so x = int dy/p + C2. Starting values y(a) = b, y'(a) = c fix p(b) = c first, then x - a = int_b^y du/p(u).

solve(data) -> [(branches y = ... where x = H(y) can be solved for y, x = H(y) as sp.Eq, p(u))]; raises NotThisKind.
"""
import sympy as sp

from .clock import TimeUp, limit


class NotThisKind(Exception):
    pass


def simple(e, seconds=4):
    try:
        with limit(seconds):
            return sp.simplify(e)
    except TimeUp:
        return e


def first_order(d):
    """The equation for p(u), u standing for y, and the names used."""
    if d['n'] != 2:
        raise NotThisKind('not of second order')
    x, (Y0, Y1, Y2) = d['x'], d['Y'][:3]
    if x in d['eq'].free_symbols or Y0 not in d['eq'].free_symbols:
        raise NotThisKind('x appears, or y does not')
    u = sp.Symbol('u')
    P = sp.Function('p')(u)
    return d['eq'].xreplace({Y2: P * P.diff(u), Y1: P, Y0: u}), u, P


def ps(eq, u, P, ics, seconds):
    """Solutions p(u) of the first-order equation, explicit only."""
    out = []
    for kw in ([dict(ics=ics)] if ics else []) + [dict()]:
        try:
            with limit(seconds):
                sol = sp.dsolve(eq, P, **kw)
        except Exception:
            continue
        for q in (sol if isinstance(sol, list) else [sol]):
            if isinstance(q, sp.Eq) and q.lhs == P and not q.rhs.has(P.func, sp.Integral):
                out.append(q.rhs)
        if out:
            return out, bool(kw)
    return out, False


def solve(d, seconds=20):
    eq, u, P = first_order(d)
    x, Y0 = d['x'], d['Y'][0]
    ics = {k: (a, v) for k, a, v in d['ics']}
    both = len(ics) == 2 and ics[0][0] == ics[1][0]
    if ics and not both:
        raise NotThisKind('the starting values are not both at one point')
    a, b, c = (ics[0][0], ics[0][1], ics[1][1]) if both else (None, None, None)
    ps_, fixed = ps(eq, u, P, {P.subs(u, b): c} if both else None, seconds / 2)
    if not ps_:
        raise NotThisKind('no p(y) found')
    out = []
    for p in ps_:
        if p == 0 or (both and not fixed):
            continue
        if both and simple(p.subs(u, b) - c) != 0:
            continue
        if both:                                              # x - a = int_b^y du / p(u)
            t = sp.Dummy('t')
            try:
                with limit(seconds / 2):
                    H = sp.integrate(1 / p.subs(u, t), (t, b, Y0))
            except TimeUp:
                continue
            if H.has(sp.Integral) or H.has(sp.Piecewise):
                continue
            rel = sp.Eq(x, a + simple(H))
        else:
            try:
                with limit(seconds / 2):
                    H = sp.integrate(1 / p, u, conds='none')
            except TimeUp:
                continue
            if isinstance(H, sp.Piecewise):                   # the general case; C1 = 0 is a special one
                H = H.args[0][0]
            if H.has(sp.Integral):
                continue
            rel = sp.Eq(x, simple(H.subs(u, Y0)) + sp.Symbol('C2'))
        try:
            with limit(6):
                ys = [q for q in sp.solve(rel, Y0) if not q.has(sp.LambertW, sp.RootOf, sp.CRootOf)]
        except Exception:
            ys = []
        out.append((ys, rel, p))
    if not out:
        raise NotThisKind('the integral of dy/p has no closed form')
    return out

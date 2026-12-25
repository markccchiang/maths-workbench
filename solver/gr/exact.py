"""Exact equations M(x, y) + N(x, y) y' = 0, as in a textbook: when M_y = N_x there is an F with F_x = M and F_y = N, and the
solutions are F(x, y) = C. When not, an integrating factor depending on x alone, or on y alone, may make it exact:
mu(x) = exp(int (M_y - N_x)/N dx) when that quotient has no y, mu(y) = exp(int (N_x - M_y)/M dy) when it has no x.

solve(data) -> (F(x, y) = value as sp.Eq, steps); raises NotThisKind.
"""
import sympy as sp

from .clock import TimeUp, limit


class NotThisKind(Exception):
    pass


def simple(e):
    try:
        with limit(4):
            return sp.simplify(e)
    except TimeUp:
        return e


def parts(d, cleared=False):
    """M and N of M + N y' = 0: as the equation is written, or (cleared) after multiplying out its denominator."""
    if d['n'] != 1:
        raise NotThisKind('not of first order')
    x, Y0, Y1 = d['x'], d['Y'][0], d['Y'][1]
    e = d['eq']
    if cleared:
        num, den = sp.fraction(sp.together(e))                # (M + N y')/D = 0 is M + N y' = 0 where D is not 0
        if den.has(Y1):
            raise NotThisKind("y' in a denominator")
        e = sp.expand(num)
    if simple(sp.diff(e, Y1, 2)) != 0:
        raise NotThisKind("the equation is not linear in y'")
    N = simple(sp.diff(e, Y1))
    M = simple(e.subs(Y1, 0))
    if N == 0 or M == 0 or M.has(Y1) or N.has(Y1):
        raise NotThisKind('no M and N')
    return x, Y0, M, N


def solve(d):
    """As the equation is written first, then with its denominator cleared."""
    try:
        return potential(d, False)
    except NotThisKind:
        return potential(d, True)


def potential(d, cleared):
    x, Y0, M, N = parts(d, cleared)
    steps = dict(M=M, N=N, mu=sp.Integer(1), by=None)
    gap = simple(sp.diff(M, Y0) - sp.diff(N, x))
    if gap != 0:
        r = simple(gap / N)
        if Y0 not in r.free_symbols:
            mu, steps['by'] = sp.exp(sp.integrate(r, x)), x
        else:
            r = simple(-gap / M)
            if x in r.free_symbols:
                raise NotThisKind('not exact, and no integrating factor of x alone or of y alone')
            mu, steps['by'] = sp.exp(sp.integrate(r, Y0)), Y0
        if mu.has(sp.Integral):
            raise NotThisKind('the integrating factor has no closed form')
        mu = simple(sp.powsimp(sp.expand_log(mu, force=True), force=True))
        steps['mu'] = mu
        M, N = simple(mu * M), simple(mu * N)
        if simple(sp.diff(M, Y0) - sp.diff(N, x)) != 0:
            raise NotThisKind('the factor does not make it exact')
    F = None
    for u, U, v, V in ((M, x, N, Y0), (N, Y0, M, x)):        # int M dx first, then int N dy first: the real form is kept
        try:
            G = integ(u, U)
            rest = simple(v - sp.diff(G, V))
            if U in rest.free_symbols:
                continue
            G = G + integ(rest, V)
        except TimeUp:
            continue
        if G.has(sp.Integral):
            continue
        if F is None or not G.has(sp.I):                 # the first found, unless a later one has no i
            F = G
        if not G.has(sp.I):
            break
    if F is None:
        raise NotThisKind('no potential with a closed form')
    F = simple(F)
    if d['ics']:
        (k, a, v), = d['ics']
        value = simple(F.subs({x: a, Y0: v}))
    else:
        value = sp.Symbol('C1')
    steps.update(F=F, M_=M, N_=N)
    return sp.Eq(F, value), steps


def integ(e, v, seconds=8):
    """An antiderivative for the generic case (not the cases SymPy splits off, such as y = 0)."""
    with limit(seconds):
        r = sp.integrate(e, v, conds='none')
    if isinstance(r, sp.Piecewise):
        r = r.args[0][0]
    return r


def explicit(eq, Y0, seconds=6):
    """The branches of y when F(x, y) = C can be solved for y simply, else None."""
    try:
        with limit(seconds):
            ys = sp.solve(eq, Y0)
    except (TimeUp, NotImplementedError, Exception):
        return None
    if not ys or any(q.has(sp.RootOf, sp.CRootOf, sp.LambertW) or sp.count_ops(q) > 40 for q in ys):
        return None
    return ys


def clairaut(d, seconds=6):
    """y = x y' + psi(y'): the general solution y = C x + psi(C), the lines whose envelope is the singular solution."""
    if d['n'] != 1:
        raise NotThisKind('not of first order')
    x, Y0, Y1 = d['x'], d['Y'][0], d['Y'][1]
    try:
        with limit(seconds):
            ys = sp.solve(d['eq'], Y0)
    except (TimeUp, NotImplementedError, Exception):
        raise NotThisKind('not solved for y')
    for y in ys:
        psi = sp.expand(y - x * Y1)
        if x not in psi.free_symbols and Y0 not in psi.free_symbols:
            C = sp.Symbol('C1')
            return C * x + psi.subs(Y1, C)
    raise NotThisKind('not of the form y = x y\' + psi(y\')')



def slope(d, seconds=6):
    """y' as a function of x and y, when the equation gives one."""
    x, Y0, Y1 = d['x'], d['Y'][0], d['Y'][1]
    try:
        M, N = parts(d)[2:]
        return simple(-M / N)
    except NotThisKind:
        pass
    try:
        with limit(seconds):
            S = sp.solve(d['eq'], Y1)
    except (TimeUp, Exception):
        raise NotThisKind('not solved for the slope')
    if len(S) != 1:
        raise NotThisKind('not one slope')
    return S[0]


def homogeneous(d, seconds=12):
    """y' = S(x, y) with S of degree 0, perhaps after moving the origin to where two lines a x + b y + c cross: y = v x
    separates, into int dv / (S(1, v) - v) = ln x + C. -> (F(x, y) = C, what was found on the way)."""
    if d['n'] != 1 or d['ics']:
        raise NotThisKind('not of first order, or with a starting value')
    x, Y0, Y1 = d['x'], d['Y'][0], d['Y'][1]
    S = slope(d)
    lines = []
    for q in sp.preorder_traversal(S):
        if isinstance(q, sp.Add) and q.free_symbols & {x, Y0} and q.is_polynomial(x, Y0):
            P = sp.Poly(q, x, Y0)
            if P.total_degree() == 1 and P.coeff_monomial(1) != 0 and all(not c.free_symbols for c in P.coeffs()) and q not in lines:
                lines.append(q)
    shifts = [(sp.Integer(0), sp.Integer(0))]
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            hk = sp.solve([lines[i], lines[j]], [x, Y0], dict=True)
            if len(hk) == 1 and len(hk[0]) == 2 and (hk[0][x], hk[0][Y0]) not in shifts:
                shifts.append((hk[0][x], hk[0][Y0]))
    X, v = sp.Symbol('X', positive=True), sp.Symbol('v')
    for h, k in shifts:
        try:
            with limit(seconds):
                f1 = simple(S.xreplace({x: X + h, Y0: v * X + k}))       # S(X, vX): free of X when S is of degree 0
                if X in f1.free_symbols:
                    continue
                den = simple(f1 - v)
                if den == 0:
                    continue
                G = integ(1 / den, v)
                if G.has(sp.Integral):
                    continue
                F = sp.log(x - h) - G.xreplace({v: (Y0 - k) / (x - h)})
                return sp.Eq(simple(F), sp.Symbol('C1')), dict(S=S, h=h, k=k, f1=f1, den=den, G=G, v=v, X=X)
        except TimeUp:
            continue
    raise NotThisKind('not homogeneous, even after moving the origin')

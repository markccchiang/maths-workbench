"""Linear differential equations by a trial solution (undetermined coefficients, with logarithms and poles).

For c_n y^(n) + ... + c_0 y = g, with coefficients rational in x and g a sum of terms
    R(x) e^(E) (sin(w) or cos(w) or 1) ln(u)^j        (R rational, E and w polynomials in x, u linear in x),
the trial solution has the same kinds of terms, with every R(x) given unknown coefficients. Matching terms gives
linear equations for the unknowns, solved exactly. Solutions of the homogeneous equation are added where they are
known, and the initial conditions are more linear equations. The result goes through the usual check.
"""
import sympy as sp
from sympy.simplify.fu import TR8

from .clock import TimeUp, limit
from .fns import to_sympy

S, C, G = sp.Symbol('S_'), sp.Symbol('C_'), sp.Symbol('G_')           # sin w, cos w, ln u
MOST = 90                                                              # unknowns


class NotThisKind(Exception):
    pass


def linear(d):
    """([c_0, ..., c_n], g) of the equation, or NotThisKind."""
    x, Y = d['x'], d['Y']
    e = sp.expand(to_sympy(d['eq']))
    c = [sp.diff(e, Yk) for Yk in Y]
    if any(ck.has(*Y) for ck in c):
        raise NotThisKind('not linear')
    g = sp.expand(-e.xreplace({Yk: sp.Integer(0) for Yk in Y}))
    c = [sp.together(ck) for ck in c]
    if not all(ck.is_rational_function(x) for ck in c) or c[-1] == 0:
        raise NotThisKind('coefficients')
    return c, g


def term(t, x):
    """(E, w, u, j, coefficient with S or C) of one product."""
    R, E, w, u, j, trig = sp.Integer(1), sp.Integer(0), None, None, 0, sp.Integer(1)
    for q in sp.Mul.make_args(sp.factor(t) if sp.fraction(t)[1].has(sp.exp, sp.Pow) and not sp.fraction(t)[1].is_polynomial(x) else t):
        b, k = q.as_base_exp()
        if not q.has(x):
            R *= q
        elif isinstance(q, sp.exp) or b == sp.E:
            E += q.args[0] if isinstance(q, sp.exp) else k
        elif isinstance(q, (sp.sin, sp.cos)) and w is None:
            w, trig = q.args[0], S if isinstance(q, sp.sin) else C
        elif isinstance(b, sp.log) and k.is_Integer and 0 < k <= 4 and u is None and sp.degree(b.args[0], x) == 1:
            u, j = b.args[0], int(k)
        elif q.is_rational_function(x):
            R *= q
        else:
            raise NotThisKind('term %s' % q)
    if not E.is_polynomial(x) or w is not None and not w.is_polynomial(x):
        raise NotThisKind('exponent')
    E = sp.expand(E)
    const = E.subs(x, 0)
    return sp.expand(E - const), w, u, j, R * sp.exp(const) * trig


def groups(g, x):
    """{(E, w): [(u, j, coefficient)]}: each group is matched on its own."""
    out = {}
    g = sp.expand(TR8(sp.expand(g.rewrite((sp.sinh, sp.cosh), sp.exp))))
    for t in sp.Add.make_args(g):
        if t == 0:
            continue
        E, w, u, j, r = term(t, x)
        if w is not None and w.could_extract_minus_sign():
            w, r = -w, r.subs(S, -S)
        if w is not None and w.subs(x, 0) != 0 and sp.degree(w, x) == 1:          # sin(ax + b): expand the shift
            b = w.subs(x, 0)
            w = sp.expand(w - b)
            r = sp.expand(r.subs({S: S * sp.cos(b) + C * sp.sin(b), C: C * sp.cos(b) - S * sp.sin(b)}, simultaneous=True))
        out.setdefault((E, w), []).append((u, j, r))
    return out


def poles(r, x):
    """[(linear factor, order)] of the denominator."""
    den = sp.fraction(sp.together(r))[1]
    out = []
    for q, k in sp.factor_list(den, x)[1] if den.has(x) else []:
        if sp.degree(q, x) != 1:
            raise NotThisKind('a quadratic denominator')
        out.append((q, k))
    return out


def ansatz(E, w, parts, c, x, new, zeros):
    """Trial terms for one group: [(unknown, its term)], and {ln symbol: u}."""
    n = len(c) - 1
    P, deg, us = {}, 0, {}
    for u, j, r in parts:
        num, den = sp.fraction(sp.together(r))
        deg = max(deg, sp.degree(sp.expand(num.subs({S: 1, C: 1}) if sp.expand(num.subs({S: 1, C: 1})) != 0 else num.subs({S: 1, C: 2})), x)
                  - sp.degree(den, x))
        for q, k in poles(r, x):
            P[q] = max(P.get(q, 0), k)
        if u is not None:
            us[u] = max(us.get(u, 0), j)
    logs = {}                                                         # linear factor -> (its ln's argument, highest power)
    for u, j in us.items():
        q = sp.factor_list(u, x)[1][0][0]
        logs[q] = (u, j)
    for q in P:
        logs.setdefault(q, (q, 1))                                    # integrating a pole can give a logarithm
    for q, _ in sp.factor_list(sp.fraction(sp.together(c[-1]))[0], x)[1] if zeros and c[-1].has(x) else []:
        if sp.degree(q, x) == 1:
            logs.setdefault(q, (q, 1))                                # and so can a zero of the leading coefficient
    letters = {}
    out = []
    trigs = (S, C) if w is not None else (sp.Integer(1),)
    top = int(deg) + n + 1
    base = [x**k for k in range(max(top, n) + 1)] + [q**-k for q, m in P.items() for k in range(1, m + 1)]
    for q, (u, j) in logs.items():
        if q not in P:
            base += [q**-k for k in range(1, n + 1)]
    for i, (q, (u, j)) in enumerate(logs.items()):
        g = sp.Symbol('G_%d' % i)
        letters[g] = u
    logsyms = [(sp.Integer(1))] + [g**k for g, (q, (u, j)) in zip(letters, logs.items()) for k in range(1, j + 1)]
    for l in logsyms:
        for t in trigs:
            for b in base:
                out.append((new(), b * t * l))
    if len(out) > MOST:
        raise NotThisKind('too many unknowns')
    return out, letters


def derive(f, E, w, letters, x):
    """d/dx of f e^E, divided by e^E, with S, C and the logarithms as symbols."""
    r = sp.diff(f, x) + sp.diff(E, x) * f
    if w is not None:
        dw = sp.diff(w, x)
        r += dw * (C * sp.diff(f, S) - S * sp.diff(f, C))
    for g, u in letters.items():
        r += sp.diff(u, x) / u * sp.diff(f, g)
    return r


def back(f, E, w, letters):
    r = f.xreplace({g: sp.log(u) for g, u in letters.items()})
    if w is not None:
        r = r.xreplace({S: sp.sin(w), C: sp.cos(w)})
    return r * sp.exp(E)


def match(c, E, w, parts, x, new, zeros=False):
    """The trial solution of one group with its matched unknowns: (trial, y with free unknowns left, unknowns)."""
    terms, letters = ansatz(E, w, parts, c, x, new, zeros)
    inv = {u: g for g, u in letters.items()}
    rhs = sum((r * (inv[u]**j if u is not None else 1) for u, j, r in parts), sp.Integer(0))
    gens = [S, C] + list(letters)
    eqs = {}

    def collect(expr, put):
        """Coefficients of expr (polynomial in the symbols, rational in x), over one common denominator."""
        for m, k in sp.Poly(sp.expand(expr), *gens).terms():
            put(m, k)
    cols = []
    for a, t in terms:
        D = [t]
        for _ in range(len(c) - 1):
            D.append(sp.expand(derive(D[-1], E, w, letters, x)))
        col = {}
        collect(sum(ck * dk for ck, dk in zip(c, D)), lambda m, k: col.__setitem__(m, k))
        cols.append((a, col))
    right = {}
    collect(rhs, lambda m, k: right.__setitem__(m, k))
    keys = set(right) | {m for _, col in cols for m in col}
    for m in keys:
        e = sum((a * col[m] for a, col in cols if m in col), sp.Integer(0)) - right.get(m, 0)
        num = sp.fraction(sp.together(e))[0]
        eqs[m] = sp.Poly(num, x).coeffs() if num.has(x) else [num]
    unknowns = [a for a, _ in terms]
    flat = [q for Q in eqs.values() for q in Q if q != 0]
    sol = sp.linsolve(flat, unknowns) if flat else sp.FiniteSet(tuple(unknowns))
    if not sol:
        raise NotThisKind('no trial solution of this form')
    vals = dict(zip(unknowns, next(iter(sol))))
    y = sum((vals[a] * t for a, t in terms), sp.Integer(0))
    return back(y, E, w, letters), [a for a in unknowns if vals[a] == a]


def homogeneous(c, x, seconds=6):
    """Independent solutions of the homogeneous equation; [] when they are not found."""
    n = len(c) - 1
    ratio = [sp.cancel(ck / c[-1]) for ck in c]
    if not any(r.has(x) for r in ratio):
        r = sp.Symbol('r')
        roots = sp.roots(sp.Poly(sum(q * r**k for k, q in enumerate(ratio)), r), cubics=False, quartics=False)
        if sum(roots.values()) != n:
            return []
        out, done = [], set()
        for z, m in roots.items():
            re, im = z.as_real_imag()
            if im.has(sp.re, sp.im, sp.arg, sp.atan2):
                re, im = z, sp.Integer(0)                             # letters: keep the exponentials
            if im == 0:
                out += [x**k * sp.exp(re * x) for k in range(m)]
            elif (re, sp.Abs(im)) not in done:
                done.add((re, sp.Abs(im)))
                out += [x**k * sp.exp(re * x) * f(sp.Abs(im) * x) for k in range(m) for f in (sp.cos, sp.sin)]
        return out if len(out) == n else []
    y = sp.Function('y')(x)
    try:
        with limit(seconds):
            s = sp.dsolve(sum(ck * (y.diff(x, k) if k else y) for k, ck in enumerate(c)), y)
    except (TimeUp, Exception):
        return []
    if not isinstance(s, sp.Eq) or s.lhs != y or s.rhs.has(sp.Integral, sp.O, sp.Order, sp.Derivative):
        return []
    K = sorted((k for k in s.rhs.free_symbols if k.name.startswith('C') and k.name[1:].isdigit()), key=str)
    return [sp.diff(s.rhs, k) for k in K] if len(K) == n else []


def fit(y, free, ics, x):
    """y with the free unknowns chosen to meet the conditions, or None. What stays free is returned too."""
    eqs = []
    for k, a, v in ics:
        e = (sp.diff(y, x, k) if k else y).subs(x, a) - v
        if e.has(sp.nan, sp.zoo, sp.oo):
            return None
        eqs.append(sp.expand(e))
    if not free:
        return (y, []) if all(sp.simplify(e) == 0 for e in eqs) else None
    s = sp.linsolve(eqs, free) if eqs else sp.FiniteSet(tuple(free))
    if not s:
        return None
    s = dict(zip(free, next(iter(s))))
    return y.subs(s), [a for a in free if s[a] == a]


def solve(d):
    """dict(particular, homogeneous, value, general) or NotThisKind. d is the data of an 'ode' problem."""
    x, n = d['x'], d['n']
    c, g = linear(d)
    count = iter(range(10**6))
    new = lambda: sp.Symbol('a_%d' % next(count))
    y, free = sp.Integer(0), []
    for (E, w), parts in groups(g, x).items():
        try:
            q, f = match(c, E, w, parts, x, new)
        except NotThisKind:
            q, f = match(c, E, w, parts, x, new, zeros=True)
        y, free = y + q, free + f
    ics = [(k, to_sympy(a), to_sympy(v)) for k, a, v in d['ics']]
    plain = y.xreplace({a: sp.Integer(0) for a in free})
    if len(ics) == n:                                # the trial terms may already meet the conditions
        r = fit(y, free, ics, x)
        if r and not r[1]:
            return dict(particular=plain, homogeneous=[], value=r[0], g=g, c=c, free=bool(free))
    H = homogeneous(c, x)
    if not H:
        raise NotThisKind('homogeneous solutions not found')
    K = [sp.Symbol('k_%d' % (i + 1)) for i in range(n)]
    eqs = [sp.expand((sp.diff(q, x, k) if k else q).subs(x, a) - v) for q in (plain + sum(k * h for k, h in zip(K, H)),) for k, a, v in ics]
    if any(e.has(sp.nan, sp.zoo, sp.oo) for e in eqs):
        raise NotThisKind('conditions')
    s = sp.linsolve(eqs, K) if eqs else sp.FiniteSet(tuple(K))
    if not s:
        raise NotThisKind('conditions')
    vals = list(next(iter(s)))
    left = [k for k, q in zip(K, vals) if k == q]
    name = {k: sp.Symbol('C%d' % (i + 1)) for i, k in enumerate(left)}
    v = plain + sum(sp.radsimp(sp.simplify(q)).subs(name) * h for q, h in zip(vals, H))
    return dict(particular=plain, homogeneous=H, value=v, g=g, c=c, free=False)

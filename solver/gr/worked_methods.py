"""Worked steps for the methods of gr/exact.py and gr/reduce.py: exact equations and integrating factors, homogeneous
equations (also after moving the origin), Clairaut's equation, and second-order equations without x by y' = p(y).
Each route works the method again, and is shown only when it ends in the answer on the page."""
import sympy as sp

from .worked import L, node, same


def names(d):
    """The page's letters for the solver's holder symbols: y for Y0, p for y', and y(x)."""
    y = sp.Symbol(d['f'])
    return y, {d['Y'][0]: y}


def shown(e, d):
    return L(sp.sympify(e).xreplace(names(d)[1]))


def bracket(e, d):
    return '\\left(%s\\right)' % shown(e, d) if sp.sympify(e).is_Add else shown(e, d)


def ending(d, a, rel=None):
    """The last step: the answer as it is on the page."""
    y = L(sp.Function(d['f'])(d['x']))
    v = a.value
    if isinstance(v, sp.Eq):
        how = 'So' if rel is not None and rel.lhs == v.lhs else 'Simplified (a function of a constant is again a constant),'
        return node('%s the solution is given implicitly by $%s = %s$' % (how, shown(v.lhs, d), shown(v.rhs, d)))
    vs = list(v.args) if isinstance(v, sp.FiniteSet) else [v]
    return node('Solve for $%s$: $%s$' % (L(sp.Symbol(d['f'])), ',\\quad '.join('%s = %s' % (y, L(t)) for t in vs)))


def agrees(d, a, rel, ys):
    """The answer on the page is one this route found: one of its branches, all of them, or the relation itself."""
    v = a.value
    if isinstance(v, sp.Eq):
        return isinstance(rel, sp.Eq)
    vs = list(v.args) if isinstance(v, sp.FiniteSet) else [v]
    return bool(ys) and all(any(same(t, u) for u in ys) for t in vs)


def exact_steps(p, a, factor=True):
    from .exact import NotThisKind, explicit, solve
    d = p.data
    try:
        rel, s = solve(d)
    except NotThisKind:
        return None
    if s['by'] is not None and not factor:
        return None
    ys = explicit(rel, d['Y'][0]) or []
    if not agrees(d, a, rel, ys):
        return None
    x, Y0 = d['x'], d['Y'][0]
    y = L(names(d)[0])
    M, N = s['M'], s['N']
    ns = [node('Write it as $M\\,dx + N\\,d%s = 0$ with $M = %s$ and $N = %s$' % (y, shown(M, d), shown(N, d)))]
    My, Nx = sp.diff(M, Y0), sp.diff(N, x)
    if s['by'] is None:
        ns.append(node('It is exact: $\\frac{\\partial M}{\\partial %s} = %s = \\frac{\\partial N}{\\partial x}$' % (y, shown(sp.simplify(My), d))))
    else:
        r = sp.simplify((My - Nx) / N) if s['by'] == x else sp.simplify((Nx - My) / M)
        frac = '\\frac{M_%s - N_x}{N}' % y if s['by'] == x else '\\frac{N_x - M_%s}{M}' % y
        ns.append(node('It is not exact: $\\frac{\\partial M}{\\partial %s} = %s$ but $\\frac{\\partial N}{\\partial x} = %s$' % (y, shown(sp.simplify(My), d), shown(sp.simplify(Nx), d))))
        v = L(x) if s['by'] == x else y
        ns.append(node('But $%s = %s$ depends on $%s$ alone, so $\\mu(%s) = \\exp\\left(\\int %s\\,d%s\\right) = %s$ is an integrating factor' % (
            frac, shown(r, d), v, v, shown(r, d), v, shown(s['mu'], d))))
        ns.append(node('Multiplied by $\\mu$, the equation $%s\\,dx + %s\\,d%s = 0$ is exact' % (bracket(s['M_'], d), bracket(s['N_'], d), y)))
    F = s['F']
    ns.append(node('Find $F$ with $F_x = M$ and $F_%s = N$: integrating $M$ in $x$, then fixing the part with $%s$ alone, $F = %s$' % (y, y, shown(F, d))))
    if d['ics']:
        (_, at, val), = d['ics']
        ns.append(node('The solutions are $F = C$; the condition $%s(%s) = %s$ gives $C = %s$' % (y, L(at), L(val), shown(rel.rhs, d))))
    else:
        ns.append(node('The solutions are the curves $F = C$'))
    ns.append(ending(d, a, rel))
    return ns


def homogeneous_steps(p, a):
    from .exact import NotThisKind, explicit, homogeneous
    d = p.data
    try:
        rel, s = homogeneous(d)
    except NotThisKind:
        return None
    ys = explicit(rel, d['Y'][0]) or []
    if not agrees(d, a, rel, ys):
        return None
    x = d['x']
    y = L(names(d)[0])
    h, k, v = s['h'], s['k'], s['v']
    ns = [node("Solved for the slope, $%s' = %s$" % (y, shown(s['S'], d)))]
    if h or k:
        X, Y = sp.Symbol('X'), sp.Symbol('Y')
        ns.append(node('The lines in it cross at $(%s, %s)$. Move the origin there: $x = %s$, $%s = %s$; then $\\frac{dY}{dX}$ is a function of $\\frac{Y}{X}$ alone' % (
            L(h), L(k), L(X + h), y, L(Y + k))))
        sub = 'Y = vX'
        base = 'X'
    else:
        ns.append(node("The right side keeps its value when $x$ and $%s$ are both multiplied by $t$: the equation is homogeneous" % y))
        sub, base = '%s = v x' % y, 'x'
    ns.append(node("Take $%s$: then $%s' = v + %s v'$, and $%s v' = %s$, which is separable" % (sub, y if base == 'x' else 'Y', base, base, L(s['den']))))
    ns.append(node('Separate and integrate: $\\int %s\\,dv = %s = \\ln %s + C$' % (L(sp.factor(1 / s['den'])), L(s['G']), base)))
    back = 'v = \\frac{%s}{x}' % y if not (h or k) else 'v = \\frac{%s}{%s}' % (L(names(d)[0] - k), L(x - h))
    ns.append(node('Put back $%s$: $%s = C$' % (back, shown(rel.lhs, d))))
    ns.append(ending(d, a, rel))
    return ns


def clairaut_steps(p, a):
    from .exact import NotThisKind, clairaut
    d = p.data
    if isinstance(a.value, sp.Eq) or d['ics']:
        return None
    try:
        v = clairaut(d)
    except NotThisKind:
        return None
    if not same(v, a.value):
        return None
    x, C = d['x'], sp.Symbol('C1')
    y, P = L(names(d)[0]), sp.Symbol('p')
    psi = sp.simplify(v - C * x).subs(C, P)
    return [node("This is Clairaut's equation, $%s = x %s' + \\psi(%s')$ with $\\psi(p) = %s$" % (y, y, y, L(psi))),
            node("Differentiate: $%s' = %s' + x %s'' + \\psi'(%s') %s''$, so $%s''\\left(x + \\psi'(%s')\\right) = 0$" % (y, y, y, y, y, y, y)),
            node("$%s'' = 0$ gives $%s' = C$, a constant; put it back: $%s = C x + \\psi(C) = %s$" % (y, y, y, L(a.value))),
            node("(The other factor, $x + \\psi'(%s') = 0$, gives the singular solution, the envelope of these lines)" % y)]


def reduce_steps(p, a):
    from .reduce import NotThisKind, solve
    d = p.data
    try:
        found = solve(d)
    except NotThisKind:
        return None
    for ys, rel, P in found:
        if agrees(d, a, rel, ys):
            break
    else:
        return None
    x = d['x']
    y = L(names(d)[0])
    u = sp.Symbol('u')
    ns = [node("There is no $x$ in it. Take $%s' = p(%s)$ as the new unknown: then $%s'' = \\frac{dp}{dx} = \\frac{dp}{d%s}\\,\\frac{d%s}{dx} = p\\,\\frac{dp}{d%s}$" % (y, y, y, y, y, y)),
          node('This leaves an equation of first order for $p(%s)$, with the solution $p = %s$' % (y, L(P.subs(u, names(d)[0])))) ]
    if d['ics']:
        (_, at, v0), (_, _, v1) = sorted(d['ics'])
        ns[-1]['t'] += ', where $p(%s) = %s$ from the conditions' % (L(v0), L(v1))
        ns.append(node("Then $\\frac{d%s}{dx} = p$, so $%s = \\int_{%s}^{%s} \\frac{dt}{p(t)}$, which gives $%s = %s$" % (y, L(x - at), L(v0), y, L(x), shown(rel.rhs, d))))
    else:
        ns.append(node("Then $\\frac{d%s}{dx} = p$, so $x = \\int \\frac{d%s}{p} = %s$" % (y, y, shown(rel.rhs, d))))
    if not isinstance(a.value, sp.Eq):
        ns.append(ending(d, a))
    else:
        ns.append(node('So the solution is $%s = %s$' % (L(x), shown(rel.rhs, d))))
    return ns


def exact_as_it_stands(p, a):
    return exact_steps(p, a, factor=False)


# an exact equation first, then a homogeneous one, and only then an integrating factor: the method a textbook would choose
ROUTES = {'exact': (clairaut_steps, exact_as_it_stands, homogeneous_steps, exact_steps), 'reduce': (reduce_steps,)}

"""A transform that SymPy finds in pieces along k, as nested Piecewise expressions with conditions such as k**2 < 4 and
k**(-2) < 1/4: flatten them, read each condition as an interval of k > 0, and join the pieces into one answer when together
they cover every k > 0 but finitely many points (where the transform may take a value in between, as that of sin(x)/x does at k = 1)."""
import sympy as sp

BAD = (sp.Integral, sp.meijerg, sp.nan, sp.zoo)


def interval(c, k):
    """The set of k > 0 where c holds, or None."""
    if c == sp.true:
        return sp.Interval.open(0, sp.oo)
    try:
        if c.free_symbols != {k}:
            return None
        z = sp.Dummy('z', real=True)                   # as_set needs a variable that may be negative
        return c.xreplace({k: z}).as_set().intersect(sp.Interval.open(0, sp.oo))
    except Exception:
        return None


def join(r, k):
    """One Piecewise over k > 0 from r, or None."""
    r = sp.piecewise_fold(r)
    if not isinstance(r, sp.Piecewise):
        return None
    parts, seen = [], sp.EmptySet
    for e, c in r.args:
        s = interval(c, k)
        if s is None:
            return None
        s = s - seen                                   # Piecewise: the first true condition wins
        seen = seen | s
        if s.is_empty or e.has(*BAD):
            continue
        for piece in (s.args if isinstance(s, sp.Union) else (s,)):
            if not isinstance(piece, sp.Interval) or piece.measure == 0:
                continue
            parts.append((piece, e))
    if not parts:
        return None
    parts.sort(key=lambda u: float(u[0].start))
    lo = sp.Integer(0)
    for piece, _ in parts:                             # gaps only at single points
        if piece.start != lo:
            return None
        lo = piece.end
    if lo != sp.oo or len(parts) < 2:
        return None
    out = []
    for piece, e in parts[:-1]:
        out.append((sp.simplify(e), k < piece.end))
    out.append((sp.simplify(parts[-1][1]), True))
    merged = []
    for e, c in out:                                   # neighbours with the same formula become one
        if merged and sp.simplify(merged[-1][0] - e) == 0:
            merged[-1] = (merged[-1][0], c)
        else:
            merged.append((e, c))
    if len(merged) < 2:
        return merged[0][0]
    return sp.Piecewise(*merged)


def by_integral(f, x, k, kind):
    """The transform of kind for k > 0 from SymPy's integrals with cos kx and sin kx over (0, oo), joined; or None."""
    X = sp.Symbol('x_', positive=True)
    g = f.subs(x, X)
    c = lambda h: sp.integrate(h * sp.cos(k * X), (X, 0, sp.oo))
    s = lambda h: sp.integrate(h * sp.sin(k * X), (X, 0, sp.oo))
    if kind == 'fouriercos':
        r = sp.sqrt(2 / sp.pi) * c(g)
    elif kind == 'fouriersin':
        r = sp.sqrt(2 / sp.pi) * s(g)
    elif kind == 'fourier':
        h = f.subs(x, -X)
        even, odd = sp.simplify((g + h) / 2), sp.simplify((g - h) / 2)
        r = (2 * c(even) if even != 0 else 0) + (2 * sp.I * s(odd) if odd != 0 else 0)
        r = r / sp.sqrt(2 * sp.pi)
    else:
        return None
    if not r.has(sp.Piecewise):
        return None
    return join(r, k)

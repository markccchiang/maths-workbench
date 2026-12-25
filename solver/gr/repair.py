"""Repairs for an antiderivative that jumps where the integrand is bounded.

Such an answer has the right derivative but a different constant on each side of the jump. Two causes are common:
  ln u where u changes sign               -> ln|u|
  arctan(A tan(phi) + B), jumping by pi   -> the same angle written without the jump
These are only proposals: each goes through the same check as any other answer.
"""
import sympy as sp

T = sp.Dummy('t')


def log_abs(e, x):
    return e.replace(lambda u: isinstance(u, sp.log) and u.args[0].has(x) and not isinstance(u.args[0], sp.Abs),
                     lambda u: sp.log(sp.Abs(u.args[0])))


def in_tan(g, x):
    """(h, phi) with g = h(tan phi) and phi linear in x, or None. sin 2phi, cos 2phi and tan 2phi are rewritten."""
    trig = [u for u in g.atoms(sp.Function) if u.has(x)]
    if not trig or any(not isinstance(u, (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)) for u in trig):
        return None
    args = {u.args[0] for u in trig}
    if len(args) != 1:
        return None
    th = args.pop()
    if not th.is_polynomial(x) or sp.degree(th, x) != 1:
        return None
    s, c, t2 = 2 * T / (1 + T**2), (1 - T**2) / (1 + T**2), 2 * T / (1 - T**2)
    whole = {sp.tan: T, sp.cot: 1 / T}
    half = {sp.sin: s, sp.cos: c, sp.tan: t2, sp.cot: 1 / t2, sp.sec: 1 / c, sp.csc: 1 / s}
    for table, phi in ((whole, th), (half, th / 2)):
        if all(u.func in table for u in trig):
            h = sp.cancel(g.xreplace({u: table[u.func] for u in trig}))
            if not h.has(x):
                return h, phi
    return None


def straight(g, x):
    """Forms of arctan(g) without jumps, for g = A tan(phi) + B or A cot(phi) + B."""
    r = in_tan(g, x)
    if r is None:
        return []
    h, phi = r
    top, bottom = sp.fraction(sp.together(h))
    if not (top.is_polynomial(T) and bottom.is_polynomial(T)):
        return []
    if sp.degree(bottom, T) == 0 and sp.degree(top, T) == 1:
        A, B = sp.Poly(h, T).all_coeffs()
    elif sp.degree(bottom, T) == 1 and sp.degree(top, T) <= 1 and bottom.subs(T, 0) == 0:
        B, A = sp.Poly(sp.expand(h * T), T).all_coeffs() if sp.degree(sp.expand(h * T), T) == 1 else (sp.Integer(0), sp.expand(h * T))
        A, phi = -A, phi - sp.pi / 2                    # cot(phi) = -tan(phi - pi/2)
    else:
        return []
    out = []
    signs = [1] if A.is_positive else [-1] if A.is_negative else [1, -1]
    for s in signs:
        a, b = sp.simplify(s * A), sp.simplify(s * B)   # arctan(-u) = -arctan(u)
        if b == 0:                                      # no jump and no floor: the two angles differ by less than pi/2
            rest = sp.atan((a - 1) * sp.sin(2 * phi) / ((a + 1) - (a - 1) * sp.cos(2 * phi)))
            out.append(s * (phi + rest))
        elif (4 * a - b**2).is_positive:                # the real part of (cos + i(a sin + b cos)) e^(-i phi) is then positive
            c2, s2 = sp.cos(2 * phi), sp.sin(2 * phi)
            top, bottom = (a - 1) * s2 + b * (1 + c2), (1 + a) + (1 - a) * c2 + b * s2
            size = lambda m: len(str(sp.expand(top * m))) + len(str(sp.expand(bottom * m)))
            m = min([sp.Integer(1)] + [k * r for r in {q for z in (a, b) for q in z.atoms(sp.Pow) if not q.has(x)} | {sp.Integer(1)}
                                       for k in {sp.Integer(sp.fraction(sp.together(z))[1]) for z in (a, b) if sp.fraction(sp.together(z))[1].is_Integer} | {sp.Integer(1)}], key=size)
            out.append(s * (phi + sp.atan(sp.expand(top * m) / sp.expand(bottom * m))))
        out.append(s * (sp.atan(a * sp.tan(phi) + b) + sp.pi * sp.floor(phi / sp.pi + sp.Rational(1, 2))))
    return out


def atan_straight(e, x):
    atans = sorted((u for u in e.atoms(sp.atan) if u.args[0].has(x)), key=str)
    forms = {u: straight(u.args[0], x) for u in atans}
    forms = {u: f for u, f in forms.items() if f}
    for i in range(max((len(f) for f in forms.values()), default=0)):
        yield e.xreplace({u: f[min(i, len(f) - 1)] for u, f in forms.items()})


LN = 'write $\\ln|u|$ for $\\ln u$, so that the answer holds on both sides of $u = 0$'
ARC = 'write the arctangent so that it does not jump where its tangent is infinite'
MENDED = (LN, ARC, LN + '; ' + ARC)


def repairs(e, x):
    """(value, what was done) for each proposal, plainest first."""
    ln, arc, _ = MENDED
    seen = {e}
    logs = log_abs(e, x)
    for r, what in [(logs, ln)] + [(r, arc) for r in atan_straight(e, x)] + [(r, MENDED[2]) for r in atan_straight(logs, x)]:
        if r not in seen:
            seen.add(r)
            yield r, what

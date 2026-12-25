"""Lines, planes and circles that belong to a curve or a surface at a point, and the evolute of a plane curve.

    tangentline(x^3, x, 1)          normalline([t^2, t^3], t, 1)          tangentline(x^2 + y^2 = 25, [3, 4])
    tangentline([t, t^2, t^3], t, [2, 4, 8])    normalplane(..)    osculatingplane(..)    rectifyingplane(..)    binormalline(..)
    tangentline([x^2 + y^2 + z^2 = 25, x + z = 5], [2, 2*sqrt(3), 3])        a curve where two surfaces meet
    tangentplane(z = x^2 + y^2, [1, -2, 5])        normalline(x^2 + y^2 + z^2 = 169, [3, 4, 12])
    curvaturecentre(exp(x), x, 0)    osculatingcircle(x^2 - 6x + 10, x, 3)    evolute([a cos(t), b sin(t)], t)    evolute(y^2 = 2 p x)

normalline of a curve in space is its principal normal. The curve is read as in gr/curves.py, and the problems are of the kind
'vector'. The answer comes from SymPy's derivatives: r', r'' (along a curve given by equations, r' is the direction (F_y, -F_x),
or grad F1 x grad F2 where two surfaces meet, and r'' its derivative along the curve). An equation is right whatever number
it is multiplied by, so the check compares directions and points: the curve's derivatives are difference quotients (or
Cauchy's integrals) of its values, a curve given by equations is followed numerically, and the answer's line, plane or circle
must be the one these numbers give.
"""
import re
from functools import reduce

import mpmath as mp
import sympy as sp

from . import plain
from .latex import Bad

OPS = {'tangentline': 'tline', 'normalline': 'nline', 'principalnormalline': 'nline', 'binormalline': 'bline',
       'normalplane': 'nplane', 'osculatingplane': 'oplane', 'rectifyingplane': 'rplane', 'tangentplane': 'tplane',
       'curvaturecentre': 'centre', 'curvaturecenter': 'centre', 'centreofcurvature': 'centre', 'centerofcurvature': 'centre',
       'osculatingcircle': 'circle', 'circleofcurvature': 'circle', 'curvaturecircle': 'circle', 'evolute': 'evolute'}
NOUN = {'tline': 'tangent line', 'nline': 'normal line', 'bline': 'binormal line', 'nplane': 'normal plane', 'oplane': 'osculating plane',
        'rplane': 'rectifying plane', 'tplane': 'tangent plane', 'centre': 'centre of curvature', 'circle': 'circle of curvature',
        'evolute': 'evolute'}
SPACE = {'bline', 'nplane', 'oplane', 'rplane'}               # curves in space only
FLAT = {'circle', 'evolute'}                                  # plane curves only
X = sp.symbols('x y z', real=True)
EQ = re.compile(r'(?<![<>=!])=(?!=)')
L = lambda e: sp.latex(e, ln_notation=True)
vec = lambda F: r'\left(%s\right)' % r',\ '.join(L(z) for z in F)
EXAMPLE = {'tline': 'tangentline(x^3, x, 1)', 'nline': 'normalline(x^3, x, 1)', 'bline': 'binormalline([t, t^2, t^3], t, 1)',
           'nplane': 'normalplane([t, t^2, t^3], t, 1)', 'oplane': 'osculatingplane([t, t^2, t^3], t, 1)',
           'rplane': 'rectifyingplane([t, t^2, t^3], t, 1)', 'tplane': 'tangentplane(z = x^2 + y^2, [1, -2, 5])',
           'centre': 'curvaturecentre(exp(x), x, 0)', 'circle': 'osculatingcircle(exp(x), x, 0)', 'evolute': 'evolute([a*cos(t), b*sin(t)], t)'}


def noun(d):
    if d['op'] == 'nline' and d['form'] in ('param', 'meet') and dim(d) == 3:
        return 'principal normal line'
    return NOUN[d['op']]


def dim(d):
    return {'param': len(d['f']) if isinstance(d['f'], list) else 2, 'graph': 2, 'implicit': 2}.get(d['form'], 3)


def bent(d):
    """Whether the answer needs the curve to bend: N and B do not exist where it is straight."""
    return d['op'] in ('bline', 'oplane', 'rplane', 'centre', 'circle', 'evolute') or d['op'] == 'nline' and d['form'] == 'param' and dim(d) == 3


# --- reading

def pair(t):
    """[F1 = G1, F2 = G2] as the two equations, or None."""
    from .types.vector import _commas
    t = t.strip()
    if not (t.startswith('[') and t.endswith(']')) or not EQ.search(t):
        return None
    P = _commas(t[1:-1])
    if not all(len(EQ.findall(q)) == 1 for q in P):
        raise Bad('a curve where two surfaces meet is typed as  [F = G, H = K]')
    return P


def read(word, op, P, words, t):
    from .curves import settled
    from .types.vector import components
    x, y, z = sp.symbols('x y z')
    first, rest = P[0], P[1:]
    d = dict(op=op)
    eqs = pair(first)
    if eqs is not None:                                       # where two surfaces meet
        if len(eqs) != 2:
            raise Bad('a curve where surfaces meet needs two equations')
        sides = [tuple(plain.read(s) for s in EQ.split(e, 1)) for e in eqs]
        d.update(form='meet', f=[a - b for a, b in sides], xs=[x, y, z], typed=sides)
    elif EQ.search(first):
        lhs, rhs = (plain.read(s) for s in EQ.split(first, 1))
        E = lhs - rhs
        if z in E.free_symbols:
            d.update(form='surface', f=E, xs=[x, y, z], typed=(lhs, rhs))
        elif lhs == y and y not in rhs.free_symbols:
            d.update(form='graph', f=[x, rhs], xs=[x])
        elif {x, y} <= E.free_symbols:
            d.update(form='implicit', f=E, xs=[x, y], typed=(lhs, rhs))
        else:
            raise Bad('an equation of a curve needs x and y, as in  %s(x^2 + y^2 = 25, [3, 4])' % word)
    else:
        C = components(first)
        if C is not None:
            if not 2 <= len(C) <= 3:
                raise Bad('a curve has two or three components')
            free = set().union(*(q.free_symbols for q in C))
            if rest and plain.read(rest[0]).is_Symbol and plain.read(rest[0]) in free | {sp.Symbol('t')}:
                s = plain.read(rest[0])
                rest = rest[1:]
            else:
                guess = [v for v in sp.symbols('t s u theta phi') if v in free]
                if len(guess) != 1:
                    raise Bad('please name the parameter of the curve, as in  %s' % EXAMPLE[op])
                s = guess[0]
            if s not in free:
                raise Bad('the curve does not depend on %s' % s)
            d.update(form='param', f=list(C), xs=[s])
        else:
            f = plain.read(first)
            v = sp.Symbol('x')
            if rest and plain.read(rest[0]).is_Symbol and plain.read(rest[0]) in f.free_symbols:
                v = plain.read(rest[0])
                rest = rest[1:]
            if v not in f.free_symbols and f.free_symbols:
                raise Bad('please type the curve as  %s' % EXAMPLE[op])
            d.update(form='graph', f=[v, f], xs=[v])
    n = dim(d)
    form = d['form']
    if op == 'tplane' and form != 'surface':
        raise Bad('a tangent plane needs a surface, as in  tangentplane(z = x^2 + y^2, [1, -2, 5])')
    if form == 'surface' and op not in ('tplane', 'nline'):
        raise Bad('a surface has a tangent plane and a normal line; the %s needs a curve' % NOUN[op])
    if op in SPACE and n != 3:
        raise Bad('the %s needs a curve in space, with three components' % NOUN[op])
    if op in FLAT and n != 2:
        raise Bad('the %s is for a curve in the plane' % NOUN[op])
    if len(rest) > 1:
        raise Bad('please type it as  %s' % EXAMPLE[op])
    if rest:
        pt = components(rest[0])
        if op == 'evolute':
            raise Bad('an evolute is a whole curve, so it takes no point; the centre of curvature at a point is  curvaturecentre(..)')
        if form in ('param', 'graph'):
            if pt is None:
                d['at'] = [plain.read(rest[0])]
            else:
                d['at'] = [parameter(d, pt)]
        else:
            if pt is None or len(pt) != n:
                raise Bad('the point needs %s numbers, as in  %s' % ('two' if n == 2 else 'three', EXAMPLE[op]))
            d['at'] = pt
    elif op != 'evolute' and (form != 'param' or set(d['xs']) & {x, y, z}):
        raise Bad('the %s needs a point, as in  %s' % (NOUN[op], EXAMPLE[op]))
    return settled(d, words, t)


def parameter(d, pt):
    """The value of the parameter at a point given by its coordinates (for a graph, the first coordinate)."""
    C, (s,) = d['f'], d['xs']
    if len(pt) != len(C):
        raise Bad('the point needs %d numbers' % len(C))
    if d['form'] == 'graph':
        if sp.simplify(C[1].subs(s, pt[0]) - pt[1]) != 0:
            raise Bad('the point %s is not on the curve' % vec(pt))
        return pt[0]
    for c, q in zip(C, pt):
        if not c.has(s):
            continue
        try:
            for t0 in sp.solve(sp.Eq(c, q), s):
                if all(sp.simplify(a.subs(s, t0) - b) == 0 for a, b in zip(C, pt)):
                    return t0
        except NotImplementedError:
            continue
    raise Bad('the point %s is not on the curve, or its parameter could not be found; please give the parameter, as in  %s' % (vec(pt), EXAMPLE[d['op']]))


def on_it(d):
    """Raise when the point is not on the curve or surface given by equations."""
    if d['form'] in ('implicit', 'surface', 'meet') and d.get('at'):
        on = dict(zip(d['xs'], d['at']))
        for E in (d['f'] if isinstance(d['f'], list) else [d['f']]):
            if sp.simplify(E.subs(on)) != 0:
                raise Bad('the point %s is not on the %s' % (vec(d['at']), 'surface' if d['form'] == 'surface' else 'curve'))


# --- the answer, by SymPy

def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def pad(v):
    return list(v) + [0] * (3 - len(v))


def field(d):
    """Along a curve given by equations: its direction at each point, (F_y, -F_x), or grad F1 x grad F2."""
    xs = d['xs']
    if d['form'] == 'implicit':
        F = d['f']
        return [sp.diff(F, xs[1]), -sp.diff(F, xs[0])]
    g = [[sp.diff(E, v) for v in xs] for E in d['f']]
    return cross(*g)


def frame(d, short=sp.simplify):
    """The point, r' and r'' (any parametrisation: lines, planes and centres do not depend on it)."""
    form, xs, at = d['form'], d['xs'], d.get('at')
    if form in ('param', 'graph'):
        C, (s,) = d['f'], xs
        P, r1, r2 = list(C), [sp.diff(c, s) for c in C], [sp.diff(c, s, 2) for c in C]
        if at:
            P, r1, r2 = ([q.subs(s, at[0]) for q in v] for v in (P, r1, r2))
    else:
        V = field(d)
        r1, r2 = V, [sum(sp.diff(Vi, v) * Vj for v, Vj in zip(xs, V)) for Vi in V]
        P = list(at) if at else list(xs)
        if at:
            on = dict(zip(xs, at))
            r1, r2 = [q.subs(on) for q in r1], [q.subs(on) for q in r2]
    return [short(q) for q in P], [short(q) for q in r1], [short(q) for q in r2]


def nice(v):
    """A direction or normal in its simplest form: whole numbers without a common factor where it can, the first part positive."""
    v = [sp.simplify(q) for q in v]
    if all(q == 0 for q in v):
        raise ValueError('the direction is zero here')
    nz = [q for q in v if q != 0]
    try:
        dens = [sp.fraction(sp.together(q))[1] for q in nz]
        m = reduce(sp.lcm, dens)
        if m != 1:
            v = [sp.simplify(q * m) for q in v]
            nz = [q for q in v if q != 0]
        g = reduce(sp.gcd, nz)
        if g not in (0, 1) and not g.is_zero:
            v = [sp.simplify(q / g) for q in v]
    except Exception:
        pass
    first = next(q for q in v if q != 0)
    if first.could_extract_minus_sign():
        v = [-q for q in v]
    return v


def plane(P, nrm, short):
    """a (x - x0) + b (y - y0) (+ c (z - z0)) = 0."""
    a = nice(nrm)
    e = sp.expand(sum(c * (X[i] - P[i]) for i, c in enumerate(a)))
    e = sp.collect(e, X[:len(P)])
    k = e.subs({q: 0 for q in X})
    return sp.Eq(sp.collect(sp.expand(e - k), X[:len(P)]) + short(k), 0)


def line(P, D):
    """A line in space through P along D, in symmetric form: (x - x0)/a = (y - y0)/b = (z - z0)/c; x = x0 where a = 0."""
    D = nice(D)
    zero = [i for i in range(3) if D[i] == 0]
    terms = [(X[i] - P[i]) / D[i] if D[i] != 1 else X[i] - P[i] for i in range(3) if i not in zero]
    eqs = [sp.Eq(X[i], P[i]) for i in zero] + [sp.Eq(a, b) for a, b in zip(terms, terms[1:])]
    return sp.Tuple(*eqs)


def value(d, short):
    op, form = d['op'], d['form']
    if form == 'surface':
        on = dict(zip(d['xs'], d['at']))
        g = [short(sp.diff(d['f'], v).subs(on)) for v in d['xs']]
        if all(q == 0 for q in g):
            raise ValueError('the surface has no tangent plane at this point: all its derivatives are 0')
        return plane(d['at'], g, short) if op == 'tplane' else line(d['at'], g)
    P, r1, r2 = frame(d, short)
    n = len(P)
    if all(q == 0 for q in r1):
        raise ValueError("the curve has no direction at this point: r' = 0")
    a, b = pad(r1), pad(r2)
    c = [short(q) for q in cross(a, b)]
    N = [short(q) for q in cross(c, a)]
    if bent(d) and all(q == 0 for q in c):
        raise ValueError('the curve is straight here, so it has no centre of curvature or principal normal')
    if op == 'tline':
        return line(P, r1) if n == 3 else plane(P, [r1[1], -r1[0]], short)
    if op == 'nline':
        return line(P, N) if n == 3 else plane(P, r1, short)
    if op == 'bline':
        return line(P, c)
    if op in ('nplane', 'oplane', 'rplane'):
        return plane(P, {'nplane': r1, 'oplane': c, 'rplane': N}[op], short)
    k, w = short(sum(q**2 for q in a)), short(sum(q**2 for q in c))
    centre = [short(P[i] + N[i] * k / w) for i in range(n)]
    if op == 'centre' or op == 'evolute' and form != 'implicit':
        return sp.Tuple(*centre)
    if op == 'circle':
        return sp.Eq(sum((X[i] - centre[i])**2 for i in range(2)), short(k**3 / w))
    return eliminate(d, centre)


def eliminate(d, centre):
    """The evolute of F(x, y) = 0 as an equation: x and y taken out of F = 0, X = X(x, y), Y = Y(x, y) by a Groebner basis."""
    from .clock import TimeUp, limit
    x, y = d['xs']
    F = sp.numer(sp.together(d['f']))
    if not F.is_polynomial(x, y):
        raise ValueError('the evolute of a curve given by an equation is found for polynomial equations; please give the curve by a parameter')
    A, B, w = sp.Dummy('A'), sp.Dummy('B'), sp.Dummy('w')
    (n0, d0), (n1, d1) = (sp.fraction(sp.together(q)) for q in centre)
    try:
        with limit(20):
            G = sp.groebner([F, A * d0 - n0, B * d1 - n1, 1 - w * d0 * d1], w, x, y, A, B, order='lex')
    except TimeUp:
        raise ValueError('taking x and y out of the equations took too long; please give the curve by a parameter')
    out = [g for g in G.exprs if not g.has(w, x, y)]
    if not out:
        raise ValueError('x and y could not be taken out of the equations')
    g = min(out, key=lambda q: (sp.Poly(q, A, B).total_degree(), len(str(q))))
    g = sp.factor(g)
    if g.is_Mul:                                              # a constant factor, or one that is never 0, is left out
        g = sp.Mul(*[q for q in g.args if q.has(A, B)])
    g = g.subs({A: x, B: y})
    if g.could_extract_minus_sign():
        g = -g
    return sp.Eq(min((g, sp.expand(g), sp.collect(sp.expand(g), [x, y])), key=lambda q: len(str(q))), 0)


# --- the check, without SymPy's derivatives

def local(d, m, way, partial_, build):
    """The point, r' and r'' at one place, from values of the curve only; for a surface, the point and the gradient."""
    form, xs = d['form'], d['xs']
    if form in ('param', 'graph'):
        (s,) = xs
        B = [build(q) for q in d['f']]
        h = dict(m)
        if d.get('at'):
            h[s] = mp.mpmathify(build(d['at'][0])(m))
        P = [mp.mpmathify(b(h)) for b in B]
        r1, r2 = ([mp.re(partial_(b, h, s, k, way)) for b in B] for k in (1, 2))
        return P, r1, r2
    pt = [mp.mpmathify(build(q)(m)) for q in d['at']] if d.get('at') else [m[v] for v in xs]
    base = {k: v for k, v in m.items() if k not in xs}
    F = [build(E) for E in (d['f'] if isinstance(d['f'], list) else [d['f']])]
    here = {**base, **dict(zip(xs, pt))}
    grads = [[mp.re(partial_(f, here, v, 1, 'step')) for v in xs] for f in F]
    if form == 'surface':
        if way == 'quad':
            grads = [[mp.re(partial_(F[0], here, v, 1, way)) for v in xs]]
        return pt, grads[0]
    V = [grads[0][1], -grads[0][0]] if form == 'implicit' else cross(*grads)
    u = max(range(len(xs)), key=lambda i: abs(V[i]))
    others = [j for j in range(len(xs)) if j != u]
    memo = {}

    def follow(q):
        """The other coordinates of the curve's point where the u-th coordinate is q, found from the equations."""
        if q not in memo:
            def eqs(*w):
                at = {**base, xs[u]: q, **{xs[j]: wj for j, wj in zip(others, w)}}
                return F[0](at) if len(F) == 1 else [f(at) for f in F]
            guess = [pt[j] for j in others]
            r = mp.findroot(eqs, guess[0]) if len(others) == 1 else mp.findroot(eqs, tuple(guess))
            memo[q] = [r] if len(others) == 1 else [r[i] for i in range(len(others))]
        return memo[q]

    def comp(j):
        k = others.index(j)
        return lambda at: follow(at[xs[u]])[k]
    start = {**base, xs[u]: pt[u]}
    r1 = [mp.mpf(1) if j == u else mp.re(partial_(comp(j), start, xs[u], 1, way)) for j in range(len(xs))]
    r2 = [mp.mpf(0) if j == u else mp.re(partial_(comp(j), start, xs[u], 2, way)) for j in range(len(xs))]
    return pt, r1, r2


def wanted(d, m, way, partial_, build):
    """What the answer must be at one place: ('eq', {monomial: coefficient}), ('line', P, D), ('point', C) or ('on', C)."""
    op, form = d['op'], d['form']
    if form == 'surface':
        P, g = local(d, m, way, partial_, build)
        return ('eq', flat(P, g)) if op == 'tplane' else ('line', P, g)
    P, r1, r2 = local(d, m, way, partial_, build)
    n = len(P)
    a, b = pad(r1), pad(r2)
    c = cross(a, b)
    N = cross(c, a)
    size = lambda v: mp.sqrt(sum(q * q for q in v))
    if size(a) < mp.mpf('1e-12'):
        raise ZeroDivisionError
    if bent(d) and size(c) < mp.mpf('1e-9') * (1 + size(a)**2):
        raise ZeroDivisionError
    if op == 'tline':
        return ('line', P, a) if n == 3 else ('eq', flat(P, [a[1], -a[0]]))
    if op == 'nline':
        return ('line', P, N) if n == 3 else ('eq', flat(P, a[:2]))
    if op == 'bline':
        return 'line', P, c
    if op in ('nplane', 'oplane', 'rplane'):
        return 'eq', flat(P, {'nplane': a, 'oplane': c, 'rplane': N}[op])
    k, w = sum(q * q for q in a), sum(q * q for q in c)
    C = [P[i] + N[i] * k / w for i in range(n)]
    if op == 'circle':
        R2 = k**3 / w
        return 'eq', {(2, 0): 1, (0, 2): 1, (1, 0): -2 * C[0], (0, 1): -2 * C[1], (0, 0): C[0]**2 + C[1]**2 - R2}
    if op == 'evolute' and form == 'implicit':
        return 'on', C
    return 'point', C


def flat(P, nrm):
    """The plane (or the line in the plane) through P with this normal, as coefficients."""
    n = len(P)
    out = {tuple(int(i == j) for j in range(n)): nrm[i] for i in range(n)}
    out[(0,) * n] = -sum(nrm[i] * P[i] for i in range(n))
    return out


def form_of(d, v):
    """The answer's equations as polynomials in x, y (, z), or None when it has the wrong form."""
    n = dim(d)
    kind = {'tplane': 'eq', 'nplane': 'eq', 'oplane': 'eq', 'rplane': 'eq', 'circle': 'eq', 'centre': 'point',
            'bline': 'line'}.get(d['op'])
    if kind is None:
        if d['op'] == 'evolute':
            kind = 'on' if d['form'] == 'implicit' else 'point'
        else:
            kind = 'line' if n == 3 else 'eq'
    if kind == 'point':
        ok = isinstance(v, sp.Tuple) and len(v) == n and all(isinstance(q, sp.Expr) for q in v)
        return (kind, list(v)) if ok else None
    eqs = list(v) if isinstance(v, sp.Tuple) else [v]
    if not all(isinstance(e, sp.Eq) for e in eqs) or len(eqs) != (2 if kind == 'line' else 1):
        return None
    if kind == 'on':
        return kind, eqs[0].lhs - eqs[0].rhs
    polys = []
    for e in eqs:
        try:
            p = sp.Poly(sp.expand(e.lhs - e.rhs), *X[:n])
        except sp.PolynomialError:
            return None
        if p.total_degree() > (2 if d['op'] == 'circle' else 1) or p.total_degree() < 1:
            return None
        polys.append(dict(p.terms()))
    return kind, polys


def check(ch, ans, way='step', dps=30):
    from .types.vector import FAIL, TimeUp, Verdict, _num, build, limit, partial_
    d = ch.p.data
    ch.answer = ans.value
    got = form_of(d, ans.value)
    if got is None:
        return Verdict('no', 'the answer has the wrong form')
    kind, body = got
    tol = mp.mpf('1e-8')
    good = []
    try:
        if kind == 'point':
            B = [build(q) for q in body]
        elif kind == 'on':
            B = build(body)
        else:
            B = [{k: build(q) for k, q in p.items()} for p in body]
        with limit(12), mp.workdps(dps):
            for at in ch.places():
                m = _num(at)
                try:
                    want = wanted(d, m, way, partial_, build)
                    if kind == 'point':
                        mine = [mp.mpmathify(b(m)) for b in B]
                    elif kind == 'eq' or kind == 'line':
                        mine = [{k: mp.mpmathify(b(m)) for k, b in p.items()} for p in B]
                except FAIL + (ZeroDivisionError,):
                    continue
                if kind == 'on':
                    C = want[1]
                    try:
                        G = mp.mpmathify(B({**m, X[0]: C[0], X[1]: C[1]}))
                        scale = mp.mpf(1) + sum(abs(partial_(B, {**m, X[0]: C[0], X[1]: C[1]}, X[i], 1, 'step')) * (1 + abs(C[i])) for i in range(2))
                    except FAIL + (ZeroDivisionError,):
                        continue
                    ok, shown = abs(G) <= tol * scale, (want[1][0], G)
                elif kind == 'point':
                    ok, shown = all(abs(w - g) <= tol * (1 + abs(w)) for w, g in zip(want[1], mine)), (want[1][0], mine[0])
                elif kind == 'eq':
                    ok, shown = same_eq(want[1], mine[0], tol), (0, 0)
                else:
                    ok, shown = same_line(want[1], want[2], mine, tol), (0, 0)
                if not all(mp.isfinite(q) for q in (shown if kind != 'eq' and kind != 'line' else ())):
                    continue
                if not ok:
                    return Verdict('wrong', 'the answer is not the %s found from the derivatives calculated with numbers' % noun(d), good)
                good.append((at, *shown))
                if len(good) >= ch.NEEDED:
                    return Verdict('yes', '', good)
    except TimeUp:
        pass
    except FAIL as z:
        return Verdict('no', str(z), good)
    return Verdict('no', 'the answer could not be tested with numbers', good)


def same_eq(want, got, tol):
    """Two equations with the same solutions: the coefficients of one are a multiple of the other's."""
    keys = set(want) | set(got)
    a = [mp.mpmathify(want.get(k, 0)) for k in keys]
    b = [mp.mpmathify(got.get(k, 0)) for k in keys]
    A, B = max(abs(q) for q in a), max(abs(q) for q in b)
    if A == 0 or B == 0:
        return False
    return all(abs(a[i] * b[j] - a[j] * b[i]) <= tol * A * B for i in range(len(a)) for j in range(i))


def same_line(P, D, planes, tol):
    """Two planes (each n . x + e = 0) that both hold P and the direction D, and are not the same plane."""
    size = lambda v: mp.sqrt(sum(abs(q)**2 for q in v))
    ns = []
    for p in planes:
        nrm = [mp.mpmathify(p.get(tuple(int(i == j) for j in range(3)), 0)) for i in range(3)]
        e = mp.mpmathify(p.get((0, 0, 0), 0))
        if size(nrm) == 0:
            return False
        if abs(sum(a * b for a, b in zip(nrm, D))) > tol * size(nrm) * size(D):
            return False
        if abs(sum(a * b for a, b in zip(nrm, P)) + e) > tol * (size(nrm) * (1 + size(P)) + abs(e)):
            return False
        ns.append(nrm)
    return size(cross(*ns)) > mp.mpf('1e-6') * size(ns[0]) * size(ns[1])


# --- the page

def curve_tex(d):
    from . import curves
    if d['form'] == 'surface':
        return '%s = %s' % tuple(L(q) for q in d['typed'])
    if d['form'] == 'meet':
        return r',\ '.join('%s = %s' % (L(a), L(b)) for a, b in d['typed'])
    return curves.curve_tex(d)


def head(d):
    h = r'\text{%s}' % noun(d)
    w = curve_tex(d)
    if d.get('at'):
        w += r'\quad\text{at }' + (vec(d['at']) if d['form'] in ('implicit', 'surface', 'meet') else '%s = %s' % (L(d['xs'][0]), L(d['at'][0])))
    return h, w


def ratio(e, tex=True):
    """(x - x0)/a for a side of a line's equations, which SymPy writes as x/a - x0/a."""
    used = [q for q in X if e.has(q)]
    if len(used) == 1:
        q = used[0]
        c = e.coeff(q)
        k = sp.expand(e - c * q)
        if c != 0 and not k.has(q):
            D, P = sp.simplify(1 / c), sp.simplify(-k / c)
            top = q - P
            if D == 1:
                return L(top) if tex else str(top)
            return r'\frac{%s}{%s}' % (L(top), L(D)) if tex else '(%s)/(%s)' % (top, D)
    return L(e) if tex else str(e)


def show(v, tex=True):
    """The answer as written: a line in space as (x - x0)/a = (y - y0)/b = (z - z0)/c."""
    f = (lambda e: L(e)) if tex else str
    if isinstance(v, sp.Tuple) and v and all(isinstance(e, sp.Eq) for e in v):
        if len(v) == 2 and v[0].rhs == v[1].lhs:
            return ' = '.join(ratio(e, tex) for e in (v[0].lhs, v[0].rhs, v[1].rhs))
        return (r',\quad ' if tex else ', ').join('%s = %s' % (ratio(e.lhs, tex), ratio(e.rhs, tex)) for e in v)
    if isinstance(v, sp.Eq):
        return '%s = %s' % (f(v.lhs), f(v.rhs))
    if isinstance(v, sp.Tuple):
        return vec(v) if tex else str(v)
    return f(v)


def statement(d, v):
    h, w = head(d)
    lead = (r'\left(X, Y\right) = ' if len(v) == 2 else r'\left(X, Y, Z\right) = ') if d['op'] in ('centre', 'evolute') and isinstance(v, sp.Tuple) else ''
    return h + r':\ ' + lead + show(v) + r',\qquad ' + w


def check_text(d):
    if d['form'] in ('implicit', 'meet'):
        how = 'The curve was followed numerically from the equations, its derivatives calculated as difference quotients'
    elif d['form'] == 'surface':
        how = "The surface's derivatives were calculated as difference quotients"
    else:
        how = "The curve's derivatives r', r'' were calculated as difference quotients from what was typed"
    what = {'centre': 'and the answer is the centre found from them', 'evolute': 'and the answer holds the centres of curvature found from them'}.get(
        d['op'], 'and the answer is the %s through the point that they give (any multiple of its equation is the same %s)' % (
            noun(d), 'plane' if 'plane' in noun(d) else 'circle' if d['op'] == 'circle' else 'line'))
    return how + ', ' + what + '.'


# --- worked steps

def steps(p, a, node):
    d = p.data
    op, form, v = d['op'], d['form'], a.value
    simp = sp.simplify
    ns = []
    if form == 'surface':
        F = d['f']
        on = dict(zip(d['xs'], d['at']))
        g = [simp(sp.diff(F, q)) for q in d['xs']]
        ns.append(node(r'Write the surface as $F(x, y, z) = %s = 0$; its normal is $\nabla F = %s$' % (L(F), vec(g))))
        ns.append(node(r'At $%s$: $\nabla F = %s$' % (vec(d['at']), vec([simp(q.subs(on)) for q in g]))))
        if op == 'tplane':
            ns.append(node(r'The tangent plane is $F_x (x - x_0) + F_y (y - y_0) + F_z (z - z_0) = 0$: $%s$' % show(v)))
        else:
            ns.append(node(r'The normal line goes along $\nabla F$: $%s$' % show(v)))
        return ns
    P, r1, r2 = frame(d, simp)
    n = len(P)
    if form in ('param', 'graph'):
        (s,) = d['xs']
        if form == 'graph':
            ns.append(node(r'Take $%s$ as the parameter: $\mathbf{r} = \left(%s,\ %s\right)$' % (L(s), L(s), L(d['f'][1]))))
        C = d['f']
        ns.append(node(r"$\mathbf{r}' = %s$, $\mathbf{r}'' = %s$" % (vec([simp(sp.diff(c, s)) for c in C]), vec([simp(sp.diff(c, s, 2)) for c in C]))))
        if d.get('at'):
            ns.append(node(r"At $%s = %s$: the point is $%s$, $\mathbf{r}' = %s$, $\mathbf{r}'' = %s$" % (L(s), L(d['at'][0]), vec(P), vec(r1), vec(r2))))
    else:
        V = [simp(q) for q in field(d)]
        if form == 'implicit':
            ns.append(node(r"Along $F = %s = 0$ the curve goes in the direction $(F_y, -F_x) = %s$; take it as $\mathbf{r}'$" % (L(d['f']), vec(V))))
        else:
            g = [[simp(sp.diff(E, q)) for q in d['xs']] for E in d['f']]
            ns.append(node(r"The curve lies on both surfaces, so it goes in the direction $\nabla F_1 \times \nabla F_2 = %s \times %s = %s$; take it as $\mathbf{r}'$" % (vec(g[0]), vec(g[1]), vec(V))))
        ns.append(node(r"Its derivative along the curve, $\mathbf{r}'' = (\mathbf{r}' \cdot \nabla)\, \mathbf{r}'$, is $%s$" % vec([simp(q) for q in frame(dict(d, at=None), simp)[2]])))
        if d.get('at'):
            ns.append(node(r"At $%s$: $\mathbf{r}' = %s$, $\mathbf{r}'' = %s$" % (vec(P), vec(r1), vec(r2))))
    a3, b3 = pad(r1), pad(r2)
    c = [simp(q) for q in cross(a3, b3)]
    N = [simp(q) for q in cross(c, a3)]
    if op == 'tline':
        ns.append(node(r"The tangent line goes through the point along $\mathbf{r}'$: $%s$" % show(v)))
    elif op == 'nline' and n == 2:
        ns.append(node(r"The normal line goes through the point at right angles to $\mathbf{r}'$: $%s$" % show(v)))
    elif op in ('bline', 'oplane'):
        ns.append(node(r"$\mathbf{r}' \times \mathbf{r}'' = %s$, the direction of the binormal" % vec(c)))
        ns.append(node((r'The binormal line goes along it: $%s$' if op == 'bline' else r'The osculating plane is at right angles to it: $%s$') % show(v)))
    elif op == 'nplane':
        ns.append(node(r"The normal plane is at right angles to $\mathbf{r}'$: $%s$" % show(v)))
    elif op in ('nline', 'rplane'):
        ns.append(node(r"$\mathbf{r}' \times \mathbf{r}'' = %s$, and the principal normal goes along $(\mathbf{r}' \times \mathbf{r}'') \times \mathbf{r}' = %s$" % (vec(c), vec(N))))
        ns.append(node((r'The principal normal line: $%s$' if op == 'nline' else r'The rectifying plane is at right angles to it: $%s$') % show(v)))
    else:
        k, w = simp(sum(q**2 for q in a3)), simp(sum(q**2 for q in c))
        if n == 2:
            ns.append(node(r"$|\mathbf{r}'|^2 = %s$ and $x' y'' - y' x'' = %s$" % (L(k), L(c[2]))))
            ns.append(node(r"The centre is $\left(x - \frac{y' |\mathbf{r}'|^2}{x' y'' - y' x''},\ y + \frac{x' |\mathbf{r}'|^2}{x' y'' - y' x''}\right)$"))
        else:
            ns.append(node(r"$\mathbf{r}' \times \mathbf{r}'' = %s$, and the centre is $\mathbf{r} + \frac{|\mathbf{r}'|^2}{|\mathbf{r}' \times \mathbf{r}''|^2} (\mathbf{r}' \times \mathbf{r}'') \times \mathbf{r}'$" % vec(c)))
        if op == 'circle':
            ns.append(node(r"The radius of curvature is $R = \frac{|\mathbf{r}'|^3}{|x' y'' - y' x''|} = %s$" % L(simp(sp.sqrt(k**3 / w)))))
            ns.append(node(r'The circle of curvature: $%s$' % show(v)))
        elif op == 'evolute' and form == 'implicit':
            ns.append(node(r'Taking $x$ and $y$ out of $F = 0$ and the two equations of the centre (by a Groebner basis), the evolute is $%s$' % show(v)))
        else:
            ns.append(node(r'So the %s is $\left(X, Y\right) = %s$' % ('centre of curvature' if op == 'centre' else 'evolute', show(v))))
    return ns

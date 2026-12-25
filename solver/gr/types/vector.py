"""Vector calculus:

    grad(x^2*y)   div([x^2, y^2, z^2])   curl([y*z, x*z, x*y])   laplacian(f)   hessian(f)   jacobian([..], [r,t])
    directional(x^2+y^2, [x,y], [3,4], [1,2])   potential([2*x*y, x^2])
    lineint([y, x], [cos(t), sin(t)], t, 0, pi/2)            lineint(x, [t, t^2], t, 0, 1)
    surfint([x,y,z], z=1-x^2-y^2, x^2+y^2<1)                 surfint(1, [x(u,v), y(u,v), z(u,v)], (u,0,pi), (v,0,2*pi))
    grad(r^2*cos(phi), cylindrical)     div([r^2,0,0], [r,theta,phi], spherical)     (gr/curvilinear.py)
    flux([x,y,z], x^2+y^2+z^2<1)                             circulation([-y, x], x^2+y^2<1)

The derivatives are checked against difference quotients and, at other places, against Cauchy's integral; SymPy's derivatives are not
used for that. The integrals become ordinary ones, p.data['inner'], which the whole solver works on; their integrand is compared
with one put together from difference quotients (`agrees`).
"""
import random
import re

import mpmath as mp
import sympy as sp

from .. import curves, curvilinear, latex, plain
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import build
from ..problem import Answer, Problem, ProblemType, Verdict, register
from ..reader import is_latex, read_command, settle, split_conditions
from ..sample import values
from .integral import FAIL, _commas, _conditions, _num

OPS = {'grad': 'grad', 'gradient': 'grad', 'div': 'div', 'divergence': 'div', 'curl': 'curl', 'rot': 'curl', 'laplacian': 'laplacian', 'hessian': 'hessian',
       'jacobian': 'jacobian', 'directional': 'directional', 'potential': 'potential', 'lineint': 'line', 'lineintegral': 'line', 'surfint': 'surface',
       'surfaceintegral': 'surface', 'flux': 'flux', 'circulation': 'circulation'}
NOUN = {'grad': 'gradient', 'div': 'divergence', 'curl': 'curl', 'laplacian': 'Laplacian', 'hessian': 'Hessian matrix', 'jacobian': 'Jacobian matrix',
        'directional': 'directional derivative', 'potential': 'potential', 'line': 'line integral', 'surface': 'surface integral', 'flux': 'flux',
        'circulation': 'circulation'}
L = lambda e: sp.latex(e, ln_notation=True)
REL = re.compile(r'<=|>=|≤|≥|<|>')
vec = lambda F: r'\left(%s\right)' % r',\ '.join(L(z) for z in F)


# --- reading

def components(t):
    """[a, b, c] or (a, b, c) as a list of expressions; None for a single expression."""
    t = t.strip()
    if len(t) > 1 and (t[0], t[-1]) in (('[', ']'), ('(', ')')):
        depth = 0
        for i, c in enumerate(t):
            depth += (c in '([{') - (c in ')]}')
            if not depth and i < len(t) - 1:
                return None
        P = _commas(t[1:-1])
        if len(P) > 1 or t[0] == '[':
            if not all(q.strip() for q in P):
                raise Bad('a component of %s is empty' % t[:40])
            return [plain.read(q) for q in P]
    return None


def names(t):
    """[x,y] as symbols, or None."""
    v = components(t) if t.strip()[:1] in '[(' else None
    return v if v and all(z.is_Symbol for z in v) and len(set(v)) == len(v) else None


def usual(parts, n=None):
    """The variables when none are named: x, y and, when it is needed, z."""
    have = {s.name for e in parts for s in e.free_symbols}
    if n:
        if n > 3:
            raise Bad('please name the variables, as in  div([...], [x,y,z,w])')
        return list(sp.symbols('x y z'))[:n]
    if not have & set('xyz'):
        raise Bad('please name the variables, as in  grad(u^2*v, [u,v])')
    return list(sp.symbols('x y z' if 'z' in have else 'x y'))


def from_latex(t):
    r"""\nabla f, \nabla\cdot F, \nabla\times F and \nabla^2 f as commands."""
    m = re.match(r'\s*(?:\\(?:vec|mathbf|boldsymbol)\s*\{?\s*\\nabla\s*\}?|\\nabla|\\Delta)\s*(\\cdot|\\times|\^\s*\{?\s*2\s*\}?)?(.*)$', t, re.S)
    if not m or not re.search(r'\\nabla', t):
        return None
    op = 'grad' if not m[1] else 'div' if 'cdot' in m[1] else 'curl' if 'times' in m[1] else 'laplacian'
    rest = re.sub(r'\\(?:left|right|,|;|!|quad|bigl?|bigr?)(?![A-Za-z])', ' ', m[2]).replace(r'\langle', '(').replace(r'\rangle', ')').strip()
    from ..bare import side
    if op in ('div', 'curl'):
        if rest[:1] not in ('(', '[') or rest[-1:] not in (')', ']'):
            raise Bad(r'please write the field by its components, as in  \nabla\cdot(x^2, y^2, z^2)')
        return '%s([%s])' % (op, ', '.join(side(q) for q in _commas(rest[1:-1])))
    return '%s(%s)' % (op, side(rest))


def read(t):
    body, words = split_conditions(t)
    if is_latex(body) or '\\nabla' in body:
        body = from_latex(body)
        if body is None:
            return None
    m = re.match(r'\s*([A-Za-z_]+)\s*\((.*)\)\s*$', body, re.S)
    op = m and (OPS.get(m[1].lower().replace('_', '')) or curves.OPS.get(m[1].lower().replace('_', '')))
    if not op:
        return None
    P = [q.strip() for q in _commas(m[2])]
    if not P or not all(P):
        raise Bad('something is missing between the commas')
    if op in curves.NOUN:
        return curves.read(m[1], op, P, words, t)
    kind = len(P) > 1 and curvilinear.WORD.match(P[-1])
    if kind:
        kind = kind[1].lower()
        P.pop()
        if op not in curvilinear.OPS:
            raise Bad('%s coordinates can be used with grad, div, curl and laplacian' % kind)
    F = components(P[0])
    f = F if F is not None else plain.read(P[0])
    d = dict(op=op, f=f)
    if op in ('div', 'curl', 'jacobian', 'potential', 'flux', 'circulation') and F is None:
        raise Bad('%s needs a vector, written by its components, as in  %s([x*y, y^2])' % (m[1], m[1]))
    if op in ('grad', 'laplacian', 'hessian', 'directional') and F is not None:
        raise Bad('%s needs one function, not a vector' % m[1])
    parts = F if F is not None else [f]
    if op in ('line', 'surface', 'flux', 'circulation'):
        return integral(op, f, F, P, words, t, m[1])
    rest = P[1:]
    xs = None
    if rest and names(rest[0]) and not (op == 'directional' and len(rest) == 1):
        xs, rest = names(rest[0]), rest[1:]
    if kind:
        d['coords'], xs = kind, xs or curvilinear.usual(kind)
        if len(xs) != len(curvilinear.usual(kind)):
            raise Bad('%s coordinates need %d names, as in  [%s]' % (kind, len(curvilinear.usual(kind)), curvilinear.USUAL[kind].replace(' ', ',')))
    xs = xs or usual(parts, len(F) if op in ('div', 'curl', 'potential') else None)
    if op in ('div', 'curl', 'potential') and len(xs) != len(F):
        raise Bad('the field has %d components, but there are %d variables' % (len(F), len(xs)))
    if op == 'curl' and len(F) not in (2, 3):
        raise Bad('the curl needs a field with two or three components')
    if len(xs) > 6:
        raise Bad('up to six variables, please')
    if op == 'directional':
        V = [components(q) for q in rest]
        if not 1 <= len(V) <= 2 or None in V or any(len(v) != len(xs) for v in V):
            raise Bad('please type  directional(f, [x,y], [direction], [point]),  with as many numbers as there are variables')
        if all(sp.simplify(z) == 0 for z in V[0]):
            raise Bad('the direction must not be the zero vector')
        d['dir'], d['at'] = V[0], V[1] if len(V) > 1 else None
    elif op == 'grad' and rest:                           # at a point: grad(f, [x, y], [x0, y0])
        V = components(rest[0]) if len(rest) == 1 else None
        if V is None or len(V) != len(xs):
            raise Bad('please type  grad(f, [x,y], [x0,y0])  for the gradient at a point, with as many numbers as there are variables')
        d['at'] = V
    elif rest:
        raise Bad('please type  %s(%s)  or name the variables, as in  %s(..., [x,y])' % (m[1], '[...]' if F else 'f', m[1]))
    if op == 'grad' and not d.get('at') and not kind:      # or grad(f, [x, y]) for x = x0, y = y0
        from .diffs import points_of
        got, rest_words = points_of(words, [x.name for x in xs])
        if got:
            if set(got) != {x.name for x in xs}:
                raise Bad('for the gradient at a point, please give a value for each of %s' % ', '.join(x.name for x in xs))
            d['at'], words = [plain.read(got[x.name]) for x in xs], rest_words
    if d.get('at') and any(x in z.free_symbols for z in d['at'] for x in xs):
        raise Bad('the point contains a variable')
    d['xs'] = xs
    cs, whole = _conditions(words)
    more = list(d.get('dir') or []) + list(d.get('at') or [])
    free = set().union(*[e.free_symbols for e in parts + more], *[(c.lhs + c.rhs).free_symbols for c in cs]) - set(xs)
    new, assumed, _ = settle([sp.Add(*free)] if free else [], list(cs), set(whole), None)
    sub = lambda v: None if v is None else [z.xreplace(new) for z in v]
    d['f'] = sub(F) if F is not None else f.xreplace(new)
    d.update({k: sub(d[k]) for k in ('dir', 'at') if k in d})
    return Problem('vector', t, d, [new[k] for k in sorted(new, key=str)], [type(c)(c.lhs.xreplace(new), c.rhs.xreplace(new), evaluate=False) for c in cs], assumed)


def own(t):
    """The variables of grad(f, [x, y]), which 'for x = 1, y = 2' gives a point, not values to put in first."""
    m = re.match(r'\s*grad(?:ient)?\s*\((.*)\)\s*$', split_conditions(t)[0], re.S | re.I)
    P = [q.strip() for q in _commas(m[1])] if m else []
    return tuple(x.name for x in names(P[1])) if len(P) > 1 and names(P[1]) else ()


def text(e):
    """An expression as input for the reader, which must read it back as the same."""
    s = re.sub(r'\bAbs\b', 'abs', re.sub(r'\bI\b(?!\()', 'i', sp.sstr(e))).replace('**', '^')
    if e in (sp.oo, -sp.oo):                                 # oo - oo is no number: compared as they are
        return s
    if sp.simplify(plain.read(s) - e) != 0:
        raise Bad('cannot work with %s' % s[:60])
    return s


def real(e, xs):
    """Simplified, with the variables known to be real."""
    R = {x: sp.Dummy(x.name, real=True) for x in xs}
    P = {s: sp.Dummy(s.name, positive=True) for s in e.free_symbols - set(xs)}
    z = e.xreplace(R).xreplace(P)
    back = {v: k for k, v in {**R, **P}.items()}
    z = sp.simplify(z)
    for b in (2,):                                           # 2 - 2 cos t = 4 sin^2(t/2), under a root
        for q in list(z.atoms(sp.Pow)):
            if q.exp in (sp.S.Half, sp.Rational(3, 2)) and q.base.has(sp.cos):
                for c in q.base.atoms(sp.cos):
                    k = q.base.coeff(c)
                    if sp.simplify(q.base - k * (c - 1)) == 0 and not k.has(c):
                        z = z.xreplace({q: sp.powdenest(sp.sqrt(-2 * k), force=False)**(2 * q.exp) * sp.Abs(sp.sin(c.args[0] / 2))**(2 * q.exp)})
    return z.xreplace(back)


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def ranges(q):
    """(u, 0, pi) as (symbol, from, to)."""
    v = components(q)
    if not v or len(v) != 3 or not v[0].is_Symbol:
        raise Bad('please give each range as  (u, from, to)')
    return v


def integral(op, f, F, P, words, t, name):
    d = dict(op=op, f=f)
    coords = list(sp.symbols('x y z'))
    if op == 'line':
        C = components(P[1]) if len(P) > 1 else None
        R = ranges(P[2]) if len(P) == 3 else ranges('(%s)' % ','.join(P[2:])) if len(P) == 5 else None
        if C is None or R is None or not 2 <= len(C) <= 3:
            raise Bad('please type  lineint(field or function, [x(t), y(t)], t, from, to)')
        if F is not None and len(F) != len(C):
            raise Bad('the field has %d components, but the curve %d' % (len(F), len(C)))
        s, a, b = R
        xs = coords[:len(C)]
        if s in xs or any(z.free_symbols & (set(coords) - {s}) for z in C + [a, b]):
            raise Bad('please use a letter other than x, y and z for the parameter of the curve')
        _known(F or [f], xs, {s})
        D = [sp.diff(z, s) for z in C]
        on = dict(zip(xs, C))
        G = sum(z.subs(on, simultaneous=True) * w for z, w in zip(F, D)) if F is not None else f.subs(on, simultaneous=True) * sp.sqrt(sum(w**2 for w in D))
        if F is None and (b - a).is_negative:
            a, b = b, a
        d.update(xs=xs, curve=C, lims=[(s, a, b)], speed=D)
        G = real(G, [s])
        inner = 'int(%s, %s, %s, %s)' % (text(G), s, text(a), text(b))
    elif op == 'surface':
        if len(P) < 3:
            raise Bad('please type  surfint(field or function, z=g(x,y), inequalities)  or  surfint(..., [x(u,v), y(u,v), z(u,v)], (u, from, to), (v, from, to))')
        if F is not None and len(F) != 3:
            raise Bad('a surface needs a field with three components')
        C = components(P[1])
        g = re.match(r'\s*([xyz])\s*=(?!=)(.*)$', P[1], re.S)
        if C is not None:
            if len(C) != 3 or len(P) != 4:
                raise Bad('please type  surfint(..., [x(u,v), y(u,v), z(u,v)], (u, from, to), (v, from, to))')
            lims = [ranges(q) for q in P[2:]]
            U = [q[0] for q in lims]
            if set(U) & set(coords) or any(z.free_symbols & set(coords) for z in C):
                raise Bad('please use letters other than x, y and z for the parameters of the surface')
        elif g:
            w = sp.Symbol(g[1])
            U = [x for x in coords if x != w]
            e = plain.read(g[2])
            if w in e.free_symbols:
                raise Bad('the surface must be given as  z=g(x,y)')
            C = [e if x == w else x for x in coords]
            lims = None
            if all(components(q) for q in P[2:]):
                lims = [ranges(q) for q in P[2:]]
                if {q[0] for q in lims} != set(U) or len(lims) != 2:
                    raise Bad('please give one range for each of %s and %s' % tuple(U))
        else:
            raise Bad('please give the surface as  z=g(x,y)  or by its components  [x(u,v), y(u,v), z(u,v)]')
        _known(F or [f], coords, set(U))
        N = [sp.simplify(z) for z in cross([sp.diff(z, U[0]) for z in C], [sp.diff(z, U[1]) for z in C])]
        if g and U == [coords[0], coords[2]]:
            N = [-z for z in N]                              # the normal that points towards larger y
        on = {x: z for x, z in zip(coords, C) if x != z}
        G = sum(z.subs(on, simultaneous=True) * w for z, w in zip(F, N)) if F is not None else f.subs(on, simultaneous=True) * sp.sqrt(sp.factor(sum(w**2 for w in N)))
        G = real(G, U)
        d.update(xs=coords, surface=C, params=U, normal=N, graph=g and w, turned=bool(g) and U == [coords[0], coords[2]])
        if lims:
            for i, (s, a, b) in enumerate(lims):             # a range that depends on the other letter goes inside
                if (a.free_symbols | b.free_symbols) & {lims[1 - i][0]}:
                    lims = [lims[i], lims[1 - i]]
                    break
            inner = 'int(int(%s, %s, %s, %s), %s, %s, %s)' % ((text(G),) + tuple(text(z) for z in lims[0]) + tuple(text(z) for z in lims[1]))
        else:
            _region(P[2:])
            inner = 'int(%s, [%s], %s)' % (text(G), ','.join(map(str, U)), ', '.join(P[2:]))
        d['lims'], d['where'] = lims, P[2:]
    else:
        n = len(F)
        if n not in ((2, 3) if op == 'flux' else (2,)):
            raise Bad('the circulation needs a field with two components' if op == 'circulation' else 'the flux needs a field with two or three components')
        if len(P) < 2:
            raise Bad('please give the region by inequalities, as in  %s([x, y], x^2+y^2<1)' % name)
        _region(P[1:])
        xs = coords[:n]
        _known(F, xs, set())
        G = real(sum(sp.diff(z, x) for z, x in zip(F, xs)) if op == 'flux' else sp.diff(F[1], xs[0]) - sp.diff(F[0], xs[1]), xs)
        d.update(xs=xs, where=P[1:])
        inner = 'int(%s, [%s], %s)' % (text(G), ','.join(map(str, xs)), ', '.join(P[1:]))
        region = read_command(inner + (' for ' + words if words else ''))
        hole = singular(F, region)
        if hole:
            ball = round_edge(region)
            if ball is None:
                raise Bad('the field has no value at a point inside the region, so its %s cannot be found from the inside. Please type a line or surface integral over the edge' % NOUN[op])
            c, r2 = ball
            r = sp.sqrt(r2)
            if n == 2:
                s = next(q for q in sp.symbols('t s w') if q not in r.free_symbols)
                C = [c[0] + r * sp.cos(s), c[1] + r * sp.sin(s)]
                on = dict(zip(xs, C))
                D = [sp.diff(z, s) for z in C]
                N = D if op == 'circulation' else [D[1], -D[0]]
                G = real(sum(z.subs(on, simultaneous=True) * w for z, w in zip(F, N)), [s])
                d.update(curve=C, lims=[(s, sp.Integer(0), 2 * sp.pi)], edge=N)
                inner = 'int(%s, %s, 0, 2*pi)' % (text(G), s)
            else:
                u, v = sp.symbols('u v')
                C = [c[0] + r * sp.sin(u) * sp.cos(v), c[1] + r * sp.sin(u) * sp.sin(v), c[2] + r * sp.cos(u)]
                on = dict(zip(xs, C))
                N = [sp.simplify(z) for z in cross([sp.diff(z, u) for z in C], [sp.diff(z, v) for z in C])]
                G = real(sum(z.subs(on, simultaneous=True) * w for z, w in zip(F, N)), [u, v])
                d.update(surface=C, params=[u, v], normal=N, edge=N, lims=[(u, sp.Integer(0), sp.pi), (v, sp.Integer(0), 2 * sp.pi)])
                inner = 'int(int(%s, u, 0, pi), v, 0, 2*pi)' % text(G)
    d['G'] = G
    q = read_command(inner + (' for ' + words if words else ''))
    q.text = t
    d['inner'] = q
    names_ = {s.name: s for s in q.letters}
    own = {s.name for x in d.get('lims') or [] for s in [x[0]]} | {str(x) for x in d['xs']} | {str(x) for x in d.get('params', [])}
    lost = sorted({s.name for k in ('f', 'curve', 'surface') for z in (d.get(k) if isinstance(d.get(k), list) else [d.get(k)] if d.get(k) is not None else []) for s in z.free_symbols} - own - set(names_))
    extra = [sp.Symbol(z, positive=True) for z in lost]      # a letter that drops out of the integrand
    names_.update({s.name: s for s in extra})
    fix = lambda z: z.xreplace({s: names_[s.name] for s in z.free_symbols if s.name in names_})
    for k in ('f', 'curve', 'surface', 'normal', 'speed', 'edge'):
        if d.get(k) is not None:
            d[k] = [fix(z) for z in d[k]] if isinstance(d[k], list) else fix(d[k])
    d['G'] = fix(G)
    if d.get('lims'):
        d['lims'] = [tuple(fix(z) for z in q_) for q_ in d['lims']]
    return Problem('vector', t, d, q.letters + extra, q.conditions, q.assumed + [sp.Gt(s, 0, evaluate=False) for s in extra])


def _region(Q):
    if not all(REL.search(q) for q in Q):
        raise Bad('please give the region by inequalities, as in  x^2+y^2<1')


def _known(parts, xs, own):
    clash = set().union(*[e.free_symbols for e in parts]) & own - set(xs)
    if clash:
        raise Bad('the letter %s is the parameter already; please write the field with x, y and z' % min(map(str, clash)))


def singular(F, q):
    """Does a field have no value somewhere in the region? Its divisors, and what its roots and logarithms hold, are made as small as possible."""
    B = {z.base for e in F for z in sp.sympify(e).atoms(sp.Pow) if z.exp.is_negative or not z.exp.is_integer and z.base != sp.E}
    B |= {z.args[0] for e in F for z in e.atoms(sp.log)} | {sp.cos(z.args[0]) for e in F for z in e.atoms(sp.tan, sp.sec)} | {sp.sin(z.args[0]) for e in F for z in e.atoms(sp.cot, sp.csc)}
    xs = q.data['xs']
    own = {s.name: s for s in q.letters}
    own.update({x.name: x for x in xs})
    B = [b.xreplace({s: own[s.name] for s in b.free_symbols if s.name in own}) for b in B]
    B = [b for b in B if b.free_symbols & set(xs)]
    if not B:
        return False
    rng = random.Random(5)
    v = values(q.letters, q.conditions + q.assumed, rng, whole={s for s in q.letters if s.is_integer}) if q.letters else {}
    env = _num(v or {})
    C = [build(c) for c in q.data['conds']]

    def inside(p):
        try:
            return all(mp.re(c({**env, **p})) >= -1e-12 for c in C)
        except Exception:
            return False
    with mp.workdps(20):
        pts = []
        for i in range(6000):
            w = (1, 3, 10, 30)[i % 4]
            p = {x: mp.mpf(rng.uniform(-w, w)) for x in xs}
            if inside(p):
                pts.append(p)
                if len(pts) >= 200:
                    break
        if not pts:
            return False
        for b in map(build, B):
            def size(p):
                try:
                    return mp.mpmathify(b({**env, **p}))
                except Exception:
                    return mp.mpf(0)
            S = [size(p) for p in pts]
            if any(abs(mp.im(s)) > 1e-12 for s in S) or min(mp.re(s) for s in S) < 0 < max(mp.re(s) for s in S):
                return True
            order = sorted(range(len(pts)), key=lambda i: abs(S[i]))[:4]
            typical = sorted(abs(s) for s in S)[len(S) // 2]
            for i in order:
                p, s, w = pts[i], abs(S[i]), mp.mpf(1)
                for _ in range(500):
                    z = {x: t + w * mp.mpf(rng.gauss(0, 1)) for x, t in p.items()}
                    if inside(z) and abs(size(z)) < s:
                        p, s = z, abs(size(z))
                    else:
                        w = w * mp.mpf('.95') if w > 1e-9 else mp.mpf(1e-3)
                if s < 1e-5 * typical:
                    return True
    return False


def round_edge(q):
    """(centre, radius squared) when the region is one disc or ball."""
    C, xs = q.data['conds'], q.data['xs']
    if len(C) != 1:
        return None
    e = sp.expand(C[0])
    if not e.is_polynomial(*xs):
        return None
    e = sp.Poly(e, *xs)
    k = e.coeff_monomial(xs[0]**2)
    if e.total_degree() != 2 or not k.is_negative:
        return None
    c = [sp.simplify(e.coeff_monomial(x) / (-2 * k)) for x in xs]
    r2 = sp.simplify(e.as_expr() / -k + sum((x - a)**2 for x, a in zip(xs, c)))
    return None if r2.free_symbols & set(xs) else (c, sp.factor(r2))


# --- what the page shows

def region_tex(q):
    from .inequality import TEX
    return r',\ '.join(''.join((L(a) if i == 0 else '') + ' %s %s' % (TEX[op], L(b)) for i, (a, op, b) in enumerate(part)) for part in q.data.get('shown', []))


def head(p):
    """The left side of the answer, and what its letters stand for."""
    d = p.data
    op, f = d['op'], d['f']
    if op in curves.NOUN:
        return curves.head(d)
    if d.get('arc'):
        (t, a, b), = d['lims']
        w = curves.curve_tex(dict(form='graph', f=[None, d['graph'][1]])) if d.get('graph') else r'\mathbf{r}(%s) = %s' % (L(t), vec(d['curve']))
        x = L(d['graph'][0]) if d.get('graph') else L(t)
        return r'L = \int_{C} ds', w + r',\quad %s \le %s \le %s' % (L(a), x, L(b))
    F = vec(f) if isinstance(f, list) else r'\left(%s\right)' % L(f) if f.is_Add or f.is_Mul and op in ('grad', 'laplacian') else L(f)
    if op == 'grad' and d.get('at'):
        return r'\nabla ' + F, r'\text{at } %s = %s' % (vec(d['xs']), vec(d['at']))
    if op in ('grad', 'div', 'curl', 'laplacian'):
        return {'grad': r'\nabla ', 'div': r'\nabla\cdot ', 'curl': r'\nabla\times ', 'laplacian': r'\nabla^{2} '}[op] + F, ''
    if op == 'hessian':
        return r'\operatorname{Hess} %s' % F, ''
    if op == 'jacobian':
        return r'\frac{\partial %s}{\partial (%s)}' % (F, ',\\, '.join(L(x) for x in d['xs'])), ''
    if op == 'directional':
        return r'D_{\mathbf{u}} %s' % F, r'\mathbf{u} \parallel %s' % vec(d['dir']) + (r'\text{ at } %s' % vec(d['at']) if d['at'] else '')
    if op == 'potential':
        return r'\varphi', r'\nabla \varphi = ' + F
    field = isinstance(f, list)
    if op == 'line':
        (t, a, b), = d['lims']
        return (r'\int_{C} %s \cdot d\mathbf{r}' if field else r'\int_{C} %s \, ds') % F, r'C:\ %s = %s,\quad %s \le %s \le %s' % (vec(d['xs']), vec(d['curve']), L(a), L(t), L(b))
    if op == 'surface':
        if d['graph']:
            w = L(d['graph']) + ' = ' + L(d['surface'][d['xs'].index(d['graph'])])
        else:
            w = vec(d['xs']) + ' = ' + vec(d['surface'])
        w += r',\quad ' + (r',\ '.join(r'%s \le %s \le %s' % (L(a), L(s), L(b)) for s, a, b in d['lims']) if d['lims'] else region_tex(d['inner']))
        return (r'\iint_{S} %s \cdot d\mathbf{S}' if field else r'\iint_{S} %s \, dS') % F, r'S:\ ' + w
    if 'where_tex' not in d:
        q = d['inner'] if d['inner'].type == 'region' else read_command('int(1, [%s], %s)' % (','.join(map(str, d['xs'])), ', '.join(d['where'])))
        d['where_tex'] = region_tex(q)
    if op == 'circulation':
        return r'\oint_{\partial D} %s \cdot d\mathbf{r}' % F, r'D:\ ' + d['where_tex']
    if len(d['xs']) == 2:
        return r'\oint_{\partial D} %s \cdot \mathbf{n}\, ds' % F, r'D:\ ' + d['where_tex']
    return r'\iint_{\partial V} %s \cdot d\mathbf{S}' % F, r'V:\ ' + d['where_tex']


def show(p):
    a, b = head(p)
    return a + (r',\qquad ' + b if b else '')


def tex_value(p, v):
    if isinstance(v, sp.Tuple):
        return vec(v)
    return L(v)


def describe(p, a, v):
    d = p.data
    op = d['op']
    if op in curves.NOUN:
        out = dict(noun=curves.noun(d), found='Found', columns=['Test', ''])
        if a is not None:
            out['statement'] = curves.statement(d, a.value)
            if op in curves.tangents.NOUN and (isinstance(a.value, sp.Eq) or isinstance(a.value, sp.Tuple) and a.value and isinstance(a.value[0], sp.Eq)):
                out.update(tex=curves.tangents.show(a.value), text=curves.tangents.show(a.value, tex=False))
        out['check'] = curves.check_text(d) + (' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else '')
        return out
    out = dict(noun='arc length' if d.get('arc') else NOUN[op])
    h, where = head(p)
    tail = r',\qquad ' + where if where else ''
    if a is not None:
        out['statement'] = h + ' = ' + tex_value(p, a.value) + tail
        if op == 'potential':
            out['statement'] = r'\nabla\left(%s\right) = %s' % (L(a.value), vec(d['f'])) if a.value != sp.EmptySet else r'\text{No potential: there is no }\varphi\text{ with }\nabla\varphi = %s' % vec(d['f'])
            if a.value != sp.EmptySet:
                out['more'] = ['Any constant may be added.']
            else:
                out.update(tex=r'\text{none}', text='no potential')
    if 'inner' in d:
        out['columns'] = ['Integral computed', 'Answer']
        more = {'surface': 'The flux is counted in the direction of %s.' % ('larger $%s$' % L(d['graph']) if d.get('graph') else r'$\mathbf{r}_{%s} \times \mathbf{r}_{%s}$, which is $%s$' % (*(L(u) for u in d['params']), vec(d['normal'])) if d.get('params') else '') if isinstance(d['f'], list) else '',
                'flux': 'The flux is counted outwards.', 'circulation': 'The edge is followed counterclockwise.'}.get(op)
        if more:
            out['more'] = [more]
        if d.get('edge'):
            out['note'] = 'The field has no value at a point inside, so %s theorem cannot be used. The integral over the edge was calculated directly.' % ("Green's" if len(d['xs']) == 2 else "Gauss's")
        return out
    if d.get('coords'):
        out['more'] = [curvilinear.told(d['coords'], d['xs'], op == 'grad' or op == 'div' or op == 'curl' and len(d['xs']) == 3)]
    out['found'] = 'Found'
    out['check'] = ('Two of the derivatives that would have to be equal differ, so there is no potential.' if a is not None and a.value == sp.EmptySet else
                    'The derivatives of the answer, calculated as difference quotients, give back the field.' if op == 'potential' else
                    'The typed field was written with x, y and z, and the answer equals the derivatives calculated there as difference quotients.' if d.get('coords') else
                    'The answer equals the derivatives calculated as difference quotients from what was typed.') + (
        ' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else '')
    out['columns'] = ['Test', '']
    return out


# --- checking

def partial_(g, at, x, n=1, way='step'):
    """The n-th derivative of g in x at a place, from values of g only."""
    h = lambda z: mp.mpmathify(g({**at, x: z}))
    if way != 'quad':
        return mp.diff(h, at[x], n)
    N, r = 12, mp.mpf('.02')                                 # Cauchy's integral by equal steps round a small circle, which is very accurate
    W = [mp.expjpi(mp.mpf(2 * k) / N) for k in range(N)]
    return mp.factorial(n) / (N * r**n) * sum(h(at[x] + r * w) / w**n for w in W)


class Checker:
    NEEDED = 3

    def __init__(self, p, seed=7, seconds=12):
        self.p, self.rng = p, random.Random(seed)
        self.done, self.trouble, self.divergent = [], [], 0

    def prepare(self, n=3):
        return []

    def places(self):
        d = self.p.data
        if d.get('form') == 'implicit' and not d.get('at'):
            yield from self.on_curve()
            return
        F = d['f'] if isinstance(d['f'], list) else [d['f']]
        B = [build(z) for z in F]
        for i in range(60):
            v = values(self.p.letters, self.p.conditions + self.p.assumed, self.rng, whole={s for s in self.p.letters if s.is_integer}) if self.p.letters else {}
            if v is None:
                return
            v = dict(v)
            if d.get('coords'):
                r, q = curvilinear.place(self.rng)
                v.update(zip(d['xs'], [r] + ([q(.3, 2.8), q(-3, 3)] if d['coords'] == 'spherical' else [q(-3, 3), q(-2, 2)])))
            else:
                v.update({x: sp.Rational(self.rng.randint(-190 if i % 3 else 20, 190), 97) for x in d['xs']})
            try:
                y = [mp.mpmathify(b(_num(v))) for b in B]
                if all(mp.isfinite(z) and abs(mp.im(z)) < 1e-20 * (1 + abs(z)) for z in y):
                    yield v
            except FAIL + (ZeroDivisionError,):
                continue

    def on_curve(self):
        d = self.p.data
        for i in range(30):
            v = values(self.p.letters, self.p.conditions + self.p.assumed, self.rng, whole={s for s in self.p.letters if s.is_integer}) if self.p.letters else {}
            if v is None:
                return
            P = curves.on_curve(d, self.rng, _num(dict(v)))
            if P is not None:
                yield {**dict(v), **P}

    def wanted(self, n, way):
        """The answer at one place, from values of the typed functions."""
        d = self.p.data
        op, xs = d['op'], d['xs']
        if op in curves.NOUN:
            return curves.numbers(d, n, way, partial_, build)
        F = [build(z) for z in (d['f'] if isinstance(d['f'], list) else [d['f']])]
        if d.get('coords'):
            return curvilinear.wanted(op, F, xs, d['coords'], n, way, partial_)
        D = lambda g, x, k=1: partial_(g, n, x, k, way)
        if op == 'grad':
            if d.get('at'):
                n = {**n, **{x: mp.mpmathify(build(z)(n)) for x, z in zip(xs, d['at'])}}
            return [D(F[0], x) for x in xs]
        if op == 'div':
            return [sum(D(g, x) for g, x in zip(F, xs))]
        if op == 'laplacian':
            return [sum(D(F[0], x, 2) for x in xs)]
        if op == 'curl':
            J = lambda i, j: D(F[i], xs[j])
            return [J(1, 0) - J(0, 1)] if len(F) == 2 else [J(2, 1) - J(1, 2), J(0, 2) - J(2, 0), J(1, 0) - J(0, 1)]
        if op == 'jacobian':
            return [D(g, x) for g in F for x in xs]
        if op == 'hessian':
            return [partial_(lambda at: partial_(F[0], at, y, 1, way), n, x, 1, way) if x != y else D(F[0], x, 2) for x in xs for y in xs]
        if op == 'directional':
            u = [mp.mpmathify(build(z)(n)) for z in d['dir']]
            at = {**n, **({x: mp.mpmathify(build(z)(n)) for x, z in zip(xs, d['at'])} if d['at'] else {})}
            size = mp.sqrt(sum(z * z for z in u))
            s = sp.Dummy('s')
            return [partial_(lambda q: F[0]({**at, **{x: at[x] + q[s] * z / size for x, z in zip(xs, u)}}), {s: mp.mpf(0)}, s, 1, way)]

    def check(self, ans, way='step', dps=30):
        self.answer = ans.value
        op, v, xs = self.p.data['op'], ans.value, self.p.data['xs']
        n = len(xs)
        shape = {'grad': n, 'curl': 3 if n == 3 else 1, 'hessian': n * n, 'jacobian': n * (len(self.p.data['f']) if op == 'jacobian' else 1)}.get(op, 1)
        if op == 'potential':
            return self.potential(v, way, dps)
        if op in curves.tangents.NOUN:
            return curves.tangents.check(self, ans, way, dps)
        mine = list(v) if isinstance(v, (sp.Tuple, sp.MatrixBase)) else [v]
        if op in curves.NOUN:
            k, M = curves.shape(self.p.data)
            if len(mine) != k or (M is None) != (not isinstance(v, sp.MatrixBase)) or M and v.shape != M or not all(isinstance(z, sp.Expr) for z in mine):
                return Verdict('no', 'the answer has the wrong form')
        elif len(mine) != shape or isinstance(v, sp.MatrixBase) and v.shape != ((n, n) if op == 'hessian' else (len(self.p.data['f']), n)) or not all(isinstance(z, sp.Expr) for z in mine):
            return Verdict('no', 'the answer has the wrong form')
        good = []
        try:
            B = [build(z) for z in mine]
            with limit(12), mp.workdps(dps):
                for at in self.places():
                    m = _num(at)
                    try:
                        want = self.wanted(m, way)
                        got = [mp.mpmathify(b(m)) for b in B]
                    except FAIL + (ZeroDivisionError,):
                        continue
                    if not all(mp.isfinite(z) for z in want):
                        continue
                    if any(abs(w - g) > mp.mpf('1e-9' if way != 'quad' else '1e-8') * (1 + abs(w)) for w, g in zip(want, got)):
                        return Verdict('wrong', 'the answer differs from the derivatives calculated with numbers', good)
                    good.append((at, want[0], got[0]))
                    if len(good) >= self.NEEDED:
                        return Verdict('yes', '', good)
        except TimeUp:
            pass
        except FAIL as z:
            return Verdict('no', str(z), good)
        return Verdict('no', 'the answer could not be tested with numbers', good)

    def potential(self, v, way, dps):
        d = self.p.data
        xs, F = d['xs'], [build(z) for z in d['f']]
        good = []
        try:
            g = None if v == sp.EmptySet else build(v)
            with limit(12), mp.workdps(dps):
                for at in self.places():
                    m = _num(at)
                    try:
                        if g is None:
                            off = [(abs(a - b), a, b) for i in range(len(xs)) for j in range(i) for a, b in [(partial_(F[i], m, xs[j], 1, way), partial_(F[j], m, xs[i], 1, way))]]
                            if max(off)[0] > mp.mpf('1e-8') * (1 + max(abs(z) for o in off for z in o[1:])):
                                good.append((at, *max(off)[1:]))
                        else:
                            near = False
                            for x, f in zip(xs, F):
                                w, y = mp.mpmathify(f(m)), partial_(g, m, x, 1, way)
                                if abs(w - y) > mp.mpf('1e-9') * (1 + abs(w)):
                                    if way == 'quad' and abs(w - partial_(g, m, x, 1, 'step')) <= mp.mpf('1e-9') * (1 + abs(w)):
                                        near = True                  # the circle of Cauchy's integral met a pole or the cut of a log
                                        break
                                    return Verdict('wrong', 'the gradient of the answer is not the field', good)
                            if near:
                                continue
                            good.append((at, w, y))
                    except FAIL + (ZeroDivisionError,):
                        continue
                    if len(good) >= self.NEEDED:
                        return Verdict('yes', '', good, note=around(self.p) if g is not None else '')
        except TimeUp:
            pass
        except FAIL as z:
            return Verdict('no', str(z), good)
        return Verdict('no', 'a potential may exist' if v == sp.EmptySet else 'the answer could not be tested with numbers', good)

    def confirm(self, verdict, seconds=10):
        """The same at new places, the derivatives from Cauchy's integral around each place in the complex plane."""
        before, self.rng = self.rng, random.Random(23)
        note = verdict.note
        try:
            with limit(seconds):
                v = self.check(Answer(self.answer, ''), 'quad', 25)
        except TimeUp:
            return verdict
        finally:
            self.rng = before
        if v.level == 'yes':
            verdict.level, verdict.second = 'twice', "derivatives calculated another way, as Cauchy's integrals, at other places"
        elif v.level == 'wrong':                             # |x| is no function of a complex number, so the integral says nothing there
            d = self.p.data
            F = d['f'] if isinstance(d['f'], list) else [d['f']]
            if not any(z.has(sp.Abs, sp.sign, sp.floor, sp.Max, sp.Min) for z in F):
                verdict.level, verdict.reason = 'no', v.reason
        verdict.note = note
        return verdict


def around(p):
    """A field may have a potential near every point and still none on the whole plane: -y/(x^2+y^2), x/(x^2+y^2)."""
    d = p.data
    xs, F = d['xs'], d['f']
    if len(xs) != 2 or p.letters:
        return ''
    dens = {b.base for e in F for b in e.atoms(sp.Pow) if b.exp.is_negative and b.base.free_symbols & set(xs)}
    for q in dens:
        try:
            with limit(4):
                S = sp.solve([sp.diff(q, x) for x in xs] + [q], xs, dict=True)
        except (TimeUp, Exception):
            continue
        for s in S:
            c = [s.get(x) for x in xs]
            if None in c or not all(z.is_real for z in c):
                continue
            f = [build(z) for z in F]
            for r in (mp.mpf('.5'), mp.mpf('.31')):
                N = 60
                tot = mp.mpf(0)
                for k in range(N):
                    t = 2 * mp.pi * (k + mp.mpf('.3')) / N
                    at = {xs[0]: mp.mpf(sp.N(c[0], 20)) + r * mp.cos(t), xs[1]: mp.mpf(sp.N(c[1], 20)) + r * mp.sin(t)}
                    tot += (-mp.sin(t) * f[0](at) + mp.cos(t) * f[1](at)) * r * 2 * mp.pi / N
                if abs(tot) < 1e-8:
                    break
            else:
                return 'This holds near each point, but there is no potential on the whole plane without (%s, %s): the integral of the field once around that point is %s, not 0.' % (*c, mp.nstr(tot, 8))
    return ''


def agrees(p):
    """The integrand handed to the solver against one made of difference quotients of what was typed. '' or what is wrong."""
    d = p.data
    q = d['inner']
    rng = random.Random(13)
    f = [build(z) for z in (d['f'] if isinstance(d['f'], list) else [d['f']])]
    G = build(d['G'])
    xs, op, good = d['xs'], d['op'], 0
    edge = bool(d.get('edge'))
    for i in range(80):
        v = values(p.letters, p.conditions + p.assumed, rng, whole={s for s in p.letters if s.is_integer}) if p.letters else {}
        env = _num(v or {})
        with mp.workdps(30):
            try:
                if d.get('lims'):
                    at = dict(env)
                    for s, a, b in reversed(d['lims']):
                        a, b = (mp.mpmathify(build(z)(at)) if abs(z) != sp.oo else mp.mpf(3) * (1 if z > 0 else -1) for z in (a, b))
                        at[s] = a + (b - a) * mp.mpf(rng.uniform(.02, .98))
                else:
                    at = {**env, **{x: mp.mpf(rng.uniform(-1.5, 1.5)) for x in q.data['xs']}}
                    at.update({x: t for x in xs for k, t in list(at.items()) if k.name == x.name})
                    if not all(mp.re(build(c)(at)) > 0 for c in q.data['conds']):
                        if i < 60:
                            continue
                if op in ('flux', 'circulation') and not edge:
                    J = lambda a, b: partial_(f[a], at, xs[b])
                    want = sum(J(k, k) for k in range(len(xs))) if op == 'flux' else J(1, 0) - J(0, 1)
                else:
                    C = [build(z) for z in d.get('curve') or d['surface']]
                    U = [s for s, _, _ in d['lims']] if d.get('curve') else d['params']
                    T = [[partial_(c, at, u) for c in C] for u in U]
                    place = {**env, **{x: mp.mpmathify(c(at)) for x, c in zip(xs, C)}}
                    N = T[0] if len(U) == 1 else cross(*T)
                    if op == 'flux' and len(U) == 1:
                        N = [N[1], -N[0]]
                    if d.get('turned'):
                        N = [-z for z in N]
                    y = [g(place) for g in f]
                    want = sum(a * b for a, b in zip(y, N)) if isinstance(d['f'], list) else y[0] * mp.sqrt(sum(z * z for z in N))
                got = mp.mpmathify(G(at))
            except FAIL + (ZeroDivisionError,):
                continue
            if not mp.isfinite(want):
                continue
            if abs(want - got) > mp.mpf('1e-9') * (1 + abs(want)):
                return 'the integrand does not agree with the field'
            good += 1
            if good >= 4:
                return ''
    return 'the integrand could not be tested with numbers'


def finish(p, r):
    """The result of the ordinary integral as the result of p."""
    v = r['verdict']
    if v is not None and v.level in ('yes', 'twice'):
        try:
            with limit(8):
                bad = agrees(p)
        except (TimeUp, Exception):
            bad = 'the integrand could not be tested with numbers'
        if bad:
            v.level, v.reason = 'no', bad
            r['good'] = []
    return r


TYPE = register(ProblemType('vector', read, show, Checker, ['vector']))

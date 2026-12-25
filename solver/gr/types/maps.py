"""Pictures of functions and fields of two variables:

    contour(x^2-y^2)      contour(sin(x)*y, [x,-3,3], [y,-2,2])      field([-y, x])      plot([-y,x], [x,y])

Contour lines join places with the same value; arrows show a field. Answers of vector calculus and of largest and smallest values in
two variables come with such a picture, with the region, the path and its direction, and the points found. Everything is worked out
here from the functions that were typed, and drawn on the page as SVG.
"""
import math
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import build
from ..problem import Problem, ProblemType, register
from ..reader import is_latex, split_conditions
from . import shaded
from .inequality import SIGN
from .integral import FAIL, _commas, _conditions

PX, PY = 644, 352                                            # the size of the drawing on the page
NX, NY = 64, 35                                              # the grid of values the pointer reads
AX, AY = 16, 9                                               # arrows


def read(t):
    body, words = split_conditions(t)
    m = re.match(r'\s*(contour|contours|field|plot)\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m or is_latex(body):
        return None
    if m[1].lower() == 'field' and "'" in body:             # a differential equation
        from . import flow
        return flow.read(t, body, words)
    word, P = m[1].lower().rstrip('s'), [q.strip() for q in _commas(m[2])]
    strip = lambda q: [z.strip() for z in _commas(q[1:-1])] if q[:1] == '[' and q[-1:] == ']' else None
    lists = [strip(q) for q in P[1:]]
    if word == 'plot' and (SIGN.search(body) or not any(lists)):
        return None                                          # a curve or a shaded region
    if not P or not P[0] or None in lists:
        raise Bad('please type  contour(f)  or  field([P, Q]),  with the part to show in square brackets if you like, as in  contour(x*y, [x,-3,3], [y,-2,2])')
    F = strip(P[0])
    if word == 'field' and F is None or word == 'contour' and F is not None or F is not None and len(F) != 2:
        raise Bad('a field in the plane needs two components, as in  field([-y, x]);  contour needs one function')
    E = [plain.read(z) for z in F or [P[0]]]
    cs, _ = _conditions(words)
    given = {c.lhs: c.rhs for c in cs if isinstance(c, sp.Eq) and c.lhs.is_Symbol}
    E = [e.subs(given) for e in E]
    names, R = [], {}
    for q in lists:
        if len(q) == 3 and not plain.read(q[1]).free_symbols - set(given):
            v = plain.read(q[0])
            a, b = (plain.read(z).subs(given) for z in q[1:])
            try:
                R[v] = (float(a), float(b))
            except TypeError:
                raise Bad('the range must be two numbers')
            if not all(map(math.isfinite, R[v])) or R[v][0] >= R[v][1]:
                raise Bad('the range must go from a smaller number to a larger one')
            names.append(v)
        else:
            names += [plain.read(z) for z in q]
    if not all(v.is_Symbol for v in names):
        raise Bad('the variables must be letters')
    names = list(dict.fromkeys(names))
    free = set().union(*(e.free_symbols for e in E))
    x, y = sp.symbols('x y')
    if len(names) < 2:
        names = [x, y] if free | set(names) <= {x, y} else sorted(free | set(names), key=str)
    if len(names) != 2:
        raise Bad('the picture needs two variables and numbers for all other letters, as in  contour(a*x^2+y^2) for a=2')
    other = sorted(free - set(names), key=str)
    if other:
        raise Bad('the picture needs a number for %s; add it after for, as in  for %s=2' % (other[0], other[0]))
    S = {v: sp.Symbol(v.name, real=True) for v in names}
    return Problem('map', t, dict(E=[e.xreplace(S) for e in E], xs=[S[v] for v in names], ranges={S[v]: r for v, r in R.items()}, field=F is not None), [], [], [])


def show(p):
    if 'flow' in p.data:
        from . import flow
        return flow.show(p)
    d, L = p.data, lambda e: sp.latex(e, ln_notation=True, inv_trig_style='full')
    return r'\left(%s\right)' % r',\ '.join(map(L, d['E'])) if d['field'] else L(d['E'][0])


# --- values

class Values:
    """A function of two numbers: a real value, or None. Each place is worked out once."""

    def __init__(self, e, xs):
        self.e, self.xs, self.seen = sp.sympify(e), xs, {}
        self.slow = None
        try:
            self.f = sp.lambdify(xs, self.e, 'math')
            self.f(.31, .47)
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
        except Exception:                                    # a special function
            self.f, self.slow = None, build(self.e)

    def __call__(self, x, y):
        k = (x, y)
        if k not in self.seen:
            self.seen[k] = self.work(x, y)
        return self.seen[k]

    def work(self, x, y):
        try:
            z = self.f(x, y) if self.f else complex(self.slow({self.xs[0]: mp.mpf(x), self.xs[1]: mp.mpf(y)}))
            if isinstance(z, complex):
                z = z.real if abs(z.imag) <= 1e-9 * max(1, abs(z.real)) else None
            return float(z) if z is not None and math.isfinite(z) else None
        except (ValueError, ZeroDivisionError, OverflowError, TypeError) + FAIL:
            return None


def r6(z):
    return None if z is None else float('%.6g' % z)


def nice(h):
    """A round step of about h."""
    p = 10 ** math.floor(math.log10(h))
    return next(k * p for k in (1, 2, 2.5, 5, 10) if k * p >= h * .999)


def equal(X, Y):
    """The same unit on both axes, so that circles are round and arrows cross contour lines at right angles."""
    u = max((X[1] - X[0]) / PX, (Y[1] - Y[0]) / PY)
    return tuple((sum(R) / 2 - u * n / 2, sum(R) / 2 + u * n / 2) for R, n in ((X, PX), (Y, PY)))


def around(P, pad=.35, least=1.5):
    """A window round the points P."""
    out = []
    for Z in zip(*P):
        lo, hi = min(Z), max(Z)
        w = max(pad * (hi - lo), least if hi - lo < 1e-9 else 0)
        out.append((lo - w, hi + w))
    return equal(*out)


def levels(V, marks, whole):
    """Round values for the contour lines. With points found, the step follows the differences between their values."""
    Z = sorted(z for z in V if z is not None)
    if not Z or Z[-1] - Z[0] < 1e-9 * (1 + abs(Z[0])):
        return []
    q = lambda f: Z[int(f * (len(Z) - 1))]
    lo, hi = q(.03), q(.97)
    M = [z for z in marks if z is not None]
    if M and max(M) - min(M) > 1e-6 * (1 + max(map(abs, M))):
        s = nice((max(M) - min(M)) / (9 if whole else 4))
        lo, hi = max(Z[0], min(M) - (0 if whole else 4 * s)), min(Z[-1], max(M) + (0 if whole else 6 * s))
    else:
        if M:
            lo, hi = min(lo, *M), max(hi, *M)
        if hi - lo <= 0:
            lo, hi = Z[0], Z[-1]
        s = nice((hi - lo) / 13)
    return [k * s for k in range(math.ceil(lo / s - 1e-9), math.floor(hi / s + 1e-9) + 1)][:24]


# --- the parts of a picture

def contours(F, X, Y, marks=(), whole=False):
    V = [F(X[0] + (X[1] - X[0]) * i / NX, Y[0] + (Y[1] - Y[0]) * j / NY) for i in range(NX + 1) for j in range(NY + 1)]
    L = levels(V, marks, whole)
    out = []
    for k, c in enumerate(L):
        def g(x, y, c=c):
            z = F(x, y)
            return None if z is None else z - c
        runs = shaded.follow(g, X, Y, 90)
        if runs:
            out.append(dict(v=r6(c) + 0., t=round(k / max(1, len(L) - 1), 3), runs=runs))
    return out


def arrows(U, V, X, Y):
    """Arrows on a grid, the length that the longest gets, and whether some are longer still."""
    P = []
    for i in range(AX):
        for j in range(AY):
            x, y = X[0] + (X[1] - X[0]) * (i + .5) / AX, Y[0] + (Y[1] - Y[0]) * (j + .5) / AY
            u, v = U(x, y), V(x, y)
            if u is not None and v is not None:
                P.append([r6(x), r6(y), r6(u), r6(v)])
    M = sorted(math.hypot(u, v) for _, _, u, v in P)
    if not M or M[-1] < 1e-12:
        return dict(list=[], ref=0, cut=False)
    ref = M[int(.9 * (len(M) - 1))]
    cut = M[-1] > 2.5 * ref > 0
    return dict(list=P, ref=r6(ref if cut else M[-1]), cut=cut)


def rim(conds, strict, xs, X, Y):
    """The edge of a region, in pieces with the region on the left, and the arrows that show the direction along it and out of it."""
    S = shaded.Signs(conds, xs)
    e = 2e-3 * (X[1] - X[0])
    out = []
    for k in range(len(conds)):
        for run in shaded.follow(lambda x, y, k=k: S.at(k, x, y), X, Y):
            piece, side = [], 0
            for p, q in zip(run, run[1:]):
                w = math.hypot(q[0] - p[0], q[1] - p[1])
                now = 0
                if w:
                    c, n = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), (-(q[1] - p[1]) / w * e, (q[0] - p[0]) / w * e)
                    l, r = S.inside(c[0] + n[0], c[1] + n[1]), S.inside(c[0] - n[0], c[1] - n[1])
                    now = 1 if l and not r else -1 if r and not l else 0
                elif piece:
                    now = side
                if now != side:
                    if side and len(piece) > 1:
                        out.append((piece[::side], strict[k]))
                    piece = [p]
                    side = now
                piece.append(q)
            if side and len(piece) > 1:
                out.append((piece[::side], strict[k]))
    return out, S


def within(run, conds, xs):
    """The parts of a line where no condition is broken; a line along the edge counts."""
    G = [Values(c, xs) for c in conds]
    size = max(abs(z) for q in run for z in q) + 1
    ok = lambda q: all(z is not None and z > -1e-4 * size for z in (g(*q) for g in G))
    out, now = [], []
    for q in run:
        if ok(q):
            now.append(q)
        else:
            out, now = out + [now], []
    return [r for r in out + [now] if len(r) > 1]


def heads(run, n, out=False):
    """n places along a line with its direction, or with the direction out of the region on its left."""
    D = [0.]
    for p, q in zip(run, run[1:]):
        D.append(D[-1] + math.hypot(q[0] - p[0], q[1] - p[1]))
    def at(s):
        s = min(max(s, 0), D[-1])
        i = next(i for i in range(1, len(D)) if D[i] >= s and D[i] > D[i - 1])
        t = (s - D[i - 1]) / (D[i] - D[i - 1])
        return [c + t * (d - c) for c, d in zip(run[i - 1], run[i])]
    if not D[-1]:
        return []
    P, h = [], min(.02 * D[-1], .5 * D[-1] / n)
    for k in range(n):
        s = D[-1] * (k + .5) / n
        (x, y), a, b = at(s), at(s - h), at(s + h)
        u, v = b[0] - a[0], b[1] - a[1]
        w = math.hypot(u, v)
        if w:
            P.append([r6(x), r6(y), r6((v if out else u) / w), r6((-u if out else v) / w)])
    return P


def picture(xs, X, Y, f=None, F=None, marks=(), conds=(), strict=(), along='', path=(), lines=(), seconds=10, labels=None, whole=False):
    """The data the page needs. f: function for contour lines; F: field for arrows; marks: (kind, x, y, value); conds: region, each > 0;
    along: 'round' or 'out' for arrows on its edge; path: (points, label) of a curve; lines: (kind or '', equation, value)."""
    L = lambda e: sp.latex(e, ln_notation=True, inv_trig_style='full')
    with limit(seconds):
        P = dict(kind='map', x=[r6(z) for z in X], y=[r6(z) for z in Y], var=L(xs[0]), up=L(xs[1]), grid=dict(nx=NX, ny=NY), levels=[], arrows=None, shade=[], edge=[], heads=[], path=[],
                 marks=[dict(k=k, x=r6(x), y=r6(y), v=r6(v)) for k, x, y, v in marks if X[0] <= x <= X[1] and Y[0] <= y <= Y[1]], lines=[], labels=labels or {}, table=[])
        G = {}
        if F is not None:
            G['u'], G['v'] = (Values(z, xs) for z in F)
            P['arrows'] = arrows(G['u'], G['v'], X, Y)
        if f is not None:
            G['f'] = Values(f, xs)
            P['levels'] = contours(G['f'], X, Y, [m[3] for m in marks] + [v for _, _, v in lines if v is not None], whole)
        at = lambda i, j: (X[0] + (X[1] - X[0]) * i / NX, Y[0] + (Y[1] - Y[0]) * j / NY)
        for k, g in G.items():
            P['grid'][k] = [[r6(g(*at(i, j))) for i in range(NX + 1)] for j in range(NY + 1)]
        for a in range(5):
            for b in range(3):
                x, y = X[0] + (X[1] - X[0]) * a / 4, Y[0] + (Y[1] - Y[0]) * b / 2
                P['table'].append([r6(x), r6(y)] + [r6(G[k](x, y)) for k in ('f', 'u', 'v') if k in G])
        if conds:
            E, S = rim(conds, strict, xs, X, Y)
            P['shade'] = shaded.shade(S, X, Y)[0]
            P['edge'] = [dict(run=r, strict=s) for r, s in E]
            size = lambda r: sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(r, r[1:])) / (X[1] - X[0])
            if along:
                P['heads'] = [h for r, _ in E for h in heads(r, max(1, min(8, round(size(r) / .14))), along == 'out')]
        for run in path:
            P['path'].append([[r6(a), r6(b)] for a, b in run])
            P['heads'] += heads(run, 3)
        for k, e, v in lines:
            g = Values(e, xs)
            runs = shaded.follow(g, X, Y, 110)
            if k and conds:                                  # only the part that belongs to the region
                runs = [r for run in runs for r in within(run, conds, xs)]
            P['lines'].append(dict(k=k, v=r6(v), runs=runs))
    return P


# --- pictures that go with answers

def number(z):
    return float(mp.re(mp.mpmathify(build(sp.sympify(z))({}))))


def region_window(conds, shown, xs, P=()):
    """The window for a region, from the module that describes it by limits."""
    got = shaded.draw(shown, xs, seconds=6)
    X, Y = got['x'], got['y']
    if any(not (X[0] < x < X[1] and Y[0] < y < Y[1]) for x, y in P):
        return around([(X[0], Y[0]), (X[1], Y[1]), *P], .05)
    return equal(X, Y)


def extremes(p, a):
    from .. import extrema
    d, rows = p.data, extrema.listed(a.value)
    xs = d['xs']
    pts = [(k, *map(number, at), number(y)) for k, y, at in rows if not isinstance(at, sp.Eq)]
    curves = [(k, at.lhs - at.rhs, number(y)) for k, y, at in rows if isinstance(at, sp.Eq)]
    if len(xs) == 1:
        return line(d, pts)
    if len(xs) != 2:
        return None
    ins = [q for part in d['shown'] for q in part if '=' != q[1] and '==' != q[1]] if d['ins'] else []
    P = [(x, y) for _, x, y, _ in pts]
    conds, strict = [], []
    if d['ins']:
        conds, strict = [e for e, _ in d['ins']], [s for _, s in d['ins']]
        X, Y = region_window(conds, [[(e, '>' if s else '>=', sp.Integer(0))] for e, s in d['ins']], xs, P)
    else:
        for e in d['eqs']:                                   # a closed curve is shown as a whole
            m = 4 * (1 + max([abs(z) for q in P for z in q] or [1]))
            runs = shaded.follow(Values(e, xs), equal((-m, m), (-m, m))[0], (-m, m), 110)
            Q = [q for r in runs for q in r]
            if Q and max(abs(q[1]) for q in Q) < .97 * m and max(abs(q[0]) for q in Q) < 1.5 * m:
                P += [(min(q[0] for q in Q), min(q[1] for q in Q)), (max(q[0] for q in Q), max(q[1] for q in Q))]
        X, Y = around(P or [(0., 0.)], .35 if P else 1, 1.5 if P else 2.5)
    return picture(xs, X, Y, f=d['f'], marks=pts, conds=conds, strict=strict, lines=curves + [('', e, None) for e in d['eqs']],
                   labels=dict(f='f'), whole=bool(d['ins'] or d['eqs']))


def line(d, pts):
    """One variable: the curve with the points on it."""
    from .plot import draw
    x = d['xs'][0]
    ends = [float(z) for e, _ in d['ins'] if e.is_polynomial(x) for z in sp.real_roots(sp.Poly(e, x))]
    Z = [q[1] for q in pts] + ends
    if not Z:
        Z = [0.]
    lo, hi = min(Z), max(Z)
    w = max(.4 * (hi - lo), 2 if hi - lo < 1e-9 else 0)
    side = lambda z: w if z not in ends else .04 * (hi - lo)
    P = draw([d['f']], x, lo - side(lo), hi + side(hi))
    if P:
        P['marks'] = [dict(k=k, x=r6(a), y=r6(v), v=r6(v)) for k, a, v in pts]
        V = [m['y'] for m in P['marks']]
        if V:
            h = P['y'][1] - P['y'][0]
            P['y'] = [min(P['y'][0], min(V) - .08 * h), max(P['y'][1], max(V) + .08 * h)]
    return P


def vectors(p, a):
    d = p.data
    op, xs, f = d['op'], d['xs'], d['f']
    if len(xs) != 2 or op == 'surface':
        return None
    X, Y = equal((-3., 3.), (-3., 3.))
    v = a.value
    if op in ('grad', 'directional', 'laplacian', 'hessian'):
        grad = [sp.diff(f, x) for x in xs]
        if op == 'grad':
            return picture(xs, X, Y, f=f, F=list(v), labels=dict(f='f', F=r'\nabla f'))
        at = [number(z) for z in d['at']] if d.get('at') else None
        if at:
            X, Y = around([tuple(at)], 1, 2)
        P = picture(xs, X, Y, f=f, F=grad if op == 'directional' else None, labels=dict(f='f', F=r'\nabla f', path=r'\mathbf{u}'))
        if at:
            u = [number(z) for z in d['dir']]
            w = math.hypot(*u)
            P['heads'] = [[r6(at[0]), r6(at[1]), r6(u[0] / w), r6(u[1] / w)]]
            P['from'] = True
        return P
    if op == 'potential':
        some = v != sp.EmptySet
        return picture(xs, X, Y, f=v if some else None, F=f, labels=dict(f=r'\varphi', F=r'\mathbf{F}'))
    if op in ('div', 'curl') or op == 'jacobian' and len(f) == 2:
        return picture(xs, X, Y, F=f, labels=dict(F=r'\mathbf{F}'))
    field = isinstance(f, list)
    if op == 'line':
        (t, lo, hi), = d['lims']
        lo, hi = number(lo), number(hi)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return None
        C = [build(z) for z in d['curve']]
        run = [tuple(float(mp.re(mp.mpmathify(c({t: mp.mpf(lo + (hi - lo) * k / 240)})))) for c in C) for k in range(241)]
        X, Y = around(run, .3, 1)
        return picture(xs, X, Y, f=None if field else f, F=f if field else None, path=[run], labels=dict(f='f', F=r'\mathbf{F}', path='C'))
    if op in ('flux', 'circulation'):
        given = {q.lhs: q.rhs for q in p.fixed or []}
        S = shaded.make(d['where'], [sp.Symbol(x.name) for x in xs], given)
        shown = S.data['shown']
        conds, strict = shaded.conditions(shown), [False for part in shown for _ in part]      # the edge counts, however it was typed
        X, Y = region_window(conds, shown, S.data['xs'])
        F = [z.xreplace(dict(zip(xs, S.data['xs']))) for z in f]
        return picture(S.data['xs'], X, Y, F=F, conds=conds, strict=strict, along='out' if op == 'flux' else 'round', labels=dict(F=r'\mathbf{F}', area='D', edge=r'\mathbf{n}' if op == 'flux' else r'\partial D'))
    return None


def result(p):
    d = p.data
    base = dict(kind='map', read=p.latex(), given=[], assumed=[], whole=[], samples=[], noun='picture')
    if 'flow' in d:
        from . import flow
        return flow.result(p, base)
    x, y = d['xs']
    R = d['ranges']
    X, Y = equal((-3., 3.), (-3., 3.))
    if len(R) == 2:
        X, Y = R[x], R[y]
    elif R:                                                  # the other one to fit
        v = next(iter(R))
        lo, hi = R[v]
        h = (hi - lo) * (PY / PX if v == x else PX / PY) / 2
        X, Y = ((lo, hi), (-h, h)) if v == x else ((-h, h), (lo, hi))
    try:
        P = picture(d['xs'], X, Y, F=d['E'], labels=dict(F=r'\mathbf{F}'), seconds=20) if d['field'] else picture(d['xs'], X, Y, f=d['E'][0], labels=dict(f='f'), seconds=20)
    except TimeUp:
        return dict(base, state='none', reason='the picture took too long')
    if not P['levels'] and not (P['arrows'] and P['arrows']['list']):
        return dict(base, state='none', reason='no point of the range could be worked out, or the value is the same everywhere')
    return dict(base, state='plot', plot=P)


TYPE = register(ProblemType('map', read, show, None, []))

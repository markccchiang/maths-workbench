"""Inequalities in two unknowns, drawn as a shaded region:

    x+y<4, y>x^2      plot(x^2+y^2<4, x>0)      plot([y>x^2, y<x+2], [x, -3, 3], [y, 0, 5])      solve([x+y<4, y>x^2], [x,y])

The picture comes from the inequalities alone: along many vertical lines, signs tell which stretches belong to the region, and the
boundaries are followed across a grid. The description by limits (gr/areas.py) is a separate piece of work, and is only shown
when it agrees with the inequalities at random points.
"""
import math
import re

import mpmath as mp
import sympy as sp

from .. import areas, nested, plain, quad
from ..clock import TimeUp, limit
from ..latex import Bad
from ..problem import Problem, ProblemType, register
from ..reader import split_conditions
from .inequality import SAME, SIGN, TEX
from .integral import FAIL, _commas, _conditions
from .region import OPS

COLS, ROWS, GRID = 360, 120, 150


def is_one(t):
    return bool(re.match(r'\s*plot\s*\(', t, re.I)) and bool(SIGN.search(split_conditions(t)[0]))


def read(t):
    """plot(...) with an inequality inside."""
    if not is_one(t):
        return None
    body, words = split_conditions(t)
    m = re.match(r'\s*plot\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m:
        return None
    strip = lambda q: q.strip()[1:-1] if q.strip()[:1] == '[' and q.strip()[-1:] == ']' else q
    parts, ranges = [], {}
    for q in _commas(m[1]):
        inner = _commas(strip(q)) if strip(q) != q else [q]
        if all(SIGN.search(z) for z in inner):
            parts += inner
        elif len(inner) == 3 and plain.read(inner[0]).is_Symbol:
            ranges[plain.read(inner[0])] = (plain.read(inner[1]), plain.read(inner[2]))
        else:
            raise Bad('please type inequalities, and the range to show in square brackets, as in  plot(x+y<4, y>x^2, [x,-3,3], [y,0,9])')
    cs, _ = _conditions(words)
    return make(parts, None, {c.lhs: c.rhs for c in cs if isinstance(c, sp.Eq) and c.lhs.is_Symbol}, ranges, t)


def make(parts, xs, given=None, ranges=None, text=''):
    shown = []
    for q in parts:
        s = SIGN.split(q.strip())
        if len(s) < 3 or '=' in ''.join(s[::2]) or '!' in q or not all(z.strip() for z in s[::2]):
            raise Bad('each part must be an inequality with <, >, <= or >=, as in  x+y<4')
        E = [plain.read(z).subs(given or {}) for z in s[::2]]
        shown.append([(E[i], SAME.get(op, op), E[i + 1]) for i, op in enumerate(s[1::2])])
    if sum(map(len, shown)) > 10:
        raise Bad('up to ten inequalities, please')
    names = set().union(*[(a.free_symbols | b.free_symbols) for part in shown for a, _, b in part], ranges or {})
    if xs is None:
        x, y = sp.symbols('x y')
        xs = [x, y] if names <= {x, y} else sorted(names, key=str)
    if len(xs) != 2 or not names <= set(xs) or not names:
        raise Bad('a shaded region needs two unknowns and numbers for all other letters, as in  plot(x^2+y^2<a^2) for a=2')
    S = {v: sp.Symbol(v.name, real=True) for v in xs}
    shown = [[(a.xreplace(S), op, b.xreplace(S)) for a, op, b in part] for part in shown]
    R = {}
    for v, (a, b) in (ranges or {}).items():
        try:
            R[S[v]] = (float(a.subs(given or {})), float(b.subs(given or {})))
        except TypeError:
            raise Bad('the range must be two numbers')
        if not all(map(math.isfinite, R[S[v]])) or R[S[v]][0] >= R[S[v]][1]:
            raise Bad('the range must go from a smaller number to a larger one')
    return Problem('shaded', text, dict(shown=shown, xs=[S[v] for v in xs], x=S[xs[0]], ranges=R), [], [], [])


def written(part):
    L = lambda e: sp.latex(e, ln_notation=True, inv_trig_style='full')
    return L(part[0][0]) + ''.join(' %s %s' % (TEX[op], L(b)) for _, op, b in part)


def show(p):
    return r',\quad '.join(written(q) for q in p.data['shown'])


def conditions(shown):
    return [(b - a) * OPS[op] for part in shown for a, op, b in part]


# --- the picture

class Signs:
    """The inequalities as fast functions of two numbers: a real value, or None where a side has none."""

    def __init__(self, conds, xs):
        self.R = areas.Region(sp.Integer(1), conds, xs)
        self.xs, self.F = xs, []
        for g in conds:
            try:
                f = sp.lambdify(xs, g, 'math')
                f(.31, .47)
            except (ValueError, ZeroDivisionError, OverflowError):
                pass
            except Exception:
                f = None
            self.F.append((f, g))

    def at(self, i, x, y):
        f, g = self.F[i]
        if f is None:
            return self.R.val(g, {self.xs[0]: mp.mpf(x), self.xs[1]: mp.mpf(y)})
        try:
            z = f(x, y)
            return z if isinstance(z, (int, float)) and math.isfinite(z) else None
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return None

    def inside(self, x, y):
        for i in range(len(self.F)):
            z = self.at(i, x, y)
            if z is None or z <= 0:
                return False
        return True


def stretches(S, x, lo, hi, hints=()):
    """The stretches of y, for this x, that belong to the region."""
    Y = sorted([lo + (hi - lo) * (k + .5) / ROWS for k in range(ROWS)] + [lo, hi] + [h for h in hints if lo < h < hi])
    T = [S.inside(x, y) for y in Y]
    out, start = [], lo if T[0] else None
    for a, b, p, q in zip(Y, Y[1:], T, T[1:]):
        if p == q:
            continue
        for _ in range(34):
            c = (a + b) / 2
            a, b = (c, b) if S.inside(x, c) == p else (a, c)
        if q:
            start = (a + b) / 2
        else:
            out.append((start, (a + b) / 2))
    if T[-1]:
        out.append((start, hi))
    return out


def shade(S, X, Y):
    """Outlines of the shaded area, and the stretches column by column."""
    (x0, x1), (y0, y1) = X, Y
    h = (x1 - x0) / COLS
    cols, hints = [], ()
    for i in range(COLS + 1):
        x = x0 + i * h
        cols.append((x, stretches(S, x, y0, y1, hints)))
        hints = [(a + b) / 2 for a, b in cols[-1][1]]
    out, open_ = [], []
    for x, R in cols + [(x1 + h, [])]:
        if len(R) == len(open_) and all(a < d and c < b for (a, b), o in zip(R, open_) for _, c, d in o[-1:]):
            for r, o in zip(R, open_):
                o.append((x, *r))
            continue
        for o in open_:
            out.append([(max(o[0][0] - h / 2, x0), *o[0][1:])] + o + [(min(o[-1][0] + h / 2, x1), *o[-1][1:])])
        open_ = [[(x, *r)] for r in R]
    R5 = lambda v: float('%.6g' % v)
    return [[[R5(x), R5(b)] for x, _, b in o] + [[R5(x), R5(a)] for x, a, _ in o[::-1]] for o in out], cols


def follow(F, X, Y, n=GRID):
    """The lines F = 0 in the window, as long runs of points."""
    (x0, x1), (y0, y1) = X, Y
    hx, hy = (x1 - x0) / n, (y1 - y0) / n
    ox, oy = x0 - .00137 * hx, y0 - .00173 * hy                   # off the round numbers
    m = n + 1
    V = [[F(ox + i * hx, oy + j * hy) for j in range(m + 1)] for i in range(m + 1)]

    def cross(i, j, k, l):
        a, b = V[i][j], V[k][l]
        if a is None or b is None or (a > 0) == (b > 0):
            return None
        p, q = (ox + i * hx, oy + j * hy), (ox + k * hx, oy + l * hy)
        s, t = 0., 1.
        for _ in range(26):
            c = (s + t) / 2
            z = F(p[0] + c * (q[0] - p[0]), p[1] + c * (q[1] - p[1]))
            if z is None:
                return None
            s, t = (c, t) if (z > 0) == (a > 0) else (s, c)
        z = F(p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1]))
        if abs(z) > max(abs(a), abs(b)) * 1.01 + 1e-12:              # a pole, not a zero
            return None
        return (p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1]))
    P, links = {}, {}

    def edge(*e):
        if e not in P:
            P[e] = cross(*e)
        return e if P[e] else None
    for i in range(m):
        for j in range(m):
            c = [V[i][j], V[i + 1][j], V[i + 1][j + 1], V[i][j + 1]]
            signs = [None if z is None else z > 0 for z in c]
            if len(set(signs)) == 1:
                continue
            E = [edge(i, j, i + 1, j), edge(i + 1, j, i + 1, j + 1), edge(i, j + 1, i + 1, j + 1), edge(i, j, i, j + 1)]
            G = [e for e in E if e]
            if len(G) == 4:
                z = F(ox + (i + .5) * hx, oy + (j + .5) * hy)
                pairs = [(E[0], E[1]), (E[2], E[3])] if z is not None and (z > 0) == signs[0] else [(E[0], E[3]), (E[1], E[2])]
            else:
                pairs = [tuple(G)] if len(G) == 2 else []
            for a, b in pairs:
                links.setdefault(a, []).append(b)
                links.setdefault(b, []).append(a)
    runs, seen = [], set()
    for a in sorted(links, key=lambda e: len(links[e])):           # from the ends first, closed curves last
        if a in seen:
            continue
        run = [a]
        seen.add(a)
        while True:
            nxt = next((b for b in links[run[-1]] if b not in seen), None)
            if nxt is None:
                if len(run) > 2 and a in links[run[-1]]:
                    run.append(a)
                break
            seen.add(nxt)
            run.append(nxt)
        if len(run) > 1:
            runs.append([[float('%.6g' % z) for z in P[e]] for e in run])
    return runs


def window(p, parts, corners):
    """What to show: the region if it is bounded, otherwise the part around its corners."""
    got = p.data['ranges']
    x, y = p.data['xs']
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    far = parts is None or any(sp.oo in (b, -a) for _, M in parts for _, a, b in M)
    if parts:
        Q = areas.Region(sp.Integer(1), [], [x, y])
        for _, ((_, a, b), (_, c, d)) in parts:
            u, v = (Q.val(z, {}) if abs(z) != sp.oo else None for z in (a, b))
            xs += [z for z in (u, v) if z is not None]
            if u is not None and v is not None:
                for k in range(61):
                    t = {x: mp.mpf(u + (v - u) * (k + .01) / 60.02)}
                    ys += [z for q in (c, d) if abs(q) != sp.oo for z in [Q.val(q, t)] if z is not None and abs(z) < 1e3]
    out = []
    for v, Z in ((x, xs), (y, ys)):
        Z = [z for z in Z if abs(z) < 1e4]
        lo, hi = (min(Z), max(Z)) if Z else (0, 0)
        pad = max(.12 * (hi - lo), 1e-9)
        if far or hi - lo < 1e-9:
            pad = max(.6 * (hi - lo), 3)
        out.append(got.get(v, (lo - pad, hi + pad)))
    if not got:                                                    # the same unit on both axes, so that circles look round
        u = [(b - a) / n for (a, b), n in zip(out, (644, 352))]
        if max(u) < 5 * min(u):
            out = [((a + b) / 2 - max(u) * n / 2, (a + b) / 2 + max(u) * n / 2) for (a, b), n in zip(out, (644, 352))]
    return out


def corners(R, parts):
    """Points where the region has a corner: ends of its limits where two boundaries meet."""
    out = {}
    x, y = R.xs
    G = R.bounds()
    for _, ((_, a, b), (_, c, d)) in parts or []:
        for e in (a, b):
            if abs(e) == sp.oo:
                continue
            for f in (c, d):
                if abs(f) == sp.oo:
                    continue
                at = {x: mp.mpf(R.val(e, {}))}
                z = R.val(f, {x: at[x]})
                if z is None:
                    continue
                at[y] = mp.mpf(z)
                # a smooth end (the side of a circle) and a cut at x = 0 are no corners: two boundaries must be zero here
                if sum(1 for g in G if abs(R.val(g, at) or 0) < 1e-9 * (1 + abs(float(at[x])) + abs(float(at[y]))) and R.val(g, at) is not None) < 2:
                    continue
                key = (round(float(at[x]), 8) + 0., round(float(at[y]), 8) + 0.)
                if key not in out:
                    try:
                        with limit(2):
                            s = sp.nsimplify(0) + sp.simplify(f.subs(x, e))
                    except (TimeUp, Exception):
                        s = f.subs(x, e)
                    out[key] = (e, s)
    return sorted(out.items())


def draw(shown, xs, ranges=None, seconds=12):
    p = Problem('shaded', '', dict(shown=shown, xs=xs, x=xs[0], ranges=ranges or {}), [], [], [])
    return study(p, seconds)['plot']


def study(p, seconds=18):
    """Everything the page shows: the picture, the limits, the corners, the area."""
    d = p.data
    conds, xs = conditions(d['shown']), d['xs']
    R = areas.Region(sp.Integer(1), conds, xs, None, True)
    parts = None
    try:
        with limit(seconds / 3):
            parts = R.describe(xs, 12)
    except (areas.NoLimits, TimeUp) + FAIL:
        pass
    C = []
    try:
        with limit(seconds / 4):
            C = corners(R, parts)
    except (TimeUp,) + FAIL:
        pass
    X, Y = window(p, parts, [c for c, _ in C])
    S = Signs(conds, xs)
    with limit(seconds):
        outlines, cols = shade(S, X, Y)
        lines, k = [], 0
        for part in d['shown']:
            runs, solid = [], []
            for a, op, b in part:
                (solid if '=' in op else runs).extend(follow(lambda u, v, k=k: S.at(k, u, v), X, Y))
                k += 1
            lines.append(dict(label=written(part), plain=sp.sstr(part[0][0]) + ''.join(' %s %s' % (op, sp.sstr(b)) for _, op, b in part), runs=runs, solid=solid, strict=all('=' not in op for _, op, _ in part)))
    eps = 1e-6 * (Y[1] - Y[0])
    end = lambda v, w: None if abs(v - w) < eps else float('%.6g' % v)
    ranges = [[float('%.6g' % x), [[end(a, Y[0]), end(b, Y[1])] for a, b in r]] for x, r in cols]
    plot = dict(kind='region', x=list(X), y=list(Y), var=sp.latex(xs[0]), up=sp.latex(xs[1]), shade=outlines, series=lines, cols=ranges,
                corners=[list(c) for c, _ in C])
    return dict(plot=plot, parts=parts, corners=C)


def area(p, parts):
    """The area as text, '' when it is not known."""
    if not parts:
        return ''
    R = areas.Region(sp.Integer(1), conditions(p.data['shown']), p.data['xs'], None, True)
    for h in (lambda: parts, lambda: R.describe(None, 60, True), lambda: R.describe(p.data['xs'][::-1], 60, True)):
        try:
            with limit(5):
                y = e = mp.mpf(0)
                for f, M in h():
                    r = nested.first(f, M, {})
                    y, e = y + r[0], e + r[1]
                if e < 1e-8 * abs(y):
                    return mp.nstr(y, 8)
        except quad.Diverges:
            return 'infinite'
        except (TimeUp, areas.NoLimits, quad.Unsure, nested.Flat) + FAIL:
            pass
    return ''


def between(v, a, b):
    L = lambda e: sp.latex(sp.N(e, 8) if e.has(sp.Float) else e, ln_notation=True, inv_trig_style='full')
    if abs(a) == sp.oo and abs(b) == sp.oo:
        return r'%s\ \text{any number}' % L(v)
    return '%s > %s' % (L(v), L(a)) if b == sp.oo else '%s < %s' % (L(v), L(b)) if a == -sp.oo else '%s < %s < %s' % (L(a), L(v), L(b))


def result(p):
    base = dict(kind='shaded', read=p.latex(), given=[], assumed=[], whole=[], samples=[], noun='region')
    try:
        got = study(p)
    except TimeUp:
        return dict(base, state='none', reason='the picture took too long')
    except FAIL + (areas.NoLimits,) as e:
        return dict(base, state='none', reason=str(e) or 'the region could not be drawn')
    parts, pic = got['parts'], got['plot']
    out = dict(base, state='region', plot=pic, parts=[], corners=[], area='', words='')
    if parts is not None and not parts or parts is None and not pic['shade']:
        out['words'] = 'No point meets all the inequalities.' if parts is not None else 'No point in the range shown meets all the inequalities.'
        return out
    if parts is None:
        out['words'] = 'The region could not be described by limits that pass the check, so only the picture is shown. It may go on outside the range shown.'
        return out
    out['parts'] = [r',\quad '.join(between(v, a, b) for v, a, b in M) for _, M in parts]
    L = lambda e: sp.latex(sp.N(e, 8) if e.has(sp.Float) else e, ln_notation=True)
    out['corners'] = [r'\left(%s,\ %s\right)' % (L(a), L(b)) for _, (a, b) in got['corners']]
    out['area'] = area(p, parts)
    out['integral'] = 'int(1, [%s], %s)' % (','.join(map(str, p.data['xs'])), ', '.join(s['plain'].replace('**', '^') for s in pic['series']))
    return out


TYPE = register(ProblemType('shaded', read, show, None, []))

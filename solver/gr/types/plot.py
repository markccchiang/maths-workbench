"""Plots:  plot(sin(x), x, -pi, pi),  plot([sin(x), cos(x)], x, 0, 2*pi),  plot(sin(a*x), x, 0, 3) for a=2.

The points are worked out here and drawn on the page as SVG. Sampling is adaptive (more points where the curve
bends), poles and gaps break the line, and the vertical range ignores the far tails so that a pole does not flatten
the rest of the curve. Answers of one variable (derivatives, series, antiderivatives, solutions of differential
equations, inverse Laplace transforms) come with a plot as well.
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
from .integral import FAIL, _commas, _conditions

MAX_SERIES = 4
N = 500


def read(t):
    body, words = split_conditions(t)
    if is_latex(body):
        return None
    m = re.match(r'\s*plot\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m:
        return None
    P = _commas(m[1])
    if not P:
        raise Bad('please type plot(f, x, a, b)')
    first = P[0].strip()
    fs = [plain.read(q) for q in _commas(first[1:-1])] if first[:1] == '[' and first[-1:] == ']' else [plain.read(first)]
    if not 1 <= len(fs) <= MAX_SERIES:
        raise Bad('from one to %d functions, please' % MAX_SERIES)
    cs, whole = _conditions(words)
    given = {c.lhs: c.rhs for c in cs if isinstance(c, sp.Eq) and c.lhs.is_Symbol}
    fs = [f.subs(given) for f in fs]
    if len(P) > 1:
        x = plain.read(P[1])
    else:
        S = sorted(set().union(*(f.free_symbols for f in fs)), key=str)
        x = S[0] if len(S) == 1 else sp.Symbol('x')
    if not x.is_Symbol:
        raise Bad('the variable must be a letter')
    if len(P) == 4:
        a, b = plain.read(P[2]).subs(given), plain.read(P[3]).subs(given)
    elif len(P) == 2:
        a, b = sp.Integer(-5), sp.Integer(5)
    else:
        raise Bad('please type plot(f, x, a, b), or plot(f, x) for x from -5 to 5')
    other = sorted(set().union(*(f.free_symbols for f in fs)) - {x}, key=str)
    if other:
        raise Bad('the plot needs a number for %s; add it after for, as in  for %s=2' % (other[0], other[0]))
    try:
        A, B = float(a), float(b)
    except TypeError:
        raise Bad('the range must be two numbers')
    if not (math.isfinite(A) and math.isfinite(B)) or A >= B:
        raise Bad('the range must go from a smaller number to a larger one')
    X = sp.Symbol(x.name, real=True)
    return Problem('plot', t, dict(fs=[f.xreplace({x: X}) for f in fs], x=X, a=a, b=b), [], [], [])


def show(p):
    d = p.data
    fs = r',\ '.join(sp.latex(f, ln_notation=True) for f in d['fs'])
    return r'%s\quad\text{for}\ %s \le %s \le %s' % (fs, sp.latex(d['a']), sp.latex(d['x']), sp.latex(d['b']))


def values_of(f, x, xs):
    F = build(f)
    out = []
    for t in xs:
        try:
            y = F({x: mp.mpf(t)})
            y = complex(y)
            out.append(y.real if abs(y.imag) <= 1e-9 * max(1, abs(y.real)) and math.isfinite(y.real) else None)
        except (OverflowError, ValueError) + FAIL:
            out.append(None)
    return out


def curve(f, x, a, b, n=N):
    """Points (x, y or None) with extra points where the curve bends sharply."""
    xs = [a + (b - a) * i / n for i in range(n + 1)]
    ys = values_of(f, x, xs)
    for _ in range(2):
        add = []
        for i in range(1, len(xs) - 1):
            y0, y1, y2 = ys[i - 1], ys[i], ys[i + 1]
            if None in (y0, y1, y2):
                if (y0 is None) != (y2 is None) or y1 is None:
                    add += [(xs[i - 1] + xs[i]) / 2, (xs[i] + xs[i + 1]) / 2]
                continue
            bend = abs(y2 - 2 * y1 + y0)
            if bend > 0.02 * (abs(y2 - y0) + abs(y1) + 1e-9) and bend > 1e-9:
                add += [(xs[i - 1] + xs[i]) / 2, (xs[i] + xs[i + 1]) / 2]
        add = sorted(set(add))[:1200]
        if not add:
            break
        ya = values_of(f, x, add)
        P = sorted(set(zip(xs, ys)) | set(zip(add, ya)), key=lambda q: q[0])
        xs, ys = [q[0] for q in P], [q[1] for q in P]
    return xs, ys


def window(series):
    """The vertical range: the middle 90% of the values, padded, so that poles do not flatten the curve."""
    Y = sorted(y for _, ys in series for y in ys if y is not None)
    if not Y:
        return -1.0, 1.0
    lo, hi = Y[int(0.05 * (len(Y) - 1))], Y[int(0.95 * (len(Y) - 1))]
    full_lo, full_hi = Y[0], Y[-1]
    if full_hi - full_lo <= 3 * max(hi - lo, 1e-12):
        lo, hi = full_lo, full_hi                # no tail worth cutting
    if hi - lo < 1e-12:
        lo, hi = lo - 1, hi + 1
    pad = 0.08 * (hi - lo)
    return lo - pad, hi + pad


def pieces(xs, ys, lo, hi):
    """Runs of points to draw as one line; a jump through the window's edge (a pole) breaks the line."""
    out, run = [], []
    span = hi - lo
    for i, (t, y) in enumerate(zip(xs, ys)):
        if y is None:
            if len(run) > 1:
                out.append(run)
            run = []
            continue
        if run:
            y0 = run[-1][1]
            if abs(y - y0) > 1.5 * span and (y - (lo + hi) / 2) * (y0 - (lo + hi) / 2) < 0:
                if len(run) > 1:
                    out.append(run)
                run = []
        c = max(lo - 2 * span, min(hi + 2 * span, y))
        run.append([round(t, 10), float('%.8g' % c)])
    if len(run) > 1:
        out.append(run)
    return out


def draw(fs, x, a, b, labels=None, seconds=10):
    """The data the page needs to draw the functions."""
    A, B = float(a), float(b)
    series = []
    try:
        with limit(seconds), mp.workdps(15):
            for f in fs:
                series.append(curve(f, x, A, B))
    except TimeUp:
        if not series:
            return None
    lo, hi = window(series)
    out = []
    for i, ((xs, ys), f) in enumerate(zip(series, fs)):
        label = (labels or [None] * len(fs))[i] or sp.latex(f, ln_notation=True)
        m = re.fullmatch(r'\\text\{(.*)\}', label)
        name = m[1] if m else str(f) if len(str(f)) <= 28 else 'line %d' % (i + 1)
        out.append(dict(label=label, plain=name, runs=pieces(xs, ys, lo, hi)))
    table_x = [A + (B - A) * k / 10 for k in range(11)]
    cols = [values_of(f, x, table_x) for f in fs]
    table = [[float('%.6g' % t)] + [None if c[k] is None else float('%.6g' % c[k]) for c in cols] for k, t in enumerate(table_x)]
    return dict(x=[A, B], y=[lo, hi], var=sp.latex(x), series=out, table=table)


def result(p):
    d = p.data
    data = draw(d['fs'], d['x'], d['a'], d['b'])
    if data is None or not any(s['runs'] for s in data['series']):
        return dict(state='none', kind='plot', read=p.latex(), given=[], assumed=[], whole=[], reason='no point of the range could be worked out',
                    samples=[], noun='plot')
    return dict(state='plot', kind='plot', read=p.latex(), given=[], assumed=[], whole=[], plot=data)


def attach(p, a):
    """A plot to go with a solved problem, when the answer is a function of one variable and nothing else."""
    d = p.data
    try:
        if p.letters:
            return None
        v = a.value
        if p.type == 'region' and len(d['xs']) == 2:
            from .shaded import draw as region
            pic = region(d['shown'], d['xs'], seconds=10)
            return pic if pic['shade'] else None
        if p.type == 'domains':
            from .domains import picture
            return picture(p)
        if p.type in ('extrema', 'vector') and not d.get('coords'):
            from .maps import extremes, vectors
            return (extremes if p.type == 'extrema' else vectors)(p, a)
        if p.type == 'fourierseries':
            from .fourierseries import sums
            return draw([d['f'], *sums(p, v)], d['x'], float(d['a']), float(d['b']), [r'\text{function}', r'\text{sum to } %s = 3' % d['n'], r'\text{sum to } %s = 10' % d['n']])
        if p.type == 'taylor':
            x, c = d['x'], float(d['a'])
            return draw([d['f'], v], x, c - 2, c + 2, [r'\text{function}', r'\text{series}'])
        if p.type == 'derivative':
            return draw([d['f'], v], d['x'], -5, 5, [r'\text{function}', r'\text{derivative}'])
        if p.type == 'indefinite':
            return draw([d['f'], v], d['x'], -5, 5, [r'\text{integrand}', r'\text{antiderivative}'])
        if p.type == 'ilaplace':
            return draw([v], d['t'], 0, 10, [sp.latex(v)])
        if p.type == 'odes':
            from .ode import constants
            if constants(v) or len(v) > MAX_SERIES:
                return None
            c = float(d['ics'][0][2]) if d['ics'] else 0.0
            lo, hi = d.get('span') or (None, None)
            if hi is not None and hi > (c if lo is None else lo):
                return draw(list(v), d['x'], c if lo is None else lo, hi, [r'%s\left(%s\right)' % (f, sp.latex(d['x'])) for f in d['fs']])
            far = 6
            size = lambda t: max(abs(complex(sp.N(z.subs(d['x'], t)))) for z in v)
            while far > 1 and not size(c + far) < 60 * (1 + size(c + sp.Rational(1, 10))):     # growing fast: show the start
                far -= 1
            return draw(list(v), d['x'], c, c + far, [r'%s\left(%s\right)' % (f, sp.latex(d['x'])) for f in d['fs']])
        if p.type == 'ode':
            from .ode import branches, of_branches
            B = branches(v)
            if of_branches(B) or len(B) > MAX_SERIES:
                return None
            c = float(d['ics'][0][1]) if d['ics'] else 0.0
            lo, hi = d.get('span') or (None, None)
            lo, hi = c - 1 if lo is None else lo, c + 5 if hi is None else hi
            return draw(B, d['x'], *((lo, hi) if lo < hi else (c - 1, c + 5)), [sp.latex(b) for b in B] if len(B) > 1 else [r'%s\left(%s\right)' % (d['f'], sp.latex(d['x']))])
    except (TypeError, ValueError) + FAIL:
        return None
    return None


TYPE = register(ProblemType('plot', read, show, None, []))

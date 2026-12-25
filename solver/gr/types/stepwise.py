"""Euler's method and the Runge-Kutta method of order 4, step by step, as they are taught:

    euler(y' = x - y, y(x), y(0)=1, 1/10, 10)                                        10 steps of length 1/10
    rk4([x' = y, y' = -x], [x(t), y(t)], x(0)=1, y(0)=0, h=1/5, n=5)

The table is the method's own result, not the solution. It is calculated twice, with ordinary numbers and with 30 digits, and each slope is put
back into the equation. Beside it stands the accurate solution from gr/numsolve.py, so that the error of the method can be seen.
"""
import math
import re
import time

import mpmath as mp
import sympy as sp

from .. import numsolve, plain
from ..clock import TimeUp, limit
from ..fns import to_sympy
from ..latex import Bad
from ..numeric import build
from ..problem import Problem, ProblemType, register
from ..reader import is_latex, split_conditions
from . import ode, odes
from .integral import FAIL, _commas

NAMES = {'euler': 'Euler’s method', 'rk4': 'the Runge–Kutta method of order 4'}
USE = "please type %s(y' = x - y, y(x), y(0)=1, 1/10, 10): the equation, the function, its starting value, the length of a step and the number of steps"
MOST, ROWS = 2000, 40


def read(t):
    body, words = split_conditions(t)
    m = re.match(r'\s*(euler|rk4|rungekutta)\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m or is_latex(body) or "'" not in body:           # euler is also a number
        return None
    how = 'euler' if m[1].lower() == 'euler' else 'rk4'
    P, given = [], {}
    for q in (z.strip() for z in _commas(m[2])):
        g = re.fullmatch(r'([hn])\s*=\s*(.+)', q)
        if g:
            given[g[1]] = g[2]
        elif q:
            P.append(q)
    for k in 'nh':
        if k not in given:
            if len(P) < 2 or re.search(r"[='\[]", P[-1]):
                raise Bad(USE % how)
            given[k] = P.pop()
    h, n = (plain.read(given[k]) for k in 'hn')
    if not (h.is_number and h.is_real and h != 0) or h.has(sp.oo, sp.zoo, sp.nan):
        raise Bad('the length of a step must be a number other than 0')
    if not n.is_Integer or not 1 <= n <= MOST:
        raise Bad('the number of steps must be a whole number from 1 to %d' % MOST)
    if P[0][:1] not in '[{' and (len(P) < 2 or '=' in P[1]):  # y(x) was left out
        f = re.search(r"([A-Za-z])\s*'", P[0])[1]
        letters = set(re.findall(r'(?<![A-Za-z])([A-Za-z])(?![A-Za-z])', P[0]))
        P.insert(1, '%s(%s)' % (f, 't' if f == 'x' or 't' in letters and 'x' not in letters else 'x'))
    text = 'dsolve(%s)%s' % (', '.join(P), ' for ' + words if words else '')
    p = odes.read(text) or ode.read(text)
    if p is None:
        raise Bad(USE % how)
    if p.data.get('span'):
        raise Bad('the range follows from the length and the number of the steps')
    try:
        system(p)
    except numsolve.Cannot as e:
        raise Bad(str(e))
    return Problem('stepwise', t, dict(inner=p, how=how, h=h, n=int(n), x=p.data['x']), p.letters, p.conditions, p.assumed)


def show(p):
    d = p.data
    return r'%s\quad\text{in %d step%s of length }%s' % (d['inner'].latex(), d['n'], '' if d['n'] == 1 else 's', sp.latex(d['h']))


def system(p):
    """The equations as y' = f(x, y) for a list y: names, letters and slopes as expressions, the start."""
    d = p.data
    fs, at, _, t0, _ = numsolve.first_order(p)
    single = p.type == 'ode'
    eqs, Y = ([d['eq']], [d['Y']]) if single else (d['eqs'], d['Y'])
    swap = {c.lhs: c.rhs for c in p.conditions if isinstance(c, sp.Eq)}
    tops = [Z[-1] for Z in Y]
    S = sp.solve([to_sympy(e).subs(swap) for e in eqs], tops, dict=True)[0]
    low = [(i, k) for i, Z in enumerate(Y) for k in range(len(Z) - 1)]
    ics = {(0, k) if single else (i, k): v for i, k, v in ([(0, k, v) for k, _, v in d['ics']] if single else [(i, k, v) for i, k, _, v in d['ics']])}
    place = next(a for a in [(q[1] if single else q[2]) for q in d['ics']])
    return dict(fs=fs, at=at, x=d['x'], y=[Y[i][k] for i, k in low], names=[fs[i] + "'" * k for i, k in low], slopes=[Y[i][k + 1] if k + 2 < len(Y[i]) else S[Y[i][-1]] for i, k in low],
                x0=to_sympy(place).subs(swap), y0=[to_sympy(ics[q]).subs(swap) for q in low], eqs=[to_sympy(e).subs(swap) for e in eqs], tops=tops, S=S)


# --- the methods, for any kind of numbers

def step(f, x, y, h, how):
    """(the slopes used, the next y)"""
    add = lambda y, k, s: [a + s * b for a, b in zip(y, k)]
    k1 = f(x, y)
    if how == 'euler':
        return [k1], add(y, k1, h)
    k2 = f(x + h / 2, add(y, k1, h / 2))
    k3 = f(x + h / 2, add(y, k2, h / 2))
    k4 = f(x + h, add(y, k3, h))
    return [k1, k2, k3, k4], [a + h * (p + 2 * q + 2 * r + s) / 6 for a, p, q, r, s in zip(y, k1, k2, k3, k4)]


def walk(f, x0, y0, h, n, how):
    """[(x, y, slopes)], the last one without slopes; it ends early where a slope has no value."""
    out, y = [], y0
    for i in range(n):
        x = x0 + i * h
        try:
            K, new = step(f, x, y, h, how)
            if not all(mp.isfinite(v) and abs(v) < 1e100 for v in new):
                break
        except (ValueError, ZeroDivisionError, OverflowError) + FAIL:
            break
        out.append((x, y, K))
        y = new
    return out + [(x0 + len(out) * h, y, None)]


def precise(s):
    """The slopes as a function of numbers with many digits."""
    F = [build(e) for e in s['slopes']]
    args = [s['x']] + s['y']

    def f(x, y):
        v = [mp.mpmathify(g(dict(zip(args, [x] + list(y))))) for g in F]
        if any(abs(mp.im(z)) > mp.mpf(10)**-20 * (1 + abs(z)) for z in v):
            raise ValueError('not real')
        return [mp.re(z) for z in v]
    return f


def accurate(f, x0, y0, h, n):
    """The solution at every step, as far as two other methods agree."""
    V, _ = numsolve.follow(f, x0, y0, x0 + n * h, n)
    good, y = [y0], y0
    size = [max(abs(v[i]) for v in V) or 1 for i in range(len(y0))]
    for i in range(1, len(V)):
        try:
            y = numsolve.extrapolated(f, x0 + (i - 1) * h, y, x0 + i * h)
        except (numsolve.Stop, RecursionError):
            break
        if max(abs(a - b) / s for a, b, s in zip(y, V[i], size)) > numsolve.AGREE:
            break
        good.append(V[i])
    return good


def calculate(p):
    """Everything the page shows, as plain numbers."""
    d = p.data
    s, how = system(d['inner']), d['how']
    f = numsolve.first_order(d['inner'])[2]
    x0, y0, h, n = float(s['x0']), [float(v) for v in s['y0']], float(d['h']), d['n']
    with limit(12):
        W = walk(f, x0, y0, h, n, how)
        with mp.workdps(30):
            big = lambda e: mp.mpmathify(sp.N(e, 35))
            G = precise(s)
            Z = walk(G, big(s['x0']), [big(v) for v in s['y0']], big(d['h']), n, how)
            same = len(Z) == len(W) and all(abs(a - b) <= 1e-7 * max(1e-3, abs(b)) for (_, u, _), (_, v, _) in zip(W, Z) for a, b in zip(u, v))
            # each slope at the start of a step, put back into the equations
            E, args = [build(e) for e in s['eqs']], [s['x']] + s['y']
            for x, y, K in Z[:-1][:60]:
                top = dict(zip(s['tops'], (K[0][j] for j, e in enumerate(s['slopes']) if any(e == s['S'][t] for t in s['tops']))))
                at = {**dict(zip(args, [x] + list(y))), **top}
                same = same and all(abs(g(at)) < 1e-15 * (1 + max(map(abs, at.values())))**2 for g in E)
    A = []
    try:
        with limit(6):
            A = accurate(f, x0, y0, h, len(W) - 1)
    except (TimeUp, ValueError, ZeroDivisionError, OverflowError):
        pass
    halves = []
    if len(W) == n + 1 == len(A):
        try:
            with limit(6):
                for j in range(4):
                    V = walk(f, x0, y0, h / 2**j, n * 2**j, how)
                    if len(V) != n * 2**j + 1:
                        break
                    err = max(abs(V[-1][1][i] - A[-1][i]) for i in s['at'])
                    if err < 1e-11 * (1 + max(map(abs, A[-1]))):     # nothing but rounding is left
                        break
                    halves.append((h / 2**j, [V[-1][1][i] for i in s['at']], err))
        except TimeUp:
            pass
    return dict(s=s, W=W, A=A, halves=halves, same=same, h=h)


# --- what the page shows

def num(v, digits=7):
    """A number in LaTeX."""
    t = '%.*g' % (digits, v)
    if 1e-4 <= abs(v) < 1e7 and 'e' in t:
        t = '%.0f' % float(t)
    m = re.fullmatch(r'(-?[\d.]+)e([-+]\d+)', t)
    return r'%s \cdot 10^{%d}' % (m[1], int(m[2])) if m else t


def vec(v, digits=7):
    return num(v[0], digits) if len(v) == 1 else r'\left(%s\right)' % r',\ '.join(num(z, digits) for z in v)


def steps(p, c):
    from ..worked import node
    d, s, W = p.data, c['s'], c['W']
    x, one = sp.latex(s['x']), len(s['y']) == 1
    given = p.data['inner']
    nice = {y: sp.Symbol(n) for y, n in zip(s['y'], s['names'])}
    out = []
    if any("'" in n for n in s['names']):                    # y'' = ... with u = y'
        free = [q for q in 'uvwpqr' if q not in {str(z) for e in s['slopes'] for z in e.free_symbols} | set(s['fs'])]
        new = {n: free.pop(0) for n in s['names'] if "'" in n}
        nice = {y: sp.Symbol(new.get(n, n)) for y, n in zip(s['y'], s['names'])}
        out.append(node('Write it with first derivatives only: with ' + ', '.join('$%s = %s$' % (b, a) for a, b in new.items()) + ' the equations are ' + ', '.join(
            "$%s' = %s$" % (nice[y], sp.latex(e.subs(nice), ln_notation=True)) for y, e in zip(s['y'], s['slopes']))))
    Y = str(nice[s['y'][0]]) if one else 'Y'
    F = r',\ '.join(sp.latex(e.subs(nice), ln_notation=True) for e in s['slopes'])
    what = 'The slope is $f(%s, %s) = %s$' % (x, Y, F) if one else 'With $Y = \\left(%s\\right)$ the slopes are $f(%s, Y) = \\left(%s\\right)$' % (r',\ '.join(str(nice[y]) for y in s['y']), x, F)
    out.append(node(what + ', and each step has the length $h = %s$' % sp.latex(d['h'])))
    if d['how'] == 'euler':
        out.append(node('Euler’s method goes along the tangent at the start of each step: $%s_{n+1} = %s_n + h\\,f(%s_n, %s_n)$' % (Y, Y, x, Y)))
    else:
        out.append(node('The Runge–Kutta method takes four slopes in each step, at its start, twice in its middle and at its end, and goes along their weighted mean', [
            node('$k_1 = f(%s_n, %s_n)$' % (x, Y)), node('$k_2 = f(%s_n + \\frac{h}{2}, %s_n + \\frac{h}{2} k_1)$' % (x, Y)), node('$k_3 = f(%s_n + \\frac{h}{2}, %s_n + \\frac{h}{2} k_2)$' % (x, Y)),
            node('$k_4 = f(%s_n + h, %s_n + h\\,k_3)$' % (x, Y)), node('$%s_{n+1} = %s_n + \\frac{h}{6} (k_1 + 2 k_2 + 2 k_3 + k_4)$' % (Y, Y))]))
    for i in range(min(len(W) - 1, 3 if d['how'] == 'euler' else 2)):
        (a, u, K), (b, v, _) = W[i], W[i + 1]
        if d['how'] == 'euler':
            t = 'the slope is $f(%s, %s) = %s$, so $%s_{%d} = %s + %s \\cdot %s = %s$' % (num(a), vec(u), vec(K[0]), Y, i + 1, vec(u), num(c['h']), vec(K[0]) if not vec(K[0]).startswith('-') else '(%s)' % vec(K[0]), vec(v))
            out.append(node('Step %d, from $%s = %s$ to $%s$: %s' % (i + 1, x, num(a), num(b), t)))
        else:
            out.append(node('Step %d, from $%s = %s$ to $%s$: $%s_{%d} = %s$' % (i + 1, x, num(a), num(b), Y, i + 1, vec(v)), [node('$k_%d = %s$' % (j + 1, vec(k))) for j, k in enumerate(K)]))
    if len(W) - 1 > (3 if d['how'] == 'euler' else 2):
        out.append(node('And so on, up to $%s_{%d} = %s$ at $%s = %s$' % (Y, len(W) - 1, vec(W[-1][1]), x, num(W[-1][0]))))
    return out


def picture(p, c):
    from .plot import pieces, window
    s, W, A = c['s'], c['W'], c['A']
    x, show = sp.latex(s['x']), s['at'][:2]
    word = {'euler': 'Euler', 'rk4': 'Runge–Kutta'}[p.data['how']]
    lines, names = [], []
    m = max(1, math.ceil(300 / (len(W) - 1)))
    if len(A) > 1:
        x0, h = W[0][0], c['h'] * (len(A) - 1) / 400
        V, _ = numsolve.follow(numsolve.first_order(p.data['inner'])[2], x0, W[0][1], x0 + 400 * h, 400)
        for i in show:
            lines.append(([x0 + h * j for j in range(len(V))], [v[i] for v in V]))
            names.append((s['names'][i], 'accurate'))
    for i in show:
        X = [a[0] + (b[0] - a[0]) * j / m for a, b in zip(W, W[1:]) for j in range(m)] + [W[-1][0]]
        Z = [a[1][i] + (b[1][i] - a[1][i]) * j / m for a, b in zip(W, W[1:]) for j in range(m)] + [W[-1][1][i]]
        lines.append((X, Z))
        names.append((s['names'][i], word))
    lines = [(X, Z) if X[0] < X[-1] else (X[::-1], Z[::-1]) for X, Z in lines]
    lo, hi = window(lines)
    ends = [min(X[0] for X, _ in lines), max(X[-1] for X, _ in lines)]
    at = [W[round(k * (len(W) - 1) / 10)] for k in range(11)] if len(W) > 11 else W
    place = {q[0]: j for j, q in enumerate(W)}
    table = [[float('%.6g' % q[0])] + ([float('%.6g' % A[place[q[0]]][i]) if place[q[0]] < len(A) else None for i in show] if len(A) > 1 else []) + [float('%.6g' % q[1][i]) for i in show] for q in at]
    return dict(x=ends, y=[lo, hi], var=x, series=[dict(label=r'%s\ \text{%s}' % (n, w), plain='%s %s' % (n, w.lower() if w == 'accurate' else w), runs=pieces(X, Z, lo, hi)) for (n, w), (X, Z) in zip(names, lines)], table=table)


def result(p):
    t0 = time.time()
    d = p.data
    base = dict(kind='stepwise', read=p.latex(), given=[], assumed=[], whole=[], samples=[], noun='table')
    try:
        c = calculate(p)
    except TimeUp:
        return dict(base, state='none', reason='the calculation took too long')
    except numsolve.Cannot as e:
        return dict(base, state='none', reason=str(e))
    s, W, A = c['s'], c['W'], c['A']
    if len(W) == 1:
        return dict(base, state='none', reason='the slope has no value at the starting point')
    if not c['same']:
        return dict(base, state='none', reason='two calculations gave different numbers: small errors grow too fast')
    at, x, last = s['at'], sp.latex(s['x']), W[-1]
    r = lambda v, k=8: float('%.*g' % (k, v))
    end = num(last[0], 8)
    out = dict(base, state='solved', level='yes', conditions=[], steps=[], entries=[], found='Calculated', engine=NAMES[d['how']], seconds=0, tried=[], how='The first steps in full. The table has them all.')
    vals = [last[1][i] for i in at]
    out['statement'] = r',\quad '.join(r'%s\left(%s\right) \approx %s' % (s['fs'][j], end, num(v)) for j, v in enumerate(vals))
    out['answer'] = r',\ '.join(num(v, 10) for v in vals)
    out['plain'] = '%.10g' % vals[0] if len(vals) == 1 else '(%s)' % ', '.join('%.10g' % v for v in vals)
    out['more'] = []
    if len(W) <= d['n']:
        out['more'].append('It had to stop after step %d: from there the numbers have no value or grow beyond all bounds.' % (len(W) - 1))
    if len(A) == len(W):
        out['more'].append('The accurate value%s there %s $%s$, so the error is $%s$.' % ('s' if len(at) > 1 else '', 'are' if len(at) > 1 else 'is', r',\ '.join(num(A[-1][i]) for i in at),
                                                                                      num(max(abs(last[1][i] - A[-1][i]) for i in at), 2)))
    elif len(A) > 1:
        out['more'].append('Accurate values are shown up to $%s = %s$ only: further on the solution could not be followed, and the numbers say nothing about it.' % (x, num(W[len(A) - 1][0])))
    stiff = len(A) == len(W) and max(abs(last[1][i]) for i in at) > 100 * (1 + max(abs(v[i]) for v in A for i in at))
    if stiff:
        out['more'].append('The numbers run away from the solution: the steps are too long for this equation. Try shorter ones.')
    out['worked'] = steps(p, c)
    keep = range(len(W)) if len(W) <= ROWS + 1 else sorted({round(k * (len(W) - 1) / ROWS) for k in range(ROWS + 1)})
    head = ['n', x + '_n'] + ['%s_n' % s['fs'][j] if s['names'][i] == s['fs'][j] else s['names'][i] for j, i in enumerate(at)]
    euler = d['how'] == 'euler' and len(s['y']) == 1
    if euler:
        head.append(r'\text{slope}')
    if len(A) > 1:
        head += [r'%s\left(%s_n\right)\text{, accurate}' % (f, x) for f in s['fs']] + [r'\text{error}']
    rows = []
    for k in keep:
        a, y, K = W[k]
        row = [k, r(a)] + [r(y[i]) for i in at] + ([r(K[0][0]) if K else None] if euler else [])
        if len(A) > 1:
            row += [r(A[k][i]) for i in at] + [r(max((y[i] - A[k][i] for i in at), key=abs), 2)] if k < len(A) else [None] * (len(at) + 1)
        rows.append(row)
    out['tables'] = [dict(title='The steps' if len(keep) == len(W) else 'Some of the %d steps' % (len(W) - 1), head=head, rows=rows)]
    if len(c['halves']) > 1:
        H = c['halves']
        out['tables'].append(dict(title='Shorter steps', head=['h'] + [r'%s\left(%s\right)' % (f, end) for f in s['fs']] + [r'\text{error}', r'\text{times smaller}'],
                                  rows=[[r(h)] + [r(v) for v in V] + [r(e, 3), r(H[i - 1][2] / e, 3) if i else None] for i, (h, V, e) in enumerate(H)],
                                  note='For short steps, half the length makes the error about %s times smaller: the method has order %s.' % (('2', '1') if d['how'] == 'euler' else ('16', '4'))))
    out['plot'] = picture(p, c)
    out['check'] = 'The table was calculated a second time with 30 digits, and the slopes were put back into the equation%s.%s' % (
        's' if len(s['eqs']) > 1 else '', ' The accurate values come from two other methods that agree.' if len(A) > 1 else '')
    out['seconds'] = round(time.time() - t0, 1)
    return out


TYPE = register(ProblemType('stepwise', read, show, None, []))

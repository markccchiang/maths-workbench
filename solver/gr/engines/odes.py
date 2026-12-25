"""SymPy's and Maxima's answers to systems of differential equations (see gr/types/odes.py)."""
import re

import sympy as sp

from .. import maxima
from ..fns import to_sympy
from ..problem import Answer
from ..types.odes import functions


def in_order(sol, ys):
    """The right-hand sides of y = ... in the order of the functions, or None."""
    got = {s.lhs: s.rhs for s in sol if isinstance(s, sp.Eq)}
    if set(got) != set(ys) or any(r.has(*[y.func for y in ys]) for r in got.values()):
        return None
    return sp.Tuple(*[got[y] for y in ys])


def sympy_run(p, seconds=25):
    d = p.data
    x = d['x']
    ys, eqs = functions(p)
    eqs = [to_sympy(e) for e in eqs]
    ics = [((ys[i].diff(x, k) if k else ys[i]).subs(x, a), v) for i, k, a, v in d['ics']]
    try:
        sol = sp.dsolve(eqs, ys, ics=dict(ics) or None)
    except Exception:
        return
    for s in (sol if sol and isinstance(sol[0], (list, tuple)) else [sol]):
        v = in_order(s, ys)
        if v is not None and not v.has(sp.Integral):
            yield Answer(sp.Tuple(*[sp.simplify(z) for z in v]), 'sympy')


def maxima_run(p, seconds=25, probe=None):
    """desolve, by Laplace transforms: linear systems with constant coefficients, starting values at 0 or none."""
    d = p.data
    x = d['x']
    eqs = [to_sympy(e) for e in d['eqs']]
    flat = [y for Ys in d['Y'] for y in Ys]
    J = [sp.diff(e, y) for e in eqs for y in flat]
    if any(j.has(x, *flat) for j in J) or any(a != 0 for _, _, a, _ in d['ics']):
        return
    if d['ics'] and len(d['ics']) != sum(d['n']) or not d['ics'] and max(d['n']) > 1:
        return
    F = {y: sp.Symbol('zzF%d' % i) for i, y in enumerate(y for Ys in d['Y'] for y in Ys)}
    heads = [sp.Symbol('zzG%d' % i) for i in range(len(eqs))]
    S = {x} | set(heads) | set(F.values())
    for e in eqs:
        S |= e.free_symbols - set(flat)
    for _, _, a, v in d['ics']:
        S |= v.free_symbols

    def body(names):
        W = lambda e: maxima.write(e, names)
        t = names[x]
        D = {}
        for h, Ys in zip(heads, d['Y']):
            for k, y in enumerate(Ys):
                D[names[F[y]]] = "'diff(%s(%s),%s,%d)" % (names[h], t, t, k) if k else '%s(%s)' % (names[h], t)
        word = re.compile('|'.join(r'\b%s\b' % re.escape(n) for n in D))
        texts = [word.sub(lambda m: D[m[0]], W(e.xreplace(F))) + '=0' for e in eqs]
        start = ''.join('atvalue(%s,%s=0,%s),' % (D[names[F[d['Y'][i][k]]]], t, W(v)) for i, k, a, v in d['ics'])
        fs = ['%s(%s)' % (names[h], t) for h in heads]
        back = '' if d['ics'] else ',q:subst([%s],q)' % ','.join('%s(0)=%s' % (names[h], names[h]) for h in heads)
        return '(%sq:desolve([%s],[%s])%s,if listp(q) then simplode(map(lambda([r],string(rhs(r))),q),"@@") else false)' % (start, ','.join(texts), ','.join(fs), back)
    try:
        line, names = maxima.ask(S, p.conditions + p.assumed, body, probe or {}, seconds - 1)
    except (maxima.NoAnswer, KeyError):
        return
    line = line.strip().strip('"')
    if not line or line == 'false' or 'diff(' in line or 'ilt(' in line:
        return
    try:
        v = [maxima.parse(z, names) for z in line.split('@@')]
    except Exception:
        return
    yield Answer(sp.Tuple(*v).subs({h: sp.Symbol('C%d' % (i + 1)) for i, h in enumerate(heads)}), 'maxima')

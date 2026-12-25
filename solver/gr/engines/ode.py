"""SymPy's and Maxima's answers to differential equations (see gr/types/ode.py)."""
import re

import sympy as sp

from .. import maxima
from ..fns import to_sympy
from ..problem import Answer
from ..types.ode import function


def explicit(sol, y):
    """Right-hand sides of solutions of the form y = ...; implicit ones are left out."""
    out = []
    for s in (sol if isinstance(sol, list) else [sol]):
        if isinstance(s, sp.Eq) and s.lhs == y and not s.rhs.has(y.func):
            out.append(s.rhs)
    return out


def implicit(sol, y, Y0):
    """Solutions of a first-order equation left as F(x, y) = C, written with the symbol Y0 for y; none with an unworked integral."""
    out = []
    for s in (sol if isinstance(sol, list) else [sol]):
        if isinstance(s, sp.Eq) and not (s.lhs == y and not s.rhs.has(y.func)) and not s.has(sp.Integral, sp.Derivative):
            e = s.xreplace({y: Y0})
            if not e.has(y.func) and Y0 in e.free_symbols:
                out.append(sp.Eq(e.lhs, e.rhs))
    return out


DIRECT = ('1st_exact', 'separable_reduced', 'linear_coefficients', 'Bernoulli', 'almost_linear', '1st_homogeneous_coeff_best')


def sympy_run(p, seconds=25):
    from ..clock import TimeUp, limit
    d = p.data
    y, eq = function(p)
    x = d['x']
    ics = {(y.diff(x, k) if k else y).subs(x, a): v for k, a, v in d['ics']}
    eq = to_sympy(eq)
    tries = []
    if d['n'] == 1:                                     # SymPy's first choice may run for minutes where a direct method is quick
        try:
            with limit(4):
                hints = sp.classify_ode(eq, y)
            tries += [dict(ics=ics or None, hint=h) for h in DIRECT if h in hints]
        except (TimeUp, Exception):
            pass
    tries.append(dict(ics=ics or None))
    if not ics:
        tries.append(dict(hint='best'))
    seen, series, kept = [], False, []
    for kw in tries:
        try:
            with limit(max(4, seconds // 3) if 'hint' in kw and kw['hint'] in DIRECT else seconds):
                sol = sp.dsolve(eq, y, **kw)
        except (NotImplementedError, ValueError, TypeError, AttributeError, IndexError, sp.PolynomialError, TimeUp):
            continue
        except Exception:
            continue
        R = explicit(sol, y)
        if not R and d['n'] == 1:
            kept += [e for e in implicit(sol, y, d['Y'][0]) if e not in kept]
            continue
        if not R:
            continue
        if any(r.has(sp.Order) for r in R):             # a series cut short: which method comes first varies by run
            if not series:
                series = True
                tries += [dict(kw, hint=h) for h in sp.classify_ode(eq, y) if 'power_series' not in h and not h.endswith('_Integral')]
            continue
        v = sp.FiniteSet(*R) if len(R) > 1 else R[0]
        if v not in seen:
            seen.append(v)
            yield Answer(v, 'sympy')
    for e in kept:                                       # implicit answers only after every explicit one
        yield Answer(e, 'sympy')


def maxima_run(p, seconds=25, probe=None):
    d = p.data
    x, n = d['x'], d['n']
    Y = sp.Symbol('zzY')
    C = [sp.Symbol('C1'), sp.Symbol('C2')]
    eq = to_sympy(d['eq'])
    Z = [sp.Symbol('zzD%d' % k) for k in range(n + 1)]
    S = (eq.free_symbols - set(d['Y'])) | {x, Y} | set(C) | set(Z)
    for k, a, v in d['ics']:
        S |= a.free_symbols | v.free_symbols

    def body(names):
        W = lambda e: maxima.write(e, names)
        D = {Yk: ("'diff(%s,%s,%d)" % (names[Y], names[x], k) if k else names[Y]) for k, Yk in enumerate(d['Y'])}
        text = W(eq.xreplace(dict(zip(d['Y'], Z))))
        for k in range(n + 1):
            text = re.sub(r'\b%s\b' % names[Z[k]], lambda m, k=k: D[d['Y'][k]], text)
        s = 'ode2(%s=0,%s,%s)' % (text, names[Y], names[x])
        if d['ics']:
            ic = {k: (a, v) for k, a, v in d['ics']}
            zero = [(a, v) for k, a, v in d['ics'] if k == 0]
            if n == 2 and len(zero) == 2:
                (a1, v1), (a2, v2) = zero
                s = 'bc2(%s,%s=%s,%s=%s,%s=%s,%s=%s)' % (s, names[x], W(a1), names[Y], W(v1), names[x], W(a2), names[Y], W(v2))
            elif n == 1 and 0 in ic:
                s = 'ic1(%s,%s=%s,%s=%s)' % (s, names[x], W(ic[0][0]), names[Y], W(ic[0][1]))
            elif n == 2 and 0 in ic and 1 in ic and ic[0][0] == ic[1][0]:
                s = "ic2(%s,%s=%s,%s=%s,'diff(%s,%s)=%s)" % (s, names[x], W(ic[0][0]), names[Y], W(ic[0][1]), names[Y], names[x], W(ic[1][1]))
            else:
                raise KeyError('these initial conditions are not supported')
        return ('(q:%s, if q=false then false else if lhs(q)=%s then rhs(q) else (r:solve(q,%s), '
                'if length(r)=1 and lhs(r[1])=%s then rhs(r[1]) else false))') % (s, names[Y], names[Y], names[Y])
    def laplace(names):
        """desolve, by Laplace transforms: linear equations with every initial value given at 0."""
        W = lambda e: maxima.write(e, names)
        y, xx = names[Y], names[x]
        D = {k: ("'diff(%s(%s),%s,%d)" % (y, xx, xx, k) if k else '%s(%s)' % (y, xx)) for k in range(n + 1)}
        text = W(eq.xreplace(dict(zip(d['Y'], Z))))
        for k in range(n + 1):
            text = re.sub(r'\b%s\b' % names[Z[k]], lambda m, k=k: D[k], text)
        at = ''.join('atvalue(%s,%s=0,%s),' % (D[k], xx, W(v)) for k, a, v in sorted(d['ics']))
        return '(%sq:desolve(%s=0,%s(%s)), if lhs(q)=%s(%s) then rhs(q) else false)' % (at, text, y, xx, y, xx)
    full = sorted(k for k, a, v in d['ics'] if a == 0) == list(range(n))
    jobs = []
    if n <= 2:
        jobs.append(body)
    try:
        linear = full and eq.is_polynomial(*d['Y']) and sp.Poly(eq, *d['Y']).total_degree() == 1
    except sp.PolynomialError:
        linear = False
    if linear:
        jobs.append(laplace)
    for job in jobs:
        yield from _one(p, S, job, C, probe, seconds / len(jobs))


def _one(p, S, body, C, probe, seconds):
    names = None
    try:
        # the expression is built with the names Maxima gets, so the names are known only inside ask
        line, names = maxima.ask(S, p.conditions + p.assumed, body, probe or {}, seconds - 1)
    except (maxima.NoAnswer, KeyError):
        return
    line = line.strip().strip('"')
    if not line or line == 'false' or 'diff(' in line or 'integrate(' in line:
        return
    line = re.sub(r'%k1\b|%c\b', names[C[0]], line)
    line = re.sub(r'%k2\b', names[C[1]], line)
    try:
        r = maxima.parse(line, names)
    except Exception:
        return
    yield Answer(r, 'maxima')

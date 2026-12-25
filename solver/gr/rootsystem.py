"""Is the list of solutions of a system of equations complete?

Linear: the determinant. Polynomial: every unknown gets its own polynomial by elimination (a Groebner basis); all combinations
of their roots that satisfy the equations are the solutions, complex ones included. Others: Newton's method from many starting
points can show that a real solution is missing, but never that none is."""
import itertools
import random

import mpmath as mp
import sympy as sp

from .clock import TimeUp, limit
from .numeric import build


def every(eqs, xs, sols, env, dps=30):
    """(how it was shown to be complete or '', a missing solution as text or None)."""
    try:
        with limit(8), mp.workdps(dps):
            S = {s: sp.Rational(str(mp.nstr(v, 15))) for s, v in env.items()}
            E = [sp.expand(e.subs(S)) for e in eqs]
            if any(e.free_symbols - set(xs) for e in E):
                return '', None
            P = [sp.numer(sp.together(e)) for e in E]
            dens = [build(sp.denom(sp.together(e))) for e in E]
            F = [build(e) for e in E]
            env = {s: mp.mpf(int(q.p)) / int(q.q) for s, q in S.items()}
            have = [[build(sp.sympify(s[x]))(env) for x in xs] for s in sols]
            if all(p.is_polynomial(*xs) for p in P) and not any(c.atoms(sp.Pow, sp.Function) for p in P for c in sp.Poly(p, *xs).coeffs()):
                if all(sp.Poly(p, *xs).total_degree() <= 1 for p in P) and P == E:
                    J = sp.Matrix([[sp.diff(p, x) for x in xs] for p in P])
                    return ('linear' if J.rank() == len(xs) and len(sols) == 1 else ''), None
                found = eliminate(P, xs, F, dens)
                if found is None:
                    return '', None
                return lost(found, have, xs) or ('all', None)
            found = newton(E, xs)
            return lost(found, have, xs) or ('', None)
    except (TimeUp, Exception):
        return '', None


def lost(found, have, xs):
    for r in found:
        if not any(all(abs(u - v) < mp.mpf('1e-8') * max(1, abs(u)) for u, v in zip(r, h)) for h in have):
            return '', ', '.join('%s ≈ %s' % (x, mp.nstr(mp.re(z) if abs(mp.im(z)) < mp.mpf('1e-12') else z, 7)) for x, z in zip(xs, r))
    return None


def eliminate(P, xs, F, dens):
    cand = []
    for x in xs:
        G = sp.groebner(P, *[y for y in xs if y != x], x, order='lex')
        one = [g for g in G.exprs if g.free_symbols == {x}]
        if G.exprs == [1]:
            return []
        if not one:
            return None                                   # infinitely many solutions
        q = sp.Poly(one[0], x)
        q = sp.Poly(sp.quo(q, sp.gcd(q, q.diff(x))), x)  # each root once
        if q.degree() > 24:
            return None
        cand.append(mp.polyroots([mp.mpf(int(c.p)) / int(c.q) for c in q.all_coeffs()], maxsteps=300, extraprec=200))
    if mp.fprod([len(c) for c in cand]) > 4000:
        return None
    out = []
    for r in itertools.product(*cand):
        at = dict(zip(xs, r))
        if any(abs(d(at)) < mp.mpf('1e-12') for d in dens):
            continue
        if all(abs(f(at)) < mp.mpf('1e-9') * (1 + max(abs(z) for z in r))**4 for f in F):
            out.append(r)
    return out


def newton(E, xs, starts=160):
    """Real solutions reached from random starting points."""
    f = [build(e) for e in E]
    J = [[build(sp.diff(e, x)) for x in xs] for e in E]
    if len(E) != len(xs):
        return []
    rng, out = random.Random(3), []
    for i in range(starts):
        reach = 3 if i % 2 else 12
        z = [mp.mpf(rng.uniform(-reach, reach)) for _ in xs]
        try:
            with mp.workdps(17):
                for step in range(40):
                    at = dict(zip(xs, z))
                    y = mp.matrix([g(at) for g in f])
                    if any(abs(mp.im(v)) > 1e-12 for v in y):
                        break
                    h = mp.lu_solve(mp.matrix([[g(at) for g in row] for row in J]), y)
                    z = [mp.re(a - b) for a, b in zip(z, h)]
                    if mp.norm(h) < mp.mpf('1e-14') * (1 + max(abs(q) for q in z)):
                        break
                else:
                    continue
            at = dict(zip(xs, z))
            if max(abs(g(at)) for g in f) < mp.mpf('1e-11') and max(abs(q) for q in z) < 1e4 and not any(
                    all(abs(a - b) < mp.mpf('1e-7') for a, b in zip(z, o)) for o in out):
                out.append(z)
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            continue
    return out

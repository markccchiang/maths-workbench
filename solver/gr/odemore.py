"""What an answer to a differential equation leaves out.

conditions   for a linear equation: do the conditions fix the constants? (boundary values, or a start where the equation is singular)
lost         solutions that no choice of the constant gives, such as y = 0 for y' = y^2, or an envelope
others       further solutions through the same starting point, where the starting value does not fix the solution
"""
import random

import mpmath as mp
import sympy as sp

from .clock import TimeUp, limit
from .fns import to_sympy
from .numeric import CannotEvaluate, build, cond

COEF = sp.symbols('a_0:3')


def real_logs(gen, eq, x, at):
    """The general solution of a linear equation with ln(-u) for ln(u) where u < 0 at the starting point: the constants take up the difference."""
    def turn(q):
        s = sp.sign(sp.N(q.args[0].subs(x, at)))
        return sp.log(-q.args[0]) if s == -1 else q
    try:
        new = sp.Eq(gen.lhs, gen.rhs.replace(lambda q: isinstance(q, sp.log) and q.args[0].free_symbols == {x}, turn))
        return new if new != gen and sp.checkodesol(eq, new)[0] else gen
    except Exception:
        return gen


def one_log(q):
    """ln(sqrt(a)/sqrt(b)) as ln(a/b)/2."""
    u = sp.Mul.make_args(q.args[0])
    n = sp.ilcm(1, 1, *[b.exp.q for b in u if b.is_Pow and b.exp.is_Rational])
    return q if n == 1 else sp.log(sp.Mul(*[b.base**(b.exp * n) if b.is_Pow and b.exp.is_Rational else b**n for b in u])) / n


def one_side(v, x, at):
    """v written with real numbers on the side of the start where it is real: x = at - t or at + t with t > 0
    (sqrt(3) (x (1 + sqrt(3) i))^(3/2)/9 - 2 is -2 sqrt(6) (-x)^(3/2)/9 - 2 for x < 0). None if no side is real."""
    t = sp.Symbol('t', positive=True)
    for s in (-1, 1):
        try:
            z = complex(sp.N(v.subs(x, at + s * sp.Rational(1, 10))))
            if abs(z.imag) > 1e-12 * max(1, abs(z)):
                continue
            with limit(4):
                g = sp.simplify(sp.expand_complex(sp.powdenest(v.subs(x, at + s * t))))
            if not g.has(sp.I):
                return g.subs(t, s * (x - at))
        except (TimeUp, Exception):
            continue
    return None


def real_form(d, v):
    """A solution with a starting point, written for the side on which it starts: |x| as x where x > 0 there, ln(sin x - 1) + i pi as ln(1 - sin x).
    None when nothing changes. The caller checks the new form."""
    eq = to_sympy(d['eq'])
    if not d['ics'] or not isinstance(v, sp.Expr) or not v.has(sp.Abs, sp.I) or v.free_symbols - {d['x']} or eq.free_symbols - {d['x'], *d['Y']} or eq.has(sp.Abs, sp.sign, sp.Max, sp.Min):
        return None
    if not v.has(sp.I) and any(q.exp.is_Rational and not q.exp.is_Integer and q.base.has(*d['Y']) for q in eq.atoms(sp.Pow)):
        return None                                  # y' = sqrt(y): a solution can end where the other side begins
    at = to_sympy(d['ics'][0][1])

    def side(u):
        """The sign of u at the starting point, or just beside it when every side agrees."""
        S = {sp.sign(sp.N(u.subs(d['x'], at + h))) for h in (0, sp.Rational(1, 10**6), -sp.Rational(1, 10**6))}
        return S.pop() if len(S) == 1 and S <= {sp.Integer(1), sp.Integer(-1)} else 0
    w = v.replace(lambda q: isinstance(q, sp.Abs), lambda q: side(q.args[0]) * q.args[0] if side(q.args[0]) else q)
    if w.has(sp.I):
        w = w.replace(lambda q: isinstance(q, sp.log) and q.args[0].has(d['x']), lambda q: sp.log(-q.args[0]) + sp.I * sp.pi if side(q.args[0]) == -1 else q)
        w = sp.simplify(sp.expand(w))
        if w.has(sp.I):
            w = one_side(v, d['x'], at)
            if w is None or w.has(sp.I):
                return None
        L = sp.collect(sp.expand(w), [sp.cos(d['x']), sp.sin(d['x'])], evaluate=True).replace(
            lambda q: q.is_Add and any(isinstance(z, sp.log) for t in q.args for z in sp.Mul.make_args(t)), lambda q: sp.logcombine(q, force=True)).replace(lambda q: isinstance(q, sp.log), one_log)
        w = min((w, L), key=lambda z: z.count_ops())
    return None if w == v else w


def plain(d):
    """(equation, x, [y, y', ...]) in SymPy's functions."""
    return to_sympy(d['eq']), d['x'], d['Y']


def conditions(d, seconds=8):
    """None when there is nothing to say, or dict(kind='none' | 'many', value, rank)."""
    from .trial import NotThisKind, linear, solve
    ics = [(k, to_sympy(a), to_sympy(v)) for k, a, v in d['ics']]
    if not ics:
        return None
    try:
        with limit(seconds):
            c, _ = linear(d)
            at = {sp.simplify(a) for _, a, _ in ics}
            if len(at) < 2 and not any(sp.simplify(c[-1].subs(d['x'], a)) == 0 for a in at):
                return None
            g = solve({**d, 'ics': []})['value']
            C = sorted((s for s in g.free_symbols if s.name[:1] == 'C' and s.name[1:].isdigit()), key=str)
            rows = []
            for k, a, v in ics:
                e = sp.diff(g, d['x'], k)
                e0 = e.subs(d['x'], a)
                if e0.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
                    return None
                rows.append(sp.expand(sp.simplify(e0 - v)))
            M, b = sp.linear_eq_to_matrix(rows, C)
            M, b = M.applyfunc(sp.simplify), b.applyfunc(sp.simplify)
            r, full = M.rank(simplify=True), M.row_join(b).rank(simplify=True)
            if full > r:
                return dict(kind='none', value=None, rank=r)
            if r == len(ics):
                return None
            s = next(iter(sp.linsolve((M, b), C)))
            left = [c for c, z in zip(C, s) if c == z]
            new = {c: sp.Symbol('C%d' % (i + 1)) for i, c in enumerate(left)}
            v = sp.simplify(g.subs(dict(zip(C, s)), simultaneous=True).subs(new, simultaneous=True))
            return dict(kind='many', value=v, rank=r, general=g)
    except (TimeUp, NotThisKind, Exception):
        return None


def solves(e, d, z):
    """Is z(x) a solution of e = 0?"""
    r = e.subs({Yk: sp.diff(z, d['x'], k) if k else z for k, Yk in enumerate(d['Y'])})
    if r.has(sp.nan, sp.zoo, sp.oo):
        return False
    return sp.simplify(r) == 0


def fits(p, z, side=None):
    """The numbers alone: z(x) put into the equation at several points with numerical derivatives, as any answer is checked."""
    from .sample import values
    d = p.data
    x = d['x']
    F, Z = build(d['eq']), build(z)
    size = [build(t) for t in sp.Add.make_args(sp.expand(d['eq']))]
    rng, good = random.Random(4), 0
    for i in range(24):
        v = values(p.letters, p.conditions + p.assumed, rng, whole={s for s in p.letters if s.is_integer}) if p.letters else {}
        if v is None:
            return False
        n = {k: mp.mpf(int(w.p)) / int(w.q) for k, w in v.items()}
        n.update({c: mp.mpf(rng.randint(30, 200)) / 100 for c in z.free_symbols - {x} - set(n)})
        t = mp.mpf(rng.randint(-250, 250)) / 100
        try:
            with mp.workdps(30):
                if side is not None and not (cond(side)({**n, x: t - .01}) and cond(side)({**n, x: t + .01})):
                    continue
                g = lambda s: Z({**n, x: s})
                D = [g(t)] + [mp.diff(g, t, k) for k in range(1, len(d['Y']))]
                q = {**n, x: t, **dict(zip(d['Y'], D))}
                r, s = abs(F(q)), sum(abs(f(q)) for f in size) or 1
                if not mp.isfinite(r) or any(abs(mp.im(w)) > 1e-15 for w in D):
                    continue
        except (CannotEvaluate, ValueError, ZeroDivisionError, TypeError, OverflowError, mp.mp.NoConvergence):
            continue
        if r > mp.mpf('1e-12') * s:
            return False
        good += 1
        if good >= 4:
            return True
    return False


def any_sign(v):
    """e^(C1 + u) written C1 e^u, when C1 appears in no other way: then the constant may be negative too."""
    C = sp.Symbol('C1')
    ex = [t for t in v.atoms(sp.exp) if sp.expand(t.args[0]).coeff(C) == 1 and not (sp.expand(t.args[0]) - C).has(C)]
    if not ex:
        return None
    w = v.xreplace({t: C * sp.exp(sp.expand(t.args[0]) - C) for t in ex})
    return None if any(z.has(C) for z in w.atoms(sp.exp)) else w


def powers(e, d, a, w):
    """Solutions w + k (x - a)^m for x >= a that leave the constant w, as x^3/27 for y' = y^(2/3)."""
    x, Y = d['x'], d['Y']
    t, k = sp.Dummy('t', positive=True), sp.Dummy('k', positive=True)
    out = []
    for m in (2, 3, 4, sp.Rational(3, 2), 5, sp.Rational(4, 3), sp.Rational(5, 4)):
        r = sp.simplify(e.subs({Y[1]: k * m * t**(m - 1), Y[0]: w + k * t**m, x: a + t}, simultaneous=True) / t**(m - 1))
        if r.has(t) or not r.has(k):
            continue
        for s in sp.solve(r, k):
            if s.is_positive:
                out.append((w + s * (x - a)**m, sp.Ge(x, a)))
    return out


def simple(e, d):
    """Constant, linear and quadratic solutions, and the envelope: candidates that satisfy the equation."""
    x, Y = d['x'], d['Y']
    out = []
    y = sp.Dummy('y', real=True)
    flat = sp.simplify(e.subs({Yk: 0 for Yk in Y[1:]}).subs(Y[0], y))
    if flat.has(y):
        num = sp.numer(sp.together(flat))
        parts = sp.Poly(sp.expand(num), x).coeffs() if num.is_polynomial(x) else [num.subs(x, z) for z in (sp.Rational(3, 7), sp.Rational(5, 3))]
        try:
            S = sp.solve(parts[0], y)
            out += [z for z in S if not z.has(x)]
        except NotImplementedError:
            pass
    if len(Y) == 2:
        a, b, c = COEF
        for used in ((b,), (a, b), (a, b, c)):
            Z = sum(k * x**j for j, k in enumerate(COEF) if k in used)
            num = sp.numer(sp.together(e.subs({Y[1]: sp.diff(Z, x), Y[0]: Z})))
            if not num.is_polynomial(x):
                break
            for s in sp.solve(sp.Poly(sp.expand(num), x).coeffs(), used, dict=True):
                z = Z.subs(s)
                if not z.free_symbols & set(COEF):
                    out.append(z)
        num = sp.numer(sp.together(e))
        if num.is_polynomial(Y[1]) and sp.degree(num, Y[1]) > 1:
            D = sp.factor(sp.discriminant(num, Y[1]))
            if D.has(Y[0]):
                out += sp.solve(D, Y[0])
    good = []
    for z in out:
        z = sp.expand(sp.simplify(z))
        if z.has(sp.I) or z.is_real is False or z.free_symbols & set(Y):
            continue
        try:
            if z not in good and solves(e, d, z):
                good.append(z)
        except Exception:
            continue
    return good


def reached(B, C, x, z, tests=(sp.Rational(7, 5), sp.Rational(12, 5))):
    """Does some choice of the constant turn a branch into z?"""
    for b in B:
        if sp.simplify(b - z) == 0:
            return True
        c = [s for s in C if s in b.free_symbols]
        if len(c) != 1:
            continue
        try:
            S = sp.solve(b.subs(x, tests[0]) - z.subs(x, tests[0]), c[0])
        except NotImplementedError:
            continue
        for s in S:
            r = b.subs(c[0], s).subs(x, tests[1]) - z.subs(x, tests[1])
            if not r.has(sp.nan, sp.zoo, sp.oo) and abs(sp.N(r.subs({q: sp.Rational(9, 7) for q in r.free_symbols}))) < 1e-9:
                return True
    return False


def lost(p, v, seconds=6):
    """Solutions the general solution v does not give: [expression], the constant written C1 where every constant is one."""
    from .types.ode import branches, of_branches
    if isinstance(v, sp.Eq):                        # an implicit answer: not looked into
        return []
    d = p.data
    if d['ics'] or d['n'] > 2:
        return []
    try:
        with limit(seconds):
            e, x, Y = plain(d)
            if all(sp.simplify(sp.diff(e, a, b)) == 0 for a in Y for b in Y):
                return []                                   # linear: nothing is lost
            B = [to_sympy(b) for b in branches(v)]
            C = of_branches(B)
            c = sp.Symbol('C1')
            if d['n'] == 2:
                if not (solves(e, d, c) and fits(p, c)):
                    return []
                for b in B:                                 # is every constant among them?
                    for k in C:
                        z = b.subs(k, 0)
                        if not z.has(x, sp.nan, sp.zoo, sp.oo) and z.free_symbols & set(C):
                            return []
                return [c]
            return [z for z in simple(e, d) if not reached(B, C, x, z) and fits(p, z)]
    except (TimeUp, Exception):
        return []


def period(p):
    """T when y + T solves the equation whenever y does, as for y' = cos(y)^2."""
    e, x, Y = plain(p.data)
    if not e.has(sp.sin, sp.cos, sp.tan, sp.cot) or p.data['ics']:
        return None
    for T in (sp.pi, 2 * sp.pi):
        if any(q.has(Y[0]) for q in e.atoms(sp.sin, sp.cos, sp.tan, sp.cot)) and sp.simplify(sp.expand_trig(e.subs(Y[0], Y[0] + T)) - sp.expand_trig(e)) == 0:
            return T
    return None


def loose(p):
    """Can two solutions go through the starting point? (the slope's derivative by y is infinite there, or several slopes fit)"""
    d = p.data
    e, x, Y = plain(d)
    if d['n'] != 1 or len(d['ics']) != 1:
        return False
    _, a, v = d['ics'][0]
    F = sp.solve(e, Y[1])
    if len(F) != 1:
        return True
    g = sp.diff(F[0], Y[0]).subs({Y[0]: to_sympy(v), x: to_sympy(a)})
    return not g.is_finite if g.is_number else g.has(sp.zoo, sp.nan, sp.oo)


def others(p, v, seconds=8):
    """(whether the starting value fails to fix the solution, [(another solution, its condition or None)])."""
    from .separate import solve
    from .types.ode import branches, of_branches
    if isinstance(v, sp.Eq):                        # an implicit answer: not looked into
        return False, []
    d = p.data
    try:
        with limit(seconds):
            if not loose(p):
                return False, []
            e, x, Y = plain(d)
            _, a, w = d['ics'][0]
            a, w = to_sympy(a), to_sympy(w)
            mine = [to_sympy(b) for b in branches(v)]
            found = [(z, None) for z in simple(e, d) if sp.simplify(z.subs(x, a) - w) == 0]
            try:
                g, conds, _ = solve({**d, 'ics': []})
                for b in branches(g):
                    C = of_branches([b])
                    for s in sp.solve(b.subs(x, a) - w, C[0]) if len(C) == 1 else []:
                        z = sp.simplify(b.subs(C[0], s))
                        if s.is_real is False or z.has(sp.I, sp.nan, sp.zoo):
                            continue
                        cs = [q.subs(C[0], s) for q in conds]
                        cs = [sp.simplify(q) for q in cs]
                        cs = [q for q in cs if q != sp.true]
                        if sp.false not in cs:
                            found.append((z, sp.simplify(sp.And(*cs)) if cs else None))
            except Exception:
                pass
            found += powers(e, d, a, w)
            out = []
            for z, c in found:
                if not any(sp.simplify(z - m) == 0 for m in mine + [q for q, _ in out]):
                    if fits(p, z, c):
                        out.append((z, c))
            several = len(sp.solve(e, Y[1])) > 1
            return bool(out) or not several, out
    except (TimeUp, Exception):
        return False, []

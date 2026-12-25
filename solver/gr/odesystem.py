"""Systems of differential equations.

linear(d):   a linear system with constant coefficients, z' = A z + g(t), by eigenvalues and eigenvectors. Equations of
             higher order become first order, with the derivatives as further unknowns. Repeated eigenvalues use generalized
             eigenvectors; complex pairs give real solutions. The right side is met by undetermined coefficients when it is made
             of powers, exponentials, sines and cosines, and by variation of parameters otherwise.
one_by_one(p): an equation that holds one unknown function only is solved by the methods for single equations, put into the
             others, and so on.
Both return a dict with the value (a tuple) and what the worked steps need, or raise NotThisKind."""
import sympy as sp
from sympy.simplify.fu import TR8

from .clock import TimeUp, limit
from .fns import to_sympy
from .trial import NotThisKind


def first_order(d):
    """(A, g, states) with z' = A z + g; states are the holders y_800k below each function's order."""
    x = d['x']
    eqs = [to_sympy(e) for e in d['eqs']]
    tops = [Ys[-1] for Ys in d['Y']]
    low = [y for Ys in d['Y'] for y in Ys[:-1]]
    every = low + tops
    J = sp.Matrix([[sp.diff(e, y) for y in every] for e in eqs])
    if J.has(*every) or J.has(x):
        raise NotThisKind('not linear with constant coefficients')
    M = J[:, len(low):]
    if sp.simplify(M.det()) == 0:
        raise NotThisKind('the highest derivatives cannot be found from the equations')
    zero = {y: sp.Integer(0) for y in every}
    R = M.inv() * (-J[:, :len(low)])
    h = M.inv() * sp.Matrix([-e.xreplace(zero) for e in eqs])
    n = len(low)
    A, g = sp.zeros(n, n), sp.zeros(n, 1)
    for i, y in enumerate(low):
        for j, Ys in enumerate(d['Y']):
            if y in Ys:
                k = Ys.index(y)
                if k + 1 < len(Ys) - 1:
                    A[i, low.index(Ys[k + 1])] = 1
                else:
                    A[i, :] = R[j, :]
                    g[i] = h[j]
    return A.applyfunc(sp.simplify), g.applyfunc(sp.simplify), low


def clean(v):
    """The eigenvector without denominators or common factors."""
    v = v.applyfunc(lambda z: sp.radsimp(sp.simplify(z)))
    den = sp.Integer(1)
    for z in v:
        den = sp.lcm(den, sp.fraction(sp.together(z))[1])
    v = v.applyfunc(lambda z: sp.expand(sp.cancel(sp.together(z * den)) if not z.has(sp.I) else sp.simplify(z * den)))
    c = sp.Integer(0)
    for z in v:
        for t in sp.Add.make_args(z):
            q = sp.Abs(t.as_coeff_Mul()[0])
            c = sp.gcd(c, q) if q.is_Rational else sp.Integer(1)
    if c not in (0, 1):
        v = v.applyfunc(lambda z: sp.expand(z / c))
    lead = [z for z in v if z != 0]
    if lead and lead[0].could_extract_minus_sign():
        v = -v
    return v


def scaled(v):
    """The eigenvector, or the same divided by its first entry when that is easier to read."""
    v = clean(v)
    first = next((z for z in v if z != 0), None)
    if first is None or first.is_Rational:
        return v
    w = clean(v / first)
    size = lambda u: sum(z.count_ops() + 3 * z.has(sp.I) for z in u) + 4 * sp.sympify(next(z for z in u if z != 0)).has(sp.I)
    return w if size(w) <= size(v) else v


def null(N):
    return N.nullspace(simplify=lambda z: sp.simplify(sp.expand(z)), iszerofunc=lambda z: sp.simplify(sp.expand(z)) == 0)


def eigen(A, x):
    """Blocks dict(value, times, vectors, chains, solutions): solutions are columns, real where the eigenvalues are known to be complex."""
    lam = sp.Symbol('lambda')
    n = A.rows
    ch = sp.expand(A.charpoly(lam).as_expr())
    roots = sp.roots(sp.Poly(ch, lam), cubics=False, quartics=False)
    if sum(roots.values()) != n:
        raise NotThisKind('the eigenvalues have no simple form')
    key = lambda q: (-sp.re(sp.N(q)), sp.im(sp.N(q))) if q.is_number else (0, 0)
    blocks, done = [], []
    for z in sorted(roots, key=lambda q: [float(k) for k in key(q)]):
        m = roots[z]
        if any(sp.simplify(z - w) == 0 or sp.simplify(z - sp.conjugate(w)) == 0 for w in done):
            continue
        re, im = z.as_real_imag()
        real = im == 0 or im.has(sp.re, sp.im, sp.arg, sp.atan2, sp.cos, sp.sin)
        if not real and im.could_extract_minus_sign():
            z, im = sp.conjugate(z), -im                  # take the one with the positive imaginary part
            z = re + sp.I * im
        done.append(z)
        N = (A - z * sp.eye(n)).applyfunc(sp.expand)
        V = [scaled(v) for v in null(N)]
        chains = [[v] for v in V]
        if len(V) < m:
            W = null((N**m).applyfunc(sp.expand))
            power = lambda u: next(k for k in range(1, m + 1) if (N**k * u).applyfunc(lambda t: sp.simplify(sp.expand(t))).is_zero_matrix)
            W = sorted((clean(w) for w in W), key=lambda u: -power(u))
            chains, got = [], sp.zeros(n, 0)
            for u in W:
                c = [u]
                while len(c) < power(u):
                    c.append((N * c[-1]).applyfunc(lambda t: sp.simplify(sp.expand(t))))
                trial = got.row_join(sp.Matrix.hstack(*c))
                if trial.rank(simplify=True) == trial.cols:
                    chains.append(c[::-1])                # the eigenvector first
                    got = trial
                if got.cols == m:
                    break
            for v in V:
                trial = got.row_join(v)
                if got.cols < m and trial.rank(simplify=True) == trial.cols:
                    chains.append([v])
                    got = trial
            if got.cols != m:
                raise NotThisKind('generalized eigenvectors')
        cols = []
        for c in sorted(chains, key=len):
            for k in range(len(c)):
                u = sum((x**j / sp.factorial(j) * c[k - j] for j in range(k + 1)), sp.zeros(n, 1))
                if real:
                    cols.append((sp.exp(z * x) * u).applyfunc(sp.expand_mul))
                else:
                    P = u.applyfunc(lambda t: sp.expand(t).as_real_imag()[0])
                    Q = u.applyfunc(lambda t: sp.expand(t).as_real_imag()[1])
                    C, S, E = sp.cos(im * x), sp.sin(im * x), sp.exp(re * x)
                    cols += [(E * (P * C - Q * S)), (E * (P * S + Q * C))]
        blocks.append(dict(value=z, times=m, real=real, re=re, im=im, vectors=V, chains=sorted(chains, key=len), solutions=cols))
    if sum(len(b['solutions']) for b in blocks) != n:
        raise NotThisKind('independent solutions')
    return ch, lam, blocks


def wave_parts(g, x):
    """g as {(E, w): [cos part, sin part]}: e^(E x) times polynomials times cos w x and sin w x."""
    out = {}
    for i, e in enumerate(g):
        e = sp.expand(e.rewrite(sp.exp) if e.has(sp.sinh, sp.cosh, sp.tanh) else e)
        e = sp.expand(sp.powsimp(sp.expand(TR8(sp.expand(e))), combine='exp')) if e.has(sp.sin, sp.cos) else e
        for t in sp.Add.make_args(sp.expand(e, power_exp=False)):
            if t == 0:
                continue
            E, w, kind, R = sp.Integer(0), sp.Integer(0), 0, sp.Integer(1)
            for q in sp.Mul.make_args(t):
                if not q.has(x) or q.is_polynomial(x):
                    R *= q
                elif isinstance(q, sp.exp) and sp.diff(q.args[0], x, 2) == 0:
                    s = sp.diff(q.args[0], x)
                    E, R = E + s, R * sp.exp(sp.simplify(q.args[0] - s * x))
                elif isinstance(q, (sp.sin, sp.cos)) and w == 0 and sp.diff(q.args[0], x, 2) == 0 and q.args[0].subs(x, 0) == 0:
                    w, kind = sp.diff(q.args[0], x), int(isinstance(q, sp.sin))
                    if w.could_extract_minus_sign():
                        w, R = -w, R * (-1 if kind else 1)
                else:
                    raise NotThisKind('variation of parameters is needed')
            box = out.setdefault((sp.simplify(E), sp.simplify(w)), [sp.zeros(len(g), 1), sp.zeros(len(g), 1)])
            box[kind][i] += R
    return out


def undetermined(A, g, x, blocks):
    n = A.rows
    total, trials = sp.zeros(n, 1), []
    for (E, w), (P, Q) in wave_parts(g, x).items():
        deg = max([sp.degree(z, x) for z in list(P) + list(Q) if z != 0] + [0])
        s = E + sp.I * w
        more = next((b['times'] for b in blocks if sp.simplify(b['value'] - s) == 0 or sp.simplify(sp.conjugate(b['value']) - s) == 0), 0)
        for extra in ([more] if more else [0]):
            N = int(deg + extra)
            u = [[sp.Symbol('u%d_%d' % (k, i)) for i in range(n)] for k in range(2 * (N + 1) if w != 0 else N + 1)]
            U = sum((x**k * sp.Matrix(u[k]) for k in range(N + 1)), sp.zeros(n, 1))
            V = sum((x**k * sp.Matrix(u[N + 1 + k]) for k in range(N + 1)), sp.zeros(n, 1)) if w != 0 else sp.zeros(n, 1)
            # (e^(Ex)(U cos + V sin))' = e^(Ex)((U' + E U + w V) cos + (V' + E V - w U) sin)
            one = (U.diff(x) + E * U + w * V - A * U - P).applyfunc(sp.expand)
            two = (V.diff(x) + E * V - w * U - A * V - Q).applyfunc(sp.expand)
            eqs = [c for z in (list(one) + (list(two) if w != 0 else [])) for c in (sp.Poly(z, x).all_coeffs() if z != 0 else [])]
            unknown = [z for row in u for z in row]
            sol = sp.solve(eqs, unknown, dict=True)
            if not sol:
                raise NotThisKind('undetermined coefficients')
            S = {z: sol[0].get(z, z) for z in unknown}
            zero = {z: sp.Integer(0) for z in unknown}
            S = {z: sp.simplify(sp.sympify(q).subs(zero)) for z, q in S.items()}
            part = (sp.exp(E * x) * (U.subs(S) * sp.cos(w * x) + V.subs(S) * sp.sin(w * x)))
            total += part.applyfunc(sp.expand)
            trials.append((E, w, N, more))
    return total, trials


def real_logs(e, x):
    """ln u -> ln(-u) where u is negative: the two differ by a constant."""
    def one(t):
        u = t.args[0]
        try:
            vals = [sp.N(u.subs({s: sp.Rational(7, 5) for s in u.free_symbols - {x}}).subs(x, sp.Rational(k, 7))) for k in range(1, 9)]
            return sp.log(-u) if all(v.is_real and v < 0 for v in vals) else t
        except TypeError:
            return t
    return e.replace(lambda t: isinstance(t, sp.log), one)


def variation(F, g, x):
    with limit(10):
        Fi = F.inv().applyfunc(lambda z: sp.simplify(sp.trigsimp(z)))
        h = (Fi * g).applyfunc(lambda z: sp.expand(sp.simplify(z)))
        I = h.applyfunc(lambda z: real_logs(sp.integrate(z, x), x))
    if I.has(sp.Integral):
        raise NotThisKind('an integral has no simple form')
    return (F * I).applyfunc(lambda z: sp.simplify(z)), h, I


def tidy(e, x, quick=False):
    """One component: collected by its exponentials, in the shortest of a few forms."""
    from .present import weight
    forms = [e]
    try:
        with limit(4):
            f = sp.expand(sp.powsimp(sp.expand(e), combine='exp'))
            groups = {}
            for t in sp.Add.make_args(f):
                hot = sp.Mul(*[q for q in sp.Mul.make_args(t) if isinstance(q, sp.exp) and q.has(x)])
                groups[hot] = groups.get(hot, 0) + t / hot
            forms += [f, sp.Add(*[h * sp.factor_terms(sp.simplify(c) if not quick else c) for h, c in groups.items()])]
            if not quick:
                forms += [sp.simplify(e), sp.Add(*[h * sp.factor(sp.together(c)) for h, c in groups.items()])]
    except TimeUp:
        pass
    # (1 - e^(5 t)) e^(-t) reads worse than e^(-t) - e^(4 t)
    folded = lambda q: any(u.is_Mul and any(w.is_Add and w.has(sp.exp) for w in u.args) and any(isinstance(w, sp.exp) for w in u.args) for u in sp.Add.make_args(q))
    return min(forms, key=lambda q: weight(q) + 20 * folded(q))


def choose(general, K, ics, x):
    """The constants that meet the conditions: ({k: value}, equations). Conditions may leave some of them free."""
    eqs = []
    for pos, k, a, v in ics:
        z = general[pos]
        z = (sp.diff(z, x, k) if k else z).subs(x, a)
        if z.has(sp.nan, sp.zoo, sp.oo):
            raise NotThisKind('conditions')
        eqs.append(sp.expand(sp.simplify(z - v)))
    if not eqs:
        return {}, []
    s = sp.linsolve(eqs, K)
    if not s:
        raise NotThisKind('no solution meets the conditions')
    return {k: sp.simplify(q) for k, q in zip(K, next(iter(s))) if q != k}, eqs


def linear(d):
    x = d['x']
    A, g, low = first_order(d)
    ch, lam, blocks = eigen(A, x)
    cols = [c for b in blocks for c in b['solutions']]
    F = sp.Matrix.hstack(*cols)
    out = dict(kind='linear', A=A, g=g, states=low, ch=ch, lam=lam, blocks=blocks, F=F, zp=None, trials=None, parts=None)
    zp = sp.zeros(A.rows, 1)
    if not g.is_zero_matrix:
        try:
            zp, out['trials'] = undetermined(A, g, x, blocks)
        except (NotThisKind, sp.PolynomialError):
            zp, h, I = variation(F, g, x)
            out['parts'] = (h, I)
        out['zp'] = zp
    K = [sp.Symbol('C%d' % (i + 1)) for i in range(A.rows)]
    z = F * sp.Matrix(K) + zp
    at = [low.index(Ys[0]) for Ys in d['Y']]
    general = [z[i] for i in at]
    ics = [(i, k, to_sympy(a), to_sympy(v)) for i, k, a, v in d['ics']]
    vals, eqs = choose(general, K, ics, x)
    left = [k for k in K if k not in vals]
    name = {k: sp.Symbol('C%d' % (i + 1)) for i, k in enumerate(left)}
    value = [sp.sympify(q).subs(vals, simultaneous=True).subs(name, simultaneous=True) for q in general]
    out.update(constants=K, general=[tidy(q, x, quick=True) for q in general], chosen=vals, equations=eqs, at=at, value=sp.Tuple(*[tidy(q, x) for q in value]))
    return out


def single(q):
    """Answers of the methods for single equations to the problem q, best first."""
    from .engines import ode
    from .engines import separate, trial
    for run in (lambda: trial.run(q, 5), lambda: separate.run(q, 6), lambda: ode.sympy_run(q, 8)):
        try:
            with limit(8):
                for a in run():
                    yield a
        except (TimeUp, Exception):
            continue


def one_by_one(p):
    """Solve an equation in one function, put it into the others, and go on."""
    from .problem import Problem
    from .types.ode import Checker, constants
    d = p.data
    x = d['x']
    eqs, left, found, steps = list(d['eqs']), list(range(len(d['fs']))), {}, []
    kept = []                                                     # constants of the functions found, renamed to K1, K2, ...
    while left:
        hit = None
        for e in eqs:
            inside = [i for i in left if e.has(*d['Y'][i])]
            if len(inside) == 1 and e.has(d['Y'][inside[0]][-1]):
                hit = e, inside[0]
                break
        if hit is None:
            raise NotThisKind('no equation holds one function only')
        e, i = hit
        ics = [(k, a, v) for j, k, a, v in d['ics'] if j == i]
        Y = d['Y'][i]
        top = sp.solve(e, Y[-1])
        if len(top) != 1:
            raise NotThisKind('not explicit')
        rhs = sp.simplify(top[0])
        data = dict(eq=Y[-1] - rhs, L=Y[-1], R=rhs, x=x, Y=Y, n=len(Y) - 1, f=d['fs'][i], ics=ics)
        lin = sp.Poly(rhs, *Y[:-1]) if rhs.is_polynomial(*Y[:-1]) else None
        if lin is not None and lin.total_degree() == 1:                  # y' + P y = Q, as it is usually written
            side = sum(c * sp.prod([y**m for y, m in zip(Y, mon)]) for mon, c in lin.terms() if sum(mon))
            data.update(L=Y[-1] - side, R=sp.simplify(rhs - side))
        q = Problem('ode', '', data, p.letters + kept, p.conditions, p.assumed)
        best = None
        for a in single(q):
            if isinstance(a.value, sp.FiniteSet) or a.value.has(sp.Integral, sp.Function(d['fs'][i])):
                continue
            try:
                with limit(6):
                    q0 = Problem('ode', '', data, p.letters + kept, p.conditions, p.assumed)
                    if Checker(q0).check(a, quick=True).level not in ('yes', 'twice'):
                        continue
            except (TimeUp, Exception):
                continue
            best = a
            break
        if best is None:
            raise NotThisKind('the equation for %s was not solved' % d['fs'][i])
        new = {c: sp.Symbol('K%d' % (len(kept) + j + 1), real=True) for j, c in enumerate(constants(best.value))}
        v = best.value.subs(new, simultaneous=True)
        steps.append(dict(i=i, problem=q, answer=best, value=v, before=dict(found)))
        kept += list(new.values())
        found[i] = v
        put = {y: sp.diff(v, x, k) if k else v for k, y in enumerate(Y)}
        eqs = [sp.simplify(to_sympy(z).subs(put)) for z in eqs if z is not e]
        left.remove(i)
    last = {k: sp.Symbol('C%d' % (j + 1)) for j, k in enumerate(kept)}
    value = [found[i].subs(last, simultaneous=True) for i in range(len(d['fs']))]
    conds = [c for s in steps for c in s['answer'].conditions]
    return dict(kind='one by one', steps=steps, last=last, conditions=conds, value=sp.Tuple(*[tidy(z, x) for z in value]))


def coupled(d):
    """x' = p(t) (A z) with a constant matrix A: the same as a constant system in s, where ds = p dt."""
    x = d['x']
    if any(len(Ys) != 2 for Ys in d['Y']):
        raise NotThisKind('order')
    eqs = [to_sympy(e) for e in d['eqs']]
    tops, low = [Ys[1] for Ys in d['Y']], [Ys[0] for Ys in d['Y']]
    S = sp.solve(eqs, tops, dict=True)
    if len(S) != 1 or set(S[0]) != set(tops):
        raise NotThisKind('not explicit')
    R = [sp.expand(S[0][t]) for t in tops]
    J = sp.Matrix([[sp.diff(r, y) for y in low] for r in R])
    if J.has(*low) or any(sp.simplify(r - sum(J[i, j] * y for j, y in enumerate(low))) != 0 for i, r in enumerate(R)):
        raise NotThisKind('not linear')
    q = next((z for z in J if z.has(x)), None)
    if q is None:
        raise NotThisKind('constant')
    q = sp.Mul(*[t for t in sp.Mul.make_args(sp.factor(q)) if t.has(x)])
    A = (J / q).applyfunc(sp.simplify)
    if A.has(x):
        raise NotThisKind('not a common factor')
    s = sp.integrate(q, x)
    if s.has(sp.Integral):
        raise NotThisKind('integral')
    u = sp.Symbol('s', real=True)
    inner = dict(eqs=[t - sum(A[i, j] * y for j, y in enumerate(low)) for i, t in enumerate(tops)], x=u, Y=d['Y'], ics=[], fs=d['fs'], n=d['n'])
    r = linear(inner)
    K = r['constants']
    general = [z.subs(u, s) for z in r['value']]
    vals, eqs_ = choose(general, K, [(i, k, to_sympy(a), to_sympy(v)) for i, k, a, v in d['ics']], x)
    left = [k for k in K if k not in vals]
    name = {k: sp.Symbol('C%d' % (i + 1)) for i, k in enumerate(left)}
    value = [tidy(sp.sympify(z).subs(vals, simultaneous=True).subs(name, simultaneous=True), x) for z in general]
    return dict(kind='common factor', factor=q, s=s, u=u, inner=r, general=general, chosen=vals, equations=eqs_, value=sp.Tuple(*value))


WAYS = (('linear', lambda p: linear(p.data)), ('common factor', lambda p: coupled(p.data)), ('one by one', one_by_one))


def solve(p, seconds=20):
    """The first way that works."""
    for _, way in WAYS:
        try:
            with limit(seconds):
                return way(p)
        except (NotThisKind, TimeUp, sp.PolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError, KeyError, IndexError):
            continue
    raise NotThisKind('none of these')

"""Finding every real solution of one equation in one unknown, and matching the solutions with formulas.

scan(f, x)      the real solutions between -REACH and REACH, by looking for changes of sign, touching points and edges of the
                range where f is real. None when they cannot be listed (an interval of solutions, or too many).
families(...)   solutions of the form a + n b with a whole number n: is a number one of them?
solve(p)        formulas for all the real solutions: trigonometric equations (gr/trig.py), SymPy's answers with the other real
                branch of Lambert's W added, and plain numbers where no formula is found.
"""
import mpmath as mp
import sympy as sp

from .clock import TimeUp, limit
from .fns import to_sympy
from .numeric import CannotEvaluate, build

REACH = 50
MANY = 400
FAIL = (CannotEvaluate, ValueError, TypeError, ZeroDivisionError, OverflowError, ArithmeticError, mp.mp.NoConvergence)
COUNTERS = 'nkmjl'


def grid():
    with mp.workdps(45):                                  # a root at 6/25 exactly must be a root at higher precision too
        return _grid()


def _grid():
    out = {mp.mpf(i) / 25 for i in range(-25 * REACH, 25 * REACH + 1)}
    out |= {s * mp.mpf(10)**(-mp.mpf(k) / 8) for k in range(8, 40) for s in (1, -1)}          # close to 0
    out |= {s * REACH * mp.mpf(10)**(mp.mpf(k) / 60) for k in range(1, 60 * 4) for s in (1, -1)}      # far out, more coarsely
    return sorted(out)


def scan(f, x, env=None, seconds=6):
    """[(root, touching)] or None. f is a SymPy expression; env gives the values of its letters."""
    try:
        with limit(seconds), mp.workdps(18):
            return _scan(build(f), x, dict(env or {}))
    except (TimeUp,) + FAIL:
        return None


def _scan(F, x, env):
    def g(t):
        try:
            v = mp.mpmathify(F({**env, x: t}))
        except FAIL:
            return None
        if not mp.isfinite(v) or abs(mp.im(v)) > mp.mpf(10)**(6 - mp.mp.dps) * (1 + abs(v)):
            return None
        return mp.re(v)

    def deep(t):
        with mp.workdps(30):
            return g(t)
    X = grid()
    Y = [g(t) for t in X]
    extra = {}                                            # closer and closer to poles and to the edges of the real range
    for i in range(len(X) - 1):
        if (Y[i] is None) != (Y[i + 1] is None):
            a, b = (X[i + 1], X[i]) if Y[i] is None else (X[i], X[i + 1])
            j = i + 2 if Y[i] is None else i - 1
            if not 0 <= j < len(X) or Y[j] is None:
                continue                                  # a single point, as in x^x for negative x
            for _ in range(50):
                m = (a + b) / 2
                if g(m) is None:
                    b = m
                else:
                    a = m
            far = X[i + 1] if Y[i] is None else X[i]
            for k in range(1, 14):
                t = b + (far - b) * mp.mpf(3)**-k
                extra[t] = g(t)
    if extra:
        both = sorted({**dict(zip(X, Y)), **extra}.items())
        X, Y = [t for t, _ in both], [y for _, y in both]
    if all(y is None for y in Y):
        return None
    zeros = [y == 0 for y in Y]
    if any(zeros[i] and zeros[i + 1] and zeros[i + 2] for i in range(len(X) - 2)):
        return None                                       # zero on a whole interval
    out = []

    def add(r, touch):
        if all(abs(r - q) > mp.mpf('1e-7') * max(1, abs(r)) for q, _ in out):
            out.append((r, touch))
    size = lambda i: max([abs(Y[j]) for j in range(max(0, i - 2), min(len(Y), i + 3)) if Y[j] is not None] + [mp.mpf('1e-30')])
    for i, t in enumerate(X):
        if len(out) > MANY:
            return None
        y = Y[i]
        if y == 0:
            # a function that only dies away, such as e^x far to the left, is not zero there
            if (i == 0 or not zeros[i - 1]) and (i + 1 == len(X) or not zeros[i + 1]) and deep(t) is not None and abs(deep(t)) < mp.mpf('1e-25') * max(1, size(i)):
                add(t, False)
            elif 0 < i < len(X) - 1 and None not in (Y[i - 1], Y[i + 1]) and Y[i - 1] * Y[i + 1] < 0:
                r = bisect(g, X[i - 1], X[i + 1], Y[i - 1])
                if r is not None:
                    add(r, False)
            continue
        if i + 1 < len(X):
            z = Y[i + 1]
            if y is not None and z is not None and z != 0 and (y > 0) != (z > 0):
                r = bisect(g, t, X[i + 1], y)
                if r is not None:
                    add(r, False)
            elif (y is None) != (z is None) and (Y[i + 2] if y is None and i + 2 < len(X) else Y[i - 1] if i else None) is not None:              # the edge of the range where f is real
                a, b = (X[i + 1], t) if y is None else (t, X[i + 1])
                for _ in range(90):
                    m = (a + b) / 2
                    if g(m) is None:
                        b = m
                    else:
                        a = m
                w = g(a)
                if w is not None and abs(w) < mp.mpf('1e-7') * size(i) and (g(a + (a - b) * 2**20) or 1) != 0:
                    with mp.workdps(30):
                        near = [deep(a + (a - b) * mp.mpf(10)**k) for k in (2, 6, 10)]
                    if all(q is not None for q in near) and abs(near[0]) < mp.mpf('1e-6') * size(i):
                        c = mp.mpf(int(mp.nint(b * 10**6))) / 10**6
                        snap = abs(c - b) < mp.mpf('1e-12')
                        if not snap or deep(c) is not None:            # x^2 ln x has no value at 0
                            add(c if snap else b, True)
        if 0 < i < len(X) - 1 and None not in (Y[i - 1], y, Y[i + 1]) and 0 not in (Y[i - 1], Y[i + 1]):
            # close to a touching point y is like t^2 or |t|, so the nearest point is well below one of its neighbours
            if abs(y) <= abs(Y[i - 1]) and abs(y) <= abs(Y[i + 1]) and abs(y) < mp.mpf('0.4') * max(abs(Y[i - 1]), abs(Y[i + 1])) and (y > 0) == (Y[i - 1] > 0) == (Y[i + 1] > 0):
                a, b = X[i - 1], X[i + 1]                 # does it touch 0, or cross it twice between two points?
                with mp.workdps(30):
                    q = (mp.sqrt(5) - 1) / 2
                    for _ in range(120):
                        c, d = b - q * (b - a), a + q * (b - a)
                        u, v = g(c), g(d)
                        if u is None or v is None:
                            break
                        if (u > 0) != (y > 0) or (v > 0) != (y > 0):
                            m = c if (u > 0) != (y > 0) else d
                            for s, e, w in ((X[i - 1], m, Y[i - 1]), (m, X[i + 1], g(m))):
                                r = bisect(g, s, e, w)
                                if r is not None:
                                    add(r, False)
                            break
                        if abs(u) < abs(v):
                            b = d
                        else:
                            a = c
                    else:
                        m = (a + b) / 2
                        w = g(m)
                        if w is not None and abs(w) < mp.mpf('1e-22') * size(i):
                            r = mp.mpf(int(mp.nint(m * 10**8))) / 10**8
                            r = r if abs(r - m) < mp.mpf('1e-10') else m
                            h = mp.mpf('1e-12') * max(1, abs(r))           # near 0 at the point and on both sides: not a jump,
                            side = [g(q) for q in (r, r - h, r + h)]       # as floor(x) - 2x + 3 tends to 0 just left of 2 but is 1 there
                            if all(q is not None and abs(q) < mp.mpf('1e-9') * size(i) for q in side):
                                add(r, True)
    return sorted(out)


def bisect(g, a, b, ya):
    """The zero between a and b, or None when the sign changes at a pole or a jump."""
    with mp.workdps(32):
        start = abs(ya) if ya else mp.mpf(1)
        s = ya > 0
        for _ in range(110):
            m = (a + b) / 2
            y = g(m)
            if y is None:
                return None
            if y == 0:
                return m
            if (y > 0) == s:
                a = m
            else:
                b = m
        y = g((a + b) / 2)
        return (a + b) / 2 if y is not None and abs(y) < mp.mpf('1e-15') * max(1, start) else None


def counter(e, known):
    """The whole number n of an answer such as pi/6 + 2 pi n, or None."""
    free = [s for s in sp.sympify(e).free_symbols - set(known) if s.is_integer]
    return free[0] if len(free) == 1 else None


def new_counter(taken):
    names = {s.name for s in taken}
    return sp.Symbol(next(c for c in COUNTERS if c not in names), integer=True)


class Line:
    """One solution as numbers: a, or a + n b for every whole number n, or any other sequence such as 1/(pi n), n not 0.
    `curved` tells the last from the others. A sequence must run in one direction as n grows from its start, and as it falls."""

    def __init__(self, e, env, known):
        n = counter(e, known)
        F = build(sp.sympify(e))
        self.curved = bool(n) and sp.diff(e, n).has(n)
        self.n = n
        self.at = lambda k: mp.mpmathify(F({**env, n: mp.mpf(k)}))
        self.runs = [] if not n else [(1 if n.is_nonzero else 0, 1)] + ([(-1, -1)] if not n.is_nonnegative else [])        # from where, and which way
        with mp.workdps(30):
            if self.curved:
                self.a, self.b = self.at(self.runs[0][0]), None
            else:
                self.a = mp.mpmathify(F({**env, n: mp.mpf(0)} if n else env))
                self.b = self.at(1) - self.a if n else None

    def has(self, r, touch=False):
        return self.near(r, mp.mpf('1e-6' if touch else '1e-12') * max(1, abs(r)))

    def near(self, r, tol):
        """Is one of the numbers within tol of r?"""
        from .inside import fits
        with mp.workdps(30):
            if self.curved:
                return any(abs(self.at(k) - r) < tol for k in self.close(mp.re(r)))
            if self.b:
                k = mp.nint(mp.re((r - self.a) / self.b))
                return fits(self.n, k) and abs(r - self.a - k * self.b) < tol
            return abs(r - self.a) < tol

    def close(self, r):
        """The numbers n whose members lie next to r, in each direction."""
        out = []
        for k0, s in self.runs:
            h = lambda j: mp.re(self.at(k0 + s * j))
            up = h(1) > h(0)
            lo, hi = 0, 1
            while (h(hi) < r) == up and hi < 10**60:
                lo, hi = hi, 4 * hi
            while hi - lo > 1:
                m = (lo + hi) // 2
                lo, hi = (m, hi) if (h(m) < r) == up else (lo, m)
            out += [k0 + s * lo, k0 + s * hi]
        return out

    def count(self, lo, hi):
        """Roughly how many members lie between lo and hi."""
        if not self.n:
            return 1
        with mp.workdps(30):
            if not self.curved:
                return int((hi - lo) / abs(self.b)) + 1
            K, J = self.close(mp.mpf(lo)), self.close(mp.mpf(hi))
            return sum(abs(p - q) for p, q in zip(K[::2], J[::2]))

    def members(self, lo, hi, most=60):
        """Members between lo and hi, the first `most` of each direction."""
        if not self.n:
            return [mp.re(self.a)] if abs(mp.im(self.a)) < 1e-20 and lo <= mp.re(self.a) <= hi else []
        with mp.workdps(30):
            K = []
            for (k0, s), c in zip(self.runs, range(2)):
                start = [k for k in self.close((lo + hi) / 2) if (k - k0) * s >= 0] if self.curved else [int(mp.nint(mp.re(((lo + hi) / 2 - self.a) / self.b)))]
                for c in start[:1]:
                    K += [k for k in range(c - most, c + most + 1) if (k - k0) * s >= 0]
            V = [self.at(k) for k in dict.fromkeys(K)]
            return sorted(mp.re(v) for v in V if abs(mp.im(v)) < 1e-20 and lo <= mp.re(v) <= hi)


def missing(roots, values, env, known):
    """The numbers in roots that are none of the solutions in values."""
    L = [Line(v, env, known) for v in values]
    return sorted((r for r, touch in roots if not any(l.has(r, touch) for l in L)), key=abs)        # the one nearest to 0 first


# --- formulas

def variants(f, x):
    """The equation in shapes SymPy's solver may treat differently."""
    yield f
    ex = [t for t in f.atoms(sp.exp) if t.has(x)]
    for t in ex[:2]:
        yield sp.expand(f / t)
    if f.has(sp.log):
        yield sp.expand_log(f, force=True)
        logs = [t for t in f.atoms(sp.log) if t.has(x)]
        c = [sp.simplify(sp.expand(f).coeff(t)) for t in logs]
        if len(logs) == 1 and c[0] != 0:
            yield logs[0].args[0] - sp.exp(sp.simplify(-(sp.expand(f) - c[0] * logs[0]) / c[0]))
    num = sp.numer(sp.together(f))
    if num != f:
        yield num


def lambert(f, x):
    """p x + q + r e^(s x) = 0, also after dividing by an exponential or undoing a logarithm: dict(p, q, r, s, z, shape), or None."""
    for g in variants(f, x):
        g = sp.expand(g, power_exp=True)
        ex = [t for t in g.atoms(sp.exp, sp.Pow) if t.as_base_exp()[1].has(x) and not t.as_base_exp()[0].has(x)]
        if len(ex) != 1:
            continue
        b, k = ex[0].as_base_exp()
        s = sp.diff(k, x) * sp.log(b)
        if s.has(x) or k.subs(x, 0) != 0:
            continue
        r = g.coeff(ex[0])
        rest = sp.expand(g - r * ex[0])
        if r.has(x) or rest.has(ex[0]) or not rest.is_polynomial(x) or sp.degree(rest, x) != 1:
            continue
        p, q = rest.coeff(x), rest.subs(x, 0)
        z = sp.simplify(s * r / p * sp.exp(-s * q / p))
        return dict(p=p, q=q, r=r, s=s, z=z, shape=g, first=sp.simplify(-q / p))
    return None


def branches(e):
    """The formula, and the same with other real branches of W and other signs of its roots."""
    out = [e]
    W = list(e.atoms(sp.LambertW))
    if len(W) == 1:
        z = W[0].args[0]
        for q in {z, -z} if any(t.exp == sp.S.Half for t in z.atoms(sp.Pow)) else {z}:
            for k in (0, -1):
                out.append(e.subs(W[0], sp.LambertW(q, k) if k else sp.LambertW(q)))
    return out


def plain(r):
    """The number r as a fraction or a multiple of pi, if it is clearly one."""
    with mp.workdps(30):
        for unit, u in ((sp.Integer(1), mp.mpf(1)), (sp.pi, +mp.pi)):
            q = sp.Rational(str(mp.nstr(r / u, 28))).limit_denominator(120)
            if abs(mp.mpf(int(q.p)) / int(q.q) * u - r) < mp.mpf('1e-18') * max(1, abs(r)):
                return q * unit
    return None


def formulas(f, x, seconds=10):
    S = []
    w = lambert(f, x)
    if w:
        S = [w['first'] - W / w['s'] for W in (sp.LambertW(w['z']), sp.LambertW(w['z'], -1))]
    try:
        with limit(seconds):
            for g in variants(f, x):
                try:
                    with limit(5):
                        got = sp.solve(g, x)
                except (TimeUp, Exception):
                    continue
                for s in got:
                    if isinstance(s, sp.Expr) and not s.has(x):
                        S += [b for b in branches(s) if b not in S]
    except TimeUp:
        pass
    return S


def match(f, x, roots):
    """[(formula or number, exact?)] for each root."""
    from .present import weight
    out, S = [], None
    for r, touch in roots:
        v = plain(r)
        if v is not None and sp.simplify(f.subs(x, v)) != 0:
            v = None
        if v is None:
            if S is None:
                S = []
                for s in formulas(f, x):
                    try:
                        S.append((s, Line(s, {}, ())))
                    except FAIL:
                        continue
            hits = [s for s, l in S if l.has(r, touch)]
            v = min(hits, key=lambda s: weight(s) + 10 * s.has(sp.I)) if hits else None
            if v is not None and v.has(sp.I):
                v = None
        out.append((v, True) if v is not None else (sp.Float(mp.nstr(r, 30), 30), False))
    return out


def solve(p):
    """[(set of solutions, steps)] for one equation in one unknown."""
    from . import inside, trig
    d = p.data
    x, f = d['xs'][0], to_sympy(d['eqs'][0])
    if f.is_polynomial(x):
        r = polynomial(f, x) if not p.letters and sp.degree(f, x) > 4 else None
        return [r] if r else []
    factors = [q.base if q.is_Pow and q.exp.is_positive else q for q in sp.Mul.make_args(sp.factor(f))] if f.has(sp.sin, sp.cos, sp.tan) else [f]
    factors = [q for q in factors if q.has(x) and not isinstance(q, sp.exp) and not (q.is_Pow and q.exp.is_negative)]
    sols, why = [], []
    n = new_counter(set(p.letters) | {x})
    places = inside.holes(f, d.get('gone', ()), x)
    try:
        whole = inside.without(trig.solve(f, x, n)['solutions'], places, set(p.letters) | {x})
        return [(sp.FiniteSet(*whole), [])] if whole else []
    except trig.NotThisKind:
        whole = periodic(f, x, n) if not p.letters else None
        if whole:
            return [whole]
    for q in factors:
        try:
            T = trig.solve(q, x, n)
            sols += T['solutions']
            continue
        except trig.NotThisKind:
            pass
        try:
            sols += inside.solve(q, x, n)['solutions']
            continue
        except trig.NotThisKind:
            pass
        if q.free_symbols != {x}:
            return []
        if not why and len(factors) == 1 and any(t.args[0].subs(x, 0).has(sp.zoo, sp.oo, sp.nan) for t in q.atoms(sp.sin, sp.cos, sp.tan, sp.cot)):
            got = crowding(q, x)                              # sin(1/x) = x: without end towards 0
            if got:
                try:
                    return [(sp.FiniteSet(*inside.without(got[0], places, {x})), got[1])]
                except trig.NotThisKind:
                    return []
        R = scan(q, x)
        if R is None and len(factors) == 1 and not p.letters and q.has(sp.sin, sp.cos):
            return []
        if R == [] and len(factors) > 1:
            continue
        if not R:
            return []
        if any(abs(r) > .9 * REACH for r, _ in R):                # no end in sight: those closest to 0
            L = next((L for L in (20, 10, 5, 2) if 0 < sum(abs(r) < L for r, _ in R) <= 14), None)
            if L is None or why:
                return []
            R, why = [(r, t) for r, t in R if abs(r) < L], [PART % (L, L)]
        if len(R) > 60:
            return []
        M = match(q, x, R) if len(R) <= 14 else [(v, True) if (v := plain(r)) is not None and sp.simplify(q.subs(x, v)) == 0 else (sp.Float(mp.nstr(r, 30), 30), False) for r, _ in R]
        sols += [v for v, _ in M]
        if not all(e for _, e in M):
            why.append(NUMBERS)
    try:
        sols = inside.without(sols, places, set(p.letters) | {x})
    except trig.NotThisKind:
        return []
    if why and any(counter(s, set(p.letters) | {x}) for s in sols) and why[0] != NUMBERS:
        return []
    lines = [(s, Line(s, {}, ())) for s in sols if not p.letters and counter(s, ())]
    out = []
    for s in sols:
        if s not in out and not (not p.letters and counter(s, ()) is None and any(l.has(build(s)({})) for _, l in lines)):
            out.append(s)
    return [(sp.FiniteSet(*out), why)] if out else []


def crowding(f, x):
    """(solutions, steps) when the solutions crowd towards 0: with x = 1/t they lie apart, and those with the smallest t are listed."""
    t = sp.Dummy('t', real=True)
    R = scan(sp.simplify(f.subs(x, 1 / t)), t)
    if not R or not any(abs(r) > .9 * REACH for r, _ in R):
        return None
    T = next((T for T in (20, 10, 5, 2) if 0 < sum(abs(r) < T for r, _ in R) <= 14), None)
    if T is None:
        return None
    M = match(f, x, [(1 / r, touch) for r, touch in R if 0 < abs(r) < T])
    return [v for v, _ in M], [CROWD % T] + ([] if all(e for _, e in M) else [NUMBERS])


def polynomial(f, x):
    """All roots of a polynomial without letters: formulas from its factors where there are any, numbers for the rest."""
    out, why = [], []
    for g, _ in sp.factor_list(f, x)[1]:
        q = sp.Poly(g, x)
        if not all(c.is_number for c in q.all_coeffs()):
            return None
        S = sp.roots(q, cubics=False, quartics=False)
        if sum(S.values()) == q.degree():
            out += list(S)
            continue
        with mp.workdps(40):
            for z in mp.polyroots([mp.mpf(str(sp.N(c, 40))) for c in q.all_coeffs()], maxsteps=400, extraprec=300):
                re, im = sp.Float(mp.nstr(mp.re(z), 30), 30), sp.Float(mp.nstr(mp.im(z), 30), 30)
                out.append(re if abs(mp.im(z)) < mp.mpf('1e-25') else sp.I * im if abs(mp.re(z)) < mp.mpf('1e-25') else re + sp.I * im)
        why = [NUMBERS]
    return sp.FiniteSet(*out), why


def system(p):
    """Numbers for a system of equations without letters, when the engines find no formulas: (set, steps) or None."""
    from .rootsystem import eliminate, newton
    xs, E = p.data['xs'], [to_sympy(e) for e in p.data['eqs']]
    if p.letters or not 2 <= len(xs) <= 3:
        return None
    with mp.workdps(40):
        num, den = zip(*[sp.fraction(sp.together(e)) for e in E])
        if all(q.is_polynomial(*xs) for q in num):
            R = eliminate([sp.expand(q) for q in num], xs, [build(e) for e in E], [build(q) for q in den])
        else:
            R = newton(E, xs)
            F, J = [build(e) for e in E], [[build(sp.diff(e, x)) for x in xs] for e in E]
            for r in R:                                   # the last digits
                for _ in range(4):
                    at = dict(zip(xs, r))
                    h = mp.lu_solve(mp.matrix([[g(at) for g in row] for row in J]), mp.matrix([g(at) for g in F]))
                    r[:] = [a - b for a, b in zip(r, h)]
    if not R or len(R) > 24:
        return None

    def one(z):
        if abs(mp.im(z)) > mp.mpf('1e-25'):
            return sp.Float(mp.nstr(mp.re(z), 30), 30) + sp.I * sp.Float(mp.nstr(mp.im(z), 30), 30)
        v = plain(mp.re(z))
        return v if v is not None else sp.Float(mp.nstr(mp.re(z), 30), 30)
    S = [sp.Tuple(*[one(z) for z in r]) for r in R]
    return sp.FiniteSet(*S), [NUMBERS] if any(s.has(sp.Float) for s in S) else []


def periodic(f, x, n):
    """Numbers in one period, when there is no formula: (set, steps)."""
    from . import trig
    try:
        t, _ = trig.angle(f, x)
    except trig.NotThisKind:
        return None
    if f.subs({q: 1 for q in f.atoms(*trig.TRIG)}).has(x):
        return None
    T = sp.simplify(2 * sp.pi / sp.Abs(sp.diff(t, x)))
    top = mp.mpf(str(sp.N(T, 25)))
    R = scan(f, x)
    if not R or top > REACH:
        return None
    with mp.workdps(25):
        R = [r for r, _ in R if -mp.mpf('1e-9') <= r < top - mp.mpf('1e-9')]
    F = [(plain(r), r) for r in R]
    if not F or len(F) > 12:
        return None
    if all(v is not None for v, _ in F):
        return sp.FiniteSet(*[a + U * n for a, U in trig.merged([(v, T) for v, _ in F])]), []
    return sp.FiniteSet(*[(v if v is not None else sp.Float(mp.nstr(r, 30), 30)) + T * n for v, r in F]), [NUMBERS]


PART = 'Only the solutions between −%d and %d are listed: there are more further out'
CROWD = 'Only the solutions with |x| > 1/%d are listed: closer to 0 there are more, without end'
NUMBERS = 'No formula was found for the decimal numbers: they were calculated'

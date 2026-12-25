"""Ordinary differential equations:   dsolve(y'' + y = 0, y(x))   or   dsolve(y' = x*y, y(x), y(0)=1).

The answer is y as an expression in x and the constants C1, C2, ..., or several such expressions (one per branch).
Checked by putting it into the equation at sample points, with numerical derivatives, and by the initial conditions.
A general solution must have as many independent constants as the order of the equation.
Second check: the equation is solved numerically (mpmath's Taylor method) from values taken from the answer.
"""
import random
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import CannotEvaluate, build, cond
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, settle, split_conditions
from ..sample import aimed, rounds, values
from .integral import FAIL, _commas, _conditions, _num

DPS = 30
BASE = 8000                       # y, y', y'' are read as y_8000, y_8001, y_8002


def holder(name, k):
    return '%s_%d' % (name, BASE + k)


def translate(t, f, x):
    """The equation's text with y, y', y'', y(x), diff(y, x, n) replaced by plain letters."""
    F, X = re.escape(f), re.escape(x)
    t = re.sub(r'(?<![A-Za-z_\d.])(\d+(?:\.\d+)?)(?=%s(?![A-Za-z_0-9]))' % F, r'\1*', t)                  # 2y is 2*y
    t = re.sub(r'\bdiff\(\s*%s(?:\(\s*%s\s*\))?\s*,\s*%s\s*(?:,\s*(\d+)\s*)?\)' % (F, X, X), lambda m: holder(f, int(m[1] or 1)), t)
    t = re.sub(r"(?<![A-Za-z_])%s\s*('+)(?:\(\s*%s\s*\))?" % (F, X), lambda m: holder(f, len(m[1])), t)
    t = re.sub(r'(?<![A-Za-z_])%s\s*\(\s*%s\s*\)' % (F, X), holder(f, 0), t)
    t = re.sub(r'(?<![A-Za-z_0-9])%s(?![A-Za-z_0-9(])' % F, holder(f, 0), t)
    return t


def equation(t):
    sides = t.split('=')
    if len(sides) > 2:
        raise Bad('one = per equation, please')
    L = plain.read(sides[0])
    R = plain.read(sides[1]) if len(sides) == 2 else sp.Integer(0)
    return L, R


def read(t):
    body, words = split_conditions(t)
    if is_latex(body):
        return None
    m = re.match(r'\s*(dsolve|ode)\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m:
        return None
    P = _commas(m[2])
    if P[0].lstrip()[:1] in '[{' or re.match(r"\s*[A-Za-z]\s*'[^=]*=\s*\[\s*\[", P[0]):
        return None                              # a system: gr/types/odes.py
    if len(P) == 1:
        P.append('y(x)')
    g = re.fullmatch(r'\s*([A-Za-z])\s*\(\s*([A-Za-z])\s*\)\s*', P[1])
    if not g:
        raise Bad('please type dsolve(equation, y(x)), with the unknown function and its variable, then any initial conditions')
    f, x = g[1], g[2]
    if f == x:
        raise Bad('the function and its variable must be different letters')
    ics_text = []
    for q in P[2:]:
        q = q.strip()
        if q[:1] in '[{' and q[-1:] in ']}':
            ics_text += _commas(q[1:-1])
        else:
            ics_text.append(q)
    L, R = equation(translate(P[0], f, x))
    X = sp.Symbol(x)
    Y = [sp.Symbol(holder(f, k)) for k in range(10)]
    eq = L - R
    order = max([k for k in range(10) if Y[k] in eq.free_symbols], default=-1)
    if order < 1:
        raise Bad('the equation has no derivative of %s' % f)
    if order > 6:
        raise Bad('equations up to order 6, please')
    if any(s.name.startswith(f + '_') and s not in Y for s in eq.free_symbols):
        raise Bad('cannot read the equation')
    ics = []
    for q in ics_text:
        c = re.fullmatch(r"\s*%s\s*('*)\s*\((.+?)\)\s*=\s*(.+)" % re.escape(f), q)
        if not c:
            raise Bad('cannot read the initial condition %s; type it like %s(0)=1 or %s\'(0)=2' % (q, f, f))
        k = len(c[1])
        if k >= order:
            raise Bad('an initial condition may give %s and its derivatives up to order %d' % (f, order - 1))
        ics.append((k, plain.read(c[2]), plain.read(c[3])))
    if len({(k, a) for k, a, _ in ics}) != len(ics):
        raise Bad('an initial condition is given twice')
    if len(ics) > order:
        raise Bad('too many initial conditions')
    cs, whole = _conditions(words)
    from ..numsolve import span
    cs, reach = span(cs, X)
    parts = [eq] + [a + v for _, a, v in ics] + [c.lhs + c.rhs for c in cs]
    new, assumed, _ = settle([e.subs({y: 1 for y in Y}) for e in parts], list(cs), set(whole), X)
    XR = sp.Symbol(x, real=True)
    S = {**new, X: XR}
    fix = lambda e: e.xreplace(S)
    data = dict(eq=fix(eq), L=fix(L), R=fix(R), x=XR, Y=Y[:order + 1], n=order, f=f,
                ics=[(k, fix(a), fix(v)) for k, a, v in ics])
    if reach:
        data['span'] = reach
    return Problem('ode', t, data, [new[k] for k in sorted(new, key=str)],
                   [type(c)(fix(c.lhs), fix(c.rhs), evaluate=False) for c in cs], assumed)


def pretty(p, e):
    """y_8002 -> y'' for display."""
    d = p.data
    return e.xreplace({y: sp.Symbol(d['f'] + "'" * k if k else d['f']) for k, y in enumerate(d['Y'])})


def show(p):
    d = p.data
    def L(e):
        """The highest derivative first: y'' + 3 y' + 2 y."""
        order = lambda t: max([k for k, y in enumerate(d['Y']) if t.has(y)] or [-1])
        out = ''
        for t in sorted(e.as_ordered_terms(), key=order, reverse=True) if e.is_Add and order(e) > 0 else [e]:
            z = sp.latex(pretty(p, t), ln_notation=True)
            out += z if not out else ' - ' + z[1:].lstrip() if z.startswith('-') else ' + ' + z
        return out
    s = '%s = %s' % (L(d['L']), L(d['R']))
    for k, a, v in d['ics']:
        s += r',\quad %s%s(%s) = %s' % (d['f'], "'" * k, sp.latex(a), sp.latex(v))
    return s


def function(p):
    """The unknown as a SymPy function of x, and the equation written with it."""
    d = p.data
    y = sp.Function(d['f'])(d['x'])
    return y, d['eq'].xreplace({Y: y.diff(d['x'], k) if k else y for k, Y in enumerate(d['Y'])})


def constants(e):
    return sorted((s for s in e.free_symbols if re.fullmatch(r'C_?\d+', s.name)), key=lambda s: int(re.sub(r'\D', '', s.name)))


def of_branches(B):
    """The constants of all branches together (not of their sum: +r and -r would cancel)."""
    return sorted({c for b in B for c in constants(b)}, key=lambda s: int(re.sub(r'\D', '', s.name)))


def branches(v):
    return list(v.args) if isinstance(v, sp.FiniteSet) else [v]


class Checker:
    NEEDED = 3

    def __init__(self, p, seed=7, seconds=12):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.conds = p.conditions + p.assumed
        self.ints = {s for s in p.letters if s.is_integer}
        self.done, self.trouble, self.divergent = [], [], 0
        from ..odemore import conditions
        self.left = conditions(p.data)                    # boundary values that do not fix every constant
        self.eq = build(p.data['eq'])
        self.size = [build(t) for t in sp.Add.make_args(sp.expand(p.data['eq']))]

    def prepare(self, n=3):
        if self.left and self.left['kind'] == 'none' and not self.trouble:
            self.trouble.append('no solution meets all the conditions')
        return []

    def letters(self, C):
        """Sample values of the letters and of the constants."""
        for _ in range(40):
            v = values(self.p.letters, self.conds, self.rng, whole=self.ints) if self.p.letters else {}
            if v is None:
                return
            yield v, self.numbers(v, C)

    def numbers(self, v, C):
        n = _num(v)
        for c in C:
            n[c] = mp.mpf(self.rng.choice([-1, 1]) * self.rng.randint(25, 150)) / 100
        return n

    def where(self, n, wide=False):
        """A sample point for x: near the initial point when there is one."""
        ics = self.p.data['ics']
        if ics:
            a = mp.mpmathify(build(ics[0][1])(n))
            return a + mp.mpf(self.rng.randint(-80, 80)) / 100
        return mp.mpf(self.rng.randint(-250 if wide else 20, 250)) / 100

    def holds(self, n, x0):
        """The answer's own conditions, at x0 and close to it."""
        x = self.p.data['x']
        return all(t({**n, x: x0 + h}) for t in self.tests for h in (mp.mpf('-0.01'), mp.mpf('0.01')))

    def derivs(self, e, n, x0, upto):
        x = self.p.data['x']
        F = build(e)
        g = lambda t: F({**n, x: t})
        return [g(x0)] + [mp.diff(g, x0, k) for k in range(1, upto + 1)]

    def residual(self, e, n, x0):
        d = self.p.data
        D = self.derivs(e, n, x0, d['n'])
        if not all(mp.isfinite(z) for z in D):
            return None
        point = {**n, d['x']: x0, **{Y: D[k] for k, Y in enumerate(d['Y'])}}
        r = self.eq(point)
        scale = sum(abs(t(point)) for t in self.size) or 1
        if not mp.isfinite(r):
            return None
        return abs(r) / scale

    def check(self, ans, quick=False):
        d = self.p.data
        self.answer = ans.value
        self.tests = [cond(c) for c in ans.conditions]             # where the answer claims to hold
        if isinstance(ans.value, sp.Eq):
            return self.implicit(ans.value, quick)
        B = branches(ans.value)
        if any(b.has(sp.Derivative, sp.Integral, sp.Function(d['f'])) for b in B):
            return Verdict('no', 'the answer is not explicit')
        want = d['n'] - (self.left['rank'] if self.left else len(d['ics']))
        for b in B:
            C = constants(b)
            if len(C) != want and self.left:
                return Verdict('no', 'infinitely many solutions meet the conditions' if self.left['kind'] == 'many' else 'no solution meets all the conditions')
            if len(C) != want:
                return Verdict('no', 'the answer has %d constant%s, but %d %s needed' % (len(C), '' if len(C) == 1 else 's', want,
                                                                                         'is' if want == 1 else 'are'))
        good, need = [], 1 if quick else self.NEEDED
        C = of_branches(B)
        more = lambda: [] if quick or not self.p.letters else (
            (v, self.numbers(v, C)) for v in aimed(self.p.letters, self.conds, self.rng, self.ints, good))
        for (v, n), late in rounds(self.letters(C), good, need, more):
            worst, tried = mp.mpf(0), 0
            try:
                with mp.workdps(DPS), limit(2 if late else 8):
                    for b in B:
                        for _ in range(40 if self.tests else 6):
                            x0 = self.where(n)
                            if not self.holds(n, x0):
                                continue
                            try:
                                r = self.residual(b, n, x0)
                            except FAIL:
                                continue
                            if r is not None:
                                break
                        else:
                            raise CannotEvaluate('no point where the answer is defined')
                        worst = max(worst, r)
                        for k, a, val in d['ics']:
                            a_, want_ = mp.mpmathify(build(a)(n)), mp.mpmathify(build(val)(n))
                            got = self.derivs(b, n, a_, k)[k]
                            if abs(got - want_) > mp.mpf('1e-10') * max(1, abs(want_)):
                                return Verdict('wrong', 'the answer does not meet the initial condition %s%s(%s) = %s' % (
                                    d['f'], "'" * k, a, val), good)
                        tried += 1
            except TimeUp:
                continue
            except FAIL:
                continue
            if worst > mp.mpf('1e-12'):
                return Verdict('wrong', 'the answer does not satisfy the equation', good + [(v, 0, worst)])
            good.append((v, 0, worst))
        if len(good) < need:
            return Verdict('no', 'the answer could not be put into the equation at enough points', good)
        if want == d['n'] and want and not self.independent(B, C):
            return Verdict('no', 'the constants of the answer are not independent', good)
        return Verdict('yes', '', good)

    def on_curve(self, G, n, x0, starts):
        """A real y with G(x0, y) = 0, by Newton's method from each start, or None."""
        d = self.p.data
        g = build(G)
        f = lambda t: g({**n, d['x']: x0, d['Y'][0]: t})
        for y0 in starts:
            try:
                y = mp.findroot(f, mp.mpf(y0))
            except (ValueError, ZeroDivisionError, OverflowError, TypeError):
                continue
            if mp.isfinite(y) and abs(mp.im(y)) < mp.mpf('1e-25') * max(1, abs(y)):
                y = mp.re(y)
                if abs(f(y)) < mp.mpf('1e-25') * max(1, *(abs(build(t)({**n, d['x']: x0, d['Y'][0]: y})) for t in sp.Add.make_args(G))):
                    return y
        return None

    def implicit(self, e, quick=False):
        """An answer F(x, y) = C to an equation of first order: at points of the curve, the slope -F_x/F_y satisfies the
        equation, and the curve passes through the starting point."""
        d = self.p.data
        if d['n'] > 3:
            return Verdict('no', 'an implicit answer to an equation of order %d is not checked' % d['n'])
        x, Y0 = d['x'], d['Y'][0]
        G = e.lhs - e.rhs
        if G.has(sp.Derivative, sp.Integral, sp.Function(d['f'])) or Y0 not in G.free_symbols:
            return Verdict('no', 'the answer is not an equation in %s and %s' % (x, d['f']))
        C, want = constants(G), d['n'] - len(d['ics'])
        if len(C) != want:
            return Verdict('no', 'the answer has %d constant%s, but %d %s needed' % (len(C), '' if len(C) == 1 else 's', want, 'is' if want == 1 else 'are'))
        try:
            with limit(10):
                Ds = implicit_derivatives(G, x, Y0, d['n'])           # y', y'', ... along the curve, as functions of x and y
        except TimeUp:
            return Verdict('no', 'the derivatives of the implicit answer took too long')
        DB = [build(q) for q in Ds]
        start = {a: v for k, a, v in d['ics'] if k == 0}
        good, need = [], 1 if quick else self.NEEDED
        for v, n in self.letters(C):
            try:
                with mp.workdps(DPS), limit(8):
                    for k, a, val in d['ics']:                    # the curve passes through the starting point, with the slopes given
                        a_, v_ = mp.mpmathify(build(a)(n)), mp.mpmathify(build(val)(n))
                        if k == 0:
                            at_ = {**n, x: a_, Y0: v_}
                            scale = max([abs(build(t)(at_)) for t in sp.Add.make_args(G)] + [1])
                            got, want_ = build(G)(at_), 0
                        elif a in start:
                            got, want_ = DB[k - 1]({**n, x: a_, Y0: mp.mpmathify(build(start[a])(n))}), v_
                            scale = max(1, abs(v_))
                        else:
                            continue
                        if not mp.isfinite(got) or abs(got - want_) > mp.mpf('1e-10') * scale:
                            return Verdict('wrong', 'the answer does not meet the initial condition %s%s(%s) = %s' % (d['f'], "'" * k, a, val), good)
                    for i in range(30):
                        x0 = self.where(n) if i % 3 == 0 or d['ics'] else mp.mpf(self.rng.randint(-800, 800)) / 100   # ln(x - 3) is real beyond 3
                        y0 = self.on_curve(G, n, x0, ([mp.mpmathify(build(start[ics0])(n))] if (ics0 := next(iter(start), None)) is not None else [])
                                           + [self.rng.uniform(-3, 3) for _ in range(6)])
                        if y0 is None:
                            continue
                        ds = [q({**n, x: x0, Y0: y0}) for q in DB]
                        if not all(mp.isfinite(z) and abs(mp.im(z)) <= mp.mpf('1e-25') * max(1, abs(z)) for z in ds):
                            continue
                        point = {**n, x: x0, Y0: y0, **{d['Y'][k + 1]: mp.re(z) for k, z in enumerate(ds)}}
                        r = self.eq(point)
                        scale = sum(abs(t(point)) for t in self.size) or 1
                        if not mp.isfinite(r):
                            continue
                        r = abs(r) / scale
                        if r > mp.mpf('1e-12'):
                            return Verdict('wrong', 'the answer does not satisfy the equation', good + [(v, 0, r)])
                        good.append((v, 0, r))
                        self.curve = getattr(self, 'curve', []) + [(n, x0, y0)]
                        break
            except TimeUp:
                continue
            except FAIL:
                continue
            if len(good) >= need:
                break
        if len(good) < need:
            return Verdict('no', 'too few points of the curve were found', good)
        return Verdict('yes', '', good)

    def confirm_implicit(self, verdict, seconds=3):
        """From a point of the curve, solve the equation numerically a little way on: the curve must still hold there."""
        d = self.p.data
        if d['n'] != 1:
            return verdict
        x, Y0, Y1 = d['x'], d['Y'][0], d['Y'][1]
        G = self.answer.lhs - self.answer.rhs
        try:
            with limit(3):
                tops = sp.solve(d['eq'], Y1)
        except (TimeUp, Exception):
            return verdict
        slope = build(-sp.diff(G, x) / sp.diff(G, Y0))
        for n, x0, y0 in getattr(self, 'curve', [])[:4]:
            try:
                with limit(seconds), mp.workdps(20):
                    s0 = mp.re(slope({**n, x: x0, Y0: y0}))
                    F = [build(t) for t in tops]
                    F = [q for q in F if abs(q({**n, x: x0, Y0: y0}) - s0) < 1e-8 * max(1, abs(s0))]
                    if not F:
                        continue
                    sol = mp.odefun(lambda t, u: F[0]({**n, x: t, Y0: u}), x0, y0)
                    x1 = x0 + mp.mpf('0.2')
                    y1 = sol(x1)
                    at_ = {**n, x: x1, Y0: y1}
                    scale = max([abs(build(t)(at_)) for t in sp.Add.make_args(G)] + [1])
                    if abs(build(G)(at_) - build(G)({**n, x: x0, Y0: y0})) > mp.mpf('1e-8') * scale:
                        verdict.level, verdict.reason = 'no', 'the numerical solution of the equation leaves the curve'
                        return verdict
                    verdict.level, verdict.second = 'twice', 'solving the equation numerically from a point of the curve'
                    return verdict
            except (TimeUp,) + FAIL:
                continue
        return verdict

    def independent(self, B, C):
        """The values y, y', ..., y^(n-1) at a point change independently with the constants (a Jacobian of full rank)."""
        d = self.p.data
        for v, n in self.letters(C):
            try:
                with mp.workdps(DPS), limit(8):
                    b = B[0]
                    x0 = self.where(n)
                    J = mp.matrix(d['n'], d['n'])
                    for j, c in enumerate(C[:d['n']]):
                        D = self.derivs(sp.diff(b, c), n, x0, d['n'] - 1)
                        for i in range(d['n']):
                            J[i, j] = D[i]
                    scale = max(abs(J[i, j]) for i in range(d['n']) for j in range(d['n'])) or 1
                    return abs(mp.det(J)) > mp.mpf('1e-15') * scale ** d['n']
            except (TimeUp,) + FAIL:
                continue
        return True                         # could not be tested: the residual check stands

    def confirm(self, verdict, seconds=3):
        """Solve the equation numerically from values taken from the answer, and compare a little further on."""
        if isinstance(self.answer, sp.Eq):
            return self.confirm_implicit(verdict, seconds)
        d = self.p.data
        Yn = d['Y'][-1]
        try:
            with limit(3):
                tops = sp.solve(d['eq'], Yn)
        except (TimeUp, Exception):
            return verdict
        if not tops:
            return verdict
        B = branches(self.answer)
        C = of_branches(B)
        for i, (v, n) in enumerate(self.letters(C)):
            try:
                with limit(seconds), mp.workdps(20):
                    ok, skip = 0, False
                    for b in B:
                        x0 = self.where(n, wide=i % 2 == 1)
                        if not (self.holds(n, x0) and self.holds(n, x0 + mp.mpf('0.4'))):
                            skip = True
                            break
                        D = self.derivs(b, n, x0, d['n'])
                        if not all(mp.isfinite(z) and abs(mp.im(z)) < 1e-15 for z in D):
                            skip = True                # not real here: try other values
                            break
                        D = [mp.re(z) for z in D]
                        point = {**n, d['x']: x0, **{Y: D[k] for k, Y in enumerate(d['Y'][:-1])}}
                        F = min((build(t) for t in tops), key=lambda T: abs(T(point) - D[-1]))
                        if abs(F(point) - D[-1]) > 1e-8 * max(1, abs(D[-1])):
                            break

                        def rhs(t, ys, F=F):
                            q = {**n, d['x']: t, **{Y: ys[k] for k, Y in enumerate(d['Y'][:-1])}}
                            return list(ys[1:]) + [F(q)]
                        sol = mp.odefun(rhs, x0, D[:-1])
                        x1 = x0 + mp.mpf('0.4')
                        want = sol(x1)[0]
                        got = build(b)({**n, d['x']: x1})
                        if not mp.isfinite(got) or abs(want - got) > 1e-8 * max(1, abs(want)):
                            verdict.level, verdict.reason = 'no', 'the numerical solution of the equation disagrees'
                            return verdict
                        ok += 1
                    if ok == len(B):
                        verdict.level, verdict.second = 'twice', 'solving the equation numerically from values of the answer'
                        return verdict
                    if skip:
                        continue
            except (TimeUp,) + FAIL:
                continue
            return verdict
        return verdict


def implicit_derivatives(G, x, Y, n):
    """y', y'', ... up to order n for the curve G(x, y) = 0, by implicit differentiation, as functions of x and y."""
    y1 = sp.cancel(-sp.diff(G, x) / sp.diff(G, Y))
    out, cur = [y1], y1
    for _ in range(n - 1):
        cur = sp.cancel(sp.diff(cur, x) + sp.diff(cur, Y) * y1)
        out.append(cur)
    return out


def describe(p, a, v):
    d = p.data
    out = dict(noun='solution', found='Found')
    if a is not None and isinstance(a.value, sp.Eq):           # F(x, y) = C
        e = pretty(p, a.value)
        out['statement'] = r'%s\quad\Longrightarrow\quad %s = %s' % (show(p), sp.latex(e.lhs, ln_notation=True), sp.latex(e.rhs, ln_notation=True))
        out['note'] = 'The solution is given implicitly, as an equation in %s and %s%s.' % (sp.latex(d['x']), d['f'], '; C is an arbitrary constant' if constants(a.value.lhs - a.value.rhs) else '')
        a = None
    if a is not None:
        B = branches(a.value)
        y = r'%s\left(%s\right)' % (d['f'], sp.latex(d['x']))
        out['statement'] = r'%s\quad\Longrightarrow\quad %s' % (show(p), r',\quad '.join('%s = %s' % (y, sp.latex(b, ln_notation=True)) for b in B))
        if of_branches(B):
            out['note'] = 'The C’s are arbitrary constants.'
        from ..odemore import conditions, lost, others, period
        tex = lambda e: sp.latex(e, ln_notation=True)
        more = []
        if d['ics']:
            b = conditions(d)
            if b and b['kind'] == 'many':
                out['note'] = 'The conditions do not fix the solution: there are infinitely many, one for each value of %s.' % ' and '.join(str(c) for c in of_branches(B))
            loose, rest = others(p, a.value) if not b else (False, [])
            if rest:
                more.append('The starting value does not fix the solution. It is also met by ' + ' and by '.join(
                    '$%s = %s$%s' % (y, tex(z), ' (for $%s$)' % tex(c) if c is not None else '') for z, c in rest) + '. Solutions can also be joined together from these.')
            elif loose:
                more.append('The starting value may not fix the solution, because the slope changes infinitely fast with $%s$ there.' % d['f'])
        else:
            rest = lost(p, a.value)
            try:
                T = period(p)
            except Exception:
                T = None
            if T:
                rest = [z for i, z in enumerate(rest) if not any(sp.simplify((z - w) / T).is_integer for w in rest[:i])]
            if rest:
                more.append(('The solution%s $%s$ %s not among these.' % ('s' if len(rest) > 1 else '', ',\\ '.join('%s = %s' % (y, tex(z)) for z in rest), 'are' if len(rest) > 1 else 'is')))
                out['statement'] += r'\quad\text{and}\quad ' + r',\quad '.join('%s = %s' % (y, tex(z)) for z in rest)
            if T:
                more.append('Adding any whole multiple of $%s$ to a solution gives another one.' % tex(T))
            e = p.data['eq']
            if d['n'] > 1 and any(sp.simplify(sp.diff(e, u, w)) != 0 for u in d['Y'] for w in d['Y']):
                more.append('A nonlinear equation of this order can have further solutions that no choice of the constants gives.')
        if more:
            out['more'] = more
    out['check'] = 'The answer satisfies the equation at the values below%s.' % (' and the initial conditions' if d['ics'] else '') + (
        ' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else '')
    out['columns'] = ['Largest leftover, relative to the terms', '']
    return out


TYPE = register(ProblemType('ode', read, show, Checker, ['trial', 'separate', 'exact', 'reduce', 'sympy', 'maxima']))

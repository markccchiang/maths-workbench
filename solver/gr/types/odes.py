"""Systems of ordinary differential equations:

    dsolve([x' = 2*x + y, y' = x + 2*y], [x(t), y(t)], x(0)=1, y(0)=0)
    dsolve(X' = [[2,1],[1,2]]*X + [exp(t), 0], X(t), X(0)=[1,0])

The answer is a tuple, one expression per unknown function, in the variable and the constants C1, C2, ...
Checked by putting it into every equation at sample points, with numerical derivatives, and by the initial conditions;
a general solution must have as many independent constants as the orders of the functions add up to.
Second check: the system is solved numerically (mpmath's Taylor method) from values taken from the answer.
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
from .ode import DPS, constants, equation, holder, translate

MOST = 6                          # functions, and the sum of their orders


def unwrap(t):
    t = t.strip()
    return t[1:-1].strip() if t[:1] in ('[', '{') and t[-1:] in (']', '}') else None


def from_matrix(P):
    """X' = [[a,b],[c,d]]*X + [f, g] written as separate equations, or None."""
    m = re.fullmatch(r"\s*([A-Za-z])\s*'\s*(?:\(\s*[A-Za-z]\s*\))?\s*=\s*(\[\s*\[.*?\]\s*\])\s*\*?\s*\1\s*(?:\(\s*[A-Za-z]\s*\))?\s*(?:\+\s*(\[.*\])\s*)?", P[0], re.S)
    if not m:
        return None
    X = m[1]
    rows = [_commas(unwrap(r) or '') for r in _commas(unwrap(m[2]))]
    n = len(rows)
    if any(len(r) != n for r in rows):
        raise Bad('the matrix of a system must be square')
    if n > MOST:
        raise Bad('systems of up to %d functions, please' % MOST)
    g = _commas(unwrap(m[3])) if m[3] else ['0'] * n
    if len(g) != n:
        raise Bad('the right-hand side needs %d entries' % n)
    v = re.fullmatch(r'\s*%s\s*\(\s*([A-Za-z])\s*\)\s*' % X, P[1]) if len(P) > 1 else None
    if len(P) > 1 and not v:
        raise Bad("please type dsolve(X' = [[a,b],[c,d]]*X, X(t)), then any initial conditions")
    t = v[1] if v else 't'
    names = [c for c in ('xyz' if n <= 3 else 'uvwxyz') if c != t][:n]
    if len(names) < n:
        raise Bad('please use t as the variable')
    out = [['%s' % ', '.join("%s' = %s + (%s)" % (names[i], ' + '.join('(%s)*%s' % (c, names[j]) for j, c in enumerate(r)), g[i]) for i, r in enumerate(rows))]]
    ics = []
    for q in P[2:]:
        c = re.fullmatch(r'\s*%s\s*\((.+?)\)\s*=\s*(\[.*\])\s*' % X, q, re.S)
        vals = _commas(unwrap(c[2])) if c else []
        if len(vals) != n:
            raise Bad('please type the initial condition as %s(0)=[%s]' % (X, ','.join('1' if i == 0 else '0' for i in range(n))))
        ics += ['%s(%s)=%s' % (names[i], c[1], z) for i, z in enumerate(vals)]
    return ['[%s]' % out[0][0], '[%s]' % ', '.join('%s(%s)' % (q, t) for q in names)] + ics


def read(t):
    body, words = split_conditions(t)
    if is_latex(body):
        return None
    m = re.match(r'\s*(dsolve|ode)\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m:
        return None
    P = _commas(m[2])
    matrix = from_matrix(P)
    P = matrix or P
    inner = unwrap(P[0])
    if inner is None:
        return None
    texts = [q for q in _commas(inner) if q.strip()]
    if len(P) > 1 and unwrap(P[1]) is not None and '=' not in P[1]:
        asked, rest = _commas(unwrap(P[1])), P[2:]
    else:
        k = 1
        while k < len(P) and '=' not in P[k]:
            k += 1
        asked, rest = P[1:k], P[k:]
    if asked:
        g = [re.fullmatch(r'\s*([A-Za-z])\s*\(\s*([A-Za-z])\s*\)\s*', q) for q in asked]
        if not all(g) or len({q[2] for q in g}) != 1:
            raise Bad('please type dsolve([equation, equation], [x(t), y(t)]), with one variable for all functions, then any initial conditions')
        fs, x = [q[1] for q in g], g[0][2]
    else:                                                    # the letters with a prime are the functions
        fs = sorted(set(re.findall(r"(?<![A-Za-z_])([A-Za-z])\s*'", inner)))
        x = 't' if 't' not in fs else 'x'
    if x in fs or len(set(fs)) != len(fs):
        raise Bad('the functions and their variable must be different letters')
    if len(texts) != len(fs) or not fs:
        raise Bad('a system needs as many equations as unknown functions; here are %d and %d' % (len(texts), len(fs)))
    if len(fs) > MOST:
        raise Bad('systems of up to %d functions, please' % MOST)
    X = sp.Symbol(x)
    Y = {f: [sp.Symbol(holder(f, k)) for k in range(MOST + 1)] for f in fs}
    flat = {s for v in Y.values() for s in v}

    def put(s):
        for f in fs:
            s = translate(s, f, x)
        return s
    sides = [equation(put(q)) for q in texts]
    eqs = [a - b for a, b in sides]
    free = set().union(*(e.free_symbols for e in eqs))
    if any(s not in flat and re.fullmatch('(%s)_[89].*' % '|'.join(fs), s.name) for s in free):
        raise Bad('cannot read the equations')
    order = [max([k for k in range(MOST + 1) if Y[f][k] in free], default=-1) for f in fs]
    for f, n in zip(fs, order):
        if n < 1:
            raise Bad('the equations have no derivative of %s' % f)
    if sum(order) > MOST:
        raise Bad('the orders may add up to %d at most' % MOST)
    ics_text = []
    for q in rest:
        ics_text += _commas(unwrap(q)) if unwrap(q) is not None else [q]
    ics = []
    for q in ics_text:
        c = re.fullmatch(r"\s*([A-Za-z])\s*('*)\s*\((.+?)\)\s*=\s*(.+)", q)
        if not c or c[1] not in fs:
            raise Bad('cannot read the initial condition %s; type it like %s(0)=1' % (q.strip(), fs[0]))
        i, k = fs.index(c[1]), len(c[2])
        if k >= order[i]:
            raise Bad('an initial condition may give %s and its derivatives up to order %d' % (c[1], order[i] - 1))
        ics.append((i, k, plain.read(c[3]), plain.read(c[4])))
    if len({(i, k, a) for i, k, a, _ in ics}) != len(ics):
        raise Bad('an initial condition is given twice')
    if len(ics) > sum(order):
        raise Bad('too many initial conditions')
    cs, whole = _conditions(words)
    from ..numsolve import span
    cs, reach = span(cs, X)
    parts = eqs + [a + v for _, _, a, v in ics] + [c.lhs + c.rhs for c in cs]
    new, assumed, _ = settle([e.subs({y: 1 for y in flat}) for e in parts] + [s for e in eqs for s in e.free_symbols - flat], list(cs), set(whole), X)
    XR = sp.Symbol(x, real=True)
    S = {**new, X: XR}
    fix = lambda e: e.xreplace(S)
    data = dict(eqs=[fix(e) for e in eqs], sides=[(fix(a), fix(b)) for a, b in sides], x=XR, fs=fs, n=order,
                Y=[Y[f][:n + 1] for f, n in zip(fs, order)], ics=[(i, k, fix(a), fix(v)) for i, k, a, v in ics], matrix=bool(matrix))
    if reach:
        data['span'] = reach
    return Problem('odes', t, data, [new[k] for k in sorted(new, key=str)],
                   [type(c)(fix(c.lhs), fix(c.rhs), evaluate=False) for c in cs], assumed)


def names(d):
    """y_8002 -> y'' for display."""
    return {y: sp.Symbol(f + "'" * k) for f, Ys in zip(d['fs'], d['Y']) for k, y in enumerate(Ys)}


def cases(rows):
    return '\\left\\{\\begin{aligned}' + ' \\\\ '.join('%s &= %s' % r for r in rows) + '\\end{aligned}\\right.'


def show(p):
    d = p.data
    S = names(d)
    L = lambda e: sp.latex(e.xreplace(S), ln_notation=True)
    s = cases([(L(a), L(b)) for a, b in d['sides']])
    for i, k, a, v in d['ics']:
        s += r',\quad %s%s(%s) = %s' % (d['fs'][i], "'" * k, sp.latex(a), sp.latex(v))
    return s


def functions(p):
    """The unknowns as SymPy functions, and the equations written with them."""
    d = p.data
    ys = [sp.Function(f)(d['x']) for f in d['fs']]
    S = {Y: y.diff(d['x'], k) if k else y for y, Ys in zip(ys, d['Y']) for k, Y in enumerate(Ys)}
    return ys, [e.xreplace(S) for e in d['eqs']]


class Checker:
    NEEDED = 3

    def __init__(self, p, seed=7, seconds=12):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.conds = p.conditions + p.assumed
        self.ints = {s for s in p.letters if s.is_integer}
        self.done, self.trouble, self.divergent = [], [], 0
        self.eqs = [build(e) for e in p.data['eqs']]
        self.size = [[build(t) for t in sp.Add.make_args(sp.expand(e))] for e in p.data['eqs']]

    def prepare(self, n=3):
        return []

    def letters(self, C):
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

    def where(self, n):
        ics = self.p.data['ics']
        if ics:
            return mp.mpmathify(build(ics[0][2])(n)) + mp.mpf(self.rng.randint(-80, 80)) / 100
        return mp.mpf(self.rng.randint(20, 250)) / 100

    def holds(self, n, x0):
        return all(t({**n, self.p.data['x']: x0 + h}) for t in self.tests for h in (mp.mpf('-0.01'), mp.mpf('0.01')))

    def derivs(self, e, n, x0, upto):
        F, x = build(e), self.p.data['x']
        g = lambda t: F({**n, x: t})
        return [g(x0)] + [mp.diff(g, x0, k) for k in range(1, upto + 1)]

    def state(self, B, n, x0):
        """{y_800k: value} for every function and derivative, or None."""
        d = self.p.data
        point = {**n, d['x']: x0}
        for b, Ys in zip(B, d['Y']):
            D = self.derivs(b, n, x0, len(Ys) - 1)
            if not all(mp.isfinite(z) for z in D):
                return None
            point.update(zip(Ys, D))
        return point

    def residual(self, B, n, x0):
        point = self.state(B, n, x0)
        if point is None:
            return None
        # a small equation is measured against the functions too, or rounding in 0 = 0 would count as an error
        floor = max([abs(point[y]) for Ys in self.p.data['Y'] for y in Ys] + [0]) * mp.mpf('1e-6')
        worst = mp.mpf(0)
        for e, parts in zip(self.eqs, self.size):
            r = e(point)
            if not mp.isfinite(r):
                return None
            worst = max(worst, abs(r) / (sum(abs(t(point)) for t in parts) + floor or 1))
        return worst

    def check(self, ans, quick=False):
        d = self.p.data
        B = list(ans.value) if isinstance(ans.value, (sp.Tuple, tuple)) else [ans.value]
        self.answer = B
        self.tests = [cond(c) for c in ans.conditions]
        if len(B) != len(d['fs']):
            return Verdict('no', 'the answer needs one expression for each function')
        if any(b.has(sp.Derivative, sp.Integral, *[sp.Function(f) for f in d['fs']]) for b in B):
            return Verdict('no', 'the answer is not explicit')
        want = sum(d['n']) - len(d['ics'])
        C = constants(sp.Tuple(*B))
        if len(C) != want:
            return Verdict('no', 'the answer has %d constant%s, but %d %s needed' % (len(C), '' if len(C) == 1 else 's', want, 'is' if want == 1 else 'are'))
        good, need = [], 1 if quick else self.NEEDED
        more = lambda: [] if quick or not self.p.letters else (
            (v, self.numbers(v, C)) for v in aimed(self.p.letters, self.conds, self.rng, self.ints, good))
        for (v, n), late in rounds(self.letters(C), good, need, more):
            try:
                with mp.workdps(DPS), limit(2 if late else 8):
                    for _ in range(40 if self.tests else 8):
                        x0 = self.where(n)
                        if not self.holds(n, x0):
                            continue
                        try:
                            r = self.residual(B, n, x0)
                        except FAIL:
                            continue
                        if r is not None:
                            break
                    else:
                        raise CannotEvaluate('no point where the answer is defined')
                    for i, k, a, val in d['ics']:
                        a_, want_ = mp.mpmathify(build(a)(n)), mp.mpmathify(build(val)(n))
                        got = self.derivs(B[i], n, a_, k)[k]
                        if abs(got - want_) > mp.mpf('1e-10') * max(1, abs(want_)):
                            return Verdict('wrong', 'the answer does not meet the initial condition %s%s(%s) = %s' % (d['fs'][i], "'" * k, a, val), good)
            except (TimeUp,) + FAIL:
                continue
            if r > mp.mpf('1e-12'):
                return Verdict('wrong', 'the answer does not satisfy the equations', good + [(v, 0, r)])
            good.append((v, 0, r))
        if len(good) < need:
            return Verdict('no', 'the answer could not be put into the equations at enough points', good)
        if C and not self.independent(B, C):
            return Verdict('no', 'the constants of the answer are not independent', good)
        return Verdict('yes', '', good)

    def independent(self, B, C):
        """The values of the functions and their lower derivatives at a point change independently with the constants."""
        d = self.p.data
        for tried, (v, n) in enumerate(self.letters(C)):
            if tried > 5:
                break
            try:
                with mp.workdps(DPS), limit(8):
                    x0 = self.where(n)
                    J = mp.matrix(sum(d['n']), len(C))
                    for j, c in enumerate(C):
                        col = [z for b, m in zip(B, d['n']) for z in self.derivs(sp.diff(b, c), n, x0, m - 1)[:m]]
                        size = max(abs(z) for z in col)
                        if size == 0:
                            return False
                        for i, z in enumerate(col):
                            J[i, j] = z / size
                    return min(mp.svd_c(J, compute_uv=False)) > mp.mpf('1e-12')
            except (TimeUp,) + FAIL:
                continue
        return True                         # could not be tested: the residual check stands

    def confirm(self, verdict, seconds=4):
        """Solve the system numerically from values of the answer, and compare a little further on."""
        d, B = self.p.data, self.answer
        tops = [Ys[-1] for Ys in d['Y']]
        low = [y for Ys in d['Y'] for y in Ys[:-1]]
        try:
            with limit(3):
                S = sp.solve(d['eqs'], tops, dict=True)
        except (TimeUp, Exception):
            return verdict
        if len(S) != 1 or set(S[0]) != set(tops):
            return verdict
        F = [build(S[0][t]) for t in tops]
        C = constants(sp.Tuple(*B))
        for tried, (v, n) in enumerate(self.letters(C)):
            if tried > 8:
                break
            try:
                with limit(seconds), mp.workdps(20):
                    x0 = self.where(n)
                    x1 = x0 + mp.mpf('0.4')
                    if not (self.holds(n, x0) and self.holds(n, x1)):
                        continue
                    point = self.state(B, n, x0)
                    if point is None or not all(abs(mp.im(point[y])) < 1e-15 for y in low):
                        continue

                    def rhs(t, ys):
                        q = {**n, d['x']: t, **dict(zip(low, ys))}
                        q.update({t_: f(q) for t_, f in zip(tops, F)})
                        return [q[Ys[k + 1]] for Ys in d['Y'] for k in range(len(Ys) - 1)]
                    sol = mp.odefun(rhs, x0, [mp.re(point[y]) for y in low])(x1)
                    end = dict(zip(low, sol))
                    for b, Ys in zip(B, d['Y']):
                        got, want = build(b)({**n, d['x']: x1}), end[Ys[0]]
                        if not mp.isfinite(got) or abs(want - got) > 1e-8 * max(1, abs(want)):
                            verdict.level, verdict.reason = 'no', 'the numerical solution of the system disagrees'
                            return verdict
                    verdict.level, verdict.second = 'twice', 'solving the system numerically from values of the answer'
                    return verdict
            except (TimeUp,) + FAIL:
                continue
        return verdict


def excluded(B, x):
    """Expressions in the letters alone that the answer divides by and that could be zero, such as a - b."""
    out = []
    for b in B:
        for q in sp.sympify(b).atoms(sp.Pow):
            if q.exp.is_negative and q.base.free_symbols and not q.base.has(x) and not constants(q.base):
                for f, _ in sp.factor_list(q.base)[1] if q.base.is_polynomial() else [(q.base, 1)]:
                    if f.is_zero is None and f not in out and -f not in out:
                        out.append(f)
    return out


def describe(p, a, v):
    d = p.data
    L = lambda e: sp.latex(e, ln_notation=True)
    out = dict(noun='solution', found='Found')
    if a is not None:
        B = list(a.value) if isinstance(a.value, (sp.Tuple, tuple)) else [a.value]
        out['statement'] = r'%s\quad\Longrightarrow\quad %s' % (show(p), cases([(r'%s\left(%s\right)' % (f, L(d['x'])), L(b)) for f, b in zip(d['fs'], B)]))
        says = []
        if constants(sp.Tuple(*B)):
            says.append('The C’s are arbitrary constants.')
        try:
            zero = excluded(B, d['x'])
        except Exception:
            zero = []
        if zero:
            says.append('This form needs %s.' % ' and '.join('%s ≠ 0' % sp.sstr(f).replace('**', '^').replace('*', '·').replace('-', '−') for f in zero))
        if says:
            out['note'] = ' '.join(says)
    out['check'] = 'The answer satisfies every equation at the values below%s.' % (' and the initial conditions' if d['ics'] else '') + (
        ' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else '')
    out['columns'] = ['Largest leftover, relative to the terms', '']
    return out


TYPE = register(ProblemType('odes', read, show, Checker, ['system', 'sympy', 'maxima']))
